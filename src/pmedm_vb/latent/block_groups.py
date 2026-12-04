"""Step 6's block-group simulation SBG (``PLAN_latent_step6.md`` §4): the
truth from today's PMEDM allocation and a calibrated systematic sample with
successive difference replicates, at tract and block-group level.

**Truth** (:func:`draw_truth_allocation`). Today's PMEDM fitted to the
PUMA's real tables gives ``W`` (block groups × the PUMA's records, in
``build_puma``'s orders). Block group ``b``'s realized population is
``N_b`` units drawn from the PUMA's records with probability
``W_bi / Σ_i W_bi``: ``c_b ~ Multinomial(N_b, W_b / Σ_i W_bi)``
(households carry their members). ``N_b`` is given (the rounded published
units of ``area.py``'s working rule); a block group with ``N_b = 0`` is empty.

**Survey** (:func:`draw_survey`; step 5c §2's design, S-calR, with tracts
and block groups for zones):

* the realized units listed in sort order (tract, then block group, then at
  random), a random start in ``[0, 1/π)`` and every ``1/π``-th unit after it
  (``π = 1/8``);
* optionally (``response < 1``; ``PLAN_latent_step6.md`` §20) nonresponse
  missing at random: each sampled unit responds independently with
  probability ``ρ``, the nonrespondents dropped, ``π`` below read as
  ``πρ`` (weights, the floor); the replicate factors stay those of the
  selected units' positions, a nonrespondent a zero in every replicate, so
  the replicates carry the response's randomness;
* base weights ``1/π``, raked to PUMA-level controls (households,
  group-quarters persons, persons by sex × broad age; the truth's totals of
  :func:`~pmedm_vb.latent.calibration.calibration_variables`'s columns);
* 80 successive difference replicate factors in sampling order
  (:func:`~pmedm_vb.latent.calibration.sdr_factors`, the first Hadamard row
  unused), each replicate's weights ``f/π`` raked to the same controls;
* every cell estimated at both levels from the sampled units' contributions:
  a tract cell over the tract's sampled units, a block-group cell over the
  block group's; the variance ``(4/80) Σ_r (Y_r - Y)²``; a cell estimated as
  zero gets the variance of one sampled unit, ``(1 - π)/π²``, as a floor
  (S's and S-calR's).

The replicate deviations are returned only on request (``deviations=True``;
``PLAN_latent_step6.md`` §14's covariance check): the fit at ``λ = 1`` uses
the variances alone.

**With vacancy** (:func:`draw_survey_vacancy`; ``PLAN_latent_step6.md``
§21, after the ACS's housing-unit weighting, Design and Methodology 2024,
ch. 11–12):

* the frame adds block group ``b``'s ``V_b`` vacant units to its
  households and group-quarters persons, in the same sort; a systematic
  1-in-``1/π`` sample over all of them;
* households and group-quarters persons respond with probability ``ρ``
  (missing at random); vacant units are always identified;
* noninterview adjustment: households in tract cells (tracts in order, a
  tract with nonresponses and fewer than ``min_responses`` responding
  households joined to the next, the last such to the previous), responding
  households times the cell's selected over responding weight,
  nonrespondents 0, vacant units 1; group-quarters persons in one cell;
* tract frame counts: in a tract with at least ``frame_min`` housing
  units, the responding households' and vacant units' weights
  ratio-adjusted to its housing units;
* raking at the PUMA to housing units, group-quarters persons and persons
  by sex × broad age (the truth's), and households to their own estimate
  after the frame counts;
* replicate factors for every selected unit in sampling order, the base
  weights ``f/π`` taken through every step again with the full sample's
  cells; a zero estimate's floor ``(1 - πρ)/(πρ)²``; vacant units' counts
  estimated alongside.

**With CAPI subsampling** (:func:`draw_survey_capi`; ``PLAN_latent_step6.md``
§22, after Design and Methodology 2024, ch. 4 and 7): households
self-respond with probability ``p_s``; the other households and every
vacant unit form the CAPI universe, of which a systematic 1-in-3 subsample
in sampling order is kept with factor 3 (the rest 0); a subsampled household
completes with probability ``c``, a subsampled vacant unit is identified;
then the weighting above, the noninterview adjustment over the CAPI
noninterviews; the floor at ``π_e = π (p_s + (1 − p_s) c / 3)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from pmedm_vb.latent.calibration import (
    PI,
    SDR_FACTOR,
    hadamard_paley,
    rake,
    sdr_factors,
)


@dataclass
class AllocationTruth:
    """A replicate's realized population: ``counts`` (block groups × the
    PUMA's records) and ``N`` (units per block group)."""

    counts: np.ndarray
    N: np.ndarray

    def tables(self, X_bg: sp.spmatrix, X_tract: sp.spmatrix, bg_tract: np.ndarray,
               n_tracts: int) -> tuple[np.ndarray, np.ndarray]:
        """The truth's block-group tables ``(B × J_B)`` and tract tables
        ``(n_tracts × J_T)``, from per-record contributions."""
        C = self.counts.astype(float)
        Y_B = np.asarray((sp.csr_matrix(X_bg).T @ C.T).T)
        by_tract = np.zeros((n_tracts, C.shape[1]))
        np.add.at(by_tract, bg_tract, C)
        Y_T = np.asarray((sp.csr_matrix(X_tract).T @ by_tract.T).T)
        return Y_B, Y_T


def draw_truth_allocation(W: np.ndarray, N: np.ndarray, rng: np.random.Generator
                          ) -> AllocationTruth:
    """The realized population (module notes)."""
    W = np.asarray(W, float)
    N = np.asarray(N, dtype=np.int64)
    if W.ndim != 2 or W.shape[0] != N.size:
        raise ValueError("W must be block groups x records, one N per block group")
    if (W < 0).any() or (N < 0).any():
        raise ValueError("W and N must be non-negative")
    counts = np.zeros(W.shape, dtype=np.int64)
    for b in range(N.size):
        if N[b] == 0:
            continue
        total = W[b].sum()
        if total <= 0:
            raise ValueError(f"block group {b} has N_b = {N[b]} but no allocated weight")
        counts[b] = rng.multinomial(N[b], W[b] / total)
    return AllocationTruth(counts=counts, N=N.copy())


@dataclass
class BlockGroupSurvey:
    """One replicate's simulated tables at both levels: estimates, variances
    (floor included) and the floor itself; ``info`` the sample's and the
    raking's diagnostics."""

    Y_B: np.ndarray        # (B, J_B)
    var_B: np.ndarray
    floor_B: np.ndarray
    Y_T: np.ndarray        # (n_tracts, J_T)
    var_T: np.ndarray
    floor_T: np.ndarray
    sampled: np.ndarray    # (B, records): sampled units per (block group, record)
    info: dict
    dev_B: np.ndarray | None = None    # (B, J_B, R) replicate estimates minus Y_B
    dev_T: np.ndarray | None = None    # (n_tracts, J_T, R)
    vacant_B: np.ndarray | None = None      # (B,) estimated vacant units (with vacancy)
    vacant_var_B: np.ndarray | None = None
    vacant_T: np.ndarray | None = None      # (n_tracts,)
    vacant_var_T: np.ndarray | None = None


def systematic_sample(truth: AllocationTruth, bg_tract: np.ndarray,
                      rng: np.random.Generator, pi: float = PI
                      ) -> tuple[np.ndarray, np.ndarray, int]:
    """The sampled units in sampling order: their block group and record, and
    the population's size (module notes)."""
    step = round(1.0 / pi)
    if not np.isclose(step * pi, 1.0):
        raise ValueError("a systematic sample needs 1/pi to be an integer")
    M = truth.counts.shape[1]
    flat = truth.counts.ravel()
    cell = np.repeat(np.arange(flat.size), flat)           # one entry per realized unit
    bg, rec = np.divmod(cell, M)
    order = np.lexsort((rng.random(cell.size), bg, np.asarray(bg_tract)[bg]))
    picked = order[int(rng.integers(step))::step]
    return bg[picked], rec[picked], int(cell.size)


def _estimate(X: sp.csr_matrix, area_of: np.ndarray, n_areas: int, weights: np.ndarray
              ) -> np.ndarray:
    """``Σ`` over the sampled units of each area of ``weight × x`` for every
    weight column: ``(n_areas, cells, columns)``."""
    weights = np.atleast_2d(weights.T).T                    # (units, columns)
    out = np.zeros((n_areas, X.shape[1], weights.shape[1]))
    for a in range(n_areas):
        own = np.flatnonzero(area_of == a)
        if own.size:
            out[a] = np.asarray(X[own].T @ weights[own])
    return out


def draw_survey(truth: AllocationTruth, X_bg: sp.spmatrix, X_tract: sp.spmatrix,
                Xcal: np.ndarray, bg_tract: np.ndarray, n_tracts: int,
                rng: np.random.Generator, pi: float = PI, *,
                response: float = 1.0, deviations: bool = False) -> BlockGroupSurvey:
    """SBG's survey (module notes). ``X_bg``, ``X_tract``: per-record
    contributions to the block-group and tract cells (the PUMA's records,
    ``W``'s column order); ``Xcal``: the records' calibration variables;
    ``response``: each sampled unit's response probability (missing at
    random; 1 draws nothing); ``deviations``: keep the replicate deviations."""
    X_bg, X_tract = sp.csr_matrix(X_bg, dtype=float), sp.csr_matrix(X_tract, dtype=float)
    B, M = truth.counts.shape
    bg_tract = np.asarray(bg_tract)
    if X_bg.shape[0] != M or X_tract.shape[0] != M or Xcal.shape[0] != M:
        raise ValueError("contributions and calibration variables need one row per record")
    if not 0.0 < response <= 1.0:
        raise ValueError("response must be in (0, 1]")
    s_bg, s_rec, population = systematic_sample(truth, bg_tract, rng, pi)
    selected = s_rec.size
    position = np.arange(selected)
    if response < 1.0:
        responds = rng.random(selected) < response
        s_bg, s_rec, position = s_bg[responds], s_rec[responds], position[responds]
    step = round(1.0 / pi)
    pi = pi * response
    n = s_rec.size
    d = np.full(n, 1.0 / pi)
    Xs = np.asarray(Xcal, float)[s_rec]
    controls = np.asarray(Xcal, float).T @ truth.counts.sum(axis=0).astype(float)
    w, info = rake(d, Xs, controls)
    H = hadamard_paley()
    R = H.shape[0]
    f = sdr_factors(position, H)                             # (n, R), sampling order
    Wr = np.empty((n, R))
    rep = []
    for r in range(R):
        Wr[:, r], ri = rake(f[:, r] / pi, Xs, controls)
        rep.append(ri)
    weights = np.column_stack([w, Wr])                       # (n, 1 + R)
    s_tract = bg_tract[s_bg]
    EB = _estimate(X_bg[s_rec], s_bg, B, weights)            # (B, J_B, 1 + R)
    ET = _estimate(X_tract[s_rec], s_tract, n_tracts, weights)
    unit_var = (1.0 - pi) / pi ** 2

    def moments(E):
        Y = E[:, :, 0]
        var = SDR_FACTOR * np.square(E[:, :, 1:] - Y[:, :, None]).sum(axis=2)
        floor = np.where(Y == 0, unit_var, 0.0)
        return Y, var + floor, floor

    Y_B, var_B, floor_B = moments(EB)
    Y_T, var_T, floor_T = moments(ET)
    sampled = np.zeros((B, M), dtype=np.int64)
    np.add.at(sampled, (s_bg, s_rec), 1)
    scale = np.maximum(np.abs(controls), 1.0)
    gaps = np.abs(Xs.T @ Wr - controls[:, None]) / scale[:, None]
    methods = [ri["method"] for ri in rep]
    values, counts = np.unique(np.round(f, 4), return_counts=True)
    info = {**info, "controls": controls.tolist(), "achieved": (Xs.T @ w).tolist(),
            "population_units": population, "sampled_units": int(n),
            "systematic_step": step, "selected_units": int(selected),
            "response": float(response), "replicates": int(R),
            "replicate_methods": {m: methods.count(m) for m in sorted(set(methods))},
            "replicate_max_rel_gap": float(gaps.max()) if R else 0.0,
            "g_min": float((w / d).min()), "g_max": float((w / d).max()),
            "unit_factor_values": {f"{v:.4f}": int(k) for v, k in zip(values, counts)},
            "sampled_per_block_group_min": int(np.bincount(s_bg, minlength=B).min()),
            "sampled_per_block_group_median": float(np.median(np.bincount(s_bg, minlength=B)))}
    dev = {}
    if deviations:
        dev = {"dev_B": EB[:, :, 1:] - Y_B[:, :, None], "dev_T": ET[:, :, 1:] - Y_T[:, :, None]}
    return BlockGroupSurvey(Y_B=Y_B, var_B=var_B, floor_B=floor_B, Y_T=Y_T, var_T=var_T,
                            floor_T=floor_T, sampled=sampled, info=info, **dev)


# --------------------------------------------------------------------------
# With vacancy (PLAN_latent_step6.md §21)
# --------------------------------------------------------------------------

#: The ACS's noninterview cell minimum and its tract frame-count threshold
#: (Design and Methodology 2024, ch. 11 §11.9 and §11.11).
MIN_RESPONSES = 10
FRAME_MIN = 300


def frame_sample(truth: AllocationTruth, vacant: np.ndarray, bg_tract: np.ndarray,
                 rng: np.random.Generator, pi: float = PI
                 ) -> tuple[np.ndarray, np.ndarray, int]:
    """The selected units in sampling order over households, group-quarters
    persons and vacant units: their block group and record (``-1`` a vacant
    unit), and the frame's size."""
    step = round(1.0 / pi)
    if not np.isclose(step * pi, 1.0):
        raise ValueError("a systematic sample needs 1/pi to be an integer")
    M = truth.counts.shape[1]
    flat = truth.counts.ravel()
    cell = np.repeat(np.arange(flat.size), flat)
    bg, rec = np.divmod(cell, M)
    vbg = np.repeat(np.arange(vacant.size), vacant)
    bg = np.concatenate([bg, vbg])
    rec = np.concatenate([rec, np.full(vbg.size, -1, dtype=rec.dtype)])
    order = np.lexsort((rng.random(bg.size), bg, np.asarray(bg_tract)[bg]))
    picked = order[int(rng.integers(step))::step]
    return bg[picked], rec[picked], int(bg.size)


def noninterview_cells(tract: np.ndarray, responds: np.ndarray, n_tracts: int,
                       min_responses: int = MIN_RESPONSES) -> np.ndarray:
    """Each tract's noninterview cell (module notes) from its selected
    households (``tract``, ``responds``); ``-1`` for a tract without one."""
    r = np.bincount(tract[responds], minlength=n_tracts)
    m = np.bincount(tract[~responds], minlength=n_tracts)
    cells, current, cr, cm = [], [], 0, 0
    for t in np.flatnonzero(r + m > 0):
        current.append(t)
        cr, cm = cr + r[t], cm + m[t]
        if cr >= min_responses or cm == 0:
            cells.append(current)
            current, cr, cm = [], 0, 0
    if current:
        if not cells:
            raise ValueError("no noninterview cell reaches its minimum")
        cells[-1].extend(current)
    out = np.full(n_tracts, -1, dtype=np.int64)
    for c, ts in enumerate(cells):
        out[ts] = c
    if any(r[ts].sum() == 0 for ts in cells):
        raise ValueError("a noninterview cell has no responding household")
    return out


def _check_inputs(truth, vacant, X_bg, X_tract, Xcal):
    X_bg, X_tract = sp.csr_matrix(X_bg, dtype=float), sp.csr_matrix(X_tract, dtype=float)
    B, M = truth.counts.shape
    vacant = np.asarray(vacant, dtype=np.int64)
    Xcal = np.asarray(Xcal, float)
    if X_bg.shape[0] != M or X_tract.shape[0] != M or Xcal.shape[0] != M:
        raise ValueError("contributions and calibration variables need one row per record")
    if vacant.shape != (B,) or (vacant < 0).any():
        raise ValueError("vacant must be one non-negative count per block group")
    return X_bg, X_tract, vacant, Xcal


def _unit_kinds(s_rec: np.ndarray, Xcal: np.ndarray):
    is_vac = s_rec < 0
    rec_ok = np.where(is_vac, 0, s_rec)
    is_hh = ~is_vac & (Xcal[rec_ok, 0] > 0)
    return is_vac, is_hh, ~is_vac & ~is_hh, rec_ok


def _survey_with_units(truth: AllocationTruth, vacant: np.ndarray, X_bg: sp.csr_matrix,
                       X_tract: sp.csr_matrix, Xcal: np.ndarray, bg_tract: np.ndarray,
                       n_tracts: int, s_bg: np.ndarray, s_rec: np.ndarray, ssf: np.ndarray,
                       interviewed: np.ndarray, pi: float, unit_var: float,
                       min_responses: int, frame_min: int, info_extra: dict) -> BlockGroupSurvey:
    """The weighting and estimates shared by :func:`draw_survey_vacancy` and
    :func:`draw_survey_capi` (module notes). Per selected unit (sampling
    order): ``ssf`` the subsampling factor (0 drops it), ``interviewed`` a
    household interview, an identified vacant unit or a responding
    group-quarters person; households and group-quarters persons with
    ``ssf > 0`` and no interview are the noninterviews."""
    B, M = truth.counts.shape
    selected = s_rec.size
    is_vac, is_hh, is_gq, rec_ok = _unit_kinds(s_rec, Xcal)
    s_tract = bg_tract[s_bg]
    live = ssf > 0
    hh_live = is_hh & live
    resp_hh, non_hh = hh_live & interviewed, hh_live & ~interviewed
    gq_live = is_gq & live
    resp_gq = gq_live & interviewed
    cell_of_tract = noninterview_cells(s_tract[hh_live], interviewed[hh_live], n_tracts,
                                       min_responses)
    hh_cell = cell_of_tract[s_tract]
    n_cells = int(cell_of_tract.max()) + 1
    hu_true = np.bincount(bg_tract, weights=truth.counts @ (Xcal[:, 0] > 0).astype(float)
                          + vacant, minlength=n_tracts)
    framed = hu_true >= frame_min
    keep = live & interviewed
    hu = keep & (is_hh | is_vac)
    Xk = np.column_stack([(is_hh | is_vac).astype(float), Xcal[rec_ok]])[keep]
    Xk[is_vac[keep], 1:] = 0.0                            # [housing unit, Xcal]
    true_tot = Xcal.T @ truth.counts.sum(axis=0).astype(float)
    T = np.concatenate([[hu_true.sum()], true_tot])       # households replaced per call

    def weights(base: np.ndarray) -> tuple[np.ndarray, dict]:
        b0 = base * ssf
        w = b0.copy()
        num = np.bincount(hh_cell[hh_live], weights=b0[hh_live], minlength=n_cells)
        den = np.bincount(hh_cell[resp_hh], weights=b0[resp_hh], minlength=n_cells)
        w[resp_hh] *= (num / den)[hh_cell[resp_hh]]
        w[non_hh] = 0.0
        if gq_live.any():
            if not resp_gq.any():
                raise ValueError("no responding group-quarters person")
            w[resp_gq] *= b0[gq_live].sum() / b0[resp_gq].sum()
            w[gq_live & ~interviewed] = 0.0
        tot = np.bincount(s_tract[hu], weights=w[hu], minlength=n_tracts)
        adj = np.where(framed & (tot > 0), hu_true / np.where(tot > 0, tot, 1.0), 1.0)
        w[hu] *= adj[s_tract[hu]]
        Tc = T.copy()
        Tc[1] = w[resp_hh].sum()
        out, ri = rake(w[keep], Xk, Tc)
        return out, ri

    d = np.full(selected, 1.0 / pi)
    w, info = weights(d)
    H = hadamard_paley()
    R = H.shape[0]
    f = sdr_factors(np.arange(selected), H)
    Wr = np.empty((int(keep.sum()), R))
    rep = []
    for r in range(R):
        Wr[:, r], ri = weights(f[:, r] / pi)
        rep.append(ri)
    weights_all = np.column_stack([w, Wr])                   # (kept, 1 + R)
    k_bg, k_rec, k_tract, k_vac = s_bg[keep], s_rec[keep], s_tract[keep], is_vac[keep]
    occ = ~k_vac
    EB = _estimate(X_bg[k_rec[occ]], k_bg[occ], B, weights_all[occ])
    ET = _estimate(X_tract[k_rec[occ]], k_tract[occ], n_tracts, weights_all[occ])
    VB = np.zeros((B, 1 + R))
    VT = np.zeros((n_tracts, 1 + R))
    np.add.at(VB, k_bg[k_vac], weights_all[k_vac])
    np.add.at(VT, k_tract[k_vac], weights_all[k_vac])

    def moments(E):
        Y = E[..., 0]
        var = SDR_FACTOR * np.square(E[..., 1:] - Y[..., None]).sum(axis=-1)
        floor = np.where(Y == 0, unit_var, 0.0)
        return Y, var + floor, floor

    Y_B, var_B, floor_B = moments(EB)
    Y_T, var_T, floor_T = moments(ET)
    vac_B, vac_var_B, _ = moments(VB)
    vac_T, vac_var_T, _ = moments(VT)
    sampled = np.zeros((B, M), dtype=np.int64)
    np.add.at(sampled, (k_bg[occ], k_rec[occ]), 1)
    d_k = (d * ssf)[keep]
    methods = [ri["method"] for ri in rep]
    info = {**info, **info_extra, "selected_units": int(selected),
            "selected_vacant": int(is_vac.sum()), "sampled_units": int(occ.sum()),
            "systematic_step": round(1.0 / pi), "replicates": int(R),
            "noninterview_cells": n_cells, "framed_tracts": int(framed.sum()),
            "tracts": int(n_tracts),
            "replicate_methods": {m: methods.count(m) for m in sorted(set(methods))},
            "g_min": float((w / d_k)[occ].min()), "g_max": float((w / d_k)[occ].max()),
            "households_estimate": float(w[resp_hh[keep]].sum()),
            "households_true": float(true_tot[0]), "housing_units_true": float(hu_true.sum())}
    return BlockGroupSurvey(Y_B=Y_B, var_B=var_B, floor_B=floor_B, Y_T=Y_T, var_T=var_T,
                            floor_T=floor_T, sampled=sampled, info=info, vacant_B=vac_B,
                            vacant_var_B=vac_var_B, vacant_T=vac_T, vacant_var_T=vac_var_T)


def draw_survey_vacancy(truth: AllocationTruth, vacant: np.ndarray, X_bg: sp.spmatrix,
                        X_tract: sp.spmatrix, Xcal: np.ndarray, bg_tract: np.ndarray,
                        n_tracts: int, rng: np.random.Generator, pi: float = PI, *,
                        response: float = 1.0, min_responses: int = MIN_RESPONSES,
                        frame_min: int = FRAME_MIN) -> BlockGroupSurvey:
    """SBG's survey with vacancy (module notes). ``vacant``: vacant units per
    block group; ``Xcal``'s first two columns flag households and
    group-quarters persons (:func:`~pmedm_vb.latent.calibration.calibration_variables`);
    the rest as :func:`draw_survey`."""
    X_bg, X_tract, vacant, Xcal = _check_inputs(truth, vacant, X_bg, X_tract, Xcal)
    bg_tract = np.asarray(bg_tract)
    if not 0.0 < response <= 1.0:
        raise ValueError("response must be in (0, 1]")
    s_bg, s_rec, population = frame_sample(truth, vacant, bg_tract, rng, pi)
    is_vac = s_rec < 0
    responds = is_vac.copy()
    if response < 1.0:
        responds[~is_vac] = rng.random(int((~is_vac).sum())) < response
    else:
        responds[~is_vac] = True
    eff = pi * response
    return _survey_with_units(
        truth, vacant, X_bg, X_tract, Xcal, bg_tract, n_tracts, s_bg, s_rec,
        np.ones(s_rec.size), responds, pi, (1.0 - eff) / eff ** 2, min_responses, frame_min,
        {"population_units": population, "response": float(response)})


#: CAPI design (``PLAN_latent_step6.md`` §22): self-response and CAPI
#: completion derived from Tennessee's 2020–2024 response rates and the
#: ACS's weighted mode shares; Table 4-4's default CAPI rate; the national
#: 2020–2024 group-quarters response rate.
SELF_RESPONSE = 0.55
CAPI_RATE = 1.0 / 3.0
CAPI_COMPLETION = 0.63
GQ_RESPONSE = 0.74


def draw_survey_capi(truth: AllocationTruth, vacant: np.ndarray, X_bg: sp.spmatrix,
                     X_tract: sp.spmatrix, Xcal: np.ndarray, bg_tract: np.ndarray,
                     n_tracts: int, rng: np.random.Generator, pi: float = PI, *,
                     self_response: float = SELF_RESPONSE, capi_rate: float = CAPI_RATE,
                     capi_completion: float = CAPI_COMPLETION,
                     gq_response: float = GQ_RESPONSE, min_responses: int = MIN_RESPONSES,
                     frame_min: int = FRAME_MIN) -> BlockGroupSurvey:
    """SBG's survey with vacancy and CAPI subsampling (module notes, §22):
    households self-respond with ``self_response``; the rest and every vacant
    unit form the CAPI universe in sampling order, a systematic
    ``capi_rate`` subsample of it kept (factor ``1/capi_rate``, the others 0);
    a subsampled household completes with ``capi_completion``, a subsampled
    vacant unit is identified; group-quarters persons respond with
    ``gq_response``. Then :func:`draw_survey_vacancy`'s weighting."""
    X_bg, X_tract, vacant, Xcal = _check_inputs(truth, vacant, X_bg, X_tract, Xcal)
    bg_tract = np.asarray(bg_tract)
    for name, x in (("self_response", self_response), ("capi_rate", capi_rate),
                    ("capi_completion", capi_completion), ("gq_response", gq_response)):
        if not 0.0 < x <= 1.0:
            raise ValueError(f"{name} must be in (0, 1]")
    step = round(1.0 / capi_rate)
    if not np.isclose(step * capi_rate, 1.0):
        raise ValueError("a systematic CAPI subsample needs 1/capi_rate to be an integer")
    s_bg, s_rec, population = frame_sample(truth, vacant, bg_tract, rng, pi)
    is_vac, is_hh, is_gq, _ = _unit_kinds(s_rec, Xcal)
    n = s_rec.size
    self_resp = is_hh & (rng.random(n) < self_response)
    universe = np.flatnonzero((is_hh & ~self_resp) | is_vac)
    in_capi = np.zeros(n, bool)
    in_capi[universe[int(rng.integers(step))::step]] = True
    completes = rng.random(n) < capi_completion
    gq_resp = is_gq & (rng.random(n) < gq_response)
    ssf = np.where(self_resp | is_gq, 1.0, np.where(in_capi, float(step), 0.0))
    interviewed = self_resp | (in_capi & is_hh & completes) | (in_capi & is_vac) | gq_resp
    eff = pi * (self_response + (1.0 - self_response) * capi_completion / step)
    return _survey_with_units(
        truth, vacant, X_bg, X_tract, Xcal, bg_tract, n_tracts, s_bg, s_rec, ssf,
        interviewed, pi, (1.0 - eff) / eff ** 2, min_responses, frame_min,
        {"population_units": population, "self_response": float(self_response),
         "capi_rate": float(capi_rate), "capi_completion": float(capi_completion),
         "gq_response": float(gq_response), "self_responded": int(self_resp.sum()),
         "capi_universe": int(universe.size), "capi_selected": int(in_capi.sum()),
         "capi_interviews": int((in_capi & is_hh & completes).sum()),
         "capi_vacant": int((in_capi & is_vac).sum()),
         "households_selected": int(is_hh.sum())})
