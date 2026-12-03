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
