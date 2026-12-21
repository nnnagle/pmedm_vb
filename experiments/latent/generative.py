"""The generative pathway's simulator and its checks (``PLAN_generative.md``
version 24, §6; G9 version 30, §7.6; R1 version 32, §7.7; R2 version 34,
§7.8; C0/C1 version 37, §7.10). This version: G1–G9, V1, R1, R2, C0 and C1 (layers L0–L6,
:mod:`pmedm_vb.latent.generative`).

    python experiments/latent/generative.py <step6_stage2.py's arguments> \\
        --settings 2:2 0.25:2 --checks g1 g2 --report $HOME/gen_g12.txt

The step 6 driver's setup runs once (``step6_stage2.setup``: atoms, ``h`` =
``kern100``, ``θ_P``, the log base, the functionals); nothing is written but
the report. ``--settings`` are ``c:m`` pairs: ``κ = c n_P``,
``τ_H = m τ_ref`` with ``kern100``'s ``τ_ref`` (``<step3b>/tau_ref.json``).

**The frame** (§5): ``A_b`` the published housing units (B25002's total, from
``vacancy.npz``), rounded; ``G_t`` the published B26001, rounded; the
vacancy rate the PUMA's published vacant over total.

**The truth** of replicate ``k`` at a setting:
:func:`~pmedm_vb.latent.generative.draw_population` with the generator
``(seed, TAG, round(1000 c), round(1000 m), k)``.

* **G1** (L0–L2): at each replicate's ``u_b``, the household atoms' ``p^H_b``
  (:func:`~pmedm_vb.latent.generative.household_probabilities`) against the
  engine's ``p_b`` (``tract_share_engine`` with ``g = h``) restricted to the
  household atoms and renormalized; the GQ atoms' ``p^G`` against the engine's
  with ``θ_P = 0`` and ``U = 0``, restricted to the GQ atoms. On the driver's
  kept block groups. Pass: max abs difference ≤ 1e-10.
* **G2** (L3): each layer drawn ``--draws`` times with its parents at
  replicate 0's truth, against its closed form:
  (a) housing units in every block group with ``A_b > 0`` (the functionals
  over the household atoms, the vacant count, and ``--combos`` random
  combinations of them, which test the covariance), closed form
  :func:`~pmedm_vb.latent.components.dirmult_moments` over the household and
  vacant atoms; (b) the GQ split, per block group, mean ``G_t/B_t`` and
  variance ``G_t (G_t + β)/(1 + β) (1/B_t)(1 − 1/B_t)``, leaving out each
  tract's last block group (a tract's block groups share one expected count,
  so fall in one bin, and their differences sum to exactly 0; the left-out
  count is fixed by the others, and the totals check covers it); (c) GQ persons in the
  block groups the truth gives some (the functionals over the GQ atoms and
  the combinations). Per layer and expected-count bin (the combinations
  their own group): the summed differences of the Monte Carlo means and
  variances from the closed form, with standard errors from
  ``--batches`` batches of the draws (batch means). Ruled: the bins from
  expected count 1 and the combinations (plan version 10; the lower bins
  reported: there the Monte Carlo variance of very skewed counts converges
  too slowly for a rule). Pass (plan version 12): every ruled |z| ≤ ``z*``,
  Bonferroni at a family-wise 5% over the run's ``k`` ruled z values (means
  and variances, every layer and setting), ``z* = Φ⁻¹(1 − 0.025/k)``; and
  every draw's totals exact (``A_b``; each tract's ``G_t``; ``G_b``).
  Reported beside it: the distinct household atoms per block group, the
  realized vacancy rates, and the share of a tract's GQ in its largest block
  group; and the concentration of ``p^H_b`` (effective number of household
  atoms ``1/Σ p²`` and the largest ``p``, quantiles over block groups) at the
  PUMA's ``p`` (``u_b = 0``), at the truth's ``u_b``, and at ``u_b = m τ_ref z_b``
  for one standard-normal ``z`` and ``m`` in ``TAU_SWEEP``.
* **G3** (L4 selection): ``--redraws`` samples of replicate 0's truth per
  setting. Exact: in every redraw each block group's selected housing units
  are ``⌊A_b/8⌋`` or ``⌈A_b/8⌉`` (a run of ``A_b`` in a 1-in-8 systematic
  sample) and its selected GQ persons ``⌊G_b/8⌋`` or ``⌈G_b/8⌉``. Ruled: the
  selected households and vacant units by block group, and GQ persons by
  tract × major type, against an eighth of their counts. Reported: each
  unit's selection rate.
* **G4** (L4 response and CAPI): the same redraws' design. Exact: the CAPI
  subsample is ``⌊U/3⌋`` or ``⌈U/3⌉`` of its universe ``U``, every subsampled
  vacant unit identified, no unsubsampled CAPI household interviewed. Ruled:
  the self-response, CAPI, completion and GQ response rates; by block group
  the interviewed households against ``occupied × (p_s + (1 − p_s) c/3)/8``,
  the identified vacant units against ``vacant/(3·8)``, the responding GQ
  persons against ``G_b × 0.74/8``, and the base-weighted housing units
  (``8 × factor``) against ``A_b`` (the base weight is unbiased).
  G3 and G4 pass as G2 (plan version 16): Bonferroni at family-wise 5% over
  the check's ruled z values (standard errors from the redraws, which are
  independent), and the exact checks exact. Both first check the simulator's
  rates against the step 6 code's.
* **G5** (L5 weights; plan version 17): ``--redraws`` samples of replicate
  0's truth per setting, each weighted with its 80 replicates; the redraws
  shared with G6. Pass: every control's relative gap ≤ 1e-8 over the redraws
  and replicates (the noninterview cells' totals, the framed tracts' housing
  units after step 3, the PUMA's housing units after steps 4 and 5, the
  household persons by band and the households, the PUMA's GQ persons by
  major type, and the tract × major type GQ cells with respondents in a type
  with no empty cell). Reported: the estimates' mean over redraws against the
  truth, by level and the truth's count bin from 1 (functionals; housing
  units and vacant units apart), with the z of the summed difference and per
  cell.
* **G6** (L5 replicates): by level and bin, ``E v̂`` against the redraws'
  variance of ``Ŷ`` (sums and quantiles over cells of the ratio) and the
  empirical ``ν = 2 (E v̂)² / Var(v̂)``; reported.
* **G7** (L6 publication; plan version 22): ``G7_DRAWS`` samples of
  replicate 0's truth per setting, the design. Exact (relative gap ≤ 1e-8):
  each table total against the sum of its leaves (tables whose published root
  is additive), B25002's total against occupied plus vacant, and the tracts'
  block-group cells against their block groups' sum; and every published
  cell estimated as zero has variance ``w·k`` (``k`` from
  ``census_data_sources.md`` §4's table, computed here apart from
  :func:`~pmedm_vb.latent.generative.k_value`), every other its replicate
  variance, and a zero estimate's replicate variance is 0. Reported: ``w``,
  the zero cells' share and the k-values by level.
* **G8** (L5–L6 against the real data; plan version 24): ``G8_DRAWS`` draws
  per setting, each a new population (replicates 1, 2, …) and one sample of
  it under the design. By block group and tract, the medians over areas of
  housing units' replicate variance over their estimate, over occupied
  units' replicate variance, vacant over occupied, and occupied's and
  vacant's over their estimates: the real B25002's (``vacancy.npz``) against
  the simulator's quantiles over draws. Reported.
* **V1** (L3 vacancy against the real data; plan version 24), on G8's draws:
  ``φ = Σ_b [(V_b − s A_b)² − v_b] / Σ_b s(1 − s) A_b`` over block groups
  (``V`` vacant, ``A`` housing units, ``v`` vacant's replicate variance,
  ``s = Σ V / Σ A``; 1 for a binomial spread), on the real B25002 and on
  each draw's estimates; the Dirichlet-multinomial's own value for the
  population alone, ``Σ A (A + α)/(1 + α) / Σ A`` with ``α = κ A / U_P``;
  and per block group ``z = (V_b − s A_b) / √(DM variance + v_b)``, its
  standard deviation and share beyond 2, real and simulated. Reported.
* **G9** (L5–L6: how much of the sample the published data reveal; plan
  version 30, §7.6): ``--g9-draws`` samples of replicate 0's truth per
  setting, the design; the published block-group cells (G7's), each
  block group's replicate covariance ``Σ̂ = (4/80) Σ_r (Y_r − Y)(Y_r − Y)'``,
  and, from the true sample, its squares-only part ``Σ_sq = Σ_i c_i² w_i²
  x_i x_i'`` (unit ``i``'s cells ``x_i``, full-sample weight ``w_i``, FPC
  factor ``c_i``) and the fixed-weight replicates' ``Σ_lin`` (the units'
  replicate factors, weights not rerun). By the true contributors (interviewed
  units in the cell): D1, household cells (0/1 over household atoms, none
  over GQ) with at most ``G9_SOLVE_MAX``: ``(Ŷ, v̂)`` solved for the
  self-response and CAPI contributors at the per-tract route weights and FPC
  factors of the true sample (an oracle), the nearest grid point with gaps
  relative to the observed values, against the truth, and whether ``Ŷ``
  alone allows one grid point only; with the spread of the households'
  weights about their tract's route mean. D2, ``v̂`` and ``Σ_lin``'s
  diagonal over ``Σ_sq``'s. O1, pairs of nonzero cells: shared (a unit in
  both) against ``Σ̂_jk`` above half the block group's smallest ``c²w²``,
  and ``Σ̂_jk`` and ``Σ_lin``'s over ``Σ_sq``'s on shared pairs. I1, the
  responding households whose atom is alone in its class of identical
  published cells, among all household atoms and among the block group's
  population. Reported.
* **R1** (the real small cells against the simulator's; plan version 32,
  §7.7): the real side the step 6 "all" problem's block-group cells with
  their Census replicate deviations (``sigma_l``), those with a published
  name (G7's) if 50 or more, else all; household cells (0/1 over the
  household units, none over GQ) from its ``X_B``. The simulated side
  ``--r1-draws`` samples of replicate 0's truth per setting, the design,
  G7's published block-group cells. Nonzero cells only. R1a: the real
  estimates' and replicate estimates' share of whole numbers, and the
  replicates' variance against the published. R1b: ``n_eff = Ŷ²/v̂``
  histograms, real and simulated, household and person cells. R1c: the
  cells with ``n_eff ≤ R1_SINGLE`` (apparent single contributors): their
  ``Ŷ``, and over their tract's median. R1d: the PUMS household weights over
  their median, and the simulated households' final weights. R1e: pairs of a
  block group's cells both with ``n_eff ≤ R1_PAIR``, their replicate
  correlation, real and simulated (the simulated split by whether the pair
  shares an interviewed unit). Reported.
* **R2** (are the weights readable from the published cells; plan version
  34, §7.8): R1's real side (:func:`real_blocks`) and ``--r2-draws``
  simulated samples per setting, the simulated estimates and replicates
  rounded to whole numbers as the real are (R1a); household cells, nonzero.
  Singles: cells with ``n_eff ≤ R1_SINGLE``. R2a/R2b: pairs of singles and
  their share with equal estimates, in one block group split by the
  replicate correlation (one household ``ρ ≥ R2_SAME``, two ``ρ < R2_DIFF``),
  in one tract across block groups, and across tracts (within a sample).
  R2c: cells with ``n_eff`` in ``R2_SUM`` whose estimate is the sum of two
  singles of two households in their block group (within 1; and the
  variance too, within ``R2_V_TOL``), against the same with the singles of a
  random block group of another tract. R2d: the singles' estimates over
  their tract's median; R2e: the household weights over their median (real:
  the PUMS's; simulated: the final weights); histograms in ratio bins.
  Reported.
* **C0, C1** (``--checks c``; coverage at the true parameters; plan version
  37, §7.10): per setting, ``--c-draws`` replicates, each a new population
  (with ``gq_addresses.npz``'s GQ restriction), sample and weights. C1 fits
  :mod:`~pmedm_vb.latent.frame_model` to the sample's estimates of the step 6
  default problem's cells with the zero rule (``Σ̂`` diagonal); C0 to the
  true counts in the same rows plus ``N(0, Σ̂)``. θ, τ, κ at the truth; the
  MAP of ``U``, its Laplace sd and ``--c-udraws`` draws; each block group's
  cell counts from the mixture of the conditional Gaussians given ``U`` and
  ``Y``, scored against the population (PIT for the 50% and 90% intervals,
  standardized error for the msse and ``|z| > 3``), by group (household-only
  cells; GQ cells in block groups that may and may not hold GQ) and by the
  truth's expected count. ``U``'s z over block groups with housing units.
  Reported against handoff §8's bands. Version 39: C1-avg fits C1's ``Ŷ``
  with ``v̄``, the raw replicate variances averaged over
  ``--c-avg-samples`` further independent samples of the population; D1
  scores C1's errors per published row against ``v̂``, ``v̄`` and the
  estimates' variance over those samples (no fitting). Version 40:
  C1-avg-noT as C1-avg with the tract rows that are sums of block-group
  cells given variance ``C_DROP`` (no information); C1-avg-cov-noT as
  C1-avg-noT with, per tract, the replicate covariance averaged over the
  further samples (rows never observed and the dropped rows diagonal;
  cross-tract covariance left out); D2 scores C1's errors summed within a
  table (per block group, per tract) and over a tract's block groups,
  against ``Σv̄`` and that averaged covariance (no fitting). ``--c-arms``:
  the arms fitted. Version 41: the -noT arms leave out every redundant
  cell's rows (``redundant_cells``: over the household atoms, a linear
  combination of the block-group cells and the cells before them), not only
  the tract cells with a block-group cell's column. Version 42: C0-avg-noT
  fits the true counts plus ``N(0, v̄)``, C1-flip-noT the true counts plus
  C1's errors with a random sign per row, both with C1-avg-noT's ``Σ``; the
  scores add the posterior sd over ``√v̄`` (the data's own sd). Version 43:
  D3 (C1's block-group errors against the truth's deviation from the prior
  mean) and D2 across the PUMA (errors summed over every block group or
  tract); ``--c-arms none`` runs the diagnostics alone. Version 44: D4, the
  posterior-mean error at the true ``U`` split into the part from the true
  counts and the part from C1's errors (real and sign-flipped). Version 45:
  C follows ``--fpc``, ``--full-response``, ``--weighting`` and ``--sort``
  (diagnostics, as for G5/G6), in every sample it draws. Version 46: D5,
  ``K e`` over the further samples' errors against sign-flipped and
  Gaussian errors (independent rows, or the averaged within-tract replicate
  covariance).
  G5's bias and G6 split the functionals' cells by whether the truth has GQ
  persons in them, and G5 lists the cells with the largest |z|. Diagnostics
  (reported, not the design): ``--fpc single`` uses one tract finite
  population correction for every housing unit, ``--fpc off`` none (the design:
  ``two``, the ACS's two-tier correction); ``--full-response`` interviews every selected unit,
  with no CAPI subsample, so only the 1-in-8 selection varies; ``--weighting
  no-rake`` leaves out L5's step 5 (the persons rake), ``--weighting base``
  steps 3–5 (base weights and the noninterview adjustment only); ``--sort
  tract`` sorts the frames by tract, then at random (the design: tract, block
  group, then at random).
"""

from __future__ import annotations

import json
import os
import time
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import step6_stage2 as drv

from pmedm_vb.data.cache import OFFLINE_ENV
from pmedm_vb.progress import write_text

BASIS = "kern100"
TAG = 901                    # the truth
TAG_G2 = 902                 # G2's draws
TAG_SWEEP = 903              # G2's report: the tau sweep's z
TAG_G3 = 904                 # G3's sample redraws
TAG_G4 = 905                 # G4's sample redraws
TAG_G5 = 906                 # G5 and G6's sample redraws (one set, shared)
TAG_G7 = 907                 # G7's samples
G7_DRAWS = 3                 # G7's samples per setting (its checks are exact)
TAG_G8 = 908                 # G8 and V1's populations and samples (one set, shared)
G8_DRAWS = 200               # G8 and V1's draws per setting (population and sample)
TAG_G9 = 909                 # G9's samples
TAU_SWEEP = (2.0, 1.0, 0.5, 0.25, 0.125, 0.1)
BINS = [-np.inf, 0.1, 1, 3, 10, 30, 100, 300, 1000, np.inf]
RULED_FROM = 1.0             # G2's bins ruled from this expected count (plan version 10)
FAMILY_ALPHA = 0.05          # G2's family-wise level, Bonferroni (plan version 12)
_G: dict = {}


# --------------------------------------------------------------------------
# Setup
# --------------------------------------------------------------------------


def setup(args) -> None:
    """The step 6 driver's setup, keeping its atoms, then the frame."""
    import pmedm_vb.latent.atoms as atoms_mod
    from pmedm_vb.assemble.allcells import table_leaves
    from pmedm_vb.latent.area import GQ_TABLE
    from pmedm_vb.latent.generative import Frame

    original = atoms_mod.load_atoms

    def keep_atoms(*a, **k):          # the driver's setup does not keep its atoms
        _G["data"] = a[0] if a else k["data"]
        _G["atoms"] = original(*a, **k)
        return _G["atoms"]

    atoms_mod.load_atoms = keep_atoms
    try:
        drv.setup(args)
    finally:
        atoms_mod.load_atoms = original
    s = drv._S
    # L6: whether each table's published root is the sum of its leaves
    from pmedm_vb.assemble.allcells import trees
    from pmedm_vb.embed.config import load_config

    _G["root_additive"] = {table: next(ln.additive for ln in lines if ln.name == s["root"][table])
                           for table, lines in trees(load_config(args.config).area).items()
                           if table in s["root"]}
    # h must be kern100: step 1's basis by name (its 102 columns are the two
    # group-quarters indicators and 100 kernels; the indicators are constant on
    # the household atoms, so they drop out of p^H)
    h = json.loads((args.step1 / "final" / "settings.json").read_text())["h"]
    if h != BASIS:
        raise SystemExit(f"step 1's h is {h}, not {BASIS}")
    tau_ref = float(json.loads((args.step3b / "tau_ref.json").read_text())[BASIS]["tau_ref"])
    with np.load(args.inputs / str(args.puma) / "vacancy.npz") as vz:
        if not np.array_equal(vz["bg_geoid"].astype(str),
                              np.array(s["area_template"].block_groups)):
            raise SystemExit("vacancy.npz's block groups are not the problem's")
        total, vacant = vz["bg_total_est"].astype(float), vz["bg_vacant_est"].astype(float)
    pdef = s["pdef"]
    gq_cols = table_leaves(pdef.tract_constraints, GQ_TABLE)
    G_tract = np.rint(np.maximum(pdef.Y_T[:, gq_cols].sum(axis=1), 0.0)).astype(np.int64)
    gq_ok, gq_note = gq_block_groups(args, s["bg_tract"], G_tract)
    frame = Frame(A=np.rint(np.maximum(total, 0.0)).astype(np.int64), G_tract=G_tract,
                  bg_tract=s["bg_tract"], vacancy=float(vacant.sum() / total.sum()),
                  gq_ok=gq_ok)
    unit_type = np.asarray(_G["atoms"].unit_type)
    logb = s["logb_zones"][:, 0]
    _G.update(frame=frame, tau_ref=tau_ref, unit_type=unit_type, logb=logb,
              log_base_hh=logb + np.asarray(s["H"] @ s["theta"], float).ravel(),
              hh=np.flatnonzero(unit_type == "household"),
              gq=np.flatnonzero(unit_type != "household"), gq_note=gq_note)
    print(f"GQ block groups (plan version 36): {gq_note}")


def gq_block_groups(args, bg_tract: np.ndarray, G_tract: np.ndarray) -> tuple[np.ndarray, dict]:
    """The block groups that may hold GQ persons (plan version 36): those
    with a GQ address in either snapshot of ``gq_addresses.npz``
    (``gq_address_inputs.py``); in a tract with GQ persons but no such block
    group, all of its block groups (counted in the note)."""
    s = drv._S
    with np.load(args.inputs / str(args.puma) / "gq_addresses.npz") as z:
        if not np.array_equal(z["bg_geoid"].astype(str),
                              np.array(s["area_template"].block_groups)):
            raise SystemExit("gq_addresses.npz's block groups are not the problem's")
        ok = (z["gq_2020"] > 0) | (z["gq_2024"] > 0)
    nT = G_tract.size
    has = np.bincount(bg_tract, weights=ok.astype(float), minlength=nT) > 0
    fallback = np.flatnonzero((G_tract > 0) & ~has)
    ok = ok | np.isin(bg_tract, fallback)
    gq_bg = np.bincount(bg_tract, weights=ok.astype(float), minlength=nT)
    note = {"block_groups": int(ok.size), "may_hold_gq": int(ok.sum()),
            "tracts_with_gq": int((G_tract > 0).sum()),
            "tracts_fallback_all": int(fallback.size),
            "gq_bgs_per_gq_tract": np.bincount(gq_bg[G_tract > 0].astype(int)).tolist()}
    return ok, note


def truth(c: float, m: float, k: int):
    from pmedm_vb.latent.generative import draw_population

    s, g, args = drv._S, _G, drv._S["args"]
    rng = np.random.default_rng([args.seed, TAG, round(c * 1000), round(m * 1000), k])
    return draw_population(g["frame"], g["log_base_hh"], s["H"], m * g["tau_ref"], g["logb"],
                           g["unit_type"], c * s["n_A"], rng)


# --------------------------------------------------------------------------
# G1
# --------------------------------------------------------------------------


def engine(theta):
    from pmedm_vb.latent.tract_shares import (
        diagonal_sigma,
        drop_block_groups,
        tract_share_engine,
        with_tables,
    )

    s = drv._S
    tmp = s["area_template"]
    area = drop_block_groups(with_tables(tmp, tmp.Y, diagonal_sigma(np.ones(tmp.Y.size), 1.0),
                                         tmp.households, tmp.gq), s["keep"])
    return tract_share_engine(area, s["H"], theta, s["H"], s["logb_zones"], s["pairs"],
                              float(s["N_int"][s["keep"]].sum()), float(s["n_A"]))


def g1(out, settings, args):
    from pmedm_vb.latent.generative import gq_probabilities, household_probabilities

    s, g = drv._S, _G
    keep, hh, gq = s["keep"], g["hh"], g["gq"]
    K = s["H"].shape[1]
    out("=== G1: the distributions over atoms (the simulator's against the engine's) ===")
    eng = engine(s["theta"])
    worst = 0.0
    for c, m in settings:
        for k in range(args.replicates):
            U = truth(c, m, k).U[keep]
            P_dgp = household_probabilities(g["log_base_hh"], s["H"], U, hh)
            P_eng = eng.probabilities(np.zeros(K), U)[hh]
            P_eng /= P_eng.sum(axis=0)[None, :]
            d = float(np.abs(P_dgp - P_eng).max())
            worst = max(worst, d)
            out(f"  c{c:g}-t{m:g} replicate {k}: households, max |p diff| {d:.3g}")
    pG = gq_probabilities(g["logb"], gq)
    P0 = engine(np.zeros_like(s["theta"])).probabilities(np.zeros(K), np.zeros((int(keep.sum()), K)))
    P0 = P0[gq] / P0[gq].sum(axis=0)[None, :]
    d = float(np.abs(P0 - pG[:, None]).max())
    worst = max(worst, d)
    out(f"  GQ (no tilt): max |p diff| {d:.3g}")
    out(f"G1 {'PASS' if worst <= 1e-10 else 'FAIL'} (max |p diff| {worst:.3g})")


# --------------------------------------------------------------------------
# G2
# --------------------------------------------------------------------------


def batch_stats(vals: np.ndarray, batches: int) -> tuple[np.ndarray, np.ndarray]:
    """``(means, variances)``, each ``(batches × F)``: per batch of the draws
    (rows), the mean and the variance (divisor ``n − 1``)."""
    parts = np.array_split(vals, batches, axis=0)
    return (np.stack([p.mean(axis=0) for p in parts]),
            np.stack([p.var(axis=0, ddof=1) for p in parts]))


class Pool:
    """Cells of one layer: closed-form mean and variance, the batches' means
    and variances, a group label (an expected-count bin or ``combination``)."""

    def __init__(self):
        self.frames = []

    def add(self, mean, var, bmeans, bvars, group=None):
        mean, var = np.asarray(mean, float), np.asarray(var, float)
        if group is None:
            cut = pd.cut(mean, BINS, right=False)
            grp = np.asarray(cut.astype(str), object)
            ruled = np.asarray([iv.left >= RULED_FROM for iv in cut], bool)
        else:
            grp = np.full(mean.size, group, dtype=object)
            ruled = np.ones(mean.size, bool)
        self.frames.append((grp, mean, var, bmeans, bvars, ruled))

    def table(self) -> pd.DataFrame:
        grp = np.concatenate([f[0] for f in self.frames])
        mean = np.concatenate([f[1] for f in self.frames])
        var = np.concatenate([f[2] for f in self.frames])
        bm = np.concatenate([f[3] for f in self.frames], axis=1)
        bv = np.concatenate([f[4] for f in self.frames], axis=1)
        ruled = np.concatenate([f[5] for f in self.frames])
        rows = []
        for name in pd.unique(grp):
            sel = grp == name
            nb = bm.shape[0]
            dm = (bm[:, sel] - mean[sel][None, :]).sum(axis=1)
            dv = (bv[:, sel] - var[sel][None, :]).sum(axis=1)
            se_m, se_v = dm.std(ddof=1) / np.sqrt(nb), dv.std(ddof=1) / np.sqrt(nb)
            sm, sv = float(mean[sel].sum()), float(var[sel].sum())
            rows.append({
                "group": name, "ruled": bool(ruled[sel][0]), "cells": int(sel.sum()),
                "mean_ratio": (sm + dm.mean()) / sm if sm != 0 else np.nan,
                "z_mean": dm.mean() / se_m if se_m > 0 else (0.0 if dm.mean() == 0 else np.inf),
                "var_ratio": (sv + dv.mean()) / sv if sv > 0 else np.nan,
                "z_var": dv.mean() / se_v if se_v > 0 else (0.0 if dv.mean() == 0 else np.inf)})
        return pd.DataFrame(rows).set_index("group")


def g2(out, settings, args):
    from pmedm_vb.latent.components import dirmult_moments
    from pmedm_vb.latent.generative import (
        dirmult,
        draw_housing_units,
        gq_probabilities,
        household_probabilities,
        split_gq,
        unit_concentration,
    )

    s, g = drv._S, _G
    frame, hh, gq = g["frame"], g["hh"], g["gq"]
    Gf = s["fs"].fun.G.tocsr()
    F = Gf.shape[1]
    out("=== G2: the population, each layer against its closed form ===")
    out(f"  frame: {frame.B} block groups ({int((frame.A > 0).sum())} with housing units), "
        f"{frame.G_tract.size} tracts; housing units {int(frame.A.sum())}, vacancy rate "
        f"{frame.vacancy:.4f}; GQ persons {int(frame.G_tract.sum())} in "
        f"{int((frame.G_tract > 0).sum())} tracts; beta {frame.beta}; atoms {hh.size} household, "
        f"{gq.size} GQ; functionals {F}; tau_ref ({BASIS}) {g['tau_ref']:.4f}")
    exact_all, ruled_z = True, []            # the verdict, after every setting
    sweep_done = False                      # the concentration report, once (it has no c)
    for c, m in settings:
        tag = f"c{c:g}-t{m:g}"
        rng = np.random.default_rng([args.seed, TAG_G2, round(c * 1000), round(m * 1000)])
        pop = truth(c, m, 0)
        a = unit_concentration(frame, c * s["n_A"])
        W = rng.standard_normal((F, args.combos))
        # (a) housing units: the household atoms' functionals, the vacant
        # count and the combinations; the vacant atom last
        G_hh = sp.vstack([Gf[hh], sp.csr_matrix((1, F))]).tocsr()
        G_ext = sp.hstack([G_hh, sp.csr_matrix(np.r_[np.zeros(hh.size), 1.0][:, None])]).tocsr()
        C_ext = np.asarray(G_ext @ np.vstack([W, np.zeros((1, args.combos))]))
        P = household_probabilities(g["log_base_hh"], s["H"], pop.U, hh)
        pool_a, exact_a = Pool(), True
        for b in np.flatnonzero(frame.A > 0):
            P_ext = np.append((1 - frame.vacancy) * P[:, b], frame.vacancy)[:, None]
            alpha = a * frame.A[b]
            mean, var = dirmult_moments(P_ext, np.array([frame.A[b]]), np.array([alpha]), G_ext)
            cm, cv = dirmult_moments(P_ext, np.array([frame.A[b]]), np.array([alpha]),
                                     sp.csr_matrix(C_ext))
            vals = np.empty((args.draws, G_ext.shape[1] + args.combos))
            for r in range(args.draws):
                x, v = draw_housing_units(frame.A[b], alpha, P[:, b], frame.vacancy, rng)
                exact_a &= int(x.sum()) + v == frame.A[b]
                nz = np.flatnonzero(x)
                full = np.append(x[nz], v)
                idx = np.append(nz, hh.size)
                vals[r, :G_ext.shape[1]] = G_ext[idx].T @ full
                vals[r, G_ext.shape[1]:] = C_ext[idx].T @ full
            bm, bv = batch_stats(vals, args.batches)
            nf = G_ext.shape[1]
            pool_a.add(mean[0], var[0], bm[:, :nf], bv[:, :nf])
            pool_a.add(cm[0], cv[0], bm[:, nf:], bv[:, nf:], group="combination")
        # (b) the GQ split
        splits = np.stack([split_gq(frame, rng) for _ in range(args.draws)])
        exact_b = all(np.array_equal(np.bincount(frame.bg_tract, weights=row,
                                                 minlength=frame.G_tract.size), frame.G_tract)
                      for row in splits)
        Bt = np.bincount(frame.bg_tract, minlength=frame.G_tract.size)[frame.bg_tract]
        Gt = frame.G_tract[frame.bg_tract].astype(float)
        last = np.zeros(frame.B, bool)           # each tract's last block group
        last[[np.flatnonzero(frame.bg_tract == t)[-1] for t in np.unique(frame.bg_tract)]] = True
        sel = (Gt > 0) & ~last
        mean_b = Gt / Bt
        var_b = Gt * (Gt + frame.beta) / (1 + frame.beta) * (1 / Bt) * (1 - 1 / Bt)
        bm, bv = batch_stats(splits[:, sel].astype(float), args.batches)
        pool_b = Pool()
        pool_b.add(mean_b[sel], var_b[sel], bm, bv)
        # (c) GQ persons in the truth's block groups with some
        pG = gq_probabilities(g["logb"], gq)
        G_gq = Gf[gq]
        C_gq = np.asarray(G_gq @ W)
        pool_c, exact_c = Pool(), True
        for b in np.flatnonzero(pop.gq_b > 0):
            n_b = int(pop.gq_b[b])
            alpha = a * n_b
            mean, var = dirmult_moments(pG[:, None], np.array([n_b]), np.array([alpha]), G_gq)
            cm, cv = dirmult_moments(pG[:, None], np.array([n_b]), np.array([alpha]),
                                     sp.csr_matrix(C_gq))
            vals = np.empty((args.draws, F + args.combos))
            for r in range(args.draws):
                x = dirmult(n_b, alpha, pG, rng)
                exact_c &= int(x.sum()) == n_b
                nz = np.flatnonzero(x)
                vals[r, :F] = G_gq[nz].T @ x[nz]
                vals[r, F:] = C_gq[nz].T @ x[nz]
            bm, bv = batch_stats(vals, args.batches)
            pool_c.add(mean[0], var[0], bm[:, :F], bv[:, :F])
            pool_c.add(cm[0], cv[0], bm[:, F:], bv[:, F:], group="combination")
        out()
        out(f"--- {tag} (replicate 0's truth; {args.draws} draws, {args.batches} batches; "
            "z = the summed differences over their batch standard error) ---")
        for name, pool, exact in (("(a) housing units", pool_a, exact_a),
                                  ("(b) GQ split", pool_b, exact_b),
                                  ("(c) GQ persons", pool_c, exact_c)):
            if not pool.frames:
                out(f"{name}: no cells")
                continue
            t = pool.table()
            exact_all &= bool(exact)
            for grp, row in t[t["ruled"]].iterrows():
                for stat in ("z_mean", "z_var"):
                    ruled_z.append((f"{tag} {name} {grp} {stat}", float(row[stat])))
            out(f"{name}: totals exact: {exact}")
            out(t.round(4).to_string())
        # reported
        distinct = np.diff(pop.households.indptr)
        occ = pop.occupied
        live = frame.A > 0
        rate = pop.vacant[live] / frame.A[live]
        q = [0, 0.1, 0.5, 0.9, 1]
        out("reported (replicate 0's truth):")
        out(f"  distinct household atoms over households, by block group (quantiles {q}): "
            f"{np.round(np.quantile(distinct[occ > 0] / occ[occ > 0], q), 3).tolist()}")
        out(f"  vacancy rate by block group (quantiles): "
            f"{np.round(np.quantile(rate, q), 3).tolist()} (PUMA {frame.vacancy:.3f})")
        tracts = np.flatnonzero(frame.G_tract > 0)
        big = [pop.gq_b[frame.bg_tract == t].max() / frame.G_tract[t] for t in tracts]
        out(f"  share of a tract's GQ in its largest block group (quantiles over "
            f"{tracts.size} tracts): {np.round(np.quantile(big, q), 3).tolist()}")
        if not sweep_done:
            concentration(out, P[:, live], pop.U, live, m)
            sweep_done = True
    family_verdict(out, "G2", ruled_z, exact_all,
                   f"bins from expected count {RULED_FROM:g} and the combinations; means and "
                   "variances; every layer and setting")


def family_verdict(out, check: str, ruled_z: list, exact: bool, what: str) -> bool:
    """Bonferroni at family-wise ``FAMILY_ALPHA`` over a check's ruled z
    values (plan versions 12 and 16), and its exact checks."""
    from scipy.stats import norm

    k = len(ruled_z)
    z_star = float(norm.isf(FAMILY_ALPHA / (2 * k)))
    vals = np.array([z for _, z in ruled_z])
    bad = [(lab, z) for lab, z in ruled_z if not abs(z) <= z_star]     # NaN counts as bad
    worst = max(ruled_z, key=lambda x: abs(x[1]) if np.isfinite(x[1]) else np.inf)
    out()
    out(f"{check}: {k} ruled z values ({what}); Bonferroni at family-wise {FAMILY_ALPHA:g}: "
        f"z* = {z_star:.3f}; largest |z| {abs(worst[1]):.3f} ({worst[0]}); "
        f"|z| > 3: {int((np.abs(vals) > 3).sum())}")
    for lab, z in bad:
        out(f"  over z*: {lab} = {z:.3f}")
    verdict = not bad and bool(exact)
    out(f"{check} {'PASS' if verdict else 'FAIL'} (every ruled |z| <= z* and the exact checks "
        "exact)")
    return verdict


# --------------------------------------------------------------------------
# G3, G4: the sample (L4)
# --------------------------------------------------------------------------


def redraw_z(vals: np.ndarray, expected: np.ndarray) -> np.ndarray:
    """Per column: (mean over the redraws − expected) over its standard error
    (the redraws are independent); 0 where both the spread and the gap are 0."""
    vals = np.asarray(vals, float)
    gap = vals.mean(axis=0) - np.asarray(expected, float)
    se = vals.std(axis=0, ddof=1) / np.sqrt(vals.shape[0])
    with np.errstate(divide="ignore", invalid="ignore"):
        z = gap / se
    z[(se == 0) & np.isclose(gap, 0.0)] = 0.0
    return z


def check_rates(out) -> bool:
    """The simulator's L4 rates against the step 6 code's."""
    import pmedm_vb.latent.generative as L
    try:
        from pmedm_vb.latent import block_groups as bgm
        from pmedm_vb.latent.calibration import PI
    except ImportError as err:                          # their modules import torch
        out(f"  rates against the step 6 code's: not checked ({err})")
        return True
    ok = (L.PI == PI and L.SELF_RESPONSE == bgm.SELF_RESPONSE and L.CAPI_RATE == bgm.CAPI_RATE
          and L.CAPI_COMPLETION == bgm.CAPI_COMPLETION and L.GQ_RESPONSE == bgm.GQ_RESPONSE)
    out(f"  rates against the step 6 code's: {'equal' if ok else 'DIFFER'}")
    return ok


def summarize(out, label: str, z: np.ndarray, mean: np.ndarray, expected: np.ndarray) -> None:
    out(f"  {label}: {z.size} cells; sum of means over sum expected "
        f"{mean.sum() / expected.sum():.4f}; largest |z| {np.nanmax(np.abs(z)):.3f}")


def g3(out, settings, args) -> None:
    """G3 (module notes)."""
    from pmedm_vb.latent.generative import PI, draw_sample, frame_units

    g = _G
    frame, unit_type = g["frame"], np.asarray(g["unit_type"])
    out("=== G3: the selection (two frames, systematic 1-in-8) ===")
    ok_rates = check_rates(out)
    step = round(1 / PI)
    exact_all, ruled_z = ok_rates, []
    nT = frame.G_tract.size
    for c, m in settings:
        tag = f"c{c:g}-t{m:g}"
        pop = truth(c, m, 0)
        units = frame_units(pop)
        rng = np.random.default_rng([drv._S["args"].seed, TAG_G3, round(c * 1000), round(m * 1000)])
        A = np.bincount(units.hu_bg, minlength=frame.B)
        Gb = np.bincount(units.gq_bg, minlength=frame.B)
        occ, vac = pop.occupied, pop.vacant
        inst = unit_type[units.gq_atom] == "institutional"
        gq_cells = frame.bg_tract[units.gq_bg] * 2 + inst          # tract × major type
        gq_tot = np.bincount(gq_cells, minlength=2 * nT)
        R = args.redraws
        hh_sel, vac_sel = np.empty((R, frame.B)), np.empty((R, frame.B))
        gq_sel = np.empty((R, 2 * nT))
        unit_hu, unit_gq = np.zeros(units.hu_bg.size), np.zeros(units.gq_bg.size)
        exact = True
        for r in range(R):
            smp = draw_sample(units, frame.bg_tract, rng)
            bg = units.hu_bg[smp.hu]
            n_b = np.bincount(bg, minlength=frame.B)
            gq_b = np.bincount(units.gq_bg[smp.gq], minlength=frame.B)
            exact &= bool(np.all((n_b == A // step) | (n_b == -(-A // step)))
                          and np.all((gq_b == Gb // step) | (gq_b == -(-Gb // step))))
            is_vac = units.hu_atom[smp.hu] < 0
            hh_sel[r] = np.bincount(bg[~is_vac], minlength=frame.B)
            vac_sel[r] = np.bincount(bg[is_vac], minlength=frame.B)
            gq_sel[r] = np.bincount(gq_cells[smp.gq], minlength=2 * nT)
            unit_hu[smp.hu] += 1
            unit_gq[smp.gq] += 1
        exact_all &= exact
        out()
        out(f"--- {tag} (replicate 0's truth; {R} redraws; {units.hu_bg.size} housing units, "
            f"{units.gq_bg.size} GQ persons) ---")
        out(f"  each block group's selected housing units and GQ persons floor or ceil of "
            f"its count/{step} in every redraw: {exact}")
        for label, vals, total, live in (
                ("selected households by block group", hh_sel, occ, occ > 0),
                ("selected vacant units by block group", vac_sel, vac, vac > 0),
                ("selected GQ persons by tract x major type", gq_sel, gq_tot, gq_tot > 0)):
            z = redraw_z(vals[:, live], total[live] / step)
            summarize(out, label, z, vals[:, live].mean(axis=0), total[live] / step)
            ruled_z += [(f"{tag} {label} {j}", float(v)) for j, v in zip(np.flatnonzero(live), z)]
        for label, cnt in (("housing units", unit_hu), ("GQ persons", unit_gq)):
            rate = cnt / R
            zu = (rate - PI) / np.sqrt(PI * (1 - PI) / R)
            out(f"  reported: each {label[:-1]}'s selection rate: mean {rate.mean():.5f}, range "
                f"[{rate.min():.4f}, {rate.max():.4f}]; its z: mean {zu.mean():.3f}, sd "
                f"{zu.std():.3f}, share |z| > 3 {np.mean(np.abs(zu) > 3):.4f} (0.0027 if normal)")
    family_verdict(out, "G3", ruled_z, exact_all,
                   "selected households and vacant units by block group, GQ persons by tract x "
                   "major type; every setting")


def g4(out, settings, args) -> None:
    """G4 (module notes)."""
    from pmedm_vb.latent.generative import (
        CAPI_COMPLETION,
        CAPI_RATE,
        GQ_RESPONSE,
        PI,
        SELF_RESPONSE,
        draw_sample,
        frame_units,
    )

    frame = _G["frame"]
    out("=== G4: response and the CAPI subsample ===")
    ok_rates = check_rates(out)
    step, capi_step = round(1 / PI), round(1 / CAPI_RATE)
    interview = SELF_RESPONSE + (1 - SELF_RESPONSE) * CAPI_RATE * CAPI_COMPLETION
    exact_all, ruled_z = ok_rates, []
    for c, m in settings:
        tag = f"c{c:g}-t{m:g}"
        pop = truth(c, m, 0)
        units = frame_units(pop)
        rng = np.random.default_rng([drv._S["args"].seed, TAG_G4, round(c * 1000), round(m * 1000)])
        A = np.bincount(units.hu_bg, minlength=frame.B)
        occ, vac = pop.occupied, pop.vacant
        Gb = np.bincount(units.gq_bg, minlength=frame.B)
        R = args.redraws
        rates = np.empty((R, 4))                 # self-response, CAPI share, completion, GQ
        hh_int, vac_id = np.empty((R, frame.B)), np.empty((R, frame.B))
        gq_resp, base_hu = np.empty((R, frame.B)), np.empty((R, frame.B))
        exact = True
        for r in range(R):
            smp = draw_sample(units, frame.bg_tract, rng)
            bg = units.hu_bg[smp.hu]
            is_vac = units.hu_atom[smp.hu] < 0
            is_hh = ~is_vac
            universe = int((~smp.self_resp).sum())
            k = int(smp.in_capi.sum())
            exact &= k in (universe // capi_step, -(-universe // capi_step))
            exact &= bool(np.all(smp.interviewed[smp.in_capi & is_vac]))
            exact &= not np.any(smp.interviewed[is_hh & ~smp.self_resp & ~smp.in_capi])
            sub_hh = smp.in_capi & is_hh
            rates[r] = [smp.self_resp[is_hh].mean(), k / universe,
                        smp.interviewed[sub_hh].mean(), smp.gq_resp.mean()]
            hh_int[r] = np.bincount(bg[is_hh & smp.interviewed], minlength=frame.B)
            vac_id[r] = np.bincount(bg[is_vac & smp.interviewed], minlength=frame.B)
            gq_resp[r] = np.bincount(units.gq_bg[smp.gq[smp.gq_resp]], minlength=frame.B)
            base_hu[r] = np.bincount(bg, weights=step * smp.ssf, minlength=frame.B)
        exact_all &= exact
        out()
        out(f"--- {tag} (replicate 0's truth; {R} redraws) ---")
        out(f"  the CAPI subsample floor or ceil of the universe/{capi_step}, every subsampled "
            f"vacant unit identified, no unsubsampled CAPI household interviewed: {exact}")
        names = ["self-response among selected households", "CAPI share of the universe",
                 "completion among subsampled households", "response among selected GQ persons"]
        target = np.array([SELF_RESPONSE, CAPI_RATE, CAPI_COMPLETION, GQ_RESPONSE])
        z = redraw_z(rates, target)
        for name, mean, t, zz in zip(names, rates.mean(axis=0), target, z):
            out(f"  {name}: {mean:.5f} (expected {t:.5f}), z {zz:.3f}")
            ruled_z.append((f"{tag} {name}", float(zz)))
        for label, vals, expected, live in (
                ("interviewed households by block group", hh_int, occ * interview / step, occ > 0),
                ("identified vacant units by block group", vac_id, vac * CAPI_RATE / step,
                 vac > 0),
                ("responding GQ persons by block group", gq_resp, Gb * GQ_RESPONSE / step, Gb > 0),
                ("base-weighted housing units (8 x factor) by block group", base_hu, A.astype(float),
                 A > 0)):
            zz = redraw_z(vals[:, live], expected[live])
            summarize(out, label, zz, vals[:, live].mean(axis=0), expected[live])
            ruled_z += [(f"{tag} {label} {j}", float(v)) for j, v in zip(np.flatnonzero(live), zz)]
    family_verdict(out, "G4", ruled_z, exact_all,
                   "the four rates, and by block group interviewed households, identified vacant "
                   "units, responding GQ persons and base-weighted housing units; every setting")



# --------------------------------------------------------------------------
# G5, G6: the weights and the replicate variances (L5)
# --------------------------------------------------------------------------

_REDRAWS: dict = {}


def weighting_inputs():
    """Per atom: the six sex × age bands (``calibration_variables``' columns
    3–8) and the institutional flag; checked against the unit types."""
    from pmedm_vb.latent.calibration import calibration_variables

    g = _G
    if "bands" not in g:
        M = g["unit_type"].size
        X, names = calibration_variables(g["data"], np.arange(M))
        hh = g["unit_type"] == "household"
        if not (np.array_equal(X[:, 0] > 0, hh) and np.array_equal(X[:, 1] > 0, ~hh)):
            raise SystemExit("calibration_variables' unit flags disagree with the unit types")
        g["bands"], g["band_names"] = X[:, 2:], names[2:]
        g["institutional"] = g["unit_type"] == "institutional"
    return g["bands"], g["institutional"]


def redraws(c: float, m: float, args) -> dict:
    """Replicate 0's truth at ``(c, m)``, ``--redraws`` samples of it, each
    weighted with its replicates (L5); per redraw the estimates as float32.
    Cached: G5 and G6 share them."""
    from pmedm_vb.latent.generative import (
        controls,
        draw_sample,
        estimate,
        frame_units,
        weight,
    )

    key = (c, m)
    if key in _REDRAWS:
        return _REDRAWS[key]
    _REDRAWS.clear()                                    # one setting at a time
    g, s = _G, drv._S
    frame = g["frame"]
    bands, inst = weighting_inputs()
    G = s["fs"].fun.G.tocsr()
    pop = truth(c, m, 0)
    units = frame_units(pop)
    ctl = controls(pop, units, frame, bands, inst)
    counts = pop.counts()
    Y_B = np.column_stack([np.asarray((counts @ G).todense()), frame.A, pop.vacant]).astype(float)
    Y_T = np.zeros((frame.G_tract.size, Y_B.shape[1]))
    np.add.at(Y_T, frame.bg_tract, Y_B)
    Y_B_gq = np.column_stack([np.asarray((pop.gq @ G).todense()), np.zeros((frame.B, 2))])
    Y_T_gq = np.zeros_like(Y_T)
    np.add.at(Y_T_gq, frame.bg_tract, Y_B_gq)
    rng = np.random.default_rng([args.seed, TAG_G5, round(c * 1000), round(m * 1000)])
    R = args.redraws
    design = ({"capi_rate": 1.0, "capi_completion": 1.0, "gq_response": 1.0}
              if args.full_response else {})
    est = {k: np.empty((R,) + shape, np.float32) for k, shape in
           (("Y_B", Y_B.shape), ("v_B", Y_B.shape), ("Y_T", Y_T.shape), ("v_T", Y_T.shape))}
    gaps, methods, info0 = {}, {}, []
    for r in range(R):
        smp = draw_sample(units, frame.bg_tract, rng, sort_block_group=args.sort == "bg",
                          **design)
        W = weight(units, smp, frame, ctl, bands, inst, fpc=args.fpc, steps=args.weighting)
        e = estimate(units, smp, W, G, frame)
        for k, arr in est.items():
            arr[r] = getattr(e, k)
        for k, v in W.info["gaps"].items():
            gaps[k] = max(gaps.get(k, 0.0), v)
        for k, v in W.info["rake_methods"].items():
            methods[k] = methods.get(k, 0) + v
        info0.append(W.info)
    _REDRAWS[key] = {"est": est, "Y_B": Y_B, "Y_T": Y_T, "Y_B_gq": Y_B_gq, "Y_T_gq": Y_T_gq,
                     "gaps": gaps, "methods": methods, "info": info0, "ctl": ctl, "pop": pop}
    return _REDRAWS[key]


def g5(out, settings, args) -> None:
    """G5 (module notes)."""
    out("=== G5: the weights (L5): controls, and the estimates against the truth ===")
    worst_all = 0.0
    q = [0, 0.1, 0.5, 0.9, 1]
    for c, m in settings:
        tag = f"c{c:g}-t{m:g}"
        d = redraws(c, m, args)
        R = args.redraws
        info = d["info"]
        out()
        out(f"--- {tag} (replicate 0's truth; {R} redraws, each with "
            f"{info[0]['replicates']} replicates) ---")
        out(f"  noninterview cells (quantiles over redraws): "
            f"{np.quantile([i['noninterview_cells'] for i in info], q).tolist()}; framed tracts "
            f"{info[0]['framed_tracts']} of {_G['frame'].G_tract.size}")
        out(f"  GQ: tract x major type cells with persons but no respondent (quantiles): "
            f"{np.quantile([i['gq_empty_cells'] for i in info], q).tolist()}; their persons "
            f"{np.quantile([i['gq_in_empty_cells'] for i in info], q).tolist()} of "
            f"{d['ctl'].gq_cell.sum():.0f}; redraws with a type without respondents: "
            f"{sum(i['gq_type_spread'] for i in info)}")
        out(f"  rake methods (full sample and replicates): {d['methods']}; negative weights: "
            f"{sum(i['negative_weights'] for i in info)}")
        gmin = min(i["household_g"][0] for i in info)
        gmax = max(i["household_g"][1] for i in info)
        out(f"  households' final over base weight: [{gmin:.3f}, {gmax:.3f}]")
        out("  controls, largest relative gap over redraws and replicates:")
        for k, v in d["gaps"].items():
            out(f"    {k}: {v:.3g}")
            worst_all = max(worst_all, v)
        for level in ("B", "T"):
            Yhat = d["est"][f"Y_{level}"].astype(float)
            bias_table(out, "block groups" if level == "B" else "tracts", Yhat, d[f"Y_{level}"],
                       d[f"Y_{level}_gq"], R)
    out()
    out(f"G5 {'PASS' if worst_all <= 1e-8 else 'FAIL'} (every control's relative gap "
        f"<= 1e-8; largest {worst_all:.3g}); the bias reported")


def cell_groups(Y: np.ndarray, Y_gq: np.ndarray):
    """``(name, mask)`` over the cells ``(areas × (F + 2))``: the functionals
    by the truth's count bin (from 1), apart for cells with no GQ person in
    the truth (``household only``) and with some (``with GQ``); then housing
    units and vacant units."""
    F = Y.shape[1] - 2
    cut = pd.cut(Y[:, :F].ravel(), BINS, right=False)
    codes = np.asarray(cut.codes).reshape(Y[:, :F].shape)
    pad = np.zeros((Y.shape[0], 2), bool)
    for kind, has in (("household only", Y_gq[:, :F] == 0), ("with GQ", Y_gq[:, :F] > 0)):
        for j, iv in enumerate(cut.categories):
            sel = (codes == j) & has
            if sel.any() and iv.left >= RULED_FROM:
                yield f"{kind} {iv}", np.hstack([sel, pad])
    for k, name in ((F, "housing units"), (F + 1, "vacant units")):
        sel = np.zeros(Y.shape, bool)
        sel[:, k] = True
        yield name, sel


def bias_table(out, label: str, Yhat: np.ndarray, Y: np.ndarray, Y_gq: np.ndarray, R: int,
               top: int = 10) -> None:
    """The estimates' mean over redraws against the truth, by group
    (:func:`cell_groups`), and the ``top`` cells by |z|."""
    names = list(drv._S["fs"].fun.names) + ["housing units", "vacant units"]
    rows, index = [], []
    for name, sel in cell_groups(Y, Y_gq):
        est, tru = Yhat[:, sel], Y[sel]
        diff = (est - tru[None]).sum(axis=1)
        se = diff.std(ddof=1) / np.sqrt(R)
        zc = redraw_z(est, tru)
        rows.append({"cells": int(tru.size), "truth": float(tru.sum()),
                     "mean_ratio": float(est.mean(axis=0).sum() / tru.sum()),
                     "z_sum": float(diff.mean() / se) if se > 0 else 0.0,
                     "cell_|z|>3": float(np.mean(np.abs(zc[np.isfinite(zc)]) > 3)),
                     "cell_max_|z|": float(np.nanmax(np.abs(zc)))})
        index.append(name)
    out(f"  {label}: the estimates' mean over redraws against the truth (z from the "
        f"redraws; cells with truth from {RULED_FROM:g}; reported)")
    out(pd.DataFrame(rows, index=index).round(4).to_string())
    live = Y >= RULED_FROM
    z = np.where(live, redraw_z(Yhat.reshape(R, -1), Y.ravel()).reshape(Y.shape), 0.0)
    z = np.nan_to_num(z, nan=0.0, posinf=np.inf, neginf=-np.inf)
    order = np.argsort(-np.abs(z), axis=None)[:top]
    out(f"  {label}: the {top} cells with the largest |z|")
    tab = []
    for flat in order:
        a, k = np.unravel_index(flat, Y.shape)
        e = Yhat[:, a, k]
        tab.append({"area": int(a), "functional": names[k], "truth": float(Y[a, k]),
                    "GQ share": float(Y_gq[a, k] / Y[a, k]) if Y[a, k] else np.nan,
                    "mean": float(e.mean()), "sd": float(e.std(ddof=1)),
                    "z": float(z[a, k])})
    out(pd.DataFrame(tab).round(4).to_string(index=False))


def g6(out, settings, args) -> None:
    """G6 (module notes)."""
    out("=== G6: the replicate variances against the redraws' variance (L5) ===")
    q = [0.1, 0.25, 0.5, 0.75, 0.9]
    for c, m in settings:
        tag = f"c{c:g}-t{m:g}"
        d = redraws(c, m, args)
        R = args.redraws
        out()
        out(f"--- {tag} (replicate 0's truth; {R} redraws) ---")
        for level in ("B", "T"):
            Yhat = d["est"][f"Y_{level}"].astype(float)
            v = d["est"][f"v_{level}"].astype(float)
            Y = d[f"Y_{level}"]
            var = Yhat.var(axis=0, ddof=1)
            ev = v.mean(axis=0)
            vv = v.var(axis=0, ddof=1)
            rows, index = [], []
            for name, sel in cell_groups(Y, d[f"Y_{level}_gq"]):
                index.append(name)
                V, E, VV = var[sel], ev[sel], vv[sel]
                live = V > 0
                ratio = E[live] / V[live]
                with np.errstate(divide="ignore", invalid="ignore"):
                    nu = np.where(VV[live] > 0, 2 * E[live] ** 2 / VV[live], np.nan)
                rq = np.quantile(ratio, q) if ratio.size else np.full(len(q), np.nan)
                nq = np.nanquantile(nu, q) if np.isfinite(nu).any() else np.full(len(q), np.nan)
                rows.append({"cells": int(live.sum()),
                             "sum_Ev/sum_Var": float(E[live].sum() / V[live].sum()) if live.any()
                             else np.nan,
                             **{f"ratio_q{p:g}": float(x) for p, x in zip(q, rq)},
                             **{f"nu_q{p:g}": float(x) for p, x in zip(q, nq)}})
            out(f"  {'block groups' if level == 'B' else 'tracts'}: E v-hat over Var(Y-hat) "
                "(over the redraws), and nu = 2 (E v-hat)^2 / Var(v-hat); quantiles over cells "
                "with Var > 0; reported")
            out(pd.DataFrame(rows, index=index).round(3).to_string())


# --------------------------------------------------------------------------
# G7: the publication (L6)
# --------------------------------------------------------------------------


def publication() -> dict:
    """L6's cells over the atoms (plan §1 L6, version 22). ``G``: step 6's
    functionals, then each table's total (the sum of its leaf columns, for a
    table whose published root is additive), then occupied units (1 per
    household atom), then persons (a household's persons; 1 per GQ person);
    :func:`~pmedm_vb.latent.generative.estimate` adds housing units and
    vacant units after them. ``columns``, ``names``, ``at_bg``: the published
    cells (every cell with a published name; block-group cells at block group
    and tract, tract-only cells at tract), the totals, and B25001/B25002."""
    g, s = _G, drv._S
    if "publication" in g:
        return g["publication"]
    fs = s["fs"]
    G = fs.fun.G.tocsc().astype(float)
    F = G.shape[1]
    bands, _ = weighting_inputs()
    hh = g["unit_type"] == "household"
    persons = np.where(hh, bands.sum(axis=1), 1.0)
    columns, names, at_bg, by_table = [], [], [], {}
    for j in range(F):
        c = str(fs.cell[j])
        if not c:
            continue
        columns.append(j)
        names.append(c)
        at_bg.append(fs.level[j] == "block group")
        by_table.setdefault(c.split(".", 1)[0], []).append(j)
    totals, leaves, skipped = [], {}, []
    for table, js in sorted(by_table.items()):
        if table not in s["root"]:
            continue
        if not g["root_additive"][table]:
            skipped.append(table)
            continue
        levels = {str(fs.level[j]) for j in js}
        if len(levels) != 1:
            raise SystemExit(f"{table}'s leaves are at more than one level: {levels}")
        k = F + len(totals)
        totals.append(np.asarray(G[:, js].sum(axis=1)).ravel())
        leaves[k] = js
        columns.append(k)
        names.append(f"{table}.{s['root'][table]}")
        at_bg.append(levels.pop() == "block group")
    occ = F + len(totals)
    pers, hu, vac = occ + 1, occ + 2, occ + 3
    G_ext = sp.hstack([G, sp.csc_matrix(np.column_stack(totals + [hh.astype(float), persons]))]
                      ).tocsr()
    for name, k in (("B25001.total", hu), ("B25002.total", hu), ("B25002.occupied", occ),
                    ("B25002.vacant", vac)):
        columns.append(k)
        names.append(name)
        at_bg.append(True)
    if len(set(names)) != len(names):
        raise SystemExit("a published cell name repeats")
    g["publication"] = {"G": G_ext, "columns": np.array(columns), "names": names,
                        "at_bg": np.array(at_bg), "leaves": leaves, "persons": persons,
                        "occupied": occ, "persons_col": pers, "hu": hu, "vacant": vac,
                        "no_total": skipped}
    return g["publication"]


def _gap_note(gaps: dict):
    """A recorder of the largest relative gap ``|a − b| / max(|b|, 1)`` per name."""

    def note(name, a, b):
        a, b = np.asarray(a, float), np.asarray(b, float)
        gap = np.abs(a - b) / np.maximum(np.abs(b), 1.0)
        gaps[name] = max(gaps.get(name, 0.0), float(gap.max()) if gap.size else 0.0)

    return note


def g7(out, settings, args) -> None:
    """G7 (module notes)."""
    from pmedm_vb.latent.generative import (
        controls,
        draw_sample,
        estimate,
        frame_units,
        publish,
        weight,
        zero_count_weight,
    )

    out("=== G7: the publication (L6) ===")
    g = _G
    frame = g["frame"]
    bands, inst = weighting_inputs()
    pc = publication()
    names, columns, at_bg = pc["names"], pc["columns"], pc["at_bg"]
    out(f"  published cells: {int(at_bg.sum())} at block group and tract, "
        f"{int((~at_bg).sum())} at tract only; table totals {len(pc['leaves'])} "
        f"(no total, root not additive: {pc['no_total']})")
    worst, zero_bad = 0.0, 0
    for c, m in settings:
        tag = f"c{c:g}-t{m:g}"
        pop = truth(c, m, 0)
        units = frame_units(pop)
        ctl = controls(pop, units, frame, bands, inst)
        rng = np.random.default_rng([args.seed, TAG_G7, round(c * 1000), round(m * 1000)])
        gaps: dict[str, float] = {}
        note = _gap_note(gaps)

        out()
        out(f"--- {tag} (replicate 0's truth; {G7_DRAWS} samples, the design) ---")
        for r in range(G7_DRAWS):
            smp = draw_sample(units, frame.bg_tract, rng)
            W = weight(units, smp, frame, ctl, bands, inst)
            e = estimate(units, smp, W, pc["G"], frame)
            w, wi = zero_count_weight(units, smp, W, pc["persons"])
            P = publish(e, columns, names, at_bg, w, e.Y_B[:, pc["persons_col"]],
                        e.Y_T[:, pc["persons_col"]])
            for lv, Y, Yp in (("block group", e.Y_B, P.Y_B), ("tract", e.Y_T, P.Y_T)):
                for k, js in pc["leaves"].items():
                    pos = int(np.flatnonzero(columns == k)[0])
                    if lv == "tract" or at_bg[pos]:
                        note(f"{lv}: table totals against their leaves' sum", Yp[:, pos],
                             Y[:, js].sum(axis=1))
                occ = int(np.flatnonzero(columns == pc["occupied"])[0])
                vac = int(np.flatnonzero(columns == pc["vacant"])[0])
                tot = names.index("B25002.total")
                note(f"{lv}: B25002 total against occupied + vacant", Yp[:, tot],
                     Yp[:, occ] + Yp[:, vac])
            sum_T = np.zeros((frame.G_tract.size, int(at_bg.sum())))
            np.add.at(sum_T, frame.bg_tract, P.Y_B[:, at_bg])
            note("tracts against their block groups' sum (block-group cells)",
                 P.Y_T[:, at_bg], sum_T)
            lines = []
            for lv, Yp, vp, Y, v, pop in (
                    ("block group", P.Y_B, P.v_B, e.Y_B[:, columns], e.v_B[:, columns],
                     e.Y_B[:, pc["persons_col"]]),
                    ("tract", P.Y_T, P.v_T, e.Y_T[:, columns], e.v_T[:, columns],
                     e.Y_T[:, pc["persons_col"]])):
                # k from census_data_sources.md §4's table, apart from publish's
                zv = w * np.select([pop < 5_000, pop < 10_000, pop < 20_000, pop < 30_000,
                                    pop < 50_000], [4, 8, 10, 14, 18], 22)
                live = ~np.isnan(Yp)
                zero = live & (Yp == 0)
                zero_bad += int(np.sum(vp[zero] != np.broadcast_to(zv[:, None], Yp.shape)[zero]))
                zero_bad += int(np.sum(vp[live & ~zero] != v[live & ~zero]))
                zero_bad += int(np.sum(v[zero] != 0))
                ks = np.unique(np.rint(zv / w).astype(int), return_counts=True)
                lines.append(f"    {lv}: cells {int(live.sum())}, zero {int(zero.sum())} "
                             f"({zero.sum() / live.sum():.3f}); k: "
                             f"{dict(zip(ks[0].tolist(), ks[1].tolist()))}")
            out(f"  sample {r}: w = {w:.2f} (average housing-unit weight "
                f"{wi['average_hu_weight']:.2f}, person {wi['average_person_weight']:.2f})")
            for line in lines:
                out(line)
        out("  largest relative gap over the samples:")
        for k_, v_ in gaps.items():
            out(f"    {k_}: {v_:.3g}")
            worst = max(worst, v_)
    out()
    ok = worst <= 1e-8 and zero_bad == 0
    out(f"G7 {'PASS' if ok else 'FAIL'} (aggregates equal their parts' sums to a relative "
        f"1e-8, largest {worst:.3g}; zero estimates carry w·k and only they, cells that "
        f"break it: {zero_bad})")


# --------------------------------------------------------------------------
# G8, V1: housing units and vacancy against the real data
# --------------------------------------------------------------------------

_HOUSING: dict = {}
HU_COLS = ("occupied", "housing units", "vacant")


def real_housing(args) -> dict:
    """The real B25002 (``vacancy.npz``, ``step6_vacancy_inputs.py``): per
    level ``(areas × 3)`` estimates and replicate variances, columns
    :data:`HU_COLS`."""
    with np.load(args.inputs / str(args.puma) / "vacancy.npz") as vz:
        return {lv: (np.column_stack([vz[f"{p}_{k}_est"] for k in ("occupied", "total", "vacant")]),
                     np.column_stack([vz[f"{p}_{k}_var"] for k in ("occupied", "total", "vacant")]))
                for lv, p in (("B", "bg"), ("T", "tract"))}


def housing_draws(c: float, m: float, args) -> dict:
    """``G8_DRAWS`` draws at ``(c, m)``, each a new population and one sample
    of it, weighted with its replicates (the design); per draw the estimates
    and replicate variances of :data:`HU_COLS` by level. Cached: G8 and V1
    share them."""
    from pmedm_vb.latent.generative import (
        controls,
        draw_sample,
        estimate,
        frame_units,
        weight,
    )

    key = (c, m)
    if key in _HOUSING:
        return _HOUSING[key]
    _HOUSING.clear()
    g = _G
    frame = g["frame"]
    bands, inst = weighting_inputs()
    G_occ = sp.csr_matrix((g["unit_type"] == "household").astype(float)[:, None])
    rng = np.random.default_rng([args.seed, TAG_G8, round(c * 1000), round(m * 1000)])
    nT = frame.G_tract.size
    out = {f"{q}_{lv}": np.empty((G8_DRAWS, n, 3)) for q in ("Y", "v")
           for lv, n in (("B", frame.B), ("T", nT))}
    for d in range(G8_DRAWS):
        pop = truth(c, m, 1 + d)
        units = frame_units(pop)
        ctl = controls(pop, units, frame, bands, inst)
        smp = draw_sample(units, frame.bg_tract, rng)
        W = weight(units, smp, frame, ctl, bands, inst)
        e = estimate(units, smp, W, G_occ, frame)
        for lv in ("B", "T"):
            out[f"Y_{lv}"][d] = getattr(e, f"Y_{lv}")
            out[f"v_{lv}"][d] = getattr(e, f"v_{lv}")
    _HOUSING[key] = out
    return out


def _median_ratio(num: np.ndarray, den: np.ndarray) -> float:
    ok = den > 0
    return float(np.median(num[ok] / den[ok])) if ok.any() else np.nan


def housing_ratios(Y: np.ndarray, v: np.ndarray) -> dict:
    """G8's medians over areas (``Y``, ``v``: ``(areas × 3)``, :data:`HU_COLS`)."""
    occ, hu, vac = 0, 1, 2
    return {"HU var / HU": _median_ratio(v[:, hu], Y[:, hu]),
            "HU var / occupied var": _median_ratio(v[:, hu], v[:, occ]),
            "vacant var / occupied var": _median_ratio(v[:, vac], v[:, occ]),
            "occupied var / occupied": _median_ratio(v[:, occ], Y[:, occ]),
            "vacant var / vacant": _median_ratio(v[:, vac], Y[:, vac])}


def g8(out, settings, args) -> None:
    """G8 (module notes)."""
    out("=== G8: housing units' replicate variances against the real data (L5-L6) ===")
    real = real_housing(args)
    q = [0.1, 0.5, 0.9]
    for lv, label in (("B", "block groups"), ("T", "tracts")):
        out()
        out(f"--- {label}: medians over areas; the simulator's quantiles "
            f"{q} over its {G8_DRAWS} draws (a new population and sample each) ---")
        rows = {"real": housing_ratios(*real[lv])}
        for c, m in settings:
            d = housing_draws(c, m, args)
            per = pd.DataFrame([housing_ratios(d[f"Y_{lv}"][k], d[f"v_{lv}"][k])
                                for k in range(G8_DRAWS)])
            for p_ in q:
                rows[f"c{c:g}-t{m:g} q{p_:g}"] = per.quantile(p_).to_dict()
        out(pd.DataFrame(rows).T.round(3).to_string())
    out()
    out("G8 reported")


def dispersion(V: np.ndarray, A: np.ndarray, v: np.ndarray) -> tuple[float, float]:
    """V1's ``φ = Σ_b [(V_b − s A_b)² − v_b] / Σ_b s(1 − s) A_b`` over the
    block groups with housing units, ``s = Σ V / Σ A``; and ``s``."""
    ok = A > 0
    V, A, v = V[ok], A[ok], v[ok]
    s = V.sum() / A.sum()
    if not 0 < s < 1:
        return np.nan, float(s)
    return float((((V - s * A) ** 2) - v).sum() / (s * (1 - s) * A).sum()), float(s)


def vacancy_z(V, A, v, s, a) -> np.ndarray:
    """V1's per block group ``(V_b − s A_b) / √(DM variance + v_b)``, the
    Dirichlet-multinomial's vacant variance ``A s(1 − s)(A + α)/(1 + α)``,
    ``α = a A`` (``a = κ / U_P``), at the estimate ``A_b``."""
    al = a * A
    var = A * s * (1 - s) * (A + al) / (1 + al) + v
    ok = (A > 0) & (var > 0)
    return (V[ok] - s * A[ok]) / np.sqrt(var[ok])


def v1(out, settings, args) -> None:
    """V1 (module notes)."""
    out("=== V1: vacancy's spread across block groups against the real data (L3) ===")
    g, s_ = _G, drv._S
    frame = g["frame"]
    Yr, vr = real_housing(args)["B"]
    phi_real, s_real = dispersion(Yr[:, 2], Yr[:, 1], vr[:, 2])
    out(f"  real: phi {phi_real:.3f}, vacancy rate {s_real:.4f}, block groups "
        f"{int((Yr[:, 1] > 0).sum())}")
    q = [0.1, 0.25, 0.5, 0.75, 0.9]
    rows = {}
    for c, m in settings:
        d = housing_draws(c, m, args)
        phis = np.array([dispersion(d["Y_B"][k][:, 2], d["Y_B"][k][:, 1], d["v_B"][k][:, 2])[0]
                         for k in range(G8_DRAWS)])
        a = c * s_["n_A"] / (frame.A.sum() + frame.G_tract.sum())   # κ / U_P
        A = frame.A[frame.A > 0].astype(float)
        alpha = a * A
        phi_dm = float((A * (A + alpha) / (1 + alpha)).sum() / A.sum())
        z_real = vacancy_z(Yr[:, 2], Yr[:, 1], vr[:, 2], s_real, a)
        z_sim = np.concatenate([vacancy_z(d["Y_B"][k][:, 2], d["Y_B"][k][:, 1], d["v_B"][k][:, 2],
                                          d["Y_B"][k][:, 2].sum() / d["Y_B"][k][:, 1].sum(), a)
                                for k in range(G8_DRAWS)])
        rows[f"c{c:g}-t{m:g}"] = {
            "phi_DM (population alone)": phi_dm,
            **{f"phi_sim q{p_:g}": float(x) for p_, x in zip(q, np.nanquantile(phis, q))},
            "phi_sim undefined (no vacant)": int(np.isnan(phis).sum()),
            "phi_real": phi_real,
            "real's rank in sim": float(np.mean(phis[~np.isnan(phis)] < phi_real)),
            "z_real sd": float(z_real.std(ddof=1)),
            "z_real |z|>2": float(np.mean(np.abs(z_real) > 2)),
            "z_sim sd": float(z_sim.std(ddof=1)),
            "z_sim |z|>2": float(np.mean(np.abs(z_sim) > 2))}
    out(f"  phi: simulated over {G8_DRAWS} draws (a new population and sample each); z per "
        "block group (V_b - s A_b) / sqrt(DM variance at c + v_b)")
    out(pd.DataFrame(rows).round(3).to_string())
    out()
    out("V1 reported")


# --------------------------------------------------------------------------
# G9: the sample from the published estimates and their replicate covariance
# --------------------------------------------------------------------------

#: G9's bins of a cell's true contributors (interviewed units): 1, 2, 3, 4–6,
#: 7–15, 16–50, 51+.
G9_BINS = (1, 2, 3, 4, 7, 16, 51)
G9_LABELS = ("1", "2", "3", "4-6", "7-15", "16-50", "51+")
G9_SOLVE_MAX = 15            # D1 solves the cells with at most this many true contributors
G9_GRID = (61, 21)           # D1's grid: self-response 0..60, CAPI 0..20 contributors
G9_KEEP = 200                # O1: ratios kept per block group and bin (a random subset)


def g9_bin(n: np.ndarray) -> np.ndarray:
    """G9's bin of each count of contributors (−1 for none)."""
    return np.searchsorted(G9_BINS, n, side="right") - 1


def household_cells(Xc: sp.csc_matrix, cols: np.ndarray, gq: np.ndarray) -> np.ndarray:
    """Per column in ``cols`` of a units × cells matrix (columns past its
    last, none), whether it is a household cell: 0/1 over the household
    units, 0 over the GQ ones (``gq``), not empty."""
    out = np.zeros(cols.size, bool)
    for i, k in enumerate(cols):
        if k < Xc.shape[1]:
            col = Xc[:, k]
            on = col.data != 0
            out[i] = on.any() and not gq[col.indices[on]].any() and (col.data[on] == 1).all()
    return out


def contributors(units, smp, W, Gx: sp.csr_matrix, cols: np.ndarray):
    """One sample's interviewed units (housing units, then GQ persons): their
    cells ``C`` (columns ``cols`` of ``Gx`` + housing units + vacant, as
    :func:`~pmedm_vb.latent.generative.estimate`), route (0 self-response, 1
    CAPI household, 2 vacant, 3 GQ), atom, full-sample weight and block group,
    and the masks of the interviewed among ``W.hu`` and ``W.gq``."""
    hu_on, gq_on = W.hu[:, 0] != 0, W.gq[:, 0] != 0
    a_hu = units.hu_atom[smp.hu[hu_on]]
    a_gq = units.gq_atom[smp.gq[gq_on]]
    vac = a_hu < 0
    extra = sp.csr_matrix(np.column_stack([np.ones(a_hu.size), vac.astype(float)]))
    C = sp.vstack([
        sp.hstack([Gx[np.where(vac, 0, a_hu)].multiply((~vac)[:, None]), extra]),
        sp.hstack([Gx[a_gq], sp.csr_matrix((a_gq.size, 2))])]).tocsr()[:, cols]
    route = np.concatenate([np.where(vac, 2, np.where(smp.self_resp[hu_on], 0, 1)),
                            np.full(a_gq.size, 3)])
    atom = np.concatenate([a_hu, a_gq])
    w0 = np.concatenate([W.hu[hu_on, 0], W.gq[gq_on, 0]])
    bg = np.concatenate([units.hu_bg[smp.hu[hu_on]], units.gq_bg[smp.gq[gq_on]]])
    return C, route, atom, w0, bg, hu_on, gq_on


def g9_classes(G: sp.spmatrix, cols: np.ndarray, hh: np.ndarray) -> np.ndarray:
    """Per atom, the class of its published block-group cells (atoms with
    identical rows of ``G[:, cols]`` share a class); −1 for the GQ atoms."""
    P = sp.csr_matrix(G)[hh][:, cols[cols < G.shape[1]]].tocsr()
    P.sort_indices()
    keys = [P.indices[P.indptr[i]:P.indptr[i + 1]].tobytes()
            + P.data[P.indptr[i]:P.indptr[i + 1]].tobytes() for i in range(P.shape[0])]
    _, inv = np.unique(np.array(keys, dtype=object), return_inverse=True)
    out = np.full(G.shape[0], -1, dtype=np.int64)
    out[hh] = inv
    return out


def g9_route_solve(Y, v, ws, wc, cs2, cc2):
    """D1: per cell, the self-response and CAPI contributors ``(a, b)`` on
    the grid nearest ``(Ŷ, v̂)``, each gap relative to the observed value
    (``(0, 0)`` left out), and the number of grid points ``Ŷ`` alone allows (within half a
    self-responder's weight)."""
    a = np.arange(G9_GRID[0])[None, :, None]
    b = np.arange(G9_GRID[1])[None, None, :]
    ws, wc, cs2, cc2 = (x[:, None, None] for x in (ws, wc, cs2, cc2))
    Yab = a * ws + b * wc
    vab = a * cs2 * ws ** 2 + b * cc2 * wc ** 2
    dY = (Y[:, None, None] - Yab) / ws
    Yc, vc = Y[:, None, None], v[:, None, None]
    d = ((Yc - Yab) / Yc) ** 2 + ((vc - vab) / vc) ** 2
    d[:, 0, 0] = np.inf                               # a nonzero cell has a contributor
    flat = d.reshape(d.shape[0], -1).argmin(axis=1)
    ah, bh = np.unravel_index(flat, G9_GRID)
    return ah, bh, (np.abs(dY) < 0.5).sum(axis=(1, 2))


def g9(out, settings, args) -> None:
    """G9 (module notes)."""
    from pmedm_vb.latent.calibration import SDR_FACTOR, hadamard_paley
    from pmedm_vb.latent.generative import (
        controls,
        draw_sample,
        estimate,
        fpc_factors,
        frame_units,
        replicate_factors,
        weight,
    )

    out("=== G9: the sample from the published estimates and their replicate covariance ===")
    g = _G
    frame = g["frame"]
    bands, inst = weighting_inputs()
    pc = publication()
    Gx = sp.csr_matrix(pc["G"], dtype=float)
    cols = pc["columns"][pc["at_bg"]]
    K = cols.size
    hh = g["unit_type"] == "household"
    hh_cell = household_cells(Gx.tocsc(), cols, ~hh)
    cls = g9_classes(Gx, cols, hh)
    n_cls = np.bincount(cls[hh])
    unique_all = np.zeros(Gx.shape[0], bool)
    unique_all[hh] = n_cls[cls[hh]] == 1
    H = hadamard_paley()
    out(f"  published block-group cells {K} (household cells, 0/1 over household atoms and "
        f"none over GQ: {int(hh_cell.sum())}); household atoms {int(hh.sum())} in "
        f"{n_cls.size} classes of identical published cells")
    out("  oracle: D1's per-tract route weights and FPC factors are the true sample's (means "
        "over its self-responders and CAPI households), so D1 is an upper bound")
    nb = len(G9_BINS)
    for c, m in settings:
        tag = f"c{c:g}-t{m:g}"
        pop = truth(c, m, 0)
        units = frame_units(pop)
        ctl = controls(pop, units, frame, bands, inst)
        rng = np.random.default_rng([args.seed, TAG_G9, round(c * 1000), round(m * 1000)])
        sub = np.random.default_rng([args.seed, TAG_G9, round(c * 1000), round(m * 1000), 1])
        # I1 within each block group's population: atoms alone in their class there
        hh_pop = pop.households.tocsr()
        hh_pop.sort_indices()
        alone_bg, ratio_bg = [], []
        for b in range(frame.B):
            present = hh_pop.indices[hh_pop.indptr[b]:hh_pop.indptr[b + 1]]
            u, inv, cnt = np.unique(cls[present], return_inverse=True, return_counts=True)
            alone_bg.append((present, cnt[inv] == 1))
            if present.size:
                ratio_bg.append(present.size / u.size)
        cells = np.zeros(nb, np.int64)
        d1 = np.zeros((nb, 4), np.int64)              # cells, exact, total right, Ŷ alone
        r_hat, r_lin = [[] for _ in range(nb)], [[] for _ in range(nb)]
        o1 = np.zeros((nb, 4), np.int64)              # shared, detected, not shared, quiet
        o_hat, o_lin = [[] for _ in range(nb)], [[] for _ in range(nb)]
        i1 = np.zeros(3, np.int64)                    # households, alone (atoms), alone (bg)
        spread = ([], [])                             # weights over their tract-route mean
        gap_v, gap_y = 0.0, 0.0
        for _ in range(args.g9_draws):
            smp = draw_sample(units, frame.bg_tract, rng)
            W = weight(units, smp, frame, ctl, bands, inst)
            e = estimate(units, smp, W, Gx, frame, replicates=True)
            f_hu, f_gq = replicate_factors(units, smp, frame, H)
            corr = fpc_factors(units, smp, frame)
            C, route, atom, w0, bg, hu_on, gq_on = contributors(units, smp, W, Gx, cols)
            s = w0 * np.concatenate([corr[hu_on], np.ones(gq_on.sum())])
            dev = w0[:, None] * (np.vstack([f_hu[hu_on], f_gq[gq_on]]) - 1.0)
            tract = frame.bg_tract[bg]
            nT = frame.G_tract.size
            orc = {}
            for name, r_, x in (("ws", 0, w0), ("wc", 1, w0), ("cs2", 0, s ** 2 / w0 ** 2),
                                ("cc2", 1, s ** 2 / w0 ** 2)):
                on = route == r_
                tot = np.bincount(tract[on], weights=x[on], minlength=nT)
                n = np.bincount(tract[on], minlength=nT)
                orc[name] = np.where(n > 0, tot / np.maximum(n, 1), np.nan)
            orc["ws"] = np.where(np.isnan(orc["ws"]), np.nanmean(orc["ws"]), orc["ws"])
            orc["wc"] = np.where(np.isnan(orc["wc"]), 3 * orc["ws"], orc["wc"])
            orc["cs2"] = np.where(np.isnan(orc["cs2"]), np.nanmean(orc["cs2"]), orc["cs2"])
            orc["cc2"] = np.where(np.isnan(orc["cc2"]), 1.0, orc["cc2"])
            for r_, key in ((0, "ws"), (1, "wc")):
                on = route == r_
                spread[r_].append(w0[on] / orc[key][tract[on]])
            # I1: responding households
            resp = route <= 1
            i1[0] += int(resp.sum())
            i1[1] += int(unique_all[atom[resp]].sum())
            order = np.argsort(bg, kind="stable")
            bounds = np.searchsorted(bg[order], np.arange(frame.B + 1))
            for b in range(frame.B):
                idx = order[bounds[b]:bounds[b + 1]]
                if idx.size == 0:
                    continue
                present, alone = alone_bg[b]
                rb = idx[route[idx] <= 1]
                i1[2] += int(alone[np.searchsorted(present, atom[rb])].sum())
                Cb = C[idx].toarray()
                nz = Cb != 0
                ncon = nz.sum(axis=0)
                Y = e.E_B[b, 0][cols]
                D = e.E_B[b, 1:][:, cols] - Y
                S_hat = SDR_FACTOR * D.T @ D
                L = Cb.T @ dev[idx]
                S_lin = SDR_FACTOR * L @ L.T
                S_sq = (Cb * s[idx, None] ** 2).T @ Cb
                gap_v = max(gap_v, float(np.max(np.abs(np.diag(S_hat) - e.v_B[b][cols])
                                                / np.maximum(e.v_B[b][cols], 1.0))))
                gap_y = max(gap_y, float(np.max(np.abs(Cb.T @ w0[idx] - Y)
                                                / np.maximum(np.abs(Y), 1.0))))
                live = np.flatnonzero(ncon > 0)
                bins = g9_bin(ncon[live])
                cells += np.bincount(bins, minlength=nb)
                dh, dl, dq = np.diag(S_hat)[live], np.diag(S_lin)[live], np.diag(S_sq)[live]
                for k_ in range(nb):
                    on = bins == k_
                    r_hat[k_].append(dh[on] / dq[on])
                    r_lin[k_].append(dl[on] / dq[on])
                # D1: household cells with few contributors
                sel = live[hh_cell[live] & (ncon[live] <= G9_SOLVE_MAX)]
                if sel.size:
                    t = frame.bg_tract[b]
                    one = np.ones(sel.size)
                    ms = nz[route[idx] == 0][:, sel].sum(axis=0)
                    mc = nz[route[idx] == 1][:, sel].sum(axis=0)
                    ah, bh, nY = g9_route_solve(Y[sel], np.diag(S_hat)[sel],
                                                orc["ws"][t] * one, orc["wc"][t] * one,
                                                orc["cs2"][t] * one, orc["cc2"][t] * one)
                    true_Y = np.abs(Y[sel] - (ms * orc["ws"][t] + mc * orc["wc"][t])) \
                        < 0.5 * orc["ws"][t]
                    bs = g9_bin(ms + mc)
                    for k_, x in enumerate((one.astype(bool), (ah == ms) & (bh == mc),
                                            ah + bh == ms + mc, (nY == 1) & true_Y)):
                        d1[:, k_] += np.bincount(bs[x], minlength=nb)
                # O1: pairs of nonzero cells
                if live.size > 1:
                    j, k = np.triu_indices(live.size, 1)
                    j, k = live[j], live[k]
                    nzi = nz.astype(np.int64)
                    shared = (nzi.T @ nzi)[j, k] > 0
                    pb = g9_bin(np.minimum(ncon[j], ncon[k]))
                    tau = 0.5 * float(np.min(s[idx] ** 2))
                    hat = S_hat[j, k]
                    o1[:, 0] += np.bincount(pb[shared], minlength=nb)
                    o1[:, 1] += np.bincount(pb[shared & (hat > tau)], minlength=nb)
                    o1[:, 2] += np.bincount(pb[~shared], minlength=nb)
                    o1[:, 3] += np.bincount(pb[~shared & (hat <= tau)], minlength=nb)
                    for k_ in range(nb):
                        on = np.flatnonzero(shared & (pb == k_))
                        if on.size > G9_KEEP:
                            on = sub.choice(on, G9_KEEP, replace=False)
                        q_ = S_sq[j[on], k[on]]
                        o_hat[k_].append(hat[on] / q_)
                        o_lin[k_].append(S_lin[j[on], k[on]] / q_)

        def qs(chunks, p):
            x = np.concatenate(chunks) if chunks else np.array([])
            return float(np.quantile(x, p)) if x.size else np.nan

        out()
        out(f"--- {tag} (replicate 0's truth; {args.g9_draws} samples, the design) ---")
        out(f"  consistency: largest relative gap of the replicate variance from the replicate "
            f"totals against estimate's {gap_v:.3g}; of Ŷ against the units' weighted sum "
            f"{gap_y:.3g}")
        tot = cells.sum()
        out("  nonzero published block-group cells by true contributors (all samples): "
            + ", ".join(f"{lab} {n} ({n / tot:.3f})" for lab, n in zip(G9_LABELS, cells)))
        out("  D1, household cells: (Ŷ, v̂) solved for the self-response and CAPI contributors "
            "(nearest grid point, gaps relative)")
        for r_, lab in ((0, "self-response"), (1, "CAPI")):
            x = np.concatenate(spread[r_])
            out(f"    {lab} households' weights over their tract's mean (quantiles 0.1, 0.5, 0.9): "
                f"{np.round(np.quantile(x, [0.1, 0.5, 0.9]), 3).tolist() if x.size else []}")
        rows = {lab: {"cells": int(d1[k_, 0]),
                      "exact": d1[k_, 1] / max(d1[k_, 0], 1),
                      "total right": d1[k_, 2] / max(d1[k_, 0], 1),
                      "Ŷ alone unique and right": d1[k_, 3] / max(d1[k_, 0], 1)}
                for k_, lab in enumerate(G9_LABELS) if G9_BINS[k_] <= G9_SOLVE_MAX}
        out(pd.DataFrame(rows).T.round(3).to_string())
        out("  D2, v̂ over its squares-only part (Σ_i c_i² w_i² x_ik²), and the fixed-weight "
            "replicates' over it (quantiles 0.1, 0.5, 0.9 over cells)")
        rows = {lab: {"cells": int(cells[k_]),
                      **{f"v_hat q{p}": qs(r_hat[k_], p) for p in (0.1, 0.5, 0.9)},
                      **{f"v_lin q{p}": qs(r_lin[k_], p) for p in (0.1, 0.5, 0.9)}}
                for k_, lab in enumerate(G9_LABELS)}
        out(pd.DataFrame(rows).T.round(3).to_string())
        out("  O1, pairs of nonzero cells by the smaller cell's true contributors: shared (a unit "
            "in both) against Σ̂_jk > half the block group's smallest c²w²")
        rows = {lab: {"shared": int(o1[k_, 0]),
                      "detected": o1[k_, 1] / max(o1[k_, 0], 1),
                      "Σ̂/Σsq q0.5": qs(o_hat[k_], 0.5),
                      "Σ̂/Σsq q0.1": qs(o_hat[k_], 0.1),
                      "Σ̂/Σsq q0.9": qs(o_hat[k_], 0.9),
                      "Σlin/Σsq q0.5": qs(o_lin[k_], 0.5),
                      "not shared": int(o1[k_, 2]),
                      "quiet": o1[k_, 3] / max(o1[k_, 2], 1)}
                for k_, lab in enumerate(G9_LABELS)}
        out(pd.DataFrame(rows).T.round(3).to_string())
        out(f"  I1: responding households {int(i1[0])}; alone in their class among all household "
            f"atoms {i1[1] / max(i1[0], 1):.3f}, among their block group's population "
            f"{i1[2] / max(i1[0], 1):.3f}; atoms per class in a block group's population "
            f"(quantiles 0.1, 0.5, 0.9) "
            f"{np.round(np.quantile(ratio_bg, [0.1, 0.5, 0.9]), 3).tolist()}")
    out()
    out("G9 reported")


# --------------------------------------------------------------------------
# R1: the real small cells against the simulator's
# --------------------------------------------------------------------------

TAG_R1 = 910
R1_SINGLE = 1.3              # R1c: apparent single contributors, n_eff at most this
R1_PAIR = 1.5                # R1e: pairs of cells both with n_eff at most this
R1_NEFF = np.concatenate([np.round(np.arange(0, 4.01, 0.1), 1), [6.0, np.inf]])
R1_RHO = np.round(np.arange(-1.0, 1.01, 0.1), 1)
R1_Q = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]


class R1Side:
    """R1's statistics of one side (real or simulated), pooled over block
    groups (and samples)."""

    def __init__(self):
        self.Y, self.v, self.hh, self.one, self.one_tract = [], [], [], [], []
        self.rho, self.shared = [], []

    def add(self, Y: np.ndarray, S: np.ndarray, hh: np.ndarray, tract: int,
            shared=None) -> None:
        """One block group's nonzero cells: estimates ``Y``, replicate
        covariance ``S``, household cell or not, its tract; ``shared``
        (simulated only): whether two cells share an interviewed unit."""
        v = np.diag(S).copy()
        live = (Y != 0) & (v > 0)
        if not live.any():
            return
        idx = np.flatnonzero(live)
        Y, v, S = Y[idx], v[idx], S[np.ix_(idx, idx)]
        neff = Y ** 2 / v
        self.Y.append(Y)
        self.v.append(v)
        self.hh.append(hh[idx])
        single = neff <= R1_SINGLE
        self.one.append(Y[single])
        self.one_tract.append(np.full(int(single.sum()), tract))
        pick = np.flatnonzero(neff <= R1_PAIR)
        if pick.size > 1:
            j, k = np.triu_indices(pick.size, 1)
            j, k = pick[j], pick[k]
            self.rho.append(np.clip(S[j, k] / np.sqrt(v[j] * v[k]), -1.0, 1.0))
            if shared is not None:
                self.shared.append(shared[np.ix_(idx, idx)][j, k])

    def arrays(self):
        """Pooled: estimates, variances, household or not, the apparent single
        contributors' estimates over their tract's median, the pairs'
        correlations and (simulated) sharing."""
        one, tr = _cat(self.one), _cat(self.one_tract).astype(np.int64)
        rel = np.empty_like(one)
        for t in np.unique(tr):
            on = tr == t
            rel[on] = one[on] / np.median(one[on])
        return (_cat(self.Y), _cat(self.v), _cat(self.hh).astype(bool), rel,
                _cat(self.rho), _cat(self.shared).astype(bool))


def _cat(chunks: list) -> np.ndarray:
    return np.concatenate(chunks) if chunks else np.array([])


def r1_hist(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Shares of ``x`` in the bins ``[e_i, e_{i+1})``."""
    n = np.histogram(x, bins=edges)[0]
    return n / max(n.sum(), 1)


def real_blocks(out) -> dict | None:
    """The real block-group cells with the Census replicates (``sigma_l``) of
    the step 6 "all" problem, those matching a published name if 50 or more
    do, else all: per block group its estimates, replicate deviations,
    replicate covariance and tract; ``None`` (and a note) without replicates."""
    from pmedm_vb.data.variance import SDR_FACTOR

    s = drv._S
    pall = s["pall"]
    if pall.sigma_l is None:
        out("  real: the all problem carries no replicate deviations; the real side skipped")
        return None
    B, split = pall.Y_B.shape[0], pall.Y_T.size
    names = list(pall.bg_constraints)
    pc = publication()
    published = {n for n, b in zip(pc["names"], pc["at_bg"]) if b}
    matched = np.array([j for j, n in enumerate(names) if n in published], dtype=np.int64)
    use = matched if matched.size >= 50 else np.arange(len(names))
    gq = pall.units["is_group_quarters"].to_numpy(bool)
    hh = household_cells(pall.X_B.tocsc(), use, gq)
    blocks = []
    for b in range(B):
        rows = split + use * B + b
        L = pall.sigma_l[rows]
        blocks.append({"b": b, "rows": rows, "Y": pall.Y_B[b, use].astype(float), "L": L,
                       "S": SDR_FACTOR * L @ L.T, "tract": int(s["bg_tract"][b])})
    w = pall.units["weight"].to_numpy(float)[~gq]
    return {"names": names, "matched": matched, "use": use, "hh": hh, "blocks": blocks,
            "weights": w / np.median(w), "pall": pall}


def r1_real(out) -> tuple[R1Side, dict]:
    """R1's real side (:func:`real_blocks`)."""
    side, info = R1Side(), {}
    rd = real_blocks(out)
    if rd is None:
        return side, info
    pall, hh = rd["pall"], rd["hh"]
    gap, n_int, n_rep_int, n_live = 0.0, 0, 0, 0
    for blk in rd["blocks"]:
        Y, L, S = blk["Y"], blk["L"], blk["S"]
        side.add(Y, S, hh, blk["tract"])
        live = Y != 0
        n_live += int(live.sum())
        n_int += int(np.sum(Y[live] == np.round(Y[live])))
        reps = Y[live, None] + L[live]
        n_rep_int += int(np.sum(np.abs(reps - np.round(reps)) < 1e-9))
        v_pub = pall.sigma_v[blk["rows"]][live]
        gap = max(gap, float(np.max(np.abs(np.diag(S)[live] - v_pub) / np.maximum(v_pub, 1.0),
                                    initial=0.0)))
    info = {"cells": len(rd["names"]), "matched": int(rd["matched"].size),
            "used": int(rd["use"].size), "household cells": int(hh.sum()), "nonzero": n_live,
            "Y whole": n_int / max(n_live, 1),
            "replicates whole": n_rep_int / max(80 * n_live, 1),
            "variance gap": gap, "weights": rd["weights"]}
    return side, info


def r1(out, settings, args) -> None:
    """R1 (module notes)."""
    from pmedm_vb.latent.calibration import SDR_FACTOR
    from pmedm_vb.latent.generative import (
        controls,
        draw_sample,
        estimate,
        frame_units,
        weight,
    )

    out("=== R1: the real block-group cells against the simulator's (small cells) ===")
    g = _G
    frame = g["frame"]
    bands, inst = weighting_inputs()
    real, info = r1_real(out)
    if info:
        out(f"  real: the all problem's {info['cells']} block-group cells, {info['matched']} "
            f"with a published name, {info['used']} used ({info['household cells']} household "
            f"cells); nonzero {info['nonzero']}")
        out(f"  R1a: whole numbers among the nonzero estimates {info['Y whole']:.4f}, among "
            f"their replicate estimates {info['replicates whole']:.4f}; largest relative gap "
            f"of the replicates' variance against the published {info['variance gap']:.3g}")
        out(f"  R1d: the PUMS household weights over their median (quantiles {R1_Q}): "
            f"{np.round(np.quantile(info['weights'], R1_Q), 3).tolist()}")
    pc = publication()
    Gx = sp.csr_matrix(pc["G"], dtype=float)
    cols = pc["columns"][pc["at_bg"]]
    hh_atom = g["unit_type"] == "household"
    hh_cell = household_cells(Gx.tocsc(), cols, ~hh_atom)
    Yr, vr, hr, relr, rhor, _ = real.arrays()
    for c, m in settings:
        tag = f"c{c:g}-t{m:g}"
        pop = truth(c, m, 0)
        units = frame_units(pop)
        ctl = controls(pop, units, frame, bands, inst)
        rng = np.random.default_rng([args.seed, TAG_R1, round(c * 1000), round(m * 1000)])
        sim, wsim = R1Side(), []
        for _ in range(args.r1_draws):
            smp = draw_sample(units, frame.bg_tract, rng)
            W = weight(units, smp, frame, ctl, bands, inst)
            e = estimate(units, smp, W, Gx, frame, replicates=True)
            C, route, _, w0, bg, _, _ = contributors(units, smp, W, Gx, cols)
            wsim.append(w0[route <= 1])
            order = np.argsort(bg, kind="stable")
            bounds = np.searchsorted(bg[order], np.arange(frame.B + 1))
            for b in range(frame.B):
                idx = order[bounds[b]:bounds[b + 1]]
                Y = e.E_B[b, 0][cols]
                D = e.E_B[b, 1:][:, cols] - Y
                nz = (C[idx] != 0).astype(np.int64)
                shared = (nz.T @ nz).toarray() > 0
                sim.add(Y, SDR_FACTOR * D.T @ D, hh_cell, int(frame.bg_tract[b]), shared)
        Ys, vs, hs, rels, rhos, shs = sim.arrays()
        wsim = np.concatenate(wsim)
        out()
        out(f"--- {tag} (replicate 0's truth; {args.r1_draws} samples, the design) against "
            "the real ---")
        out(f"  simulated household weights over their median (quantiles {R1_Q}): "
            f"{np.round(np.quantile(wsim / np.median(wsim), R1_Q), 3).tolist()}")
        ne_r, ne_s = Yr ** 2 / vr, Ys ** 2 / vs
        labels = [f"[{a + 0:g}, {b + 0:g})" for a, b in pairwise(R1_NEFF)]
        tab = pd.DataFrame({
            "real household": r1_hist(ne_r[hr], R1_NEFF),
            "sim household": r1_hist(ne_s[hs], R1_NEFF),
            "real person": r1_hist(ne_r[~hr], R1_NEFF),
            "sim person": r1_hist(ne_s[~hs], R1_NEFF)}, index=labels)
        out(f"  R1b: n_eff = Ŷ²/v̂ of the nonzero cells, shares (cells: real household "
            f"{int(hr.sum())}, person {int((~hr).sum())}; sim household {int(hs.sum())}, "
            f"person {int((~hs).sum())})")
        out(tab.round(4).to_string())
        out(f"  R1c: apparent single contributors (n_eff <= {R1_SINGLE}), quantiles {R1_Q}:")
        for lab, Y_, ne in (("real", Yr, ne_r), ("sim", Ys, ne_s)):
            one = ne <= R1_SINGLE
            if one.any():
                out(f"    {lab}: cells {int(one.sum())}; Ŷ "
                    f"{np.round(np.quantile(Y_[one], R1_Q), 2).tolist()}")
        for lab, rel in (("real", relr), ("sim", rels)):
            if rel.size:
                out(f"    {lab}: Ŷ over its tract's median single "
                    f"{np.round(np.quantile(rel, R1_Q), 3).tolist()}")
        tab = pd.DataFrame({
            "real": r1_hist(rhor, R1_RHO),
            "sim": r1_hist(rhos, R1_RHO),
            "sim shared": r1_hist(rhos[shs], R1_RHO),
            "sim not shared": r1_hist(rhos[~shs], R1_RHO)},
            index=[f"[{a + 0:g}, {b + 0:g})" for a, b in pairwise(R1_RHO)])
        out(f"  R1e: correlations of pairs of cells (a block group's, both n_eff <= {R1_PAIR}), "
            f"shares (pairs: real {rhor.size}, sim {rhos.size}, of them shared {int(shs.sum())})")
        out(tab.round(4).to_string())
    out()
    out("R1 reported")


# --------------------------------------------------------------------------
# R2: are the weights readable from the published cells?
# --------------------------------------------------------------------------

TAG_R2 = 911
R2_SAME, R2_DIFF = 0.9, 0.5  # R2a/b: one household rho >= 0.9, two households rho < 0.5
R2_SUM = (1.5, 2.5)          # R2c: cells with n_eff in this range tried as sums of two singles
R2_V_TOL = 0.2               # R2c: the two singles' variances within this share of the cell's
R2_EDGES = np.exp(np.round(np.arange(-1.4, 2.15, 0.1), 2))   # R2d/e: ratio bins, 0.25 to 8.2


class R2Side:
    """R2's statistics of one side (real or simulated) over its block
    groups: household cells only, nonzero; ``group`` a sample (one for the
    real side), so that block groups are paired within a sample."""

    def __init__(self):
        self.pairs = np.zeros((2, 2), np.int64)   # (one household, two) × (pairs, equal)
        self.blocks, self.targets = [], []

    def add(self, Y: np.ndarray, S: np.ndarray, hh: np.ndarray, tract: int, group: int) -> None:
        v = np.diag(S)
        idx = np.flatnonzero(hh & (Y > 0) & (v > 0))
        Y, v, S = Y[idx], v[idx], S[np.ix_(idx, idx)]
        neff = Y ** 2 / v
        one = np.flatnonzero(neff <= R1_SINGLE)
        Ys, vs = Y[one], v[one]
        rho = np.clip(S[np.ix_(one, one)] / np.sqrt(np.outer(vs, vs)), -1.0, 1.0)
        j, k = np.triu_indices(one.size, 1)
        eq = np.abs(Ys[j] - Ys[k]) < 0.5
        for r_, on in enumerate((rho[j, k] >= R2_SAME, rho[j, k] < R2_DIFF)):
            self.pairs[r_] += (int(on.sum()), int((on & eq).sum()))
        self.blocks.append({"Y": Ys, "v": vs, "two": rho < R2_DIFF, "tract": tract,
                            "group": group})
        for i in np.flatnonzero((neff >= R2_SUM[0]) & (neff <= R2_SUM[1])):
            self.targets.append((Y[i], v[i], len(self.blocks) - 1))

    def levels(self) -> dict:
        """Pairs of singles and their share of equal estimates: in one block
        group (one household; two households), in one tract (other block
        groups) and in other tracts (the same sample)."""
        val = np.concatenate([np.rint(b["Y"]) for b in self.blocks]) if self.blocks else []
        n = [b["Y"].size for b in self.blocks]
        blk = np.repeat(np.arange(len(n)), n)
        tr = np.repeat([b["tract"] for b in self.blocks], n)
        gr = np.repeat([b["group"] for b in self.blocks], n)
        frame = pd.DataFrame({"v": val, "b": blk, "t": tr, "g": gr})

        def count(keys):
            n_all, n_eq = frame.groupby(keys).size(), frame.groupby(keys + ["v"]).size()
            return int((n_all * (n_all - 1) // 2).sum()), int((n_eq * (n_eq - 1) // 2).sum())

        pb, eb = count(["b"])
        pt, et = count(["g", "t"])
        pg, eg = count(["g"])
        return {"one block group, one household": tuple(self.pairs[0]),
                "one block group, two households": tuple(self.pairs[1]),
                "one tract, other block groups": (pt - pb, et - eb),
                "other tracts": (pg - pt, eg - et),
                "singles": len(val)}

    def sums(self, rng: np.random.Generator) -> np.ndarray:
        """R2c: targets; matched as the sum of two singles of two households
        in their own block group (Ŷ within 1; and v̂ too); the same against a
        random block group of another tract in the sample (the null)."""
        out = np.zeros((2, 3), np.int64)
        by_group: dict = {}
        for i, b in enumerate(self.blocks):
            by_group.setdefault(b["group"], []).append(i)
        for Yt, vt, i in self.targets:
            own = self.blocks[i]
            other = [k for k in by_group[own["group"]] if self.blocks[k]["tract"] != own["tract"]]
            for row, blk in ((0, own), (1, self.blocks[rng.choice(other)] if other else None)):
                if blk is None:
                    continue
                j, k = np.triu_indices(blk["Y"].size, 1)
                ok = blk["two"][j, k]
                j, k = j[ok], k[ok]
                mY = np.abs(Yt - (blk["Y"][j] + blk["Y"][k])) <= 1.0
                mv = np.abs(vt - (blk["v"][j] + blk["v"][k])) <= R2_V_TOL * vt
                out[row] += (1, int(mY.any()), int((mY & mv).any()))
        return out

    def ratios(self) -> np.ndarray:
        """The singles' estimates over their tract's median (per sample)."""
        if not self.blocks:
            return np.array([])
        Y = np.concatenate([b["Y"] for b in self.blocks])
        key = np.repeat([b["group"] * 100_000 + b["tract"] for b in self.blocks],
                        [b["Y"].size for b in self.blocks])
        out = np.empty_like(Y)
        for t in np.unique(key):
            on = key == t
            out[on] = Y[on] / np.median(Y[on])
        return out


def r2(out, settings, args) -> None:
    """R2 (module notes)."""
    from pmedm_vb.latent.calibration import SDR_FACTOR
    from pmedm_vb.latent.generative import (
        controls,
        draw_sample,
        estimate,
        frame_units,
        weight,
    )

    out("=== R2: are the weights readable from the published cells? (household cells) ===")
    g = _G
    frame = g["frame"]
    bands, inst = weighting_inputs()
    real = R2Side()
    rd = real_blocks(out)
    if rd is not None:
        for blk in rd["blocks"]:
            real.add(blk["Y"], blk["S"], rd["hh"], blk["tract"], 0)
        out(f"  real: {len(rd['use'])} block-group cells ({int(rd['hh'].sum())} household), "
            f"{len(rd['blocks'])} block groups")
    pc = publication()
    Gx = sp.csr_matrix(pc["G"], dtype=float)
    cols = pc["columns"][pc["at_bg"]]
    hh_cell = household_cells(Gx.tocsc(), cols, g["unit_type"] != "household")
    lv_r = real.levels()
    rat_r = real.ratios()
    rng_null = np.random.default_rng([args.seed, TAG_R2, 0])
    sums_r = real.sums(rng_null)
    for c, m in settings:
        tag = f"c{c:g}-t{m:g}"
        pop = truth(c, m, 0)
        units = frame_units(pop)
        ctl = controls(pop, units, frame, bands, inst)
        rng = np.random.default_rng([args.seed, TAG_R2, round(c * 1000), round(m * 1000)])
        sim, wsim = R2Side(), []
        for d in range(args.r2_draws):
            smp = draw_sample(units, frame.bg_tract, rng)
            W = weight(units, smp, frame, ctl, bands, inst)
            e = estimate(units, smp, W, Gx, frame, replicates=True)
            E = np.rint(e.E_B)                        # published as whole numbers (R1a)
            on = (W.hu[:, 0] != 0) & (units.hu_atom[smp.hu] >= 0)
            wsim.append(W.hu[on, 0])
            for b in range(frame.B):
                Y = E[b, 0][cols]
                D = E[b, 1:][:, cols] - Y
                sim.add(Y, SDR_FACTOR * D.T @ D, hh_cell, int(frame.bg_tract[b]), d)
        lv_s = sim.levels()
        wsim = np.concatenate(wsim)
        out()
        out(f"--- {tag} (replicate 0's truth; {args.r2_draws} samples, the design, estimates and "
            "replicates rounded to whole numbers) against the real ---")
        out(f"  singles (household cells, n_eff <= {R1_SINGLE}): real {lv_r['singles']}, sim "
            f"{lv_s['singles']}")
        out(f"  R2a/R2b: pairs of singles and the share with equal estimates (one household "
            f"rho >= {R2_SAME}, two households rho < {R2_DIFF}; other levels all pairs)")
        rows = {}
        for k_ in ("one block group, one household", "one block group, two households",
                   "one tract, other block groups", "other tracts"):
            (pr, er), (ps, es) = lv_r[k_], lv_s[k_]
            rows[k_] = {"real pairs": pr, "real equal": er / max(pr, 1),
                        "sim pairs": ps, "sim equal": es / max(ps, 1)}
        out(pd.DataFrame(rows).T.round(4).to_string())
        sums_s = sim.sums(rng)
        out(f"  R2c: cells with n_eff in {list(R2_SUM)} as the sum of two singles of two "
            f"households (Ŷ within 1; and v̂ within {R2_V_TOL:.0%}): own block group, and a "
            "random block group of another tract (null)")
        rows = {}
        for lab, x in (("real own", sums_r[0]), ("real null", sums_r[1]),
                       ("sim own", sums_s[0]), ("sim null", sums_s[1])):
            rows[lab] = {"cells": int(x[0]), "Ŷ matched": x[1] / max(x[0], 1),
                         "Ŷ and v̂ matched": x[2] / max(x[0], 1)}
        out(pd.DataFrame(rows).T.round(4).to_string())
        out("  R2d/R2e: shares by ratio to the median (bins from the lower edge): singles' "
            "estimates over their tract's median; household weights over their median "
            "(real: the PUMS's)")
        tab = pd.DataFrame({
            "real singles": r1_hist(rat_r, R2_EDGES),
            "sim singles": r1_hist(sim.ratios(), R2_EDGES),
            "PUMS weights": r1_hist(rd["weights"], R2_EDGES) if rd else np.nan,
            "sim weights": r1_hist(wsim / np.median(wsim), R2_EDGES)},
            index=[f"{a:.3f}" for a in R2_EDGES[:-1]])
        out(tab.round(4).to_string())
    out()
    out("R2 reported")


# --------------------------------------------------------------------------
# C0, C1: coverage at the true parameters (plan §7.10, version 37)
# --------------------------------------------------------------------------

TAG_C = 912
C_BINS = (-np.inf, 1.0, 3.0, 10.0, 30.0, np.inf)
C_LABELS = ("<1", "1-3", "3-10", "10-30", "30+")
C_GROUPS = ("household-only cells", "GQ cells, block groups that may hold GQ",
            "GQ cells, block groups that may not")
C_ARMS = ("C0", "C1", "C1-avg", "C1-avg-noT", "C1-avg-cov-noT", "C0-avg-noT", "C1-flip-noT")
C_DROP = 1e12               # the -noT arms: a row with this variance carries no information
C_V_TINY = 1e-9             # a replicate variance this small relative to Ŷ² is rounding
C_BANDS = {"cov50": (0.42, 0.58), "cov90": (0.85, 0.95), "msse": (0.8, 1.25), "tail": (0.0, 0.01)}


def c_rows(units, smp, W, frame, T0, persons, area, *, deviations: bool = False):
    """One sample's estimates on ``area``'s rows (the base cells, L5): ``Ŷ``,
    the raw replicate variance and the zero rule's ``w·k`` per row (L6;
    ``k`` by the area's estimated persons); with ``deviations``, also the
    replicate deviations ``Ŷ_r − Ŷ`` (rows × replicates)."""
    from pmedm_vb.latent.generative import estimate, k_value, zero_count_weight

    cols = area.columns
    Gx = sp.hstack([sp.csr_matrix(T0), sp.csr_matrix(persons[:, None])]).tocsr()
    e = estimate(units, smp, W, Gx, frame, replicates=deviations)
    pc = T0.shape[1]
    w, _ = zero_count_weight(units, smp, W, persons)
    kB, kT = w * k_value(e.Y_B[:, pc]), w * k_value(e.Y_T[:, pc])
    YT, vT = e.Y_T[:, cols.tract_src], e.v_T[:, cols.tract_src]
    YB, vB = e.Y_B[:, cols.bg_src], e.v_B[:, cols.bg_src]
    Y = np.concatenate([YT.T.ravel(), YB.T.ravel()])
    v = np.concatenate([vT.T.ravel(), vB.T.ravel()])
    kz = np.concatenate([np.repeat(kT[None, :], YT.shape[1], axis=0).ravel(),
                         np.repeat(kB[None, :], YB.shape[1], axis=0).ravel()])
    if not deviations:
        return Y, v, kz
    EB = e.E_B                                              # (B, 1 + R, F)
    ET = np.zeros((frame.G_tract.size,) + EB.shape[1:])
    np.add.at(ET, frame.bg_tract, EB)
    dT = (ET[:, 1:, :] - ET[:, :1, :])[:, :, cols.tract_src]   # (nT, R, J_T)
    dB = (EB[:, 1:, :] - EB[:, :1, :])[:, :, cols.bg_src]      # (B, R, J_B)
    L = np.concatenate([dT.transpose(2, 0, 1).reshape(-1, dT.shape[1]),
                        dB.transpose(2, 0, 1).reshape(-1, dB.shape[1])])
    return Y, v, kz, L


C_RED_TOL = 1e-8            # redundant_cells: relative residual below this is a combination


def redundant_cells(T0, hh, bg_src, tract_src, bg_names, tract_names) -> dict:
    """The cells whose rows add nothing (plan §7.10, version 41): over the
    household atoms, a cell whose column of ``T0`` is a linear combination
    of the columns before it, block-group cells first (in order), then
    tract cells (so a tract cell is checked against every block-group cell
    and the tract cells before it). Its rows are then the same linear
    combination of other rows for every population and every sample (the
    model's covariance and the survey's are both singular there; GQ atoms
    left out). A tract cell with a block-group cell's column is flagged
    whatever it holds; any other column zero over the household atoms (a
    GQ-only cell) is kept. Returns the flags and, per cell other than an exact duplicate of
    a block-group cell, a line naming the cells it combines (largest
    coefficients first)."""
    X = sp.csc_matrix(T0)[np.flatnonzero(hh)]
    order = [("bg", j, bg_src[j], bg_names[j]) for j in range(len(bg_src))] + \
            [("tract", j, tract_src[j], tract_names[j]) for j in range(len(tract_src))]
    flags = {"bg": np.zeros(len(bg_src), bool), "tract": np.zeros(len(tract_src), bool)}
    Q, kept, kept_cols, lines = [], [], [], []
    for level, j, col, name in order:
        if level == "tract" and col in bg_src:
            flags["tract"][j] = True                   # the same column as a block-group cell
            continue
        x = X[:, col].toarray().ravel()
        nx = np.linalg.norm(x)
        if nx == 0:
            continue
        r = x.copy()
        if Q:
            Qm = np.column_stack(Q)
            for _ in range(2):                         # twice: Gram–Schmidt reorthogonalized
                r -= Qm @ (Qm.T @ r)
        nr = np.linalg.norm(r)
        if nr <= C_RED_TOL * nx:
            flags[level][j] = True
            coef = np.linalg.lstsq(np.column_stack(kept_cols), x, rcond=None)[0]
            top = np.argsort(-np.abs(coef))
            terms = [f"{coef[i]:+.3g} {kept[i]}" for i in top[:10] if abs(coef[i]) > 1e-6]
            more = int((np.abs(coef) > 1e-6).sum()) - len(terms)
            lines.append(f"{level} cell {name} = " + " ".join(terms)
                         + (f" (and {more} more)" if more > 0 else ""))
        else:
            Q.append(r / nr)
            kept.append(f"{level}:{name}")
            kept_cols.append(x)
    return {"bg": flags["bg"], "tract": flags["tract"], "lines": lines}


def c_publish(Y, v, kz):
    """L6's variance per row: the zero rule (``w·k``) for a zero estimate; a
    variance zero up to rounding (``v ≤ C_V_TINY·max(Ŷ², 1)``; cells the
    weighting controls exactly) given 1. Returns it and the floored count."""
    v = np.where(Y == 0, kz, v)
    low = v <= C_V_TINY * np.maximum(Y * Y, 1.0)
    return np.where(low, 1.0, v), int(low.sum())


def c_fit(engine, tau, theta0, n_draws, rng):
    """The MAP of ``U``, its Laplace sd, and ``n_draws`` Laplace draws."""
    from scipy.linalg import cho_factor, cho_solve, cholesky, solve_triangular

    from pmedm_vb.latent.free_shares import cut_information, fit_cut_U

    B, K = engine.area.B, engine.K
    fit, _ = fit_cut_U(engine, theta0, tau, np.zeros(B - 1), optimizers=("gn",))
    ev = engine.evaluate(theta0, fit.U, gradient=False)
    info = cut_information(engine, ev, tau)
    sd = np.sqrt(np.diag(cho_solve(cho_factor(info, lower=True), np.eye(info.shape[0]))))
    R = cholesky(info, lower=False)
    draws = fit.U.ravel()[:, None] + solve_triangular(R, rng.standard_normal((B * K, n_draws)),
                                                      lower=False)
    return fit, sd.reshape(B, K), draws.T.reshape(n_draws, B, K)


def c_counts(engine, theta0, Us, cells, truth, rng):
    """Per cell, the posterior's randomized PIT of the truth and its
    standardized error (the mixture over the ``U`` draws of the conditional
    Gaussians); ``degenerate``: no predictive variance. The truth is an
    integer: the PIT is drawn uniformly between the mixture's CDF at
    ``x − ½`` and ``x + ½`` (the randomized PIT of Czado, Gneiting and Held
    2009, *Biometrics*, for count data, applied here to the Gaussian
    discretized with a continuity correction; that discretization is ours)."""
    from scipy.special import ndtr

    from pmedm_vb.latent.frame_model import frame_conditional_moments

    lo, hi = np.zeros(truth.shape), np.zeros(truth.shape)
    m1, m2, vbar = np.zeros(truth.shape), np.zeros(truth.shape), np.zeros(truth.shape)
    negative = 0
    for U in Us:
        ev = engine.evaluate(theta0, U, gradient=False)
        cm = frame_conditional_moments(engine, ev, cells)
        mu, var = cm["mean"], cm["var"]
        negative += cm["negative"]
        sd = np.sqrt(var)
        live = sd > 0
        safe = np.where(live, sd, 1.0)
        for acc, x in ((lo, truth - 0.5), (hi, truth + 0.5)):
            acc += np.where(live, ndtr((x - mu) / safe), (x >= mu).astype(float))
        m1 += mu
        m2 += mu * mu
        vbar += var
    n = len(Us)
    lo, hi = lo / n, hi / n
    pit = lo + rng.random(truth.shape) * (hi - lo)
    mean = m1 / n
    total = vbar / n + np.maximum(m2 / n - mean ** 2, 0.0)
    degenerate = total <= 1e-12
    z = np.where(degenerate, 0.0, (truth - mean) / np.sqrt(np.where(degenerate, 1.0, total)))
    return pit, z, degenerate, negative, np.sqrt(total)


def c_report(out, arm: str, scores: dict) -> None:
    """The scores by group and expected-count bin (§8's bands; reported);
    ``sd/√v̄``: the posterior sd over the data's own (C1-avg's ``v̄`` of the
    cell's block-group row), its 10%, 50% and 90% quantiles."""
    pit, z, expct, group, yzero, sharp = (np.concatenate(scores[k]) for k in
                                          ("pit", "z", "expected", "group", "yzero", "sharp"))

    def line(label, on):
        n = int(on.sum())
        if n == 0:
            return f"    {label:>7}: no cells"
        vals = {"cov50": float((np.abs(pit[on] - 0.5) <= 0.25).mean()),
                "cov90": float((np.abs(pit[on] - 0.5) <= 0.45).mean()),
                "msse": float(np.mean(z[on] ** 2)), "tail": float((np.abs(z[on]) > 3).mean())}
        flags = [k for k, (lo, hi) in C_BANDS.items() if not lo <= vals[k] <= hi]
        q = np.quantile(sharp[on], [0.1, 0.5, 0.9])
        return (f"    {label:>7}: n {n:7d}  cov50 {vals['cov50']:.3f}  cov90 {vals['cov90']:.3f}  "
                f"msse {vals['msse']:6.3f}  |z|>3 {vals['tail']:.4f}  sd/√v̄ {q[0]:.2f} "
                f"{q[1]:.2f} {q[2]:.2f}  "
                f"{'outside: ' + ', '.join(flags) if flags else 'in bands'}")

    bins = np.digitize(expct, C_BINS[1:-1])
    for g, name in enumerate(C_GROUPS):
        out(f"  {arm}, {name}:")
        on = group == g
        out(line("all", on))
        out(line("Ŷ = 0", on & yzero))
        out(line("Ŷ > 0", on & ~yzero))
        for i, lab in enumerate(C_LABELS):
            out(line(lab, on & (bins == i)))


def d1_report(out, d1: dict) -> None:
    """D1 (plan §7.10, version 39): per published row, C1's error against
    the truth over each variance: ``v̂`` (C1's published), ``v̄`` (C1-avg's)
    and ``s²`` (the estimates' variance over the further samples); msse, the
    pooled ratio ``Σe²/Σv`` and the mean signed ``e/√s²``; rows with no
    ``s²`` (the weighting controls them, or never observed) left out."""
    e, v, vbar, s2, level, gq, tru, yz = (np.concatenate(d1[k]) for k in
                                         ("e", "v", "vbar", "s2", "level", "gq", "truth",
                                          "yzero"))
    ok = s2 > C_V_TINY * np.maximum(tru * tru, 1.0)
    out(f"  D1: C1's errors per published row over each variance ({int((~ok).sum())} rows "
        "with no s² left out)")
    bins = np.digitize(tru, C_BINS[1:-1])

    def line(label, on):
        on = on & ok
        n = int(on.sum())
        if n == 0:
            return f"    {label:>7}: no rows"
        msse = [float(np.mean(e[on] ** 2 / x[on])) for x in (v, vbar, s2)]
        pool = [float(np.sum(e[on] ** 2) / np.sum(x[on])) for x in (v, vbar, s2)]
        bias = float(np.mean(e[on] / np.sqrt(s2[on])))
        return (f"    {label:>7}: n {n:6d}  msse v̂ {msse[0]:7.3f}  v̄ {msse[1]:7.3f}  s² "
                f"{msse[2]:6.3f}  pooled v̂ {pool[0]:6.3f}  v̄ {pool[1]:6.3f}  s² {pool[2]:6.3f}"
                f"  mean e/s {bias:+.3f}")

    for lv, lname in ((1, "block-group rows"), (0, "tract rows")):
        for gflag, gname in ((False, "household-only cells"), (True, "GQ cells")):
            on = (level == lv) & (gq == gflag)
            out(f"  D1, {lname}, {gname}:")
            out(line("all", on))
            out(line("Ŷ = 0", on & yz))
            out(line("Ŷ > 0", on & ~yz))
            for i, lab in enumerate(C_LABELS):
                out(line(lab, on & (bins == i)))


def d2_sums(area) -> list[dict]:
    """D2's sums (plan §7.10, version 40), each within one tract: per block
    group and table, its cells; per tract and table, its tract cells; per
    tract and block-group cell, that cell over the tract's block groups.
    Each entry: ``kind``, ``table``, the tract and the sum's positions in
    the tract's local layout (:meth:`AreaInputs.tract_rows`)."""
    J_T, J_B = area.J_T, area.J_B
    t_tab = np.array([n.split(".", 1)[0] for n in area.tract_cells])
    b_tab = np.array([n.split(".", 1)[0] for n in area.bg_cells])
    sums = []
    for t in range(area.n_tracts):
        members = area.tract_members(t)
        for tab in np.unique(t_tab):
            sums.append({"kind": "tract cells, by table", "table": tab, "tract": t,
                         "pos": np.flatnonzero(t_tab == tab)})
        for j in range(len(members)):
            for tab in np.unique(b_tab):
                sums.append({"kind": "block-group cells, by block group and table",
                             "table": tab, "tract": t,
                             "pos": J_T + j * J_B + np.flatnonzero(b_tab == tab)})
        if len(members) > 1:
            for i in range(J_B):
                sums.append({"kind": "a block-group cell, over the tract's block groups",
                             "table": b_tab[i], "tract": t,
                             "pos": J_T + np.arange(len(members)) * J_B + i})
    return sums


def d2_entries(e, vbar, covs, n_samples, sums, tract_rows) -> dict:
    """Per D2 sum, ``(Σe)²`` and its two variances: ``Σv̄`` (the rows
    independent) and ``1'C̄1`` (the replicate covariance averaged over the
    further samples)."""
    num, diag, cov = (np.empty(len(sums)) for _ in range(3))
    for i, sm in enumerate(sums):
        r = tract_rows[sm["tract"]][sm["pos"]]
        num[i] = e[r].sum() ** 2
        diag[i] = vbar[r].sum()
        cov[i] = covs[sm["tract"]][np.ix_(sm["pos"], sm["pos"])].sum() / n_samples
    return {"num": num, "diag": diag, "cov": cov}


def d2_report(out, d2: dict, sums: list) -> None:
    """D2 (plan §7.10, version 40): C1's errors summed within tables or
    over a tract's block groups, over the sum's variance with the rows
    independent (``Σv̄``) and with the averaged replicate covariance
    (``1'C̄1``); sums with no variance (``1'C̄1`` zero up to rounding) left
    out. Independence would give msse 1 with ``Σv̄`` only if the rows'
    errors were uncorrelated."""
    num, diag, cov = (np.concatenate(d2[k]) for k in ("num", "diag", "cov"))
    reps = len(d2["num"])
    kind = np.tile([sm["kind"] for sm in sums], reps)
    table = np.tile([sm["table"] for sm in sums], reps)
    ok = cov > C_V_TINY * np.maximum(diag, 1.0)
    out(f"  D2: C1's errors summed, over the sum's variance ({int((~ok).sum())} sums with no "
        "variance left out)")

    def line(label, on):
        on = on & ok
        n = int(on.sum())
        if n == 0:
            return f"    {label:>10}: no sums"
        md, mc = float(np.mean(num[on] / diag[on])), float(np.mean(num[on] / cov[on]))
        pd_, pc = (float(num[on].sum() / x[on].sum()) for x in (diag, cov))
        ratio = float(np.median(cov[on] / diag[on]))
        return (f"    {label:>10}: n {n:6d}  msse Σv̄ {md:7.3f}  1'C̄1 {mc:7.3f}  pooled Σv̄ "
                f"{pd_:6.3f}  1'C̄1 {pc:6.3f}  median 1'C̄1/Σv̄ {ratio:6.3f}")

    for kname in dict.fromkeys(kind):
        out(f"  D2, {kname}:")
        on = kind == kname
        out(line("all", on))
        for tab in dict.fromkeys(table[on]):
            out(line(tab, on & (table == tab)))


def d2_puma_entries(e, vbar, covs, n_samples, area, tract_rows) -> dict:
    """D2 across the PUMA (plan §7.10, version 43): per block-group cell, C1's
    errors summed over every block group; per tract cell, over every tract.
    ``(Σe)²`` and two variances: ``Σv̄`` and the averaged replicate covariance
    within each tract summed over tracts (tracts independent)."""
    J_T, J_B, nT, B = area.J_T, area.J_B, area.n_tracts, area.B
    nb = J_B
    num, diag, cov = np.empty(J_T + nb), np.empty(J_T + nb), np.zeros(J_T + nb)
    eT, vT = e[:J_T * nT].reshape(J_T, nT), vbar[:J_T * nT].reshape(J_T, nT)
    eB, vB = e[J_T * nT:].reshape(J_B, B), vbar[J_T * nT:].reshape(J_B, B)
    num[:J_T], diag[:J_T] = eT.sum(axis=1) ** 2, vT.sum(axis=1)
    num[J_T:], diag[J_T:] = eB.sum(axis=1) ** 2, vB.sum(axis=1)
    for t in range(nT):
        C = covs[t] / n_samples
        cov[:J_T] += np.diag(C)[:J_T]
        k = len(area.tract_members(t))
        for j in range(J_B):
            pos = J_T + np.arange(k) * J_B + j
            cov[J_T + j] += C[np.ix_(pos, pos)].sum()
    return {"num": num, "diag": diag, "cov": cov}


def d2_puma_report(out, d2p: dict, area) -> None:
    """D2 across the PUMA, by level and table; sums with no variance left out.
    Well above 1 with the within-tract covariance: errors correlated across
    tracts."""
    num, diag, cov = (np.concatenate(d2p[k]) for k in ("num", "diag", "cov"))
    reps = len(d2p["num"])
    names = list(area.tract_cells) + list(area.bg_cells)
    level = np.tile(np.r_[np.zeros(area.J_T, int), np.ones(area.J_B, int)], reps)
    table = np.tile([n.split(".", 1)[0] for n in names], reps)
    ok = cov > C_V_TINY * np.maximum(diag, 1.0)
    out(f"  D2 across the PUMA: C1's errors per cell summed over every block group or tract "
        f"({int((~ok).sum())} sums with no variance left out)")

    def line(label, on):
        on = on & ok
        n = int(on.sum())
        if n == 0:
            return f"    {label:>10}: no sums"
        md, mc = float(np.mean(num[on] / diag[on])), float(np.mean(num[on] / cov[on]))
        pd_, pc = (float(num[on].sum() / x[on].sum()) for x in (diag, cov))
        return (f"    {label:>10}: n {n:5d}  msse Σv̄ {md:7.3f}  within-tract cov {mc:7.3f}  "
                f"pooled Σv̄ {pd_:6.3f}  within-tract cov {pc:6.3f}")

    for lv, lname in ((1, "block-group cells over the PUMA's block groups"),
                      (0, "tract cells over the PUMA's tracts")):
        on = level == lv
        out(f"  D2 across the PUMA, {lname}:")
        out(line("all", on))
        for tab in dict.fromkeys(table[on]):
            out(line(tab, on & (table == tab)))


def d3_report(out, d3: dict) -> None:
    """D3 (plan §7.10, version 43): per block-group cell, C1's error ``e``
    against ``d = X − E[X | U]`` (the truth's deviation from the model's
    prior mean at the true ``U``): the slope ``Σed/Σd²``, its standard error
    were the errors independent of ``d`` with variance ``v̄`` (``√(Σd²v̄)/Σd²``),
    and the correlation; by group, ``Ŷ``, expected-count bin. A negative
    slope: the estimates already pulled toward the prior mean."""
    e, d, v, group, expct, yz = (np.concatenate(d3[k]) for k in
                                 ("e", "d", "v", "group", "expected", "yzero"))
    yz = yz.astype(bool)
    bins = np.digitize(expct, C_BINS[1:-1])
    out("  D3: C1's block-group errors against the truth's deviation from the prior mean "
        "(at the true U)")

    def line(label, on):
        n = int(on.sum())
        if n < 3:
            return f"    {label:>7}: n {n}"
        dd = float(np.sum(d[on] ** 2))
        if dd == 0:
            return f"    {label:>7}: n {n:6d}  d all zero"
        slope = float(np.sum(e[on] * d[on]) / dd)
        se = float(np.sqrt(np.sum(d[on] ** 2 * v[on])) / dd)
        cor = float(np.corrcoef(e[on], d[on])[0, 1])
        return (f"    {label:>7}: n {n:6d}  slope {slope:+.3f} (se {se:.3f})  corr {cor:+.3f}  "
                f"median |d|/√v̄ {float(np.median(np.abs(d[on]) / np.sqrt(v[on]))):.2f}")

    for g, name in enumerate(C_GROUPS):
        on = group == g
        out(f"  D3, {name}:")
        out(line("all", on))
        out(line("Ŷ = 0", on & yz))
        out(line("Ŷ > 0", on & ~yz))
        for i, lab in enumerate(C_LABELS):
            out(line(lab, on & (bins == i)))


def d4_report(out, d4: dict) -> None:
    """D4 (plan §7.10, version 44): at the true ``U`` and C1-avg-noT's ``Σ``,
    each block-group cell's posterior-mean error split exactly (the mean is
    linear in ``Y``): ``m1 − X = a + b``, ``a = m0 − X`` (the error from the
    true counts, no survey error), ``b = m1 − m0 = K e`` (C1's errors passed
    through); ``bf`` the same with the sign-flipped errors. Each over the
    conditional variance: ``a²``, ``b²``, ``2ab`` and their sum (the msse at
    the true ``U``), real and flipped; cells with no conditional variance
    left out. Under the model ``E[a² + b²]`` is the variance and ``E[2ab]``
    zero."""
    a, b, bf, var, group, expct, yz = (np.concatenate(d4[k]) for k in
                                       ("a", "b", "bf", "var", "group", "expected", "yzero"))
    yz = yz.astype(bool)
    ok = var > 1e-12
    bins = np.digitize(expct, C_BINS[1:-1])
    out(f"  D4: posterior-mean error at the true U split into a = m0 − X and b = K e, over the "
        f"conditional variance ({int((~ok).sum())} cells with none left out)")

    def line(label, on):
        on = on & ok
        n = int(on.sum())
        if n == 0:
            return f"    {label:>7}: no cells"
        w = 1.0 / var[on]
        aa, bb, ab = (float(np.mean(x * w)) for x in (a[on] ** 2, b[on] ** 2, 2 * a[on] * b[on]))
        ff, af = (float(np.mean(x * w)) for x in (bf[on] ** 2, 2 * a[on] * bf[on]))
        return (f"    {label:>7}: n {n:6d}  a² {aa:6.3f}  real: b² {bb:6.3f} 2ab {ab:+7.3f} "
                f"msse {aa + bb + ab:6.3f}   flipped: b² {ff:6.3f} 2ab {af:+7.3f} "
                f"msse {aa + ff + af:6.3f}")

    for g, name in enumerate(C_GROUPS):
        on = group == g
        out(f"  D4, {name}:")
        out(line("all", on))
        out(line("Ŷ = 0", on & yz))
        out(line("Ŷ > 0", on & ~yz))
        for i, lab in enumerate(C_LABELS):
            out(line(lab, on & (bins == i)))


def d5_report(out, d5: dict, n_samples: int) -> None:
    """D5 (plan §7.10, version 46): at the true ``U`` and C1-avg-noT's ``Σ``,
    ``b = K e`` for each further sample's errors, over the conditional
    variance, averaged over the samples and cells: ``e`` the sample's own
    errors (real), the same with a random sign per row (flipped), Gaussian
    with ``v̄`` (rows independent) and Gaussian with the averaged within-tract
    replicate covariance (rows never observed keep the real error in every
    kind); ``a²`` and the real ``2ab`` as in D4. Real near the covariance
    kind and above the independent: the replicates carry the structure;
    real above both: they miss it."""
    real, flip, indep, cov, ab, a, var, group, expct, yz = (
        np.concatenate(d5[k]) for k in ("real", "flip", "indep", "cov", "ab", "a", "var",
                                        "group", "expected", "yzero"))
    yz = yz.astype(bool)
    ok = var > 1e-12
    bins = np.digitize(expct, C_BINS[1:-1])
    out(f"  D5: b = K e over the {n_samples} further samples, over the conditional variance "
        "(at the true U, C1-avg-noT's Σ)")

    def line(label, on):
        on = on & ok
        n = int(on.sum())
        if n == 0:
            return f"    {label:>7}: no cells"
        w = 1.0 / var[on]
        vals = [float(np.mean(x[on] ** 2 * w)) for x in (real, flip, indep, cov)]
        return (f"    {label:>7}: n {n:7d}  a² {float(np.mean(a[on] ** 2 * w)):6.3f}  b²: real "
                f"{vals[0]:6.3f}  flipped {vals[1]:6.3f}  indep {vals[2]:6.3f}  cov "
                f"{vals[3]:6.3f}  real 2ab {float(np.mean(ab[on] * w)):+7.3f}")

    for g, name in enumerate(C_GROUPS):
        on = group == g
        out(f"  D5, {name}:")
        out(line("all", on))
        out(line("Ŷ = 0", on & yz))
        out(line("Ŷ > 0", on & ~yz))
        for i, lab in enumerate(C_LABELS):
            out(line(lab, on & (bins == i)))


def coverage(out, settings, args) -> None:
    """C0, C1, C1-avg, C1-avg-noT, C1-avg-cov-noT, C0-avg-noT, C1-flip-noT,
    D1–D5 (plan §7.10, versions 37–46); ``--c-arms`` the arms fitted
    (``none``: the diagnostics alone)."""
    from pmedm_vb.latent.frame_model import frame_conditional_moments, frame_engine
    from pmedm_vb.latent.generative import controls, draw_sample, frame_units, weight
    from pmedm_vb.latent.tract_shares import diagonal_sigma, with_tables

    g, s = _G, drv._S
    out("=== C0/C1: coverage at the true parameters (plan §7.10) ===")
    out(f"  GQ block groups: {g['gq_note']}")
    frame, tmp = g["frame"], s["area_template"]
    T0 = sp.csr_matrix(s["T0"])
    bands, inst = weighting_inputs()
    hh = g["unit_type"] == "household"
    persons = np.where(hh, bands.sum(axis=1), 1.0)      # as publication()'s
    cells = tmp.columns.bg_src
    gq_cell = np.asarray(abs(T0[~hh]).sum(axis=0)).ravel()[cells] > 0
    B, K = frame.B, s["H"].shape[1]
    theta0 = np.zeros(K)
    out(f"  block groups {B}, tracts {frame.G_tract.size}, block-group cells {cells.size} "
        f"(GQ cells {int(gq_cell.sum())}), tract cells {tmp.columns.tract_src.size}, U "
        f"{B} x {K}; {args.c_draws} replicates per arm, {args.c_udraws} Laplace draws of U")
    group = np.where(~gq_cell[None, :], 0, np.where(frame.gq_ok[:, None], 1, 2))
    group = np.broadcast_to(group, (B, cells.size))
    live_U = frame.A > 0
    nT, J_T = frame.G_tract.size, tmp.columns.tract_src.size
    gq_base = np.asarray(abs(T0[~hh]).sum(axis=0)).ravel() > 0
    row_level = np.r_[np.zeros(J_T * nT, int), np.ones(cells.size * B, int)]
    row_gq = np.r_[np.repeat(gq_base[tmp.columns.tract_src], nT), np.repeat(gq_base[cells], B)]
    out(f"  C1-avg and D1: {args.c_avg_samples} further samples of each replicate's population")
    red = redundant_cells(T0, hh, cells, tmp.columns.tract_src, tmp.bg_cells, tmp.tract_cells)
    flag_T, flag_B = red["tract"], red["bg"]
    core_rows = np.concatenate([
        (np.flatnonzero(flag_T)[:, None] * nT + np.arange(nT)[None, :]).ravel(),
        J_T * nT + (np.flatnonzero(flag_B)[:, None] * B + np.arange(B)[None, :]).ravel()])
    duplicates = np.isin(tmp.columns.tract_src, cells)
    out(f"  -noT arms: rows of redundant cells (over household atoms, a linear combination of "
        f"the block-group cells and the cells before them) given variance {C_DROP:g} (left "
        f"out): tract cells {int(flag_T.sum())} of {J_T} ({int((flag_T & duplicates).sum())} "
        f"the same column as a block-group cell), block-group cells {int(flag_B.sum())} of "
        f"{cells.size}; arms fitted {args.c_arms}")
    for line in red["lines"]:
        out(f"    {line}")
    tract_rows = [tmp.tract_rows(t) for t in range(nT)]       # each tract's rows, local order
    area_rows = tmp.Y.size
    d2_groups = d2_sums(tmp)
    arms = [a for a in args.c_arms if a != "none"]
    # the design, or the G5/G6 diagnostics (--fpc, --full-response, --weighting, --sort)
    design = {"sort_block_group": args.sort == "bg",
              **({"capi_rate": 1.0, "capi_completion": 1.0, "gq_response": 1.0}
                 if args.full_response else {})}
    weighting = {"fpc": args.fpc, "steps": args.weighting}
    out(f"  sample and weighting: fpc {args.fpc}, full response {args.full_response}, "
        f"weighting {args.weighting}, sort {args.sort}"
        + ("" if (args.fpc, args.full_response, args.weighting, args.sort)
           == ("two", False, "full", "bg") else " (a diagnostic, not the design)"))
    from pmedm_vb.latent.calibration import SDR_FACTOR
    for c, m in settings:
        tag = f"c{c:g}-t{m:g}"
        tau, kappa = m * g["tau_ref"], c * s["n_A"]
        out()
        out(f"--- {tag}: tau {tau:.4f}, kappa {kappa:.1f} ---")
        sc = {arm: {k: [] for k in ("pit", "z", "expected", "group", "yzero", "uz", "sharp")}
              for arm in arms}
        notes = {"floored": 0, "avg_published": 0, "negative": 0, "degenerate": 0,
                 "not_converged": 0, "cov_not_pd": 0}
        d1 = {k: [] for k in ("e", "v", "vbar", "s2", "level", "gq", "truth", "yzero")}
        d2 = {k: [] for k in ("num", "diag", "cov")}
        d2p = {k: [] for k in ("num", "diag", "cov")}
        d3 = {k: [] for k in ("e", "d", "v", "group", "expected", "yzero")}
        d4 = {k: [] for k in ("a", "b", "bf", "var", "group", "expected", "yzero")}
        d5 = {k: [] for k in ("real", "flip", "indep", "cov", "ab", "a", "var", "group",
                              "expected", "yzero")}
        for k in range(args.c_draws):
            t0 = time.perf_counter()
            rng = np.random.default_rng([args.seed, TAG_C, round(c * 1000), round(m * 1000), k])
            pop = truth(c, m, k + 1)
            units = frame_units(pop)
            ctl = controls(pop, units, frame, bands, inst)
            smp = draw_sample(units, frame.bg_tract, rng, **design)
            W = weight(units, smp, frame, ctl, bands, inst, **weighting)
            Y1, v_raw, kz = c_rows(units, smp, W, frame, T0, persons, tmp)
            v, floored = c_publish(Y1, v_raw, kz)
            notes["floored"] += floored
            # C1-avg and D1: further independent samples of the same population
            Ys, vs, covs = [], [], None
            for _ in range(args.c_avg_samples):
                smp_s = draw_sample(units, frame.bg_tract, rng, **design)
                W_s = weight(units, smp_s, frame, ctl, bands, inst, **weighting)
                Y_s, v_s, _, L_s = c_rows(units, smp_s, W_s, frame, T0, persons, tmp,
                                          deviations=True)
                Ys.append(Y_s)
                vs.append(v_s)
                if covs is None:
                    covs = [np.zeros((len(r), len(r))) for r in tract_rows]
                for t, r in enumerate(tract_rows):
                    Lt = L_s[r]
                    covs[t] += SDR_FACTOR * (Lt @ Lt.T)
            vbar_raw = np.mean(vs, axis=0)                 # raw replicate variances averaged
            s2 = np.var(Ys, axis=0, ddof=1)                # the estimates' variance over samples
            low = vbar_raw <= C_V_TINY * np.maximum(Y1 * Y1, 1.0)
            v_avg = np.where(low, v, vbar_raw)             # never observed: C1's published
            notes["avg_published"] += int(low.sum())

            def engine_for(var, Y1=Y1, kappa=kappa):
                area = with_tables(tmp, Y1, diagonal_sigma(var, 0.0), tmp.households, tmp.gq)
                return frame_engine(area, s["H"], s["theta"], s["H"], g["logb"], hh,
                                    s["pairs"], frame.A, frame.vacancy, kappa, frame.units,
                                    frame.G_tract, frame.gq_ok, frame.beta)

            eng = engine_for(v)
            yzero = Y1[J_T * nT:].reshape(cells.size, B).T == 0
            v_noT = v_avg.copy()
            v_noT[core_rows] = C_DROP
            # C1-avg-cov-noT: the replicate covariance averaged over the samples, per tract;
            # rows never observed keep C1's published variance alone, the -noT rows dropped
            dropped = np.zeros(area_rows, bool)
            dropped[core_rows] = True
            blocks = []
            for t, r in enumerate(tract_rows):
                Ct = covs[t] / args.c_avg_samples          # a copy: covs feeds D2 below
                off = low[r] | dropped[r]
                Ct[off, :] = 0.0
                Ct[:, off] = 0.0
                Ct[np.flatnonzero(off), np.flatnonzero(off)] = np.where(
                    dropped[r][off], C_DROP, v[r][off])
                blocks.append(Ct)
                if "C1-avg-cov-noT" in args.c_arms:
                    notes["cov_not_pd"] += int(np.linalg.eigvalsh(Ct)[0] <= 0)
            X = np.asarray((pop.counts() @ T0).todense())          # (B, J0)
            truth_x = X[:, cells]
            ev_true = eng.evaluate(theta0, pop.U, gradient=False)
            expected = frame_conditional_moments(eng, ev_true, cells)["prior_mean"]
            # C0: the true counts in area's rows, measured with N(0, Σ̂) exactly
            XT = np.zeros((frame.G_tract.size, X.shape[1]))
            np.add.at(XT, frame.bg_tract, X)
            rows = np.concatenate([XT[:, tmp.columns.tract_src].T.ravel(), truth_x.T.ravel()])
            Y0 = rows + np.sqrt(v) * rng.standard_normal(v.size)
            # C0-avg-noT: the true counts plus N(0, v̄); C1-flip-noT: plus C1's own errors,
            # each row's sign drawn at random (their sizes kept, their structure not)
            Y0_avg = rows + np.sqrt(v_avg) * rng.standard_normal(v.size)
            Y_flip = rows + rng.choice([-1.0, 1.0], v.size) * (Y1 - rows)
            sd_data = np.sqrt(v_avg[J_T * nT:].reshape(cells.size, B).T)
            d1["e"].append(Y1 - rows)
            for key, val in (("v", v), ("vbar", v_avg), ("s2", s2), ("level", row_level),
                             ("gq", row_gq), ("truth", rows), ("yzero", Y1 == 0)):
                d1[key].append(val)
            for key, val in d2_puma_entries(Y1 - rows, v_avg, covs, args.c_avg_samples, tmp,
                                            tract_rows).items():
                d2p[key].append(val)
            # D3: C1's block-group errors against the truth's deviation from the prior mean
            for key, val in (("e", (Y1 - rows)[J_T * nT:].reshape(cells.size, B).T),
                             ("d", truth_x - expected), ("v", sd_data ** 2), ("group", group),
                             ("expected", expected), ("yzero", yzero)):
                d3[key].append(np.asarray(val).ravel())
            # D4: at the true U, with C1-avg-noT's Σ, the posterior mean from the true counts
            # (m0), from C1's Ŷ (m1) and from the sign-flipped Ŷ (mf); m1 − X = (m0 − X) + K e
            e_noT = engine_for(v_noT)
            post = {}
            for name, data in (("m0", rows), ("m1", Y1), ("mf", Y_flip)):
                e_d = e_noT.with_data(data)
                post[name] = frame_conditional_moments(
                    e_d, e_d.evaluate(theta0, pop.U, gradient=False), cells)
            for key, val in (("a", post["m0"]["mean"] - truth_x),
                             ("b", post["m1"]["mean"] - post["m0"]["mean"]),
                             ("bf", post["mf"]["mean"] - post["m0"]["mean"]),
                             ("var", post["m0"]["var"]), ("group", group),
                             ("expected", expected), ("yzero", yzero)):
                d4[key].append(np.asarray(val).ravel())
            # D5: K e over the further samples' own errors (real, sign-flipped) and Gaussian
            # errors with v̄ (rows independent) or with the averaged within-tract replicate
            # covariance; rows never observed keep each sample's real error in every kind
            m0 = post["m0"]["mean"]
            factors = []
            for t, r in enumerate(tract_rows):
                live = ~low[r]
                lam, Q = np.linalg.eigh((covs[t] / args.c_avg_samples)[np.ix_(live, live)])
                factors.append((r[live], Q * np.sqrt(np.clip(lam, 0.0, None))))

            def passed(err, e_noT=e_noT, m0=m0, rows=rows, U=pop.U):
                e_d = e_noT.with_data(rows + err)
                return frame_conditional_moments(
                    e_d, e_d.evaluate(theta0, U, gradient=False), cells)["mean"] - m0

            for Y_s in Ys:
                es = Y_s - rows
                indep = es.copy()
                indep[~low] = np.sqrt(v_avg[~low]) * rng.standard_normal(int((~low).sum()))
                gcov = es.copy()
                for r_live, Lf in factors:
                    gcov[r_live] = Lf @ rng.standard_normal(Lf.shape[1])
                flip = rng.choice([-1.0, 1.0], es.size) * es
                b_real = passed(es)
                d5["real"].append(b_real.ravel())
                d5["ab"].append((2.0 * (m0 - truth_x) * b_real).ravel())
                for key, err in (("flip", flip), ("indep", indep), ("cov", gcov)):
                    d5[key].append(passed(err).ravel())
                for key, val in (("a", m0 - truth_x), ("var", post["m0"]["var"]),
                                 ("group", group), ("expected", expected), ("yzero", yzero)):
                    d5[key].append(np.asarray(val).ravel())
            for key, val in d2_entries(Y1 - rows, v_avg, covs, args.c_avg_samples, d2_groups,
                                       tract_rows).items():
                d2[key].append(val)
            for arm in arms:
                if arm == "C0":
                    e = eng.with_data(Y0)
                elif arm == "C1":
                    e = eng
                elif arm == "C1-avg":
                    e = engine_for(v_avg)
                elif arm == "C1-avg-noT":
                    e = engine_for(v_noT)
                elif arm == "C0-avg-noT":
                    e = engine_for(v_noT).with_data(Y0_avg)
                elif arm == "C1-flip-noT":
                    e = engine_for(v_noT).with_data(Y_flip)
                else:
                    e = engine_for(v_noT).with_sigma_blocks(blocks)
                arm_rng = np.random.default_rng([args.seed, TAG_C, round(c * 1000),
                                                 round(m * 1000), k, C_ARMS.index(arm) + 1])
                fit, sd, Us = c_fit(e, tau, theta0, args.c_udraws, arm_rng)
                notes["not_converged"] += int(not fit.converged)
                sc[arm]["uz"].append(((pop.U - fit.U) / sd)[live_U].ravel())
                pit, z, degenerate, negative, sd_post = c_counts(e, theta0, Us, cells, truth_x,
                                                                 arm_rng)
                notes["negative"] += negative
                notes["degenerate"] += int(degenerate.sum())
                keep = ~degenerate
                for key, val in (("pit", pit), ("z", z), ("expected", expected),
                                 ("group", group), ("yzero", yzero),
                                 ("sharp", sd_post / sd_data)):
                    sc[arm][key].append(np.asarray(val)[keep])
            out(f"  replicate {k + 1}/{args.c_draws}: {time.perf_counter() - t0:.0f} s")
        out(f"  notes: {notes} (floored: estimates with no replicate variance up to rounding, given 1; "
            "negative: conditional variances below 0, set to 0; degenerate: cells with no "
            "predictive variance, left out; avg_published: rows whose averaged variance is zero "
            "up to rounding, given C1's published variance; cov_not_pd: tract blocks of the "
            "averaged covariance not positive definite (before the model's part); coverage "
            "from the randomized PIT; "
            "Ŷ = 0 by C1's estimate)")
        d1_report(out, d1)
        d2_report(out, d2, d2_groups)
        d2_puma_report(out, d2p, tmp)
        d3_report(out, d3)
        d4_report(out, d4)
        d5_report(out, d5, args.c_avg_samples)
        for arm in arms:
            uz = np.concatenate(sc[arm]["uz"])
            out(f"  {arm}, U (block groups with housing units): z mean {uz.mean():.3f}, sd "
                f"{uz.std():.3f} ({'in band' if 0.9 <= uz.std() <= 1.1 else 'outside 0.9-1.1'}),"
                f" |z|>3 {(np.abs(uz) > 3).mean():.4f}")
            c_report(out, arm, sc[arm])


def concentration(out, P_truth, U_truth, live, m_truth) -> None:
    """G2's report: how concentrated ``p^H_b`` is (module notes)."""
    from pmedm_vb.latent.generative import household_probabilities

    s, g = drv._S, _G
    q = [0, 0.1, 0.5, 0.9, 1]
    z = np.random.default_rng([s["args"].seed, TAG_SWEEP]).standard_normal(U_truth.shape)

    def line(label, P):
        neff = 1.0 / (P ** 2).sum(axis=0)
        out(f"  {label}: effective atoms {np.round(np.quantile(neff, q), 1).tolist()}; "
            f"largest p {np.round(np.quantile(P.max(axis=0), q), 3).tolist()}")

    out(f"  concentration of p^H_b over the {int(live.sum())} block groups with housing units "
        f"(quantiles {q}; {g['hh'].size} household atoms):")
    line("u_b = 0 (the PUMA's p)", household_probabilities(
        g["log_base_hh"], s["H"], np.zeros((1, U_truth.shape[1])), g["hh"]))
    line(f"the truth's u_b (m = {m_truth:g})", P_truth)
    for m in TAU_SWEEP:
        line(f"u_b = {m:g} tau_ref z", household_probabilities(
            g["log_base_hh"], s["H"], m * g["tau_ref"] * z[live], g["hh"]))


def main() -> None:
    parser = drv.build_parser()
    for action in parser._actions:          # the step 6 driver's --phase: unused here
        if action.dest == "phase":
            action.required, action.default = False, "final"
    parser.add_argument("--settings", nargs="+", required=True, help="c:m pairs")
    parser.add_argument("--checks", nargs="+", choices=("g1", "g2", "g3", "g4", "g5", "g6", "g7", "g8", "v1",
                                                  "g9", "r1", "r2", "c"), required=True)
    parser.add_argument("--redraws", type=int, default=400,
                        help="G3–G6's sample redraws per setting")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--g9-draws", type=int, default=20, help="G9's samples per setting")
    parser.add_argument("--r1-draws", type=int, default=20, help="R1's samples per setting")
    parser.add_argument("--r2-draws", type=int, default=20, help="R2's samples per setting")
    parser.add_argument("--c-draws", type=int, default=20,
                        help="C0/C1's replicates (population, sample, data) per setting")
    parser.add_argument("--c-udraws", type=int, default=200,
                        help="C0/C1's Laplace draws of U per fit")
    parser.add_argument("--c-avg-samples", type=int, default=20,
                        help="C1-avg and D1's further samples per replicate")
    parser.add_argument("--c-arms", nargs="+", default=list(C_ARMS), choices=(*C_ARMS, "none"),
                        help="C's arms fitted (D1, D2 and D3 always); none: no fitting")
    parser.add_argument("--combos", type=int, default=20,
                        help="G2's random combinations of the functionals")
    parser.add_argument("--batches", type=int, default=50, help="G2's batches of the draws")
    parser.add_argument("--fpc", choices=("two", "single", "off"), default="two",
                        help="G5/G6/C: the tract finite population correction: two (the design), "
                        "single or off (diagnostics)")
    parser.add_argument("--full-response", action="store_true",
                        help="G5/G6/C diagnostic: every selected unit interviewed, no CAPI subsample")
    parser.add_argument("--weighting", choices=("full", "no-rake", "base"), default="full",
                        help="G5/G6/C: L5's steps: full (the design), no-rake (step 5 left out) or "
                        "base (steps 3-5 left out) (diagnostics)")
    parser.add_argument("--sort", choices=("bg", "tract"), default="bg",
                        help="G5/G6/C: the frames' sort: bg (tract, block group, random; the "
                        "design) or tract (tract, random; a diagnostic)")
    parser.set_defaults(draws=1000, replicates=10)
    args = parser.parse_args()
    os.environ.setdefault(OFFLINE_ENV, "1")
    settings = [tuple(map(float, x.split(":"))) for x in args.settings]
    lines = []

    def out(text=""):
        print(text, flush=True)
        lines.append(str(text))
        write_text(args.report, "\n".join(lines) + "\n")

    pd.set_option("display.width", 200)
    (args.out / str(args.puma)).mkdir(parents=True, exist_ok=True)
    setup(args)
    out(f"PLAN_generative.md §6: settings {args.settings}, checks {args.checks}, "
        f"replicates {args.replicates}, draws {args.draws}, seed {args.seed}; G5/G6/C: fpc "
        f"{args.fpc}, full response {args.full_response}, weighting {args.weighting}, "
        f"sort {args.sort}")
    for name in args.checks:
        out()
        {"g1": g1, "g2": g2, "g3": g3, "g4": g4, "g5": g5, "g6": g6, "g7": g7, "g8": g8,
         "v1": v1, "g9": g9, "r1": r1, "r2": r2, "c": coverage}[name](out, settings, args)
    out()
    out("done")


if __name__ == "__main__":
    main()
