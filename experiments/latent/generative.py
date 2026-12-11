"""The generative pathway's simulator and its checks (``PLAN_generative.md``
version 9, §6). This version: G1 and G2 (layers L0–L3,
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
"""

from __future__ import annotations

import json
import os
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
        _G["atoms"] = original(*a, **k)
        return _G["atoms"]

    atoms_mod.load_atoms = keep_atoms
    try:
        drv.setup(args)
    finally:
        atoms_mod.load_atoms = original
    s = drv._S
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
    frame = Frame(A=np.rint(np.maximum(total, 0.0)).astype(np.int64), G_tract=G_tract,
                  bg_tract=s["bg_tract"], vacancy=float(vacant.sum() / total.sum()))
    unit_type = np.asarray(_G["atoms"].unit_type)
    logb = s["logb_zones"][:, 0]
    _G.update(frame=frame, tau_ref=tau_ref, unit_type=unit_type, logb=logb,
              log_base_hh=logb + np.asarray(s["H"] @ s["theta"], float).ravel(),
              hh=np.flatnonzero(unit_type == "household"),
              gq=np.flatnonzero(unit_type != "household"))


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
    from scipy.stats import norm

    k = len(ruled_z)
    z_star = float(norm.isf(FAMILY_ALPHA / (2 * k)))
    vals = np.array([z for _, z in ruled_z])
    bad = [(lab, z) for lab, z in ruled_z if not abs(z) <= z_star]     # NaN counts as bad
    worst = max(ruled_z, key=lambda x: abs(x[1]) if np.isfinite(x[1]) else np.inf)
    out()
    out(f"G2: {k} ruled z values (bins from expected count {RULED_FROM:g} and the "
        f"combinations; means and variances; every layer and setting); Bonferroni at "
        f"family-wise {FAMILY_ALPHA:g}: z* = {z_star:.3f}; largest |z| {abs(worst[1]):.3f} "
        f"({worst[0]}); |z| > 3: {int((np.abs(vals) > 3).sum())}")
    for lab, z in bad:
        out(f"  over z*: {lab} = {z:.3f}")
    verdict = not bad and exact_all
    out(f"G2 {'PASS' if verdict else 'FAIL'} (every ruled |z| <= z* and totals exact)")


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
    parser.add_argument("--checks", nargs="+", choices=("g1", "g2"), required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--combos", type=int, default=20,
                        help="G2's random combinations of the functionals")
    parser.add_argument("--batches", type=int, default=50, help="G2's batches of the draws")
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
        f"replicates {args.replicates}, draws {args.draws}, seed {args.seed}")
    for name in args.checks:
        out()
        {"g1": g1, "g2": g2}[name](out, settings, args)
    out()
    out("done")


if __name__ == "__main__":
    main()
