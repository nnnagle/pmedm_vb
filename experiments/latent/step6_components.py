"""§29 (``PLAN_latent_step6.md`` version 29): the model's components against
SBG-M's truth, one at a time. Stage 1 (no survey): C1–C3; stage S0
(DGP-A with the Gaussian survey): C4–C10.

    python experiments/latent/step6_components.py <step6_stage2.py's arguments> \\
        --phase final --settings 2:2 0.25:2 --components c1 c2 c3 --report $HOME/s6_c123.txt

The driver's setup runs once; nothing is written but the report.

* **C1** (tables from counts): today's SBG-M truth (the PUMA's records,
  :func:`step6_stage2.sbg_truth`) put on the atoms, through the model's
  operator (``T0``, the columns' map; the engine's ``stack_weighted``) against
  the truth's tables from the problem's own ``X`` (``truth.tables``), on the
  kept rows of the default tables. Pass: max abs difference ≤ 1e-6.
* **C2** (mean structure): DGP-A's ``p_b`` at ``U_true``
  (:func:`~pmedm_vb.latent.components.atom_probabilities`) against the
  engine's (``probabilities``), and the functionals' means ``N_b E_p[g]``.
  Pass: max abs difference ≤ 1e-10 (p), relative ≤ 1e-8 (means, over cells
  with a mean ≥ 1e-6). Recorded beside it, against today's SBG-M (records
  only): the model's mass off the PUMA's records and the functionals' means
  by expected count.
* **C3** (counts given ``U`` and ``N_b``): the Dirichlet-multinomial's
  moments in closed form (:func:`~pmedm_vb.latent.components.dirmult_moments`)
  against the model's ``n_b E_p[g]`` and ``c_b Var_p(g)`` (``c_b`` from
  ``covariance_weights``) at the true shares. Pass: every variance ratio in
  0.99–1.01 and means equal to a relative 1e-8. Then the shape:
  ``--c3-draws`` DGP-A draws in ``--c3-block-groups`` block groups
  (replicate 0), by expected count: the share of draws at 0, the skewness,
  and the share inside the model's Gaussian 50% and 90% intervals.

``--replicates`` per setting (``c:τ multiple``); U as SBG-M's (the same
seeds).

**Stage S0** (``--stage s0``; §29 sections 1–2): one task per setting and
replicate (``--task``, replicate fastest; ``step6_components.sbatch``), its
files in ``--results``/s0/<setting>/r<k>; without ``--task``, the report.
DGP-A's counts over every atom (:func:`~pmedm_vb.latent.components.draw_truth_atoms`)
at ``U_true``; ``Σ_L``, ``sigma_blocks`` at the true rows with the
composition inflation off, the variance model fitted to the real data; S0's
survey: leaves ``true + N(0, Σ_L)``, aggregates their sums. The model's ``Σ``
is ``sigma_blocks`` at the true rows (inflation on). Two datasets: **I**, the
model's own (counts from its Gaussian prior at the truth's ``p``, ``n``, ``c``,
:func:`~pmedm_vb.latent.components.gaussian_prior_draw`; rows with noise
from the model's ``Σ``), and **M**, DGP-A's counts with S0's survey.

* **C4**: ``--redraws`` S0 surveys: the leaves' variance against ``Σ_L`` by
  true count (pass 0.95–1.05), ``q/n`` on the kept leaves (0.97–1.03); the
  households' against their exact ``Sx``.
* **C5**: the totals module (``cut_totals`` with ``Sx`` exact, ``N_A`` true) on
  M's households: z sd 0.9–1.1, 90% coverage 0.85–0.95.
* **C6** (I) / **C7** (M): the exact Gaussian conditional of every
  functional (``tract_joint_moments``) at ``U_true`` and the true shares;
  §0's items in every bin (C6) or bins from 3 (C7).
* **C8** (I) / **C9** (M): ``U``'s MAP and Laplace sd at the true shares;
  z_U sd 0.9–1.1, share beyond 1.96 0.04–0.06, |mean| ≤ 0.05.
* **C10** (I, M): the assembly (totals module, MAP, ``--draws`` joint
  draws) on the fitted cells, the totals and B23025, B25044; §0 from bin 3.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import step6_stage2 as drv

from pmedm_vb.data.cache import OFFLINE_ENV
from pmedm_vb.progress import write_text

BINS = [-np.inf, 0.1, 1, 3, 10, 30, 100, 300, 1000, np.inf]


def engine_for(c: float, m: float):
    """A diagonal-``Σ`` engine over the kept block groups (C1–C3 use only its
    layout, probabilities and nothing of ``Σ``)."""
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
    N_A = float(s["N_int"][s["keep"]].sum())
    return tract_share_engine(area, s["H"], s["theta"], s["G"], s["logb_zones"], s["pairs"],
                              N_A, c * s["n_A"])


def log_base() -> np.ndarray:
    s = drv._S
    return s["logb_zones"][:, 0] + np.asarray(s["H"] @ s["theta"], float).ravel()


def c1(out, settings, args):
    s = drv._S
    keep, rows_map = s["keep"], s["rows_map"]
    with np.load(args.inputs / str(args.puma) / "records.npz") as rec:
        atom_row = rec["atom_row"]
    T0 = s["T0"]
    M = T0.shape[0]
    rs = s["rs"]
    out("=== C1: tables from counts (the model's operator against the problem's X) ===")
    worst = 0.0
    for c, m in settings:
        eng = engine_for(c, m)
        for k in range(args.replicates):
            truth, _, _ = drv.sbg_truth(k, c, m)
            true_B, true_T = truth.tables(s["X_B"], s["X_T"], s["bg_tract"], s["nT"])
            ref = drv.default_rows(true_T, true_B)[rows_map]
            C = truth.counts.astype(float)                        # (B, R)
            A = sp.csr_matrix((np.ones(atom_row.size), (atom_row, np.arange(atom_row.size))),
                              shape=(M, atom_row.size))
            Catoms = np.asarray(A @ C.T)                          # (M, B)
            mu = np.asarray(T0.T @ Catoms[:, keep])               # (J0, B_kept)
            got = eng.stack_weighted(mu, np.ones(int(keep.sum())))
            d = np.abs(got - ref)
            worst = max(worst, float(d.max()))
            bad = np.flatnonzero(d > 1e-6)
            tabs = pd.Series(np.asarray(rs.row_table)[rows_map[bad]]).value_counts().to_dict()
            out(f"  c{c:g}-t{m:g} replicate {k}: rows {d.size}, max abs difference "
                f"{d.max():.3g}, rows over 1e-6 {bad.size} {tabs if bad.size else ''}")
    out(f"C1 {'PASS' if worst <= 1e-6 else 'FAIL'} (max abs difference {worst:.3g})")


def c2(out, settings, args):
    from pmedm_vb.latent.components import atom_probabilities

    s = drv._S
    keep = s["keep"]
    with np.load(args.inputs / str(args.puma) / "records.npz") as rec:
        atom_row = rec["atom_row"]
    Gf = s["fs"].fun.G.tocsr()
    lb = log_base()
    N = s["N_int"][keep].astype(float)
    on_records = np.zeros(lb.size, bool)
    on_records[atom_row] = True
    out("=== C2: mean structure (DGP-A's p_b and the engine's, at U_true) ===")
    out(f"  atoms {lb.size}, with a finite log base {int(np.isfinite(lb).sum())}, the PUMA's "
        f"records {atom_row.size} (distinct atoms {np.unique(atom_row).size})")
    worst_p, worst_m = 0.0, 0.0
    support = []
    for c, m in settings:
        eng = engine_for(c, m)
        for k in range(args.replicates):
            _, U_true, _ = drv.sbg_truth(k, c, m)
            U = U_true[keep]
            P_dgp = atom_probabilities(lb, s["G"], U)
            P_eng = eng.probabilities(np.zeros(s["G"].shape[1]), U)
            dp = float(np.abs(P_dgp - P_eng).max())
            mean_dgp = N[:, None] * np.asarray(Gf.T @ P_dgp).T
            mean_eng = N[:, None] * np.asarray(Gf.T @ P_eng).T
            big = np.abs(mean_dgp) >= 1e-6
            dm = float((np.abs(mean_eng - mean_dgp)[big] / np.abs(mean_dgp[big])).max())
            worst_p, worst_m = max(worst_p, dp), max(worst_m, dm)
            # today's SBG-M: p over the PUMA's records, summed to the atoms
            P_rec = atom_probabilities(lb[atom_row], s["G"][atom_row], U)
            P_sbgm = np.zeros_like(P_eng)
            np.add.at(P_sbgm, atom_row, P_rec)
            mean_sbgm = N[:, None] * np.asarray(Gf.T @ P_sbgm).T
            support.append(pd.DataFrame({
                "setting": f"c{c:g}-t{m:g}", "expected": mean_dgp.ravel(),
                "rel": ((mean_sbgm - mean_dgp) / np.maximum(np.abs(mean_dgp), 1e-12)).ravel(),
                "diff": (mean_sbgm - mean_dgp).ravel()}))
            off = 1.0 - P_eng[on_records].sum(axis=0)
            out(f"  c{c:g}-t{m:g} replicate {k}: max |p diff| {dp:.3g}, max relative mean "
                f"diff {dm:.3g}; the model's mass off the PUMA's records: median "
                f"{np.median(off):.3f}, range {off.min():.3f}-{off.max():.3f}")
    out(f"C2 {'PASS' if worst_p <= 1e-10 and worst_m <= 1e-8 else 'FAIL'} "
        f"(max |p diff| {worst_p:.3g}, max relative mean diff {worst_m:.3g})")
    f = pd.concat(support, ignore_index=True)
    f["bin"] = pd.cut(f["expected"], BINS, right=False)
    t = f.groupby(["setting", "bin"], observed=True).agg(
        cells=("rel", "size"), mean_rel=("rel", "mean"), mean_abs_rel=("rel", lambda x: x.abs().mean()),
        rms_diff=("diff", lambda x: float(np.sqrt(np.mean(x ** 2)))))
    out("recorded: today's SBG-M (records only) against DGP-A, the functionals' means by DGP-A's "
        "expected count (rel = (SBG-M - DGP-A) / DGP-A)")
    out(t.round(4).to_string())


def c3(out, settings, args):
    from pmedm_vb.latent.components import atom_probabilities, dirmult_moments
    from pmedm_vb.latent.free_shares import covariance_weights

    s = drv._S
    keep = s["keep"]
    Gf = s["fs"].fun.G.tocsr()
    lb = log_base()
    N = s["N_int"][keep].astype(float)
    N_A = float(N.sum())
    shares = N / N_A
    out("=== C3: counts given U and N_b (the Dirichlet-multinomial against the model's Gaussian) ===")
    worst_v, worst_m = 0.0, 0.0
    shape = []
    for c, m in settings:
        kappa = c * s["n_A"]
        n_mod = N_A * shares
        c_mod, _ = covariance_weights(shares, N_A, kappa)
        alpha = kappa * shares
        for k in range(args.replicates):
            _, U_true, _ = drv.sbg_truth(k, c, m)
            P = atom_probabilities(lb, s["G"], U_true[keep])
            mean_d, var_d = dirmult_moments(P, N, alpha, Gf)
            Eg = np.asarray(Gf.T @ P).T
            E2 = np.asarray(Gf.multiply(Gf).T @ P).T
            mean_m = n_mod[:, None] * Eg
            var_m = c_mod[:, None] * np.maximum(E2 - Eg ** 2, 0.0)
            live = var_d > 1e-12
            ratio = var_d[live] / var_m[live]
            big = np.abs(mean_d) >= 1e-6
            dm = float((np.abs(mean_m - mean_d)[big] / np.abs(mean_d[big])).max())
            worst_v = max(worst_v, float(np.abs(ratio - 1).max()))
            worst_m = max(worst_m, dm)
            out(f"  c{c:g}-t{m:g} replicate {k}: variance ratio (DGP / model) "
                f"{ratio.min():.6f}-{ratio.max():.6f}, max relative mean diff {dm:.3g}")
            if k == 0:
                shape.append(shape_draws(c, m, P, N, alpha, Gf, mean_m, var_m, args))
    out(f"C3 moments {'PASS' if worst_v <= 0.01 and worst_m <= 1e-8 else 'FAIL'} "
        f"(max |variance ratio - 1| {worst_v:.3g}, max relative mean diff {worst_m:.3g})")
    f = pd.concat(shape, ignore_index=True)
    f["bin"] = pd.cut(f["expected"], BINS, right=False)
    t = f.groupby(["setting", "bin"], observed=True).agg(
        cells=("p0", "size"), p0_dgp=("p0", "mean"), p0_gauss=("p0_gauss", "mean"),
        skew=("skew", "mean"), in50=("in50", "mean"), in90=("in90", "mean"))
    out("shape (replicate 0, draws in the chosen block groups): p0_dgp the share of draws at 0, "
        "p0_gauss the Gaussian's mass below 0.5; in50/in90 the share of draws inside the "
        "Gaussian's central 50% and 90% intervals (0.5 and 0.9 if Gaussian)")
    out(t.round(3).to_string())


def shape_draws(c, m, P, N, alpha, Gf, mean_m, var_m, args) -> pd.DataFrame:
    from scipy.stats import norm

    rng = np.random.default_rng([args.seed, 629, round(c * 1000), round(m * 1000)])
    B = N.size
    chosen = np.unique(np.linspace(0, B - 1, min(args.c3_block_groups, B)).round().astype(int))
    rows = []
    for b in chosen:
        live = P[:, b] > 0
        a = np.maximum(alpha[b] * P[live, b], 1e-300)
        Gl = Gf[np.flatnonzero(live)]
        vals = np.empty((args.c3_draws, Gf.shape[1]))
        for i in range(args.c3_draws):
            g = rng.gamma(a)
            x = rng.multinomial(int(N[b]), g / g.sum())
            vals[i] = Gl.T @ x
        mu, sd = mean_m[b], np.sqrt(var_m[b])
        ok = sd > 0
        z = (vals[:, ok] - mu[ok]) / sd[ok]
        cen = vals[:, ok] - vals[:, ok].mean(axis=0)
        m2 = np.mean(cen ** 2, axis=0)
        skew = np.where(m2 > 0, np.mean(cen ** 3, axis=0) / np.maximum(m2, 1e-300) ** 1.5, 0.0)
        rows.append(pd.DataFrame({
            "setting": f"c{c:g}-t{m:g}", "expected": mu[ok], "p0": np.mean(vals[:, ok] == 0, axis=0),
            "p0_gauss": norm.cdf((0.5 - mu[ok]) / sd[ok]), "skew": skew,
            "in50": np.mean(np.abs(z) <= norm.ppf(0.75), axis=0),
            "in90": np.mean(np.abs(z) <= norm.ppf(0.95), axis=0)}))
    return pd.concat(rows, ignore_index=True)


# --------------------------------------------------------------------------
# Stage S0: DGP-A with the Gaussian survey (C4-C10), one (setting, replicate)
# per task
# --------------------------------------------------------------------------

TAG_S0 = 631
REDUCED_HELD = ("B23025", "B25044")          # C10's held-out tables (the user, 2026-12-08)


def s0_context():
    """What every S0 task of a setting shares: the variance model (fitted to
    the real data's pairs), the kept area and its tract rows."""
    from pmedm_vb.latent.stage2_sigma import variance_model
    from pmedm_vb.latent.tract_shares import (
        diagonal_sigma,
        drop_block_groups,
        with_tables,
    )

    s = drv._S
    d = drv.real_data()
    model = variance_model(s["rs"], d.Y, d.v_fit, d.tot_est, d.tot_var)
    model.leaf_fallback = np.asarray(d.v_floor, float).copy()
    model.total_fallback = dict(d.tot_var_floor)
    tmp = s["area_template"]
    area0 = drop_block_groups(with_tables(tmp, tmp.Y, diagonal_sigma(np.ones(tmp.Y.size), 1.0),
                                          tmp.households, tmp.gq), s["keep"])
    kept_full_rows = [s["rows_map"][area0.tract_rows(t)] for t in range(area0.n_tracts)]
    return model, area0, kept_full_rows


def engine_with(Y_full, households, gq, N_A, kappa, blocks):
    from pmedm_vb.latent.tract_shares import (
        dense_tract_share_engine,
        diagonal_sigma,
        drop_block_groups,
        with_tables,
    )

    s = drv._S
    tmp = s["area_template"]
    area = drop_block_groups(with_tables(tmp, Y_full, diagonal_sigma(np.ones(tmp.Y.size), 1.0),
                                         households, gq), s["keep"])
    return dense_tract_share_engine(area, s["H"], s["theta"], s["G"], s["logb_zones"],
                                    s["pairs"], N_A, kappa, blocks)


def household_rows() -> np.ndarray:
    """``(B, J_hh)``: each block group's rows of the household table's leaves
    (full layout)."""
    from pmedm_vb.assemble.allcells import table_leaves
    from pmedm_vb.latent.area import HOUSEHOLD_TABLE

    s = drv._S
    tmp = s["area_template"]
    cols = np.asarray(table_leaves(s["pdef"].bg_constraints, HOUSEHOLD_TABLE), int)
    return tmp.J_T * s["nT"] + cols[None, :] * s["B"] + np.arange(s["B"])[:, None]


def exact_scores(fs, mean, blocks, truth_bg, expected_bg, kept, bg_tract_kept, nT) -> pd.DataFrame:
    """Exact Gaussian conditionals (``tract_joint_moments``) scored against
    ``truth``: per level the e, the coverage and the expected count."""
    from scipy.stats import norm

    var_bg = np.zeros_like(mean)
    tr_mean = np.zeros((nT, mean.shape[1]))
    tr_var = np.zeros_like(tr_mean)
    for t, (mem, C) in enumerate(blocks):
        var_bg[mem] = np.diagonal(C, axis1=1, axis2=2).T
        tr_mean[t] = mean[mem].sum(axis=0)
        tr_var[t] = C.sum(axis=(1, 2))
    tr_truth = np.zeros_like(tr_mean)
    tr_exp = np.zeros_like(tr_mean)
    np.add.at(tr_truth, bg_tract_kept, truth_bg)
    np.add.at(tr_exp, bg_tract_kept, expected_bg)
    frames = []
    for level, M_, V_, T_, X_ in (("block group", mean, var_bg, truth_bg, expected_bg),
                                  ("tract", tr_mean, tr_var, tr_truth, tr_exp)):
        cols = np.flatnonzero((fs.level == level) | (level == "tract"))
        sd = np.sqrt(np.maximum(V_[:, cols], 0.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            e = np.where(sd > 0, (M_[:, cols] - T_[:, cols]) / sd, np.nan)
        areas = kept if level == "block group" else np.arange(nT)
        tracts = bg_tract_kept if level == "block group" else np.arange(nT)
        frames.append(pd.DataFrame({
            "level": level, "area": np.repeat(areas, cols.size),
            "tract": np.repeat(tracts, cols.size), "cls": np.tile(fs.fun.cls[cols], M_.shape[0]),
            "expected": X_[:, cols].ravel(), "e": e.ravel(),
            "cover50": (np.abs(e) <= norm.ppf(0.75)).ravel(),
            "cover90": (np.abs(e) <= norm.ppf(0.95)).ravel()}))
    return pd.concat(frames, ignore_index=True)


def reduced_functionals(fs):
    from pmedm_vb.latent.posterior import Functionals

    table = np.array([c.split(".", 1)[0] if c else "" for c in fs.cell])
    cols = np.flatnonzero((fs.fun.cls == "fitted") | (fs.fun.cls == "total")
                          | np.isin(table, REDUCED_HELD))
    sub = drv.FunctionalSet(Functionals(G=fs.fun.G[:, cols].tocsc(), cls=fs.fun.cls[cols],
                                        names=fs.fun.names[cols]), fs.level[cols], fs.cell[cols])
    return sub, cols


def draw_scores(fs, samples, truth_bg, expected_bg, bg_tract_kept, nT) -> pd.DataFrame:
    from pmedm_vb.latent.calibration import interval_stats

    S_bg = samples.astype(float)
    S_tr = np.zeros((S_bg.shape[0], nT, S_bg.shape[2]))
    for j, t in enumerate(bg_tract_kept):
        S_tr[:, t] += S_bg[:, j]
    tr_truth = np.zeros((nT, truth_bg.shape[1]))
    tr_exp = np.zeros_like(tr_truth)
    np.add.at(tr_truth, bg_tract_kept, truth_bg)
    np.add.at(tr_exp, bg_tract_kept, expected_bg)
    frames = []
    for level, Sl, T_, X_ in (("block group", S_bg, truth_bg, expected_bg),
                              ("tract", S_tr, tr_truth, tr_exp)):
        cols = np.flatnonzero((fs.level == level) | (level == "tract"))
        st = interval_stats(Sl[:, :, cols], T_[:, cols])
        sd = st["sd"]
        with np.errstate(divide="ignore", invalid="ignore"):
            e = np.where(sd > 0, (st["mean"] - T_[:, cols]) / sd, np.nan)
        frames.append(pd.DataFrame({
            "level": level, "cls": np.tile(fs.fun.cls[cols], Sl.shape[1]),
            "expected": X_[:, cols].ravel(), "e": e.ravel(),
            "cover50": np.asarray(st["cover50"]).ravel(), "cover90": np.asarray(st["cover90"]).ravel()}))
    return pd.concat(frames, ignore_index=True)


def s0_setup(args, c: float, m: float, k: int):
    """What S0's tasks share: DGP-A's truth at replicate ``k`` (``U`` as
    SBG-M's), the model's ``p``, ``n``, ``c`` at the truth, the model's ``Σ``
    and S0's ``Σ_L`` at the true rows, and S0's noise (leaves from ``Σ_L``,
    aggregate rows their sums)."""
    import time
    from types import SimpleNamespace

    from scipy.linalg import cholesky

    from pmedm_vb.latent.components import draw_truth_atoms
    from pmedm_vb.latent.free_shares import shares_to_psi
    from pmedm_vb.latent.stage2_sigma import sigma_blocks

    t0 = time.perf_counter()
    s = drv._S
    rs, keep, rows_map, omega2 = s["rs"], s["keep"], s["rows_map"], s["omega2"]
    nT, B = s["nT"], s["B"]
    kept = np.flatnonzero(keep)
    bg_tract_kept = s["bg_tract"][kept]
    fs, T0, Gf = s["fs"], s["T0"], s["fs"].fun.G.tocsr()
    tau, kappa = m * s["tau_ref_g"], c * s["n_A"]
    theta0 = np.zeros(s["G"].shape[1])
    model, area0, kept_full_rows = s0_context()
    timing = {}

    # ---- the truth (DGP-A) ---------------------------------------------------
    N = s["N_int"].astype(np.int64)
    if np.any(N[keep] <= 0):
        raise SystemExit("a kept block group has no units in N_int")
    rng = np.random.default_rng([args.seed, drv.TAG_M, k, round(c * 1000), round(m * 1000)])
    counts, U_true = draw_truth_atoms(log_base(), s["G"], tau, kappa, N, rng)
    U_kept = U_true[keep]
    N_A = float(N[keep].sum())
    shares = N[keep] / N_A
    psi_true = shares_to_psi(shares)
    eng0 = engine_for(c, m)                     # p, n, c and the layout only
    if not np.isclose(eng0.N_A, N_A):
        raise SystemExit("engine_for's N_A is not the truth's")
    ev0 = eng0.evaluate(theta0, U_kept, psi_true, gradient=False)
    P = ev0.p                                                       # (M, B_kept)
    expected_bg = ev0.n[:, None] * np.asarray(Gf.T @ P).T           # N_b E_p[g]
    C_kept = counts[kept].T.astype(float)                           # (M, B_kept)
    full_true = np.zeros(rs.n_rows)
    full_true[rows_map] = eng0.stack_weighted(np.asarray(T0.T @ C_kept), np.ones(kept.size))
    truth_bg = np.asarray(Gf.T @ C_kept).T
    hh_rows = household_rows()
    hh_true = full_true[hh_rows].sum(axis=1)
    gq_true = N - hh_true
    timing["truth"] = time.perf_counter() - t0

    # ---- Σ: the model's (composition inflated) and S0's (Σ_L, inflation off) --
    st_model = sigma_blocks(rs, model, full_true, s["tract_rows_full"], omega2=omega2)
    st_L = sigma_blocks(rs, model, full_true, s["tract_rows_full"], omega2=omega2, kappa=0.0)
    blocks_model = st_model.for_area(kept_full_rows)
    leaf = np.asarray(rs.is_leaf, bool)
    K = rs.K.tocsr()
    nonleaf = ~leaf & ~np.asarray(rs.dropped, bool)
    x_true = full_true[rs.leaf_rows]
    if not np.allclose(K[nonleaf] @ x_true, full_true[nonleaf], atol=1e-6):
        raise SystemExit("the true aggregate rows are not the sums of the true leaves")
    leaf_chol = []
    for rows, S in st_L.blocks:
        rows = np.asarray(rows, int)
        sel = leaf[rows]
        leaf_chol.append((rows[sel], cholesky(S[np.ix_(sel, sel)], lower=True)))
    # households' exact covariance under S0 (the household table's leaves summed)
    Sx = np.zeros((B, B))
    hh_set = {int(r): b for b in range(B) for r in hh_rows[b]}
    for rows, S in st_L.blocks:
        rows = np.asarray(rows, int)
        U = np.zeros((rows.size, B))
        for i, r in enumerate(rows):
            if int(r) in hh_set:
                U[i, hh_set[int(r)]] = 1.0
        Sx += U.T @ S @ U
    Sx_kept = Sx[np.ix_(kept, kept)]

    def s0_noise(rng_):
        Yf = np.zeros(rs.n_rows)
        for rows, L in leaf_chol:
            Yf[rows] = L @ rng_.standard_normal(rows.size)
        xl = Yf[rs.leaf_rows]
        Yf[nonleaf] = K[nonleaf] @ xl
        return Yf

    def rows_of(X):
        """The full layout's rows of kept block groups' counts ``X`` (M × kept),
        checked: aggregate rows are their leaves' sums."""
        full = np.zeros(rs.n_rows)
        full[rows_map] = eng0.stack_weighted(np.asarray(T0.T @ X), np.ones(kept.size))
        if not np.allclose(K[nonleaf] @ full[rs.leaf_rows], full[nonleaf],
                           atol=1e-6 * max(1.0, float(np.abs(full).max()))):
            raise SystemExit("aggregate rows are not the sums of their leaves")
        return full

    return SimpleNamespace(**{key: v for key, v in locals().items() if key not in ("args",)})


def run_s0_task(args, c: float, m: float, k: int, out_dir: Path) -> None:
    import json
    import time

    from scipy.linalg import cholesky, solve_triangular

    from pmedm_vb.latent.components import gaussian_prior_draw
    from pmedm_vb.latent.free_shares import (
        cut_information,
        cut_totals,
        fit_cut_U,
        shares_to_psi,
    )
    from pmedm_vb.latent.tract_shares import (
        atom_products,
        split_rows,
        tract_cut_posterior_samples,
        tract_joint_moments,
    )

    t0 = time.perf_counter()
    z = s0_setup(args, c, m, k)
    s, rs, keep, rows_map, nT = z.s, z.rs, z.keep, z.rows_map, z.nT
    kept, bg_tract_kept, fs, T0, Gf = z.kept, z.bg_tract_kept, z.fs, z.T0, z.Gf
    tau, kappa, theta0, area0 = z.tau, z.kappa, z.theta0, z.area0
    N, U_kept, N_A, psi_true = z.N, z.U_kept, z.N_A, z.psi_true
    eng0, ev0, P, expected_bg = z.eng0, z.ev0, z.P, z.expected_bg
    full_true, truth_bg, hh_rows, hh_true, gq_true = (z.full_true, z.truth_bg, z.hh_rows,
                                                      z.hh_true, z.gq_true)
    blocks_model, leaf_chol, Sx_kept, timing = z.blocks_model, z.leaf_chol, z.Sx_kept, z.timing

    def s0_survey(rng_):
        return full_true + z.s0_noise(rng_)

    # ---- C4: S0's survey against its Σ ----------------------------------------
    rng4 = np.random.default_rng([args.seed, TAG_S0, k, round(c * 1000), round(m * 1000), 3])
    R4 = args.redraws
    keptmask = np.zeros(rs.n_rows, bool)
    keptmask[rows_map] = True
    lr_all = np.concatenate([r for r, _ in leaf_chol])
    E = np.empty((R4, lr_all.size))
    hhE = np.empty((R4, kept.size))
    for i in range(R4):
        Yf = s0_survey(rng4)
        E[i] = Yf[lr_all] - full_true[lr_all]
        hhE[i] = Yf[hh_rows[kept]].sum(axis=1) - hh_true[kept]
    var_emp = E.var(axis=0)
    var_th = np.concatenate([np.diag(L @ L.T) for _, L in leaf_chol])
    # the own survey's quadratic form on the kept leaves, pooled over the redraws
    q, n, start = 0.0, 0, 0
    for rows, L in leaf_chol:
        sel = keptmask[rows]
        if sel.any():
            Ls = cholesky((L @ L.T)[np.ix_(sel, sel)], lower=True)
            z = solve_triangular(Ls, E[:, start:start + rows.size][:, sel].T, lower=True)
            q += float((z ** 2).sum())
            n += int(sel.sum()) * R4
        start += rows.size
    zhh = solve_triangular(cholesky(Sx_kept, lower=True), hhE.T, lower=True)
    c4 = {"var_ratio": pd.DataFrame({"true": full_true[lr_all], "emp": var_emp, "th": var_th}),
          "q": q, "n": n, "hh_q": float((zhh ** 2).sum()), "hh_n": int(kept.size) * R4,
          "hh_var_ratio": float(hhE.var(axis=0).sum() / np.diag(Sx_kept).sum())}
    c4["var_ratio"].to_csv(out_dir / "c4_rows.csv.gz", index=False)
    (out_dir / "c4.json").write_text(json.dumps({key: v for key, v in c4.items()
                                                 if key != "var_ratio"}))
    timing["c4"] = time.perf_counter() - t0

    # ---- the two datasets ------------------------------------------------------
    rngI = np.random.default_rng([args.seed, TAG_S0, k, round(c * 1000), round(m * 1000), 1])
    X_I = gaussian_prior_draw(P, ev0.n, ev0.c, rngI)                 # (M, B_kept)
    rows_I = eng0.stack_weighted(np.asarray(T0.T @ X_I), np.ones(kept.size))   # kept layout
    Y_I = rows_I.copy()
    for t, S in enumerate(blocks_model):
        loc = area0.tract_rows(t)
        Y_I[loc] += cholesky(S, lower=True) @ rngI.standard_normal(loc.size)
    Yf_I = np.zeros(rs.n_rows)
    Yf_I[rows_map] = Y_I
    truth_I = np.asarray(Gf.T @ X_I).T
    rngM = np.random.default_rng([args.seed, TAG_S0, k, round(c * 1000), round(m * 1000), 2])
    Yf_M = s0_survey(rngM)
    hh_M = Yf_M[hh_rows].sum(axis=1)
    timing["data"] = time.perf_counter() - t0

    H_atoms = atom_products(T0, fs.fun.G)
    if args.threads > 1:
        H_atoms = split_rows(H_atoms, args.threads)
    GG = fs.fun.G.multiply(fs.fun.G).tocsc()
    data = {"I": (Yf_I, truth_I), "M": (Yf_M, truth_bg)}
    engines = {}
    for tag, (Yf, tr) in data.items():
        eng = engine_with(Yf, s["area_template"].households, s["area_template"].gq, N_A, kappa,
                          blocks_model)
        engines[tag] = eng
        ev = eng.evaluate(theta0, U_kept, psi_true, gradient=False)
        mean, blocks, _neg = tract_joint_moments(eng, ev, fs.fun, T0, GG, H_atoms)
        sc = exact_scores(fs, mean, blocks, tr, expected_bg, kept, bg_tract_kept, nT)
        sc.to_csv(out_dir / f"{'c6' if tag == 'I' else 'c7'}.csv.gz", index=False)
        timing[f"c{'6' if tag == 'I' else '7'}"] = time.perf_counter() - t0
    del H_atoms

    # ---- C8, C9: U's MAP and Laplace at the true shares -------------------------
    u_out = {}
    for tag, name in (("I", "c8"), ("M", "c9")):
        eng = engines[tag]
        fit, _ = drv.map_fit(fit_cut_U, eng, theta0, tau, psi_true, None, args)
        ev = eng.evaluate(theta0, fit.U, fit.psi, gradient=False)
        info = cut_information(eng, ev, tau)
        U_sd = np.sqrt(np.diag(np.linalg.inv(info))).reshape(fit.U.shape)
        z = (fit.U - U_kept) / U_sd
        u_out[name] = {"z": z.ravel(), "converged": bool(fit.converged),
                       "grad_max": float(fit.grad_max), "iterations": int(fit.iterations)}
        np.savez(out_dir / f"{name}.npz", z=z, U=fit.U, U_sd=U_sd, U_true=U_kept)
        timing[name] = time.perf_counter() - t0

    # ---- C10: the assembly (totals module, MAP, draws), reduced functionals -----
    fs_r, cols_r = reduced_functionals(fs)
    rng10 = np.random.default_rng([args.seed, TAG_S0, k, round(c * 1000), round(m * 1000), 4])
    Lx = cholesky(Sx_kept, lower=True)
    x_pub = {"I": N[keep] + Lx @ rng10.standard_normal(kept.size),
             "M": hh_M[kept] + gq_true[kept]}
    c10 = {}
    for tag in ("I", "M"):
        mean_t, cov_t = cut_totals(x_pub[tag], Sx_kept, N_A)
        zt = (mean_t - N[keep]) / np.sqrt(np.maximum(np.diag(cov_t), 1e-300))
        if tag == "M":
            pd.DataFrame({"z": zt}).to_csv(out_dir / "c5.csv", index=False)
        if not np.all(mean_t > 0):
            raise SystemExit(f"C10 {tag}: the totals module gave a non-positive total")
        psi = shares_to_psi(mean_t / N_A)
        eng = engines[tag]
        fit, _ = drv.map_fit(fit_cut_U, eng, theta0, tau, psi, None, args)
        rngd = np.random.default_rng([args.seed, TAG_S0, k, round(c * 1000), round(m * 1000),
                                      5 if tag == "I" else 6])
        sample = tract_cut_posterior_samples(eng, theta0, fit, mean_t, cov_t, fs_r.fun, T0,
                                             args.draws, rngd, joint=True, threads=args.threads)
        tr = data[tag][1][:, cols_r]
        sc = draw_scores(fs_r, sample.samples, tr, expected_bg[:, cols_r], bg_tract_kept, nT)
        sc.to_csv(out_dir / f"c10{tag.lower()}.csv.gz", index=False)
        c10[tag] = {"converged": bool(fit.converged), "seconds_per_draw": sample.seconds_per_draw}
        timing[f"c10{tag.lower()}"] = time.perf_counter() - t0
    info = {"setting": f"c{c:g}-t{m:g}", "replicate": k, "timing": timing,
            "fits": {key: {kk: vv for kk, vv in v.items() if kk != "z"} for key, v in u_out.items()},
            "c10": c10, "redraws": R4, "draws": args.draws, "provenance": drv.provenance(args)}
    (out_dir / "done.json").write_text(json.dumps(info, indent=1, default=float))


TAG_S0X = 632
CORNERS = (("gm", "Gaussian counts, model Σ noise (C6)"),
           ("gl", "Gaussian counts, S0 noise"),
           ("dm", "DGP-A counts, model Σ noise"),
           ("dl", "DGP-A counts, S0 noise (C7)"))


def prior_frame(fs, truth_bg, mean_bg, var_bg, kept, bg_tract_kept, nT) -> pd.DataFrame:
    """The counts' functionals against the model's prior given ``U`` and the
    shares (``n_b E_p g``, ``c_b Var_p g``; block groups independent, so a
    tract's variance is the sum): ``z`` per level, cells only."""
    frames = []
    tr = {}
    for name, a in (("truth", truth_bg), ("mean", mean_bg), ("var", var_bg)):
        tr[name] = np.zeros((nT, a.shape[1]))
        np.add.at(tr[name], bg_tract_kept, a)
    for level, T_, M_, V_, areas, tracts in (
            ("block group", truth_bg, mean_bg, var_bg, kept, bg_tract_kept),
            ("tract", tr["truth"], tr["mean"], tr["var"], np.arange(nT), np.arange(nT))):
        cols = np.flatnonzero(((fs.level == level) | (level == "tract")) & (fs.fun.cls != "total"))
        sd = np.sqrt(np.maximum(V_[:, cols], 0.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            zz = np.where(sd > 0, (T_[:, cols] - M_[:, cols]) / sd, np.nan)
        frames.append(pd.DataFrame({
            "level": level, "area": np.repeat(areas, cols.size),
            "tract": np.repeat(tracts, cols.size), "cls": np.tile(fs.fun.cls[cols], T_.shape[0]),
            "expected": M_[:, cols].ravel(), "z": zz.ravel()}))
    return pd.concat(frames, ignore_index=True)


def run_s0x_task(args, c: float, m: float, k: int, out_dir: Path) -> None:
    """§29's C7 split (the user, 2026-12-09): at ``U_true`` and the true
    shares, counts {the model's Gaussian, DGP-A} × noise {the model's ``Σ``,
    S0's}; the exact conditional on the reduced functionals; and each count
    draw against the model's prior moments."""
    import json
    import time

    from scipy.linalg import cholesky

    from pmedm_vb.latent.components import gaussian_prior_draw
    from pmedm_vb.latent.tract_shares import (
        atom_products,
        split_rows,
        tract_joint_moments,
    )

    t0 = time.perf_counter()
    z = s0_setup(args, c, m, k)
    fs_r, _ = reduced_functionals(z.fs)
    Gr = fs_r.fun.G.tocsr()
    seed = [args.seed, TAG_S0X, k, round(c * 1000), round(m * 1000)]
    X_G = gaussian_prior_draw(z.P, z.ev0.n, z.ev0.c, np.random.default_rng([*seed, 1]))
    counts = {"g": X_G, "d": z.C_kept}
    Eg = np.asarray(Gr.T @ z.P).T
    E2 = np.asarray(Gr.multiply(Gr).T @ z.P).T
    mean_bg = z.ev0.n[:, None] * Eg
    var_bg = z.ev0.c[:, None] * np.maximum(E2 - Eg ** 2, 0.0)
    truths = {}
    for tag, X in counts.items():
        truths[tag] = np.asarray(Gr.T @ X).T
        prior_frame(fs_r, truths[tag], mean_bg, var_bg, z.kept, z.bg_tract_kept, z.nT).to_csv(
            out_dir / f"prior_{tag}.csv.gz", index=False)
    # common noise: one draw of each kind, added to both count draws
    rng_m = np.random.default_rng([*seed, 2])
    eps_m = np.zeros(z.rows_map.size)
    for t, S in enumerate(z.blocks_model):
        loc = z.area0.tract_rows(t)
        eps_m[loc] = cholesky(S, lower=True) @ rng_m.standard_normal(loc.size)
    eps_l = z.s0_noise(np.random.default_rng([*seed, 3]))
    H_r = atom_products(z.T0, fs_r.fun.G)
    if args.threads > 1:
        H_r = split_rows(H_r, args.threads)
    GG_r = fs_r.fun.G.multiply(fs_r.fun.G).tocsc()
    tmp = z.s["area_template"]
    negative = {}
    for ctag, X in counts.items():
        full = z.rows_of(X)
        for ntag in ("m", "l"):
            if ntag == "m":
                Yf = np.zeros_like(full)
                Yf[z.rows_map] = full[z.rows_map] + eps_m
            else:
                Yf = full + eps_l
            eng = engine_with(Yf, tmp.households, tmp.gq, z.N_A, z.kappa, z.blocks_model)
            ev = eng.evaluate(z.theta0, z.U_kept, z.psi_true, gradient=False)
            mean, blocks, neg = tract_joint_moments(eng, ev, fs_r.fun, z.T0, GG_r, H_r)
            negative[ctag + ntag] = int(neg)
            sc = exact_scores(fs_r, mean, blocks, truths[ctag], mean_bg, z.kept,
                              z.bg_tract_kept, z.nT)
            sc[sc["cls"] != "total"].to_csv(out_dir / f"{ctag}{ntag}.csv.gz", index=False)
            z.timing[ctag + ntag] = time.perf_counter() - t0
    info = {"setting": f"c{c:g}-t{m:g}", "replicate": k, "timing": z.timing,
            "negative_variances": negative, "functionals": int(fs_r.fun.F),
            "provenance": drv.provenance(args)}
    (out_dir / "done.json").write_text(json.dumps(info, indent=1, default=float))


def clustered(y: np.ndarray, cluster: np.ndarray) -> tuple[float, float]:
    """The mean of ``y`` and its cluster-robust standard error (CR0: clusters
    independent, any correlation within)."""
    y = np.asarray(y, float)
    ybar = float(y.mean())
    sums = pd.Series(y - ybar).groupby(np.asarray(cluster)).sum().to_numpy()
    return ybar, float(np.sqrt((sums ** 2).sum()) / y.size)


def split_table(d: pd.DataFrame, col: str) -> pd.DataFrame:
    """Per bin of the expected count: the mean and mean square of ``col``
    with standard errors clustered by replicate and tract, the coverages and
    the share beyond 3."""
    import step6_s28_report as rep

    d = d[np.isfinite(d[col])].assign(bin=pd.cut(d["expected"], rep.EDGES, right=False))
    cl = d["replicate"].astype(str) + "-" + d["tract"].astype(str)
    rows = {}
    for b, g in d.groupby("bin", observed=True):
        y = g[col].to_numpy()
        mu, se_mu = clustered(y, cl[g.index])
        m2, se_m2 = clustered(y ** 2, cl[g.index])
        r = {"cells": y.size, "mean": mu, "se_mean": se_mu, "sq": m2, "se_sq": se_m2,
             "tail3": float(np.mean(np.abs(y) > 3))}
        if "cover50" in g:
            r.update(cover50=float(g["cover50"].mean()), cover90=float(g["cover90"].mean()))
        rows[b] = r
    return pd.DataFrame.from_dict(rows, orient="index")


def s0x_report(out, settings, args) -> None:
    import json

    root = args.results / "s0x"
    out("=== §29's C7 split: counts {Gaussian, DGP-A} × noise {model Σ, S0}; U and shares "
        "at the truth ===")
    out("mean/sq: the mean and mean square of e (sq is §0's err2); se_*: clustered by "
        "replicate and tract.")
    for c, m in settings:
        tag = f"c{c:g}-t{m:g}"
        dirs = [root / tag / f"r{k}" for k in range(args.replicates)]
        done = [d for d in dirs if (d / "done.json").exists()]
        out()
        out(f"##### {tag}: {len(done)} of {len(dirs)} replicates done")
        if not done:
            continue
        neg = [json.loads((d / "done.json").read_text())["negative_variances"] for d in done]
        out(f"negative conditional variances (summed over replicates): "
            f"{ {key: sum(x[key] for x in neg) for key in neg[0]} }")

        def load(name, done=done):
            return pd.concat([pd.read_csv(d / f"{name}.csv.gz").assign(replicate=k)
                              for k, d in enumerate(done)], ignore_index=True)

        out()
        out("-- the counts against the model's prior given U and the shares "
            "(z = (truth - n E g)/sqrt(c Var g); expected mean 0, sq 1) --")
        for ctag, label in (("g", "Gaussian counts"), ("d", "DGP-A counts")):
            dd = load(f"prior_{ctag}")
            for lev, g in dd.groupby("level"):
                out(f"  {label}, {lev}")
                out(split_table(g, "z").round(3).to_string())
        summary = {}
        for name, label in CORNERS:
            dd = load(name)
            out()
            out(f"-- {name}: {label} --")
            for lev, g in dd.groupby("level"):
                t = split_table(g, "e")
                summary[(lev, name)] = t
                out(f"  {lev}")
                out(t.round(3).to_string())
        out()
        out("-- the 2×2 by bin: sq (§0's err2) and mean of e --")
        for lev in ("block group", "tract"):
            frame = pd.DataFrame({f"{name} sq": summary[(lev, name)]["sq"] for name, _ in CORNERS})
            for name, _ in CORNERS:
                frame[f"{name} mean"] = summary[(lev, name)]["mean"]
            out(f"  {lev}")
            out(frame.round(3).to_string())


def s0_tasks(settings, replicates) -> list:
    return [(c, m, k) for c, m in settings for k in range(replicates)]


def s0_report(out, settings, args) -> None:
    import json

    import step6_s28_report as rep

    root = args.results / "s0"
    out("=== Stage S0 (DGP-A, Gaussian survey) ===")
    for c, m in settings:
        tag = f"c{c:g}-t{m:g}"
        dirs = [root / tag / f"r{k}" for k in range(args.replicates)]
        done = [d for d in dirs if (d / "done.json").exists()]
        out()
        out(f"##### {tag}: {len(done)} of {len(dirs)} replicates done")
        if not done:
            continue
        # C4
        q = sum(json.loads((d / "c4.json").read_text())["q"] for d in done)
        n = sum(json.loads((d / "c4.json").read_text())["n"] for d in done)
        hq = sum(json.loads((d / "c4.json").read_text())["hh_q"] for d in done)
        hn = sum(json.loads((d / "c4.json").read_text())["hh_n"] for d in done)
        hv = [json.loads((d / "c4.json").read_text())["hh_var_ratio"] for d in done]
        rows = pd.concat([pd.read_csv(d / "c4_rows.csv.gz") for d in done], ignore_index=True)
        rows["bin"] = pd.cut(rows["true"], [-0.5, 0.5, 3, 10, 30, 100, 300, 1000, np.inf], right=False)
        vr = rows.groupby("bin", observed=True).apply(lambda g: g.emp.sum() / g.th.sum())
        ok4 = vr.between(0.95, 1.05).all() and 0.97 <= q / n <= 1.03
        out(f"C4 {'PASS' if ok4 else 'FAIL'}: q/n {q / n:.4f} (pooled, the own survey); "
            f"households q/n {hq / hn:.3f}, variance ratio {np.mean(hv):.3f}; "
            "leaf variance ratio by true count:")
        out(vr.round(4).to_string())
        # C5
        z = pd.concat([pd.read_csv(d / "c5.csv") for d in done]).z.to_numpy()
        cov90 = float(np.mean(np.abs(z) <= 1.6449))
        ok5 = 0.9 <= z.std() <= 1.1 and 0.85 <= cov90 <= 0.95
        out(f"C5 {'PASS' if ok5 else 'FAIL'}: totals module z sd {z.std():.3f}, mean "
            f"{z.mean():.3f}, 90% coverage {cov90:.3f} ({z.size} block groups)")
        # C6, C7, C10
        for name, every in (("c6", True), ("c7", False), ("c10i", False), ("c10m", False)):
            fr = [pd.read_csv(d / f"{name}.csv.gz") for d in done if (d / f"{name}.csv.gz").exists()]
            if not fr:
                continue
            dd = pd.concat(fr, ignore_index=True)
            bad = ~np.isfinite(dd["e"])
            dd = dd[~bad]
            verdict = True
            out(f"{name.upper()} ({'every bin ruled' if every else 'bins from 3 ruled'}; "
                f"{int(bad.sum())} cells with sd 0 left out)")
            parts = (("cells", dd["cls"] != "total"),) if name in ("c6", "c7") else (
                ("cells", dd["cls"] != "total"), ("totals", dd["cls"] == "total"))
            for cls_name, sel in parts:
                for lev, g in dd[sel].groupby("level"):
                    t = rep.binned(g)
                    if every:
                        t["item1"] = np.where(t["err2"].between(0.8, 1.25), "ok", "FAIL")
                        t["item2"] = np.where(t["cover90"].between(0.85, 0.95)
                                              & t["cover50"].between(0.42, 0.58), "ok", "FAIL")
                        t["item3"] = np.where(t["tail3"] <= 0.01, "ok", "FAIL")
                    fail = (t[["item1", "item2", "item3"]] == "FAIL").any().any()
                    if cls_name == "cells":
                        verdict &= not fail
                    out(f"  {cls_name}, {lev}")
                    out(t.round(3).to_string())
            out(f"{name.upper()} {'PASS' if verdict else 'FAIL'} (cells)")
        # C8, C9
        for name in ("c8", "c9"):
            zs = np.concatenate([np.load(d / f"{name}.npz")["z"].ravel() for d in done
                                 if (d / f"{name}.npz").exists()])
            over = float(np.mean(np.abs(zs) > 1.96))
            ok = 0.9 <= zs.std() <= 1.1 and 0.04 <= over <= 0.06 and abs(zs.mean()) <= 0.05
            out(f"{name.upper()} {'PASS' if ok else 'FAIL'}: z_U sd {zs.std():.3f}, share "
                f"|z|>1.96 {over:.3f}, mean {zs.mean():.3f} ({zs.size} coordinates)")
        conv = [json.loads((d / "done.json").read_text()) for d in done]
        out("MAP converged: " + ", ".join(
            f"r{x['replicate']}: c8 {x['fits']['c8']['converged']}, c9 {x['fits']['c9']['converged']},"
            f" c10i {x['c10']['I']['converged']}, c10m {x['c10']['M']['converged']}" for x in conv))


def main() -> None:
    parser = drv.build_parser()
    for action in parser._actions:          # the driver's --phase: unused here
        if action.dest == "phase":
            action.required, action.default = False, "final"
    parser.add_argument("--settings", nargs="+", required=True, help="c:tau_multiple pairs")
    parser.add_argument("--components", nargs="+", choices=("c1", "c2", "c3"), default=[])
    parser.add_argument("--report", type=Path, default=None,
                        help="the report (a stage's task writes task.txt in its directory)")
    parser.add_argument("--c3-draws", type=int, default=1000)
    parser.add_argument("--c3-block-groups", type=int, default=10)
    parser.add_argument("--stage", choices=("s0", "s0x"), default=None,
                        help="s0: DGP-A with the Gaussian survey, C4-C10; s0x: C7's 2x2 split")
    parser.add_argument("--task", type=int, default=None,
                        help="the stage's task (setting, replicate) to run; without it, the "
                             "stage's report from --results")
    parser.add_argument("--results", type=Path, default=None)
    parser.add_argument("--redraws", type=int, default=400, help="C4's survey redraws")
    args = parser.parse_args()
    os.environ.setdefault(OFFLINE_ENV, "1")
    settings = [tuple(map(float, x.split(":"))) for x in args.settings]
    if args.report is None and args.task is None:
        raise SystemExit("--report is needed (except for a stage's task)")
    lines = []

    def out(text=""):
        print(text, flush=True)
        lines.append(str(text))
        write_text(args.report, "\n".join(lines) + "\n")

    pd.set_option("display.width", 200)
    if args.stage is not None:
        if args.results is None:
            raise SystemExit("--stage needs --results")
        tasks = s0_tasks(settings, args.replicates)
        if args.task is None:
            (s0_report if args.stage == "s0" else s0x_report)(out, settings, args)
            out("done")
            return
        if not 0 <= args.task < len(tasks):
            raise SystemExit(f"--task {args.task}: {len(tasks)} tasks (--array=0-{len(tasks) - 1})")
        c, m, k = tasks[args.task]
        out_dir = args.results / args.stage / f"c{c:g}-t{m:g}" / f"r{k}"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "done.json").unlink(missing_ok=True)
        args.report = out_dir / "task.txt"
        out(f"§29 stage {args.stage}: c{c:g}-t{m:g} replicate {k}")
        (args.out / str(args.puma)).mkdir(parents=True, exist_ok=True)
        drv.setup(args)
        (run_s0_task if args.stage == "s0" else run_s0x_task)(args, c, m, k, out_dir)
        out(f"done; {out_dir}")
        return
    (args.out / str(args.puma)).mkdir(parents=True, exist_ok=True)
    drv.setup(args)
    out(f"§29 stage 1: settings {args.settings}, {args.replicates} replicates, "
        f"components {args.components}")
    for name in args.components:
        out()
        {"c1": c1, "c2": c2, "c3": c3}[name](out, settings, args)
    out()
    out("done")


if __name__ == "__main__":
    main()
