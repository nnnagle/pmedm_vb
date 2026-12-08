"""§29 (``PLAN_latent_step6.md`` version 29): the model's components against
SBG-M's truth, one at a time. Stage 1 (no survey): C1–C3.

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


def main() -> None:
    parser = drv.build_parser()
    parser.add_argument("--settings", nargs="+", required=True, help="c:tau_multiple pairs")
    parser.add_argument("--components", nargs="+", choices=("c1", "c2", "c3"), required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--c3-draws", type=int, default=1000)
    parser.add_argument("--c3-block-groups", type=int, default=10)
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
