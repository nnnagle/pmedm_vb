"""Does the covariance's dependence on ``p`` take mass from large households?
Refit ``U`` with the Dirichlet-multinomial scatter covariance held fixed
(step 5's household-size diagnostics, after ``diagnose_hhsize_tilts``).

    python experiments/latent/diagnose_fixed_covariance.py --config experiments/embed/stage1_v2.json \\
        --regions experiments/latent/regions_tn.json \\
        --run $PMEDM_VB_RUNS/embed/stage1_v2/d16_g0.5_r0.01 \\
        --step1 $PMEDM_VB_RUNS/latent/step1_sigma --step3 $PMEDM_VB_RUNS/latent/step3 \\
        --step3b $PMEDM_VB_RUNS/latent/step3b --step4 $PMEDM_VB_RUNS/latent/step4 \\
        --step4c $PMEDM_VB_RUNS/latent/step4c --step5 $PMEDM_VB_RUNS/latent/step5 \\
        --out $PMEDM_VB_RUNS/latent/step5/diagnose_fixedcov --unit-replicates 0 --threads 16

**Mechanism under test** (derived here). ``U`` is the MAP of
``-L(U) + ‖U‖²/(2τ²)``, ``L`` the Gaussian collapsed likelihood
``Y ~ N(m(U), S(U))``, ``S(U) = Σ + c_b T'(diag p - pp')T`` per zone. Its
``-½ log det S(U)`` rewards ``p`` with less mass on atoms that add much
variance; for one count cell with variance ``φμ`` the maximizer is
``(-φ + (φ² + 4y²)^½)/2 < y``, a relative shortfall of about ``φ/(2y)``, so
small cells and atoms with large contributions (many persons) lose mass.

**Fixed-covariance fit** (derived here; the estimating equation
``J(U)' S(U)⁻¹ (Y - m(U)) = U/τ²``, without the derivative of ``S``): an
outer loop that takes ``S`` at the current ``U`` and fixes it, fits ``U``
by ``½ e'S⁻¹e + ‖U‖²/(2τ²)`` (the same optimizer as the MAP, Gauss–Newton
preconditioned L-BFGS, from the current ``U``), and repeats until ``U``
moves by less than ``--outer-tol`` (or ``--outer-max`` loops). If the
mechanism holds, the prior's large households return towards the truth.

**Variants** per unit (replicates ``--unit-replicates`` of every region, at
step 4c's pairs, built as step 5's regional run builds them): ``U0``
(``U = 0``); ``full`` (the MAP, as the run; checked against its
``map.npz``); ``fixedcov`` (the fixed-covariance fit); ``fixedcov_augmented``
(the same with ``g`` augmented by household-size indicators, as
``diagnose_hhsize_tilts``).

**Reported:** the prior's household-size sums over the truth's
(``N_b Σ_i p_bi x_ij``, ``N_b`` the rounded totals); every fitted cell's
prior over its truth, pooled by the truth's size (bins), to see whether
small cells lose generally; the realized MAP's point scores (step 4c's, via
:func:`step4d_free_shares.write_scores`) for ``full`` and the
fixed-covariance variants; the fits' objective pieces (``½ e'S⁻¹e`` and
``½ log det S`` at the fitted ``U``) and outer iterations.

Writes ``<out>/summary.txt``, ``by_variant.csv``, ``cells_by_bin.csv``,
``fits.csv``, ``cells.csv`` and ``<out>/scores/<variant>/<region>/r<k>/``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

TABLE = "household_size"
BINS = (0, 100, 300, 1000, 3000, 10000, np.inf)


class FrozenCovarianceObjective:
    """``½ e(U)'S₀⁻¹e(U) + ‖U‖²/(2τ²)`` with ``S₀`` the covariance of the
    evaluation ``ev0`` (module notes); shares fixed."""

    def __init__(self, engine, theta, tau, psi, ev0):
        self.engine, self.theta, self.tau, self.psi, self.ev0 = engine, theta, tau, psi, ev0
        self.shape = (engine.Z * engine.K,)
        self.evaluations = 0

    def _solve(self, x):
        ev0 = self.ev0
        return self.engine._solve(ev0.factors, ev0.X, ev0.K_factor, x)

    def value_grad(self, x):
        eng, ev0 = self.engine, self.ev0
        Z, C, K = eng.Z, eng.area.J_B, eng.K
        U = np.asarray(x, float).reshape(Z, K)
        p = eng.probabilities(self.theta, U)
        Pu = eng.pairs.aggregate(p)
        mu = eng.pairs.TuT @ Pu
        m = (mu * ev0.n[None, :]).ravel()
        e = eng.area.Y - m
        r = self._solve(e)
        A = eng.pairs.Tu @ r.reshape(C, Z)
        grad_ll = eng.covariance_with_h(p, eng.pairs.expand(ev0.n[None, :] * A))
        self.evaluations += 1
        prec = 1.0 / self.tau ** 2
        return (0.5 * float(e @ r) + 0.5 * prec * float(np.sum(U * U)),
                (-grad_ll + prec * U).ravel())

    def gn_hessian(self, x):
        eng = self.engine
        U = np.asarray(x, float).reshape(eng.Z, eng.K)
        ev = eng.evaluate(self.theta, U, self.psi, gradient=False)
        self.evaluations += 1
        J = eng.jacobian(ev)[:, :eng.Z * eng.K]
        info = J.T @ self._solve(J)
        info = 0.5 * (info + info.T)
        info[np.diag_indices_from(info)] += 1.0 / self.tau ** 2
        return info


def fit_fixed_covariance(engine, theta, tau, psi, U0, *, gtol, ftol, max_iter, outer_tol,
                         outer_max):
    from pmedm_vb.latent.map_fit import _gn_lbfgs

    U = np.asarray(U0, float).copy()
    history, ok_inner = [], True
    for it in range(outer_max):
        ev0 = engine.evaluate(theta, U, psi, gradient=False)
        obj = FrozenCovarianceObjective(engine, theta, tau, psi, ev0)
        x, nit, ok, _msg = _gn_lbfgs(obj, U.ravel(), gtol, ftol, max_iter, [])
        ok_inner = ok_inner and bool(ok)
        Un = x.reshape(U.shape)
        step = float(np.abs(Un - U).max())
        history.append(step)
        U = Un
        if step < outer_tol:
            return U, {"outer_iterations": it + 1, "outer_converged": True,
                       "inner_converged": ok_inner, "outer_steps": history}
    return U, {"outer_iterations": outer_max, "outer_converged": False,
               "inner_converged": ok_inner, "outer_steps": history}


def main() -> None:
    import step4c_joint as s4c
    import step4d_free_shares as s4d
    import step4e_cut as s4e
    from collect_step4c import accuracy
    from diagnose_hhsize_tilts import augmented_basis, table_of
    from pmedm_vb.latent.free_shares import (
        cut_totals,
        fit_cut_U,
        free_share_engine,
        shares_to_psi,
        solve_conditional_fixed_shares,
    )
    from pmedm_vb.latent.overdispersed import dirmult_phi
    from pmedm_vb.latent.region_reference import zone_log_bases
    from pmedm_vb.progress import logger, write_text
    from step5_pilot import round_totals

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    s4d.common_arguments(parser)
    parser.add_argument("--step5", type=Path, default=None)
    parser.add_argument("--unit-replicates", type=int, nargs="+", default=[0])
    parser.add_argument("--outer-tol", type=float, default=1e-4)
    parser.add_argument("--outer-max", type=int, default=30)
    args = parser.parse_args()
    out = args.out
    regions, chosen, choice = s4d.setup(args, {"diagnostic": "fixed covariance"})
    s = s4c._SHARED
    units = [u for u in s4d.units_at_s_pairs(regions, chosen, choice, max(args.unit_replicates) + 1)
             if u[3] in set(args.unit_replicates)]
    XA = s["X"]["A"].tocsc()
    weight = np.asarray(s["data"].weight, float)
    G = np.asarray(s["G"], float)
    fits, size_rows, cell_rows = [], [], []
    t_all = time.perf_counter()
    for rid, c, m, k in units:
        t0 = time.perf_counter()
        rep = s4c.Replicate("S", rid, k)
        names = list(rep.pA.cells)
        C = len(names)
        hh = np.array([j for j, n in enumerate(names) if table_of(n) == TABLE])
        labels = [names[j].split(":", 1)[1] for j in hh]
        kappa, tau = c * rep.n_A, m * s["tau_ref_g"]
        x, Sx = s4e.direct_unit_totals(rep)
        mean, _cov = cut_totals(x, Sx, rep.N_A)
        shares = mean / rep.N_A
        psi = shares_to_psi(shares)
        N_int = round_totals(mean, rep.N_A).astype(float)
        logb = zone_log_bases(rep.ref["logb"], rep.ref["zone"], rep.Z, s4c.MODE)
        truth = np.asarray(rep.true_pop.Y, float)[:, :C]                     # (Z, C)
        phi = dirmult_phi(rep.N_A, kappa)
        tag = {"simulation": "S", "region": rid, "replicate": k, "c": c, "tau_multiple": m,
               "tau": tau, "kappa": kappa, "phi": phi}
        kw = {"gtol": args.map_gtol, "ftol": 1e-14, "max_iter": args.map_max_iter}

        def record(variant, eng, theta, U, extra):
            p = eng.probabilities(theta, U)
            prior = N_int[:, None] * np.asarray((XA.T @ p).T)                 # (Z, C)
            for b in range(rep.Z):
                for j, lab in zip(hh, labels):
                    size_rows.append({"region": rid, "replicate": k, "zone_index": b,
                                      "variant": variant, "size": lab,
                                      "prior": float(prior[b, j]),
                                      "truth": float(truth[b, j])})
                for j in range(C):
                    cell_rows.append({"region": rid, "replicate": k, "variant": variant,
                                      "table": table_of(names[j]),
                                      "prior": float(prior[b, j]),
                                      "truth": float(truth[b, j])})
            ev = eng.evaluate(theta, U, psi, gradient=False)
            info = {**tag, "variant": variant, "half_quad": 0.5 * ev.quad,
                    "half_logdet": 0.5 * ev.logdet,
                    "u_norm": float(np.sqrt((np.asarray(U) ** 2).sum(1)).mean()), **extra}
            if variant != "U0":
                res = solve_conditional_fixed_shares(XA, p, N_int / N_int.sum(), rep.N_A,
                                                     rep.N_A / phi, rep.pA.inputs.targets(),
                                                     rep.sigma_dense, tol=args.cond_tol,
                                                     max_iter=args.cond_max_iter)
                q = (N_int / N_int.sum())[:, None] * p.T
                d = out / "scores" / variant / rid / f"r{k}"
                d.mkdir(parents=True, exist_ok=True)
                s4d.write_scores(rep, res.r, q, {**tag, "variant": variant}, d)
                frames = {n: pd.read_csv(d / n, dtype={"zone": str})
                          for n in ("scores.csv", "rare.csv", "transfer.csv")}
                info.update({f"acc_{a}": v for a, v in
                             accuracy(frames, variant).iloc[0].to_dict().items()},
                            realized_converged=bool(res.converged))
            fits.append(info)

        theta0 = np.zeros(G.shape[1])
        eng = free_share_engine(rep.area, s["H"], rep.ref["theta"], G, logb, s["pairs"],
                                rep.N_A, kappa)
        fit, _ = fit_cut_U(eng, theta0, tau, psi, gtol=args.map_gtol, max_iter=args.map_max_iter)
        check = np.nan
        if args.step5 is not None:
            mp = args.step5 / "C3" / rid / f"r{k}" / "map.npz"
            if mp.exists():
                check = float(np.abs(np.load(mp)["U"] - fit.U).max())
        record("U0", eng, theta0, np.zeros_like(fit.U), {})
        record("full", eng, theta0, fit.U, {"u_check_vs_run": check,
                                            "converged": bool(fit.converged)})
        t1 = time.perf_counter()
        Uf, finfo = fit_fixed_covariance(eng, theta0, tau, psi, fit.U, outer_tol=args.outer_tol,
                                         outer_max=args.outer_max, **kw)
        record("fixedcov", eng, theta0, Uf, {**finfo, "seconds": time.perf_counter() - t1})

        Xhh = np.asarray(XA[:, hh].todense(), float)
        Gaug, _added = augmented_basis(G, Xhh, labels, weight)
        theta_aug = np.zeros(Gaug.shape[1])
        eng_aug = free_share_engine(rep.area, s["H"], rep.ref["theta"], Gaug, logb, s["pairs"],
                                    rep.N_A, kappa)
        U_start = np.hstack([Uf, np.zeros((rep.Z, Gaug.shape[1] - G.shape[1]))])
        t1 = time.perf_counter()
        Ua, ainfo = fit_fixed_covariance(eng_aug, theta_aug, tau, psi, U_start,
                                         outer_tol=args.outer_tol, outer_max=args.outer_max,
                                         **kw)
        record("fixedcov_augmented", eng_aug, theta_aug, Ua,
               {**ainfo, "seconds": time.perf_counter() - t1})
        logger.info("%s r%d: fixed covariance in %d outer loops (%s), augmented %d (%s); %.0fs; "
                    "U check vs the run %.2e", rid, k, finfo["outer_iterations"],
                    finfo["outer_converged"], ainfo["outer_iterations"],
                    ainfo["outer_converged"], time.perf_counter() - t0, check)

    sizes = pd.DataFrame(size_rows)
    cells = pd.DataFrame(cell_rows)
    fits_df = pd.DataFrame(fits)
    order = list(dict.fromkeys(sizes["size"]))
    vorder = ["U0", "full", "fixedcov", "fixedcov_augmented"]
    agg = sizes.groupby(["variant", "size"])[["prior", "truth"]].sum()
    ratio = (agg["prior"] / agg["truth"]).unstack("size")[order].reindex(vorder)
    cells["bin"] = pd.cut(cells["truth"], BINS, right=False)
    cb = cells[cells["truth"] > 0].groupby(["variant", "bin"], observed=True)
    by_bin = cb.apply(lambda g: g["prior"].sum() / g["truth"].sum()).unstack("bin").reindex(vorder)
    by_bin.loc["cells"] = cb.size().unstack("bin").iloc[0]
    acc_cols = [c_ for c_ in fits_df.columns if c_.startswith("acc_")]
    acc = fits_df[fits_df["variant"] != "U0"].groupby("variant")[acc_cols].mean().reindex(vorder[1:])
    pieces = fits_df.groupby("variant")[["half_quad", "half_logdet", "u_norm"]].mean().reindex(vorder)
    loops = fits_df[fits_df["variant"].str.startswith("fixedcov")].groupby("variant")[
        ["outer_iterations", "outer_converged", "inner_converged"]].agg(["mean", "min"])
    with pd.option_context("display.width", 250, "display.max_columns", 40,
                           "display.max_rows", 200):
        text = [f"Fixed covariance: {len(units)} units (replicates {args.unit_replicates}); "
                f"{time.perf_counter() - t_all:.0f}s",
                f"   U check (full fit against the regional run's map.npz): max abs "
                f"{fits_df.loc[fits_df['variant'] == 'full', 'u_check_vs_run'].max():.3g}", "",
                "1. The prior's household-size sums over the truth's (U0: no tilt; full: the "
                "MAP, as the run; fixedcov: S held fixed; fixedcov_augmented: the same with "
                "size indicators in g)",
                ratio.round(4).to_string(), "",
                "2. Every fitted cell: the prior's sum over the truth's, by the cell's true "
                "count (bins; last row: cells per bin, per variant)",
                by_bin.round(4).to_string(), "",
                "3. Realized MAP's point scores (mean over units)",
                acc.round(4).to_string(), "",
                "4. Objective pieces at the fitted U (mean over units): half quadratic form, "
                "half log det S; size of the tilts",
                pieces.round(3).to_string(), "",
                "5. Outer loops of the fixed-covariance fits",
                loops.to_string(), ""]
    out.mkdir(parents=True, exist_ok=True)
    ratio.to_csv(out / "by_variant.csv")
    by_bin.to_csv(out / "cells_by_bin.csv")
    sizes.to_csv(out / "cells.csv", index=False)
    write_text(out / "fits.csv", fits_df.to_csv(index=False))
    write_text(out / "summary.txt", "\n".join(text) + "\n")
    print("\n".join(text))
    (out / "done.json").write_text(json.dumps({"units": len(units)}))


if __name__ == "__main__":
    main()
