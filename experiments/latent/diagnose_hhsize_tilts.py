"""Why the fitted deviations ``Û`` take mass from large households, and
whether a household-size direction in the deviation basis fixes it (step 5's
household-size diagnostics, the two follow-ups of ``diagnose_step5_hhsize``).

    python experiments/latent/diagnose_hhsize_tilts.py --config experiments/embed/stage1_v2.json \\
        --regions experiments/latent/regions_tn.json \\
        --run $PMEDM_VB_RUNS/embed/stage1_v2/d16_g0.5_r0.01 \\
        --step1 $PMEDM_VB_RUNS/latent/step1_sigma --step3 $PMEDM_VB_RUNS/latent/step3 \\
        --step3b $PMEDM_VB_RUNS/latent/step3b --step4 $PMEDM_VB_RUNS/latent/step4 \\
        --step4c $PMEDM_VB_RUNS/latent/step4c --step5 $PMEDM_VB_RUNS/latent/step5 \\
        --out $PMEDM_VB_RUNS/latent/step5/diagnose_tilts --unit-replicates 0 --threads 16

**Units:** simulation S at step 4c's pairs, replicates ``--unit-replicates``
(default 0) of every region, built as step 5's regional run builds them
(:class:`step4c_joint.Replicate`, the cut totals module, ``Û`` the MAP of
``U`` given the module's mean shares, :func:`~pmedm_vb.latent.free_shares.fit_cut_U`).
The prior's household-size mix is ``N_b Σ_i p_bi x_ij`` over the fitted
table ``household_size``'s cells (``N_b`` the rounded totals), compared
with the truth's and with ``U = 0``'s. The full fit's ``Û`` is checked
against the regional run's (``--step5``'s ``map.npz``).

**Cause (leave-one-table-out):** ``Û`` refitted with one table of the fitted
set left out (its cells removed from ``Y``, from ``Σ``'s blocks and from the
contributions; ``unit_type`` always kept, as it sets the households /
group-quarters split within a zone), for every table; and once with only
``household_size`` and ``unit_type``. Per variant: the prior's sums by size
relative to the truth's, and, derived here, the share of ``Û``'s effect on
a size that leaving the table out removes:
``restored = (r_without - r_full) / (r_U0 - r_full)``, ``r`` the prior's sum
over the truth's (1: back to ``U = 0``; 0: as the full fit; negative: worse).

**Fix (augmented basis):** ``g`` with household-size indicator columns
appended (every size but the most common, 2 persons, whose indicator the
others and the group-quarters columns span; standardized with the base
weights as the basis's own columns), the same ``τ`` on them. ``Û`` refitted;
the prior's mix by size; and the realized MAP's point scores (step 4c's:
``lor_mae``, ``tvd``, ``rare_rms``, ``b1_rms_z``, ``b2_rms_z``, via
:func:`step4d_free_shares.write_scores`) beside the full basis's, so that a
fix that hurts the transfer to the held-out tables shows.

Writes ``<out>/summary.txt``, ``by_variant.csv`` (variant x size, pooled),
``cells.csv`` (per unit, zone, variant and size), ``fits.csv`` and the
point scores under ``<out>/scores/<variant>/<region>/r<k>/``.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

TABLE = "household_size"
KEEP_ALWAYS = ("unit_type",)
#: The size whose indicator is left out of the augmented basis.
DROP_SIZE = "size_2_to_3"


def table_of(cell: str) -> str:
    return cell.split(":", 1)[0]


def subset_area(rep, keep: np.ndarray):
    """The region's area (``Y``, ``Σ``) restricted to the fitted cells
    ``keep`` (positions in ``rep.pA.cells``)."""
    from pmedm_vb.latent.area import ColumnMap
    from pmedm_vb.latent.calibration import BlockSigma

    area = rep.area
    C, Z = len(area.bg_cells), area.B
    Y = np.asarray(area.Y, float).ravel()
    if Y.size != C * Z:
        raise SystemExit("the area's Y is not cells x zones")
    Ck = keep.size
    blocks = [np.asarray(B, float)[:C, :C][np.ix_(keep, keep)] for B in rep.draw.blocks]
    floor = np.asarray(rep.draw.floor, float)[:, :C][:, keep]
    sigma = BlockSigma(blocks, floor, Z, float(rep.sigma.prior_var))
    columns = ColumnMap(base_columns=np.arange(Ck), tract_src=np.zeros(0, dtype=int),
                        bg_src=np.arange(Ck),
                        checks={"J_T": 0, "J_B": Ck, "J0": Ck, "one_to_one": True})
    sub = replace(area, bg_cells=[area.bg_cells[j] for j in keep], columns=columns,
                  Y=Y.reshape(C, Z)[keep].ravel(), sigma=sigma,
                  checks={**area.checks, "n_cells": Ck, "n_rows": Ck * Z})
    for t in range(Z):
        if not np.array_equal(sub.tract_rows(t), np.arange(Ck) * Z + t):
            raise SystemExit("the subset area's rows are not the stacked layout's")
    return sub


def augmented_basis(G: np.ndarray, Xhh: np.ndarray, labels: list[str], weight: np.ndarray
                    ) -> tuple[np.ndarray, list[str]]:
    """``[G, standardized size indicators]`` (module notes)."""
    q = weight / weight.sum()
    cols, names = [], []
    for j, lab in enumerate(labels):
        if lab == DROP_SIZE:
            continue
        x = Xhh[:, j]
        m = q @ x
        sd = np.sqrt(q @ (x - m) ** 2)
        cols.append((x - m) / sd)
        names.append(lab)
    return np.column_stack([G, *cols]), names


def main() -> None:
    import step4c_joint as s4c
    import step4d_free_shares as s4d
    import step4e_cut as s4e
    from collect_step4c import accuracy
    from pmedm_vb.latent.collapsed import PairOperator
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
    parser.add_argument("--step5", type=Path, default=None,
                        help="step 5 regional root (to check the full fit's U against the run's)")
    parser.add_argument("--unit-replicates", type=int, nargs="+", default=[0])
    args = parser.parse_args()
    out = args.out
    regions, chosen, choice = s4d.setup(args, {"diagnostic": "household-size tilts"})
    s = s4c._SHARED
    units = [u for u in s4d.units_at_s_pairs(regions, chosen, choice, max(args.unit_replicates) + 1)
             if u[3] in set(args.unit_replicates)]
    XA = s["X"]["A"].tocsc()
    weight = np.asarray(s["data"].weight, float)
    fits, cells_rows = [], []
    pair_cache: dict = {}                    # variant -> PairOperator (the same cells in every unit)
    t_all = time.perf_counter()
    for rid, c, m, k in units:
        t0 = time.perf_counter()
        rep = s4c.Replicate("S", rid, k)
        names = list(rep.pA.cells)
        C = len(names)
        tables = list(dict.fromkeys(table_of(n) for n in names))
        hh = np.array([j for j, n in enumerate(names) if table_of(n) == TABLE])
        labels = [names[j].split(":", 1)[1] for j in hh]
        kappa, tau = c * rep.n_A, m * s["tau_ref_g"]
        x, Sx = s4e.direct_unit_totals(rep)
        mean, _cov = cut_totals(x, Sx, rep.N_A)
        shares = mean / rep.N_A
        psi = shares_to_psi(shares)
        N_int = round_totals(mean, rep.N_A).astype(float)
        logb = zone_log_bases(rep.ref["logb"], rep.ref["zone"], rep.Z, s4c.MODE)
        truth = np.asarray(rep.true_pop.Y, float)[:, :C][:, hh]             # (Z, sizes)
        Ysurvey = np.asarray(rep.draw.Y, float)[:, :C][:, hh]
        Xhh = np.asarray(XA[:, hh].todense(), float)
        phi = dirmult_phi(rep.N_A, kappa)
        tag = {"simulation": "S", "region": rid, "replicate": k, "c": c, "tau_multiple": m,
               "tau": tau, "kappa": kappa, "phi": phi}

        def prior_counts(engine, theta, U):
            p = engine.probabilities(theta, U)                                # (M, Z)
            return N_int[:, None] * (Xhh.T @ p).T, p

        def record(variant, prior, extra=None):
            for b in range(rep.Z):
                for j, lab in enumerate(labels):
                    cells_rows.append({"region": rid, "replicate": k, "zone_index": b,
                                       "variant": variant, "size": lab,
                                       "prior": float(prior[b, j]),
                                       "truth": float(truth[b, j]),
                                       "Y": float(Ysurvey[b, j])})
            if extra is not None:
                fits.append({**tag, "variant": variant, **extra})

        # -- the full fit, U = 0, and the check against the run ---------------
        G = np.asarray(s["G"], float)
        theta0 = np.zeros(G.shape[1])
        eng = free_share_engine(rep.area, s["H"], rep.ref["theta"], G, logb, s["pairs"],
                                rep.N_A, kappa)
        fit, _ = fit_cut_U(eng, theta0, tau, psi, gtol=args.map_gtol, max_iter=args.map_max_iter)
        prior_full, p_full = prior_counts(eng, theta0, fit.U)
        prior_u0, _ = prior_counts(eng, theta0, np.zeros_like(fit.U))
        check = np.nan
        if args.step5 is not None:
            mp = args.step5 / "C3" / rid / f"r{k}" / "map.npz"
            if mp.exists():
                check = float(np.abs(np.load(mp)["U"] - fit.U).max())
        record("U0", prior_u0)
        record("full", prior_full, {"objective": fit.objective, "converged": fit.converged,
                                    "u_norm": float(np.sqrt((fit.U ** 2).sum(1)).mean()),
                                    "cells": C, "u_check_vs_run": check})

        # -- point scores of the realized MAP: full basis ----------------------
        def scores(variant, p_mz):
            res = solve_conditional_fixed_shares(XA, p_mz, N_int / N_int.sum(), rep.N_A,
                                                 rep.N_A / phi, rep.pA.inputs.targets(),
                                                 rep.sigma_dense, tol=args.cond_tol,
                                                 max_iter=args.cond_max_iter)
            q = (N_int / N_int.sum())[:, None] * p_mz.T
            d = out / "scores" / variant / rid / f"r{k}"
            d.mkdir(parents=True, exist_ok=True)
            s4d.write_scores(rep, res.r, q, {**tag, "variant": variant}, d)
            frames = {n: pd.read_csv(d / n, dtype={"zone": str})
                      for n in ("scores.csv", "rare.csv", "transfer.csv")}
            return accuracy(frames, variant).iloc[0].to_dict(), bool(res.converged)

        acc_full, ok_full = scores("full", p_full)
        fits[-1].update({f"acc_{a}": v for a, v in acc_full.items()},
                        realized_converged=ok_full)

        # -- the fix: household-size indicators in g ----------------------------
        Gaug, added = augmented_basis(G, Xhh, labels, weight)
        theta_aug = np.zeros(Gaug.shape[1])
        eng_aug = free_share_engine(rep.area, s["H"], rep.ref["theta"], Gaug, logb, s["pairs"],
                                    rep.N_A, kappa)
        fit_aug, _ = fit_cut_U(eng_aug, theta_aug, tau, psi, gtol=args.map_gtol,
                               max_iter=args.map_max_iter)
        prior_aug, p_aug = prior_counts(eng_aug, theta_aug, fit_aug.U)
        acc_aug, ok_aug = scores("augmented", p_aug)
        coef = fit_aug.U[:, G.shape[1]:]
        record("augmented", prior_aug, {
            "objective": fit_aug.objective, "converged": fit_aug.converged,
            "u_norm": float(np.sqrt((fit_aug.U ** 2).sum(1)).mean()), "cells": C,
            "added_columns": added, "added_coef_mean": coef.mean(0).tolist(),
            "realized_converged": ok_aug, **{f"acc_{a}": v for a, v in acc_aug.items()}})

        # -- the cause: one table left out ---------------------------------------
        variants = [(f"without_{t}", np.array([j for j, n in enumerate(names)
                                                if table_of(n) != t]))
                    for t in tables if t not in KEEP_ALWAYS]
        variants.append(("only_household_size", np.array(
            [j for j, n in enumerate(names) if table_of(n) in (TABLE, *KEEP_ALWAYS)])))
        for variant, keep in variants:
            area = subset_area(rep, keep)
            if variant not in pair_cache:
                pair_cache[variant] = PairOperator(XA[:, keep], workers=args.threads)
            pairs = pair_cache[variant]
            e = free_share_engine(area, s["H"], rep.ref["theta"], G, logb, pairs, rep.N_A, kappa)
            f, _ = fit_cut_U(e, theta0, tau, psi, gtol=args.map_gtol, max_iter=args.map_max_iter)
            pr, _ = prior_counts(e, theta0, f.U)
            record(variant, pr, {"objective": f.objective, "converged": f.converged,
                                 "u_norm": float(np.sqrt((f.U ** 2).sum(1)).mean()),
                                 "cells": int(keep.size)})
        logger.info("%s r%d: %d variants, %.0fs (U check vs the run %.2e)", rid, k,
                    len(variants) + 3, time.perf_counter() - t0, check)

    cells = pd.DataFrame(cells_rows)
    order = list(dict.fromkeys(cells["size"]))
    agg = cells.groupby(["variant", "size"])[["prior", "truth", "Y"]].sum()
    ratio = (agg["prior"] / agg["truth"]).unstack("size")[order]
    full, u0 = ratio.loc["full"], ratio.loc["U0"]
    restored = (ratio - full) / (u0 - full)
    vorder = ["U0", "full", "augmented", "only_household_size"] + sorted(
        v for v in ratio.index if v.startswith("without_"))
    ratio, restored = ratio.reindex(vorder), restored.reindex(vorder)
    y_ratio = (agg["Y"] / agg["truth"]).unstack("size")[order].loc["full"]
    fits_df = pd.DataFrame(fits)
    acc_cols = [c for c in fits_df.columns if c.startswith("acc_")]
    acc = fits_df[fits_df["variant"].isin(["full", "augmented"])].groupby("variant")[acc_cols].mean()
    unorm = fits_df.groupby("variant")[["u_norm", "objective"]].mean().reindex(vorder)
    with pd.option_context("display.width", 250, "display.max_columns", 40,
                           "display.max_rows", 200):
        text = [f"Household-size tilts: {len(units)} units (replicates {args.unit_replicates}); "
                f"sizes {', '.join(order)}; {time.perf_counter() - t_all:.0f}s",
                f"   U check (full fit against the regional run's map.npz): max abs "
                f"{fits_df.loc[fits_df['variant'] == 'full', 'u_check_vs_run'].max():.3g}",
                f"   survey Y over truth (reference): "
                + ", ".join(f"{s_} {v:.4f}" for s_, v in y_ratio.items()), "",
                "1. The prior's household-size sums over the truth's, by variant "
                "(U0: no tilt; full: the run's U-hat; augmented: g with size indicators; "
                "only_household_size: U fitted to household_size and unit_type alone; "
                "without_<t>: table t left out)",
                ratio.round(4).to_string(), "",
                "2. Share of U-hat's effect removed: (r_variant - r_full)/(r_U0 - r_full) "
                "(1: back to U = 0; 0: as the full fit; negative: further away)",
                restored.round(3).to_string(), "",
                "3. Realized MAP's point scores, full basis vs augmented (mean over units)",
                acc.round(4).to_string(), "",
                "4. Size of the fitted tilts (mean over zones of ||u_b||) and the MAP objective",
                unorm.round(4).to_string(), ""]
    out.mkdir(parents=True, exist_ok=True)
    ratio.to_csv(out / "by_variant.csv")
    restored.to_csv(out / "restored.csv")
    cells.to_csv(out / "cells.csv", index=False)
    write_text(out / "fits.csv", fits_df.to_csv(index=False))
    write_text(out / "summary.txt", "\n".join(text) + "\n")
    print("\n".join(text))
    (out / "done.json").write_text(json.dumps({"units": len(units)}))


if __name__ == "__main__":
    main()
