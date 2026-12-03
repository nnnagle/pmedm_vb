"""Step 6's fifth covariance check (``PLAN_latent_step6.md`` version 10,
§18): ``noT_Btotal_dedup`` with its variances (and B's targets) from the
survey's own replicates, an independent survey's, and a generalized variance
function evaluated at the estimates and at the truth. No fitting.

    python experiments/latent/step6_gvf_check.py --config experiments/embed/stage1_v2.json \\
        --inputs $PMEDM_VB_RUNS/latent/step6/inputs --puma 4701502 \\
        --all-problem $PMEDM_VB_RUNS/latent/step6/sigma_check/4701502/problem_all \\
        --out $PMEDM_VB_RUNS/latent/step6/gvf_check

Inputs as ``step6_totals_check.py``'s; the SBG replicates and both surveys
are ``step6_variance_check.py``'s (same seeds). Every arm is scored on the
first survey's error.

**The variance function** (:mod:`pmedm_vb.latent.variance_function`): per
table, level and series (``leaves``: the default leaves; ``totals``: the
table totals), fitted to the first survey's nonzero (estimate, variance)
pairs. A series without a fit keeps its own variances (reported).

**Directions without information** (``a'Σ⁻¹a`` below ``10⁻⁹`` of the
median: a composition-only table's own totals) are left out of the score
summaries and the rule.

**Arms** (each with and without ``ω²``): ``own``, ``indep`` (the second
survey's replicate variances), ``gvf_est`` (``f`` at the first survey's
estimates; a zero estimate keeps its floor), ``gvf_truth`` (``f`` at
``max(truth, 1)``).

Writes under ``<out>/<puma>/``: ``gvf_coefficients.csv`` (per source: the
published real data, each SBG replicate's first survey; table, level,
series: ``n``, ``a``, ``b``, spread), ``sbg_direct.csv``, ``sbg_scores.csv``,
``sbg_B_groups.csv``, ``summary.json`` (with §18's calibration rule per
arm).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from step6_sigma_check import PRIOR_SD, SEED_TAG, stacked
from step6_totals_check import DEDUP, SHARED, roots, totals_of
from step6_variance_check import SECOND_TAG, score_table

from pmedm_vb.data.cache import OFFLINE_ENV
from pmedm_vb.progress import logger, stage, write_text

ARMS = ("own", "indep", "gvf_est", "gvf_truth")
Z_LIMIT = 0.2
MEDIAN_RANGE = (0.3, 0.6)
ZERO_INFORMATION = 1e-9


def fit_series(rs, Y: np.ndarray, v: np.ndarray, est: dict, var: dict) -> dict:
    """``(table, level, series) -> VarianceFunction | None``."""
    from pmedm_vb.latent.variance_function import fit_variance_function

    fits = {}
    for table in np.unique(rs.x_table):
        mask = rs.x_table == table
        level = str(rs.x_level[mask][0])
        rows = rs.leaf_rows[mask]
        fits[(str(table), level, "leaves")] = fit_variance_function(Y[rows], v[rows])
    keys = pd.DataFrame([(k[0], k[2], est[k], var[k]) for k in est if k in var],
                        columns=["level", "table", "Y", "v"])
    for (level, table), sub in keys.groupby(["level", "table"]):
        fits[(str(table), str(level), "totals")] = fit_variance_function(sub["Y"], sub["v"])
    return fits


def coefficient_rows(source: str, fits: dict) -> list[dict]:
    return [{"source": source, "table": t, "level": lv, "series": s,
             "n": None if f is None else f.n, "a": None if f is None else f.a,
             "b": None if f is None else f.b, "spread": None if f is None else f.spread}
            for (t, lv, s), f in sorted(fits.items())]


def leaf_variances(rs, fits: dict, at: np.ndarray, fallback: np.ndarray,
                   estimate: np.ndarray | None) -> np.ndarray:
    """The leaves' variances ``f(at)``; with ``estimate``, a zero estimate keeps
    ``fallback`` (its floor); a series without a fit keeps ``fallback``."""
    out = np.asarray(fallback, float).copy()
    for table in np.unique(rs.x_table):
        mask = rs.x_table == table
        f = fits.get((str(table), str(rs.x_level[mask][0]), "leaves"))
        if f is None:
            continue
        rows = rs.leaf_rows[mask]
        vals = f(at[rows])
        if estimate is not None:
            vals = np.where(estimate[rows] == 0, out[rows], vals)
        out[rows] = np.where(vals > 0, vals, out[rows])
    return out


def total_variances(fits: dict, at: dict, fallback: dict, estimate: dict | None) -> dict:
    out = dict(fallback)
    for k, y in at.items():
        f = fits.get((k[2], k[0], "totals"))
        if f is None or k not in out:
            continue
        if estimate is not None and estimate.get(k, 1.0) == 0:
            continue
        val = float(f(np.array([y]))[0])
        if val > 0:
            out[k] = val
    return out


def calibration(scores: pd.DataFrame, families=("total", "shared total")) -> pd.DataFrame:
    """§18's rule per arm at ``ω² = 0``: the largest |mean z| over the
    tables' totals and shared totals (``families``), the pooled median
    ratios' range."""
    s0 = scores[scores["omega2"] == 0.0]
    tab = s0[(s0["table"] != "(all)") & s0["family"].isin(list(families))]
    zmax = tab.groupby(["arm", "family", "level", "table"])["mean_z"].mean().abs() \
        .groupby("arm").max()
    pooled = s0[s0["table"] == "(all)"].groupby(["arm", "family", "level"])["median_ratio"].mean()
    out = pd.DataFrame({"max_abs_mean_z": zmax,
                        "pooled_median_min": pooled.groupby("arm").min(),
                        "pooled_median_max": pooled.groupby("arm").max()})
    out["calibrated"] = (out["max_abs_mean_z"] <= Z_LIMIT) \
        & (out["pooled_median_min"] >= MEDIAN_RANGE[0]) \
        & (out["pooled_median_max"] <= MEDIAN_RANGE[1])
    return out.reset_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--inputs", required=True, type=Path, help="step6_inputs.py's --out")
    parser.add_argument("--puma", default="4701502")
    parser.add_argument("--all-problem", type=Path, default=None,
                        help="the all set's problem (step6_sigma_check.py's problem_all)")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args()
    os.environ.setdefault(OFFLINE_ENV, "1")

    from pmedm_vb.assemble.allcells import constraint_tables, trees
    from pmedm_vb.assemble.build import build_puma
    from pmedm_vb.assemble.inputs import PMEDMInputs
    from pmedm_vb.assemble.prior import prior_variance
    from pmedm_vb.embed.config import load_config
    from pmedm_vb.latent.area import block_group_units
    from pmedm_vb.latent.block_groups import draw_survey, draw_truth_allocation
    from pmedm_vb.latent.table_covariance import (
        TractCovariance,
        direct_check,
        direction_matrix,
        directions,
        row_structure,
        score_check,
        shared_directions,
        total_precisions,
    )

    t_start = time.perf_counter()
    config = load_config(args.config)
    area = config.area
    src = args.inputs / str(args.puma)
    out = args.out / str(args.puma)
    out.mkdir(parents=True, exist_ok=True)
    pdef = PMEDMInputs.load(src / "problem")
    all_dir = args.all_problem or out / "problem_all"
    if (all_dir / "manifest.json").exists():
        pall = PMEDMInputs.load(all_dir)
    else:
        with stage(f"build_puma {args.puma} (all)"):
            pall = build_puma(area, str(args.puma), constraint_tables(area, "all"))
        pall.save(all_dir)
    same_units = pdef.units["SERIALNO"].astype(str).equals(pall.units["SERIALNO"].astype(str))
    same_zones = pdef.block_groups.equals(pall.block_groups)
    if not (same_units and same_zones):
        raise SystemExit(f"the default and all problems differ: units {same_units}, "
                         f"block groups {same_zones}")
    bg_tract = pdef.zone_tracts()
    nT, B = pdef.A_T.shape[0], pdef.A_B.shape[0]
    omega2 = float(prior_variance(PRIOR_SD, pdef.n, pdef.N))
    rs = row_structure(list(pdef.tract_constraints), list(pdef.bg_constraints), bg_tract, nT)
    names_all = (list(pall.tract_constraints), list(pall.bg_constraints))
    root = roots(trees(area))
    summary: dict = {"puma": str(args.puma), "omega2": omega2, "leaves": int(rs.n_x),
                     "groups": len(rs.groups)}

    # ---- the published variances' function ---------------------------------
    est_r, var_r = totals_of(rs, names_all, root, pall.targets(), pall.sigma_v, nT, B)
    fits_real = fit_series(rs, pdef.targets(), pdef.sigma_v, est_r, var_r)
    coef = coefficient_rows("real", fits_real)

    # ---- SBG ------------------------------------------------------------------
    with np.load(src / "pmedm_map.npz", allow_pickle=True) as fit:
        W = fit["W"]
        summary["pmedm_N"] = float(fit["N"]) if "N" in fit else None
    households, gq = block_group_units(pdef, bg_tract)
    N_b = households + gq
    N_int = np.rint(N_b).astype(np.int64)
    if summary["pmedm_N"] is None or not np.isclose(summary["pmedm_N"], N_b.sum()):
        logger.warning("pmedm_map.npz was not fitted with N = sum N_b (%s); rerun step6_inputs",
                       summary["pmedm_N"])
    with np.load(src / "records.npz") as rec:
        Xcal = rec["Xcal"]
    keep_bg = N_int > 0
    jT, jB = pdef.X_T.shape[1], pdef.X_B.shape[1]
    X_T = sp.hstack([pdef.X_T, pall.X_T]).tocsr()
    X_B = sp.hstack([pdef.X_B, pall.X_B]).tocsr()
    dirs = pd.concat([directions(rs, keep_bg), shared_directions(rs, SHARED, keep_bg)],
                     ignore_index=True)
    Amat = direction_matrix(rs, dirs)

    def parts(Y_T, Y_B):
        """The default rows and the totals of a table pair (estimates or variances)."""
        return stacked(Y_T[:, :jT], Y_B[:, :jB]), stacked(Y_T[:, jT:], Y_B[:, jB:])

    direct_rec, score_frames, bgroups, unfitted = [], [], [], set()
    for rep in range(args.replicates):
        rng = np.random.default_rng([args.seed, SEED_TAG, rep])
        rng2 = np.random.default_rng([args.seed, SEED_TAG, rep, SECOND_TAG])
        with stage(f"SBG replicate {rep}"):
            truth = draw_truth_allocation(W, N_int, rng)
            first = draw_survey(truth, X_B, X_T, Xcal, bg_tract, nT, rng)
            second = draw_survey(truth, X_B, X_T, Xcal, bg_tract, nT, rng2)
            true_B, true_T = truth.tables(X_B, X_T, bg_tract, nT)
        Y, Y_all = parts(first.Y_T, first.Y_B)
        v1, v1_all = parts(first.var_T, first.var_B)
        v2, v2_all = parts(second.var_T, second.var_B)
        T, T_all = parts(true_T, true_B)
        e = Y - T
        est, var1 = totals_of(rs, names_all, root, Y_all, v1_all, nT, B)
        _, var2 = totals_of(rs, names_all, root, Y_all, v2_all, nT, B)
        t_est, _ = totals_of(rs, names_all, root, T_all, T_all, nT, B)
        fits = fit_series(rs, Y, v1, est, var1)
        coef += coefficient_rows(f"SBG {rep}", fits)
        unfitted |= {k for k, f in fits.items() if f is None}
        sources = {
            "own": (v1, var1),
            "indep": (v2, var2),
            "gvf_est": (leaf_variances(rs, fits, Y, v1, Y), total_variances(fits, est, var1, est)),
            "gvf_truth": (leaf_variances(rs, fits, np.maximum(T, 1.0), v1, None),
                          total_variances(fits, {k: max(x, 1.0) for k, x in t_est.items()},
                                          var1, None)),
        }
        for w2 in (0.0, omega2):
            for arm, (v, var) in sources.items():
                rw = total_precisions(rs, v, var, tract_cells=False, composition=DEDUP, omega2=w2)
                tb = rw.table.copy()
                for k, x in (("omega2", w2), ("arm", arm), ("replicate", rep)):
                    tb.insert(0, k, x)
                bgroups.append(tb)
                cov = TractCovariance.precision(rs, rw.precision_x, nT, rw.rank)
                q, dim = direct_check(cov, e)
                direct_rec.append({"replicate": rep, "arm": arm, "omega2": w2, "quad": q,
                                   "dim": dim, "ratio": q / dim})
                sc = score_check(cov, e, dirs, Amat)
                # a composition-only table's own totals carry no information
                # (a'Σ⁻¹a at rounding level): left out of the summaries
                info = sc["information"].to_numpy()
                none = info <= ZERO_INFORMATION * np.median(info[info > 0])
                sc.loc[none, ["ratio", "z"]] = np.nan
                sc = sc[~none]
                score_frames.append(score_table(sc, {"replicate": rep, "arm": arm, "omega2": w2}))
        logger.info("replicate %d done (%.0fs)", rep, time.perf_counter() - t_start)

    direct = pd.DataFrame(direct_rec)
    scores = pd.concat(score_frames, ignore_index=True)
    sb = pd.concat(bgroups, ignore_index=True)
    coef = pd.DataFrame(coef)
    calib = calibration(scores)
    write_text(out / "gvf_coefficients.csv", coef.to_csv(index=False))
    write_text(out / "sbg_direct.csv", direct.to_csv(index=False))
    write_text(out / "sbg_scores.csv", scores.to_csv(index=False))
    write_text(out / "sbg_B_groups.csv", sb.to_csv(index=False))
    pooled = scores[scores["table"] == "(all)"].groupby(
        ["arm", "omega2", "family", "level"])[["mean_ratio", "median_ratio", "mean_z"]].mean(
        ).reset_index()
    summary["unfitted_series"] = sorted("/".join(k) for k in unfitted)
    summary["calibration"] = calib.to_dict(orient="records")
    summary["sbg_B"] = sb.groupby(["arm", "omega2"]).agg(
        groups=("table", "size"), converged=("converged", "sum"),
        max_rel_grad=("max_rel_grad", "max")).reset_index().to_dict(orient="records")
    summary["sbg_direct"] = direct.groupby(["arm", "omega2"])["ratio"].mean().reset_index(
        ).to_dict(orient="records")
    summary["sbg_scores_pooled"] = pooled.to_dict(orient="records")
    summary["seconds"] = time.perf_counter() - t_start
    write_text(out / "summary.json", json.dumps(summary, indent=1, default=str))

    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 300)
    logger.info("direct check (mean over replicates):\n%s",
                direct.groupby(["arm", "omega2"])["ratio"].mean().unstack().round(3).to_string())
    for col in ("mean_ratio", "median_ratio", "mean_z"):
        logger.info("%s over replicates (pooled tables):\n%s", col,
                    pooled.pivot_table(index=["arm", "omega2"], columns=["family", "level"],
                                       values=col).round(2).to_string())
    by_table = scores[(scores["omega2"] == 0.0) & (scores["family"] != "leaf")].groupby(
        ["family", "level", "table", "arm"])[["median_ratio", "mean_z"]].mean()
    for col in ("median_ratio", "mean_z"):
        logger.info("%s by table (ω² = 0, totals and shared totals):\n%s", col,
                    by_table[col].unstack("arm")[list(ARMS)].round(2).to_string())
    logger.info("§18's rule (ω² = 0; |mean z| ≤ %.1f, pooled medians in %s):\n%s", Z_LIMIT,
                MEDIAN_RANGE, calib.round(3).to_string(index=False))
    side = coef[coef["source"].isin(["real", "SBG 0"])].pivot_table(
        index=["table", "level", "series"], columns="source", values=["a", "b", "spread"])
    logger.info("variance functions, real against SBG's first replicate:\n%s",
                side.round(4).to_string())
    if unfitted:
        logger.warning("series without a variance function (own variances kept): %s",
                       summary["unfitted_series"])
    print("done;", out)


if __name__ == "__main__":
    main()
