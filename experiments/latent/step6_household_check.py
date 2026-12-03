"""Step 6's seventh covariance check (``PLAN_latent_step6.md`` version 12,
§20): stage 2's structure. ``Σ`` is ``noT_Btotal_dedup`` with B25003
composition only too (B03002, B19001, B25003), the other tables' totals
clipped as in §19; the household total (B25003's total) enters through a
totals module, one observation per block group, its error independent of
the tables'. No fitting.

    python experiments/latent/step6_household_check.py --config experiments/embed/stage1_v2.json \\
        --inputs $PMEDM_VB_RUNS/latent/step6/inputs --puma 4701502 \\
        --all-problem $PMEDM_VB_RUNS/latent/step6/sigma_check/4701502/problem_all \\
        --out $PMEDM_VB_RUNS/latent/step6/household_check

Inputs, SBG replicates and the variance function as ``step6_clip_check.py``'s
(same seeds); the surveys with nonresponse missing at random, each sampled
unit responding with probability ``RESPONSE = 2/3`` (weights ``12``; §20).
Every arm is scored on the first survey's error.

**Arms** (each with and without ``ω²``): ``own`` (survey 1's replicate
variances), ``indep`` (survey 2's), ``gvf_truth`` (``f`` at
``max(truth, 1)``); the household module's variance is the arm's for
B25003's block-group total, ``+ ω²``.

**Scores**: the family *household total*, ``e/√v`` per block group and
``Σe/√Σv`` per tract over its kept block groups; the B19001 + B25003 shared
total dropped; the direct check adds ``Σ e²/v`` over the block groups.
§18's rule with the household family among the totals.

**The real data**: ``f`` at the published estimates, clipped, B25003
composition only (the clipping report).

**With vacancy** (``--vacancy``; §21): the surveys from
:func:`~pmedm_vb.latent.block_groups.draw_survey_vacancy`, block group ``b``'s
vacant units the published B25002 count rounded (``step6_vacancy_inputs.py``'s
``vacancy.npz``); ``household_gvf.csv`` and the log compare the variance
functions of the household totals (B25003's) and of the vacant counts, real
against each SBG survey.

Writes under ``<out>/<puma>/`` the files ``step6_clip_check.py`` writes,
with ``sbg_household.csv`` (per replicate, arm, ``ω²`` and block group:
the estimate, truth, variance, ``z``).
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
from step6_clip_check import CLIP, clip_summary
from step6_gvf_check import (
    ZERO_INFORMATION,
    calibration,
    fit_series,
    leaf_variances,
    total_variances,
)
from step6_sigma_check import FLOOR, PRIOR_SD, SEED_TAG, stacked
from step6_totals_check import roots, totals_of
from step6_variance_check import SECOND_TAG, score_table

from pmedm_vb.data.cache import OFFLINE_ENV
from pmedm_vb.progress import logger, stage, write_text

ARMS = ("own", "indep", "gvf_truth")
HOUSEHOLDS = "B25003"
DEDUP = ("B03002", "B19001", HOUSEHOLDS)
SHARED = (("B01001", "B03002"),)
FAMILIES = ("total", "shared total", "household total")
RESPONSE = 2.0 / 3.0


def gvf_row(f) -> dict:
    """A variance function's coefficients (``None`` if unfitted)."""
    return {"n": None if f is None else f.n, "a": None if f is None else f.a,
            "b": None if f is None else f.b, "spread": None if f is None else f.spread}


def household_scores(e: np.ndarray, v: np.ndarray, tracts: np.ndarray) -> pd.DataFrame:
    """The household module's directions: each block group's ``e/√v`` and
    each tract's ``Σe/√Σv`` (block groups with ``v > 0``)."""
    ok = v > 0
    rec = [("household total", "block group", HOUSEHOLDS, int(t), 1.0 / vb, eb * eb / vb,
            eb / np.sqrt(vb)) for eb, vb, t in zip(e[ok], v[ok], tracts[ok])]
    for t in np.unique(tracts[ok]):
        s = ok & (tracts == t)
        es, vs = e[s].sum(), v[s].sum()
        rec.append(("household total", "tract", HOUSEHOLDS, int(t), 1.0 / vs, es * es / vs,
                    es / np.sqrt(vs)))
    return pd.DataFrame(rec, columns=["family", "level", "table", "tract", "information",
                                      "ratio", "z"])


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
    parser.add_argument("--vacancy", action="store_true",
                        help="SBG with vacant units (§21; needs vacancy.npz)")
    args = parser.parse_args()
    os.environ.setdefault(OFFLINE_ENV, "1")

    from pmedm_vb.assemble.allcells import constraint_tables, trees
    from pmedm_vb.assemble.build import build_puma
    from pmedm_vb.assemble.inputs import PMEDMInputs
    from pmedm_vb.assemble.prior import prior_variance
    from pmedm_vb.embed.config import load_config
    from pmedm_vb.latent.area import block_group_units
    from pmedm_vb.latent.block_groups import (
        draw_survey,
        draw_survey_vacancy,
        draw_truth_allocation,
    )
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
    from pmedm_vb.latent.variance_function import fit_variance_function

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

    # ---- the real data: f at the published estimates, clipped ---------------
    Y_r = pdef.targets()
    est_r, var_r = totals_of(rs, names_all, root, pall.targets(), pall.sigma_v, nT, B)
    _, var_rf = totals_of(rs, names_all, root, pall.targets(), pall.floored_variances(FLOOR),
                          nT, B)
    fits_real = fit_series(rs, Y_r, pdef.sigma_v, est_r, var_r)
    with stage("B with totals on the real data, f at the estimates, clipped"):
        rw_r = total_precisions(rs, leaf_variances(rs, fits_real, Y_r, pdef.floored_variances(FLOOR),
                                                   Y_r),
                                total_variances(fits_real, est_r, var_rf, est_r),
                                tract_cells=False, composition=DEDUP, clip=CLIP)
    clip_rows = [clip_summary(rw_r.clips, rw_r.table, {"source": "real", "arm": "gvf_est_clip",
                                                       "omega2": 0.0})]
    write_text(out / "real_B_groups.csv", rw_r.table.to_csv(index=False))
    summary["real_B"] = {"groups": len(rw_r.table),
                         "converged": int(rw_r.table["converged"].sum()),
                         "max_rel_grad": float(rw_r.table["max_rel_grad"].max()),
                         "clipped": len(rw_r.clips)}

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

    gvf_rows = [{"source": "real", "series": f"{HOUSEHOLDS} {lv}", **gvf_row(fits_real.get(
        (HOUSEHOLDS, lv, "totals")))} for lv in ("block group", "tract")]
    if args.vacancy:
        with np.load(src / "vacancy.npz") as vz:
            vac = {k: vz[k] for k in vz.files}
        bg_ids = pdef.block_groups["block_group_geoid"].astype(str).to_numpy()
        if not np.array_equal(vac["bg_geoid"].astype(str), bg_ids):
            raise SystemExit("vacancy.npz's block groups are not the problem's")
        V_b = np.rint(np.maximum(vac["bg_vacant_est"], 0.0)).astype(np.int64)
        summary["vacant_units"] = int(V_b.sum())
        gvf_rows += [{"source": "real", "series": f"vacant {lv}", **gvf_row(
            fit_variance_function(vac[f"{p}_vacant_est"], vac[f"{p}_vacant_var"]))}
            for lv, p in (("block group", "bg"), ("tract", "tract"))]

        def survey(truth, rng):
            return draw_survey_vacancy(truth, V_b, X_B, X_T, Xcal, bg_tract, nT, rng,
                                       response=RESPONSE)
    else:
        def survey(truth, rng):
            return draw_survey(truth, X_B, X_T, Xcal, bg_tract, nT, rng, response=RESPONSE)
    info_keys = ("population_units", "selected_units", "sampled_units", "g_min", "g_max")
    if args.vacancy:
        info_keys += ("selected_vacant", "noninterview_cells", "framed_tracts", "tracts",
                      "households_estimate", "households_true")
    hh_bg = np.flatnonzero(keep_bg)
    hh_keys = [("block group", int(b), HOUSEHOLDS) for b in hh_bg]
    hh_tract = np.asarray(bg_tract)[hh_bg]
    direct_rec, score_frames, bgroups, hh_rows, surveys, unfitted = [], [], [], [], [], set()
    for rep in range(args.replicates):
        rng = np.random.default_rng([args.seed, SEED_TAG, rep])
        rng2 = np.random.default_rng([args.seed, SEED_TAG, rep, SECOND_TAG])
        with stage(f"SBG replicate {rep}"):
            truth = draw_truth_allocation(W, N_int, rng)
            first = survey(truth, rng)
            second = survey(truth, rng2)
            true_B, true_T = truth.tables(X_B, X_T, bg_tract, nT)
        for k, sv in (("first", first), ("second", second)):
            surveys.append({"replicate": rep, "survey": k, **{f: sv.info[f] for f in info_keys}})
            if args.vacancy:
                gvf_rows += [{"source": f"SBG {rep} {k}", "series": f"vacant {lv}", **gvf_row(
                    fit_variance_function(y, v))}
                    for lv, y, v in (("block group", sv.vacant_B, sv.vacant_var_B),
                                     ("tract", sv.vacant_T, sv.vacant_var_T))]
        Y, Y_all = parts(first.Y_T, first.Y_B)
        v1, v1_all = parts(first.var_T, first.var_B)
        v2, v2_all = parts(second.var_T, second.var_B)
        T, T_all = parts(true_T, true_B)
        e = Y - T
        est, var1 = totals_of(rs, names_all, root, Y_all, v1_all, nT, B)
        _, var2 = totals_of(rs, names_all, root, Y_all, v2_all, nT, B)
        t_est, _ = totals_of(rs, names_all, root, T_all, T_all, nT, B)
        fits = fit_series(rs, Y, v1, est, var1)
        gvf_rows += [{"source": f"SBG {rep} first", "series": f"{HOUSEHOLDS} {lv}",
                      **gvf_row(fits.get((HOUSEHOLDS, lv, "totals")))}
                     for lv in ("block group", "tract")]
        unfitted |= {k for k, f in fits.items() if f is None}
        sources = {
            "own": (v1, var1),
            "indep": (v2, var2),
            "gvf_truth": (leaf_variances(rs, fits, np.maximum(T, 1.0), v1, None),
                          total_variances(fits, {k: max(x, 1.0) for k, x in t_est.items()},
                                          var1, None)),
        }
        missing = [k for k in hh_keys if k not in est]
        if missing:
            raise SystemExit(f"no published household total for {len(missing)} block groups")
        e_hh = np.array([est[k] - t_est[k] for k in hh_keys])
        for w2 in (0.0, omega2):
            for arm, (v, var) in sources.items():
                v_hh = np.array([var[k] for k in hh_keys]) + w2
                ok = v_hh > 0
                hh_rows.append(pd.DataFrame({
                    "replicate": rep, "arm": arm, "omega2": w2, "block_group": hh_bg,
                    "tract": hh_tract, "estimate": [est[k] for k in hh_keys],
                    "truth": [t_est[k] for k in hh_keys], "variance": v_hh,
                    "z": np.where(ok, e_hh / np.sqrt(np.where(ok, v_hh, 1.0)), np.nan)}))
                rw = total_precisions(rs, v, var, tract_cells=False, composition=DEDUP,
                                      omega2=w2, clip=CLIP)
                clip_rows.append(clip_summary(rw.clips, rw.table, {
                    "source": f"SBG {rep}", "arm": arm, "omega2": w2}))
                tb = rw.table.copy()
                for k, x in (("omega2", w2), ("arm", arm), ("replicate", rep)):
                    tb.insert(0, k, x)
                bgroups.append(tb)
                cov = TractCovariance.precision(rs, rw.precision_x, nT, rw.rank)
                q, dim = direct_check(cov, e)
                q += float(np.sum(e_hh[ok] ** 2 / v_hh[ok]))
                dim += int(ok.sum())
                direct_rec.append({"replicate": rep, "arm": arm, "omega2": w2, "quad": q,
                                   "dim": dim, "ratio": q / dim})
                sc = score_check(cov, e, dirs, Amat)
                # a composition-only table's own totals carry no information
                # (a'Σ⁻¹a at rounding level): left out of the summaries
                info = sc["information"].to_numpy()
                none = info <= ZERO_INFORMATION * np.median(info[info > 0])
                sc.loc[none, ["ratio", "z"]] = np.nan
                sc = pd.concat([sc[~none], household_scores(e_hh, v_hh, hh_tract)],
                               ignore_index=True)
                score_frames.append(score_table(sc, {"replicate": rep, "arm": arm, "omega2": w2}))
        logger.info("replicate %d done (%.0fs)", rep, time.perf_counter() - t_start)

    direct = pd.DataFrame(direct_rec)
    scores = pd.concat(score_frames, ignore_index=True)
    sb = pd.concat(bgroups, ignore_index=True)
    calib = calibration(scores, FAMILIES)
    households = pd.concat(hh_rows, ignore_index=True)
    write_text(out / "sbg_household.csv", households.to_csv(index=False))
    clips = pd.concat(clip_rows, ignore_index=True)
    write_text(out / "clips.csv", clips.to_csv(index=False))
    write_text(out / "sbg_direct.csv", direct.to_csv(index=False))
    write_text(out / "sbg_scores.csv", scores.to_csv(index=False))
    write_text(out / "sbg_B_groups.csv", sb.to_csv(index=False))
    pooled = scores[scores["table"] == "(all)"].groupby(
        ["arm", "omega2", "family", "level"])[["mean_ratio", "median_ratio", "mean_z"]].mean(
        ).reset_index()
    gvf = pd.DataFrame(gvf_rows)
    write_text(out / "household_gvf.csv", gvf.to_csv(index=False))
    summary["vacancy"] = bool(args.vacancy)
    summary["household_gvf"] = gvf_rows
    summary["response"] = RESPONSE
    summary["surveys"] = surveys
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
    logger.info("surveys (response %.3f):\n%s", RESPONSE,
                pd.DataFrame(surveys).round(3).to_string(index=False))
    logger.info("variance functions f(Y) = aY + bY² of the household totals and vacant "
                "counts, real against SBG:\n%s",
                gvf.pivot_table(index="series", columns="source", values="a").round(2).to_string())
    logger.info("their b:\n%s", gvf.pivot_table(index="series", columns="source",
                                                 values="b").round(5).to_string())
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
    logger.info("§18's rule (ω² = 0; |mean z| ≤ 0.2, pooled medians in (0.3, 0.6)):\n%s",
                calib.round(3).to_string(index=False))
    sbg = clips[clips["source"] != "real"].groupby(["arm", "omega2", "table", "kind"]).agg(
        totals=("totals", "sum"), clipped=("clipped", "sum"),
        median_factor=("median_factor", "median"), max_factor=("max_factor", "max"))
    logger.info("clipping in SBG (summed over replicates):\n%s",
                sbg[sbg["totals"] > 0].round(2).to_string())
    logger.info("clipping on the real data (f at the published estimates):\n%s",
                clips[clips["source"] == "real"].drop(columns=["source", "arm", "omega2"])
                .round(2).to_string(index=False))
    logger.info("B on the real data: %s", summary["real_B"])
    if unfitted:
        logger.warning("series without a variance function (own variances kept): %s",
                       summary["unfitted_series"])
    print("done;", out)


if __name__ == "__main__":
    main()
