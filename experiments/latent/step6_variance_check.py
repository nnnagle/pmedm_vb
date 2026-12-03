"""Step 6's fourth covariance check (``PLAN_latent_step6.md`` version 9, §17):
the third check's `λ = 1` and B-with-totals arms with the variances from an
independent survey of the same truth, B01001's sex subtotals as further
targets, and the signed score. No fitting.

    python experiments/latent/step6_variance_check.py --config experiments/embed/stage1_v2.json \\
        --inputs $PMEDM_VB_RUNS/latent/step6/inputs --puma 4701502 \\
        --all-problem $PMEDM_VB_RUNS/latent/step6/sigma_check/4701502/problem_all \\
        --out $PMEDM_VB_RUNS/latent/step6/variance_check

Inputs as ``step6_totals_check.py``'s. Per SBG replicate, the truth and the
first survey are the third check's (same seeds); a second survey of the
same truth is drawn from its own stream. Every arm is scored on the first
survey's error.

**Arms** (each with and without ``ω²``), over the default set's leaves:
``noT_l1`` (``diag v``), ``noT_Btotal_dedup`` (§16), ``noT_Btotal_dedup_sex``
(also B01001's sex subtotals per block group and tract, at their own
variances); each with the first survey's variances and targets and, as
``<arm>_indep``, the second's.

**Sex subtotals.** The `all` set's children of B01001's root that are
subtotals; a default leaf belongs to one when its contributions lie within
the subtotal's, and the members' contributions must sum to the subtotal's
exactly (else the subtotal is not used; reported).

Writes under ``<out>/<puma>/``: ``sbg_direct.csv``, ``sbg_scores.csv``
(per replicate, arm, family, level and table: directions, mean and median
score ratio, mean and standard deviation of the signed score),
``sbg_B_groups.csv``, ``summary.json``.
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
from step6_totals_check import DEDUP, SHARED, grid, leaf_sums, roots, totals_of

from pmedm_vb.data.cache import OFFLINE_ENV
from pmedm_vb.progress import logger, stage, write_text

SEX_TABLE = "B01001"
SECOND_TAG = 1


def sex_subtotals(pdef, pall, tree: dict) -> tuple[dict, dict]:
    """B01001's root's subtotal children: ``name -> the default cells`` under
    it, and per subtotal its check (members, largest contribution gap)."""
    lines = tree.get(SEX_TABLE, ())
    root = [line.name for line in lines if line.parent is None]
    if len(root) != 1:
        return {}, {"error": "no single root"}
    subs = [f"{SEX_TABLE}.{line.name}" for line in lines
            if line.parent == root[0] and line.name.endswith(":")]
    bg_def = list(pdef.bg_constraints)
    bg_all = list(pall.bg_constraints)
    ks = [k for k, n in enumerate(bg_def) if n.split(".", 1)[0] == SEX_TABLE]
    Xd = sp.csc_matrix(pdef.X_B)
    Xa = sp.csc_matrix(pall.X_B)
    out, check = {}, {}
    for name in subs:
        if name not in bg_all:
            check[name] = {"error": "not in the all set"}
            continue
        xs = Xa[:, bg_all.index(name)].toarray().ravel()
        members = []
        for k in ks:
            xk = Xd[:, k].toarray().ravel()
            if np.all(xk <= xs + 1e-12) and np.all((xk != 0) <= (xs != 0)):
                members.append(k)
        total = np.asarray(Xd[:, members].sum(axis=1)).ravel() if members else np.zeros_like(xs)
        gap = float(np.abs(total - xs).max())
        check[name] = {"members": len(members), "max_gap": gap}
        if members and gap == 0.0:
            out[name] = frozenset(bg_def[k] for k in members)
    return out, check


def sex_targets(subs: dict, names_all: tuple, v_all: np.ndarray, n_tracts: int, n_bg: int
                ) -> dict:
    """``(level, area, B01001) -> [(cells, the subtotal's own variance)]``."""
    tract_names, bg_names = names_all
    VT, VB = grid(v_all, len(tract_names), n_tracts, n_bg)
    out: dict = {}
    for name, cells in subs.items():
        k = bg_names.index(name)
        for b in range(n_bg):
            out.setdefault(("block group", b, SEX_TABLE), []).append((cells, VB[b, k]))
        if name in tract_names:
            k = tract_names.index(name)
            for t in range(n_tracts):
                out.setdefault(("tract", t, SEX_TABLE), []).append((cells, VT[t, k]))
    return out


def score_table(scores: pd.DataFrame, tag: dict) -> pd.DataFrame:
    def agg(g):
        return g.agg(directions=("ratio", "size"), mean_ratio=("ratio", "mean"),
                     median_ratio=("ratio", "median"), mean_z=("z", "mean"),
                     sd_z=("z", "std")).reset_index()

    out = agg(scores.groupby(["family", "level", "table"]))
    pooled = agg(scores.groupby(["family", "level"]))
    pooled["table"] = "(all)"
    out = pd.concat([out, pooled], ignore_index=True)
    for k, x in reversed(tag.items()):
        out.insert(0, k, x)
    return out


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
    tree = trees(area)
    root = roots(tree)
    subs, sub_check = sex_subtotals(pdef, pall, tree)
    summary: dict = {"puma": str(args.puma), "omega2": omega2, "leaves": int(rs.n_x),
                     "groups": len(rs.groups), "sex_subtotals": sub_check}
    if not subs:
        logger.warning("no usable %s subtotals: %s", SEX_TABLE, sub_check)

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

    def variances(survey):
        """The default leaves' variances, the totals' and the sex subtotals'."""
        v = stacked(survey.var_T[:, :jT], survey.var_B[:, :jB])
        Y_all = stacked(survey.Y_T[:, jT:], survey.Y_B[:, jB:])
        v_all = stacked(survey.var_T[:, jT:], survey.var_B[:, jB:])
        _, var = totals_of(rs, names_all, root, Y_all, v_all, nT, B)
        return v, var, sex_targets(subs, names_all, v_all, nT, B)

    direct_rec, score_frames, bgroups, partition = [], [], [], []
    for rep in range(args.replicates):
        rng = np.random.default_rng([args.seed, SEED_TAG, rep])
        rng2 = np.random.default_rng([args.seed, SEED_TAG, rep, SECOND_TAG])
        with stage(f"SBG replicate {rep}"):
            truth = draw_truth_allocation(W, N_int, rng)
            first = draw_survey(truth, X_B, X_T, Xcal, bg_tract, nT, rng)
            second = draw_survey(truth, X_B, X_T, Xcal, bg_tract, nT, rng2)
            true_B, true_T = truth.tables(X_B, X_T, bg_tract, nT)
        Y = stacked(first.Y_T[:, :jT], first.Y_B[:, :jB])
        e = Y - stacked(true_T[:, :jT], true_B[:, :jB])
        sources = {"": variances(first), "_indep": variances(second)}
        Y_all = stacked(first.Y_T[:, jT:], first.Y_B[:, jB:])
        est, _ = totals_of(rs, names_all, root, Y_all, Y_all, nT, B)
        sums = leaf_sums(rs, Y)
        partition.append(max((abs(sums[k] - est[k]) for k in est if k in sums), default=0.0))
        for w2 in (0.0, omega2):
            for tag, (v, var, sex) in sources.items():
                arms = {f"noT_l1{tag}": TractCovariance.diagonal(
                    np.where(rs.is_leaf, v + w2, np.inf), rs.row_tract, nT)}
                for name, extra in ((f"noT_Btotal_dedup{tag}", None),
                                    (f"noT_Btotal_dedup_sex{tag}", sex)):
                    if extra is not None and not subs:
                        continue
                    rw = total_precisions(rs, v, var, tract_cells=False, composition=DEDUP,
                                          omega2=w2, extra=extra)
                    tb = rw.table.copy()
                    for k, x in (("omega2", w2), ("arm", name), ("replicate", rep)):
                        tb.insert(0, k, x)
                    bgroups.append(tb)
                    arms[name] = TractCovariance.precision(rs, rw.precision_x, nT, rw.rank)
                for arm, cov in arms.items():
                    q, dim = direct_check(cov, e)
                    direct_rec.append({"replicate": rep, "arm": arm, "omega2": w2, "quad": q,
                                       "dim": dim, "ratio": q / dim})
                    sc = score_check(cov, e, dirs, Amat)
                    score_frames.append(score_table(sc, {"replicate": rep, "arm": arm,
                                                         "omega2": w2}))
        logger.info("replicate %d done (%.0fs)", rep, time.perf_counter() - t_start)

    direct = pd.DataFrame(direct_rec)
    scores = pd.concat(score_frames, ignore_index=True)
    sb = pd.concat(bgroups, ignore_index=True)
    write_text(out / "sbg_direct.csv", direct.to_csv(index=False))
    write_text(out / "sbg_scores.csv", scores.to_csv(index=False))
    write_text(out / "sbg_B_groups.csv", sb.to_csv(index=False))
    pooled = scores[scores["table"] == "(all)"].groupby(
        ["arm", "omega2", "family", "level"])[["mean_ratio", "median_ratio", "mean_z"]].mean(
        ).reset_index()
    summary["partition_max_gap"] = float(max(partition))
    summary["sbg_B"] = sb.groupby(["arm", "omega2"]).agg(
        groups=("table", "size"), converged=("converged", "sum"),
        subtotals=("subtotals", "sum"), max_rel_grad=("max_rel_grad", "max")
    ).reset_index().to_dict(orient="records")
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
                    by_table[col].unstack("arm").round(2).to_string())
    logger.info("%s subtotals: %s", SEX_TABLE, sub_check)
    print("done;", out)


if __name__ == "__main__":
    main()
