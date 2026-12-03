"""Step 6's third covariance check (``PLAN_latent_step6.md`` version 8, §16):
the default set's leaves observed (never the core tables' tract rows), with
B's table covariance matched to each table's totals and, as a variant, to
its tract cells; composition only for tables whose total another carries.
No fitting.

    python experiments/latent/step6_totals_check.py --config experiments/embed/stage1_v2.json \\
        --inputs $PMEDM_VB_RUNS/latent/step6/inputs --puma 4701502 \\
        --all-problem $PMEDM_VB_RUNS/latent/step6/sigma_check/4701502/problem_all \\
        --out $PMEDM_VB_RUNS/latent/step6/totals_check

Reads ``step6_inputs.py``'s ``<inputs>/<puma>/`` (the default set's
``problem/``, ``records.npz``, ``pmedm_map.npz``) and the `all` set's problem
(``--all-problem``, as ``step6_sigma_check.py`` kept it; built and kept under
``<out>/<puma>/problem_all`` when absent). Runs offline
(``PMEDM_VB_OFFLINE=1`` unless set).

**Totals.** Each table's total is the `all` set's row of its tree's root, at
its own variance. A table whose default leaves do not sum to that total (in
the real estimates, by more than 0.5 in some area) gets no total target.

**Arms** (each with and without ``ω²``), all over the default set's leaves:
``default_noT_l1`` (``diag v``), ``noT_Btotal`` (B with each block group's
and tract's table total), ``noT_Btract`` (also each core tract cell at its
published variance), and ``_dedup`` of both (B03002 and B19001 composition
only).

Writes under ``<out>/<puma>/``:

* ``real_partition.csv``: per level and table, the largest gap between the
  default leaves' sum and the published total (real and SBG);
* ``variance_ratios.csv``: per source (real, SBG), kind (``tract cell``: a
  core tract cell's variance over its block groups' summed; ``total``: a
  table total's over its default leaves' summed), level, table and whether
  the estimate is zero: count, median, 10th and 90th percentiles;
* ``real_Btotal_groups.csv``: B with totals (and with tract cells) on the
  published variances, per group: convergence and signs;
* ``sbg_direct.csv``, ``sbg_scores.csv`` (families: leaf, total, shared
  total), ``sbg_B_groups.csv``;
* ``sbg_tract_totals.csv``: per replicate, arm (``ω² = 0``), tract and
  table, the stated tract-total variance against the total's own;
* ``summary.json``.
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
from step6_sigma_check import FLOOR, PRIOR_SD, SEED_TAG, score_summary, stacked

from pmedm_vb.data.cache import OFFLINE_ENV
from pmedm_vb.progress import logger, stage, write_text

DEDUP = ("B03002", "B19001")
SHARED = (("B01001", "B03002"), ("B19001", "B25003"))
PARTITION_TOL = 0.5


def grid(vec: np.ndarray, n_tract_names: int, n_tracts: int, n_bg: int):
    """Stacked rows back to ``(tracts × tract cells, block groups × cells)``."""
    vec = np.asarray(vec)
    cut = n_tract_names * n_tracts
    return vec[:cut].reshape(n_tract_names, n_tracts).T, vec[cut:].reshape(-1, n_bg).T


def roots(tree: dict) -> dict:
    """Per table, the root line's name (a table with more than one, none)."""
    out = {}
    for table, lines in tree.items():
        top = [line.name for line in lines if line.parent is None]
        if len(top) == 1:
            out[table] = top[0]
    return out


def leaf_sums(rs, values: np.ndarray) -> dict:
    """``(level, area, table) -> Σ`` of the default leaves' ``values``: per
    block group (core tables), per tract (core tables' block-group leaves,
    tract-only tables' tract leaves)."""
    frame = pd.DataFrame({"level": rs.x_level, "area": rs.x_area, "table": rs.x_table,
                          "tract": rs.row_tract[rs.leaf_rows],
                          "value": np.asarray(values)[rs.leaf_rows]})
    out = {}
    bg = frame[frame["level"] == "block group"]
    for (a, t), s in bg.groupby(["area", "table"])["value"].sum().items():
        out[("block group", int(a), t)] = float(s)
    for (a, t), s in frame.groupby(["tract", "table"])["value"].sum().items():
        out[("tract", int(a), t)] = float(s)
    return out


def totals_of(rs, names_all: tuple, root: dict, Y_all: np.ndarray, v_all: np.ndarray,
              n_tracts: int, n_bg: int) -> tuple[dict, dict]:
    """``(level, area, table) ->`` the published total's estimate and its own
    variance, for every table of the default set with a root in the `all`
    set."""
    tract_names, bg_names = names_all
    YT, YB = grid(Y_all, len(tract_names), n_tracts, n_bg)
    VT, VB = grid(v_all, len(tract_names), n_tracts, n_bg)
    tables = set(rs.x_table.tolist())
    est, var = {}, {}
    for table in tables:
        if table not in root:
            continue
        name = f"{table}.{root[table]}"
        if name in bg_names:
            k = bg_names.index(name)
            for b in range(n_bg):
                est[("block group", b, table)], var[("block group", b, table)] = YB[b, k], VB[b, k]
        if name in tract_names:
            k = tract_names.index(name)
            for t in range(n_tracts):
                est[("tract", t, table)], var[("tract", t, table)] = YT[t, k], VT[t, k]
    return est, var


def partition_gaps(source: str, sums: dict, est: dict) -> pd.DataFrame:
    rec = [(source, k[0], k[2], abs(sums[k] - est[k])) for k in est if k in sums]
    frame = pd.DataFrame(rec, columns=["source", "level", "table", "gap"])
    return frame.groupby(["source", "level", "table"]).agg(
        areas=("gap", "size"), max_gap=("gap", "max"),
        areas_gap_over_tol=("gap", lambda x: int((x > PARTITION_TOL).sum()))).reset_index()


def ratio_rows(source: str, rs, Y: np.ndarray, v: np.ndarray, est: dict, var: dict,
               core_tract: np.ndarray) -> pd.DataFrame:
    """Each core tract cell's variance over its block groups' summed; each
    table total's over its default leaves' summed."""
    rec = []
    for r in np.flatnonzero(core_tract):
        leaves = rs.leaf_rows[rs.K[r].indices]
        rec.append((source, "tract cell", "tract", rs.row_table[r], bool(Y[r] == 0),
                    v[r] / v[leaves].sum()))
    vs = leaf_sums(rs, v)
    for k, vt in var.items():
        if k in vs:
            rec.append((source, "total", k[0], k[2], bool(est[k] == 0), vt / vs[k]))
    return pd.DataFrame(rec, columns=["source", "kind", "level", "table", "zero", "ratio"])


def ratio_summary(frame: pd.DataFrame) -> pd.DataFrame:
    g = frame.groupby(["source", "kind", "level", "table", "zero"])["ratio"]
    return g.agg(rows="size", median="median", p10=lambda x: float(np.quantile(x, 0.1)),
                 p90=lambda x: float(np.quantile(x, 0.9))).reset_index()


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
    bg_tables = {n.split(".", 1)[0] for n in pdef.bg_constraints}
    core_tract = (rs.row_level == "tract") & np.isin(rs.row_table, list(bg_tables)) \
        & ~rs.is_leaf & ~rs.dropped
    summary: dict = {"puma": str(args.puma), "omega2": omega2, "rows": int(rs.n_rows),
                     "leaves": int(rs.n_x), "groups": len(rs.groups),
                     "core_tract_rows": int(core_tract.sum()),
                     "tables_without_root": sorted(set(rs.x_table.tolist()) - set(root))}

    # ---- the real data -------------------------------------------------------
    Y_real, v_real = pdef.targets(), pdef.floored_variances(FLOOR)
    est_real, var_real = totals_of(rs, names_all, root, pall.targets(),
                                   pall.floored_variances(FLOOR), nT, B)
    gaps = [partition_gaps("real", leaf_sums(rs, Y_real), est_real)]
    bad = sorted(set(gaps[0].loc[gaps[0]["areas_gap_over_tol"] > 0, "table"]))
    summary["tables_not_partitioned"] = bad
    if bad:
        logger.warning("default leaves do not sum to the published total: %s (no total targets)", bad)

    def usable(var: dict) -> dict:
        return {k: x for k, x in var.items() if k[2] not in bad}

    ratios = [ratio_rows("real", rs, Y_real, v_real, est_real, var_real, core_tract)]
    real_groups = []
    with stage("B with totals on the published variances"):
        for tc in (False, True):
            rw = total_precisions(rs, v_real, usable(var_real), tract_cells=tc)
            tb = rw.table.copy()
            tb.insert(0, "arm", "noT_Btract" if tc else "noT_Btotal")
            real_groups.append(tb)
    real_groups = pd.concat(real_groups, ignore_index=True)
    write_text(out / "real_Btotal_groups.csv", real_groups.to_csv(index=False))
    summary["real_B"] = real_groups.groupby("arm").agg(
        groups=("table", "size"), converged=("converged", "sum"),
        nu_negative=("nu_negative", "sum"), mu_nonpositive=("mu_nonpositive", "sum"),
        max_rel_grad=("max_rel_grad", "max")).reset_index().to_dict(orient="records")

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
    group_leaves = [np.flatnonzero(rs.x_group == g) for g in range(len(rs.groups))]
    direct_rec, score_frames, bgroups, tract_rec = [], [], [], []
    for rep in range(args.replicates):
        rng = np.random.default_rng([args.seed, SEED_TAG, rep])
        with stage(f"SBG replicate {rep}"):
            truth = draw_truth_allocation(W, N_int, rng)
            survey = draw_survey(truth, X_B, X_T, Xcal, bg_tract, nT, rng)
            true_B, true_T = truth.tables(X_B, X_T, bg_tract, nT)
        Y = stacked(survey.Y_T[:, :jT], survey.Y_B[:, :jB])
        e = Y - stacked(true_T[:, :jT], true_B[:, :jB])
        v = stacked(survey.var_T[:, :jT], survey.var_B[:, :jB])
        Y_all = stacked(survey.Y_T[:, jT:], survey.Y_B[:, jB:])
        v_all = stacked(survey.var_T[:, jT:], survey.var_B[:, jB:])
        est, var = totals_of(rs, names_all, root, Y_all, v_all, nT, B)
        gaps.append(partition_gaps(f"SBG {rep}", leaf_sums(rs, Y), est))
        ratios.append(ratio_rows("SBG", rs, Y, v, est, var, core_tract))
        totals = usable(var)
        for w2 in (0.0, omega2):
            arms = {"default_noT_l1": (TractCovariance.diagonal(
                np.where(rs.is_leaf, v + w2, np.inf), rs.row_tract, nT), None)}
            for tc in (False, True):
                for dedup in (False, True):
                    name = ("noT_Btract" if tc else "noT_Btotal") + ("_dedup" if dedup else "")
                    rw = total_precisions(rs, v, totals, tract_cells=tc,
                                          composition=DEDUP if dedup else (), omega2=w2)
                    tb = rw.table.copy()
                    for k, x in (("omega2", w2), ("arm", name), ("replicate", rep)):
                        tb.insert(0, k, x)
                    bgroups.append(tb)
                    arms[name] = (TractCovariance.precision(rs, rw.precision_x, nT, rw.rank), rw)
            for arm, (cov, rw) in arms.items():
                q, dim = direct_check(cov, e)
                direct_rec.append({"replicate": rep, "arm": arm, "omega2": w2, "quad": q,
                                   "dim": dim, "ratio": q / dim})
                sc = score_check(cov, e, dirs, Amat)
                score_frames.append(score_summary(sc, {"replicate": rep, "arm": arm, "omega2": w2}))
                if w2 != 0.0:
                    continue
                for g, (tract, table) in enumerate(rs.groups):
                    own = var.get(("tract", int(tract), table))
                    if own is None:
                        continue
                    stated = (float(v[rs.leaf_rows[group_leaves[g]]].sum()) if rw is None
                              else float(rw.table["stated_tract_total"].iloc[g]))
                    tract_rec.append({"replicate": rep, "arm": arm, "tract": tract,
                                      "table": table, "stated": stated, "own": own,
                                      "ratio": stated / own})
        logger.info("replicate %d done (%.0fs)", rep, time.perf_counter() - t_start)

    direct = pd.DataFrame(direct_rec)
    scores = pd.concat(score_frames, ignore_index=True)
    tract_tot = pd.DataFrame(tract_rec)
    write_text(out / "real_partition.csv", pd.concat(gaps).to_csv(index=False))
    write_text(out / "variance_ratios.csv",
               ratio_summary(pd.concat(ratios, ignore_index=True)).to_csv(index=False))
    write_text(out / "sbg_direct.csv", direct.to_csv(index=False))
    write_text(out / "sbg_scores.csv", scores.to_csv(index=False))
    write_text(out / "sbg_B_groups.csv", pd.concat(bgroups).to_csv(index=False))
    write_text(out / "sbg_tract_totals.csv", tract_tot.to_csv(index=False))
    pooled = scores[scores["table"] == "(all)"].groupby(
        ["arm", "omega2", "family", "level"])[["mean_ratio", "median_ratio"]].mean().reset_index()
    sb = pd.concat(bgroups)
    summary["sbg_B"] = sb.groupby(["arm", "omega2"]).agg(
        groups=("table", "size"), converged=("converged", "sum"),
        nu_negative=("nu_negative", "sum"), max_rel_grad=("max_rel_grad", "max")
    ).reset_index().to_dict(orient="records")
    summary["sbg_direct"] = direct.groupby(["arm", "omega2"])["ratio"].mean().reset_index(
        ).to_dict(orient="records")
    summary["sbg_scores_pooled"] = pooled.to_dict(orient="records")
    summary["seconds"] = time.perf_counter() - t_start
    write_text(out / "summary.json", json.dumps(summary, indent=1, default=str))
    pd.set_option("display.width", 220)
    logger.info("direct check (mean over replicates):\n%s",
                direct.groupby(["arm", "omega2"])["ratio"].mean().unstack().to_string())
    for col in ("mean_ratio", "median_ratio"):
        logger.info("score ratios, %s over replicates (pooled tables):\n%s", col,
                    pooled.pivot_table(index=["arm", "omega2"], columns=["family", "level"],
                                       values=col).round(2).to_string())
    logger.info("stated tract-total variance over the total's own (median, ω² = 0):\n%s",
                tract_tot.groupby(["table", "arm"])["ratio"].median().unstack().round(2).to_string())
    print("done;", out)


if __name__ == "__main__":
    main()
