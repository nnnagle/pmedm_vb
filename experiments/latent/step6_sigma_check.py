"""Step 6's covariance check (``PLAN_latent_step6.md`` versions 5–6, §§13–14):
`λ = 1`, the tract-tapered replicate covariance (A) and the
maximum-determinant reweighting of the `all` set (B) against SBG's survey
error; the real tables' additivity, replicate deviations and B's
reweighting. No fitting.

    python experiments/latent/step6_sigma_check.py --config experiments/embed/stage1_v2.json \\
        --inputs $PMEDM_VB_RUNS/latent/step6/inputs --puma 4701502 \\
        --out $PMEDM_VB_RUNS/latent/step6/sigma_check

Reads ``step6_inputs.py``'s ``<inputs>/<puma>/``: the default set's
``problem/``, ``records.npz`` and ``pmedm_map.npz`` (today's PMEDM, fitted
with ``N = Σ_b N_b``). Builds the `all` set's problem for the PUMA from the
cached tables (``<out>/<puma>/problem_all/``, kept). Runs offline
(``PMEDM_VB_OFFLINE=1`` unless set).

Writes under ``<out>/<puma>/``:

* ``structure.csv``: per set, level, table and kind (leaf, aggregate,
  dropped and why), the rows;
* ``real_additivity.csv``: per set, level, table and kind of aggregate, the
  largest gap between an aggregate row's estimate (and its replicate
  deviations) and the sum of its leaves';
* ``real_replicates.csv``: per set, level and table, rows without replicate
  spread and their estimates;
* ``real_B_groups.csv``, ``real_B_rows.csv``: B on the published replicates
  (``Σ_0`` from the floored variances and the deviations): per group its
  convergence and the signs of ``μ``, ``ν``; per row its target and
  reweighted variance and, for an aggregate, its variance against its
  leaves' sum;
* ``sbg_direct.csv``: per replicate and arm, ``e'Σ⁻¹e``, its dimension and
  their ratio (B's in the stacked form and over the leaves);
* ``sbg_scores.csv``: per replicate, arm, family (leaf, total), level and
  table, the directions' count, mean and median score ratio;
* ``sbg_B_groups.csv``: B's groups per replicate (the `all` set's and the
  pruned cells');
* ``sbg_z2.csv``: per set (default, all, pruned), level, table, kind (leaf,
  block-group subtotal, tract from block groups, tract subtotal; cell, zero
  cell, subtotal) and whether the estimate is zero, the rows' ``e²/v``:
  count, mean, median, 90th percentile, largest;
* ``real_identities.csv``: lines of different tables with the same estimate
  and the same replicate deviations in an area (the same estimate published
  twice), per pair the areas where they coincide;
* ``real_pruned_B_groups.csv``, ``real_pruned_B_rows.csv``: B on the
  published replicates over the pruned cells;
* ``summary.json``.

**Pruned cells** (§15): each area's leaves partitioned by the roll-up
``"prunedleaves"`` (``assemble/rollup.py``, run on that area's own
estimates: every nonzero leaf, the merged zero cells) with the core tables'
tract rows left out; the aggregates are each area's nonzero subtotals
(:func:`~pmedm_vb.latent.table_covariance.pruned_cells`).

**Arms** (``ω²`` from ``area.py``'s rule; each arm with and without it):
``default_l1`` (``diag v``), ``default_A<α>`` (``diag(v − (1−α)s) +
(1−α)(4/80) LL'`` within each tract), ``default_noT_l1`` (``diag v``, the
core tables' tract rows left out), ``all_l1``, ``all_B`` (B's diagonal
form, kept where some ``μ`` or ``ν`` is negative and reported so),
``pruned_l1`` (``diag v`` over the pruned cells), ``pruned_B``.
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

from pmedm_vb.data.cache import OFFLINE_ENV
from pmedm_vb.progress import logger, stage, write_text

ALPHAS = (0.01, 0.1, 0.25, 0.5, 1.0)
FLOOR = "zero"
PRIOR_SD = 3.0
SEED_TAG = 613


def stacked(Y_T: np.ndarray, Y_B: np.ndarray) -> np.ndarray:
    """``[vec(Y_T); vec(Y_B)]``, cell-major, area fastest."""
    return np.concatenate([np.asarray(Y_T).ravel(order="F"), np.asarray(Y_B).ravel(order="F")])


def stacked_deviations(dev_T: np.ndarray, dev_B: np.ndarray) -> np.ndarray:
    """``(n_rows, R)`` from ``(areas, cells, R)`` arrays."""
    R = dev_T.shape[2]
    return np.concatenate([dev_T.transpose(1, 0, 2).reshape(-1, R),
                           dev_B.transpose(1, 0, 2).reshape(-1, R)])


def structure_table(name: str, rs) -> pd.DataFrame:
    kind = np.where(rs.dropped, "dropped: " + rs.drop_reason.astype(str),
                    np.where(rs.is_leaf, "leaf", "aggregate"))
    frame = pd.DataFrame({"set": name, "level": rs.row_level, "table": rs.row_table,
                          "kind": kind})
    return frame.groupby(["set", "level", "table", "kind"]).size().rename("rows").reset_index()


def additivity(name: str, rs, Y: np.ndarray, L: np.ndarray | None) -> pd.DataFrame:
    """Each aggregate row's estimate and deviations against its leaves' sum."""
    agg = rs.aggregate_rows()
    Yx = Y[rs.leaf_rows]
    gap = np.abs(Y[agg] - rs.K[agg] @ Yx)
    out = pd.DataFrame({"set": name, "level": rs.row_level[agg], "table": rs.row_table[agg],
                        "kind": np.where(rs.row_level[agg] == "tract", "tract", "subtotal"),
                        "estimate": Y[agg], "gap": gap})
    is_cross = np.array([np.unique(rs.row_level[rs.leaf_rows[rs.K[r].indices]]).tolist()
                         != ["tract"] for r in agg]) & (rs.row_level[agg] == "tract")
    out.loc[is_cross, "kind"] = "tract from block groups"
    out.loc[(rs.row_level[agg] == "tract") & ~is_cross, "kind"] = "tract subtotal"
    if L is not None:
        out["dev_gap"] = np.abs(L[agg] - rs.K[agg] @ L[rs.leaf_rows]).max(axis=1)
        out["dev_scale"] = np.abs(L[agg]).max(axis=1)
    g = out.groupby(["set", "level", "table", "kind"])
    res = g.agg(rows=("gap", "size"), max_gap=("gap", "max"),
                rows_gap_over_0_5=("gap", lambda x: int((x > 0.5).sum())),
                max_estimate=("estimate", "max"))
    if L is not None:
        res = res.join(g.agg(max_dev_gap=("dev_gap", "max"), max_dev_scale=("dev_scale", "max")))
    return res.reset_index()


def replicate_table(name: str, rs, Y: np.ndarray, L: np.ndarray | None) -> pd.DataFrame:
    if L is None:
        return pd.DataFrame([{"set": name, "replicates": False}])
    flat = np.abs(L).max(axis=1) == 0
    frame = pd.DataFrame({"set": name, "level": rs.row_level, "table": rs.row_table,
                          "no_spread": flat, "no_spread_nonzero": flat & (Y != 0)})
    return frame.groupby(["set", "level", "table"]).agg(
        rows=("no_spread", "size"), no_spread=("no_spread", "sum"),
        no_spread_nonzero_estimate=("no_spread_nonzero", "sum")).reset_index()


def reweighting_rows(rw, rs, v: np.ndarray) -> pd.DataFrame:
    rows = rw.rows.copy()
    rows["target_over_published"] = rows["target"] / v[rows["row"]]
    leaves_sum = np.array([v[rs.leaf_rows[rs.K[r].indices]].sum() if k == "aggregate" else np.nan
                           for r, k in zip(rows["row"], rows["kind"])])
    rows["aggregate_over_leaves_sum"] = rows["target"] / leaves_sum
    rows["reweighted_over_target"] = rows["reweighted"] / rows["target"]
    rows["kind2"] = rows["kind"]
    agg = rows["kind"] == "aggregate"
    rows.loc[agg & (rows["level"] == "tract"), "kind2"] = "tract aggregate"
    rows.loc[agg & (rows["level"] == "block group"), "kind2"] = "block-group subtotal"

    def q(x, p):
        x = x[np.isfinite(x)]
        return float(np.quantile(x, p)) if x.size else np.nan

    return rows.groupby(["level", "table", "kind2"]).agg(
        rows=("row", "size"), negative_weight=("weight", lambda x: int((x < 0).sum())),
        reweighted_over_target_median=("reweighted_over_target", lambda x: q(x, 0.5)),
        reweighted_over_target_p10=("reweighted_over_target", lambda x: q(x, 0.1)),
        reweighted_over_target_p90=("reweighted_over_target", lambda x: q(x, 0.9)),
        aggregate_over_leaves_sum_median=("aggregate_over_leaves_sum", lambda x: q(x, 0.5)),
        target_over_published_median=("target_over_published", lambda x: q(x, 0.5)),
    ).reset_index()


def row_kinds(rs) -> np.ndarray:
    """Leaf, block-group subtotal, tract from block groups, tract subtotal or
    dropped, per row (a pruned layout: cell, zero cell, subtotal)."""
    if set(np.unique(rs.row_cell)) <= {"cell", "zero cell", "subtotal"}:
        return rs.row_cell.astype(str)
    kind = np.full(rs.n_rows, "leaf", dtype=object)
    for r in rs.aggregate_rows():
        leaves = rs.leaf_rows[rs.K[r].indices]
        if rs.row_level[r] == "block group":
            kind[r] = "block-group subtotal"
        elif np.any(rs.row_level[leaves] == "block group"):
            kind[r] = "tract from block groups"
        else:
            kind[r] = "tract subtotal"
    kind[rs.dropped] = "dropped"
    return kind.astype(str)


def z2_rows(name: str, rs, Y: np.ndarray, e: np.ndarray, v: np.ndarray, rep: int) -> pd.DataFrame:
    """Each row's ``e²/v`` (the survey error against its variance)."""
    return pd.DataFrame({"replicate": rep, "set": name, "level": rs.row_level,
                         "table": rs.row_table, "kind": row_kinds(rs), "zero": Y == 0,
                         "z2": e * e / v})


def z2_summary(frame: pd.DataFrame) -> pd.DataFrame:
    g = frame.groupby(["set", "level", "table", "kind", "zero"])["z2"]
    out = g.agg(rows="size", mean="mean", median="median",
                p90=lambda x: float(np.quantile(x, 0.9)), max="max").reset_index()
    pooled = frame.groupby(["set", "level", "kind", "zero"])["z2"].agg(
        rows="size", mean="mean", median="median",
        p90=lambda x: float(np.quantile(x, 0.9)), max="max").reset_index()
    pooled["table"] = "(all)"
    return pd.concat([out, pooled], ignore_index=True)


def identities(problem, rs) -> pd.DataFrame:
    """Rows of different tables, at one level and in one area, with the same
    estimate and the same replicate deviations (nonzero): the same estimate
    published twice. Per pair of lines: the areas where they coincide and
    the areas where both have replicate spread."""
    if problem.sigma_l is None:
        return pd.DataFrame()
    Y, L = problem.targets(), problem.sigma_l
    spread = np.abs(L).max(axis=1) > 0
    frame = pd.DataFrame({"row": np.arange(rs.n_rows), "level": rs.row_level,
                          "area": rs.row_area, "table": rs.row_table, "cell": rs.row_cell,
                          "spread": spread})
    keys = [hash((round(float(y), 6), tuple(np.round(l, 6)))) for y, l in zip(Y, L)]
    frame["key"] = keys
    hits = []
    for (level, area), sub in frame[frame["spread"]].groupby(["level", "area"]):
        for _, grp in sub.groupby("key"):
            if grp["table"].nunique() < 2:
                continue
            rows = grp.to_dict("records")
            for i in range(len(rows)):
                for j in range(i + 1, len(rows)):
                    if rows[i]["table"] != rows[j]["table"]:
                        a, b = sorted([rows[i]["cell"], rows[j]["cell"]])
                        hits.append((level, a, b))
    if not hits:
        return pd.DataFrame(columns=["level", "cell_a", "cell_b", "areas_identical",
                                     "areas_both_spread"])
    out = pd.DataFrame(hits, columns=["level", "cell_a", "cell_b"]).value_counts().rename(
        "areas_identical").reset_index()
    both = []
    for level, a, b in out[["level", "cell_a", "cell_b"]].itertuples(index=False):
        fa = frame[(frame["level"] == level) & (frame["cell"] == a)].set_index("area")["spread"]
        fb = frame[(frame["level"] == level) & (frame["cell"] == b)].set_index("area")["spread"]
        both.append(int((fa & fb.reindex(fa.index, fill_value=False)).sum()))
    out["areas_both_spread"] = both
    return out.sort_values(["level", "areas_identical"], ascending=[True, False])


def score_summary(scores: pd.DataFrame, tag: dict) -> pd.DataFrame:
    g = scores.groupby(["family", "level", "table"])
    out = g["ratio"].agg(directions="size", mean_ratio="mean", median_ratio="median").reset_index()
    pooled = scores.groupby(["family", "level"])["ratio"].agg(
        directions="size", mean_ratio="mean", median_ratio="median").reset_index()
    pooled["table"] = "(all)"
    out = pd.concat([out, pooled], ignore_index=True)
    for k, v in reversed(tag.items()):
        out.insert(0, k, v)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--inputs", required=True, type=Path, help="step6_inputs.py's --out")
    parser.add_argument("--puma", default="4701502")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args()
    os.environ.setdefault(OFFLINE_ENV, "1")
    from types import SimpleNamespace

    from pmedm_vb.assemble.allcells import constraint_tables, line_trees, trees
    from pmedm_vb.assemble.build import build_puma
    from pmedm_vb.assemble.collapse import _Partitioner
    from pmedm_vb.assemble.inputs import PMEDMInputs
    from pmedm_vb.assemble.prior import prior_variance
    from pmedm_vb.assemble.rollup import RollupSpec
    from pmedm_vb.embed.config import load_config
    from pmedm_vb.latent.area import block_group_units
    from pmedm_vb.latent.block_groups import draw_survey, draw_truth_allocation
    from pmedm_vb.latent.table_covariance import (
        TractCovariance,
        direct_check,
        direct_check_leaves,
        direction_matrix,
        directions,
        pruned_cells,
        reweight,
        row_structure,
        score_check,
    )

    t_start = time.perf_counter()
    config = load_config(args.config)
    area = config.area
    src = args.inputs / str(args.puma)
    out = args.out / str(args.puma)
    out.mkdir(parents=True, exist_ok=True)
    pdef = PMEDMInputs.load(src / "problem")
    all_dir = out / "problem_all"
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
    nT = pdef.A_T.shape[0]
    omega2 = float(prior_variance(PRIOR_SD, pdef.n, pdef.N))
    with stage("row structures"):
        rs = {"default": row_structure(list(pdef.tract_constraints), list(pdef.bg_constraints),
                                       bg_tract, nT),
              "all": row_structure(list(pall.tract_constraints), list(pall.bg_constraints),
                                   bg_tract, nT, trees(area))}
    problems = {"default": pdef, "all": pall}
    write_text(out / "structure.csv", pd.concat(
        [structure_table(k, r) for k, r in rs.items()]).to_csv(index=False))

    # ---- the real data -------------------------------------------------------
    summary: dict = {"puma": str(args.puma), "omega2": omega2, "N_pums": float(pdef.N),
                     "rows": {k: int(r.n_rows) for k, r in rs.items()},
                     "leaves": {k: int(r.n_x) for k, r in rs.items()},
                     "aggregates": {k: int(r.aggregate_rows().size) for k, r in rs.items()},
                     "dropped": {k: pd.Series(r.drop_reason[r.dropped]).value_counts().to_dict()
                                 for k, r in rs.items()}}
    add, reps = [], []
    for k, p in problems.items():
        Y = p.targets()
        add.append(additivity(k, rs[k], Y, p.sigma_l))
        reps.append(replicate_table(k, rs[k], Y, p.sigma_l))
    write_text(out / "real_additivity.csv", pd.concat(add).to_csv(index=False))
    write_text(out / "real_replicates.csv", pd.concat(reps).to_csv(index=False))
    if pall.sigma_l is not None:
        with stage("B on the published replicates"):
            v_all = pall.floored_variances(FLOOR)
            rw_real = reweight(rs["all"], v_all, pall.sigma_l)
        write_text(out / "real_B_groups.csv", rw_real.table.to_csv(index=False))
        write_text(out / "real_B_rows.csv",
                   reweighting_rows(rw_real, rs["all"], v_all).to_csv(index=False))
        summary["real_B"] = {"groups": len(rw_real.table),
                             "converged": int(rw_real.table["converged"].sum()),
                             "mu_nonpositive": int(rw_real.table["mu_nonpositive"].sum()),
                             "nu_negative": int(rw_real.table["nu_negative"].sum()),
                             "representable": rw_real.representable}
    else:
        summary["real_B"] = "the all set's problem carries no replicate deviations"
    partition = _Partitioner(SimpleNamespace(trees=line_trees(area)),
                             RollupSpec.parse("prunedleaves"))
    names_all = (list(pall.tract_constraints), list(pall.bg_constraints))
    with stage("identities between tables"):
        ident = identities(pall, rs["all"])
    write_text(out / "real_identities.csv", ident.to_csv(index=False))
    summary["real_identities"] = len(ident)
    if pall.sigma_l is not None:
        with stage("B on the published replicates, pruned cells"):
            rs_pr, _, v_pr, L_pr = pruned_cells(rs["all"], pall.targets(), v_all, pall.sigma_l,
                                                *names_all, nT, partition)
            rw_pr = reweight(rs_pr, v_pr, L_pr)
        write_text(out / "real_pruned_B_groups.csv", rw_pr.table.to_csv(index=False))
        write_text(out / "real_pruned_B_rows.csv",
                   reweighting_rows(rw_pr, rs_pr, v_pr).to_csv(index=False))
        summary["real_pruned"] = {
            "cells": int(rs_pr.n_x), "zero_cells": int((rs_pr.row_cell == "zero cell").sum()),
            "aggregates": int(rs_pr.aggregate_rows().size), "groups": len(rw_pr.table),
            "converged": int(rw_pr.table["converged"].sum()),
            "mu_nonpositive": int(rw_pr.table["mu_nonpositive"].sum()),
            "nu_negative": int(rw_pr.table["nu_negative"].sum()),
            "representable": rw_pr.representable}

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
    summary["N_b_sum"] = float(N_b.sum())
    with np.load(src / "records.npz") as rec:
        Xcal = rec["Xcal"]
    keep_bg = N_int > 0
    split = {"default": (pdef.X_T.shape[1], pdef.X_B.shape[1]),
             "all": (pall.X_T.shape[1], pall.X_B.shape[1])}
    X_T = sp.hstack([pdef.X_T, pall.X_T]).tocsr()
    X_B = sp.hstack([pdef.X_B, pall.X_B]).tocsr()
    dirs = {k: directions(r, keep_bg) for k, r in rs.items()}
    Amat = {k: direction_matrix(r, dirs[k]) for k, r in rs.items()}
    direct_rec, score_frames, bgroups, z2_frames = [], [], [], []
    bg_tables = {n.split(".", 1)[0] for n in pdef.bg_constraints}
    core_tract = (rs["default"].row_level == "tract") & np.isin(rs["default"].row_table,
                                                                 list(bg_tables))
    for rep in range(args.replicates):
        rng = np.random.default_rng([args.seed, SEED_TAG, rep])
        with stage(f"SBG replicate {rep}"):
            truth = draw_truth_allocation(W, N_int, rng)
            survey = draw_survey(truth, X_B, X_T, Xcal, bg_tract, nT, rng, deviations=True)
            true_B, true_T = truth.tables(X_B, X_T, bg_tract, nT)
        offsets = {"default": (0, 0), "all": (split["default"][0], split["default"][1])}
        for name in ("default", "all"):
            jT, jB = split[name]
            oT, oB = offsets[name]
            cT, cB = slice(oT, oT + jT), slice(oB, oB + jB)
            Y = stacked(survey.Y_T[:, cT], survey.Y_B[:, cB])
            e = Y - stacked(true_T[:, cT], true_B[:, cB])
            v = stacked(survey.var_T[:, cT], survey.var_B[:, cB])
            L = stacked_deviations(survey.dev_T[:, cT], survey.dev_B[:, cB])
            r = rs[name]
            z2_frames.append(z2_rows(name, r, Y, e, v, rep))
            layouts = {name: (r, e, dirs[name], Amat[name])}
            if name == "all":
                rs_p, M, v_p, L_p = pruned_cells(r, Y, v, L, *names_all, nT, partition)
                e_p = M @ e
                d_p = directions(rs_p, keep_bg)
                layouts["pruned"] = (rs_p, e_p, d_p, direction_matrix(rs_p, d_p))
                z2_frames.append(z2_rows("pruned", rs_p, M @ Y, e_p, v_p, rep))
            for w2 in (0.0, omega2):
                arms = {f"{name}_l1": TractCovariance.diagonal(v + w2, r.row_tract, nT)}
                parms = {}
                if name == "default":
                    arms["default_noT_l1"] = TractCovariance.diagonal(
                        np.where(core_tract, np.inf, v + w2), r.row_tract, nT)
                    for a in ALPHAS:
                        arms[f"default_A{a:g}"] = TractCovariance.tapered(
                            v, L, a, r.row_tract, nT, omega2=w2)
                else:
                    rw = reweight(r, v, L, omega2=w2)
                    tb = rw.table.copy()
                    tb.insert(0, "omega2", w2)
                    tb.insert(0, "replicate", rep)
                    bgroups.append(tb)
                    d = np.where(r.dropped, np.inf, rw.d)
                    arms["all_B"] = TractCovariance.diagonal(d, r.row_tract, nT,
                                                             allow_negative=True)
                    q, dim = direct_check_leaves(rw, e[r.leaf_rows])
                    direct_rec.append({"replicate": rep, "arm": "all_B_leaves", "omega2": w2,
                                       "quad": q, "dim": dim, "ratio": q / dim,
                                       "representable": rw.representable})
                    parms["pruned_l1"] = TractCovariance.diagonal(
                        np.where(rs_p.is_leaf, v_p + w2, np.inf), rs_p.row_tract, nT)
                    rw_p = reweight(rs_p, v_p, L_p, omega2=w2)
                    tb = rw_p.table.copy()
                    tb.insert(0, "layout", "pruned")
                    tb.insert(0, "omega2", w2)
                    tb.insert(0, "replicate", rep)
                    bgroups.append(tb)
                    parms["pruned_B"] = TractCovariance.diagonal(rw_p.d, rs_p.row_tract, nT,
                                                                 allow_negative=True)
                    direct_rec.append({"replicate": rep, "arm": "pruned_B_info", "omega2": w2,
                                       "quad": np.nan, "dim": rs_p.n_x, "ratio": np.nan,
                                       "representable": rw_p.representable})
                for layout, group in ((name, arms), ("pruned", parms)):
                    if not group:
                        continue
                    lr, le, ld, lA = layouts[layout]
                    for arm, cov in group.items():
                        q, dim = direct_check(cov, le)
                        if arm.endswith("_B"):
                            dim = lr.n_x
                        direct_rec.append({"replicate": rep, "arm": arm, "omega2": w2,
                                           "quad": q, "dim": dim, "ratio": q / dim})
                        sc = score_check(cov, le, ld, lA)
                        score_frames.append(score_summary(
                            sc, {"replicate": rep, "arm": arm, "omega2": w2}))
        logger.info("replicate %d done (%.0fs)", rep, time.perf_counter() - t_start)
    direct = pd.DataFrame(direct_rec)
    scores = pd.concat(score_frames, ignore_index=True)
    write_text(out / "sbg_direct.csv", direct.to_csv(index=False))
    write_text(out / "sbg_scores.csv", scores.to_csv(index=False))
    write_text(out / "sbg_B_groups.csv", pd.concat(bgroups).to_csv(index=False))
    write_text(out / "sbg_z2.csv", z2_summary(pd.concat(z2_frames)).to_csv(index=False))
    pooled = scores[scores["table"] == "(all)"].groupby(
        ["arm", "omega2", "family", "level"])[["mean_ratio", "median_ratio"]].mean().reset_index()
    summary["sbg_direct"] = direct.groupby(["arm", "omega2"])["ratio"].mean().reset_index(
        ).to_dict(orient="records")
    summary["sbg_scores_pooled"] = pooled.to_dict(orient="records")
    summary["seconds"] = time.perf_counter() - t_start
    write_text(out / "summary.json", json.dumps(summary, indent=1, default=str))
    pd.set_option("display.width", 200)
    logger.info("direct check (mean over replicates):\n%s",
                direct.groupby(["arm", "omega2"])["ratio"].mean().unstack().to_string())
    logger.info("score ratios, mean over replicates (pooled tables):\n%s",
                pooled.pivot_table(index=["arm", "omega2"], columns=["family", "level"],
                                   values="mean_ratio").to_string())
    print("done;", out)


if __name__ == "__main__":
    main()
