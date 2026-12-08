"""Step 6's stage 2 at block-group scale (``PLAN_latent_step6.md`` version 18,
§24–25): the cut form with ``Σ`` dense per tract from B at the fitted mean.

    python experiments/latent/step6_stage2.py --config experiments/embed/stage1_v2.json \\
        --run $PMEDM_VB_RUNS/embed/stage1_v2/d16_g0.5_r0.01 \\
        --step1 $PMEDM_VB_RUNS/latent/step1_sigma --step3b $PMEDM_VB_RUNS/latent/step3b \\
        --inputs $PMEDM_VB_RUNS/latent/step6/inputs --puma 4701502 \\
        --all-problem $PMEDM_VB_RUNS/latent/step6/sigma_check/4701502/problem_all \\
        --out $PMEDM_VB_RUNS/latent/step6/stage2 --phase select --workers 12

**Units** ``<out>/<puma>/<phase>/<source>/c<c>/t<m>/<arm>/``: ``source`` is
``real``, ``sbg<k>`` (SBG replicate ``k``: the truth from today's PMEDM's
allocation, the survey of §22, seeds ``(seed, TAG, k)``; kept for the record)
or ``sbgm-c<c>-t<m>-<k>`` (SBG-M, §25 item 2: the truth drawn from the model
at ``c`` and ``τ = m τ_ref``,
:func:`~pmedm_vb.latent.heldout_split.draw_truth_model`, the same survey;
``--sources sbgm --true-c --true-tau``); ``arm`` is
``realized`` (option 1's alternation), ``ceiling`` (SBG only: ``Σ`` at the
truth, no alternation; §24 item 7), or ``oracle`` / ``oracle-block`` (SBG-M,
§28 item 1: as ``ceiling`` with the leaves' covariance from
``step6_oracle_sigma.py``'s redraws, ``--oracle``, across tables or within
them; :func:`~pmedm_vb.latent.oracle_sigma.oracle_blocks`); the final
phase's arms are ``--arms``. A unit is skipped only if its
``done.json`` records the same provenance as this run: the last commit that
touched ``src/`` or ``experiments/latent/``, no uncommitted changes there, and
the same inputs and settings (:func:`provenance`); otherwise it is rerun.

* ``--phase select``: every ``(c, τ)`` of the grid for ``--sources``
  (``real``; ``--select-replicates`` replicates of each simulation),
  ``realized`` only, ``--select-draws`` draws.
* ``--phase choose``: ``choice.json``, per source kind (a simulation summed
  over its replicates) the pair with the largest B1 score (§25: each B1
  table's log density averaged over its cells and areas, summed over
  tables), with each table's and relation group's own choice, the raw sum's,
  and the edges (``extend_*``: the next grid value, doubling); kinds already
  there with this provenance are kept.
* ``--phase final``: each kind's chosen pair, the real data and
  ``--replicates`` replicates of each simulation (both arms), ``--draws``
  draws. ``--final-c`` and ``--final-tau`` set the real data's pair instead
  of ``choice.json`` (the user's choice, §26; ``done.json``'s ``pair_from``
  records which); with ``--sources real`` alone, ``choice.json`` is then not
  read. ``--final-at-truth`` runs SBG-M's kinds at their true pairs (§27).
  The final phase also writes (§27 item 2) ``map.npz``'s ``U_sd`` (``U``'s
  Laplace sd), ``targets`` and ``households`` (the last round's), for SBG-M
  ``U_true`` and ``z_U`` (``done.json``: ``z_U_sd``, ``z_U_over_196``,
  ``z_U_mean``), and ``scores.csv.gz``'s ``var_cond``, ``var_U`` and
  ``var_totals`` (:func:`variance_parts`; a second set of draws with the
  totals at the module's mean).

**A unit** (§24): the variance functions fitted once to the source's pairs
(:func:`~pmedm_vb.latent.stage2_sigma.variance_model`); from ``m̂⁰ = Y``
and the published household totals, per round: ``Σ`` per tract
(:func:`~pmedm_vb.latent.stage2_sigma.sigma_blocks`, ``ω²`` on the targets,
totals clipped, B03002/B19001/B25003 composition only), the totals module
(:func:`~pmedm_vb.latent.stage2_sigma.totals_covariance`, then
:func:`~pmedm_vb.latent.free_shares.cut_totals` on ``Σ_b N_b = N_A``), ``U``'s
MAP given the module's mean (warm from the previous round); then ``m̂`` and
the household totals at the fit; the next round's targets and household
totals the damped mix ``α·new + (1 − α)·old`` (``α`` = ``--damping``,
§26); ``U``'s MAP by ``gn`` alone, warm after round 0, ``m10`` only if
``gn`` stops short (``--map-optimizers``, :func:`map_fit`; each optimizer's
objective, iterations, seconds and convergence in ``trace.csv``); until every variance target moves by less than ``--tol`` from the
round's targets to those at its fit, or after ``--rounds``. Then the realized MAP and the cut
posterior's draws, a tract's block groups drawn jointly.

**Functionals** (over the atoms): the default set's cells (``fitted``) and
the held-out tables' (``B1`` and ``B2`` of §25's split,
:data:`~pmedm_vb.latent.heldout_split.SPLIT`: the default held-out tables and
step 1's added ones, ``step6_added_inputs.py``), each at block-group level
where published there and at tract
level for tract-only cells; ``rare`` and ``joint`` (step 4c's) and the
units total, at block-group level. Tract values are sums of the joint
draws.

**Writes** per unit: ``trace.csv`` (per round: the fit; the targets'
relative changes: the largest, 50/90/99% quantiles, the count at or over
``--tol``, and the largest's identity), ``B_groups.csv``, ``clips.csv``, ``module.csv`` (the last round),
``scores.csv.gz`` (per level, area and functional: the posterior's
summaries; the published value and standard error where published (the
survey's for SBG); for SBG the truth and :func:`~pmedm_vb.latent.calibration.interval_stats`),
``map.npz`` and ``done.json``. Runs offline (``PMEDM_VB_OFFLINE=1`` unless
set).

Not here (later steps of §4–5): today's PMEDM fitted to each SBG
replicate's tables, and the collection of the scores into step 4c's bands.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from step6_totals_check import roots, totals_of

from pmedm_vb.data.cache import OFFLINE_ENV
from pmedm_vb.progress import logger, record_run, save_npz, stage, write_text

TAU_MULTIPLES = (0.25, 0.5, 1.0, 2.0, 4.0)
C_GRID = (0.125, 0.25, 0.5, 1.0, 2.0)
# the arguments a unit's results depend on (beyond its path and the code)
UNIT_ARGS = ("config", "run", "step1", "step3b", "inputs", "puma", "all_problem", "rounds",
             "tol", "damping", "map_optimizers", "map_gtol", "map_max_iter", "cond_tol", "cond_max_iter", "seed",
             "oracle")
ARMS = ("realized", "ceiling", "oracle", "oracle-block")
ORACLE_ARMS = ("oracle", "oracle-block")
BASIS = "kern30"
PRIOR_SD = 3.0
FLOOR = "zero"
TAG = 624
TAG_M = 625                     # SBG-M (§25 item 2)
_S: dict = {}


def parse_source(source: str) -> tuple:
    """``(kind, k, c_true, tau_multiple_true)``: ``real``; ``sbg<k>``;
    ``sbgm-c<c>-t<m>-<k>`` (SBG-M, §25 item 2), whose kind carries its setting."""
    if source == "real":
        return "real", None, None, None
    m = re.fullmatch(r"sbg(\d+)", source)
    if m:
        return "sbg", int(m.group(1)), None, None
    m = re.fullmatch(r"sbgm-c([\d.]+)-t([\d.]+)-(\d+)", source)
    if m:
        c, t = float(m.group(1)), float(m.group(2))
        return f"sbgm-c{c:g}-t{t:g}", int(m.group(3)), c, t
    raise ValueError(f"unknown source {source!r}")


def source_names(args, n: int) -> list:
    """The simulated sources of ``args.sources`` with ``n`` replicates each."""
    out = []
    if "sbg" in args.sources:
        out += [f"sbg{k}" for k in range(n)]
    if "sbgm" in args.sources:
        if args.true_c is None or args.true_tau is None:
            raise SystemExit("--sources sbgm needs --true-c and --true-tau")
        out += [f"sbgm-c{args.true_c:g}-t{args.true_tau:g}-{k}" for k in range(n)]
    return out


def cell_log_density(samples: np.ndarray, observed: np.ndarray, published_var: np.ndarray
                     ) -> np.ndarray:
    """Per area and cell, ``log N(y; mean, var_post + var_published)``
    (:func:`~pmedm_vb.latent.overdispersed.predictive_log_density`'s terms);
    NaN where ``y`` or its variance is missing or the total variance is not
    positive."""
    mean, var = samples.mean(axis=0), samples.var(axis=0, ddof=1)
    total = var + published_var
    with np.errstate(invalid="ignore", divide="ignore"):
        out = -0.5 * np.log(2 * np.pi * total) - 0.5 * (observed - mean) ** 2 / total
    return np.where(np.isfinite(observed) & np.isfinite(total) & (total > 0), out, np.nan)


def stacked_rows(Y_T: np.ndarray, Y_B: np.ndarray) -> np.ndarray:
    return np.concatenate([np.asarray(Y_T, float).T.ravel(), np.asarray(Y_B, float).T.ravel()])


# --------------------------------------------------------------------------
# Functionals
# --------------------------------------------------------------------------


@dataclass
class FunctionalSet:
    fun: object                     # Functionals (G over the atoms, cls, names)
    level: np.ndarray               # (F,) "block group" or "tract"
    cell: np.ndarray                # (F,) "table.category" (published name) or ""


def build_functional_set(data, contributions) -> FunctionalSet:
    from pmedm_vb.embed.puma_check import RARE
    from pmedm_vb.latent.heldout_split import held_set
    from pmedm_vb.latent.posterior import Functionals

    T = contributions.T.tocsc()
    cell_of = np.array(contributions.cell)
    blocks, cls, fnames, level, cell = [], [], [], [], []

    def add(cols, lv):
        if cols.size == 0:
            return
        blocks.append(T[:, cols])
        for j in cols:
            c = cell_of[j]
            table = c.split(".", 1)[0]
            kind = "fitted" if contributions.kind[j] == "constraint" else (
                held_set(table))
            cls.append(kind)
            fnames.append(f"{lv}:{c}")
            level.append(lv)
            cell.append(c)

    for kind in ("constraint", "heldout"):
        bg = contributions.block("block group", kind)
        add(bg, "block group")
        at_bg = set(cell_of[bg].tolist())
        tr = contributions.block("tract", kind)
        add(np.array([j for j in tr if cell_of[j] not in at_bg], int), "tract")
    for table, category in RARE:
        cats = [c.name for c in data.tables[table].categories]
        blocks.append(sp.csc_matrix(data.counts[table][:, cats.index(category)]))
        cls.append("rare")
        fnames.append(f"block group:{table}:{category}")
        level.append("block group")
        cell.append("")
    joint = [t for t in data.sets.scoring if t in data.two_way]
    for table in joint:
        X = sp.csc_matrix(data.counts[table])
        blocks.append(X)
        # as build_functionals: B17010A-G (stacked by race) has no single
        # table definition, its columns named by position
        spec = data.tables.get(table) if hasattr(data.tables, "get") else None
        cats = [c.name for c in spec.categories] \
            if spec is not None and X.shape[1] == len(spec.categories) else \
            [str(k) for k in range(X.shape[1])]
        for c in cats:
            cls.append("joint")
            fnames.append(f"block group:{table}:{c}")
            level.append("block group")
            cell.append("")
    blocks.append(sp.csc_matrix(np.ones((T.shape[0], 1))))
    cls.append("total")
    fnames.append("block group:units:total")
    level.append("block group")
    cell.append("")
    G = sp.hstack(blocks).tocsc().astype(float)
    return FunctionalSet(Functionals(G=G, cls=np.array(cls), names=np.array(fnames)),
                         np.array(level), np.array(cell))


# --------------------------------------------------------------------------
# A source's data
# --------------------------------------------------------------------------


@dataclass
class SourceData:
    Y: np.ndarray                   # stacked default rows
    v_fit: np.ndarray               # the pairs' variances for f
    v_floor: np.ndarray             # floored (the fallback)
    tot_est: dict
    tot_var: dict
    tot_var_floor: dict
    households: np.ndarray          # (B,)
    gq: np.ndarray                  # (B,)
    gq_var_tract: np.ndarray        # (nT,)
    pub: dict                       # level -> (values, variances) (areas × F), NaN where none
    truth: dict | None = None       # level -> (areas × F) (SBG)
    true_rows: np.ndarray | None = None
    true_households: np.ndarray | None = None
    info: dict | None = None
    U_true: np.ndarray | None = None  # SBG-M: the truth's deviations (B × K)


def published_matrix(fs: FunctionalSet, level: str, names: list, Y: np.ndarray, v: np.ndarray,
                     n_areas: int) -> tuple[np.ndarray, np.ndarray]:
    idx = {n: k for k, n in enumerate(names)}
    vals = np.full((n_areas, fs.fun.F), np.nan)
    var = np.full((n_areas, fs.fun.F), np.nan)
    for j, c in enumerate(fs.cell):
        if c and c in idx:
            vals[:, j], var[:, j] = Y[:, idx[c]], v[:, idx[c]]
    return vals, var


def gq_parts(s: dict, Y_T: np.ndarray, households: np.ndarray, tot_var: dict
             ) -> tuple[np.ndarray, np.ndarray]:
    """Each block group's share of its tract's group quarters (by households,
    ``area.py``'s rule) and the tracts' group-quarters variances."""
    from pmedm_vb.assemble.allcells import table_leaves
    from pmedm_vb.latent.area import GQ_TABLE

    bg_tract, nT = s["bg_tract"], s["nT"]
    gq_cols = table_leaves(s["pdef"].tract_constraints, GQ_TABLE)
    gq_tract = np.maximum(Y_T[:, gq_cols].sum(axis=1), 0.0)
    hh_tract = np.bincount(bg_tract, weights=households, minlength=nT)
    n_bg = np.bincount(bg_tract, minlength=nT)
    share = np.where(hh_tract[bg_tract] > 0,
                     households / np.where(hh_tract[bg_tract] > 0, hh_tract[bg_tract], 1.0),
                     1.0 / n_bg[bg_tract])
    gq_var = np.array([tot_var.get(("tract", t, GQ_TABLE), 0.0) for t in range(nT)])
    return gq_tract[bg_tract] * share, gq_var


def real_data() -> SourceData:
    s = _S
    pdef, pall, ho = s["pdef"], s["pall"], s["heldout"]
    nT, B = s["nT"], s["B"]
    tot_est, tot_var = totals_of(s["rs"], s["names_all"], s["root"], pall.targets(), pall.sigma_v,
                                 nT, B)
    _, tot_var_floor = totals_of(s["rs"], s["names_all"], s["root"], pall.targets(),
                                 pall.floored_variances(FLOOR), nT, B)
    v_floor = pdef.floored_variances(FLOOR)
    households = s["households"]
    gq, gq_var = gq_parts(s, pdef.Y_T, households, tot_var_floor)
    VT, VB = s["grid"](v_floor)
    pub = {}
    for level, n_areas, names, Yd, vd, hY, hv in (
            ("block group", B, pdef.bg_constraints, pdef.Y_B, VB, ho.Y["block group"],
             ho.v["block group"]),
            ("tract", nT, pdef.tract_constraints, pdef.Y_T, VT, ho.Y["tract"], ho.v["tract"])):
        a = published_matrix(s["fs"], level, list(names), Yd, vd, n_areas)
        b = published_matrix(s["fs"], level, list(ho.names[level]), hY, hv, n_areas)
        pub[level] = (np.where(np.isnan(a[0]), b[0], a[0]), np.where(np.isnan(a[1]), b[1], a[1]))
    return SourceData(Y=pdef.targets(), v_fit=pdef.sigma_v, v_floor=v_floor, tot_est=tot_est,
                      tot_var=tot_var, tot_var_floor=tot_var_floor, households=households, gq=gq,
                      gq_var_tract=gq_var, pub=pub)


def sbg_truth(k: int, c_true: float | None = None, m_true: float | None = None
              ) -> tuple:
    """``(truth, U_true, rng)``: replicate ``k``'s truth (SBG, or SBG-M at
    ``c_true``, ``m_true``) and the generator after it, which draws the
    survey."""
    from pmedm_vb.latent.block_groups import draw_truth_allocation

    s, args = _S, _S["args"]
    if c_true is None:
        rng = np.random.default_rng([args.seed, TAG, k])
        return draw_truth_allocation(s["W"], s["N_int"], rng), None, rng
    from pmedm_vb.latent.heldout_split import draw_truth_model

    rng = np.random.default_rng([args.seed, TAG_M, k, round(c_true * 1000), round(m_true * 1000)])
    truth, U_true = draw_truth_model(s["base_records"], s["G_dev_records"],
                                     m_true * s["tau_ref_g"], c_true * s["n_A"], s["N_int"], rng)
    return truth, U_true, rng


def default_rows(M_T: np.ndarray, M_B: np.ndarray) -> np.ndarray:
    """The default tables' stacked rows from the survey's (or the truth's)
    tract and block-group matrices over every simulated table."""
    cut_B, cut_T = _S["cuts_B"], _S["cuts_T"]
    return stacked_rows(M_T[:, cut_T[0]:cut_T[1]], M_B[:, cut_B[0]:cut_B[1]])


def sbg_data(k: int, c_true: float | None = None, m_true: float | None = None
             ) -> SourceData:
    from pmedm_vb.assemble.allcells import table_leaves
    from pmedm_vb.latent.area import HOUSEHOLD_TABLE
    from pmedm_vb.latent.block_groups import draw_survey_capi

    s = _S
    pdef, ho = s["pdef"], s["heldout"]
    nT, B, bg_tract = s["nT"], s["B"], s["bg_tract"]
    truth, U_true, rng = sbg_truth(k, c_true, m_true)
    extra = {} if U_true is None else {
        "true_c": c_true, "true_tau_multiple": m_true,
        "true_U_rms": float(np.sqrt(np.mean(U_true ** 2)))}
    sv = draw_survey_capi(truth, s["V_b"], s["X_B"], s["X_T"], s["Xcal"], bg_tract, nT, rng)
    cut_B, cut_T = s["cuts_B"], s["cuts_T"]

    def split(MT, MB):
        return ([MT[:, cut_T[i]:cut_T[i + 1]] for i in range(3)],
                [MB[:, cut_B[i]:cut_B[i + 1]] for i in range(3)])

    (yT, yB), (vT, vB) = split(sv.Y_T, sv.Y_B), split(sv.var_T, sv.var_B)
    true_B, true_T = truth.tables(s["X_B"], s["X_T"], bg_tract, nT)
    (tT, tB) = split(true_T, true_B)
    Y = stacked_rows(yT[0], yB[0])
    v = stacked_rows(vT[0], vB[0])
    Y_all, v_all = stacked_rows(yT[1], yB[1]), stacked_rows(vT[1], vB[1])
    tot_est, tot_var = totals_of(s["rs"], s["names_all"], s["root"], Y_all, v_all, nT, B)
    hh_cols = table_leaves(pdef.bg_constraints, HOUSEHOLD_TABLE)
    households = np.maximum(yB[0][:, hh_cols].sum(axis=1), 0.0)
    true_households = tB[0][:, hh_cols].sum(axis=1)
    gq, gq_var = gq_parts(s, yT[0], households, tot_var)
    pub, tr = {}, {}
    fs = s["fs"]
    for level, n_areas, names, Yd, vd, hY, hv, td, th in (
            ("block group", B, pdef.bg_constraints, yB[0], vB[0], yB[2], vB[2], tB[0], tB[2]),
            ("tract", nT, pdef.tract_constraints, yT[0], vT[0], yT[2], vT[2], tT[0], tT[2])):
        a = published_matrix(fs, level, list(names), Yd, vd, n_areas)
        b = published_matrix(fs, level, list(ho.names[level]), hY, hv, n_areas)
        pub[level] = (np.where(np.isnan(a[0]), b[0], a[0]), np.where(np.isnan(a[1]), b[1], a[1]))
    # the truth of every functional, per block group and per tract
    Grec = s["G_records"]                                   # (records, F)
    tbg = np.asarray((Grec.T @ truth.counts.T.astype(float)).T)       # (B, F)
    ttr = np.zeros((nT, fs.fun.F))
    np.add.at(ttr, bg_tract, tbg)
    tr = {"block group": tbg, "tract": ttr}
    return SourceData(Y=Y, v_fit=v, v_floor=v, tot_est=tot_est, tot_var=tot_var,
                      tot_var_floor=tot_var, households=households, gq=gq, gq_var_tract=gq_var,
                      pub=pub, truth=tr, true_rows=stacked_rows(tT[0], tB[0]),
                      true_households=true_households,
                      info={**{k_: sv.info[k_] for k_ in sv.info
                               if np.isscalar(sv.info[k_])}, **extra}, U_true=U_true)


def oracle_path(args, source: str) -> Path:
    """``step6_oracle_sigma.py``'s file for an SBG-M source."""
    return args.oracle / str(args.puma) / f"{source}.npz"


def load_oracle(args, source: str, true_rows: np.ndarray) -> list:
    """Per tract ``(leaf rows, C)`` from ``step6_oracle_sigma.py`` (§28 item
    1), checked against this unit's truth."""
    if args.oracle is None:
        raise SystemExit("the oracle arms need --oracle")
    path = oracle_path(args, source)
    with np.load(path) as z:
        n = int(z["n_tracts"])
        out = [(z[f"rows_{t}"], z[f"cov_{t}"]) for t in range(n)]
        rows = np.concatenate([r for r, _ in out])
        if not np.array_equal(z["true_leaf"], np.asarray(true_rows, float)[rows]):
            raise SystemExit(f"{path}: drawn for another truth (seed or inputs differ)")
    return out


# --------------------------------------------------------------------------
# A unit
# --------------------------------------------------------------------------


def target_change(model, st, m_old, m_new, f_bg, v_bg, x_old, x_new, tol) -> dict:
    """The variance targets' relative changes from ``m_old`` to ``m_new``
    (leaves, published totals, the block groups' household totals): the
    largest, the 50/90/99% quantiles, and the largest's identity (kind,
    name, level, area; the fitted mean and the target before and after).
    Reporting only: the stopping rule uses the largest."""
    from pmedm_vb.latent.stage2_sigma import HOUSEHOLDS, leaf_sums

    rs = model.rs
    leaf = rs.leaf_rows
    old_leaf, new_leaf = st.leaf_var[leaf], model.leaf_variances(m_new)[leaf]
    parts = [pd.DataFrame({"kind": "leaf", "name": rs.row_cell[leaf].astype(str),
                           "level": rs.x_level, "area": rs.x_area,
                           "mean_old": m_old[leaf], "mean_new": m_new[leaf],
                           "target_old": old_leaf, "target_new": new_leaf})]
    new_tot = model.total_variances(m_new)
    keys = [k for k, old in st.total_var.items() if old > 0]
    if keys:
        s_old, s_new = leaf_sums(rs, m_old), leaf_sums(rs, m_new)
        parts.append(pd.DataFrame({
            "kind": "total", "name": [k[2] for k in keys], "level": [k[0] for k in keys],
            "area": [k[1] for k in keys],
            "mean_old": [s_old.get(k, np.nan) for k in keys],
            "mean_new": [s_new.get(k, np.nan) for k in keys],
            "target_old": [st.total_var[k] for k in keys],
            "target_new": [new_tot[k] for k in keys]}))
    if f_bg is not None:
        ok = np.flatnonzero(v_bg > 0)
        new_bg = f_bg(np.maximum(x_new, 1.0))
        parts.append(pd.DataFrame({"kind": "households", "name": HOUSEHOLDS,
                                   "level": "block group", "area": ok,
                                   "mean_old": x_old[ok], "mean_new": x_new[ok],
                                   "target_old": v_bg[ok], "target_new": new_bg[ok]}))
    frame = pd.concat(parts, ignore_index=True)
    rel = (np.abs(frame["target_new"] - frame["target_old"]) / frame["target_old"]).to_numpy()
    top = frame.iloc[int(np.argmax(rel))]
    q50, q90, q99 = np.quantile(rel, [0.5, 0.9, 0.99])
    return {"max_target_change": float(rel.max()), "change_q50": float(q50),
            "change_q90": float(q90), "change_q99": float(q99),
            "n_targets": len(rel), "n_over_tol": int(np.sum(rel >= tol)),
            "top_kind": top["kind"], "top_name": top["name"], "top_level": top["level"],
            "top_area": int(top["area"]), "top_mean_old": float(top["mean_old"]),
            "top_mean_new": float(top["mean_new"]), "top_target_old": float(top["target_old"]),
            "top_target_new": float(top["target_new"])}


def provenance(args) -> dict:
    """This run's provenance: the last commit touching the code
    (``src/``, ``experiments/latent/``), whether tracked files there have
    uncommitted changes, and :data:`UNIT_ARGS`. ``None`` commit when git
    fails (then nothing counts as done)."""
    import subprocess

    repo = Path(__file__).resolve().parents[2]
    paths = ["src", "experiments/latent"]
    try:
        commit = subprocess.run(["git", "log", "-1", "--format=%H", "--", *paths], cwd=repo,
                                capture_output=True, text=True, timeout=30,
                                check=True).stdout.strip() or None
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no",
                                     "--", *paths], cwd=repo, capture_output=True, text=True,
                                    timeout=30, check=True).stdout.strip())
    except (OSError, subprocess.SubprocessError) as err:
        logger.warning("provenance: git failed (%s); every unit will run", err)
        commit, dirty = None, True
    return {"code_commit": commit, "dirty": dirty,
            "args": {k: str(getattr(args, k)) for k in UNIT_ARGS}}


def unit_dir(args, unit: tuple) -> Path:
    phase, source, c, m, arm, _ = unit
    return args.out / str(args.puma) / phase / source / f"c{c:g}" / f"t{m:g}" / arm


def unit_done(path: Path, prov: dict, draws: int | None = None) -> bool:
    """Whether ``path`` (a unit folder) holds a finished unit with provenance
    ``prov`` (and ``draws`` draws, when given)."""
    done = path / "done.json"
    if prov["code_commit"] is None or prov["dirty"] or not done.exists():
        return False
    info = json.loads(done.read_text())
    if draws is not None and info.get("draws") != draws:
        return False
    return info.get("provenance") == prov


def variance_parts(full: dict, fixed: dict, tracts_kept: np.ndarray, nT: int) -> dict:
    """§27 item 2: per level, the posterior variance's parts per (area,
    functional): ``var_cond`` (the conditional allocation's), ``var_U`` (the
    conditional means' over draws with the totals at the module's mean) and
    ``var_totals`` (the rest of the conditional means' variance, with the
    interaction); block-group rows the kept block groups, tract rows every
    tract (zero where none is kept)."""
    out = {"block group": {"var_cond": full["cond_var"], "var_U": fixed["mean_var"],
                           "var_totals": full["mean_var"] - fixed["mean_var"]}}
    F = full["cond_var"].shape[1]
    tr = {key: np.zeros((nT, F)) for key in ("var_cond", "var_U", "var_totals")}
    for row, members in enumerate(full["tract_members"]):
        t = int(tracts_kept[members[0]])
        tr["var_cond"][t] = full["tract_cond_var"][row]
        tr["var_U"][t] = fixed["tract_mean_var"][row]
        tr["var_totals"][t] = full["tract_mean_var"][row] - fixed["tract_mean_var"][row]
    out["tract"] = tr
    return out


def map_fit(fit_cut_U, engine, theta0, tau, psi, U_prev, args) -> tuple:
    """``U``'s MAP in a round (§26): ``gn`` alone (from ``U = 0`` at round 0,
    then from the previous round's ``U``), and ``m10`` as well if ``gn``
    stops short of ``--map-gtol`` (the lower objective kept); both every
    round with ``--map-optimizers both`` (the old rule)."""
    kw = {"gtol": args.map_gtol, "max_iter": args.map_max_iter, "start": U_prev}
    if args.map_optimizers == "both":
        return fit_cut_U(engine, theta0, tau, psi, **kw)
    fit, fits = fit_cut_U(engine, theta0, tau, psi, optimizers=("gn",), **kw)
    if not fit.converged:
        _, more = fit_cut_U(engine, theta0, tau, psi, optimizers=("m10",), **kw)
        fits = fits + more
        fit = min(fits, key=lambda f: f.objective)
    return fit, fits


def run_unit(unit: tuple) -> str:
    from pmedm_vb.latent.calibration import interval_stats
    from pmedm_vb.latent.free_shares import cut_totals, fit_cut_U, shares_to_psi
    from pmedm_vb.latent.overdispersed import dirmult_phi
    from pmedm_vb.latent.stage2_sigma import (
        HOUSEHOLDS,
        sigma_blocks,
        totals_covariance,
        variance_model,
    )
    from pmedm_vb.latent.tract_shares import (
        dense_tract_share_engine,
        diagonal_sigma,
        drop_block_groups,
        solve_conditional_fixed_shares_tracts,
        tract_cut_posterior_samples,
        with_tables,
    )

    phase, source, c, m, arm, draws = unit
    s, args = _S, _S["args"]
    fixed_arm = arm != "realized"                     # Σ at the truth, one round
    out = unit_dir(args, unit)
    if unit_done(out, s["provenance"], draws):
        return f"{out}: done"
    (out / "done.json").unlink(missing_ok=True)       # stale: rerun, overwriting
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    kind, k, c_true, m_true = parse_source(source)
    d = real_data() if kind == "real" else sbg_data(k, c_true, m_true)
    rs, keep, omega2 = s["rs"], s["keep"], s["omega2"]
    model = variance_model(rs, d.Y, d.v_fit, d.tot_est, d.tot_var)
    model.leaf_fallback = np.asarray(d.v_floor, float).copy()
    model.total_fallback = dict(d.tot_var_floor)
    area_full = with_tables(s["area_template"], d.Y, diagonal_sigma(d.v_floor, omega2),
                            d.households, d.gq)
    area = drop_block_groups(area_full, keep)
    rows_map = s["rows_map"]
    kept_full_rows = [rows_map[area.tract_rows(t)] for t in range(area.n_tracts)]
    x = (d.households + d.gq)[keep]
    N_A = float(x.sum())
    kappa = c * s["n_A"]
    tau = m * s["tau_ref_g"]
    tract_gq = np.bincount(s["bg_tract"], weights=d.gq, minlength=s["nT"])
    gq_share = np.divide(d.gq, tract_gq[s["bg_tract"]], out=np.zeros_like(d.gq),
                         where=tract_gq[s["bg_tract"]] > 0)
    f_bg = model.function(HOUSEHOLDS, "block group", "totals")
    theta0 = np.zeros(s["G"].shape[1])
    oracle = load_oracle(args, source, d.true_rows) if arm in ORACLE_ARMS else None
    if fixed_arm:
        m_full, x_hh = d.true_rows, d.true_households
        rounds = 1
    else:
        m_full, x_hh = d.Y.copy(), d.households.copy()
        rounds = args.rounds
    trace, U_prev, change = [], None, np.nan
    for rnd in range(rounds):
        m_last, x_last = m_full, x_hh                 # this round's targets (§27)
        st = sigma_blocks(rs, model, m_full, s["tract_rows_full"], omega2=omega2)
        if oracle is not None:                        # §28 item 1
            from pmedm_vb.latent.oracle_sigma import oracle_blocks

            st = oracle_blocks(st, rs, oracle, omega2, cross_table=arm == "oracle")
        blocks = st.for_area(kept_full_rows)
        Sx, hm, v_bg, _ = totals_covariance(model, x_hh, gq_share, d.gq_var_tract,
                                               s["bg_tract"], keep, omega2=omega2)
        mean, cov = cut_totals(x, Sx, N_A)
        if not np.all(mean > 0):
            raise ValueError(f"{out}: the totals module gave a non-positive total")
        shares = mean / N_A
        psi = shares_to_psi(shares)
        engine = dense_tract_share_engine(area, s["H"], s["theta"], s["G"], s["logb_zones"],
                                          s["pairs"], N_A, kappa, blocks)
        fit, fits = map_fit(fit_cut_U, engine, theta0, tau, psi, U_prev, args)
        ev = engine.evaluate(theta0, fit.U, psi, gradient=False)
        m_new = d.Y.copy()
        m_new[rows_map] = ev.m
        x_new = d.households.copy()
        x_new[keep] = mean - d.gq[keep]
        diag = target_change(model, st, m_full, m_new, f_bg, v_bg, x_hh, x_new, args.tol) \
            if arm == "realized" else {"max_target_change": np.nan}
        change = diag["max_target_change"]
        tb = st.reweighting.table
        trace.append({"round": rnd, "objective": fit.objective, "loglik": fit.loglik,
                      "grad_max": fit.grad_max, "converged": fit.converged, "start": fit.start,
                      "iterations": fit.iterations, "seconds": fit.seconds,
                      "B_converged": int(tb["converged"].sum()), "B_groups": len(tb),
                      "B_max_rel_grad": float(tb["max_rel_grad"].max()),
                      "clipped": len(st.reweighting.clips),
                      "module_converged": int(hm.table["converged"].sum()),
                      **{f"{f.optimizer}_{key}": getattr(f, key) for f in fits
                         for key in ("objective", "iterations", "seconds", "converged")},
                      **diag})
        logger.info("%s round %d: objective %.3f, change %.4f", out, rnd, fit.objective, change)
        if fixed_arm or change < args.tol:
            break
        a = args.damping
        m_full, x_hh, U_prev = a * m_new + (1 - a) * m_full, a * x_new + (1 - a) * x_hh, fit.U
    write_text(out / "trace.csv", pd.DataFrame(trace).to_csv(index=False))
    write_text(out / "B_groups.csv", st.reweighting.table.to_csv(index=False))
    write_text(out / "clips.csv", st.reweighting.clips.to_csv(index=False))
    write_text(out / "module.csv", hm.table.to_csv(index=False))

    phi = dirmult_phi(N_A, kappa)
    p = engine.probabilities(theta0, fit.U)
    res = solve_conditional_fixed_shares_tracts(engine, s["T0"], p, shares, N_A, N_A / phi,
                                                tol=args.cond_tol, max_iter=args.cond_max_iter)
    rng = np.random.default_rng([args.seed, TAG, 0 if k is None else k + 1,
                                 round(c * 1000), round(m * 1000), ARMS.index(arm)])
    fs = s["fs"]
    final = phase == "final"
    sample = tract_cut_posterior_samples(engine, theta0, fit, mean, cov, fs.fun, s["T0"],
                                         draws, rng, joint=True, moments=final,
                                         threads=args.threads)
    decomp = None
    if final:                       # §27 item 2: U alone, the totals at the module's mean
        rng_u = np.random.default_rng([args.seed, TAG, 0 if k is None else k + 1,
                                       round(c * 1000), round(m * 1000), ARMS.index(arm), 27])
        fixed = tract_cut_posterior_samples(engine, theta0, fit, mean, np.zeros_like(cov),
                                            fs.fun, s["T0"], draws, rng_u, joint=True,
                                            moments=True, threads=args.threads)
        decomp = variance_parts(sample.moments, fixed.moments, s["bg_tract"][np.flatnonzero(keep)],
                                s["nT"])
    S_bg = sample.samples.astype(float)                             # (draws, B_kept, F)
    kept = np.flatnonzero(keep)
    tracts_kept = s["bg_tract"][kept]
    S_tr = np.zeros((draws, s["nT"], fs.fun.F))
    for j, t in enumerate(tracts_kept):
        S_tr[:, t] += S_bg[:, j]
    frames, held = [], {"B1": {}, "B2": {}}
    for level, Sl, areas in (("block group", S_bg, kept), ("tract", S_tr, np.arange(s["nT"]))):
        cols = np.flatnonzero((fs.level == level) | (level == "tract"))
        pv, pvar = d.pub[level]
        pv, pvar = pv[areas][:, cols], pvar[areas][:, cols]
        Ssub = Sl[:, :, cols]
        q05, q25, q50, q75, q95 = np.quantile(Ssub, [0.05, 0.25, 0.5, 0.75, 0.95], axis=0)
        fr = {"level": level, "area": np.repeat(areas, cols.size),
              "functional": np.tile(fs.fun.names[cols], areas.size),
              "cls": np.tile(fs.fun.cls[cols], areas.size),
              "mean": Ssub.mean(axis=0).ravel(), "sd": Ssub.std(axis=0, ddof=1).ravel(),
              "q05": q05.ravel(), "q25": q25.ravel(), "q50": q50.ravel(), "q75": q75.ravel(),
              "q95": q95.ravel(), "published": pv.ravel(), "published_var": pvar.ravel()}
        if decomp is not None:          # rows as Sl's: kept block groups; every tract
            for key, arr in decomp[level].items():
                fr[key] = arr[:, cols].ravel()
        if d.truth is not None:
            tv = d.truth[level][areas][:, cols]
            stt = interval_stats(Ssub, tv)
            fr["truth"] = tv.ravel()
            for key in ("cover50", "cover90", "z", "pit", "width50", "width90"):
                fr[key] = np.asarray(stt[key]).ravel()
        frames.append(pd.DataFrame(fr))
        # held-out log densities (§25): block-group cells at block-group level,
        # tract-only cells at tract level; per table, summed with their count
        own = [j for j, col in enumerate(cols)
               if fs.fun.cls[col] in held and fs.level[col] == level]
        if own:
            ld = cell_log_density(Ssub[:, :, own], pv[:, own], pvar[:, own])
            for jj, j in enumerate(own):
                col = cols[j]
                vals = ld[:, jj][np.isfinite(ld[:, jj])]
                acc = held[fs.fun.cls[col]].setdefault(fs.cell[col].split(".", 1)[0], [0.0, 0])
                acc[0] += float(vals.sum())
                acc[1] += int(vals.size)
    scores = pd.concat(frames, ignore_index=True)
    scores.to_csv(out / "scores.csv.gz", index=False)
    per_table = {cls_: {t: {"mean": a[0] / a[1], "sum": a[0], "n": a[1]}
                        for t, a in sorted(tabs.items()) if a[1] > 0}
                 for cls_, tabs in held.items()}
    b1 = float(sum(v["mean"] for v in per_table["B1"].values()))
    extra_npz, u_stats = {}, {}
    if final:
        extra_npz = {"U_sd": sample.moments["U_sd"], "targets": m_last, "households": x_last}
        if d.U_true is not None:
            U_true = d.U_true[keep]
            z_U = (fit.U - U_true) / sample.moments["U_sd"]
            extra_npz.update(U_true=U_true, z_U=z_U)
            u_stats = {"z_U_sd": float(z_U.std()), "z_U_over_196": float(np.mean(np.abs(z_U) > 1.96)),
                       "z_U_mean": float(z_U.mean())}
    save_npz(out / "map.npz", U=fit.U, shares=shares, totals_mean=mean, totals_cov=cov, x=x,
             Sx=Sx, m=m_new, realized_shares=res.shares, **extra_npz)
    info = {"phase": phase, "source": source, "c": c, "tau_multiple": m, "tau": tau,
            "kappa": kappa, "phi": phi, "arm": arm, "N_A": N_A, "rounds": len(trace),
            "damping": args.damping,
            "final_change": change, "map_objective": fit.objective,
            "map_converged": bool(fit.converged), "map_grad_max": fit.grad_max,
            "realized_converged": bool(res.converged), "realized_gap": res.gap,
            "realized_share_change_units": float(np.abs(res.shares - shares).max() * N_A),
            "b1_logdens": b1, "b1_raw": float(sum(v["sum"] for v in per_table["B1"].values())),
            "b2_logdens": float(sum(v["mean"] for v in per_table["B2"].values())),
            "held_tables": per_table, "draws": draws, "negative_variances": sample.negative_variances,
            "seconds_per_draw": sample.seconds_per_draw,
            "seconds": time.perf_counter() - t0, "survey": d.info,
            "pair_from": None if phase != "final" else (
                "--final-c/--final-tau" if source == "real" and args.final_c is not None
                else "truth" if source != "real" and args.final_at_truth else "choice.json"),
            **u_stats,
            "provenance": s["provenance"]}
    write_text(out / "done.json", json.dumps(info, default=float))
    logger.info("%s: B1 log density %.1f in %.0fs", out, b1, info["seconds"])
    return str(out)


# --------------------------------------------------------------------------
# Setup, choice
# --------------------------------------------------------------------------


def setup(args) -> None:
    from pmedm_vb.assemble.allcells import constraint_tables, trees
    from pmedm_vb.assemble.build import build_puma
    from pmedm_vb.assemble.heldout import HeldOut
    from pmedm_vb.assemble.inputs import PMEDMInputs
    from pmedm_vb.assemble.prior import prior_variance
    from pmedm_vb.embed.config import load_config
    from pmedm_vb.embed.puma_check import load_check_data
    from pmedm_vb.latent.area import (
        AreaInputs,
        block_group_units,
        load_basis,
        load_step1,
        map_columns,
    )
    from pmedm_vb.latent.atoms import Contributions, load_atoms
    from pmedm_vb.latent.collapsed import PairOperator
    from pmedm_vb.latent.deviation_basis import deviation_basis
    from pmedm_vb.latent.geography import atom_distance
    from pmedm_vb.latent.heldout_split import merge_contributions, merge_heldout
    from pmedm_vb.latent.reference import log_base
    from pmedm_vb.latent.table_covariance import row_structure
    from pmedm_vb.latent.tract_shares import diagonal_sigma

    puma = str(args.puma)
    config = load_config(args.config)
    step1 = load_step1(args.step1)
    with stage("load PUMS, tables and replicate weights"):
        data = load_check_data(config)
    with stage("atoms"):
        atoms = load_atoms(data, args.run)
    if not pd.Index(atoms.serial.astype(str)).equals(pd.Index(step1.serial)):
        raise SystemExit("the atoms are not step 1's (SERIALNO order differs)")
    src = args.inputs / puma
    contributions = Contributions.load(args.inputs / "T")
    if contributions.serial is None or not contributions.serial.equals(
            pd.Index(atoms.serial.astype(str), name="SERIALNO")):
        raise SystemExit("step 6's T rows are not the atoms")
    # §25 item 1: the added held-out tables (step6_added_inputs.py)
    if not ((args.inputs / "T_added" / "T_cells.json").exists()
            and HeldOut.exists(src / "added")):
        raise SystemExit("the added held-out tables are missing: run step6_added_inputs.py")
    contributions = merge_contributions(contributions, Contributions.load(args.inputs / "T_added"))
    bases = step1.root / "inputs" / "bases"
    H = load_basis(bases, step1.h, atoms, args.run)
    G, basis_info = deviation_basis(BASIS, atoms, bases, args.run)
    tau_ref_g = float(json.loads((args.step3b / "tau_ref.json").read_text())[BASIS]["tau_ref"])
    theta = step1.theta_of(puma)
    logb = log_base(atoms.q, atom_distance(step1.distances, puma, atoms.puma), step1.gamma)

    pdef = PMEDMInputs.load(src / "problem")
    heldout = merge_heldout(HeldOut.load(src / "problem"), HeldOut.load(src / "added"))
    all_dir = args.all_problem
    if (all_dir / "manifest.json").exists():
        pall = PMEDMInputs.load(all_dir)
    else:
        with stage(f"build_puma {puma} (all)"):
            pall = build_puma(config.area, puma, constraint_tables(config.area, "all"))
        pall.save(all_dir)
    if not (pdef.units["SERIALNO"].astype(str).equals(pall.units["SERIALNO"].astype(str))
            and pdef.block_groups.equals(pall.block_groups)):
        raise SystemExit("the default and all problems differ")
    bg_tract = pdef.zone_tracts()
    nT, B = pdef.A_T.shape[0], pdef.A_B.shape[0]
    rs = row_structure(list(pdef.tract_constraints), list(pdef.bg_constraints), bg_tract, nT)
    columns = map_columns(contributions, pdef.tract_constraints, pdef.bg_constraints)
    households, gq = block_group_units(pdef, bg_tract)
    omega2 = float(prior_variance(PRIOR_SD, pdef.n, pdef.N))
    template = AreaInputs(
        puma=puma, tracts=list(pdef.tracts["tract_geoid"].astype(str)),
        block_groups=list(pdef.block_groups["block_group_geoid"].astype(str)),
        bg_tract=bg_tract, tract_cells=list(pdef.tract_constraints),
        bg_cells=list(pdef.bg_constraints), columns=columns, Y=pdef.targets(),
        sigma=diagonal_sigma(pdef.floored_variances(FLOOR), omega2), households=households,
        gq=gq, N_puma=float(pdef.N), n_puma=int(pdef.n), checks={})
    keep = (households + gq) > 0
    J_T, J_B = template.J_T, template.J_B
    rows_map = np.concatenate([np.arange(J_T * nT), J_T * nT + (
        np.arange(J_B)[:, None] * B + np.flatnonzero(keep)[None, :]).ravel()])
    tract_rows_full = [template.tract_rows(t) for t in range(nT)]
    T0 = contributions.T[:, columns.base_columns].tocsr().astype(float)
    pairs = PairOperator(T0, workers=args.threads)
    fs = build_functional_set(data, contributions)
    with np.load(src / "records.npz") as rec:
        atom_row, Xcal = rec["atom_row"], rec["Xcal"]
    with np.load(src / "pmedm_map.npz", allow_pickle=True) as fit:
        W = fit["W"]
    # SBG-M's truth over the PUMA's records (§25 item 2)
    base_records = logb[atom_row] + np.asarray(H[atom_row] @ theta).ravel()
    G_dev_records = np.asarray(G[atom_row], float)
    with np.load(src / "vacancy.npz") as vz:
        if not np.array_equal(vz["bg_geoid"].astype(str), np.array(template.block_groups)):
            raise SystemExit("vacancy.npz's block groups are not the problem's")
        V_b = np.rint(np.maximum(vz["bg_vacant_est"], 0.0)).astype(np.int64)
    X_B = sp.hstack([pdef.X_B, pall.X_B, heldout.X["block group"]]).tocsr()
    X_T = sp.hstack([pdef.X_T, pall.X_T, heldout.X["tract"]]).tocsr()
    cuts_B = np.cumsum([0, pdef.X_B.shape[1], pall.X_B.shape[1], heldout.X["block group"].shape[1]])
    cuts_T = np.cumsum([0, pdef.X_T.shape[1], pall.X_T.shape[1], heldout.X["tract"].shape[1]])
    jT_names = len(pdef.tract_constraints)

    def grid(vec):
        vec = np.asarray(vec)
        cut = jT_names * nT
        return vec[:cut].reshape(jT_names, nT).T, vec[cut:].reshape(-1, B).T

    _S.update(args=args, pdef=pdef, pall=pall, heldout=heldout, rs=rs, bg_tract=bg_tract, nT=nT,
              B=B, names_all=(list(pall.tract_constraints), list(pall.bg_constraints)),
              root=roots(trees(config.area)), households=households, omega2=omega2,
              area_template=template, keep=keep, rows_map=rows_map,
              tract_rows_full=tract_rows_full, T0=T0, pairs=pairs, H=H, G=G, theta=theta,
              logb_zones=np.repeat(logb[:, None], int(keep.sum()), axis=1),
              tau_ref_g=tau_ref_g, n_A=int(pdef.n), fs=fs,
              G_records=fs.fun.G.tocsr()[atom_row], W=W, N_int=np.rint(households + gq).astype(
                  np.int64), V_b=V_b, Xcal=Xcal, X_B=X_B, X_T=X_T, cuts_B=cuts_B, cuts_T=cuts_T,
              grid=grid, base_records=base_records, G_dev_records=G_dev_records)
    write_text(args.out / puma / "settings.json", json.dumps({
        "plan": "PLAN_latent_step6.md version 20, sections 24-26", "basis": basis_info,
        "tau_ref_g": tau_ref_g, "omega2": omega2, "B": B, "B_kept": int(keep.sum()), "nT": nT,
        "rows": int(rs.n_rows), "leaves": int(rs.n_x), "functionals": int(fs.fun.F),
        "functional_classes": pd.Series(fs.fun.cls).value_counts().to_dict(),
        "tau_multiples": list(args.tau_multiples), "c_grid": list(args.c_grid),
        "rounds": args.rounds, "tol": args.tol, "damping": args.damping,
        "seed": args.seed}, indent=1, default=str))


def run_units(units: list, args) -> None:
    if args.workers > 1 and len(units) > 1:
        context = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
            for msg in pool.map(run_unit, units):
                logger.info("unit %s finished", msg)
    else:
        for unit in units:
            run_unit(unit)


def _edges(best: dict, grid: list, name: str) -> dict:
    """Whether ``best[name]`` is at an edge of ``grid``, and the next value
    beyond it (doubling; §25 item 3)."""
    lo, hi = min(grid), max(grid)
    out = {f"top_{name}": bool(np.isclose(best[name], hi)),
           f"bottom_{name}": bool(np.isclose(best[name], lo))}
    if out[f"top_{name}"]:
        out[f"extend_{name}"] = 2 * hi
    elif out[f"bottom_{name}"]:
        out[f"extend_{name}"] = lo / 2
    return out


def choose(args) -> dict:
    """``choice.json``: per source kind (simulated sources summed over their
    replicates) the pair with the largest B1 score (§25: each table's log
    density averaged over its cells and areas, summed over tables); beside
    it each table's and each relation group's own choice, the raw sum's
    choice, and the edges. Kinds already in ``choice.json`` with this
    provenance are kept unless recomputed."""
    from pmedm_vb.latent.heldout_split import relation

    root = args.out / str(args.puma) / "select"
    rows = []
    prov = provenance(args)
    sources = (["real"] if "real" in args.sources else []) + source_names(
        args, args.select_replicates)
    for path in root.glob("*/c*/t*/realized/done.json"):
        if not unit_done(path.parent, prov):
            continue
        info = json.loads(path.read_text())
        if info["source"] not in sources:
            continue
        rows.append({"kind": parse_source(info["source"])[0], "source": info["source"],
                     "c": info["c"], "tau_multiple": info["tau_multiple"],
                     "b1": info["b1_logdens"], "b1_raw": info.get("b1_raw", np.nan),
                     "tables": {t: v["mean"] for t, v in info["held_tables"]["B1"].items()}})
    frame = pd.DataFrame(rows, columns=["kind", "source", "c", "tau_multiple", "b1", "b1_raw",
                                        "tables"])
    if len(frame):
        frame = frame[np.isclose(frame["c"].to_numpy(float)[:, None], args.c_grid).any(axis=1)
                      & np.isclose(frame["tau_multiple"].to_numpy(float)[:, None],
                                   args.tau_multiples).any(axis=1)]
    expected = {}
    for src in sources:
        kind = parse_source(src)[0]
        expected[kind] = expected.get(kind, 0) + 1
    missing = []
    for kind, n in expected.items():
        for c in args.c_grid:
            for m in args.tau_multiples:
                sub = frame[(frame["kind"] == kind) & np.isclose(frame["c"], c)
                            & np.isclose(frame["tau_multiple"], m)]
                if len(sub) < n:
                    missing.append(f"{kind} c={c:g} tau={m:g}: {len(sub)} of {n}")
    if missing:
        raise SystemExit("choose: selection units missing or from another commit or "
                         "settings:\n  " + "\n  ".join(missing))
    path = args.out / str(args.puma) / "choice.json"
    out = {}
    if path.exists():
        old = json.loads(path.read_text())
        if old.get("provenance") == prov:
            out = {k: v for k, v in old.items() if k != "provenance"}
    for kind, sub in frame.groupby("kind"):
        total = sub.groupby(["c", "tau_multiple"])[["b1", "b1_raw"]].sum()
        total["count"] = sub.groupby(["c", "tau_multiple"]).size()
        best_pair = total["b1"].idxmax()
        raw_pair = total["b1_raw"].idxmax()
        tab = pd.DataFrame([{**r["tables"], "c": r["c"], "tau_multiple": r["tau_multiple"]}
                            for _, r in sub.iterrows()]).groupby(["c", "tau_multiple"]).sum()
        per_table = {t: dict(zip(("c", "tau_multiple"), map(float, tab[t].idxmax())))
                     for t in tab.columns}
        groups = {}
        for t in tab.columns:
            groups.setdefault(relation(t), []).append(t)
        per_group = {g: dict(zip(("c", "tau_multiple"), map(float, tab[ts].sum(axis=1).idxmax())))
                     for g, ts in sorted(groups.items())}
        best = {"c": float(best_pair[0]), "tau_multiple": float(best_pair[1])}
        out[kind] = {**best, "b1": float(total.loc[best_pair, "b1"]),
                     "units": int(total.loc[best_pair, "count"]),
                     **_edges(best, args.c_grid, "c"),
                     **_edges(best, args.tau_multiples, "tau_multiple"),
                     "raw_sum_choice": {"c": float(raw_pair[0]),
                                        "tau_multiple": float(raw_pair[1])},
                     "per_table": per_table, "per_group": per_group,
                     "grid": total.reset_index().to_dict(orient="records")}
    out["provenance"] = prov
    write_text(path, json.dumps(out, indent=1))
    return out


def phase_units(args) -> list:
    """The phase's units in a fixed order (sources, then c, then τ, then arm);
    ``--unit`` indexes this list."""
    if args.phase == "select":
        sources = (["real"] if "real" in args.sources else []) + source_names(
            args, args.select_replicates)
        return [("select", src, c, m, "realized", args.select_draws)
                for src in sources for c in args.c_grid for m in args.tau_multiples]
    sims = source_names(args, args.replicates)
    choice = {}
    if (sims and not args.final_at_truth) or ("real" in args.sources and args.final_c is None):
        choice = json.loads((args.out / str(args.puma) / "choice.json").read_text())
        if choice.get("provenance") != provenance(args):
            raise SystemExit("choice.json comes from another code commit or settings (or "
                             "uncommitted changes): rerun the selection and --phase choose")
    units = []
    if "real" in args.sources:
        if args.final_c is not None:                  # the user's pair (§26)
            c, m = args.final_c, args.final_tau
        else:
            c, m = choice["real"]["c"], choice["real"]["tau_multiple"]
        units.append(("final", "real", c, m, "realized", args.draws))
    for src in sims:
        kind, _, c_true, m_true = parse_source(src)
        if args.final_at_truth:                       # §27: SBG-M at its true pair
            if c_true is None:
                raise SystemExit(f"{src}: --final-at-truth needs SBG-M (a true pair)")
            c, m = c_true, m_true
        else:
            if kind not in choice:
                raise SystemExit(f"choice.json has no choice for {kind}: run --phase choose")
            c, m = choice[kind]["c"], choice[kind]["tau_multiple"]
        for arm in args.arms:
            if arm in ORACLE_ARMS and c_true is None:
                raise SystemExit(f"{src}: the oracle arms are for SBG-M")
            units.append(("final", src, c, m, arm, args.draws))
    return units


def build_parser() -> argparse.ArgumentParser:
    """The driver's arguments (also ``step6_oracle_sigma.py``'s)."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path, help="stage 1 run directory")
    parser.add_argument("--step1", required=True, type=Path)
    parser.add_argument("--step3b", required=True, type=Path)
    parser.add_argument("--inputs", required=True, type=Path, help="step6_inputs.py's --out")
    parser.add_argument("--puma", default="4701502")
    parser.add_argument("--all-problem", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--phase", choices=("select", "final", "choose"), required=True,
                        help="choose: only write choice.json from the finished selection units")
    parser.add_argument("--unit", type=int, default=None,
                        help="run only this task's units: indices unit*k to unit*k + k - 1, "
                             "k = --units-per-task (a job array's task)")
    parser.add_argument("--units-per-task", type=int, default=1,
                        help="units per --unit task, run side by side on --workers")
    parser.add_argument("--list-units", action="store_true",
                        help="print the phase's units with their indices and exit")
    parser.add_argument("--sources", nargs="+", default=["real"],
                        choices=("real", "sbg", "sbgm"),
                        help="sbg: §24's simulation (kept for the record); sbgm: §25's "
                             "model-true one at --true-c, --true-tau")
    parser.add_argument("--true-c", type=float, default=None, help="SBG-M's c")
    parser.add_argument("--final-c", type=float, default=None,
                        help="the real data's final c, instead of choice.json's")
    parser.add_argument("--final-tau", type=float, default=None,
                        help="the real data's final tau multiple, instead of choice.json's")
    parser.add_argument("--final-at-truth", action="store_true",
                        help="SBG-M's final phase at each kind's true pair, not choice.json's")
    parser.add_argument("--true-tau", type=float, default=None,
                        help="SBG-M's tau, as a multiple of tau_ref")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=["realized", "ceiling"],
                        help="the final phase's simulated arms (oracle, oracle-block: §28 "
                             "item 1, with --oracle and --final-at-truth)")
    parser.add_argument("--oracle", type=Path, default=None,
                        help="step6_oracle_sigma.py's --oracle (the oracle arms' covariances)")
    parser.add_argument("--tau-multiples", type=float, nargs="+", default=list(TAU_MULTIPLES))
    parser.add_argument("--c-grid", type=float, nargs="+", default=list(C_GRID))
    parser.add_argument("--select-replicates", type=int, default=3)
    parser.add_argument("--replicates", type=int, default=10)
    parser.add_argument("--select-draws", type=int, default=50)
    parser.add_argument("--draws", type=int, default=200)
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument("--tol", type=float, default=0.01)
    parser.add_argument("--damping", type=float, default=0.5,
                        help="the weight on the new targets between rounds (1: none)")
    parser.add_argument("--map-gtol", type=float, default=1e-4)
    parser.add_argument("--map-max-iter", type=int, default=20000)
    parser.add_argument("--map-optimizers", choices=("gn", "both"), default="gn",
                        help="the MAP's optimizers: gn alone (m10 too if gn stops short), "
                             "or both every round (the lower kept)")
    parser.add_argument("--cond-tol", type=float, default=1e-10)
    parser.add_argument("--cond-max-iter", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--threads", type=int, default=1)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not 0 < args.damping <= 1:
        raise SystemExit("--damping must be in (0, 1]")
    if (args.final_c is None) != (args.final_tau is None):
        raise SystemExit("--final-c and --final-tau go together")
    if args.final_c is not None and args.phase != "final":
        raise SystemExit("--final-c and --final-tau are for --phase final")
    if args.final_at_truth and args.phase != "final":
        raise SystemExit("--final-at-truth is for --phase final")
    if set(args.arms) & set(ORACLE_ARMS) and not (args.final_at_truth and args.oracle):
        raise SystemExit("the oracle arms need --final-at-truth and --oracle")
    os.environ.setdefault(OFFLINE_ENV, "1")
    (args.out / str(args.puma)).mkdir(parents=True, exist_ok=True)
    if args.phase == "choose":
        logger.info("choice: %s", json.dumps(choose(args)))
        print("done;", args.out / str(args.puma) / "choice.json")
        return
    units = phase_units(args)
    k = args.units_per_task
    if k < 1:
        raise SystemExit("--units-per-task must be at least 1")
    n_tasks = -(-len(units) // k)
    if args.list_units:
        print(f"# {len(units)} units, {n_tasks} tasks of {k}: --array=0-{n_tasks - 1}")
        for i, u in enumerate(units):
            print(i // k, i, *u[:5])
        return
    if args.unit is not None:
        if not 0 <= args.unit < n_tasks:
            raise SystemExit(f"--unit {args.unit}: the phase has {n_tasks} tasks "
                             f"({len(units)} units, {k} per task)")
        units = units[args.unit * k:(args.unit + 1) * k]
        if args.workers < len(units):
            logger.warning("%d units on %d workers: some run one after another",
                           len(units), args.workers)
    record_run(args.out, args)
    prov = provenance(args)
    todo = [u for u in units if not unit_done(unit_dir(args, u), prov, u[5])]
    logger.info("%d of %d units to run (code %s%s)", len(todo), len(units),
                prov["code_commit"], ", uncommitted changes" if prov["dirty"] else "")
    if todo:
        setup(args)
        _S["provenance"] = prov
        run_units(todo, args)
    if args.phase == "select" and args.unit is None:
        logger.info("choice: %s", json.dumps(choose(args)))
    print("done;", args.out / str(args.puma))

if __name__ == "__main__":
    main()
