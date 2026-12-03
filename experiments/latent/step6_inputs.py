"""Step 6's inputs for one PUMA (``PLAN_latent_step6.md`` version 3, §3–§4):
the default set's statewide contributions, the PUMA's problem and held-out
tables, today's PMEDM fit to it, and the block-group area's checks.

    python experiments/latent/step6_inputs.py --config experiments/embed/stage1_v2.json \\
        --run $PMEDM_VB_RUNS/embed/stage1_v2/d16_g0.5_r0.01 \\
        --puma 4701502 --out $PMEDM_VB_RUNS/latent/step6/inputs

Runs offline (``PMEDM_VB_OFFLINE=1`` unless set): the summary-file tables
must be cached (``run_map.py prefetch`` on a login or transfer node, with
the same ``PMEDM_VB_DATA``). Each stage skips what it finds already written.

* ``T/``: :func:`~pmedm_vb.latent.atoms.build_contributions` over the
  statewide atoms with the **default** table set (§3: collapsed leaves, no
  subtotals), constraint and held-out cells at both levels.
* ``<puma>/problem/``: ``build_puma`` with ``constraint_tables(area,
  "default")`` (:meth:`~pmedm_vb.assemble.inputs.PMEDMInputs.save`), and its
  held-out tables (``heldout_set(..., "default")`` at both levels;
  :class:`~pmedm_vb.assemble.heldout.HeldOut`) under it.
* ``<puma>/pmedm_map.npz``: today's PMEDM, ``solve_map`` at ``α = 1``
  (classic diagonal), zero-count variance floor, no taper (§9 items 4–5),
  with ``N`` the published sum of the block-group totals ``Σ_b N_b`` (§12
  item 1; ``build_puma``'s ``N`` is the PUMS weight total): ``W`` (block
  groups × the PUMA's records), ``lam``, ``N`` and its scalars. A file
  without ``N``, or with another, is refitted.
* ``<puma>/records.npz``: per PUMA record (the problem's ``units`` order),
  its atom row and its calibration variables
  (:func:`~pmedm_vb.latent.calibration.calibration_variables`, for SBG's
  raking).
* ``<puma>/checks.json``: the area's checks (:func:`~pmedm_vb.latent.area.area_inputs`
  at ``α = 1``: the constraint columns one to one with ``T``'s, ``T``'s rows
  equal to ``X`` for the PUMA's records, the tracts' layouts partitioning the
  rows, ``Σ_b N_b`` against ``N``); the held-out columns against ``T``'s
  held-out cells (names one to one, ``T``'s rows equal to the held-out
  ``X``); ``W``'s shape, total and zone order.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from pmedm_vb.data.cache import OFFLINE_ENV
from pmedm_vb.progress import logger, save_npz, stage, write_text

TABLES = "default"
ALPHA = 1.0
FLOOR = "zero"


def contributions_stage(config, args):
    from pmedm_vb.embed.puma_check import load_check_data
    from pmedm_vb.latent.atoms import Contributions, build_contributions, load_atoms

    with stage("load PUMS, tables and replicate weights"):
        data = load_check_data(config)
    with stage("atoms"):
        atoms = load_atoms(data, args.run)
    t_dir = args.out / "T"
    if (t_dir / "T_cells.json").exists():
        contributions = Contributions.load(t_dir)
        if contributions.serial is None or not contributions.serial.equals(
                pd.Index(atoms.serial.astype(str), name="SERIALNO")):
            raise SystemExit(f"{t_dir}: T's rows are not the atoms; remove it to rebuild")
    else:
        contributions = build_contributions(config.area, atoms.serial, TABLES)
        contributions.save(t_dir)
    return data, atoms, contributions


def heldout_checks(contributions, heldout, rows: np.ndarray) -> dict:
    """The held-out columns against ``T``'s held-out cells, per level."""
    cell = np.array(contributions.cell)
    out = {}
    for level in ("tract", "block group"):
        block = contributions.block(level, "heldout")
        position = {cell[j]: j for j in block}
        names = heldout.names[level]
        missing = [n for n in names if n not in position]
        extra = sorted(set(position) - set(names))
        entry = {"columns": len(names), "missing": missing[:10], "extra": extra[:10],
                 "one_to_one": not missing and not extra}
        if entry["one_to_one"]:
            T = contributions.T[rows][:, [position[n] for n in names]]
            entry["own_rows_max_abs_T_minus_X"] = float(
                abs(T - heldout.X[level]).max()) if T.nnz or heldout.X[level].nnz else 0.0
        out[level] = entry
    return out


def _bg_totals(W_b: np.ndarray, N_b: np.ndarray, geoids: list[str]) -> dict:
    """``W``'s block-group totals against the area's ``N_b``: relative gaps
    where ``N_b > 0``, units where ``N_b = 0``."""
    pos = N_b > 0
    rel = (W_b[pos] - N_b[pos]) / N_b[pos]
    q = np.quantile(rel, [0.0, 0.1, 0.5, 0.9, 1.0]) if rel.size else []
    return {"W_bg_totals_rel_gap_quantiles_0_10_50_90_100": [float(x) for x in q],
            "W_units_on_N_b_zero": {g: float(w) for g, w, p in zip(geoids, W_b, pos) if not p},
            "W_total_minus_N_b_sum": float(W_b.sum() - N_b.sum())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path, help="stage 1 run (atoms' z)")
    parser.add_argument("--puma", default="4701502")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    os.environ.setdefault(OFFLINE_ENV, "1")
    from pmedm_vb.assemble.allcells import constraint_tables, heldout_set
    from pmedm_vb.assemble.build import build_puma
    from pmedm_vb.assemble.heldout import HeldOut, build_heldout
    from pmedm_vb.assemble.inputs import PMEDMInputs
    from pmedm_vb.embed.config import load_config
    from pmedm_vb.latent.area import area_inputs
    from pmedm_vb.latent.calibration import calibration_variables
    from pmedm_vb.solvers.map_dual import solve_map

    config = load_config(args.config)
    area = config.area
    args.out.mkdir(parents=True, exist_ok=True)
    data, _atoms, contributions = contributions_stage(config, args)
    puma_dir = args.out / str(args.puma)
    problem_dir = puma_dir / "problem"
    tables = constraint_tables(area, TABLES)
    if (problem_dir / "manifest.json").exists():
        problem = PMEDMInputs.load(problem_dir)
    else:
        with stage(f"build_puma {args.puma} ({TABLES})"):
            problem = build_puma(area, str(args.puma), tables)
        problem.save(problem_dir)
    if HeldOut.exists(problem_dir):
        heldout = HeldOut.load(problem_dir)
    else:
        with stage("held-out tables"):
            ho_tables = [*heldout_set(area, "tract", TABLES),
                         *heldout_set(area, "block group", TABLES)]
            heldout = build_heldout(area, problem, ho_tables)
        heldout.save(problem_dir)

    serial = problem.units["SERIALNO"].astype(str)
    rows = contributions.serial.get_indexer(serial)
    if (rows < 0).any():
        raise SystemExit(f"{int((rows < 0).sum())} of the PUMA's records are not atoms")
    if not np.array_equal(np.asarray(data.units.index.astype(str))[rows], serial.to_numpy()):
        raise SystemExit("the check data's units are not in the atoms' order")
    Xcal, cal_names = calibration_variables(data, rows)
    save_npz(puma_dir / "records.npz", atom_row=rows, Xcal=Xcal,
             cal_names=np.array(cal_names, dtype=str),
             serial=np.array(serial.tolist(), dtype=str))

    with stage("area checks (alpha 1)"):
        A = area_inputs(area, str(args.puma), tables, contributions, alpha=ALPHA,
                        variance_floor=FLOOR)
    checks = {"area": A.checks, "heldout": heldout_checks(contributions, heldout, rows),
              "area_Y_equals_problem_targets": bool(np.array_equal(A.Y, problem.targets())),
              "calibration_variables": cal_names,
              "calibration_totals_PUMS_weights": dict(zip(
                  cal_names, (Xcal.T @ problem.units["weight"].to_numpy(float)).tolist()))}

    map_path = puma_dir / "pmedm_map.npz"
    N_pub = float(A.N_b.sum())
    if map_path.exists():
        with np.load(map_path, allow_pickle=True) as fit:
            stale = "N" not in fit or not np.isclose(float(fit["N"]), N_pub)
        if stale:
            logger.info("%s: fitted with another N; refitting with N = %.1f", map_path, N_pub)
    if not map_path.exists() or stale:
        start = time.perf_counter()
        with stage(f"today's PMEDM: solve_map alpha {ALPHA}, floor {FLOOR}, no taper, "
                   f"N = {N_pub:.1f}"):
            result = solve_map(dataclasses.replace(problem, N=N_pub), alpha=ALPHA, taper=None,
                               variance_floor=FLOOR)
        save_npz(map_path, W=result.W, lam=result.lam, N=N_pub, converged=result.converged,
                 n_iter=result.n_iter, objective=result.objective,
                 newton_decrement=result.newton_decrement,
                 max_abs_z=float(result.trace["max_abs_z"][-1]),
                 seconds=time.perf_counter() - start, alpha=ALPHA, variance_floor=FLOOR,
                 block_groups=np.array(problem.block_groups.iloc[:, 0].astype(str).tolist(),
                                       dtype=str))
    # allow_pickle: this job's own file; a first version saved the geoids as objects
    with np.load(map_path, allow_pickle=True) as fit:
        W = fit["W"]
        checks["pmedm_map"] = {
            "converged": bool(fit["converged"]), "n_iter": int(fit["n_iter"]),
            "seconds": float(fit["seconds"]), "max_abs_z": float(fit["max_abs_z"]),
            "W_shape": list(W.shape), "W_total": float(W.sum()), "N": float(fit["N"]),
            "N_pums_weights": float(problem.N),
            "W_min": float(W.min()),
            "zone_order_is_area_block_groups": bool(
                [str(g) for g in fit["block_groups"]] == list(A.block_groups)),
            "W_rows_match_area": W.shape == (A.B, len(serial)),
            **_bg_totals(W.sum(axis=1), A.N_b, list(A.block_groups))}
    write_text(puma_dir / "checks.json", json.dumps(checks, indent=1, default=str))
    logger.info("checks:\n%s", json.dumps(checks, indent=1, default=str))
    bad = [k for k, ok in (
        ("area columns one to one", A.checks.get("one_to_one", False)),
        ("held-out columns one to one",
         all(v["one_to_one"] for v in checks["heldout"].values())),
        ("area Y equals the problem's targets", checks["area_Y_equals_problem_targets"]),
        ("W's zone order", checks["pmedm_map"]["zone_order_is_area_block_groups"]),
        ("W's shape", checks["pmedm_map"]["W_rows_match_area"])) if not ok]
    if bad:
        raise SystemExit(f"checks failed: {bad}")
    print("done; checks in", puma_dir / "checks.json")


if __name__ == "__main__":
    main()
