"""Step 6's added held-out tables for one PUMA (``PLAN_latent_step6.md``
version 18, §25 item 1): step 1's added tables with variance replicate files
(:data:`~pmedm_vb.latent.heldout_split.ADDED`), as held-out tables.

On a login or transfer node (needs census.gov; no API key), fetch the
replicate files once:

    python experiments/latent/step6_added_inputs.py --config experiments/embed/stage1_v2.json \\
        --inputs $PMEDM_VB_RUNS/latent/step6/inputs --puma 4701502 --prefetch

Then, offline (``PMEDM_VB_OFFLINE=1`` unless set; a batch job):

    python experiments/latent/step6_added_inputs.py --config experiments/embed/stage1_v2.json \\
        --inputs $PMEDM_VB_RUNS/latent/step6/inputs --puma 4701502

**Writes** (each skipped when present):

* ``<inputs>/T_added/``: their statewide contributions
  (:func:`~pmedm_vb.latent.heldout_split.added_contributions`), rows the
  atoms of ``<inputs>/T`` (step6_inputs.py's).
* ``<inputs>/<puma>/added/heldout/``: their published values and variances
  and the PUMA records' rows
  (:func:`~pmedm_vb.assemble.heldout.build_heldout` on the PUMA's default
  problem, as step6_inputs.py builds the default held-out tables).
* ``<inputs>/<puma>/added/checks.json``: per level, the held-out columns one
  to one with ``T_added``'s cells and ``T_added``'s rows equal to the
  held-out ``X`` on the PUMA's records; per table, its cells and the share
  of block groups (tracts) with a published value.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from pmedm_vb.data.cache import OFFLINE_ENV
from pmedm_vb.progress import stage, write_text


def prefetch(area, tables) -> None:
    from pmedm_vb.data.variance import download_replicates

    for table in tables:
        with stage(f"replicates {table.table} at {table.geography}"):
            path = download_replicates(area, table.table, geography=table.geography)
        print(path)


def checks(contributions, heldout, rows: np.ndarray) -> dict:
    cell = np.array(contributions.cell)
    out = {}
    for level in ("tract", "block group"):
        block = np.flatnonzero(contributions.level == level)
        position = {cell[j]: j for j in block}
        names = heldout.names[level]
        missing = [n for n in names if n not in position]
        extra = sorted(set(position) - set(names))
        entry = {"columns": len(names), "missing": missing[:10], "extra": extra[:10],
                 "one_to_one": not missing and not extra}
        if entry["one_to_one"] and names:
            T = contributions.T[rows][:, [position[n] for n in names]]
            entry["own_rows_max_abs_T_minus_X"] = float(abs(T - heldout.X[level]).max())
        tables = {}
        for j, name in enumerate(names):
            t = name.split(".", 1)[0]
            tables.setdefault(t, []).append(j)
        entry["tables"] = {
            t: {"cells": len(cols),
                "areas_with_values": float(np.mean(np.isfinite(heldout.Y[level][:, cols]).all(
                    axis=1))),
                "zero_variance_share": float(np.mean(heldout.v[level][:, cols] <= 0))}
            for t, cols in tables.items()}
        out[level] = entry
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--inputs", required=True, type=Path, help="step6_inputs.py's --out")
    parser.add_argument("--puma", default="4701502")
    parser.add_argument("--prefetch", action="store_true",
                        help="only download the replicate files (login or transfer node)")
    args = parser.parse_args()
    from pmedm_vb.embed.config import load_config
    from pmedm_vb.latent.heldout_split import ADDED, added_contributions, added_tables

    config = load_config(args.config)
    area = config.area
    tables = added_tables(ADDED)
    if args.prefetch:
        if os.environ.get(OFFLINE_ENV):
            raise SystemExit(f"--prefetch needs the network: unset {OFFLINE_ENV}")
        prefetch(area, tables)
        print(f"done; {len(tables)} replicate files cached")
        return
    os.environ.setdefault(OFFLINE_ENV, "1")
    from pmedm_vb.assemble.heldout import HeldOut, build_heldout
    from pmedm_vb.assemble.inputs import PMEDMInputs
    from pmedm_vb.latent.atoms import Contributions

    base = Contributions.load(args.inputs / "T")
    t_dir = args.inputs / "T_added"
    if (t_dir / "T_cells.json").exists():
        contributions = Contributions.load(t_dir)
        if not contributions.serial.equals(base.serial):
            raise SystemExit(f"{t_dir}: rows are not T's atoms; remove it to rebuild")
    else:
        with stage(f"statewide contributions: {len(tables)} tables"):
            contributions = added_contributions(area, base.serial, tables)
        contributions.save(t_dir)
    puma_dir = args.inputs / str(args.puma)
    added_dir = puma_dir / "added"
    problem = PMEDMInputs.load(puma_dir / "problem")
    if HeldOut.exists(added_dir):
        heldout = HeldOut.load(added_dir)
    else:
        with stage("held-out values"):
            heldout = build_heldout(area, problem, tables)
        heldout.save(added_dir)
    with np.load(puma_dir / "records.npz") as rec:
        rows = rec["atom_row"]
    result = {"tables": list(ADDED), "checks": checks(contributions, heldout, rows)}
    write_text(added_dir / "checks.json", json.dumps(result, indent=1, default=str))
    bad = [level for level, entry in result["checks"].items()
           if not entry["one_to_one"] or entry.get("own_rows_max_abs_T_minus_X", 0.0) > 1e-9]
    if bad:
        raise SystemExit(f"checks failed at {bad}; see {added_dir / 'checks.json'}")
    print("done; checks in", added_dir / "checks.json")


if __name__ == "__main__":
    main()
