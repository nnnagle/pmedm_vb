"""Step 6's vacant housing units for SBG (``PLAN_latent_step6.md`` version 14,
§21): B25002 (occupancy status) for the PUMA's block groups and tracts, from
the published variance replicate files.

    python experiments/latent/step6_vacancy_inputs.py --config experiments/embed/stage1_v2.json \\
        --inputs $PMEDM_VB_RUNS/latent/step6/inputs --puma 4701502

Run on a login or data transfer node: the replicate files are downloaded
(and cached) on first use. Reads ``<inputs>/<puma>/problem`` for the block
groups and tracts, in its order.

Writes ``<inputs>/<puma>/vacancy.npz``: per block group and per tract the
published total, occupied and vacant housing units (``*_est``) and their
replicate variances (``*_var``), with the GEOIDs; and ``vacancy.json``, a
summary (vacancy rates; the occupied units against B25003's total, which
should agree).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from pmedm_vb.progress import logger, write_text

TABLE = "B25002"
CELLS = {"total": f"{TABLE}_001", "occupied": f"{TABLE}_002", "vacant": f"{TABLE}_003"}


def published(area, geoids: list[str], geography: str) -> dict:
    """Each cell's estimate and replicate variance at ``geoids``, in order."""
    from pmedm_vb.data.variance import fetch_replicates, sdr_variances

    frame = fetch_replicates(area, [TABLE], geography=geography)
    var = sdr_variances(frame)
    out = {}
    for name, cell in CELLS.items():
        idx = [(g, cell) for g in geoids]
        missing = [g for g, c in idx if (g, c) not in frame.index]
        if missing:
            raise SystemExit(f"{cell} missing for {len(missing)} {geography}s, e.g. {missing[:3]}")
        out[f"{name}_est"] = frame.loc[idx, "estimate"].to_numpy(float)
        out[f"{name}_var"] = var.loc[idx].to_numpy(float)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--inputs", required=True, type=Path, help="step6_inputs.py's --out")
    parser.add_argument("--puma", default="4701502")
    args = parser.parse_args()

    from pmedm_vb.assemble.allcells import table_leaves
    from pmedm_vb.assemble.inputs import PMEDMInputs
    from pmedm_vb.embed.config import load_config
    from pmedm_vb.latent.area import HOUSEHOLD_TABLE

    area = load_config(args.config).area
    src = args.inputs / str(args.puma)
    problem = PMEDMInputs.load(src / "problem")
    bg = problem.block_groups["block_group_geoid"].astype(str).tolist()
    tr = problem.tracts["tract_geoid"].astype(str).tolist()
    B = published(area, bg, "block group")
    T = published(area, tr, "tract")
    arrays = {"bg_geoid": np.array(bg), "tract_geoid": np.array(tr)}
    arrays.update({f"bg_{k}": v for k, v in B.items()})
    arrays.update({f"tract_{k}": v for k, v in T.items()})
    np.savez(src / "vacancy.npz", **arrays)

    hh = problem.Y_B[:, table_leaves(problem.bg_constraints, HOUSEHOLD_TABLE)].sum(axis=1)
    rate = np.divide(B["vacant_est"], B["total_est"], out=np.zeros(len(bg)),
                     where=B["total_est"] > 0)
    summary = {
        "puma": str(args.puma), "block_groups": len(bg), "tracts": len(tr),
        "housing_units": float(B["total_est"].sum()), "vacant": float(B["vacant_est"].sum()),
        "vacancy_rate": float(B["vacant_est"].sum() / B["total_est"].sum()),
        "bg_vacancy_rate_quantiles": np.quantile(rate, [0, 0.25, 0.5, 0.75, 1]).tolist(),
        "bg_vacant_zero": int((B["vacant_est"] == 0).sum()),
        "occupied_minus_households_max_abs": float(np.abs(B["occupied_est"] - hh).max()),
        "tract_minus_bg_sum_vacant_max_abs": float(np.abs(
            T["vacant_est"] - np.bincount(problem.zone_tracts(), B["vacant_est"],
                                          minlength=len(tr))).max()),
    }
    write_text(src / "vacancy.json", json.dumps(summary, indent=1))
    logger.info("vacancy for PUMA %s:\n%s", args.puma, json.dumps(summary, indent=1))
    print("done;", src / "vacancy.npz")


if __name__ == "__main__":
    main()
