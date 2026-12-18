"""The generative pathway's group-quarters addresses (``PLAN_generative.md``
version 36): per block group, the Master Address File's housing-unit and
group-quarters (GQ) address counts, from the Census Bureau's Address Count
Listing Files (by census block; Geography Division technical documentation:
``TOTAL_HOUSING_UNITS`` the addresses identified as housing or transitory
units, ``TOTAL_GROUP_QUARTERS`` the addresses identified as GQ; addresses,
not persons).

    python experiments/latent/gq_address_inputs.py --config experiments/embed/stage1_v2.json \\
        --inputs $PMEDM_VB_RUNS/latent/step6/inputs --puma 4701502

Run on a login or data transfer node: the state's files are downloaded (and
cached) on first use. Two snapshots, the ends of the 2020–2024 ACS: the
September 2021 file (the 2020 Census's tabulation blocks and counts) and the
December 2024 file. A block is assigned to its block group by the first 12
characters of its 2020 ``BLOCK_GEOID``. Reads ``<inputs>/<puma>/problem`` for
the block groups and ``vacancy.npz`` for B25001's published totals.

Writes ``<inputs>/<puma>/gq_addresses.npz``: ``bg_geoid`` and, per snapshot
(``2020``, ``2024``), ``hu_<s>`` and ``gq_<s>`` per block group; and
``gq_addresses.json``, a summary (block groups with a GQ address; MAF housing
units against B25001's published totals).
"""

from __future__ import annotations

import argparse
import io
import json
import re
from pathlib import Path

import numpy as np

from pmedm_vb.progress import logger, write_text

ROOT = "https://www2.census.gov/geo"
SNAPSHOTS = {
    "2020": (f"{ROOT}/docs/reference/2020addresscountlist/", "092021"),
    "2024": (f"{ROOT}/pvs/addcountlisting/2024/", "122024"),
}
SUBDIR = "addcountlisting"


def state_file(directory: str, stamp: str, state: str) -> Path:
    """The state's file of one snapshot, found by name in the directory's
    listing (the file names carry the state's name), fetched and cached."""
    from pmedm_vb.config import raw_dir
    from pmedm_vb.data.cache import decode, fetch, fetch_cached

    index = fetch(directory, raw_dir() / SUBDIR / stamp / f"listing_{stamp}.html")
    pattern = rf'href="({state}_[A-Za-z.]+_AddressBlockCountList_{stamp}\.txt)"'
    names = sorted(set(re.findall(pattern, decode(index.read_bytes(), source=index.name))))
    if len(names) != 1:
        raise SystemExit(f"{directory}: expected one file for state {state} at {stamp}, "
                         f"found {names}")
    return fetch_cached(directory + names[0], f"{SUBDIR}/{stamp}")


def block_group_counts(path: Path, geoids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Housing-unit and GQ addresses summed to ``geoids`` (in order) by the
    first 12 characters of ``BLOCK_GEOID``; columns by position (the 2020
    file names them ``TOTAL HOUSING UNITS``, the later ones with
    underscores)."""
    import pandas as pd

    from pmedm_vb.data.cache import decode

    frame = pd.read_csv(io.StringIO(decode(path.read_bytes(), source=path.name)), sep="|",
                        dtype=str)
    cols = list(frame.columns)
    if cols[4] != "BLOCK_GEOID" or not cols[5].replace(" ", "_").startswith("TOTAL_HOUSING") \
            or not cols[6].replace(" ", "_").startswith("TOTAL_GROUP"):
        raise SystemExit(f"{path.name}: unexpected columns {cols}")
    frame["bg"] = frame["BLOCK_GEOID"].str[:12]
    sums = frame.assign(hu=frame[cols[5]].astype(int), gq=frame[cols[6]].astype(int)
                        ).groupby("bg")[["hu", "gq"]].sum()
    missing = [g for g in geoids if g not in sums.index]
    if missing:
        raise SystemExit(f"{path.name}: {len(missing)} block groups have no block, "
                         f"e.g. {missing[:3]}")
    sums = sums.loc[geoids]
    return sums["hu"].to_numpy(np.int64), sums["gq"].to_numpy(np.int64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--inputs", required=True, type=Path, help="step6_inputs.py's --out")
    parser.add_argument("--puma", default="4701502")
    args = parser.parse_args()

    from pmedm_vb.assemble.inputs import PMEDMInputs
    from pmedm_vb.embed.config import load_config

    area = load_config(args.config).area
    state = str(area.state).zfill(2)
    src = args.inputs / str(args.puma)
    problem = PMEDMInputs.load(src / "problem")
    bg = problem.block_groups["block_group_geoid"].astype(str).tolist()
    if any(len(g) != 12 for g in bg):
        raise SystemExit("a block group GEOID is not 12 characters")
    arrays = {"bg_geoid": np.array(bg)}
    for label, (directory, stamp) in SNAPSHOTS.items():
        hu, gq = block_group_counts(state_file(directory, stamp, state), bg)
        arrays[f"hu_{label}"], arrays[f"gq_{label}"] = hu, gq
    np.savez(src / "gq_addresses.npz", **arrays)

    tract = problem.zone_tracts()
    summary = {"puma": str(args.puma), "block_groups": len(bg),
               "tracts": int(tract.max() + 1)}
    for label in SNAPSHOTS:
        gq = arrays[f"gq_{label}"]
        summary[f"bg_with_gq_{label}"] = int((gq > 0).sum())
        summary[f"tracts_with_gq_{label}"] = int(np.unique(tract[gq > 0]).size)
        summary[f"gq_addresses_{label}"] = int(gq.sum())
        summary[f"hu_{label}"] = int(arrays[f"hu_{label}"].sum())
    either = (arrays["gq_2020"] > 0) | (arrays["gq_2024"] > 0)
    summary["bg_with_gq_either"] = int(either.sum())
    with np.load(src / "vacancy.npz") as vz:
        if not np.array_equal(vz["bg_geoid"].astype(str), np.array(bg)):
            raise SystemExit("vacancy.npz's block groups are not the problem's")
        total = vz["bg_total_est"].astype(float)
    summary["b25001"] = float(total.sum())
    for label in SNAPSHOTS:
        ratio = (arrays[f"hu_{label}"] + 1.0) / (total + 1.0)
        summary[f"hu_{label}_over_b25001_quantiles"] = np.round(
            np.quantile(ratio, [0.05, 0.25, 0.5, 0.75, 0.95]), 3).tolist()
    write_text(src / "gq_addresses.json", json.dumps(summary, indent=1))
    logger.info("GQ addresses for PUMA %s:\n%s", args.puma, json.dumps(summary, indent=1))
    print("done;", src / "gq_addresses.npz")


if __name__ == "__main__":
    main()
