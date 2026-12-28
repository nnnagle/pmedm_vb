"""How many ACS interviews lie behind a PUMA's public-use records.

The ACS PUMS housing file is a systematic sample of the interviewed housing units, taken
within each state at one interval, and its weights are the full weights times that interval
(Accuracy of the PUMS, 2020-2024). Table B98001 publishes each state's final interviews,
so the interval is those interviews over the state's PUMS housing records.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from pmedm_vb.config import StudyArea
from pmedm_vb.data.cache import fetch_cached
from pmedm_vb.data.pums import load_pums

SUMMARY_BASE = "https://www2.census.gov/programs-surveys/acs/summary_file"


def download_interviews(area: StudyArea) -> Path:
    """Table B98001: housing units sampled and interviewed, by state, county and place."""
    url = (f"{SUMMARY_BASE}/{area.year}/table-based-SF/data/{area.span}YRData/"
           f"acsdt{area.span}y{area.year}-b98001.dat")
    return fetch_cached(url, subdir=f"summary/{area.year}")


def interview_scale(area: StudyArea, puma: str) -> dict[str, float]:
    """``interval``, the state's interviews per PUMS housing record, and ``mean``, the
    average full weight of the PUMA's interviewed housing units."""
    table = pd.read_csv(download_interviews(area), sep="|", dtype={"GEO_ID": str}).set_index("GEO_ID")
    interviews = float(table.at[f"0400000US{area.state}", "B98001_E002"])
    records = load_pums(area, ["TYPEHUGQ"], record_type="housing", replicate_weights=False)
    records = records[records["TYPEHUGQ"].astype(str) == "1"]
    own = records.loc[records["puma_geoid"] == puma, "WGTP"]
    if own.empty:
        raise ValueError(f"no PUMS housing records for PUMA {puma}")
    interval = interviews / len(records)
    return {"interval": interval, "mean": float(own.mean()) / interval}
