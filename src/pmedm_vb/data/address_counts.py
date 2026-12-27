"""Address Count Listing Files: housing units by census block.

The Census Bureau's counts of addresses in its Master Address File, by current
census block, for 2020 and then twice a year from 2023. ``BLOCK_GEOID`` holds the
2020 state, county and tract and the current block, whose first digit is the block
group. The 2023 and 2024 files leave out transitory units (recreational vehicles,
boats and the like); the others count them. See
https://www.census.gov/geographies/reference-files/time-series/geo/addcountlisting.html.
"""

from __future__ import annotations

import io
import re
from collections.abc import Sequence

import numpy as np
import pandas as pd

from pmedm_vb.config import StudyArea, raw_dir
from pmedm_vb.data.cache import decode, fetch, fetch_cached

BASE = "https://www2.census.gov/geo/pvs/addcountlisting"


def _listing(url: str, name: str) -> str:
    dest = raw_dir() / "addresses" / "listings" / f"{name}.html"
    return fetch(url, dest).read_text(encoding="utf-8", errors="replace")


def address_files(area: StudyArea) -> dict[int, list[str]]:
    """The state's files for each year of the ACS period that has any."""
    years = sorted({int(y) for y in re.findall(r'href="(\d{4})/"', _listing(f"{BASE}/", "years"))})
    out = {}
    for year in years:
        if area.year - area.span < year <= area.year:
            html = _listing(f"{BASE}/{year}/", str(year))
            names = re.findall(rf'href="({area.state}_\w+_AddressBlockCountList_\d{{6}}\.txt)"', html)
            if names:
                out[year] = [f"{BASE}/{year}/{name}" for name in sorted(set(names))]
    if not out:
        raise ValueError(f"no address counts for state {area.state} in the {area.year} period")
    return out


def housing_units(area: StudyArea, geoids: Sequence[str]) -> np.ndarray:
    """Each block group's listed housing units, averaged over the ACS period as its
    estimates are. Years without a file are interpolated between those with one."""
    counts = {}
    for year, urls in address_files(area).items():
        files = []
        for url in urls:
            path = fetch_cached(url, subdir=f"addresses/{year}")
            frame = pd.read_csv(io.StringIO(decode(path.read_bytes(), source=str(path))), sep="|",
                                dtype=str, usecols=["BLOCK_GEOID", "TOTAL HOUSING UNITS"])
            units = frame["TOTAL HOUSING UNITS"].astype(float)
            files.append(units.groupby(frame["BLOCK_GEOID"].str[:12]).sum()
                         .reindex(list(geoids)).fillna(0.0).to_numpy())
        counts[year] = np.mean(files, axis=0)
    years = sorted(counts)
    period = np.arange(area.year - area.span + 1, area.year + 1)
    table = np.array([counts[y] for y in years])
    return np.mean([np.interp(period, years, column) for column in table.T], axis=1)
