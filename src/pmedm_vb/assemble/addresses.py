"""Known address counts: each block group is a fixed set of housing units.

The ACS samples addresses, but its block group estimates of housing units are
not controlled to the address list, so they carry sampling error like any other
cell. The Census Bureau's Address Count Listing Files give the number itself.
:meth:`Addresses.apply` uses it in three steps:

1. *Sizes.* A block group's housing units are the listed count, scaled so the
   PUMA's counts sum to its published housing units, averaged with the published
   estimate by precision. The list's own error is ``error`` of the count.
2. *Tables.* The published housing units' miss of that size is sampling error
   that the other tables share. Each cell gives up the part of its own error
   that moves with it: ``y - b e``, with ``e`` the miss and ``b`` the regression
   of the cell's replicates on the housing units'. A tract cell published by
   block group gives up its block groups' parts; any other tract cell is
   regressed on all its block groups at once. The replicates keep the residuals.
3. *Vacant units.* One more record, carrying no category, stands for every
   vacant unit, so a block group's addresses split into occupied and vacant.

Group quarters residents are not addresses: they are a single stratum of the
PUMA, placed among block groups by the tables alone, as without addresses.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from pmedm_vb.assemble.inputs import PMEDMInputs
from pmedm_vb.data.variance import SDR_FACTOR

ADDRESS_FILE = "addresses.npz"


@dataclass
class Sizes:
    """How many units each stratum holds: the block groups' housing units, and the
    PUMA's group quarters residents. ``housing`` marks the columns of housing units."""

    mean: np.ndarray       # (zones,)
    sd: np.ndarray         # (zones,)
    group_quarters: float
    housing: np.ndarray    # (units,) bool


@dataclass
class Addresses:
    """One PUMA's listed and published housing units, in the zones' order."""

    listed: np.ndarray      # (zones,)
    published: np.ndarray   # (zones,)
    deviations: np.ndarray  # (zones, 80) replicate deviations of ``published``
    vacant_records: int     # vacant units among the survey records ...
    vacant_weight: float    # ... and their total weight

    def save(self, folder: Path) -> None:
        np.savez_compressed(Path(folder) / ADDRESS_FILE, **dataclasses.asdict(self))

    @classmethod
    def load(cls, folder: Path) -> "Addresses":
        with np.load(Path(folder) / ADDRESS_FILE) as f:
            return cls(f["listed"], f["published"], f["deviations"],
                       int(f["vacant_records"]), float(f["vacant_weight"]))

    def sizes(self, error: float) -> tuple[np.ndarray, np.ndarray]:
        """Each block group's housing units and their standard error."""
        total = self.published.sum()
        listed = self.listed * total / self.listed.sum()
        variance = SDR_FACTOR * np.square(self.deviations).sum(axis=1)
        from_list = 1.0 / np.maximum((error * listed) ** 2, 1e-6)
        from_survey = np.divide(1.0, variance, out=np.zeros_like(variance), where=variance > 0)
        precision = from_list + from_survey
        mean = (from_list * listed + from_survey * self.published) / precision
        return mean * total / mean.sum(), 1.0 / np.sqrt(precision)

    def apply(self, inputs: PMEDMInputs, error: float) -> tuple[PMEDMInputs, Sizes]:
        """The problem given the addresses. The vacant record is the last unit."""
        if inputs.sigma_l is None or inputs.unit_members is not None:
            raise ValueError("addresses need replicates and the PUMA's own records")
        mean, sd = self.sizes(error)
        Y_T, Y_B, v, l = self._adjust(inputs, self.published - mean)

        n = inputs.n + self.vacant_records
        gq = inputs.units["is_group_quarters"].to_numpy(bool)
        weight = inputs.units["weight"].to_numpy(float)
        residents = float(weight[gq].sum())
        N = float(mean.sum() + residents)
        vacant = np.full((inputs.n_zones, 1), self.vacant_weight / weight.sum() * inputs.q.sum()
                         / inputs.n_zones)
        q = np.hstack([inputs.q, vacant])
        row = {"SERIALNO": "vacant", "weight": self.vacant_weight, "is_group_quarters": False}
        units = pd.concat([inputs.units, pd.DataFrame([row])], ignore_index=True)
        units["is_vacant"] = np.arange(len(units)) == len(units) - 1

        def widen(X):
            return sp.vstack([sp.csr_matrix(X), sp.csr_matrix((1, X.shape[1]))], format="csr")

        out = dataclasses.replace(inputs, q=q / q.sum(), X_T=widen(inputs.X_T),
                                  X_B=widen(inputs.X_B), Y_T=Y_T, Y_B=Y_B, sigma_v=v,
                                  sigma_l=l, n=n, N=N, units=units)
        out.validate()
        return out, Sizes(mean, sd, residents, np.append(~gq, True))

    def _adjust(self, inputs: PMEDMInputs, miss: np.ndarray):
        """The tables, variances and replicates given the housing units' miss."""
        D = self.deviations
        zones, tracts = inputs.n_zones, len(inputs.tracts)
        split = inputs.Y_T.size
        L_T = inputs.sigma_l[:split].reshape(tracts, -1, D.shape[1], order="F")
        L_B = inputs.sigma_l[split:].reshape(zones, -1, D.shape[1], order="F")
        size = np.square(D).sum(axis=1)
        slope = np.einsum("zkr,zr->zk", L_B, D) / np.where(size > 0, size, 1.0)[:, None]
        slope[size == 0] = 0.0
        shift_B = slope * miss[:, None]
        given_B = L_B - slope[:, :, None] * D[:, None, :]

        shift_T, given_T = np.zeros_like(inputs.Y_T, dtype=float), L_T.copy()
        zone_tract = inputs.zone_tracts()
        for t in range(tracts):
            own = np.flatnonzero((zone_tract == t) & (size > 0))
            if own.size:
                b = np.linalg.lstsq(D[own].T, L_T[t].T, rcond=None)[0]   # (own, categories)
                shift_T[t] = miss[own] @ b
                given_T[t] = L_T[t] - b.T @ D[own]
        column = {name: k for k, name in enumerate(inputs.bg_constraints)}
        for k, name in enumerate(inputs.tract_constraints):
            j = column.get(name)
            if j is not None and np.allclose(inputs.A_T @ inputs.Y_B[:, j], inputs.Y_T[:, k]):
                shift_T[:, k] = inputs.A_T @ shift_B[:, j]
                given_T[:, k] = inputs.A_T @ given_B[:, j]

        l = np.vstack([given_T.reshape(split, -1, order="F"),
                       given_B.reshape(zones * inputs.Y_B.shape[1], -1, order="F")])
        before = SDR_FACTOR * np.square(inputs.sigma_l).sum(axis=1)
        after = SDR_FACTOR * np.square(l).sum(axis=1)
        v = np.maximum(inputs.sigma_v - before, 0.0) + after * (1 + 1e-12)
        # A cell the survey never saw keeps its modelled variance; one that moves
        # only with the housing units keeps a little.
        v = np.where(before > 1e-9, np.maximum(v, 0.01 * inputs.sigma_v), inputs.sigma_v)
        return (np.maximum(inputs.Y_T - shift_T, 0.0), np.maximum(inputs.Y_B - shift_B, 0.0),
                v, l)


def build_addresses(area, inputs: PMEDMInputs) -> Addresses:
    """The PUMA's address list, published housing units and vacant PUMS records."""
    from pmedm_vb.assemble.households import TYPEHUGQ_HOUSING_UNIT
    from pmedm_vb.data.address_counts import housing_units
    from pmedm_vb.data.pums import load_pums
    from pmedm_vb.data.variance import deviations, fetch_replicates

    geoids = inputs.block_groups["block_group_geoid"].astype(str).tolist()
    table = fetch_replicates(area, ["B25002"], geography="block group", geoids=geoids)
    table = table.xs("B25002_001", level="cell").reindex(geoids)
    if table["estimate"].isna().any():
        raise ValueError("B25002 is missing some of the PUMA's block groups")
    housing = load_pums(area, ["TYPEHUGQ", "TEN"], record_type="housing", replicate_weights=False)
    vacant = housing[(housing["puma_geoid"] == inputs.puma) & housing["TEN"].isna()
                     & (housing["TYPEHUGQ"] == TYPEHUGQ_HOUSING_UNIT)]
    return Addresses(housing_units(area, geoids), table["estimate"].to_numpy(float),
                     deviations(table), len(vacant),
                     float(pd.to_numeric(vacant["WGTP"]).sum()))


def apply_addresses(inputs: PMEDMInputs, heldout, folder: Path, error: float):
    """:meth:`Addresses.apply` with ``folder``'s addresses, and the held-out tables
    with a row for the vacant record."""
    inputs, sizes = Addresses.load(folder).apply(inputs, error)
    X = {level: sp.vstack([x, sp.csr_matrix((1, x.shape[1]))], format="csr")
         for level, x in heldout.X.items()}
    return inputs, dataclasses.replace(heldout, X=X), sizes
