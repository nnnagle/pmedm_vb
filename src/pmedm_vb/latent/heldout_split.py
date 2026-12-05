"""The held-out split of ``PLAN_latent_step6.md`` §25 (version 18): the
choosing set B1 and the scoring set B2, enlarged with step 1's added tables,
and SBG-M's model-true truth.

**The split.** Each held-out table has a set (``"B1"`` chooses ``(c, τ)``,
``"B2"`` scores) and a relation to the fitted variables (``near``,
``related``, ``less``, ``tract``; a judgement made in §25). Step 1's added
tables (:data:`pmedm_vb.embed.tables.TABLES`) enter only where the Census
publishes variance replicate files for them at the levels used (block group
and tract, or tract alone for the tract-only tables; checked against the
2024 5-year directory listings, §25's amendment): the others' published
variances would not come from the replicates the other tables use.

**Added tables' inputs.** :func:`added_tables` builds them at block group and
tract (a table published at block group) or tract alone; their held-out
values come from :func:`~pmedm_vb.assemble.heldout.build_heldout` and their
statewide contributions from :func:`added_contributions`, both by the code
the default held-out tables use. :func:`merge_heldout` and
:func:`merge_contributions` append them to the default ones.

**SBG-M's truth** (:func:`draw_truth_model`; §25 item 2, derived here from
the model): per block group ``u_b ~ N(0, τ² I_K)``,
``p_bi ∝ exp(base_i + g_i'u_b)`` over the PUMA's records
(``base_i = log b_i + h_i'θ_P``), and
``C_b ~ DirMult(N_b, κ (N_b/N_A) p_b)``: the model's ``DirMult(N_A, κ q)``
restricted to block group ``b`` given its total (the Dirichlet's
aggregation property), over the PUMA's own records only.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp

#: Held-out table -> (set, relation to the fitted variables).
SPLIT: dict[str, tuple[str, str]] = {
    # near: crosses or margins of fitted variables
    "B23025": ("B1", "near"),
    "C17002": ("B2", "near"),
    **{f"B17010{s}": ("B2", "near") for s in "ABCDEFGHI"},
    # related: close correlates
    "B25044": ("B1", "related"),
    "B12001": ("B1", "related"),
    "B25014": ("B1", "related"),
    "B25075": ("B1", "related"),
    "B25070": ("B1", "related"),
    "B27010": ("B1", "related"),
    "B15002": ("B2", "related"),
    "C24030": ("B2", "related"),
    "B11005": ("B2", "related"),
    "B25091": ("B2", "related"),
    "B25063": ("B2", "related"),
    "B08303": ("B2", "related"),
    # less related
    "B25040": ("B1", "less"),
    # tract only
    "B09019": ("B1", "tract"),
    "B18101": ("B1", "tract"),
    "B14001": ("B2", "tract"),
    "B05002": ("B2", "tract"),
    "B07003": ("B2", "tract"),
}

#: The default held-out tables (``assemble.constraints.HELDOUT_RELATION``).
DEFAULT_HELDOUT = ("B25044", "C17002", "C24030", "B12001", "B15002", "B25040",
                   *(f"B17010{s}" for s in "ABCDEFGHI"))

#: Step 1's added tables that join the held-out set (§25, replicate files only).
ADDED = tuple(t for t in SPLIT if t not in DEFAULT_HELDOUT)


def held_set(table: str) -> str:
    """``"B1"`` or ``"B2"``; a held-out table not in :data:`SPLIT` scores (B2)."""
    return SPLIT.get(table, ("B2", ""))[0]


def relation(table: str) -> str:
    return SPLIT.get(table, ("B2", "unknown"))[1]


def added_tables(tables: Sequence[str] = ADDED) -> list:
    """The added tables as constraint specifications: block group and tract
    for a table published at block group, tract alone otherwise."""
    from pmedm_vb.embed.tables import TABLES

    out = []
    for table in tables:
        spec = TABLES[table]
        levels = ("block group", "tract") if spec.published_at == "block group" else ("tract",)
        for level in levels:
            built = spec.build(geography=level)
            if built.table != table or built.geography != level:
                raise ValueError(f"{table}: built {built.table} at {built.geography}")
            out.append(built)
    return out


def added_contributions(area, serial: pd.Index, tables: Sequence):
    """``T`` over the statewide units for ``tables`` (held-out cells), rows in
    ``serial``'s order, as :func:`~pmedm_vb.latent.atoms.build_contributions`
    builds the default held-out block."""
    from pmedm_vb.assemble.design import build_attribute_matrix
    from pmedm_vb.assemble.households import build_units, person_counts
    from pmedm_vb.latent.atoms import Contributions

    frame = build_units(area, None, list(tables))
    rows = frame.units.index.get_indexer(serial)
    if (rows < 0).any() or frame.n_units != len(serial):
        raise ValueError(f"the units built ({frame.n_units:,}) are not the atoms "
                         f"({len(serial):,}; {int((rows < 0).sum())} not found)")
    blocks, names, level, kind = [], [], [], []
    for lev in ("tract", "block group"):
        for table in [t for t in tables if t.geography == lev]:
            matrix, labels = build_attribute_matrix(person_counts(frame, [table]))
            blocks.append(matrix[rows])
            names += [f"{lev}:heldout:{label}" for label in labels]
            level += [lev] * len(labels)
            kind += ["heldout"] * len(labels)
    return Contributions(T=sp.hstack(blocks).tocsr(), names=names, level=np.array(level),
                         kind=np.array(kind), serial=pd.Index(serial))


def merge_contributions(a, b):
    """``b``'s columns appended to ``a``'s (same rows)."""
    from pmedm_vb.latent.atoms import Contributions

    if a.serial is not None and b.serial is not None and not a.serial.equals(b.serial):
        raise ValueError("the contributions' rows differ")
    clash = set(a.names) & set(b.names)
    if clash:
        raise ValueError(f"columns in both: {sorted(clash)[:5]}")
    return Contributions(T=sp.hstack([a.T, b.T]).tocsr(), names=[*a.names, *b.names],
                         level=np.concatenate([a.level, b.level]),
                         kind=np.concatenate([a.kind, b.kind]), serial=a.serial)


def merge_heldout(a, b):
    """``b``'s held-out columns appended to ``a``'s, per level."""
    from pmedm_vb.assemble.heldout import LEVELS, HeldOut

    X, Y, v, names = {}, {}, {}, {}
    for level in LEVELS:
        clash = set(a.names[level]) & set(b.names[level])
        if clash:
            raise ValueError(f"{level}: columns in both: {sorted(clash)[:5]}")
        X[level] = sp.hstack([a.X[level], b.X[level]]).tocsr()
        Y[level] = np.hstack([a.Y[level], b.Y[level]])
        v[level] = np.hstack([a.v[level], b.v[level]])
        names[level] = [*a.names[level], *b.names[level]]
    return HeldOut(X=X, Y=Y, v=v, names=names)


def draw_truth_model(base: np.ndarray, G: np.ndarray, tau: float, kappa: float,
                     N: np.ndarray, rng: np.random.Generator):
    """SBG-M's realized population (module notes): ``base`` and ``G`` over the
    PUMA's records (``(R,)``, ``(R, K)``), ``N`` the block groups' units.
    Returns an :class:`~pmedm_vb.latent.block_groups.AllocationTruth` and the
    deviations ``U`` (``B × K``)."""
    from pmedm_vb.latent.block_groups import AllocationTruth

    base = np.asarray(base, float)
    G = np.asarray(G, float)
    N = np.asarray(N, dtype=np.int64)
    if G.shape[0] != base.size:
        raise ValueError("base and G must have one row per record")
    N_A = float(N.sum())
    U = rng.normal(0.0, tau, size=(N.size, G.shape[1]))
    counts = np.zeros((N.size, base.size), dtype=np.int64)
    for b in range(N.size):
        if N[b] == 0:
            continue
        eta = base + G @ U[b]
        eta -= eta.max()
        p = np.exp(eta)
        p /= p.sum()
        alpha = kappa * (N[b] / N_A) * p
        g = rng.gamma(np.maximum(alpha, 1e-300))
        total = g.sum()
        if not total > 0:
            raise ValueError(f"block group {b}: the Dirichlet draw underflowed")
        counts[b] = rng.multinomial(int(N[b]), g / total)
    return AllocationTruth(counts=counts, N=N.copy()), U


__all__ = ["ADDED", "DEFAULT_HELDOUT", "SPLIT", "added_contributions", "added_tables",
           "draw_truth_model", "held_set", "merge_contributions", "merge_heldout", "relation"]
