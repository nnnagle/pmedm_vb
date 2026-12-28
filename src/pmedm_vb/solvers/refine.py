"""Whole-number populations near ``w(lambda)``, and short runs of household swaps from them.

:func:`round_near` turns fractional weights into a population whose every count is one of
the two whole numbers around its expected value, and equals it on average. It is systematic
sampling along the cells: block groups in order, and within each the records in the leaf
order of a clustering on what they add to the constraints. A household rounded up is thus
made up for by a similar one, usually in the same block group, so the population's tables
stay closer to those of the weights than a multinomial draw's.

:func:`swap_path` takes a population through household replacements that leave
:mod:`pmedm_vb.solvers.integer`'s posterior invariant: PMEDM's primal misfit
``e'Pe / 2``, with a Dirichlet-multinomial in place of its entropy term. (On whole numbers
the entropy term itself, times ``n / N``, all but removes the base weights.) A short run is a
refinement of its start and not a draw from that posterior.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage

from pmedm_vb.assemble.inputs import PMEDMInputs
from pmedm_vb.solvers.integer import IntegerModel, _run


def record_order(inputs: PMEDMInputs) -> np.ndarray:
    """The survey records, similar ones next to each other: Ward clustering on their
    loadings, each column in standard deviations."""
    import scipy.sparse as sp

    x = sp.hstack([inputs.X_T, inputs.X_B]).toarray().astype(float)
    sd = x.std(axis=0)
    return leaves_list(linkage(x[:, sd > 0] / sd[sd > 0], method="ward"))


def round_near(weights: np.ndarray, N: int, order: np.ndarray, rng) -> np.ndarray:
    """``(N,)`` cell numbers of a population rounded from ``(zones, units)`` weights."""
    zones, units = weights.shape
    cells = (np.arange(zones)[:, None] * units + order[None, :]).ravel()
    reached = np.cumsum(weights.ravel()[cells])
    reached *= N / reached[-1]
    picked = np.searchsorted(reached, np.arange(N) + rng.random(), side="right")
    return cells[np.minimum(picked, cells.size - 1)]


def swap_path(model: IntegerModel, cells: np.ndarray, sweeps: Sequence[int], *,
              within: float = 0.8, seed: int = 0) -> list[np.ndarray]:
    """The population after each of the increasing numbers of ``sweeps``, a sweep being
    ``N`` proposals. A share ``within`` of them stay in the household's block group."""
    rng = np.random.default_rng(seed)
    cells, cumulative = np.array(cells, dtype=np.int64), np.cumsum(model.q)
    none = np.zeros(1, np.int64)
    out, done = [], 0
    for total in sweeps:
        draws, *_ = _run(cells, model.n_zones, model.n_units, model.concentration, model.q,
                         cumulative, model.y, model.rows, none, none, total - done, total - done,
                         within, 0.0, int(rng.integers(2**31)))
        cells, done = draws[-1].astype(np.int64), total
        out.append(cells.copy())
    return out
