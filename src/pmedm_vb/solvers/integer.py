"""Metropolis sampling of integer populations.

**Target.** A population is ``w``, a non-negative integer count for every
(block group, record) pair, summing to ``N``. Its generalised (Gibbs) posterior
is

.. math::

    \\pi(w) \\propto DM(w \\mid N, A q)\\,\\exp(-\\tfrac12 e' P e),
    \\qquad e = X'w - Y,

with ``DM`` the Dirichlet-multinomial whose expected counts are the base weights
``N q`` and whose concentration is ``A``, and ``P`` the precision of the
constraint errors. No multipliers appear, and nothing is rounded.

**Concentration.** ``DM`` inflates the multinomial's variance by
``(N + A) / (1 + A)``. :func:`default_concentration` sets that to ``N / n``, the
inflation implicit in PMEDM's ``n / N`` factor on the entropy; it is close to
``n``. Small ``A`` lets the constraints dominate; large ``A`` holds block groups
to the PUMA's composition.

**The error term** is the one of the hierarchy level the MAP uses
(:mod:`pmedm_vb.assemble.hierarchy`). There the multipliers of each
sum-to-zero group add up to zero, which is the same as leaving the error free in
the direction ``C_g`` (the group's indicator), so

.. math::

    P = \\lim_{t \\to \\infty} (\\Sigma + t C C')^{-1}
      = Q - Q B (I + B' Q B)^{-1} B' Q, \\qquad
    Q = D^{-1} - D^{-1} C (C' D^{-1} C)^{-1} C' D^{-1}

for ``Sigma = D + B B'``. Groups are disjoint, so ``C' D^{-1} C`` is diagonal
and, with ``d`` the diagonal of ``D``,

.. math::

    e'Pe = \\sum_r e_r^2 / d_r - \\sum_g s_g^2 / t_g - \\|u\\|^2,

``s_g`` the sum of ``e_r / d_r`` over group ``g``, ``t_g`` that of ``1 / d_r``,
and ``u = U'e`` of length 80. ``U'x`` is precomputed for every (block group,
record) pair, so a proposal costs its few nonzero rows plus 80 subtractions.

**Moves.** Take one household out at random and propose a replacement from the
Dirichlet-multinomial's own conditional given the others (a Polya urn): with
probability proportional to the number of others, a copy of one of them;
otherwise a fresh draw from ``q``. The base measure then cancels, and the move
is accepted with probability ``min(1, exp(-change in e'Pe / 2))``. A share
``within`` of proposals replaces the household by one in the same block group
(the same conditional, restricted to it), which leaves household counts alone;
the rest draw from the whole PUMA.

**Relabelling.** The base puts many copies of a few records in a block group, and
single replacements dissolve such a clump one household at a time. So a share
``relabel`` of proposals moves a whole clump at once: all ``k`` copies of record
``i`` in a block group become copies of record ``i'``, drawn from the records
most like ``i`` on the constraints (:func:`neighbours`) and absent from that
block group. Every clump is equally likely to be picked, and the reverse move
relabels the same ``k`` copies back, so the acceptance ratio is the target's
ratio times ``degree(i) / degree(i')``, the base's part of it being

.. math::

    \\frac{\\Gamma(a' + k)\\,\\Gamma(a)}{\\Gamma(a')\\,\\Gamma(a + k)},
    \\qquad a = A q_c, \\; a' = A q_{c'}.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from math import lgamma

import numba as nb
import numpy as np
import scipy.sparse as sp
from scipy.linalg import cholesky, solve_triangular

from pmedm_vb.assemble.hierarchy import Hierarchy
from pmedm_vb.assemble.inputs import PMEDMInputs


def default_concentration(n: int, N: float) -> float:
    """The ``A`` at which the base's variance is ``N / n`` times a multinomial's."""
    phi = N / n
    return (N - phi) / (phi - 1.0)


@dataclass
class IntegerModel:
    """The posterior's fixed parts, laid out for the sampler.

    A *cell* is a (block group, record) pair, numbered ``zone * n_units + unit``.
    Rows are the hierarchy's extended constraints: tract and block group rows,
    then the PUMA rows.
    """

    n_zones: int
    n_units: int
    N: int
    concentration: float
    q: np.ndarray          # (cells,) base probabilities
    y: np.ndarray          # (rows,) targets
    inv_d: np.ndarray      # (rows,) 1 / diagonal of D
    group: np.ndarray      # (rows,) sum-to-zero group, -1 for none
    inv_t: np.ndarray      # (groups,) 1 / t_g
    U: np.ndarray          # (rows, rank)
    indptr: np.ndarray     # each cell's nonzero rows ...
    indices: np.ndarray
    data: np.ndarray       # ... and its loadings on them
    cell_u: np.ndarray     # (cells, rank) U'x for each cell

    @classmethod
    def build(cls, inputs: PMEDMInputs, *, alpha: float, hierarchy: str,
              taper: str | None = None, variance_floor=None,
              concentration: float | None = None, count_error: float = 0.0,
              targets: np.ndarray | None = None) -> "IntegerModel":
        """``alpha``, ``hierarchy``, ``taper`` and ``variance_floor`` as in
        :func:`~pmedm_vb.solvers.map_dual.solve_map`.

        ``count_error`` adds model error that grows with the cell: variance
        ``count_error**2`` times the row's target, on top of the hierarchy's
        constant ``tau^2``. ``targets`` replaces the published values.
        """
        h = Hierarchy.build(inputs, hierarchy, alpha=alpha, taper=taper,
                            variance_floor=variance_floor)
        if hierarchy.startswith("nullspace") or getattr(h, "cap", None) or h.tweedie is not None:
            raise ValueError(f"the integer sampler does not support hierarchy {hierarchy!r}")
        sigma = h.sigma(inputs, alpha, taper, variance_floor)
        if sigma.is_tapered:
            raise ValueError("the integer sampler needs the untapered Sigma (taper=None)")

        y = (h.targets_ext if targets is None else np.asarray(targets)).astype(float)
        inv_d = 1.0 / (sigma.d + count_error**2 * np.maximum(y, 0.0))
        group = np.full(h.size, -1)
        group[: h.group.size] = h.group
        grouped = np.flatnonzero(group >= 0)
        t = np.bincount(group[grouped], weights=inv_d[grouped])

        def apply_q(x):
            """``Q x``: remove each group's weighted mean, then divide by ``d``."""
            out = inv_d[:, None] * x
            sums = np.zeros((t.size, x.shape[1]))
            np.add.at(sums, group[grouped], out[grouped])
            out[grouped] -= inv_d[grouped, None] * (sums / t[:, None])[group[grouped]]
            return out

        if sigma.b is None:  # alpha = 1: no low-rank part
            U = np.zeros((h.size, 1))
        else:
            QB = apply_q(sigma.b)
            L = cholesky(np.eye(QB.shape[1]) + sigma.b.T @ QB, lower=True)
            U = solve_triangular(L, QB.T, lower=True).T

        X = cell_rows(inputs, h)
        N = int(round(inputs.N))
        return cls(
            n_zones=inputs.n_zones, n_units=inputs.n_units, N=N,
            concentration=(default_concentration(inputs.n, inputs.N)
                           if concentration is None else float(concentration)),
            q=inputs.q.ravel() / inputs.q.sum(), y=y,
            inv_d=inv_d, group=group, inv_t=1.0 / t, U=U,
            indptr=X.indptr.astype(np.int64), indices=X.indices.astype(np.int64),
            data=X.data.astype(float), cell_u=np.asarray(X @ U),
        )

    @property
    def n_free(self) -> int:
        """Rank of ``P``: the rows less one free direction per group."""
        return self.y.size - self.inv_t.size

    @property
    def X(self) -> sp.csr_matrix:
        """``(cells, rows)`` loadings."""
        return sp.csr_matrix((self.data, self.indices, self.indptr),
                             shape=(self.q.size, self.y.size))

    @property
    def rows(self) -> tuple:
        """What the compiled loops need to price a change in ``e'Pe``."""
        return (self.indptr, self.indices, self.data, self.inv_d, self.group, self.inv_t,
                self.U, self.cell_u)

    def errors(self, w: np.ndarray) -> np.ndarray:
        """``e = X'w - Y`` for a ``(cells,)`` population."""
        return self.X.T @ w - self.y

    def quadratic(self, e: np.ndarray) -> float:
        """``e'Pe``."""
        s = _group_sums(e, self.inv_d, self.group, self.inv_t.size)
        u = self.U.T @ e
        return float((e * e * self.inv_d).sum() - (s * s * self.inv_t).sum() - u @ u)


def cell_rows(inputs: PMEDMInputs, h) -> sp.csr_matrix:
    """``(cells, extended rows)`` loadings: what one household like record ``i`` in
    block group ``z`` adds to each constraint of the hierarchy."""
    n_tracts, c_t = inputs.Y_T.shape
    n_zones, c_b = inputs.Y_B.shape
    split = inputs.Y_T.size
    row_cell = h.row_cell if h.is_collapsed else np.arange(h.m)
    X_T, X_B = sp.csr_matrix(inputs.X_T), sp.csr_matrix(inputs.X_B)
    zone_tract = inputs.zone_tracts()

    def relabel(X, new):
        """``X`` with column ``k`` moved to ``new[k]``; ``-1`` drops the column and
        columns sharing a label are summed."""
        keep = np.flatnonzero(new >= 0)
        move = sp.csr_matrix((np.ones(keep.size), (keep, new[keep])), shape=(new.size, h.size))
        return X @ move

    # Tract row k * n_tracts + t; block group row split + k * n_zones + z.
    puma_part = 0
    if h.n_puma:
        index = h.puma_of_row[np.arange(c_t) * n_tracts]
        puma_part = relabel(X_T, np.where(index >= 0, h.m + index, -1))
    blocks = []
    for z in range(n_zones):
        tract = row_cell[np.arange(c_t) * n_tracts + zone_tract[z]]
        own = row_cell[split + np.arange(c_b) * n_zones + z]
        blocks.append(relabel(X_T, tract) + relabel(X_B, own) + puma_part)
    out = sp.vstack(blocks, format="csr")
    out.sum_duplicates()
    out.eliminate_zeros()
    return out


def neighbours(model: IntegerModel, size: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """``(indptr, indices)`` of a symmetric graph joining each record to the
    ``size`` records nearest it, by the squared difference in what they add to
    the constraints, each over its ``d``, averaged over block groups. Symmetric,
    so that a relabelling can always be undone."""
    n_units, X = model.n_units, model.X
    distance = np.zeros((n_units, n_units))
    root = sp.diags(np.sqrt(model.inv_d))
    for z in range(model.n_zones):
        rows = X[z * n_units:(z + 1) * n_units] @ root
        inner = (rows @ rows.T).toarray()
        norm = np.diag(inner)
        distance += norm[:, None] + norm[None, :] - 2.0 * inner
    np.fill_diagonal(distance, np.inf)
    size = min(size, n_units - 1)
    nearest = np.argpartition(distance, size - 1, axis=1)[:, :size]
    graph = sp.csr_matrix((np.ones(nearest.size), nearest.ravel(),
                           np.arange(n_units + 1) * size), shape=(n_units, n_units))
    graph = (graph + graph.T).tocsr()
    return graph.indptr.astype(np.int64), graph.indices.astype(np.int64)


@dataclass
class IntegerChain:
    """One chain's output. ``draws`` is ``(kept, N)``: each kept population as the
    sorted cell numbers of its households; :meth:`population` tabulates one."""

    draws: np.ndarray
    quadratic: np.ndarray      # (sweeps,) e'Pe after each sweep
    occupied: np.ndarray       # (sweeps,) cells with at least one household
    accepted: np.ndarray       # acceptance rate: PUMA-wide, within block group, relabelling
    seconds: float

    def population(self, k: int, model: IntegerModel) -> np.ndarray:
        """Kept draw ``k`` as ``(zones, units)`` integer counts."""
        w = np.bincount(self.draws[k], minlength=model.q.size)
        return w.reshape(model.n_zones, model.n_units)


def sample_integer(model: IntegerModel, start: np.ndarray, *, sweeps: int, thin: int,
                   seed: int, within: float = 0.8, relabel: float = 0.5) -> IntegerChain:
    """Run one chain of ``sweeps`` sweeps, a sweep being ``N`` proposals.

    Parameters
    ----------
    start:
        ``(cells,)`` or ``(zones, units)`` non-negative weights; the chain starts
        from one multinomial draw of ``N`` households from them.
    thin:
        Keep the population after every ``thin``-th sweep.
    within:
        Share of single replacements that stay in the household's block group.
    relabel:
        Share of proposals that relabel a clump.
    """
    if not 0.0 <= within < 1.0 or not 0.0 <= relabel < 1.0:
        raise ValueError(f"within and relabel must be in [0, 1), got {within}, {relabel}")
    rng = np.random.default_rng(seed)
    cells = starting_population(model, start, rng)
    near_ptr, near = (neighbours(model) if relabel > 0.0
                      else (np.zeros(1, np.int64), np.zeros(1, np.int64)))
    tick = time.perf_counter()
    draws, quadratic, occupied, accepted = _run(
        cells, model.n_zones, model.n_units, model.concentration,
        model.q, np.cumsum(model.q), model.y, model.rows, near_ptr, near, sweeps, thin, within, relabel, int(rng.integers(2**31)),
    )
    return IntegerChain(draws=draws, quadratic=quadratic, occupied=occupied,
                        accepted=accepted, seconds=time.perf_counter() - tick)


def starting_population(model: IntegerModel, start: np.ndarray, rng) -> np.ndarray:
    """``(N,)`` cell numbers: one multinomial draw of ``N`` households from ``start``."""
    p = np.clip(np.asarray(start, dtype=float).ravel(), 0.0, None)
    return np.repeat(np.arange(p.size), rng.multinomial(model.N, p / p.sum()))


# -- compiled loops ----------------------------------------------------------
# ``rows`` is IntegerModel.rows. ``state`` is (e, s, u): the errors, their group
# sums and U'e. ``scratch`` holds one proposal's changes, zeroed after each.


@nb.njit(cache=True)
def _group_sums(e, inv_d, group, n_groups):
    s = np.zeros(n_groups)
    for r in range(e.size):
        if group[r] >= 0:
            s[group[r]] += e[r] * inv_d[r]
    return s


@nb.njit(cache=True, fastmath=True)
def _low_rank_change(u, new, old, copies):
    """``||u + copies * (new - old)||^2 - ||u||^2``."""
    total = 0.0
    for k in range(u.size):
        step = copies * (new[k] - old[k])
        total += step * (2.0 * u[k] + step)
    return total


@nb.njit(cache=True)
def _state(count, y, rows):
    indptr, indices, data, inv_d, group, inv_t, U, _ = rows
    e = -y.copy()
    for c in range(count.size):
        if count[c]:
            for i in range(indptr[c], indptr[c + 1]):
                e[indices[i]] += count[c] * data[i]
    u = np.zeros(U.shape[1])
    for r in range(e.size):
        for k in range(u.size):
            u[k] += U[r, k] * e[r]
    return e, _group_sums(e, inv_d, group, inv_t.size), u


@nb.njit(cache=True)
def _quadratic(state, rows):
    _, _, _, inv_d, _, inv_t, _, _ = rows
    e, s, u = state
    value = 0.0
    for r in range(e.size):
        value += e[r] * e[r] * inv_d[r]
    for g in range(inv_t.size):
        value -= s[g] * s[g] * inv_t[g]
    for k in range(u.size):
        value -= u[k] * u[k]
    return value


@nb.njit(cache=True)
def _scratch(n_rows, n_groups):
    return (np.zeros(n_rows), np.empty(n_rows, np.int64), np.zeros(n_rows, np.bool_),
            np.zeros(n_groups), np.empty(n_groups, np.int64), np.zeros(n_groups, np.bool_))


@nb.njit(cache=True)
def _price(old, new, copies, state, rows, scratch):
    """The change in ``e'Pe`` when ``copies`` households move from cell ``old`` to
    ``new``, and how many rows and groups it touches (left in ``scratch``)."""
    indptr, indices, data, inv_d, group, inv_t, _, cell_u = rows
    e, s, u = state
    change, touched, seen, change_s, touched_g, seen_g = scratch
    n_touched = 0
    for c, sign in ((old, -float(copies)), (new, float(copies))):
        for i in range(indptr[c], indptr[c + 1]):
            r = indices[i]
            if not seen[r]:
                seen[r] = True
                touched[n_touched] = r
                n_touched += 1
            change[r] += sign * data[i]
    delta = 0.0
    n_groups = 0
    for i in range(n_touched):
        r = touched[i]
        x = change[r]
        if x == 0.0:
            continue
        delta += x * (2.0 * e[r] + x) * inv_d[r]
        g = group[r]
        if g >= 0:
            if not seen_g[g]:
                seen_g[g] = True
                touched_g[n_groups] = g
                n_groups += 1
            change_s[g] += x * inv_d[r]
    for i in range(n_groups):
        g = touched_g[i]
        delta -= change_s[g] * (2.0 * s[g] + change_s[g]) * inv_t[g]
    return delta - _low_rank_change(u, cell_u[new], cell_u[old], copies), n_touched, n_groups


@nb.njit(cache=True)
def _settle(accept, old, new, copies, n_touched, n_groups, state, rows, scratch):
    """Add the priced change to ``state`` if accepted; clear ``scratch`` either way."""
    cell_u = rows[7]
    e, s, u = state
    change, touched, seen, change_s, touched_g, seen_g = scratch
    if accept:
        for k in range(u.size):
            u[k] += copies * (cell_u[new, k] - cell_u[old, k])
    for i in range(n_touched):
        r = touched[i]
        if accept:
            e[r] += change[r]
        change[r] = 0.0
        seen[r] = False
    for i in range(n_groups):
        g = touched_g[i]
        if accept:
            s[g] += change_s[g]
        change_s[g] = 0.0
        seen_g[g] = False


@nb.njit(cache=True)
def _run(cells, n_zones, n_units, concentration, q, cum_q, y, rows, near_ptr, near, sweeps, thin, within, relabel, seed):
    np.random.seed(seed)
    N = cells.size
    count = np.zeros(n_zones * n_units, np.int64)
    # Households of each block group: members[z, :size[z]], and each one's place there.
    members = np.empty((n_zones, N), np.int32)
    size = np.zeros(n_zones, np.int64)
    place = np.empty(N, np.int64)
    for j in range(N):
        z = cells[j] // n_units
        members[z, size[z]] = j
        place[j] = size[z]
        size[z] += 1
        count[cells[j]] += 1
    occupied_now = 0
    for c in range(count.size):
        occupied_now += count[c] > 0
    # Base probability up to and within each block group.
    before = np.zeros(n_zones + 1)
    for z in range(n_zones):
        before[z + 1] = cum_q[(z + 1) * n_units - 1]
    total_q = before[n_zones]

    scratch = _scratch(y.size, rows[5].size)
    kept = sweeps // thin
    draws = np.empty((kept, N), np.int32)
    quadratic, occupied = np.empty(sweeps), np.empty(sweeps, np.int64)
    accepted, proposed = np.zeros(3), np.zeros(3)

    for sweep in range(sweeps):
        # Recomputed each sweep, so rounding cannot build up.
        state = _state(count, y, rows)
        for _ in range(N):
            j = np.random.randint(N)
            old = cells[j]
            z = old // n_units
            copies, log_base = 1, 0.0
            if np.random.random() < relabel:
                kind = 2
                copies = count[old]
                if np.random.random() * copies >= 1.0:  # so every clump is equally likely
                    continue
                i_old = old - z * n_units
                degree = near_ptr[i_old + 1] - near_ptr[i_old]
                i_new = near[near_ptr[i_old] + np.random.randint(degree)]
                new = z * n_units + i_new
                proposed[kind] += 1
                a_old, a_new = concentration * q[old], concentration * q[new]
                if count[new] > 0 or a_new <= 0.0 or a_old <= 0.0:
                    continue
                log_base = (lgamma(a_new + copies) - lgamma(a_new) + lgamma(a_old)
                            - lgamma(a_old + copies)
                            + np.log(degree / (near_ptr[i_new + 1] - near_ptr[i_new])))
            else:
                local = np.random.random() < within
                kind = int(local)
                if local:
                    others = size[z] - 1
                    a = concentration * (before[z + 1] - before[z]) / total_q
                else:
                    others = N - 1
                    a = concentration
                if np.random.random() * (others + a) < others:  # copy another household
                    pick = np.random.randint(others)
                    if local:
                        pick += pick >= place[j]
                        new = cells[members[z, pick]]
                    else:
                        pick += pick >= j
                        new = cells[pick]
                else:  # a fresh draw from the base weights
                    low, high = (before[z], before[z + 1]) if local else (0.0, total_q)
                    new = np.searchsorted(cum_q, low + np.random.random() * (high - low),
                                          side="right")
                    new = min(new, count.size - 1)
                    if local:
                        new = min(max(new, z * n_units), (z + 1) * n_units - 1)
                proposed[kind] += 1
                if new == old:
                    accepted[kind] += 1
                    continue

            delta, n_touched, n_groups = _price(old, new, copies, state, rows, scratch)
            accept = np.log(np.random.random()) < log_base - 0.5 * delta
            _settle(accept, old, new, copies, n_touched, n_groups, state, rows, scratch)
            if accept:
                accepted[kind] += 1
                if copies > 1:  # the other copies stay in this block group
                    for i in range(size[z]):
                        if cells[members[z, i]] == old:
                            cells[members[z, i]] = new
                count[old] -= copies
                occupied_now -= count[old] == 0
                occupied_now += count[new] == 0
                count[new] += copies
                cells[j] = new
                z_new = new // n_units
                if z_new != z:
                    size[z] -= 1
                    last = members[z, size[z]]
                    members[z, place[j]] = last
                    place[last] = place[j]
                    members[z_new, size[z_new]] = j
                    place[j] = size[z_new]
                    size[z_new] += 1

        quadratic[sweep] = _quadratic(state, rows)
        occupied[sweep] = occupied_now
        if (sweep + 1) % thin == 0:
            draws[(sweep + 1) // thin - 1] = np.sort(cells)
    return draws, quadratic, occupied, accepted / np.maximum(proposed, 1.0)
