"""Integer populations from the paper's posterior over the multipliers, on a CPU.

The posterior is ``exp(-n f(xi))``, with ``f`` the dual objective of
:func:`~pmedm_vb.solvers.base.dual_state` under a hierarchy. It is the target of
:mod:`~pmedm_vb.solvers.mcmc`, sampled here with numpy instead of torch. Each
draw of ``xi`` gives weights ``p(xi)``, and each integer population is one
multinomial draw of ``N`` households from them (:func:`draw_populations`).

This is not the posterior of :mod:`~pmedm_vb.solvers.integer` or
:mod:`~pmedm_vb.solvers.latent`, whose populations are drawn given the published
values directly. Here a population is tied to the published tables only through
``p(xi)``, so it reproduces them more loosely. ``sweeps`` moves each population
towards the tables, by the household replacements of
:mod:`~pmedm_vb.solvers.latent` with ``p(xi)`` held fixed.

**Sampler.** Newton's method finds the mode. Several HMC chains then run side by
side in coordinates whitened by the curvature of ``n f``, first at the mode and
then averaged over the chains' own states at the end of each warmup round. The
curvature is block diagonal by tract apart from a low-rank part: the rows every
tract shares, sum-to-zero groups that cross tracts, the low-rank part of
``Sigma`` and the mean's outer product. :class:`Whitening` stores it that way.

**Known sizes.** With :class:`~pmedm_vb.assemble.addresses.Sizes`, ``p(xi)`` is
normalised within each block group's housing units and within the PUMA's group
quarters residents, each scaled to its known share of ``N``. ``n f`` is then the
objective for a survey with those strata, and ``xi`` moves only the make-up of a
block group, not how many addresses it has.

**Sample correlations.** 80 replicates give a ``Sigma`` of rank 80, which ``alpha``
shrinks towards its diagonal. With ``first_stage`` weights it is shrunk instead
towards the published variances with the correlations that a simple random sample of
households has: those of ``X' diag(p) X - u u'`` at these weights ``p``
(:class:`SampleCorrelations`). Households appear in many cells at once, and this is
the part of the survey error's correlation that comes from it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.linalg import cholesky, eigh, qr, solve_triangular

from pmedm_vb.assemble.inputs import PMEDMInputs
from pmedm_vb.progress import logger
from pmedm_vb.solvers.integer import IntegerModel, starting_population
from pmedm_vb.solvers.latent import _swap
from pmedm_vb.solvers.seeded import category_rows

#: Trajectory length in whitened units, the acceptance rate warmup aims at, and
#: the most leapfrog steps in one trajectory.
TRAJECTORY, TARGET, MAX_STEPS = np.pi / 2, 0.8, 100
#: Spread of the starting points around the mode, in whitened units. Much wider
#: ones can give one household most of the population, and HMC leaves them slowly.
START_SPREAD = 0.2
#: Low-rank directions whose curvature is within this share of 1 are left alone.
NEGLIGIBLE = 0.02


class DualPosterior:
    """``n f(xi)``, its gradient and its curvature.

    ``hierarchy`` is a :class:`~pmedm_vb.assemble.hierarchy.Hierarchy` other than
    ``"none"``; ``targets`` replaces its published values. ``sizes`` fixes each
    block group's housing units. ``first_stage``, ``(zones, units)`` weights, sets
    the correlations ``Sigma`` is shrunk towards; ``None`` is a diagonal.
    """

    def __init__(self, inputs: PMEDMInputs, hierarchy, *, alpha: float, taper: str | None = None,
                 variance_floor=None, targets: np.ndarray | None = None, sizes=None,
                 first_stage: np.ndarray | None = None) -> None:
        h = hierarchy
        if h.is_trivial or getattr(h, "cap", None) or h.tweedie is not None:
            raise ValueError("the dual sampler needs a hierarchy, without a cap or Tweedie rows")
        sigma = h.sigma(inputs, alpha, taper, variance_floor)
        if sigma.is_tapered:
            raise ValueError("the dual sampler needs the untapered Sigma (taper=None)")
        self.n, self.N, self.n_zones = inputs.n, float(inputs.N), inputs.n_zones
        self.y = h.y_ext if targets is None else np.asarray(targets, dtype=float) / self.N
        self.c = self.n / self.N**2
        self.d = sigma.d
        self.b = np.zeros((h.size, 0)) if sigma.b is None else sigma.b
        self.size = h.size

        # Loadings through an orthonormal basis, since categories overlap heavily:
        # X = basis @ C over the categories some record carries.
        X = np.hstack([inputs.X_T.toarray(), inputs.X_B.toarray()]).astype(float)
        X = X[:, np.abs(X).sum(axis=0) > 0]
        left, size, right = np.linalg.svd(X, full_matrices=False)
        keep = size > 1e-9 * size[0]
        self.basis, self.C = left[:, keep], size[keep, None] * right[keep]
        self.rows = category_rows(inputs, h).tocsr()   # (zones * categories, rows)
        self.rows_T = self.rows.T.tocsr()
        self._basis32 = self.basis.T.astype(np.float32)
        self.sizes = sizes
        self.strata = []
        self.set_base(inputs.q)

        # The part of xi no weight depends on: each sum-to-zero group's mean.
        group = np.full(h.size, -1)
        group[: h.group.size] = h.group
        grouped = np.flatnonzero(group >= 0)
        members = np.bincount(group[grouped])
        self.null = sp.csr_matrix((1.0 / np.sqrt(members[group[grouped]]),
                                   (grouped, group[grouped])), shape=(h.size, members.size))
        self.null_T = self.null.T.tocsr()
        self._classify_rows(inputs.zone_tracts())
        self.sample = None
        if first_stage is not None:
            if first_stage.shape != inputs.q.shape:
                raise ValueError(f"first_stage is {first_stage.shape}, expected {inputs.q.shape}")
            self.sample = SampleCorrelations(self, first_stage / first_stage.sum(), sigma.v, alpha)
            self.d = self.d - self.sample.variance

    def set_base(self, q: np.ndarray) -> None:
        """Use the base weights ``q``, ``(zones, units)``."""
        with np.errstate(divide="ignore"):
            self.log_q = np.log(q)
        self._log_q32 = self.log_q.astype(np.float32)
        if self.sizes is not None:
            self.strata = self._strata(self.sizes)

    def _strata(self, sizes) -> list[tuple]:
        """The housing units, a stratum per block group, then the group quarters
        residents, one stratum: columns, axes a stratum spans, shares of ``N``, and
        the columns' base log weights and loadings in both precisions."""
        total = sizes.mean.sum() + sizes.group_quarters
        parts = []
        for columns, axes, share in (
                (np.flatnonzero(sizes.housing), (2,), sizes.mean / total),
                (np.flatnonzero(~sizes.housing), (1, 2), np.array([sizes.group_quarters / total]))):
            if columns.size and share.sum() > 0:
                parts.append((columns, axes, share, {
                    exact: (log_q[:, columns], np.ascontiguousarray(basis_T[:, columns]))
                    for exact, log_q, basis_T in ((True, self.log_q, self.basis.T),
                                                  (False, self._log_q32, self._basis32))}))
        if abs(sum(part[2].sum() for part in parts) - 1.0) > 1e-9:
            raise ValueError("there are group quarters residents but no record of one")
        return parts

    def _stratified(self, tilt: np.ndarray, exact: bool) -> tuple[np.ndarray, np.ndarray]:
        """The log normaliser, ``(chains,)``, and the zones' means in the basis."""
        log_total, mean = 0.0, 0.0
        for _, axes, share, loadings in self.strata:
            log_q, basis_T = loadings[exact]
            logits = log_q - np.matmul(tilt.astype(basis_T.dtype), basis_T)
            top = logits.max(axis=axes, keepdims=True)
            p = np.exp(logits - top)
            total = p.sum(axis=axes, keepdims=True, dtype=float)
            log_total = log_total + ((top + np.log(total))[:, :, 0] @ share)
            mean = mean + (np.matmul(p, basis_T.T).astype(float)
                           * (share[None, :, None] / total))
        return log_total, mean

    def _classify_rows(self, zone_tract: np.ndarray) -> None:
        """Give each row the one tract that uses it. ``blocks`` are the tracts' rows,
        then the rows that several use, then those that none does."""
        n_tracts = int(zone_tract.max()) + 1
        self.zone_tract = zone_tract
        row_tract = np.repeat(zone_tract, self.rows.shape[0] // self.n_zones)
        used = np.stack([np.asarray(abs(self.rows[row_tract == t]).sum(axis=0)).ravel() > 0
                         for t in range(n_tracts)])
        times = used.sum(axis=0)
        block = np.where(times == 1, used.argmax(axis=0), np.where(times > 1, n_tracts, n_tracts + 1))
        self.n_tracts = n_tracts
        self.blocks = [np.flatnonzero(block == k) for k in range(n_tracts + 2)]
        # Groups inside one block, and groups that cross blocks.
        entries = self.null.tocoo()
        low, high = np.full(self.null.shape[1], n_tracts + 2), np.full(self.null.shape[1], -1)
        np.minimum.at(low, entries.col, block[entries.row])
        np.maximum.at(high, entries.col, block[entries.row])
        self.null_in = self.null[:, np.flatnonzero(low == high)]
        self.null_cross = self.null[:, np.flatnonzero(low < high)]

    def remove_null(self, x: np.ndarray) -> np.ndarray:
        """Remove the groups' means from ``(rows, k)`` columns."""
        return x - self.null @ (self.null_T @ x)

    def _tilt(self, z: np.ndarray) -> np.ndarray:
        """``(chains, zones, rank)`` coefficients of the log weights' tilt."""
        by_category = (self.rows @ z).T.reshape(z.shape[1], self.n_zones, -1)
        return by_category @ self.C.T

    def weights(self, xi: np.ndarray) -> np.ndarray:
        """``p(xi)``, ``(zones, units)`` and summing to 1, for one ``(rows,)`` state."""
        z = self.remove_null(np.asarray(xi, dtype=float)[:, None])
        logits = self.log_q - self._tilt(z)[0] @ self.basis.T
        if self.sizes is None:
            p = np.exp(logits - logits.max())
            return p / p.sum()
        out = np.zeros_like(logits)
        for columns, axes, share, _ in self.strata:
            axes = tuple(a - 1 for a in axes)
            own = logits[:, columns]
            p = np.exp(own - own.max(axis=axes, keepdims=True))
            out[:, columns] = p * (share[:, None] / p.sum(axis=axes, keepdims=True))
        return out

    def potential(self, xi: np.ndarray, exact: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """``n f`` and its gradient at ``(rows, chains)`` states. The weights are in
        single precision unless ``exact``."""
        basis_T, log_q = ((self.basis.T, self.log_q) if exact else (self._basis32, self._log_q32))
        z = self.remove_null(xi)
        nu = xi - z
        if self.sizes is not None:
            log_total, mean = self._stratified(self._tilt(z), exact)
        else:
            logits = log_q - np.matmul(self._tilt(z).astype(basis_T.dtype), basis_T)
            top = logits.max(axis=(1, 2), keepdims=True)
            p = np.exp(logits - top)
            total = p.sum(axis=(1, 2), dtype=float)
            mean = np.matmul(p, basis_T.T).astype(float) / total[:, None, None]
            log_total = top[:, 0, 0] + np.log(total)
        u = self.rows_T @ (mean @ self.C).reshape(z.shape[1], -1).T
        sigma_z = self.d[:, None] * z + self.b @ (self.b.T @ z)
        if self.sample is not None:
            sigma_z += self.sample @ z
        f = self.y @ z + log_total + 0.5 * self.c * (z * sigma_z).sum(axis=0)
        gradient = self.n * (self.y[:, None] + self.c * sigma_z - u)
        return self.n * f + 0.5 * np.square(nu).sum(axis=0), self.remove_null(gradient) + nu

    def whitening(self, states: np.ndarray) -> "Whitening":
        """From the curvature of ``n f`` averaged over ``(rows, k)`` states."""
        return Whitening(Curvature(self, states))


def tract_blocks(post: DualPosterior, p: np.ndarray, sizes=None):
    """Yield ``X' diag(p) X`` one tract at a time, over the tract's own rows and then
    the shared ones, less the outer products of the means of any block group strata."""
    wide = post.blocks[post.n_tracts]
    categories = post.C.shape[1]
    for t in range(post.n_tracts):
        columns = np.concatenate([post.blocks[t], wide])
        total = np.zeros((columns.size, columns.size))
        for zone in np.flatnonzero(post.zone_tract == t):
            rows = post.rows[zone * categories:(zone + 1) * categories][:, columns].tocsc()
            hit = np.flatnonzero(np.diff(rows.indptr))
            R = (rows[:, hit].T @ post.C.T).T          # (rank, rows hit)
            weighted = post.basis.T @ (post.basis * p[zone][:, None])
            if sizes is not None and post.strata[0][2][zone] > 0:
                housing, _, share, _ = post.strata[0]
                own = p[zone, housing] @ post.basis[housing]
                weighted -= np.outer(own, own) / share[zone]
            total[np.ix_(hit, hit)] += R.T @ (weighted @ R)
        yield total


class SampleCorrelations:
    """``alpha D^(1/2) R D^(1/2)``: published variances ``D`` with the correlations
    ``R`` of a simple random sample of households from weights ``p``.

    Rows no household of ``p`` counts in are left out: they stay uncorrelated.
    """

    def __init__(self, post: DualPosterior, p: np.ndarray, v: np.ndarray, alpha: float) -> None:
        self.own = post.blocks[: post.n_tracts]
        self.shared = post.blocks[post.n_tracts]
        blocks = list(tract_blocks(post, p))
        mean = post.rows_T @ ((p @ post.basis) @ post.C).ravel()
        shared = sum(b[own.size:, own.size:] for own, b in zip(self.own, blocks))
        variance = np.zeros(post.size)
        for own, b in zip(self.own, blocks):
            variance[own] = np.diag(b)[: own.size]
        variance[self.shared] = np.diag(shared)
        # Rounding leaves tiny values where no weight is; those rows have no correlation.
        seen = variance > 1e-12
        variance = np.where(seen, variance - mean**2, 0.0)
        seen &= variance > 0
        scale = np.zeros(post.size)
        scale[seen] = np.sqrt(alpha * v[seen] / variance[seen])
        self.variance = np.where(seen, alpha * v, 0.0)
        self.mean = scale * mean
        #: Per tract, its own rows against its own and the shared ones.
        self.blocks = [scale[own, None] * b[: own.size]
                       * scale[np.concatenate([own, self.shared])]
                       for own, b in zip(self.own, blocks)]
        self.wide = scale[self.shared, None] * shared * scale[self.shared]

    def __matmul__(self, x: np.ndarray) -> np.ndarray:
        out = -np.outer(self.mean, self.mean @ x)
        out[self.shared] += self.wide @ x[self.shared]
        for own, block in zip(self.own, self.blocks):
            out[own] += block @ np.vstack([x[own], x[self.shared]])
            out[self.shared] += block[:, own.size:].T @ x[own]
        return out


class Curvature:
    """``A``: the second derivative of ``n f``, averaged over ``(rows, k)`` states."""

    def __init__(self, post: DualPosterior, states: np.ndarray) -> None:
        self.post = post
        k = states.shape[1]
        average = np.zeros((post.n_zones, post.basis.shape[0]))
        means = []
        for state in states.T:
            p = post.weights(state)
            average += p / k
            if post.sizes is None:
                means.append(post.rows_T @ ((p @ post.basis) @ post.C).ravel())
            else:   # the block groups' own means are inside the blocks
                for columns, axes, share, _ in post.strata:
                    if len(axes) == 2:
                        own = (p[:, columns] @ post.basis[columns]) @ post.C
                        means.append(post.rows_T @ own.ravel() / np.sqrt(share[0]))
        means = np.column_stack(means) if means else np.zeros((post.size, 0))
        self.means = post.remove_null(means) * np.sqrt(post.n / k)
        if post.sample is not None:   # its mean's outer product is subtracted too
            self.means = np.column_stack([
                self.means, post.remove_null(post.sample.mean[:, None]) * np.sqrt(post.n * post.c)])
        self.low = post.remove_null(post.b) * np.sqrt(post.n * post.c)
        self._blocks(average)

    def _blocks(self, average: np.ndarray) -> None:
        """``n X' diag(p) X`` and the sample correlations' part of ``Sigma``, less the outer products of the means of any block
        group strata, as one block per tract, over its own rows and then the shared
        ones; the shared rows' block; and ``n c d``."""
        post = self.post
        wide = post.blocks[post.n_tracts]
        self.diagonal = post.n * post.c * post.d
        self.wide = np.zeros((wide.size, wide.size))
        self.tracts = []
        for t, total in enumerate(tract_blocks(post, average, post.sizes)):
            total *= post.n
            if post.sample is not None:
                k, block = post.blocks[t].size, post.n * post.c * post.sample.blocks[t]
                total[:k] += block
                total[k:, :k] += block[:, k:].T
                if t == 0:
                    total[k:, k:] += post.n * post.c * post.sample.wide
            self.wide += total[post.blocks[t].size:, post.blocks[t].size:]
            self.tracts.append(total)

    def sparse_part(self, x: np.ndarray) -> np.ndarray:
        """The blocks and the diagonal times ``x``."""
        post, wide = self.post, self.post.blocks[self.post.n_tracts]
        out = self.diagonal[:, None] * x
        for own, A in zip(post.blocks, self.tracts):
            product = A @ np.vstack([x[own], x[wide]])
            out[own] += product[: own.size]
            out[wide] += product[own.size:]
        return out

    def inside(self, x: np.ndarray) -> np.ndarray:
        """The sparse part with only the groups inside blocks projected out."""
        null, null_T = self.post.null_in, self.post.null_in.T.tocsr()
        mean = null @ (null_T @ x)
        out = self.sparse_part(x - mean)
        return out - null @ (null_T @ out) + mean

    def __matmul__(self, x: np.ndarray) -> np.ndarray:
        """``A x``."""
        z = self.post.remove_null(x)
        return (self.post.remove_null(self.sparse_part(z)) + (x - z)
                + self.low @ (self.low.T @ x) - self.means @ (self.means.T @ x))


class Whitening:
    """``W`` with ``W A W' = I`` (nearly: see :data:`NEGLIGIBLE`), for a
    :class:`Curvature` ``A``.

    ``A = A0 + low rank``, ``A0`` block diagonal by :attr:`DualPosterior.blocks`.
    With ``A0 = L L'``, ``L^{-1} A L^{-T}`` is the identity outside a known space of
    small dimension, where its eigenvectors ``V`` and eigenvalues give
    ``W = (I + V diag(shrink) V') L^{-1}``.
    """

    def __init__(self, A: Curvature) -> None:
        self.post = post = A.post

        # A0: each block's own rows, with the groups inside it projected out.
        wide = post.blocks[post.n_tracts]
        self.inverse = []
        for t, own in enumerate(post.blocks):
            if t < post.n_tracts:
                block = A.tracts[t][: own.size, : own.size].copy()
            elif t == post.n_tracts:
                block = A.wide.copy()
            else:
                block = np.zeros((own.size, own.size))
            block[np.diag_indices(own.size)] += A.diagonal[own]
            inside = post.null_in[own]
            inside = inside[:, np.flatnonzero(np.asarray(abs(inside).sum(axis=0)).ravel())].toarray()
            for _ in range(2):  # both sides, the block being symmetric
                block = (block - inside @ (inside.T @ block)).T
            block += inside @ inside.T
            L = cholesky(block, lower=True)
            self.inverse.append(solve_triangular(L, np.eye(own.size), lower=True).astype(np.float32))

        # The space in which A differs from A0.
        cross = post.null_cross.toarray()
        shared = np.zeros((post.size, wide.size))
        shared[wide, np.arange(wide.size)] = 1.0
        ends = np.hstack([cross, shared])
        ends = np.hstack([ends, A.inside(ends), A.low, A.means])
        Q = qr(self._solve(ends), mode="economic")[0]
        core = Q.T @ self._solve(A @ self._solve_T(Q))
        value, vector = eigh(0.5 * (core + core.T))
        far = np.abs(value - 1.0) > NEGLIGIBLE
        self.V = (Q @ vector[:, far]).astype(np.float32)
        self.shrink = (1.0 / np.sqrt(value[far]) - 1.0).astype(np.float32)[:, None]

    def _solve(self, x: np.ndarray) -> np.ndarray:
        """``L^{-1} x``."""
        out = np.empty_like(x)
        for own, inverse in zip(self.post.blocks, self.inverse):
            out[own] = inverse @ x[own]
        return out

    def _solve_T(self, x: np.ndarray) -> np.ndarray:
        out = np.empty_like(x)
        for own, inverse in zip(self.post.blocks, self.inverse):
            out[own] = inverse.T @ x[own]
        return out

    def gradient(self, g: np.ndarray) -> np.ndarray:
        """``W g``."""
        x = self._solve(g.astype(np.float32))
        return x + self.V @ (self.shrink * (self.V.T @ x))

    def state(self, v: np.ndarray) -> np.ndarray:
        """``W' v``: a step in whitened units as a step in ``xi``."""
        v = v.astype(np.float32)
        return self._solve_T(v + self.V @ (self.shrink * (self.V.T @ v))).astype(float)


@dataclass
class DualChains:
    """What :func:`sample_dual` returns."""

    xi: np.ndarray            # (kept, chains, rows)
    mode: np.ndarray          # (rows,)
    accepted: float
    step: float
    seconds: float


def _conjugate_gradient(A: Curvature, W: Whitening, target: np.ndarray, *, iterations: int = 60,
                        tol: float = 1e-3) -> np.ndarray | None:
    """Solve ``A x = target`` for one column with ``W'W`` as the preconditioner, or
    return ``None`` if that takes more than ``iterations``."""
    x, r = np.zeros_like(target), target
    z = W.state(W.gradient(r))
    direction, size = z, float((r * z).sum())
    first = size
    for _ in range(iterations):
        product = A @ direction
        length = size / float((direction * product).sum())
        x, r = x + length * direction, r - length * product
        z = W.state(W.gradient(r))
        size, last = float((r * z).sum()), size
        if size <= tol**2 * first:
            return x
        direction = z + (size / last) * direction
    return None


def find_mode(post: DualPosterior, *, iterations: int = 60, tol: float = 1e-6) -> np.ndarray:
    """Damped Newton from ``xi = 0``, where the weights are the base weights."""
    x = np.zeros((post.size, 1))
    value, gradient = post.potential(x, exact=True)
    W = None
    for _ in range(iterations):
        A = Curvature(post, x)
        step = None if W is None else _conjugate_gradient(A, W, -gradient)
        if step is None:  # the last whitening is out of date
            W = Whitening(A)
            step = _conjugate_gradient(A, W, -gradient)
        if step is None:
            step = -W.state(W.gradient(gradient))
        decrement = -0.5 * float((gradient * step).sum())
        if decrement < tol:
            return x[:, 0]
        length = 1.0
        while True:
            new_value, new_gradient = post.potential(x + length * step, exact=True)
            if new_value[0] <= value[0] - 1e-4 * length * 2.0 * decrement:
                break
            length /= 2.0
            if length < 1e-8:
                logger.warning("mode: no further descent, Newton decrement %.2g", decrement)
                return x[:, 0]
        x, value, gradient = x + length * step, new_value, new_gradient
    logger.warning("mode: Newton decrement %.2g after %d iterations", decrement, iterations)
    return x[:, 0]


def _trajectories(post, W, x, count, step, rng, *, adapt, length):
    """``count`` HMC trajectories of every chain; returns the last states, the step
    size, every state and the mean acceptance."""
    kept, rates, steps = [], [], []
    value, gradient = post.potential(x)
    for i in range(count):
        n_steps = int(np.clip(round(length * rng.uniform(0.8, 1.2) / step), 1, MAX_STEPS))
        eps = step * rng.uniform(0.9, 1.1)
        momentum = rng.standard_normal(x.shape)
        energy = value + 0.5 * np.square(momentum).sum(axis=0)
        new, g = x, gradient
        momentum = momentum - 0.5 * eps * W.gradient(g)
        for j in range(n_steps):
            new = new + eps * W.state(momentum)
            with np.errstate(all="ignore"):
                v, g = post.potential(new)
            g = np.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)
            momentum = momentum - (eps if j < n_steps - 1 else 0.5 * eps) * W.gradient(g)
        change = energy - v - 0.5 * np.square(momentum).sum(axis=0)
        rate = np.exp(np.minimum(0.0, np.nan_to_num(change, nan=-np.inf)))
        accept = rng.random(rate.size) < rate
        x, gradient = np.where(accept, new, x), np.where(accept, g, gradient)
        value = np.where(accept, v, value)
        rates.append(rate.mean())
        if adapt:
            gain = min(0.5, 2.0 / (i + 1) ** 0.6)
            step = float(np.clip(step * np.exp(gain * (rate.mean() - TARGET)), 1e-3, 1.5))
            steps.append(step)
        else:
            kept.append(x.T.astype(np.float32))
    if adapt:
        step = float(np.exp(np.mean(np.log(steps[len(steps) // 2:]))))
    return x, step, kept, float(np.mean(rates))


def sample_dual(post: DualPosterior, *, chains: int = 8, warmup: int = 80, iterations: int = 60,
                seed: int = 0) -> DualChains:
    """HMC chains started around the mode. ``warmup`` trajectories, in three
    rounds, are discarded and ``iterations`` more are all kept."""
    clock = time.perf_counter()
    rng = np.random.default_rng(seed)
    mode = find_mode(post)
    logger.info("dual sampler: mode found, %.0f s", time.perf_counter() - clock)
    W = post.whitening(mode[:, None])
    x = mode[:, None] + START_SPREAD * W.state(rng.standard_normal((post.size, chains)))
    step = 0.05
    for r in range(3):
        count = (warmup + r) // 3
        x, step, _, rate = _trajectories(post, W, x, count, step, rng, adapt=True,
                                         length=1.0 if r == 0 else TRAJECTORY)
        logger.info("dual sampler: warmup round %d, step %.3f, accepted %.2f, %.0f s",
                    r + 1, step, rate, time.perf_counter() - clock)
        if r < 2:
            W, step = post.whitening(x), 0.06
    x, step, kept, rate = _trajectories(post, W, x, iterations, step, rng, adapt=False,
                                        length=TRAJECTORY)
    seconds = time.perf_counter() - clock
    logger.info("dual sampler: %d trajectories kept, accepted %.2f, %.0f s", iterations, rate, seconds)
    return DualChains(xi=np.array(kept), mode=mode, accepted=rate, step=step, seconds=seconds)


def _sized_population(post: DualPosterior, p: np.ndarray, N: int, rng) -> np.ndarray:
    """``(N,)`` cell numbers: the group quarters residents and each block group's
    housing units, a multinomial draw apiece."""
    sizes, count = post.sizes, np.zeros(p.shape, dtype=np.int64)
    residents = int(round(sizes.group_quarters))
    housing = np.maximum(rng.normal(sizes.mean, sizes.sd), 0.0)
    housing *= (N - residents) / housing.sum()
    whole = np.floor(housing).astype(int)
    left = N - residents - whole.sum()
    whole[np.argsort(whole - housing)[:left]] += 1
    columns = post.strata[0][0]
    for zone in np.flatnonzero(whole):
        own = p[zone, columns]
        count[zone, columns] = rng.multinomial(whole[zone], own / own.sum())
    if residents:
        columns = post.strata[1][0]
        own = p[:, columns]
        count[:, columns] = rng.multinomial(residents, (own / own.sum()).ravel()).reshape(own.shape)
    return np.repeat(np.arange(p.size), count.ravel())


def draw_populations(post: DualPosterior, model: IntegerModel, xi: np.ndarray, *, sweeps: int = 0,
                     within: float = 0.8, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """One population for each ``(draws, rows)`` state: ``(draws, N)`` sorted cell
    numbers, and each population's ``e'Pe``.

    ``model`` supplies ``N``, ``P`` and the tables ``sweeps`` moves towards. With
    known sizes each population first draws its block groups' housing units, from
    their mean and error, and there are no sweeps, which would change them.
    """
    if sweeps and post.sizes is not None:
        raise ValueError("household sweeps do not keep the block groups' sizes")
    rng = np.random.default_rng(seed)
    draws, quadratic = [], []
    for state in xi:
        p = post.weights(state)
        cells = (starting_population(model, p, rng) if post.sizes is None
                 else _sized_population(post, p, model.N, rng))
        if sweeps:
            cumulative = np.cumsum(p, axis=1)
            cumulative /= cumulative[:, -1:]
            _swap(cells, model.n_zones, model.n_units, cumulative, model.y, model.rows, sweeps,
                  within, int(rng.integers(2**31)))
        count = np.bincount(cells, minlength=p.size).astype(float)
        draws.append(np.sort(cells).astype(np.int32))
        quadratic.append(model.quadratic(model.errors(count)))
    return np.array(draws), np.array(quadratic)
