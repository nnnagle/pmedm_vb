"""The multipliers' posterior under the primal loss instead of the dual one.

:mod:`~pmedm_vb.solvers.dual_hmc` samples ``exp(-n f(xi))``, ``f`` the dual objective.
Here the density is that of the allocation itself, on the surface of weights
``p(xi)`` that tilting can reach:

.. math::

    \\ell(\\xi) = n \\, KL(p(\\xi) \\| q) + \\tfrac12 e' P e, \\qquad
    e = N X'p(\\xi) - \\hat y,

``P`` the published errors' precision, with every sum-to-zero group of the hierarchy
left free as in :mod:`~pmedm_vb.solvers.integer`. With ``g`` the gradient of ``n f``,
``l = -n f + (N^2 / 2 n^2) g' Sigma^{-1} g``: both have the same minimum when
neither has a prior, and rise from it at different rates. Two measures on the surface:

- ``PrimalPosterior(...)``: ``exp(-l) N(zeta; 0, s^2)``, the prior ``+prior<s>`` that
  the dual posterior has. There ``s`` can be read as error added to ``Sigma``;
  here the loss has the published ``Sigma`` alone and the prior stands apart.
- ``PrimalPosterior(..., jacobian=True)``: ``exp(-l) |X' (diag(p) - pp') X|^(1/2)``
  as well. The root of that determinant is the surface's own volume element under the
  multinomial's (Fisher) metric; to first order it also gives the totals ``X'w`` the
  density they have when ``w`` ranges over every allocation. Redundant multipliers
  move no weight, so the determinant is over the tilts. The Gaussian prior stays: it
  holds those multipliers and bounds the tails of cells whose weight goes to zero.

Needs ``alpha = 1``, a diagonal ``Sigma``.

**Sampler.** That of :mod:`~pmedm_vb.solvers.dual_hmc`, whitened by the Gauss-Newton
curvature ``n V + N^2 V P V + 1/s^2``, ``V = X' (diag(p) - pp') X``: again a block per
tract and a low-rank part. The determinant is costly and smooth, so its force is applied
once every several leapfrog steps; the accept step uses the exact density.
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
from scipy.linalg import LinAlgError, cholesky, eigh, qr, solve_triangular

from pmedm_vb.assemble.inputs import PMEDMInputs
from pmedm_vb.progress import logger
from pmedm_vb.solvers.dual_hmc import (MAX_STEPS, NEGLIGIBLE, START_SPREAD, TARGET, TRAJECTORY,
                                       DualChains, DualPosterior, Whitening, _trajectories, find_mode,
                                       tract_blocks)

#: Times a trajectory applies the determinant's force.
SLOW_STEPS = 6
#: With the volume element, the least precision the whitening gives a direction. A cell
#: with ``m`` sampled households has density near ``m^(-1/2) exp(-m)``, and ``log m`` then
#: has variance 4.9 however wide the prior is.
LEAST_PRECISION = 0.2
#: Weights below this are left out of the determinant.
TINY = 1e-11


class PrimalPosterior(DualPosterior):
    """``l(xi)`` and its prior, and with ``jacobian`` the volume element."""

    def __init__(self, inputs: PMEDMInputs, hierarchy, *, alpha: float, jacobian: bool = False,
                 **options) -> None:
        super().__init__(inputs, hierarchy, alpha=alpha, **options)
        if self.b.shape[1] or self.sizes is not None or self.sample is not None:
            raise ValueError("the primal density needs alpha = 1 and no fixed sizes")
        if not hierarchy.prior_sd:
            raise ValueError("the primal density needs a prior on the multipliers (+prior<sd>)")
        self.dual = DualPosterior(inputs, hierarchy, alpha=alpha, **options)
        self.precision = 1.0 / hierarchy.prior_sd**2
        self.inv_d = 1.0 / (self.d - hierarchy.prior_var)
        # Each group's direction, scaled so that P = diag(inv_d) - S S'.
        total = np.asarray((self.null_T.power(2) @ self.inv_d)).ravel()
        self.free = sp.diags(self.inv_d) @ self.null @ sp.diags(1.0 / np.sqrt(total))
        self.free_T = self.free.T.tocsr()
        self.volume = Volume(self) if jacobian else None
        self.whitening_precision = max(self.precision, LEAST_PRECISION if jacobian else 0.0)

    def set_base(self, q: np.ndarray) -> None:
        super().set_base(q)
        if hasattr(self, "dual"):
            self.dual.set_base(q)

    def errors_precision(self, e: np.ndarray) -> np.ndarray:
        """``P e`` for ``(rows, k)`` columns."""
        return self.inv_d[:, None] * e - self.free @ (self.free_T @ e)

    def _weights(self, tilt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        logits = self._log_q32 - np.matmul(tilt.astype(np.float32), self._basis32)
        top = logits.max(axis=(1, 2), keepdims=True)
        p = np.exp(logits - top)
        total = p.sum(axis=(1, 2), dtype=float)
        p /= total[:, None, None].astype(np.float32)
        return p, top[:, 0, 0] + np.log(total)

    def _back(self, by_logit: np.ndarray) -> np.ndarray:
        """The gradient in ``xi`` of a function with this gradient in the logits, given
        as its products with the basis."""
        return -self.remove_null(self.rows_T @ (by_logit @ self.C).reshape(len(by_logit), -1).T)

    def potential(self, xi: np.ndarray, exact: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """``l`` with the prior, without the volume element, and its gradient."""
        z = self.remove_null(xi)
        nu, tilt = xi - z, self._tilt(z)
        p, log_total = self._weights(tilt)
        mean = np.matmul(p, self._basis32.T).astype(float)
        e = self.N * (self.rows_T @ (mean @ self.C).reshape(z.shape[1], -1).T - self.y[:, None])
        Pe = self.errors_precision(e)
        # The loss's derivative by each weight is F @ basis', up to a constant.
        F = -self.n * tilt + self.N * self._tilt(Pe)
        centre = np.einsum("czr,czr->c", F, mean)
        f = np.matmul(F.astype(np.float32), self._basis32)
        f *= p
        by_logit = np.matmul(f, self._basis32.T).astype(float) - centre[:, None, None] * mean
        kl = -np.einsum("czr,czr->c", tilt, mean) - log_total
        value = (self.n * kl + 0.5 * (e * Pe).sum(axis=0) + 0.5 * self.precision
                 * np.square(z).sum(axis=0) + 0.5 * np.square(nu).sum(axis=0))
        return value, self._back(by_logit) + self.precision * z + nu

    def slow(self, xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Minus the log volume element and its gradient."""
        p, _ = self._weights(self._tilt(self.remove_null(xi)))
        values = np.full(len(p), np.inf)
        by_logit = np.zeros((len(p), self.n_zones, self.basis.shape[1]))
        for c, own in enumerate(p):
            if np.isfinite(own).all():
                try:
                    values[c], by_logit[c] = self.volume(own)
                except LinAlgError:   # a runaway trajectory: it is rejected
                    pass
        return values, self._back(by_logit)

    def total(self, xi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        value, gradient = self.potential(xi)
        if self.volume is None:
            return value, gradient
        slow = self.slow(xi)
        return value + slow[0], gradient + slow[1]

    def whitening(self, states: np.ndarray) -> "PrimalWhitening":
        return PrimalWhitening(self, states)


class Volume:
    """``-1/2 log |X' (diag(p) - pp') X|`` over the tilts, up to a constant.

    A tract's own rows and the shared ones give the tilts; an orthonormal basis of each
    makes the matrix a block per tract with one border. The constant tilt is among
    them, and so the matrix without ``pp'`` has the same determinant, up to a constant.
    """

    def __init__(self, post: PrimalPosterior) -> None:
        self.basis = post.basis.astype(np.float32)
        rank, categories = post.C.shape
        self.zones, self.own, shared = [], [], []
        wide = post.blocks[post.n_tracts]
        for t in range(post.n_tracts):
            zones = np.flatnonzero(post.zone_tract == t)
            rows = np.concatenate([np.arange(z * categories, (z + 1) * categories) for z in zones])
            to_tilt = (sp.kron(sp.identity(zones.size), sp.csr_matrix(post.C), format="csr")
                       @ post.rows[rows]).tocsc()
            own = to_tilt[:, post.blocks[t]].toarray()
            left, size, _ = np.linalg.svd(own, full_matrices=False)
            left = left[:, size > 1e-9 * size[0]]
            border = to_tilt[:, wide].toarray()
            border -= left @ (left.T @ border)
            self.zones.append(zones)
            self.own.append(left)
            shared.append(border)
        left, size, _ = np.linalg.svd(np.vstack(shared), full_matrices=False)
        left = left[:, size > 1e-9 * size[0]]
        ends = np.cumsum([own.shape[0] for own in self.own])[:-1]
        self.border = np.split(left, ends)
        self.rank, self.n_zones = rank, post.n_zones
        # As a weak prior would, keep directions that almost no weight moves finite.
        self.ridge = 1e-9
        self.size = sum(own.shape[1] for own in self.own) + left.shape[1]

    def __call__(self, p: np.ndarray) -> tuple[float, np.ndarray]:
        """The value and its gradient by the logits, times the basis, for one
        ``(zones, units)`` ``p``."""
        rank, log_det = self.rank, 0.0
        used = [np.flatnonzero(own > TINY) for own in p]
        corner = self.ridge * np.eye(self.border[0].shape[1])
        kept = []
        for zones, own, border in zip(self.zones, self.own, self.border):
            left, right = np.empty_like(own), np.empty_like(border)
            for i, z in enumerate(zones):
                U = self.basis[used[z]]
                M = (U.T @ (U * p[z, used[z], None])).astype(float)
                part = slice(i * rank, (i + 1) * rank)
                left[part], right[part] = M @ own[part], M @ border[part]
            block = own.T @ left
            block[np.diag_indices(len(block))] += self.ridge
            L = cholesky(block, lower=True, check_finite=False)
            log_det += 2.0 * np.log(np.diag(L)).sum()
            cross = solve_triangular(L, own.T @ right, lower=True, check_finite=False)
            inner = solve_triangular(L, own.T, lower=True, check_finite=False)
            corner += border.T @ right - cross.T @ cross
            kept.append((inner, border.T - cross.T @ inner))
        L = cholesky(corner, lower=True, check_finite=False)
        log_det += 2.0 * np.log(np.diag(L)).sum()
        by_logit, total = np.empty((self.n_zones, rank)), 0.0
        mean = np.empty((self.n_zones, rank))
        for zones, (inner, outer) in zip(self.zones, kept):
            outer = solve_triangular(L, outer, lower=True, check_finite=False)
            for i, z in enumerate(zones):
                part = slice(i * rank, (i + 1) * rank)
                S = inner[:, part].T @ inner[:, part] + outer[:, part].T @ outer[:, part]
                U, own = self.basis[used[z]], p[z, used[z]]
                leverage = own * np.einsum("ij,ij->i", U @ S.astype(np.float32), U)
                by_logit[z], mean[z] = leverage @ U, own @ U
                total += float(leverage.sum())
        return -0.5 * log_det, -0.5 * (by_logit - total * mean)


class PrimalWhitening(Whitening):
    """``W`` with ``W A W' = I``, nearly, for the Gauss-Newton curvature ``A`` of the
    primal loss at the average weights of ``(rows, k)`` states."""

    def __init__(self, post: PrimalPosterior, states: np.ndarray) -> None:
        self.post = post
        p = np.mean([post.weights(state) for state in states.T], axis=0)
        wide = post.blocks[post.n_tracts]
        blocks = list(tract_blocks(post, p))
        shared = sum(b[-wide.size:, -wide.size:] for b in blocks) if wide.size else np.zeros((0, 0))
        mean = (post.rows_T @ ((p @ post.basis) @ post.C).ravel())[:, None]
        n, N2 = post.n, post.N**2

        def second(x):
            """``X' diag(p) X x``."""
            out = np.zeros_like(x)
            out[wide] = shared @ x[wide]
            for own, b in zip(post.blocks, blocks):
                k = own.size
                out[own] += b[:k] @ np.vstack([x[own], x[wide]])
                out[wide] += b[k:, :k] @ x[own]
            return out

        def curvature(x):
            z = post.remove_null(x)
            V = second(z) - mean @ (mean.T @ z)
            y = post.errors_precision(V)
            out = n * V + N2 * (second(y) - mean @ (mean.T @ y)) + post.whitening_precision * z
            return post.remove_null(out) + (x - z)

        # The blocks alone: each one's own rows and the groups inside it.
        self.inverse = []
        inside_rows = post.null_in.tocsr()
        for t, own in enumerate(post.blocks):
            V = (blocks[t][: own.size, : own.size] if t < post.n_tracts
                 else shared if t == post.n_tracts else np.zeros((own.size, own.size)))
            groups = inside_rows[own]
            groups = groups[:, np.flatnonzero(np.asarray(abs(groups).sum(axis=0)).ravel())].toarray()
            inv_d = post.inv_d[own]
            scaled = inv_d[:, None] * groups
            scaled /= np.sqrt(np.maximum((groups * scaled).sum(axis=0), 1e-300))
            PV = inv_d[:, None] * V - scaled @ (scaled.T @ V)
            block = n * V + N2 * (V @ PV)
            block[np.diag_indices(own.size)] += post.whitening_precision
            for _ in range(2):
                block = (block - groups @ (groups.T @ block)).T
            block += groups @ groups.T
            L = cholesky(0.5 * (block + block.T), lower=True)
            self.inverse.append(solve_triangular(L, np.eye(own.size), lower=True).astype(np.float32))

        # The space in which the curvature differs from them.
        unit = np.zeros((post.size, wide.size))
        unit[wide, np.arange(wide.size)] = 1.0
        cross = post.null_cross.toarray()
        by_shared = second(unit)
        ends = [unit, by_shared, second(post.errors_precision(by_shared)),
                second(post.inv_d[:, None] * cross), mean, second(post.errors_precision(mean))]
        ends = [post.remove_null(x) for x in ends] + [cross, curvature_in(cross, post, second, n, N2)]
        del unit, by_shared, cross
        solved = []
        while ends:   # one at a time: these are large
            x = ends.pop()
            x = self._solve(x[:, np.abs(x).max(axis=0) > 0])
            solved.append(x / np.linalg.norm(x, axis=0))
        solved = np.asfortranarray(np.hstack(solved))
        Q, R, _ = qr(solved, mode="economic", pivoting=True, overwrite_a=True)
        del solved
        Q = Q[:, np.abs(np.diag(R)) > 1e-7]
        core = Q.T @ self._solve(curvature(self._solve_T(Q)))
        value, vector = eigh(0.5 * (core + core.T))
        far = np.abs(value - 1.0) > NEGLIGIBLE
        self.V = (Q @ vector[:, far]).astype(np.float32)
        self.shrink = (1.0 / np.sqrt(np.maximum(value[far], 1e-6)) - 1.0).astype(np.float32)[:, None]


def curvature_in(x, post, second, n, N2):
    """The curvature of columns ``x`` with only the groups inside blocks removed."""
    inside, inside_T = post.null_in, post.null_in.T.tocsr()
    z = x - inside @ (inside_T @ x)
    V = second(z)
    out = n * V + N2 * second(post.errors_precision(V))
    return out - inside @ (inside_T @ out)


def primal_mode(post: PrimalPosterior, *, iterations: int = 30, tol: float = 0.5
                ) -> tuple[np.ndarray, PrimalWhitening]:
    """A minimum of the loss with its prior, by Gauss-Newton from the dual's mode, and the
    whitening there. The volume element is left out: warmup finds its effect."""
    x = find_mode(post.dual)[:, None]
    W = post.whitening(x)
    value, gradient = post.potential(x)
    for i in range(iterations):
        step = -W.state(W.gradient(gradient))
        decrement = -0.5 * float((gradient * step).sum())
        if decrement < tol:
            break
        length = 1.0
        while length > 1e-4:
            new = post.potential(x + length * step)
            if new[0][0] < value[0] - 0.1 * length * decrement:
                break
            length /= 2.0
        else:
            break
        x, (value, gradient) = x + length * step, new
        if i % 4 == 3:
            W = post.whitening(x)
    logger.info("primal mode: Newton decrement %.2g after %d steps", decrement, i)
    return x[:, 0], post.whitening(x)


def _split_trajectories(post, W, x, count, step, rng, *, adapt, length):
    """As :func:`~pmedm_vb.solvers.dual_hmc._trajectories`, with the volume element's
    force applied between runs of leapfrog steps."""
    kept, rates, steps = [], [], []
    value, gradient = post.potential(x)
    slow, pull = post.slow(x)
    for i in range(count):
        n_steps = int(np.clip(round(length * rng.uniform(0.8, 1.2) / step), 1, MAX_STEPS))
        runs = max(1, round(SLOW_STEPS * length / TRAJECTORY))
        inner = max(1, round(n_steps / runs))
        eps = step * rng.uniform(0.9, 1.1)
        momentum = rng.standard_normal(x.shape)
        energy = value + slow + 0.5 * np.square(momentum).sum(axis=0)
        new, v, g, s, h = x, value, gradient, slow, pull
        with np.errstate(all="ignore"):
            for _ in range(runs):
                momentum = momentum - 0.5 * eps * inner * W.gradient(h)
                for _ in range(inner):
                    momentum = momentum - 0.5 * eps * W.gradient(g)
                    new = new + eps * W.state(momentum)
                    v, g = post.potential(new)
                    g = np.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)
                    momentum = momentum - 0.5 * eps * W.gradient(g)
                s, h = post.slow(new)
                h = np.nan_to_num(h, nan=0.0, posinf=0.0, neginf=0.0)
                momentum = momentum - 0.5 * eps * inner * W.gradient(h)
            change = energy - v - s - 0.5 * np.square(momentum).sum(axis=0)
        rate = np.exp(np.minimum(0.0, np.nan_to_num(change, nan=-np.inf)))
        accept = rng.random(rate.size) < rate
        x, gradient, pull = (np.where(accept, a, b) for a, b in ((new, x), (g, gradient), (h, pull)))
        value, slow = np.where(accept, v, value), np.where(accept, s, slow)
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


def sample_primal(post: PrimalPosterior, *, chains: int = 8, warmup: int = 80,
                  iterations: int = 60, seed: int = 0) -> DualChains:
    """HMC chains as :func:`~pmedm_vb.solvers.dual_hmc.sample_dual` runs them."""
    clock = time.perf_counter()
    rng = np.random.default_rng(seed)
    mode, W = primal_mode(post)
    logger.info("primal sampler: mode found, %.0f s", time.perf_counter() - clock)
    run = _trajectories if post.volume is None else _split_trajectories
    x = mode[:, None] + START_SPREAD * W.state(rng.standard_normal((post.size, chains)))
    step = 0.05
    for r in range(3):
        x, step, _, rate = run(post, W, x, (warmup + r) // 3, step, rng, adapt=True,
                               length=1.0 if r == 0 else TRAJECTORY)
        logger.info("primal sampler: warmup round %d, step %.3f, accepted %.2f, %.0f s",
                    r + 1, step, rate, time.perf_counter() - clock)
        if r < 2:
            W, step = post.whitening(x), 0.06
    x, step, kept, rate = run(post, W, x, iterations, step, rng, adapt=False, length=TRAJECTORY)
    seconds = time.perf_counter() - clock
    logger.info("primal sampler: %d trajectories kept, accepted %.2f, %.0f s", iterations, rate, seconds)
    return DualChains(xi=np.array(kept), mode=mode, accepted=rate, step=step, seconds=seconds)
