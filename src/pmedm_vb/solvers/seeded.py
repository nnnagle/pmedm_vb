"""Integer populations seeded by multipliers sampled with the households integrated out.

The model of :mod:`pmedm_vb.solvers.latent`, sampled in two steps instead of by
alternating between ``lambda`` and the households, which is slow because a full
population says far more about ``lambda`` than the published tables do.

**Step 1** draws ``lambda``, the scales and the block group sizes ``H`` from their
posterior under a normal approximation: given those, a block group's cell counts
are treated as normal with the multinomial's mean and covariance,

.. math::

    w_b = H_b p_b + \\sqrt{H_b}\\,(\\sqrt{p_b} \\circ \\epsilon_b
          - p_b\\, \\sqrt{p_b}'\\epsilon_b), \\qquad \\epsilon_b \\sim N(0, I).

Sampling ``epsilon`` along with the rest integrates the households out without
ever forming the covariance of ``X'w``, and leaves a smooth density for HMC.
``lambda`` is written as scale times ``z ~ N(0, I)``, and ``H = N softmax(eta)``.

**Step 2** discards that ``w`` and, for each ``lambda`` kept, draws a population
from the exact conditional by household replacement (:func:`~latent._swap`),
which settles within a few sweeps when ``lambda`` is fixed.

Only step 1 is approximate: the normal stands in for the multinomial when
``lambda`` is weighed against the published tables. Counts of the final
populations are whole and nonnegative regardless.

**Preconditioning.** HMC runs in coordinates ``xi`` whitened by the Gauss-Newton
Hessian ``K = I + J'PJ`` at one point. ``K`` is a block per tract plus a low-rank
part for what crosses tracts: PUMA rows, sum-to-zero groups over tracts, the
replicate directions of ``Sigma`` and ``sum(H) = N``. The integrator alternates
exact rotations, which solve the whitened normal, with kicks from what is left.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import scipy.sparse as sp
from scipy.linalg import cholesky, solve_triangular
from scipy.special import log_softmax, logsumexp

from pmedm_vb.assemble.inputs import PMEDMInputs
from pmedm_vb.solvers.integer import IntegerModel, cell_rows, starting_population
from pmedm_vb.solvers.latent import RATE, SHAPE, Multipliers, _swap, sample_latent

#: Trajectory length (a quarter turn makes a normal's draws independent), the
#: acceptance rate warmup aims at, and the bounds on the number of steps.
TRAJECTORY, TARGET, MAX_STEPS = np.pi / 2, 0.8, 40
#: Precision of the mean of ``eta``, which ``H`` does not depend on.
GAUGE = 1e4


def category_rows(inputs: PMEDMInputs, hierarchy) -> sp.csr_matrix:
    """``(zones * categories, rows)``: which constraint rows a block group's count of
    each category (tract categories first) adds to. Categories no record carries
    are left out, as in :class:`~pmedm_vb.solvers.latent.Multipliers`."""
    c_t, c_b = inputs.X_T.shape[1], inputs.X_B.shape[1]
    unit = sp.identity(c_t + c_b, format="csr")
    rows = cell_rows(SimpleNamespace(
        X_T=unit[:, :c_t], X_B=unit[:, c_t:], Y_T=inputs.Y_T, Y_B=inputs.Y_B,
        zone_tracts=inputs.zone_tracts), hierarchy)
    used = np.concatenate([np.asarray(abs(X).sum(axis=0)).ravel() > 0
                           for X in (sp.csr_matrix(inputs.X_T), sp.csr_matrix(inputs.X_B))])
    return rows[np.tile(used, inputs.n_zones)]


@dataclass
class Point:
    """A state of step 1."""

    z_T: np.ndarray        # (tracts, tract categories)
    z_B: np.ndarray        # (zones, block group categories)
    eta: np.ndarray        # (zones,)
    eps: np.ndarray        # (zones, units)
    log_s: np.ndarray      # (2,) log scales, tract and block group


class SmoothModel:
    """The density of step 1 and its whitening."""

    def __init__(self, model: IntegerModel, multipliers: Multipliers,
                 rows: sp.csr_matrix) -> None:
        self.model, self.m = model, multipliers
        self.rows, self.rows_T = rows.tocsr(), rows.T.tocsr()
        self.n_zones, self.n_units = multipliers.log_q.shape
        self.n_tracts, self.c_t = multipliers.lam_T.shape
        self.c_b = multipliers.lam_B.shape[1]
        # Loadings through an orthonormal basis, since categories overlap heavily.
        X = np.hstack([np.ones((self.n_units, 1)), multipliers.X_T, multipliers.X_B])
        left, size, _ = np.linalg.svd(X, full_matrices=False)
        self.basis = left[:, size > 1e-9 * size[0]]                  # (units, rank)
        self.C = self.basis.T @ X[:, 1:]                             # (rank, categories)
        self.rank = self.basis.shape[1]
        self._classify_rows()

    # -- density --------------------------------------------------------------

    def precision_times(self, e: np.ndarray) -> np.ndarray:
        """``P e``."""
        k = self.model
        out = k.inv_d * e
        grouped = self.grouped
        sums = np.bincount(k.group[grouped], out[grouped], k.inv_t.size) * k.inv_t
        out[grouped] -= k.inv_d[grouped] * sums[k.group[grouped]]
        return out - k.U @ (k.U.T @ e)

    def tilt(self, x: Point) -> np.ndarray:
        s = np.exp(x.log_s)
        lam = np.hstack([s[0] * x.z_T[self.m.zone_tract], s[1] * x.z_B])
        return (lam @ self.C.T) @ self.basis.T

    def sizes(self, x: Point) -> np.ndarray:
        return self.model.N * np.exp(log_softmax(x.eta))

    def potential(self, x: Point) -> tuple[float, Point]:
        """Minus the log density, up to a constant, and its gradient."""
        logits = self.m.log_q - self.tilt(x)
        p = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
        H, root_p = self.sizes(x), np.sqrt(p)
        root_H = np.sqrt(H)[:, None]
        noise = root_p * x.eps
        c = noise.sum(axis=1, keepdims=True)
        mean, spread = H[:, None] * p, root_H * (noise - p * c)
        w = mean + spread
        e = self.rows_T @ ((w @ self.basis) @ self.C).ravel() - self.model.y
        Pe = self.precision_times(e)
        G = ((self.rows @ Pe).reshape(self.n_zones, -1) @ self.C.T) @ self.basis.T
        G_bar = (p * G).sum(axis=1, keepdims=True)

        s = np.exp(x.log_s)
        value = (0.5 * (e @ Pe) + 0.5 * np.square(x.eps).sum() - np.log(H).sum()
                 + 0.5 * np.square(x.z_T).sum() + 0.5 * np.square(x.z_B).sum()
                 + 0.5 * GAUGE * x.eta.mean() ** 2
                 + 2.0 * SHAPE * x.log_s.sum() + RATE * np.sum(s**-2.0))
        # Through log p, then through the logits, then to the multipliers.
        by_log_p = (G * (mean + root_H * (0.5 * noise - p * c)) - root_H * G_bar * 0.5 * noise)
        by_logit = by_log_p - p * by_log_p.sum(axis=1, keepdims=True)
        by_lam = -(by_logit @ self.basis) @ self.C
        g_T, g_B = self.m.by_tract(by_lam[:, :self.c_t]), by_lam[:, self.c_t:]
        lam_T, lam_B = s[0] * x.z_T, s[1] * x.z_B
        by_log_H = (G * (mean + 0.5 * spread)).sum(axis=1) - 1.0
        gradient = Point(
            z_T=x.z_T + s[0] * g_T, z_B=x.z_B + s[1] * g_B,
            eta=by_log_H - H / self.model.N * by_log_H.sum() + GAUGE * x.eta.mean() / x.eta.size,
            eps=x.eps + root_H * root_p * (G - G_bar),
            log_s=np.array([(g_T * lam_T).sum(), (g_B * lam_B).sum()])
            + 2.0 * SHAPE - 2.0 * RATE * s**-2.0,
        )
        return float(value), gradient

    # -- whitening ------------------------------------------------------------

    def _classify_rows(self) -> None:
        """Which rows and sum-to-zero groups lie inside one tract."""
        k, cats = self.model, self.C.shape[1]
        self.grouped = np.flatnonzero(k.group >= 0)
        entries = self.rows.tocoo()
        tract = self.m.zone_tract[entries.row // cats]
        touched = np.zeros((self.n_tracts, k.y.size), bool)
        touched[tract, entries.col] = True
        inside = touched.sum(axis=0) == 1
        in_group = np.zeros((self.n_tracts, k.inv_t.size), bool)
        for t in range(self.n_tracts):
            in_group[t, k.group[self.grouped[touched[t, self.grouped]]]] = True
        shared_row_group = np.zeros(k.inv_t.size, bool)
        shared = touched.sum(axis=0) > 1
        shared_row_group[k.group[self.grouped[shared[self.grouped]]]] = True
        crossing = (in_group.sum(axis=0) > 1) | shared_row_group
        self.shared_rows = np.flatnonzero(shared)
        self.crossing = np.flatnonzero(crossing)
        self.own_rows = [np.flatnonzero(touched[t] & inside) for t in range(self.n_tracts)]
        self.all_rows = [np.flatnonzero(touched[t]) for t in range(self.n_tracts)]
        self.own_groups = [np.flatnonzero(in_group[t] & ~crossing) for t in range(self.n_tracts)]
        # Group sums of row / d, over sqrt(t): the group part of P is minus G G'.
        self.group_rows = sp.csr_matrix(
            (k.inv_d[self.grouped] * np.sqrt(k.inv_t[k.group[self.grouped]]),
             (self.grouped, k.group[self.grouped])), shape=(k.y.size, k.inv_t.size))

    def pack(self, x: Point, alpha: np.ndarray) -> np.ndarray:
        """The whitened block's coordinates, tract by tract: ``z_T``, then for each
        block group ``z_B``, ``eta`` and the part ``alpha`` of ``eps`` that moves
        the constraints."""
        out = []
        for t, zones in enumerate(self.m.zones):
            out.append(x.z_T[t])
            for z in zones:
                out += [x.z_B[z], x.eta[z:z + 1], alpha[z]]
        return np.concatenate(out)

    def unpack(self, v: np.ndarray):
        z_T, z_B = np.empty((self.n_tracts, self.c_t)), np.empty((self.n_zones, self.c_b))
        eta, alpha = np.empty(self.n_zones), np.empty((self.n_zones, self.rank))
        at = 0
        for t, zones in enumerate(self.m.zones):
            z_T[t] = v[at:at + self.c_t]
            at += self.c_t
            for z in zones:
                z_B[z] = v[at:at + self.c_b]
                eta[z] = v[at + self.c_b]
                alpha[z] = v[at + self.c_b + 1:at + self.c_b + 1 + self.rank]
                at += self.c_b + 1 + self.rank
        return z_T, z_B, eta, alpha

    def set_whitening(self, x: Point) -> None:
        """Whiten by the Gauss-Newton Hessian at ``x``."""
        k, cats, per_zone = self.model, self.C.shape[1], self.c_b + 1 + self.rank
        logits = self.m.log_q - self.tilt(x)
        p = np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
        H, s = self.sizes(x), np.exp(x.log_s)
        self.root_p = np.sqrt(p)
        self.G = np.empty((self.n_zones, self.rank, self.rank))
        self.inverse, columns, mean_y = [], [], np.zeros(k.y.size)
        slopes = np.zeros((k.y.size, 2))                             # dy / d log_s
        J_all = []
        for t, zones in enumerate(self.m.zones):
            size = self.c_t + zones.size * per_zone
            J = np.zeros((self.all_rows[t].size, size))
            for i, z in enumerate(zones):
                second = (self.basis * p[z][:, None]).T @ self.basis
                first = self.basis.T @ p[z]
                L = cholesky(second + 1e-12 * np.trace(second) / self.rank * np.eye(self.rank),
                             lower=True)
                self.G[z] = solve_triangular(L, np.eye(self.rank), lower=True).T
                S = second - np.outer(first, first)
                by_lam = -H[z] * self.C.T @ S @ self.C
                own = np.hstack([by_lam[:, :self.c_t] * s[0], by_lam[:, self.c_t:] * s[1],
                                 H[z] * (self.C.T @ first)[:, None],
                                 np.sqrt(H[z]) * self.C.T @ (S @ self.G[z])])
                to_rows = self.rows[z * cats:(z + 1) * cats][:, self.all_rows[t]].T.tocsr()
                part = to_rows @ own
                J[:, :self.c_t] += part[:, :self.c_t]
                at = self.c_t + i * per_zone
                J[:, at:at + per_zone] = part[:, self.c_t:]
                mean_y[self.all_rows[t]] += part[:, self.c_t + self.c_b]
                slopes[self.all_rows[t], 1] += part[:, self.c_t:self.c_t + self.c_b] @ x.z_B[z]
            slopes[self.all_rows[t], 0] += J[:, :self.c_t] @ x.z_T[t]
            prior = np.ones(size)
            prior[[self.c_t + i * per_zone + self.c_b for i in range(zones.size)]] = 1e-6
            own_at = np.isin(self.all_rows[t], self.own_rows[t])
            scaled = np.sqrt(k.inv_d[self.own_rows[t]])[:, None] * J[own_at]
            sums = self.group_rows[self.all_rows[t]][:, self.own_groups[t]].T @ J
            block = scaled.T @ scaled - sums.T @ sums
            block[np.diag_indices(size)] += prior
            L = cholesky(block, lower=True, overwrite_a=True)
            inverse = solve_triangular(L, np.eye(size), lower=True)
            J_all.append(J)
            self.inverse.append(inverse.astype(np.float32))

        # What crosses tracts: K = blocks + V D V'.
        weight = np.zeros(k.y.size)
        weight[self.shared_rows] = np.sqrt(k.inv_d[self.shared_rows])
        P_mean = self.precision_times(mean_y)
        shared = sp.csr_matrix((weight[self.shared_rows],
                                (self.shared_rows, np.arange(self.shared_rows.size))),
                               shape=(k.y.size, self.shared_rows.size))
        P_slopes = np.stack([self.precision_times(v) for v in slopes.T], axis=1)
        cross_blocks = []
        for t, zones in enumerate(self.m.zones):
            JT, r = J_all[t].T, self.all_rows[t]
            h, gauge = np.zeros((JT.shape[0], 1)), np.zeros((JT.shape[0], 1))
            at = [self.c_t + i * per_zone + self.c_b for i in range(zones.size)]
            h[at, 0], gauge[at, 0] = H[zones] / k.N, 1.0 / self.n_zones
            V = np.hstack([(shared[r].T @ JT.T).T, (self.group_rows[r][:, self.crossing].T @ JT.T).T,
                           JT @ k.U[r], h, JT @ P_mean[r, None], gauge])
            columns.append(self.inverse[t] @ V)
            cross_blocks.append(JT @ P_slopes[r] - h @ (mean_y @ P_slopes)[None])
        n_plus, n_minus = self.shared_rows.size, self.crossing.size + k.U.shape[1]
        D = np.zeros((n_plus + n_minus + 3,) * 2)
        np.fill_diagonal(D, np.r_[np.ones(n_plus), -np.ones(n_minus), mean_y @ P_mean, 0.0, GAUGE])
        a = n_plus + n_minus
        D[a, a + 1] = D[a + 1, a] = -1.0
        V = np.vstack(columns).astype(float)
        size2, turn = np.linalg.eigh(V.T @ V)                        # V = Q R, Q orthonormal
        keep = size2 > 1e-10 * size2[-1]
        R = np.sqrt(size2[keep])[:, None] * turn[:, keep].T
        Q = V @ (turn[:, keep] / np.sqrt(size2[keep]))
        values, vectors = np.linalg.eigh(np.eye(R.shape[0]) + R @ D @ R.T)
        values = np.maximum(values, 1e-6)
        self.Q = Q.astype(np.float32)
        self.F = ((vectors * (values**-0.5 - 1.0)) @ vectors.T).astype(np.float32)
        self.ends = np.cumsum([block.shape[0] for block in self.inverse])[:-1]
        self.size = Q.shape[0]

        # The scales: their own curvature once everything else has adjusted.
        cross = np.concatenate(cross_blocks)
        root = np.stack([self.whiten_T(v) for v in cross.T], axis=1)
        self.follow = np.stack([self.whiten(v) for v in root.T], axis=1)
        curvature = slopes.T @ P_slopes - root.T @ root + 2.0 * SHAPE * np.eye(2)
        curvature += np.diag(4.0 * RATE * s**-2.0)
        low, turn = np.linalg.eigh(curvature)
        self.scale_root = turn * np.maximum(low, 1.0) ** -0.5

        # Centre on the Newton step from x, the scales held.
        alpha = np.einsum("zji,zj->zi", self.G, (self.root_p * x.eps) @ self.basis)
        _, gradient = self.potential(x)
        self.centre, self.centre_s = self.pack(x, alpha), x.log_s.copy()
        self.centre -= self.whiten(self.pull(gradient)[0])

    def whiten(self, v: np.ndarray) -> np.ndarray:
        """``A v`` with ``A A' = K^{-1}``."""
        v = v.astype(np.float32)
        v = v + self.Q @ (self.F @ (self.Q.T @ v))
        return np.concatenate([L.T @ part for L, part in
                               zip(self.inverse, np.split(v, self.ends))]).astype(float)

    def whiten_T(self, v: np.ndarray) -> np.ndarray:
        v = np.concatenate([L @ part for L, part in
                            zip(self.inverse, np.split(v.astype(np.float32), self.ends))])
        return (v + self.Q @ (self.F @ (self.Q.T @ v))).astype(float)

    def push(self, xi_x, xi_s):
        """Whitened to original coordinates, without the centre."""
        d_s = self.scale_root @ xi_s
        return self.whiten(xi_x) - self.follow @ d_s, d_s

    def point(self, xi) -> Point:
        """``xi`` is ``(whitened block, whitened scales, e)``; ``e`` holds the part of
        ``eps`` that leaves the constraints alone, and spare normals."""
        xi_x, xi_s, e = xi
        v, d_s = self.push(xi_x, xi_s)
        z_T, z_B, eta, alpha = self.unpack(self.centre + v)
        extra = alpha - np.einsum("zji,zj->zi", self.G, (self.root_p * e) @ self.basis)
        eps = e + self.root_p * (np.einsum("zij,zj->zi", self.G, extra) @ self.basis.T)
        return Point(z_T, z_B, eta, eps, self.centre_s + d_s)

    def pull(self, gradient: Point):
        """The gradient in whitened coordinates."""
        inner = np.einsum("zji,zj->zi", self.G, (self.root_p * gradient.eps) @ self.basis)
        flat = self.pack(gradient, inner)
        g_e = gradient.eps - self.root_p * (np.einsum("zij,zj->zi", self.G, inner) @ self.basis.T)
        return self.whiten_T(flat), self.scale_root.T @ (gradient.log_s - self.follow.T @ flat), g_e

    def coordinates(self, x: Point, rng) -> list[np.ndarray]:
        """``xi`` of ``x``; ``x`` must be where the whitening was set."""
        _, gradient = self.potential(x)
        xi_x, xi_s = self.pull(gradient)[0], np.zeros(2)
        spare = rng.standard_normal(x.eps.shape)

        def seen(v):  # the component that moves the constraints
            inner = np.einsum("zji,zj->zi", self.G, (self.root_p * v) @ self.basis)
            return self.root_p * (np.einsum("zij,zj->zi", self.G, inner) @ self.basis.T)

        return [xi_x, xi_s, x.eps - seen(x.eps) + seen(spare)]

    def density(self, xi):
        """The potential at ``xi``, and its gradient less that of a standard normal."""
        x = self.point(xi)
        value, gradient = self.potential(x)
        # The spare normals in e are not in x.eps.
        inner = np.einsum("zji,zj->zi", self.G, (self.root_p * xi[2]) @ self.basis)
        value += 0.5 * np.square(inner).sum()
        g_x, g_s, g_e = self.pull(gradient)
        g_e = g_e + self.root_p * (np.einsum("zij,zj->zi", self.G, inner) @ self.basis.T)
        return value, [g_x - xi[0], g_s - xi[1], g_e - xi[2]], x

    def hmc(self, xi, current, step: float, rng):
        """One trajectory; ``current`` is :meth:`density` at ``xi``."""
        steps = int(np.clip(round(TRAJECTORY / step), 1, MAX_STEPS))
        h = step * rng.uniform(0.85, 1.15)
        v = [rng.standard_normal(a.shape) for a in xi]
        value, rest, _ = current
        start = value + 0.5 * sum(np.square(a).sum() for a in v)
        new = xi
        for _ in range(steps):
            v = [a - 0.5 * h * r for a, r in zip(v, rest)]
            new, v = ([np.cos(h) * a + np.sin(h) * b for a, b in zip(new, v)],
                      [np.cos(h) * b - np.sin(h) * a for a, b in zip(new, v)])
            with np.errstate(all="ignore"):  # a runaway trajectory is rejected below
                proposal = self.density(new)
            rest = proposal[1]
            v = [a - 0.5 * h * r for a, r in zip(v, rest)]
        end = proposal[0] + 0.5 * sum(np.square(a).sum() for a in v)
        rate = float(np.exp(min(start - end, 0.0))) if np.isfinite(end) else 0.0
        return (new, proposal, rate) if rng.random() < rate else (xi, current, rate)


@dataclass
class SeededChain:
    """One chain's output. ``draws`` as in
    :class:`~pmedm_vb.solvers.integer.IntegerChain`."""

    draws: np.ndarray          # (kept, N) sorted cell numbers
    quadratic: np.ndarray      # e'Pe of each kept population
    occupied: np.ndarray       # its cells with at least one household
    scales: np.ndarray         # (iterations, 2): s_T, s_B
    accepted: np.ndarray       # rates: replacements between block groups, within, HMC
    step: float
    seconds: np.ndarray        # (3,): warmup, step 1, step 2


def start_point(smooth: SmoothModel, start: np.ndarray, iterations: int, rng) -> Point:
    """A state from a short run of the exact sampler. The mode is no substitute: it
    is far from typical states, and HMC rejects everything there."""
    m = smooth.m
    chain = sample_latent(smooth.model, m, start, warmup=iterations, iterations=1, thin=1,
                          seed=int(rng.integers(2**31)))
    w = np.bincount(chain.draws[-1], minlength=smooth.model.q.size).reshape(m.log_q.shape)
    H = np.maximum(w.sum(axis=1), 1.0)
    logits = m.log_p(m.lam_T, m.lam_B)[0]
    mean = H[:, None] * np.exp(logits)
    eta = np.log(H / H.sum())
    x = Point(m.lam_T / m.scales[0], m.lam_B / m.scales[1], eta - eta.mean(),
              (w - mean) / np.sqrt(np.maximum(mean, 1e-300)), np.log(m.scales))
    # Whole households are not normal noise; redraw what the constraints cannot see.
    smooth.set_whitening(x)
    xi = smooth.coordinates(x, rng)
    xi[2] = rng.standard_normal(x.eps.shape)
    return smooth.point(xi)


def sample_seeded(smooth: SmoothModel, start: np.ndarray, *, exact: int = 60, warmup: int, iterations: int, thin: int, seed: int,
                  sweeps: int = 20, within: float = 0.8) -> SeededChain:
    """Run one chain, from the multipliers and scales in ``smooth.m``, which it changes.

    Parameters
    ----------
    start:
        Weights the exact sampler's starting population is drawn from.
    exact:
        Iterations of the exact sampler that supply the starting point.
    thin:
        One population is drawn for every ``thin`` iterations of step 1.
    sweeps:
        Household sweeps for each population, from an unconditional draw.
    """
    rng = np.random.default_rng(seed)
    model, m = smooth.model, smooth.m
    shape = (smooth.n_zones, smooth.n_units)
    tick = time.perf_counter()
    smooth.set_whitening(x := start_point(smooth, start, exact, rng))
    xi = smooth.coordinates(x, rng)
    current = smooth.density(xi)
    step, late = 0.05, []
    rewhiten = {warmup // 8, warmup // 4, warmup // 2}
    kept, quadratic, occupied, scales = [], [], [], []
    rates, spent = np.zeros(3), np.zeros(3)
    for i in range(warmup + iterations):
        if i == warmup:
            spent[0], tick = time.perf_counter() - tick, time.perf_counter()
        if i < warmup and i in rewhiten:
            x = current[2]
            smooth.set_whitening(x)
            xi = smooth.coordinates(x, rng)
            current = smooth.density(xi)
        xi, current, rate = smooth.hmc(xi, current, step, rng)
        if i < warmup:
            gain = min(0.5, 3.0 / (i + 1) ** 0.7)
            step = float(np.clip(step * np.exp(gain * (rate - TARGET)), 1e-3, TRAJECTORY))
            if i >= 3 * warmup // 4:
                late.append(np.log(step))
            if i == warmup - 1:
                step = float(np.exp(np.mean(late)))
            continue
        rates[2] += rate
        x = current[2]
        scales.append(np.exp(x.log_s))
        if (i - warmup + 1) % thin == 0:
            begin = time.perf_counter()
            m.scales = np.exp(x.log_s)
            m.lam_T, m.lam_B = m.scales[0] * x.z_T, m.scales[1] * x.z_B
            p = np.exp(m.log_p(m.lam_T, m.lam_B)[0])
            cells = starting_population(model, smooth.sizes(x)[:, None] * p, rng)
            value, moved = _swap(cells, *shape, m.cumulative(), model.y, model.rows, sweeps,
                                 within, int(rng.integers(2**31)))
            rates[:2] += moved
            quadratic.append(value)
            occupied.append(np.unique(cells).size)
            kept.append(np.sort(cells).astype(np.int32))
            spent[2] += time.perf_counter() - begin
    spent[1] = time.perf_counter() - tick - spent[2]
    return SeededChain(draws=np.array(kept), quadratic=np.array(quadratic),
                       occupied=np.array(occupied), scales=np.array(scales),
                       accepted=rates / np.array([len(kept) or 1, len(kept) or 1, iterations]),
                       step=step, seconds=spent)
