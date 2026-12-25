"""Integer populations with the multipliers as latent variables.

:mod:`pmedm_vb.solvers.integer` gives block groups room to differ from the PUMA by
letting single records repeat, which makes clumps that are slow to rebuild. Here
the room comes from the multipliers instead, and the model is an ordinary
hierarchical one:

.. math::

    \\lambda_{t,k} \\sim N(0, s_T^2), \\qquad \\lambda_{b,k} \\sim N(0, s_B^2)

    w_{b} \\mid \\lambda, H_b \\sim \\mathrm{Multinomial}(H_b, p_b), \\qquad
    p_{b,i} \\propto q_{b,i}
        \\exp(-x_i^T{}'\\lambda_{t(b)} - x_i^B{}'\\lambda_b)

    \\hat Y \\mid w \\sim N(X'w, \\Sigma)

- ``lambda`` has one value per tract and tract category, and one per block group
  and block group category. It describes how areas differ; its prior has nothing
  to do with ``Sigma``, which enters only as the survey's error.
- ``H_b``, the households of block group ``b``, has a flat prior over the ways of
  dividing ``N``, so the published tables set it.
- ``s_T^2`` and ``s_B^2`` are inverse-gamma(:data:`SHAPE`, :data:`RATE`) and
  sampled with the rest.

The error term is the one of :class:`~pmedm_vb.solvers.integer.IntegerModel`;
its concentration is not used.

**Sampler.** Each iteration alternates

1. *households given lambda*: Metropolis replacements. The new record is drawn
   from ``p_b``, which cancels the multinomial, so a replacement within a block
   group is accepted on ``e'Pe`` alone. A move from ``b`` to another block group
   ``b'``, chosen uniformly, has the extra factor ``(H_b' + 1) / H_b``;
2. *lambda given households*: the published values drop out, and tracts are
   independent. One HMC trajectory per tract, each accepted on its own, in
   coordinates whitened by the tract's Hessian;
3. *the scales*: a Gibbs draw given ``lambda``, then a Metropolis step that moves
   ``s`` and ``lambda`` together (``lambda / s`` held fixed), since the first alone
   is slow when the data say little about most multipliers.

Whitening and step sizes are set during warmup and fixed afterwards.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numba as nb
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.special import logsumexp

from pmedm_vb.assemble.inputs import PMEDMInputs
from pmedm_vb.solvers.integer import (IntegerModel, _price, _quadratic, _scratch, _settle, _state,
                                      starting_population)

#: The inverse-gamma prior of both scales' squares.
SHAPE, RATE = 1.0, 0.01
#: Trajectory length in whitened units, and the acceptance rates warmup aims at.
TRAJECTORY, TARGET_HMC, TARGET_SCALE = 1.6, 0.8, 0.4


class Multipliers:
    """The multinomial part: ``p_b`` from ``lambda``, and updates of ``lambda``.

    ``lam_T`` is ``(tracts, tract categories)`` and ``lam_B`` ``(block groups,
    block group categories)``. Categories no record carries are left out.
    """

    def __init__(self, X_T: np.ndarray, X_B: np.ndarray, q: np.ndarray,
                 zone_tract: np.ndarray, scales: np.ndarray) -> None:
        self.X_T = X_T[:, np.abs(X_T).sum(axis=0) > 0]
        self.X_B = X_B[:, np.abs(X_B).sum(axis=0) > 0]
        with np.errstate(divide="ignore"):
            self.log_q = np.log(q / q.sum(axis=1, keepdims=True))
        self.zone_tract = zone_tract
        self.n_tracts = int(zone_tract.max()) + 1
        self.zones = [np.flatnonzero(zone_tract == t) for t in range(self.n_tracts)]
        self.lam_T = np.zeros((self.n_tracts, self.X_T.shape[1]))
        self.lam_B = np.zeros((zone_tract.size, self.X_B.shape[1]))
        self.scales = np.array(scales, dtype=float)  # (s_T, s_B)
        self.step, self.scale_step = 0.3, np.array([0.05, 0.05])
        self.whiten: list[np.ndarray] = []

    @classmethod
    def build(cls, inputs: PMEDMInputs, scales) -> "Multipliers":
        return cls(inputs.X_T.toarray().astype(float), inputs.X_B.toarray().astype(float),
                   inputs.q, inputs.zone_tracts(), scales)

    def by_tract(self, zone_values: np.ndarray) -> np.ndarray:
        """Sum over each tract's block groups."""
        out = np.zeros((self.n_tracts,) + zone_values.shape[1:])
        np.add.at(out, self.zone_tract, zone_values)
        return out

    def log_p(self, lam_T: np.ndarray, lam_B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``log p_b`` over records, and each block group's log normaliser."""
        tilt = lam_T @ self.X_T.T
        logits = self.log_q - tilt[self.zone_tract] - lam_B @ self.X_B.T
        total = logsumexp(logits, axis=1)
        return logits - total[:, None], total

    def cumulative(self) -> np.ndarray:
        """``(zones, units)`` running sums of ``p_b``, for drawing records."""
        cum = np.cumsum(np.exp(self.log_p(self.lam_T, self.lam_B)[0]), axis=1)
        return cum / cum[:, -1:]

    def set_households(self, w: np.ndarray) -> None:
        """Condition on a ``(zones, units)`` population."""
        self.H = w.sum(axis=1).astype(float)
        self.sum_T, self.sum_B = self.by_tract(w @ self.X_T), w @ self.X_B

    def log_likelihood(self, lam_T, lam_B):
        """Per tract, ``log p(w | lambda)`` up to a constant; and its gradients."""
        log_p, total = self.log_p(lam_T, lam_B)
        expected = self.H[:, None] * np.exp(log_p)
        value = (-(lam_T * self.sum_T).sum(axis=1)
                 - self.by_tract((lam_B * self.sum_B).sum(axis=1) + self.H * total))
        return (value, self.by_tract(expected) @ self.X_T - self.sum_T,
                expected @ self.X_B - self.sum_B)

    def log_density(self, lam_T, lam_B):
        """:meth:`log_likelihood` with the prior on ``lambda`` added."""
        value, g_T, g_B = self.log_likelihood(lam_T, lam_B)
        v_T, v_B = np.square(self.scales)
        value = (value - 0.5 * np.square(lam_T).sum(axis=1) / v_T
                 - 0.5 * self.by_tract(np.square(lam_B).sum(axis=1)) / v_B)
        return value, g_T - lam_T / v_T, g_B - lam_B / v_B

    def pack(self, lam_T, lam_B) -> list[np.ndarray]:
        """One vector per tract: its own values, then its block groups'."""
        return [np.concatenate([lam_T[t], lam_B[self.zones[t]].ravel()])
                for t in range(self.n_tracts)]

    def unpack(self, vectors) -> tuple[np.ndarray, np.ndarray]:
        lam_T, lam_B = np.empty_like(self.lam_T), np.empty_like(self.lam_B)
        c_t = lam_T.shape[1]
        for t, x in enumerate(vectors):
            lam_T[t] = x[:c_t]
            lam_B[self.zones[t]] = x[c_t:].reshape(self.zones[t].size, -1)
        return lam_T, lam_B

    def set_whitening(self) -> None:
        """Per tract, ``A`` with ``A A'`` the inverse of the negative Hessian here."""
        p = np.exp(self.log_p(self.lam_T, self.lam_B)[0])
        X = np.hstack([self.X_T, self.X_B])
        c_t, c_b = self.X_T.shape[1], self.X_B.shape[1]
        self.whiten = []
        for zones in self.zones:
            size = c_t + zones.size * c_b
            hessian = np.zeros((size, size))
            for k, z in enumerate(zones):
                centred = np.sqrt(self.H[z] * p[z])[:, None] * (X - p[z] @ X)
                own = np.concatenate([np.arange(c_t), c_t + k * c_b + np.arange(c_b)])
                hessian[np.ix_(own, own)] += centred.T @ centred
            prior = np.repeat(1.0 / np.square(self.scales), [c_t, zones.size * c_b])
            hessian[np.diag_indices(size)] += prior
            L = cholesky(hessian, lower=True)
            self.whiten.append(solve_triangular(L, np.eye(size), lower=True).T)

    def hmc(self, rng: np.random.Generator) -> float:
        """One trajectory per tract; the mean acceptance probability."""
        steps = max(1, min(30, int(round(TRAJECTORY / self.step))))
        step = self.step * rng.uniform(0.8, 1.2)
        x = self.pack(self.lam_T, self.lam_B)
        value, g_T, g_B = self.log_density(self.lam_T, self.lam_B)
        gradient = self.pack(g_T, g_B)
        momentum = [rng.standard_normal(v.size) for v in x]
        start = value - 0.5 * np.array([m @ m for m in momentum])
        for k in range(steps):
            for t, A in enumerate(self.whiten):
                momentum[t] = momentum[t] + 0.5 * step * (A.T @ gradient[t])
                x[t] = x[t] + step * (A @ momentum[t])
            lam_T, lam_B = self.unpack(x)
            value, g_T, g_B = self.log_density(lam_T, lam_B)
            gradient = self.pack(g_T, g_B)
            for t, A in enumerate(self.whiten):
                momentum[t] = momentum[t] + 0.5 * step * (A.T @ gradient[t])
        log_ratio = value - 0.5 * np.array([m @ m for m in momentum]) - start
        log_ratio = np.where(np.isfinite(log_ratio), log_ratio, -np.inf)
        accept = np.log(rng.random(self.n_tracts)) < log_ratio
        self.lam_T = np.where(accept[:, None], lam_T, self.lam_T)
        self.lam_B = np.where(accept[self.zone_tract][:, None], lam_B, self.lam_B)
        return float(np.exp(np.minimum(log_ratio, 0.0)).mean())

    def update_scales(self, rng: np.random.Generator) -> np.ndarray:
        """Both kinds of scale update; the second kind's acceptance probabilities."""
        for level, lam in enumerate((self.lam_T, self.lam_B)):
            rate = RATE + 0.5 * np.square(lam).sum()
            self.scales[level] = np.sqrt(rate / rng.gamma(SHAPE + 0.5 * lam.size))
        accepted = np.zeros(2)
        current = self.log_likelihood(self.lam_T, self.lam_B)[0].sum()
        for level in range(2):
            factor = np.exp(self.scale_step[level] * rng.standard_normal())
            lam = [self.lam_T, self.lam_B]
            lam[level] = lam[level] * factor
            proposed = self.log_likelihood(*lam)[0].sum()
            s = self.scales[level]

            def log_prior(scale):  # the inverse-gamma prior, as a density of log(scale)
                return -2.0 * SHAPE * np.log(scale) - RATE / scale**2

            log_ratio = proposed - current + log_prior(s * factor) - log_prior(s)
            accepted[level] = np.exp(min(log_ratio, 0.0))
            if rng.random() < accepted[level]:
                self.lam_T, self.lam_B = lam
                self.scales[level] = s * factor
                current = proposed
        return accepted


@dataclass
class LatentChain:
    """One chain's output. ``draws`` as in
    :class:`~pmedm_vb.solvers.integer.IntegerChain`; the traces have one entry per
    iteration after warmup."""

    draws: np.ndarray          # (kept, N) sorted cell numbers
    quadratic: np.ndarray      # e'Pe
    occupied: np.ndarray       # cells with at least one household
    scales: np.ndarray         # (iterations, 2): s_T, s_B
    accepted: np.ndarray       # rates: between block groups, within, HMC, s_T, s_B
    step: float
    seconds: float


def sample_latent(model: IntegerModel, multipliers: Multipliers, start: np.ndarray, *,
                  warmup: int, iterations: int, thin: int, seed: int, sweeps: int = 1,
                  within: float = 0.8) -> LatentChain:
    """Run one chain.

    Parameters
    ----------
    multipliers:
        Starting ``lambda`` and scales; changed in place.
    start:
        Weights the starting population is drawn from.
    sweeps:
        Household sweeps (``N`` proposals each) per iteration. One is enough: given
        ``lambda`` the households settle within a few, and what is slow is the
        alternation, which more sweeps do not speed up.
    within:
        Share of proposals that stay in the household's block group.
    """
    if not 0.0 <= within < 1.0:
        raise ValueError(f"within must be in [0, 1), got {within}")
    rng = np.random.default_rng(seed)
    cells = starting_population(model, start, rng)
    shape = (model.n_zones, model.n_units)
    m = multipliers
    whitenings = {0, warmup // 8, warmup // 4, warmup // 2}
    kept, quadratic, occupied, scales = [], [], [], []
    rates, late_steps = np.zeros(5), []
    tick = time.perf_counter()
    for i in range(warmup + iterations):
        value, moved = _swap(cells, *shape, m.cumulative(), model.y, model.rows, sweeps, within,
                             int(rng.integers(2**31)))
        w = np.bincount(cells, minlength=model.q.size).reshape(shape)
        m.set_households(w)
        if i < warmup and i in whitenings:
            m.set_whitening()
        hmc_rate = m.hmc(rng)
        scale_rates = m.update_scales(rng)
        if i < warmup:  # Robbins-Monro; the step used afterwards is the late average
            gain = min(0.5, 5.0 / (i + 1) ** 0.7)
            m.step = min(1.5, m.step * np.exp(gain * (hmc_rate - TARGET_HMC)))
            m.scale_step *= np.exp(gain * (scale_rates - TARGET_SCALE))
            if i >= 3 * warmup // 4:
                late_steps.append(np.log(m.step))
            if i == warmup - 1:
                m.step = float(np.exp(np.mean(late_steps)))
            continue
        quadratic.append(value)
        occupied.append(int((w > 0).sum()))
        scales.append(m.scales.copy())
        rates += np.concatenate([moved, [hmc_rate], scale_rates])
        if (i - warmup + 1) % thin == 0:
            kept.append(np.sort(cells).astype(np.int32))
    return LatentChain(draws=np.array(kept), quadratic=np.array(quadratic),
                       occupied=np.array(occupied), scales=np.array(scales),
                       accepted=rates / iterations, step=m.step,
                       seconds=time.perf_counter() - tick)


@nb.njit(cache=True)
def _swap(cells, n_zones, n_units, cumulative, y, rows, sweeps, within, seed):
    """``sweeps`` sweeps of replacements given ``p``; changes ``cells`` in place."""
    np.random.seed(seed)
    N = cells.size
    count = np.zeros(n_zones * n_units, np.int64)
    size = np.zeros(n_zones, np.int64)
    for j in range(N):
        count[cells[j]] += 1
        size[cells[j] // n_units] += 1
    state = _state(count, y, rows)
    scratch = _scratch(y.size, rows[5].size)
    accepted, proposed = np.zeros(2), np.zeros(2)
    for _ in range(sweeps * N):
        j = np.random.randint(N)
        old = cells[j]
        z = old // n_units
        z_new, log_base, kind = z, 0.0, 1
        if n_zones > 1 and np.random.random() >= within:
            kind = 0
            z_new = np.random.randint(n_zones - 1)
            z_new += z_new >= z
            log_base = np.log((size[z_new] + 1.0) / size[z])
        unit = np.searchsorted(cumulative[z_new], np.random.random(), side="right")
        new = z_new * n_units + min(unit, n_units - 1)
        proposed[kind] += 1
        if new == old:
            accepted[kind] += 1
            continue
        delta, n_touched, n_groups = _price(old, new, 1, state, rows, scratch)
        accept = np.log(np.random.random()) < log_base - 0.5 * delta
        _settle(accept, old, new, 1, n_touched, n_groups, state, rows, scratch)
        if accept:
            accepted[kind] += 1
            cells[j] = new
            size[z] -= 1
            size[z_new] += 1
    return _quadratic(state, rows), accepted / np.maximum(proposed, 1.0)
