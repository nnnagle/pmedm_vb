"""The inference model with the simulator's structure (``PLAN_generative.md``
version 36, §7.9): :mod:`~pmedm_vb.latent.generative`'s L0–L3 collapsed to
Gaussian moments, for one PUMA given ``θ``, ``τ`` and ``κ``.

**The model** (the simulator's module notes, items 1–4):

* ``u_b ~ N(0, τ² I)``; ``p^H_b ∝ exp(log_base_i + g_i'u_b)`` over the
  household atoms (``log_base`` with ``θ'h`` folded in; ``-inf`` on the GQ
  atoms).
* Housing units: ``DirMult(A_b, α_b π_b)``, ``π_b = ((1 − s) p^H_b, s)``,
  ``α_b = κ A_b / U_P``; ``A_b`` and ``s`` known.
* GQ persons: tract ``t``'s ``G_t`` split by ``DirMult(G_t, (β/B'_t) 1)``
  over its ``B'_t`` block groups that may hold them (``gq_ok``); each
  ``DirMult(G_b, α^G_b p^G)``, ``α^G_b = κ G_b / U_P``, ``p^G`` untilted.
* ``Y ~ N(m, Σ + S_model)``, ``Σ`` the area's (the published variances).

**Moments** (derived here). A Dirichlet-multinomial ``DirMult(N, α π)`` has
mean ``N π`` and covariance ``N (N + α)/(1 + α) (diag π − ππ')``. The vacant
atom has no table row (atoms are PUMS records; no cell counts vacant units),
so with ``μ_b = T0'p^H_b``, ``M2_b = T0' diag(p^H_b) T0``, ``ρ = 1 − s``:

    E[T0'x^H_b]   = n_b μ_b,                         n_b = ρ A_b,
    Cov[T0'x^H_b] = c_b (M2_b − ρ μ_b μ_b'),         c_b = ρ A_b (A_b + α_b)/(1 + α_b).

GQ is constant in ``U``. With ``μ^G = T0'p^G``, ``V^G = T0'(diag p^G −
p^G p^G')T0`` and ``G_b`` beta-binomial (the split's margins):

    E[T0'x^G_b]              = E[G_b] μ^G,
    Cov[T0'x^G_b, T0'x^G_b'] = δ_bb' E[c^G(G_b)] V^G + Cov(G_b, G_b') μ^G μ^G',

``c^G(g) = g² (1 + a)/(1 + a g)``, ``a = κ / U_P``. Its mean is taken off
``Y`` and its covariance added to each tract's block of ``Σ``
(:meth:`FrameLikelihood.sigma_block`); the split's covariance sums to 0 over
a tract, so the tract rows carry none of it.

**Gradient** (derived here, as ``tract_shares``' with ``c`` and ``ρ``):

    φ_bi = n_b A_bi + ½ c_b (A_bi² − 2ρ A_bi ā_b) − ½ c_b (t0_i'G_b t0_i − 2ρ t0_i'G_b μ_b),

``∂L/∂u_b = Cov_{p_b}(φ_b, g)``. The Jacobian of ``m`` is ``tract_shares``'
``U`` columns with this ``n_b``. ``U`` is the only parameter: the
``ψ`` argument of :meth:`FrameLikelihood.evaluate` is ignored, so
:func:`~pmedm_vb.latent.free_shares.fit_cut_U` and
:func:`~pmedm_vb.latent.free_shares.cut_information` apply unchanged.
"""

from __future__ import annotations

import copy
import re
import time

import numpy as np
from scipy.linalg import cho_factor
from scipy.special import betaln, gammaln

from pmedm_vb.latent.area import AreaInputs
from pmedm_vb.latent.collapsed import PairOperator
from pmedm_vb.latent.free_shares import FreeShareEvaluation
from pmedm_vb.latent.generative import BETA
from pmedm_vb.latent.tract_shares import TractShareLikelihood


def dirmult_weight(N: float, alpha: float) -> float:
    """``N (N + α)/(1 + α)``: a Dirichlet-multinomial's covariance factor."""
    return float(N) * (float(N) + float(alpha)) / (1.0 + float(alpha))


def betabinom_pmf(k: np.ndarray, n: int, a: float, b: float) -> np.ndarray:
    """``C(n, k) B(k + a, n − k + b) / B(a, b)``."""
    k = np.asarray(k, float)
    return np.exp(gammaln(n + 1.0) - gammaln(k + 1.0) - gammaln(n - k + 1.0)
                  + betaln(k + a, n - k + b) - betaln(a, b))


def split_moments(G_t: int, members: int, beta: float, a: float
                  ) -> tuple[float, float, float, float]:
    """One member's ``E[G_b]``, ``Var(G_b)``, ``Cov(G_b, G_b')`` (another
    member) and ``E[c^G(G_b)]`` under ``DirMult(G_t, (β/B') 1)`` over
    ``members = B'`` block groups (module notes)."""
    if members < 1:
        raise ValueError("a split needs a member")
    G_t = int(G_t)
    q = 1.0 / members
    f = (G_t + beta) / (1.0 + beta)
    mean, var, cov = G_t * q, G_t * q * (1.0 - q) * f, -G_t * q * q * f
    if members == 1:
        g = np.array([float(G_t)])
        w = np.ones(1)
    else:
        g = np.arange(G_t + 1, dtype=float)
        w = betabinom_pmf(g, G_t, beta * q, beta * (1.0 - q))
    c = g * g * (1.0 + a) / (1.0 + a * g)
    return mean, var, cov, float(w @ c)


class FrameLikelihood(TractShareLikelihood):
    """The collapsed likelihood of the module notes on ``area``'s layout.

    ``logb_hh``: ``(M,)`` the household atoms' log base with ``θ'h`` folded
    in, ``-inf`` on the GQ atoms. ``p_gq``: ``(M,)`` ``p^G``, 0 off the GQ
    atoms. ``A``, ``gq_ok``: per block group of ``area``; ``G_tract`` per
    tract of ``area``; ``units`` ``U_P`` (the whole frame's, dropped block
    groups included)."""

    def __init__(self, area: AreaInputs, G: np.ndarray, logb_hh: np.ndarray,
                 pairs: PairOperator, A: np.ndarray, vacancy: float, kappa: float,
                 units: float, p_gq: np.ndarray, G_tract: np.ndarray, gq_ok: np.ndarray,
                 beta: float = BETA):
        logb_hh = np.asarray(logb_hh, float)
        zones = np.repeat(logb_hh[:, None], area.B, axis=1)
        super().__init__(area, G, zones, pairs, float(units), float(kappa))
        A = np.asarray(A, float)
        gq_ok = np.asarray(gq_ok, bool)
        G_tract = np.asarray(G_tract, np.int64)
        if A.shape != (area.B,) or gq_ok.shape != (area.B,):
            raise ValueError("A and gq_ok need one entry per block group")
        if G_tract.shape != (area.n_tracts,):
            raise ValueError("G_tract needs one entry per tract")
        if not 0.0 <= vacancy < 1.0:
            raise ValueError("vacancy must be in [0, 1)")
        p_gq = np.asarray(p_gq, float)
        if np.isfinite(logb_hh[p_gq > 0]).any():
            raise ValueError("an atom is both a household (finite log base) and GQ (p_gq > 0)")
        self.A, self.vacancy, self.rho = A, float(vacancy), 1.0 - float(vacancy)
        a = float(kappa) / float(units)
        self.n_fixed = self.rho * A
        self.c_fixed = self.rho * np.array([dirmult_weight(x, a * x) for x in A])
        self._gq(p_gq, G_tract, gq_ok, float(beta), a)

    # -- GQ ---------------------------------------------------------------------

    def _gq(self, p_gq, G_tract, gq_ok, beta, a) -> None:
        pairs = self.pairs
        Pu = pairs.aggregate(p_gq[:, None])
        mu = (pairs.TuT @ Pu)[:, 0]
        V = pairs.unpack(pairs.second_moments(Pu)[:, 0]) - np.outer(mu, mu)
        mu_s, V_s = mu[self.src], V[np.ix_(self.src, self.src)]
        outer = np.outer(mu_s, mu_s)
        EG = np.zeros(self.area.B)
        blocks, splits = [], []
        for t, tract in enumerate(self.tracts):
            n = tract["rows"].size
            blk = np.zeros((n, n))
            members = list(tract["members"])
            ok = [j for j, b in enumerate(members) if gq_ok[b]]
            if G_tract[t] > 0:
                if not ok:
                    raise ValueError(f"tract {t} has GQ persons and no block group may hold them")
                mean, var, cov, ec = split_moments(G_tract[t], len(ok), beta, a)
                splits.append({"members": ok, "mean": mean, "var": var, "cov": cov, "ec": ec})
                for j in ok:
                    EG[members[j]] = mean
                    lj = tract["local"][j]
                    blk[np.ix_(lj, lj)] += ec * V_s + var * outer
                    for k in ok:
                        if k != j:
                            blk[np.ix_(lj, tract["local"][k])] += cov * outer
            else:
                splits.append(None)
            blocks.append(0.5 * (blk + blk.T))
        self.gq_mean = self.stack_weighted(np.repeat(mu[:, None], self.area.B, axis=1), EG)
        self.gq_blocks, self.gq_expected, self.gq_splits = blocks, EG, splits
        self.gq_mu, self.gq_V = mu, V
        self.Y_fit = self.area.Y - self.gq_mean

    def survey_block(self, t: int) -> np.ndarray:
        """``Σ_tt`` (a fresh array): the dense block given to
        :meth:`with_sigma_blocks`, else the area's diagonal."""
        blocks = getattr(self, "dense_blocks", None)
        return blocks[t].copy() if blocks is not None else super().sigma_block(t)

    def sigma_block(self, t: int) -> np.ndarray:
        return self.survey_block(t) + self.gq_blocks[t]

    def with_sigma_blocks(self, blocks: list) -> FrameLikelihood:
        """A shallow copy with ``Σ`` dense within each tract (``blocks[t]`` in
        tract ``t``'s local layout, symmetric positive definite; tracts
        independent), as ``tract_shares.DenseTractShareLikelihood``. The
        area's ``Σ`` must carry no replicate factor."""
        if self.Lr is not None:
            raise ValueError("dense blocks replace the replicate factor: none expected")
        if len(blocks) != len(self.tracts):
            raise ValueError("one block per tract")
        out = copy.copy(self)
        dense = []
        for tract, blk in zip(self.tracts, blocks):
            blk = np.asarray(blk, float)
            n = tract["rows"].size
            if blk.shape != (n, n):
                raise ValueError("a block does not match its tract's rows")
            dense.append(0.5 * (blk + blk.T))
        out.dense_blocks = dense
        return out

    # -- parameters ---------------------------------------------------------------

    @property
    def n_params(self) -> int:
        return self.Z * self.K

    # -- evaluation -----------------------------------------------------------------

    def evaluate(self, theta_P, U, psi_free=None, *, gradient: bool = True
                 ) -> FreeShareEvaluation:
        """``ψ`` is ignored (module notes)."""
        from scipy.linalg import cho_solve

        pairs = self.pairs
        start = time.perf_counter()
        n, c, rho = self.n_fixed, self.c_fixed, self.rho
        p = self.probabilities(theta_P, U)
        Pu = pairs.aggregate(p)
        mu = pairs.TuT @ Pu                                   # (J0, B)
        Wp = pairs.second_moments(Pu)
        m = self.stack_weighted(mu, n)
        factors = []
        for t, tract in enumerate(self.tracts):
            Bt = self.sigma_block(t)
            for j, b in enumerate(tract["members"]):
                if c[b] == 0.0:
                    continue
                V = pairs.unpack(Wp[:, b])
                V -= rho * np.outer(mu[:, b], mu[:, b])
                local = tract["local"][j]
                Bt[np.ix_(local, local)] += c[b] * V[np.ix_(self.src, self.src)]
            try:
                factors.append(cho_factor(Bt, lower=True, overwrite_a=False,
                                          check_finite=False))
            except np.linalg.LinAlgError as err:
                raise np.linalg.LinAlgError(self.diagnose(t, Bt, str(err))) from err
        X, K_factor = [None] * len(factors), None
        logdet = sum(2.0 * float(np.log(np.diag(f[0])).sum()) for f in factors)
        if self.Lr is not None:
            K = np.eye(self.Lr.shape[1])
            for k, (tract, f) in enumerate(zip(self.tracts, factors)):
                X[k] = cho_solve(f, tract["Lr"], check_finite=False)
                K += tract["Lr"].T @ X[k]
            K_factor = cho_factor(K, lower=True, check_finite=False)
            logdet += 2.0 * float(np.log(np.diag(K_factor[0])).sum())
        e = self.Y_fit - m
        r = self._solve(factors, X, K_factor, e)
        quad = float(e @ r)
        ev = FreeShareEvaluation(loglik=-0.5 * quad - 0.5 * logdet, quad=quad, logdet=logdet,
                                 m=m, mu=mu, p=p, shares=self.A / max(self.A.sum(), 1.0), n=n,
                                 c=c, dc=np.zeros_like(c), factors=factors, X=X,
                                 K_factor=K_factor, r=r)
        if gradient:
            self._gradient(ev, Pu)
        ev.timings["total"] = time.perf_counter() - start
        return ev

    def _gradient(self, ev: FreeShareEvaluation, Pu: np.ndarray) -> None:
        pairs, B, rho = self.pairs, self.area.B, self.rho
        w0 = self.residual_weights(ev.r)
        A = pairs.Tu @ w0                                     # (U, B)
        abar = (ev.mu * w0).sum(axis=0)
        packed = np.zeros((pairs.n_pairs, B))
        Gmu = np.zeros((pairs.J0, B))
        for b in range(B):
            G0 = self.fold(self.zone_inverse(ev, b))
            packed[:, b] = pairs.pack(G0)
            Gmu[:, b] = G0 @ ev.mu[:, b]
        Q = pairs.quadratic_forms(packed)
        sig = pairs.Tu @ Gmu
        n, c = ev.n[None, :], ev.c[None, :]
        phi = (n * A + 0.5 * c * (A * A - 2.0 * rho * A * abar[None, :])
               - 0.5 * c * (Q - 2.0 * rho * sig))
        ev.grad_U = self.covariance_with_h(ev.p, pairs.expand(phi))

    def jacobian(self, ev: FreeShareEvaluation) -> np.ndarray:
        """``∂m/∂U`` (``n_rows × B K``, dense)."""
        B, K = self.area.B, self.K
        J = np.zeros((self.area.n_rows, self.n_params))
        for b in range(B):
            p = ev.p[:, b]
            gbar = self.H.T @ p
            Cb = (self.pairs.TuT @ self.pairs.aggregate(p[:, None] * self.H)
                  - np.outer(ev.mu[:, b], gbar))
            J[np.ix_(self.local_rows(b), np.arange(b * K, (b + 1) * K))] = ev.n[b] * Cb[self.src]
        return J

    def diagnose(self, t: int, Bt: np.ndarray, message: str) -> str:
        """Why tract ``t``'s block failed: per part (``Σ``'s diagonal, GQ,
        households) its smallest eigenvalue and whether it is finite, and the
        failing local row's values."""
        tract = self.tracts[t]
        Sig = self.survey_block(t)
        d = np.diag(Sig)
        G = self.gq_blocks[t]
        Hh = Bt - Sig - G
        parts = []
        for name, P in (("Sigma", Sig), ("GQ", G), ("households", Hh), ("all", Bt)):
            fin = bool(np.isfinite(P).all())
            ev = float(np.linalg.eigvalsh(P).min()) if fin else float("nan")
            parts.append(f"{name}: finite {fin}, min eigenvalue {ev:.4g}")
        m = re.search(r"(\d+)-th", message) or re.search(r"info = \[(\d+)\]", message)
        row = ""
        if m:
            i = int(m.group(1)) - 1
            J_T = self.area.J_T
            where = (f"tract cell {self.area.tract_cells[i]!r}" if i < J_T else
                     f"local row {i} (block-group cell)")
            row = (f"; failing row {i}, {where}: Sigma {d[i]:.4g}, GQ {G[i, i]:.4g}, "
                   f"households {Hh[i, i]:.4g}, Y {self.area.Y[tract['rows'][i]]:.6g}")
        return f"tract {t} ({self.area.tracts[t]}): {message}; " + "; ".join(parts) + row

    def with_data(self, Y: np.ndarray) -> FrameLikelihood:
        """A shallow copy fitted to other data ``Y`` (the area's rows), the
        same ``Σ`` and model."""
        out = copy.copy(self)
        Y = np.asarray(Y, float)
        if Y.shape != self.area.Y.shape:
            raise ValueError("Y must have the area's rows")
        out.Y_fit = Y - self.gq_mean
        return out


def frame_conditional_moments(engine: FrameLikelihood, ev: FreeShareEvaluation,
                              cells: np.ndarray) -> dict:
    """Per block group, the conditional mean and variance of its counts in
    the base ``cells`` (households and GQ persons) given ``Y`` and ``U`` (the
    ``U`` of ``ev``), and their means given ``U`` alone (module notes; derived
    here): with ``K_b = Cov(T0'x_b, Y_t)`` on its tract's rows,

        E = E[T0'x_b] + K_b [S⁻¹(Y − m)]_t,    Var = diag Cov(T0'x_b) − diag(K_b [S⁻¹]_tt K_b'),

    ``Cov(T0'x_b, Y_t)`` the household part ``c_b (M2_b − ρ μ_b μ_b')`` on
    ``b``'s own positions and the GQ part on each GQ member's. ``negative``:
    conditional variances below 0 (set to 0)."""
    pairs, B, rho = engine.pairs, engine.area.B, engine.rho
    cells = np.asarray(cells)
    src = engine.src
    Pu = pairs.aggregate(ev.p)
    Wp = pairs.second_moments(Pu)
    inverses = engine.tract_inverses(ev)
    muG, VG = engine.gq_mu, engine.gq_V
    outerG = np.outer(muG[cells], muG[src])
    VG_rows = VG[np.ix_(cells, src)]
    C = cells.size
    mean, var, prior = np.zeros((B, C)), np.zeros((B, C)), np.zeros((B, C))
    negative = 0
    for t, tract in enumerate(engine.tracts):
        rows = tract["rows"]
        r_t, inv = ev.r[rows], inverses[t]
        split = engine.gq_splits[t]
        for j, b in enumerate(tract["members"]):
            K = np.zeros((C, rows.size))
            mu = ev.mu[:, b]
            cb = ev.c[b]
            M2 = pairs.unpack(Wp[:, b])
            d = cb * (np.diag(M2)[cells] - rho * mu[cells] ** 2)
            K[:, tract["local"][j]] += cb * (M2[np.ix_(cells, src)] - rho * np.outer(mu[cells],
                                                                                      mu[src]))
            pm = ev.n[b] * mu[cells]
            if split is not None and j in split["members"]:
                pm = pm + split["mean"] * muG[cells]
                d = d + split["ec"] * np.diag(VG)[cells] + split["var"] * muG[cells] ** 2
                for k in split["members"]:
                    blockG = (split["ec"] * VG_rows + split["var"] * outerG if k == j
                              else split["cov"] * outerG)
                    K[:, tract["local"][k]] += blockG
            v = d - np.einsum("ij,ij->i", K @ inv, K)
            constant = d <= 1e-12 * np.maximum(np.abs(pm), 1.0)
            negative += int(((v < 0) & ~constant).sum())
            mean[b], var[b], prior[b] = pm + K @ r_t, np.maximum(v, 0.0), pm
    return {"mean": mean, "var": var, "prior_mean": prior, "negative": negative}


def frame_engine(area: AreaInputs, H: np.ndarray, theta: np.ndarray, G: np.ndarray,
                 log_base: np.ndarray, household: np.ndarray, pairs: PairOperator,
                 A: np.ndarray, vacancy: float, kappa: float, units: float,
                 G_tract: np.ndarray, gq_ok: np.ndarray, beta: float = BETA) -> FrameLikelihood:
    """:class:`FrameLikelihood` from the simulator's inputs: ``log_base``
    ``(M,)`` ``log q + d log γ`` over every atom, ``household`` a boolean
    over the atoms; ``θ'h`` folded into the households' log base, ``p^G ∝
    exp(log_base)`` over the GQ atoms (``generative.gq_probabilities``)."""
    log_base = np.asarray(log_base, float)
    household = np.asarray(household, bool)
    offset = np.asarray(H @ np.asarray(theta, float), float).ravel()
    logb_hh = np.where(household, log_base + offset, -np.inf)
    lg = np.where(household, -np.inf, log_base)
    p_gq = np.exp(lg - lg[~household].max())
    p_gq /= p_gq.sum()
    return FrameLikelihood(area, G, logb_hh, pairs, A, vacancy, kappa, units, p_gq, G_tract,
                           gq_ok, beta)


__all__ = ["FrameLikelihood", "betabinom_pmf", "dirmult_weight", "frame_conditional_moments",
           "frame_engine", "split_moments"]
