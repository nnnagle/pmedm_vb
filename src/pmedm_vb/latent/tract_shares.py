"""The cut form of model version 5 with tract rows: block groups as zones,
several to a tract (step 6, ``PLAN_latent_step6.md`` version 3, §6).

:class:`~pmedm_vb.latent.free_shares.FreeShareLikelihood` assumes the
regional layout (a zone per tract, no tract rows) and refuses any other;
it is left unchanged. This module extends its likelihood, gradient,
information, conditional moments and the realized MAP to the layout of
:class:`~pmedm_vb.latent.area.AreaInputs` with tract rows, as step 2's
:class:`~pmedm_vb.latent.collapsed.CollapsedLikelihood` handles it for
model version 2.

**Likelihood** (derived here; ``free_shares``' notation). With shares
``s``, ``n_b = N_A s_b`` and ``c_b = φ_b N_A s_b``, and ``D_b`` reaching
block group ``b``'s own rows and its tract's rows (``E`` the base cells' map
to a block group's local positions):

    m = Σ_b n_b D_b E μ_b,
    S = Σ + Σ_b c_b D_b E V_b E'D_b',   V_b = T0'(diag p_b - p_b p_b')T0,

block diagonal by tract (``B_t = D_t + Σ_{b∈t} c_b E_b V_b E_b'``, local
layout) plus the survey's low rank (Woodbury, as step 2's engine).

**Gradient** (derived here). Every formula of ``free_shares`` holds with a
block group's quantities read through ``D_b``: ``w_b = E'D_b' r`` (its
residual weights on the base cells, tract rows and own rows summed;
:meth:`TractShareLikelihood.residual_weights`), ``A_bi = t0_i'w_b``,
``ā_b = μ_b'w_b`` and ``G_b = E'D_b'[S⁻¹]_tt D_b E`` (``t`` its tract;
:meth:`~pmedm_vb.latent.collapsed.CollapsedLikelihood.fold` of the tract
inverse's block on ``b``'s local positions):

    φ_bi = n_b A_bi + ½ c_b (A_bi² - 2 A_bi ā_b) - ½ c_b (t0_i'G_b t0_i - 2 t0_i'G_b μ_b),
    ∂L/∂n_b = ā_b,   ∂L/∂c_b = ½ (E_{p_b}[A²] - ā_b²) - ½ (E_{p_b}[t0'G_b t0] - μ_b'G_b μ_b).

``dS`` is block diagonal by tract, so only ``[S⁻¹]_tt`` enters.

**Jacobian** (:meth:`TractShareLikelihood.jacobian`): ``∂m/∂u_b = n_b D_b E
Cov_{p_b}(t0, g)``, ``∂m/∂ψ_j = Σ_b N_A s_j (δ_bj - s_b) D_b E μ_b``; block
groups of one tract share its rows, so the ``ψ`` columns accumulate there.

**Conditional moments** (:func:`tract_conditional_moments`): a block
group's functional ``g`` given ``Y`` and the shares, with
``κ_g = T0'diag(p_b)g - μ_b Eg``:
``E = n_b Eg + c_b κ_g'w_b``, ``Var = c_b (E2 - Eg²) - c_b² κ_g'G_b κ_g``
(``Cov(Y, f_b) = c_b D_b E κ_g``).

**Realized MAP** (:func:`solve_conditional_fixed_shares_tracts`): as
:func:`~pmedm_vb.latent.free_shares.solve_conditional_fixed_shares`, with
``Σ`` diagonal (``λ = 1``, step 5c) or dense per tract (§24,
:class:`DenseTractShareLikelihood`). Its dual
``f(λ) = λ'Y + W Σ_b s_b log Σ_i p_bi exp{-(N_A/W) t0_i'E'D_b'λ} + ½ λ'Σλ``
separates by tract, and so does its Hessian
``Σ + (N_A²/W) Σ_b D_b E (T0'diag(r_b)T0 - u_b u_b'/s_b) E'D_b'``: Newton
solves per tract, with one line search on ``f``.

**Dense ``Σ`` per tract** (``PLAN_latent_step6.md`` version 17, §24 item 3):
``Σ`` block diagonal by tract, each block dense. The tract block ``B_t``
and the realized MAP's Hessian are dense already, so only ``Σ_tt``'s source
changes (:meth:`TractShareLikelihood.sigma_block`); the diagonal path is
unchanged.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise

import numpy as np
import scipy.sparse as sp
from scipy.linalg import cho_factor, cho_solve, cholesky, solve_triangular
from scipy.special import logsumexp

from pmedm_vb.assemble.sigma import Sigma
from pmedm_vb.latent.area import AreaInputs
from pmedm_vb.latent.collapsed import PairOperator
from pmedm_vb.latent.free_shares import (
    SHARE_PRIOR,
    FreeShareEvaluation,
    FreeShareFit,
    FreeShareLikelihood,
    FreeSharePosterior,
    covariance_weights,
    cut_information,
    draw_cut_totals,
    shares_to_psi,
    softmax_shares,
)
from pmedm_vb.latent.posterior import Functionals
from pmedm_vb.latent.region_engine import RegionLikelihood

# --------------------------------------------------------------------------
# The area without some block groups
# --------------------------------------------------------------------------


def drop_block_groups(area: AreaInputs, keep: np.ndarray) -> AreaInputs:
    """``area`` with only the block groups ``keep`` (boolean, ``B``): their
    own rows removed from ``Y`` and ``Σ``, the tract rows kept. ``Σ`` must be
    untapered."""
    keep = np.asarray(keep, bool)
    if keep.shape != (area.B,):
        raise ValueError("keep must have one entry per block group")
    sigma = area.sigma
    if sigma.is_tapered:
        raise ValueError("drop_block_groups expects an untapered Sigma")
    J_T, nT, B = area.J_T, area.n_tracts, area.B
    tract_rows = np.arange(J_T * nT)
    bg = J_T * nT + (np.arange(area.J_B)[:, None] * B + np.flatnonzero(keep)[None, :]).ravel()
    rows = np.concatenate([tract_rows, bg])
    l = None if sigma.l is None else sigma.l[rows]
    new_sigma = Sigma(v=sigma.v[rows], l=l, alpha=sigma.alpha, prior_var=sigma.prior_var)
    tracts_used = np.unique(area.bg_tract[keep])
    if tracts_used.size != nT:
        raise ValueError("dropping these block groups would leave a tract empty")
    checks = dict(area.checks)
    checks["block_groups_dropped"] = [g for g, k in zip(area.block_groups, keep) if not k]
    return AreaInputs(
        puma=area.puma, tracts=list(area.tracts),
        block_groups=[g for g, k in zip(area.block_groups, keep) if k],
        bg_tract=area.bg_tract[keep], tract_cells=list(area.tract_cells),
        bg_cells=list(area.bg_cells), columns=area.columns, Y=area.Y[rows], sigma=new_sigma,
        households=area.households[keep], gq=area.gq[keep], N_puma=area.N_puma,
        n_puma=area.n_puma, checks=checks)


def diagonal_sigma(variance: np.ndarray, prior_var: float) -> Sigma:
    """``Σ = diag(variance) + ω² I`` (``λ = 1``; no replicate factor)."""
    return Sigma(v=np.asarray(variance, float), l=None, alpha=1.0, prior_var=float(prior_var))


def with_tables(area: AreaInputs, Y: np.ndarray, sigma: Sigma, households: np.ndarray,
                gq: np.ndarray) -> AreaInputs:
    """``area``'s layout with other tables (a simulated survey's)."""
    if Y.shape != area.Y.shape or sigma.v.shape != area.Y.shape:
        raise ValueError("Y and Sigma must have the area's rows")
    return AreaInputs(
        puma=area.puma, tracts=list(area.tracts), block_groups=list(area.block_groups),
        bg_tract=area.bg_tract, tract_cells=list(area.tract_cells),
        bg_cells=list(area.bg_cells), columns=area.columns, Y=np.asarray(Y, float),
        sigma=sigma, households=np.asarray(households, float), gq=np.asarray(gq, float),
        N_puma=area.N_puma, n_puma=area.n_puma, checks=dict(area.checks))


def stacked(area: AreaInputs, Y_T: np.ndarray, Y_B: np.ndarray) -> np.ndarray:
    """``[vec(Y_T); vec(Y_B)]`` (cell-major, area fastest) from
    ``(n_tracts × J_T)`` and ``(B × J_B)`` tables."""
    if Y_T.shape != (area.n_tracts, area.J_T) or Y_B.shape != (area.B, area.J_B):
        raise ValueError("tables do not match the area's layout")
    return np.concatenate([np.asarray(Y_T, float).T.ravel(), np.asarray(Y_B, float).T.ravel()])


# --------------------------------------------------------------------------
# The likelihood
# --------------------------------------------------------------------------


class TractShareLikelihood(FreeShareLikelihood):
    """Model version 5's collapsed likelihood given the shares, with tract
    rows (module notes). ``FreeShareLikelihood``'s objective, information,
    cut fit and priors apply unchanged through the methods overridden here."""

    def __init__(self, area: AreaInputs, G: np.ndarray, logb_zones: np.ndarray,
                 pairs: PairOperator, N_A: float, kappa: float,
                 share_prior: float = SHARE_PRIOR):
        RegionLikelihood.__init__(self, area, G, logb_zones, pairs)
        self.N_A, self.kappa = float(N_A), float(kappa)
        self.share_prior = float(share_prior)
        onehot = np.zeros((area.B, area.n_tracts))
        onehot[np.arange(area.B), area.bg_tract] = 1.0
        self._onehot = onehot
        self._where = {}
        for t, tract in enumerate(self.tracts):
            for j, b in enumerate(tract["members"]):
                self._where[int(b)] = (t, j)

    # -- layout ------------------------------------------------------------

    def stack_weighted(self, mu: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """``Σ_b w_b D_b E μ_b`` over the stacked rows (``μ``: ``J0 × B``)."""
        weighted = np.asarray(mu, float) * np.asarray(weights, float)[None, :]
        m_T = weighted[self.ts] @ self._onehot
        m_B = weighted[self.bs]
        return np.concatenate([m_T.ravel(), m_B.ravel()])

    def residual_weights(self, x: np.ndarray) -> np.ndarray:
        """``E'D_b' x`` for every block group (``J0 × B``; ``x`` stacked)."""
        area, J_T, J_B = self.area, self.area.J_T, self.area.J_B
        out = np.zeros((self.pairs.J0, area.B))
        for tract in self.tracts:
            r = x[tract["rows"]]
            for j, b in enumerate(tract["members"]):
                out[self.ts, b] += r[:J_T]
                out[self.bs, b] += r[J_T + j * J_B: J_T + (j + 1) * J_B]
        return out

    def local_rows(self, b: int) -> np.ndarray:
        """Stacked rows of ``D_b`` in local order (tract rows, then own rows)."""
        t, j = self._where[int(b)]
        tract = self.tracts[t]
        return tract["rows"][tract["local"][j]]

    # -- inverses -----------------------------------------------------------

    def tract_inverses(self, ev: FreeShareEvaluation) -> list[np.ndarray]:
        """``[S⁻¹]_tt`` per tract, computed once per evaluation."""
        cached = getattr(ev, "_tract_inverses", None)
        if cached is None:
            cached = [self.tract_inverse(f, Xt, ev.K_factor) for f, Xt in zip(ev.factors, ev.X)]
            ev._tract_inverses = cached
        return cached

    def zone_inverse(self, ev: FreeShareEvaluation, b: int) -> np.ndarray:
        """``D_b'[S⁻¹]_tt D_b`` in block group ``b``'s local order."""
        t, j = self._where[int(b)]
        local = self.tracts[t]["local"][j]
        return self.tract_inverses(ev)[t][np.ix_(local, local)]

    def sigma_block(self, t: int) -> np.ndarray:
        """``Σ_tt`` in tract ``t``'s local layout (a fresh array): here
        ``diag(d)``; :class:`DenseTractShareLikelihood` gives a dense block."""
        return np.diag(self.d[self.tracts[t]["rows"]])

    # -- evaluation -----------------------------------------------------------

    def evaluate(self, theta_P, U, psi_free, *, gradient: bool = True) -> FreeShareEvaluation:
        pairs = self.pairs
        start = time.perf_counter()
        s = softmax_shares(psi_free)
        n = self.N_A * s
        c, dc = covariance_weights(s, self.N_A, self.kappa)
        p = self.probabilities(theta_P, U)
        Pu = pairs.aggregate(p)
        mu = pairs.TuT @ Pu                                   # (J0, B)
        Wp = pairs.second_moments(Pu)
        m = self.stack_weighted(mu, n)
        factors = []
        for t, tract in enumerate(self.tracts):
            Bt = self.sigma_block(t)
            for j, b in enumerate(tract["members"]):
                V = pairs.unpack(Wp[:, b])
                V -= np.outer(mu[:, b], mu[:, b])
                local = tract["local"][j]
                Bt[np.ix_(local, local)] += c[b] * V[np.ix_(self.src, self.src)]
            factors.append(cho_factor(Bt, lower=True, overwrite_a=True, check_finite=False))
        X, K_factor = [None] * len(factors), None
        logdet = sum(2.0 * float(np.log(np.diag(f[0])).sum()) for f in factors)
        if self.Lr is not None:
            K = np.eye(self.Lr.shape[1])
            for k, (tract, f) in enumerate(zip(self.tracts, factors)):
                X[k] = cho_solve(f, tract["Lr"], check_finite=False)
                K += tract["Lr"].T @ X[k]
            K_factor = cho_factor(K, lower=True, check_finite=False)
            logdet += 2.0 * float(np.log(np.diag(K_factor[0])).sum())
        e = self.area.Y - m
        r = self._solve(factors, X, K_factor, e)
        quad = float(e @ r)
        ev = FreeShareEvaluation(loglik=-0.5 * quad - 0.5 * logdet, quad=quad, logdet=logdet,
                                 m=m, mu=mu, p=p, shares=s, n=n, c=c, dc=dc, factors=factors,
                                 X=X, K_factor=K_factor, r=r)
        if gradient:
            self._gradient(ev, Pu)
        ev.timings["total"] = time.perf_counter() - start
        return ev

    def _gradient(self, ev: FreeShareEvaluation, Pu: np.ndarray) -> None:
        pairs, B = self.pairs, self.area.B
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
        phi = n * A + 0.5 * c * (A * A - 2.0 * A * abar[None, :]) - 0.5 * c * (Q - 2.0 * sig)
        ev.grad_U = self.covariance_with_h(ev.p, pairs.expand(phi))
        EA2 = (Pu * A * A).sum(axis=0)
        EQ = (Pu * Q).sum(axis=0)
        muGmu = (Pu * sig).sum(axis=0)
        dL_dc = 0.5 * (EA2 - abar ** 2) - 0.5 * (EQ - muGmu)
        ev.grad_s = self.N_A * abar + dL_dc * ev.dc
        s = ev.shares
        ev.grad_psi = (s * (ev.grad_s - float(s @ ev.grad_s)))[:-1]

    # -- Jacobian -----------------------------------------------------------

    def jacobian(self, ev: FreeShareEvaluation) -> np.ndarray:
        """``J = ∂m/∂x`` (``n_rows × n_params``, dense; module notes)."""
        B, K = self.area.B, self.K
        J = np.zeros((self.area.n_rows, self.n_params))
        rows_of = [self.local_rows(b) for b in range(B)]
        for b in range(B):
            p = ev.p[:, b]
            gbar = self.H.T @ p
            Cb = (self.pairs.TuT @ self.pairs.aggregate(p[:, None] * self.H)
                  - np.outer(ev.mu[:, b], gbar))
            J[np.ix_(rows_of[b], np.arange(b * K, (b + 1) * K))] = ev.n[b] * Cb[self.src]
        s = ev.shares
        for j in range(B - 1):
            col = B * K + j
            for b in range(B):
                coef = self.N_A * s[j] * ((1.0 if b == j else 0.0) - s[b])
                J[rows_of[b], col] += coef * ev.mu[self.src, b]
        return J


def tract_share_engine(area: AreaInputs, H: np.ndarray, theta: np.ndarray, G: np.ndarray,
                       logb_zones: np.ndarray, pairs: PairOperator, N_A: float, kappa: float,
                       share_prior: float = SHARE_PRIOR) -> TractShareLikelihood:
    """:class:`TractShareLikelihood` with ``θ_P'h`` folded into the block
    groups' log bases (evaluate with ``θ_P = 0``), as
    :func:`~pmedm_vb.latent.free_shares.free_share_engine`."""
    offset = np.asarray(H, float) @ np.asarray(theta, float)
    return TractShareLikelihood(area, G, np.asarray(logb_zones, float) + offset[:, None],
                                pairs, N_A, kappa, share_prior)


class DenseTractShareLikelihood(TractShareLikelihood):
    """:class:`TractShareLikelihood` with ``Σ`` dense within each tract
    (``PLAN_latent_step6.md`` §24 item 3): ``sigma_blocks[t]`` is ``Σ_tt`` in
    tract ``t``'s local layout (:meth:`~pmedm_vb.latent.area.AreaInputs.tract_rows`),
    symmetric positive definite; tracts independent. Every formula of the
    module notes holds with ``B_t = Σ_tt + Σ_{b∈t} c_b E_b V_b E_b'``. The
    area's own ``Σ`` must carry no replicate factor (it is otherwise unused)."""

    def __init__(self, area: AreaInputs, G: np.ndarray, logb_zones: np.ndarray,
                 pairs: PairOperator, N_A: float, kappa: float, sigma_blocks: list,
                 share_prior: float = SHARE_PRIOR):
        super().__init__(area, G, logb_zones, pairs, N_A, kappa, share_prior)
        if self.Lr is not None:
            raise ValueError("a dense Sigma per tract replaces the replicate factor: pass an "
                             "area whose Sigma has none")
        if len(sigma_blocks) != len(self.tracts):
            raise ValueError("one Sigma block per tract")
        blocks = []
        for tract, blk in zip(self.tracts, sigma_blocks):
            blk = np.asarray(blk, float)
            n = tract["rows"].size
            if blk.shape != (n, n):
                raise ValueError("a Sigma block does not match its tract's rows")
            blocks.append(0.5 * (blk + blk.T))
        self.sigma_blocks = blocks

    def sigma_block(self, t: int) -> np.ndarray:
        return self.sigma_blocks[t].copy()


def dense_tract_share_engine(area: AreaInputs, H: np.ndarray, theta: np.ndarray, G: np.ndarray,
                             logb_zones: np.ndarray, pairs: PairOperator, N_A: float,
                             kappa: float, sigma_blocks: list,
                             share_prior: float = SHARE_PRIOR) -> DenseTractShareLikelihood:
    """:func:`tract_share_engine` with a dense ``Σ`` per tract."""
    offset = np.asarray(H, float) @ np.asarray(theta, float)
    return DenseTractShareLikelihood(area, G, np.asarray(logb_zones, float) + offset[:, None],
                                     pairs, N_A, kappa, sigma_blocks, share_prior)


# --------------------------------------------------------------------------
# Gaussian conditioning, posterior draws
# --------------------------------------------------------------------------



def atom_products(T0: sp.spmatrix, G: sp.spmatrix, chunk: int = 20000) -> sp.csc_matrix:
    """The ``(J0·F, M)`` matrix whose column ``i`` is ``T0[i, :] ⊗ G[i, :]``,
    so that ``(H @ p).reshape(J0, F) = T0'diag(p)G`` for every column of
    ``p`` in one sparse-dense product. Its nonzeros are
    ``Σ_i nnz(T0[i]) nnz(G[i])``; built in chunks of atoms, already sorted,
    so no conversion is needed."""
    T0, G = sp.csr_matrix(T0, dtype=float), sp.csr_matrix(G, dtype=float)
    T0.sum_duplicates()
    G.sum_duplicates()
    M, J0 = T0.shape
    F = G.shape[1]
    a, g = np.diff(T0.indptr), np.diff(G.indptr)
    per_atom = a.astype(np.int64) * g
    indptr = np.concatenate([[0], np.cumsum(per_atom)])
    nnz = int(indptr[-1])
    idx_dtype = np.int32 if max(nnz, J0 * F) < 2 ** 31 else np.int64
    indices = np.empty(nnz, dtype=idx_dtype)
    data = np.empty(nnz)
    for lo in range(0, M, chunk):
        hi = min(lo + chunk, M)
        t_lo, t_hi = T0.indptr[lo], T0.indptr[hi]
        cnt = np.repeat(g[lo:hi], a[lo:hi])               # per T0 entry, its row's G entries
        atom = np.repeat(np.arange(lo, hi), a[lo:hi])
        te = np.repeat(np.arange(t_lo, t_hi), cnt)
        within = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        gpos = np.repeat(G.indptr[atom], cnt) + within
        out = slice(indptr[lo], indptr[hi])
        indices[out] = T0.indices[te].astype(np.int64) * F + G.indices[gpos]
        data[out] = T0.data[te] * G.data[gpos]
    return sp.csc_matrix((data, indices, indptr.astype(idx_dtype)), shape=(J0 * F, M))


def split_rows(H: sp.spmatrix, parts: int) -> list:
    """``H`` (from :func:`atom_products`) as ``parts`` CSR blocks of rows,
    for :func:`block_group_parts` on that many threads."""
    H = sp.csr_matrix(H)
    cuts = np.linspace(0, H.shape[0], parts + 1).astype(int)
    return [H[lo:hi] for lo, hi in pairwise(cuts)]


def block_group_parts(ev: FreeShareEvaluation, G: sp.spmatrix, GG: sp.spmatrix,
                      H: sp.spmatrix | list, J0: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every block group's ``E_p g`` and ``E_p g²`` (``F × B``) and
    ``T0'diag(p_b)G`` (``J0 × F × B``), from :func:`atom_products`; ``H`` a
    list (:func:`split_rows`) runs its blocks on as many threads (scipy's
    sparse product releases the GIL)."""
    P = np.asarray(ev.p, dtype=float)
    Eg = np.asarray(G.T @ P)
    E2 = np.asarray(GG.T @ P)
    if isinstance(H, list) and len(H) > 1:
        with ThreadPoolExecutor(len(H)) as pool:
            HP = np.vstack(list(pool.map(lambda A: A @ P, H)))
    else:
        HP = (H[0] if isinstance(H, list) else H) @ P
    K = np.asarray(HP).reshape(J0, G.shape[1], P.shape[1])
    return Eg, E2, K


def tract_conditional_moments(engine: TractShareLikelihood, ev: FreeShareEvaluation,
                              fun: Functionals, T0: sp.spmatrix,
                              GG: sp.spmatrix | None = None, H: sp.spmatrix | list | None = None
                              ) -> tuple[np.ndarray, np.ndarray, int]:
    """``(B, F)`` conditional means and variances of every block group's
    functionals given ``Y`` and the shares (module notes); ``H`` from
    :func:`atom_products` (built if not given)."""
    G = fun.G
    GG = G.multiply(G).tocsc() if GG is None else GG
    T0 = sp.csr_matrix(T0)
    H = atom_products(T0, G) if H is None else H
    EgB, E2B, K = block_group_parts(ev, G, GG, H, T0.shape[1])
    B = engine.area.B
    w0 = engine.residual_weights(ev.r)
    mean, var = np.zeros((B, fun.F)), np.zeros((B, fun.F))
    negative = 0
    for b in range(B):
        Eg, E2 = EgB[:, b], E2B[:, b]
        kg = K[:, :, b] - np.outer(ev.mu[:, b], Eg)                  # (J0, F)
        Gb = engine.fold(engine.zone_inverse(ev, b))
        mean[b] = ev.n[b] * Eg + ev.c[b] * (kg.T @ w0[:, b])
        spread = E2 - Eg ** 2
        vb = ev.c[b] * spread - ev.c[b] ** 2 * np.einsum("ij,ij->j", kg, Gb @ kg)
        constant = spread <= 1e-12 * np.maximum(E2, 1.0)
        negative += int(((vb < 0) & ~constant).sum())
        var[b] = np.maximum(vb, 0.0)
    return mean, var, negative


def tract_cut_posterior_samples(engine: TractShareLikelihood, theta: np.ndarray,
                                fit: FreeShareFit, totals_mean: np.ndarray,
                                totals_cov: np.ndarray, fun: Functionals, T0: sp.spmatrix,
                                n_draws: int, rng: np.random.Generator, *,
                                joint: bool = False, moments: bool = False, threads: int = 1
                                ) -> FreeSharePosterior:
    """The cut posterior's draws, as
    :func:`~pmedm_vb.latent.free_shares.cut_posterior_samples`, with
    :func:`tract_conditional_moments`; with ``joint``, a tract's block
    groups drawn jointly (:func:`tract_joint_moments`; §24 item 6).

    With ``moments`` (``PLAN_latent_step6.md`` §27 item 2), ``.moments``
    holds, per block group and functional, the mean over draws of each
    draw's conditional variance (``cond_var``) and the variance over draws of
    its conditional mean (``mean_var``); the same per tract (``tract_*``, a
    tract's value the sum of its block groups', its conditional variance the
    sum of the block's entries, ``tract_members`` the block groups of each
    row); and ``U_sd``, the Laplace sd of ``U`` (``B × K``). The draws are
    unchanged.

    ``threads``: the block groups' ``T0'diag(p_b)G`` on that many threads
    (:func:`split_rows`); the values are the same to rounding."""
    start = time.perf_counter()
    ev0 = engine.evaluate(theta, fit.U, fit.psi, gradient=False)
    R = cholesky(cut_information(engine, ev0, fit.tau), lower=False)
    xi = rng.standard_normal((fit.U.size, n_draws))
    Us = (fit.U.ravel()[:, None] + solve_triangular(R, xi, lower=False)).T
    totals = draw_cut_totals(totals_mean, totals_cov, n_draws, rng)
    floor = 1e-6 * engine.N_A
    GG = fun.G.multiply(fun.G).tocsc()
    H = atom_products(T0, fun.G)
    if threads > 1:
        H = split_rows(H, threads)
    B = engine.area.B
    out = np.empty((n_draws, B, fun.F), dtype=np.float32)
    shares = np.empty((n_draws, B))
    negative = 0
    if moments:
        members_of = [list(t["members"]) for t in engine.tracts]
        nT = len(members_of)
        acc = {key: np.zeros(shape) for key, shape in (
            ("m1", (B, fun.F)), ("m2", (B, fun.F)), ("cv", (B, fun.F)),
            ("t1", (nT, fun.F)), ("t2", (nT, fun.F)), ("tcv", (nT, fun.F)))}
    for k in range(n_draws):
        N = np.maximum(totals[k], floor)
        psi = shares_to_psi(N / N.sum())
        ev = engine.evaluate(theta, Us[k].reshape(B, engine.K), psi, gradient=False)
        shares[k] = ev.shares
        if joint:
            mean, blocks, neg = tract_joint_moments(engine, ev, fun, T0, GG, H)
            out[k] = draw_joint(mean, blocks, rng)
        else:
            mean, var, neg = tract_conditional_moments(engine, ev, fun, T0, GG, H)
            out[k] = mean + np.sqrt(var) * rng.standard_normal(mean.shape)
        negative += neg
        if moments:
            acc["m1"] += mean
            acc["m2"] += mean * mean
            tm = np.stack([mean[mem].sum(axis=0) for mem in members_of])
            acc["t1"] += tm
            acc["t2"] += tm * tm
            if joint:
                for (mem, C), t in zip(blocks, range(nT), strict=True):
                    acc["cv"][mem] += np.diagonal(C, axis1=1, axis2=2).T
                    acc["tcv"][t] += C.sum(axis=(1, 2))
            else:
                acc["cv"] += var
                acc["tcv"] += np.stack([var[mem].sum(axis=0) for mem in members_of])
    seconds = time.perf_counter() - start
    extra = None
    if moments:
        S = float(n_draws)
        Rinv = solve_triangular(R, np.eye(R.shape[0]), lower=False)
        extra = {"cond_var": acc["cv"] / S,
                 "mean_var": np.maximum(acc["m2"] / S - (acc["m1"] / S) ** 2, 0.0) * S / (S - 1),
                 "tract_cond_var": acc["tcv"] / S,
                 "tract_mean_var": np.maximum(acc["t2"] / S - (acc["t1"] / S) ** 2, 0.0)
                 * S / (S - 1),
                 "tract_members": members_of,
                 "U_sd": np.sqrt((Rinv * Rinv).sum(axis=1)).reshape(B, engine.K)}
    return FreeSharePosterior(out, shares, negative, seconds, seconds / max(n_draws, 1),
                              moments=extra)


def tract_joint_moments(engine: TractShareLikelihood, ev: FreeShareEvaluation, fun: Functionals,
                        T0: sp.spmatrix, GG: sp.spmatrix | None = None,
                        H: sp.spmatrix | list | None = None) -> tuple[np.ndarray, list, int]:
    """Every block group's functionals given ``Y`` and the shares, jointly
    within a tract (``PLAN_latent_step6.md`` §12 item 3, derived here):
    ``Cov(f_b, f_b') = δ_bb' c_b Var_{p_b}(g) − c_b c_b' κ_b'G_bb' κ_b'``,
    ``G_bb' = E'D_b'[S⁻¹]_tt D_b'E``. Returns the ``(B, F)`` means (as
    :func:`tract_conditional_moments`), per tract its block groups and the
    ``(F, n, n)`` covariances, and the count of negative variances (as
    :func:`tract_conditional_moments`); ``H`` from :func:`atom_products`
    (built if not given)."""
    G = fun.G
    GG = G.multiply(G).tocsc() if GG is None else GG
    T0 = sp.csr_matrix(T0)
    H = atom_products(T0, G) if H is None else H
    EgB, E2B, K = block_group_parts(ev, G, GG, H, T0.shape[1])
    B = engine.area.B
    w0 = engine.residual_weights(ev.r)
    mean = np.zeros((B, fun.F))
    blocks, negative = [], 0
    inverses = engine.tract_inverses(ev)
    for t, tract in enumerate(engine.tracts):
        members = tract["members"]
        n = len(members)
        kgs, spreads = [], []
        for b in members:
            Eg, E2 = EgB[:, b], E2B[:, b]
            kg = K[:, :, b] - np.outer(ev.mu[:, b], Eg)
            mean[b] = ev.n[b] * Eg + ev.c[b] * (kg.T @ w0[:, b])
            kgs.append(kg)
            spread = E2 - Eg ** 2
            spreads.append((spread, E2))
        C = np.zeros((fun.F, n, n))
        inv = inverses[t]
        for i, b in enumerate(members):
            for j in range(i, n):
                bj = members[j]
                Gij = engine.fold(inv[np.ix_(tract["local"][i], tract["local"][j])])
                term = ev.c[b] * ev.c[bj] * np.einsum("ij,ij->j", kgs[i], Gij @ kgs[j])
                if i == j:
                    spread, E2 = spreads[i]
                    vb = ev.c[b] * spread - term
                    constant = spread <= 1e-12 * np.maximum(E2, 1.0)
                    negative += int(((vb < 0) & ~constant).sum())
                    C[:, i, i] = vb
                else:
                    C[:, i, j] = C[:, j, i] = -term
        blocks.append((np.asarray(members), C))
    return mean, blocks, negative


def draw_joint(mean: np.ndarray, blocks: list, rng: np.random.Generator) -> np.ndarray:
    """One ``(B, F)`` draw: each tract's block groups jointly per functional,
    the covariance's negative eigenvalues set to zero."""
    out = mean.copy()
    for members, C in blocks:
        lam, V = np.linalg.eigh(C)
        root = V * np.sqrt(np.clip(lam, 0.0, None))[:, None, :]
        z = rng.standard_normal((C.shape[0], C.shape[1]))
        out[members] += np.einsum("fij,fj->if", root, z)
    return out


# --------------------------------------------------------------------------
# The realized MAP with the block-group totals fixed
# --------------------------------------------------------------------------


def solve_conditional_fixed_shares_tracts(engine: TractShareLikelihood, T0: sp.spmatrix,
                                          p: np.ndarray, shares: np.ndarray, N_A: float,
                                          W: float, *, tol: float = 1e-10,
                                          max_iter: int = 200, init: np.ndarray | None = None):
    """The conditional PMEDM with the block-group totals fixed at
    ``N_A shares``, ``Σ`` diagonal or, for a
    :class:`DenseTractShareLikelihood`, dense per tract (module notes). ``Y`` and ``Σ`` are the
    engine's area's; ``p`` is ``M × B``. Returns
    :class:`~pmedm_vb.latent.overdispersed.PairConditionalResult` (``r``
    over pairs, ``B × M``; ``lam`` stacked)."""
    from pmedm_vb.latent.overdispersed import PairConditionalResult

    start = time.perf_counter()
    area, pairs = engine.area, engine.pairs
    if engine.Lr is not None:
        raise ValueError("the realized MAP with tract rows needs Sigma without a replicate factor")
    dense = getattr(engine, "sigma_blocks", None)
    d = engine.d
    if dense is not None:
        dense_factors = [cho_factor(blk, lower=True) for blk in dense]

    def sigma_times(x):
        if dense is None:
            return d * x
        out = np.empty_like(x)
        for tract, blk in zip(engine.tracts, dense):
            out[tract["rows"]] = blk @ x[tract["rows"]]
        return out

    def sigma_quad_inverse(x):
        if dense is None:
            return float(x @ (x / d))
        return float(sum(x[tract["rows"]] @ cho_solve(f, x[tract["rows"]])
                         for tract, f in zip(engine.tracts, dense_factors)))
    T0 = sp.csr_matrix(T0, dtype=float)
    B = np.asarray(p).shape[1]
    s = np.asarray(shares, float)
    s = s / s.sum()
    with np.errstate(divide="ignore"):
        logp = np.log(np.asarray(p, float))
    ratio = N_A / W
    Y = np.asarray(area.Y, float)

    def state(lam):
        w0 = engine.residual_weights(lam)                         # (J0, B)
        e = -ratio * (T0 @ w0)                                    # (M, B)
        logits = logp + e
        logZ = logsumexp(logits, axis=0)
        r = s[None, :] * np.exp(logits - logZ[None, :])
        u = T0.T @ r                                              # (J0, B)
        fitted = N_A * engine.stack_weighted(u, np.ones(B))
        sl = sigma_times(lam)
        return {"lam": lam, "r": r, "e": e, "logZ": logZ, "u": u, "fitted": fitted, "sl": sl,
                "value": float(lam @ Y + W * float(s @ logZ) + 0.5 * lam @ sl),
                "grad": Y - fitted + sl}

    def direction(st):
        Wr = pairs.second_moments(pairs.aggregate(st["r"]))
        out = np.empty_like(st["lam"])
        for t, tract in enumerate(engine.tracts):
            rows = tract["rows"]
            Ht = np.diag(d[rows]) if dense is None else dense[t].copy()
            for j, b in enumerate(tract["members"]):
                Mb = pairs.unpack(Wr[:, b]) - np.outer(st["u"][:, b], st["u"][:, b]) / s[b]
                local = tract["local"][j]
                Ht[np.ix_(local, local)] += (N_A ** 2 / W) * Mb[np.ix_(engine.src, engine.src)]
            out[rows] = -cho_solve(cho_factor(Ht, lower=True), st["grad"][rows])
        return out

    lam = np.zeros(area.n_rows) if init is None else np.asarray(init, float).ravel()
    st = state(lam)
    converged, decrement, it = False, np.inf, 0
    for it in range(max_iter + 1):
        step_dir = direction(st)
        slope = float(st["grad"] @ step_dir)
        decrement = -0.5 * slope
        if decrement <= tol:
            converged = True
            break
        if it == max_iter:
            break
        step = 1.0
        for _ in range(50):
            cand = state(st["lam"] + step * step_dir)
            if cand["value"] <= st["value"] + 0.25 * step * slope:
                break
            step *= 0.5
        else:
            break
        st = cand
    r, e = st["r"], st["e"]
    kl = float(np.sum(np.where(r > 0, r * e, 0.0))) - float(s @ st["logZ"])
    err = st["fitted"] - Y
    primal = W * kl + 0.5 * sigma_quad_inverse(err)
    kkt = float(np.abs(err - st["sl"]).max())
    return PairConditionalResult(
        lam=st["lam"], r=r.T.copy(), fitted=st["fitted"], objective=st["value"],
        primal=primal, gap=primal + st["value"], kkt_max=kkt,
        kkt_relative=kkt / max(float(np.abs(err).max()), 1e-300), decrement=decrement,
        iterations=it, converged=converged, seconds=time.perf_counter() - start)


__all__ = [
    "DenseTractShareLikelihood",
    "TractShareLikelihood",
    "dense_tract_share_engine",
    "diagonal_sigma",
    "draw_joint",
    "drop_block_groups",
    "solve_conditional_fixed_shares_tracts",
    "stacked",
    "tract_conditional_moments",
    "tract_cut_posterior_samples",
    "tract_joint_moments",
    "tract_share_engine",
    "with_tables",
]
