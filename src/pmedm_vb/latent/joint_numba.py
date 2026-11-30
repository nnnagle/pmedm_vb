"""Joint MCMC for the deviations ``U`` and the realized populations ``C``
given the zone totals (step 5b; ``PLAN_latent_step5b.md`` version 1, §2–§3),
compiled with numba.

**Target** (the plan's §2; model version 5's cut form, ``θ``, ``τ``, ``κ``
fixed):

    π(U, C | N, Y) ∝ Π_b N(u_b; 0, τ² I) DirMult(C_b; N_b, κ s_b p_b(U)) exp{-½ e'Σ⁻¹e},

``s_b = N_b / N_A``, ``e = Y - Σ_b D_b T'C_b``. ``p_b(u_b) ∝ exp{log base_bi +
g_i'u_b}`` over the zone's support (``log base = -inf`` off it), with the
region's ``θ'h`` already folded into the log base, exactly as
:class:`~pmedm_vb.latent.free_shares.FreeShareLikelihood` folds it
(:func:`~pmedm_vb.latent.free_shares.free_share_engine`): pass the engine's
``logb_zones`` (``M × Z``, transposed here to ``Z × M``) and its basis ``H``
(``= g``) restricted to the sampler's atoms, and ``p`` is the engine's
``probabilities(0, U)`` (the driver checks it).

**Gibbs scheme** (§3): a *joint sweep* is ``c_sweeps_per_u`` (default 1)
sweeps of step 5's sampler for ``C | U, Y``
(:class:`~pmedm_vb.latent.sampler_numba.NumbaSampler`, its proposal tables
built once at ``Û`` and never rebuilt), then one update of ``u_b | C_b`` in
every zone of every chain (block ``(b)``; zones are independent given
``C``, ``Y`` and ``Σ`` do not enter), then the ``α`` refresh: the C
sampler's target concentrations ``α_b = κ s_b p_b(u_b)`` are replaced
(:meth:`NumbaSampler.set_target_p`). Each block leaves the joint target
invariant, so the sweep does.

**The conditional of** ``u_b`` (§3(b)), up to a constant,

    log π(u_b | C_b) = -‖u_b‖²/(2τ²) + Σ_{i: C_bi > 0} [log Γ(C_bi + α_bi) - log Γ(α_bi)],

and its gradient (``w_bi = ψ(C_bi + α_bi) - ψ(α_bi)``, ``ḡ_b = Σ_i p_bi g_i``)

    ∇ = κ s_b Σ_{i: C_bi > 0} p_bi w_bi (g_i - ḡ_b) - u_b/τ²

(:func:`_lp_grad`). One pass over all atoms gives the normalizer and ``ḡ_b``
(online log-sum-exp: a running maximum, the running sums rescaled when it
grows), then the occupied atoms give the rest: ``O(M K)`` per evaluation.
``ψ`` (:func:`digamma`) by the recurrence ``ψ(x) = ψ(x + 1) - 1/x`` up to
``x ≥ 10`` and then the asymptotic series to the ``x⁻¹⁴`` term (from
``x ≥ 6`` the first omitted term, about ``1.6·10⁻¹³``, gave relative
errors up to ``4·10⁻¹¹`` against scipy, ``4·10⁻¹⁰`` within ``10⁻³`` of
``ψ``'s zero at 1.4616; from ``x ≥ 10`` it is ``4·10⁻¹⁷``); ``ψ'``
(:func:`trigamma`) likewise (``ψ'(x) = ψ'(x + 1) + 1/x²``, series to
``x⁻¹⁵``); ``log Γ`` is ``math.lgamma``.

**Hessian** (analytic, derived here; :func:`_neg_hess`). With ``φ_i(α) =
log Γ(C_i + α) - log Γ(α)`` (``φ' = w``, ``φ'' = v = ψ'(C + α) - ψ'(α)``),
``∂α_i/∂u = a p_i d_i`` (``a = κ s_b``, ``d_i = g_i - ḡ``) and
``∂²α_i/∂u∂u' = a p_i (d_i d_i' - Σ_p)``, ``Σ_p = Σ_j p_j d_j d_j'``:

    ∇² log π = Σ_{occ} (v_i a² p_i² + w_i a p_i) d_i d_i' - (Σ_{occ} w_i a p_i) Σ_p - I/τ².

``Σ_p`` costs ``O(M K²)`` (a BLAS product). Where the negative Hessian is used as a precision
(the HMC metric, the Laplace proposal, Newton's steps) its eigenvalues are
floored at ``hess_floor/τ²`` (default 1, the prior's precision); the number
of floored eigenvalues is counted.

**HMC** (§3(b); :func:`_hmc_kernel`). Momentum ``p ~ N(0, M)`` with ``M =
LL'`` the floored negative Hessian (so the *inverse* mass matrix, Stan's
"metric", is its inverse, the Laplace covariance; this is how the plan's
"mass matrix: the inverse of the negative Hessian" is read here, the
convention under which the preconditioning is right); kinetic energy
``½ p'M⁻¹p``; leapfrog with ``n`` steps, ``n`` uniform on
``{n_min, …, n_max}`` (default ``round(0.8 L) … round(1.2 L)``, ``L =
hmc_steps``) and the step size jittered by a factor uniform on
``[1 - j, 1 + j]`` (``j = 0.1``), both drawn independently of the state;
Metropolis acceptance on the total energy; a non-finite energy is a rejected,
divergent transition. **Warm-up** (:meth:`JointSampler.warmup`): ``M`` from
the negative Hessian at the start state, recomputed at the warm-up's
midpoint at the current state (computed analytically; the plan says "at the
warm-up's end": the midpoint leaves the second half for the step size to
adapt to the new metric); the step size by dual averaging (Hoffman & Gelman 2014,
Algorithm 5, ``γ = 0.05``, ``t₀ = 10``, ``κ = 0.75``, target acceptance
0.8; restarted after the mass matrix is recomputed, ``μ = log(10 ε)``),
frozen at ``exp(log ε̄)`` at the warm-up's end. After the warm-up nothing
adapts.

**Independence MH** (§3(b'); :func:`_indep_kernel`). Proposal ``N(m_b,
(P_b/c²)⁻¹)``, ``m_b`` the mode of ``π(u_b | C_b)`` by Newton's method
(floored Hessian, backtracking until ``log π`` does not decrease, at most
``newton_max`` steps, stop when the step is below ``newton_tol (1 +
‖u‖∞)``), ``P_b`` the floored negative Hessian at ``m_b``, ``c`` =
``indep_scale`` (1); exact MH ratio ``π(u')q(u)/(π(u)q(u'))``. Option
``indep_hessian="frozen"`` (not the plan's; a cheaper variant for the pilot
to measure): after the warm-up, ``P_b`` is frozen at the floored negative
Hessian at the anchor (the warm-up's last mode), and Newton's steps use it
in place of the Hessian (chord iterations, ``O(M K)`` each instead of the
Hessian's ``O(M K²)``); still a function of ``C_b`` alone, so still exact.
*Exactness needs the proposal not to depend on the current* ``u_b``: Newton therefore
starts from a per-slot *anchor* that does not depend on the current ``u_b``
(during the warm-up the anchor follows the last mode; after it, it is
frozen), so ``m_b`` and ``P_b`` are functions of ``C_b`` alone (an
unconverged Newton is still such a function). Starting Newton from the
current ``u_b`` would make the proposal depend on it (through rounding and
the stopping rule at least), which this kernel avoids.

**Randomness.** As the C sampler (:mod:`~pmedm_vb.latent.sampler_numba`'s
module notes): xoshiro256**, one stream per slot (chain × zone), state from
``SeedSequence(seed, spawn_key=(2, k))`` (key 2: apart from the C
sampler's streams, key 1), so runs are reproducible whatever the threads;
normals by Box–Muller from its 53-bit uniforms.

**Broken variants** (the gate's, deliberately wrong): ``refresh_alpha=False``
(the C sampler's concentrations left at the start ``U``), ``skip_accept=True``
(HMC accepts every finite trajectory), ``drop_normalizer=True`` (the
gradient without its ``-ḡ_b`` term; the chain stays exact, since a leapfrog
map with any position-dependent force is volume-preserving and reversible,
so this one is caught by the gradient check and the acceptance rate, not by
the distributions).

numba is needed (as for the C sampler); without it this module imports but
:class:`JointSampler` raises.
"""

from __future__ import annotations

import math
import time

import numpy as np

from pmedm_vb.latent.sampler_numba import (
    HAVE_NUMBA,
    NumbaSampler,
    _below,
    _uniform_open,
    njit,
    prange,
)

#: Dual averaging constants (Hoffman & Gelman 2014, Algorithm 5).
DA_GAMMA = 0.05
DA_T0 = 10.0
DA_KAPPA = 0.75
#: Columns of the per-slot statistics.
U_STATS = ("transitions", "accepted", "sum_accept_prob", "divergent", "leapfrog_steps",
           "newton_iterations", "floored", "newton_unconverged")


# --------------------------------------------------------------------------
# Special functions
# --------------------------------------------------------------------------


@njit(cache=True)
def digamma(x):
    """``ψ(x)`` for ``x > 0`` (module notes)."""
    r = 0.0
    while x < 10.0:
        r -= 1.0 / x
        x += 1.0
    f = 1.0 / (x * x)
    t = f * (-1.0 / 12 + f * (1.0 / 120 + f * (-1.0 / 252 + f * (1.0 / 240 + f * (
        -1.0 / 132 + f * (691.0 / 32760 + f * (-1.0 / 12)))))))
    return r + math.log(x) - 0.5 / x + t


@njit(cache=True)
def trigamma(x):
    """``ψ'(x)`` for ``x > 0`` (module notes)."""
    r = 0.0
    while x < 10.0:
        r += 1.0 / (x * x)
        x += 1.0
    f = 1.0 / (x * x)
    # 1/x + 1/(2x²) + 1/(6x³) - 1/(30x⁵) + 1/(42x⁷) - 1/(30x⁹) + 5/(66x¹¹)
    #   - 691/(2730x¹³) + 7/(6x¹⁵)
    t = (1.0 / x) * (1.0 + f * (1.0 / 6 + f * (-1.0 / 30 + f * (1.0 / 42 + f * (
        -1.0 / 30 + f * (5.0 / 66 + f * (-691.0 / 2730 + f * (7.0 / 6))))))))
    return r + t + 0.5 * f


@njit(cache=True)
def _digamma_vec(x):
    out = np.empty(x.size)
    for k in range(x.size):
        out[k] = digamma(x[k])
    return out


@njit(cache=True)
def _trigamma_vec(x):
    out = np.empty(x.size)
    for k in range(x.size):
        out[k] = trigamma(x[k])
    return out


def digamma_check(n: int = 200001, lo: float = 1e-8, hi: float = 1e6) -> dict:
    """:func:`digamma` and :func:`trigamma` against ``scipy.special`` on a
    log grid over ``(lo, hi)``: largest relative error, and for ``ψ`` the
    largest of ``|err| / max(1, |ψ|)`` as well (``ψ`` has a zero near 1.4616,
    where any relative error is unbounded)."""
    from scipy.special import digamma as sdig
    from scipy.special import polygamma

    x = np.logspace(np.log10(lo), np.log10(hi), n)
    d, t = _digamma_vec(x), _trigamma_vec(x)
    ds, ts = sdig(x), polygamma(1, x)
    rel = np.abs(d - ds) / np.abs(ds)
    away = np.abs(x - 1.4616321449683623) > 1e-3
    return {"points": n, "range": [lo, hi],
            "digamma_max_rel": float(rel.max()),
            "digamma_max_rel_away_from_root": float(rel[away].max()),
            "digamma_max_err_over_max1": float((np.abs(d - ds) / np.maximum(1.0, np.abs(ds))).max()),
            "trigamma_max_rel": float((np.abs(t - ts) / np.abs(ts)).max())}


# --------------------------------------------------------------------------
# log π(u_b | C_b), its gradient and negative Hessian
# --------------------------------------------------------------------------


@njit(cache=True)
def _lp_grad(u, lb, g, a, itau2, occ_i, occ_c, nocc, eta, gbar, grad, drop_norm):
    """``log π(u | C)`` (up to a constant) and its gradient into ``grad``;
    fills ``eta`` (the logits, ``-inf`` off the support) and ``gbar``;
    returns ``(log π, log normalizer)`` (module notes)."""
    M, K = g.shape
    mx = -np.inf
    ssum = 0.0
    for k in range(K):
        gbar[k] = 0.0
    for i in range(M):
        b = lb[i]
        if b == -np.inf:
            eta[i] = -np.inf
            continue
        e = b
        for k in range(K):
            e += g[i, k] * u[k]
        eta[i] = e
        if e > mx:
            if ssum > 0.0:
                r = math.exp(mx - e)
                ssum *= r
                for k in range(K):
                    gbar[k] *= r
            mx = e
        w = math.exp(e - mx)
        ssum += w
        for k in range(K):
            gbar[k] += w * g[i, k]
    logz = mx + math.log(ssum)
    for k in range(K):
        gbar[k] /= ssum
    lp = 0.0
    for k in range(K):
        lp -= 0.5 * itau2 * u[k] * u[k]
        grad[k] = -itau2 * u[k]
    sw = 0.0
    for j in range(nocc):
        i = occ_i[j]
        c = np.float64(occ_c[j])
        p = math.exp(eta[i] - logz)
        al = a * p
        if not al > 0.0:                                 # underflow (or NaN): log π = -inf
            for k in range(K):
                grad[k] = 0.0
            return -np.inf, logz
        lp += math.lgamma(c + al) - math.lgamma(al)
        f = al * (digamma(c + al) - digamma(al))
        sw += f
        for k in range(K):
            grad[k] += f * g[i, k]
    if not drop_norm:
        for k in range(K):
            grad[k] -= sw * gbar[k]
    return lp, logz


@njit(cache=True)
def _neg_hess(u, lb, g, a, itau2, occ_i, occ_c, nocc, eta, gbar, grad, d, out):
    """``-∇² log π(u | C)`` into ``out`` (analytic; module notes); returns
    ``log π`` (``grad`` filled as by :func:`_lp_grad`)."""
    M, K = g.shape
    lp, logz = _lp_grad(u, lb, g, a, itau2, occ_i, occ_c, nocc, eta, gbar, grad, False)
    for k in range(K):
        for l in range(K):
            out[k, l] = 0.0
    # Σ_p (upper triangle), accumulated into out with the sign it has in -∇²
    sw = 0.0
    if not np.isfinite(lp):                              # an occupied atom with α = 0
        for k in range(K):
            out[k, k] = itau2
        return lp
    for j in range(nocc):
        i = occ_i[j]
        al = a * math.exp(eta[i] - logz)
        sw += al * (digamma(occ_c[j] + al) - digamma(al))
    # Σ_p = Σ_i p_i g_i g_i' - ḡḡ' (Σ_i p_i = 1), the product by BLAS
    pv = np.empty(M)
    for i in range(M):
        pv[i] = 0.0 if eta[i] == -np.inf else math.exp(eta[i] - logz)
    Sp = (g.T * pv) @ g
    for k in range(K):
        for l in range(k, K):
            out[k, l] += sw * (Sp[k, l] - gbar[k] * gbar[l])
    for j in range(nocc):
        i = occ_i[j]
        c = np.float64(occ_c[j])
        p = math.exp(eta[i] - logz)
        al = a * p
        w = digamma(c + al) - digamma(al)
        v = trigamma(c + al) - trigamma(al)
        coef = v * al * al + w * al
        for k in range(K):
            d[k] = g[i, k] - gbar[k]
        for k in range(K):
            fk = coef * d[k]
            for l in range(k, K):
                out[k, l] -= fk * d[l]
    for k in range(K):
        out[k, k] += itau2
        for l in range(k + 1, K):
            out[l, k] = out[k, l]
    return lp


@njit(cache=True)
def _floor_pd(H, floor):
    """``V max(λ, floor) V'`` (``H`` symmetric); returns it and the number of
    eigenvalues raised."""
    w, V = np.linalg.eigh(H)
    K = w.size
    nf = 0
    for k in range(K):
        if not w[k] >= floor:
            w[k] = floor
            nf += 1
    out = (V * w) @ V.T
    return 0.5 * (out + out.T), nf


@njit(cache=True)
def _occupied(counts, s, occ_i, occ_c):
    M = counts.shape[1]
    n = 0
    for i in range(M):
        c = counts[s, i]
        if c > 0:
            occ_i[n] = i
            occ_c[n] = c
            n += 1
    return n


@njit(inline="always", cache=True)
def _fill_normal(z, rng, r):
    K = z.size
    k = 0
    while k < K:
        u1 = _uniform_open(rng, r)
        u2 = _uniform_open(rng, r)
        rad = math.sqrt(-2.0 * math.log(u1))
        th = 2.0 * math.pi * u2
        z[k] = rad * math.cos(th)
        if k + 1 < K:
            z[k + 1] = rad * math.sin(th)
        k += 2


# --------------------------------------------------------------------------
# Kernels over slots
# --------------------------------------------------------------------------


@njit(parallel=True, cache=True)
def _lp_grad_slots(U, counts, zone_of, logbase, g, a_slot, itau2, drop_norm):
    """``(S,)`` log π and ``(S, K)`` gradients at ``U`` (checks)."""
    S, K = U.shape
    M = g.shape[0]
    lp = np.empty(S)
    gr = np.empty((S, K))
    for s in prange(S):
        occ_i = np.empty(M, dtype=np.int64)
        occ_c = np.empty(M, dtype=np.int64)
        nocc = _occupied(counts, s, occ_i, occ_c)
        eta = np.empty(M)
        gbar = np.empty(K)
        grad = np.empty(K)
        lp[s], _ = _lp_grad(U[s], logbase[zone_of[s]], g, a_slot[s], itau2, occ_i, occ_c, nocc,
                            eta, gbar, grad, drop_norm)
        gr[s] = grad
    return lp, gr


@njit(parallel=True, cache=True)
def _neg_hess_slots(U, counts, zone_of, logbase, g, a_slot, itau2):
    """``(S, K, K)`` negative Hessians at ``U`` (unfloored)."""
    S, K = U.shape
    M = g.shape[0]
    out = np.empty((S, K, K))
    for s in prange(S):
        occ_i = np.empty(M, dtype=np.int64)
        occ_c = np.empty(M, dtype=np.int64)
        nocc = _occupied(counts, s, occ_i, occ_c)
        eta = np.empty(M)
        gbar = np.empty(K)
        grad = np.empty(K)
        d = np.empty(K)
        H = np.empty((K, K))
        _neg_hess(U[s], logbase[zone_of[s]], g, a_slot[s], itau2, occ_i, occ_c, nocc, eta, gbar,
                  grad, d, H)
        out[s] = H
    return out


@njit(parallel=True, cache=True)
def _probabilities(U, zone_of, logbase, g, out):
    """``out[s] = p_b(u_s)`` (``b`` the slot's zone), normalized over the
    support, 0 off it."""
    S, K = U.shape
    M = g.shape[0]
    for s in prange(S):
        lb = logbase[zone_of[s]]
        mx = -np.inf
        for i in range(M):
            b = lb[i]
            if b == -np.inf:
                out[s, i] = -np.inf
                continue
            e = b
            for k in range(K):
                e += g[i, k] * U[s, k]
            out[s, i] = e
            if e > mx:
                mx = e
        tot = 0.0
        for i in range(M):
            v = out[s, i]
            if v == -np.inf:
                out[s, i] = 0.0
            else:
                w = math.exp(v - mx)
                out[s, i] = w
                tot += w
        for i in range(M):
            out[s, i] /= tot


@njit(parallel=True, cache=True)
def _hmc_kernel(U, counts, zone_of, Nslot, logbase, g, a_slot, itau2, eps, da, adapt, delta,
                nmin, nmax, eps_jit, Lmass, Minv, skip_accept, drop_norm, rng, stats):
    """One HMC transition of ``u_s | C_s`` in every slot (module notes).
    ``da[s]``: dual averaging state ``(μ, log ε, log ε̄, H̄, t)``."""
    S, K = U.shape
    M = g.shape[0]
    for s in prange(S):
        if Nslot[s] <= 0:
            continue
        lb = logbase[zone_of[s]]
        a = a_slot[s]
        occ_i = np.empty(M, dtype=np.int64)
        occ_c = np.empty(M, dtype=np.int64)
        nocc = _occupied(counts, s, occ_i, occ_c)
        eta = np.empty(M)
        gbar = np.empty(K)
        grad = np.empty(K)
        u = U[s].copy()
        z = np.empty(K)
        mom = np.empty(K)
        lp0, _ = _lp_grad(u, lb, g, a, itau2, occ_i, occ_c, nocc, eta, gbar, grad, drop_norm)
        _fill_normal(z, rng, s)
        for k in range(K):
            acc = 0.0
            for l in range(k + 1):
                acc += Lmass[s, k, l] * z[l]
            mom[k] = acc
        kin0 = 0.0                                       # ½ p'M⁻¹p, as at the end
        for k in range(K):
            acc = 0.0
            for l in range(K):
                acc += Minv[s, k, l] * mom[l]
            kin0 += 0.5 * mom[k] * acc
        e = math.exp(da[s, 1]) if adapt else eps[s]
        e *= 1.0 + eps_jit * (2.0 * _uniform_open(rng, s) - 1.0)
        n = nmin + _below(rng, s, nmax - nmin + 1)
        ok = np.isfinite(lp0)
        lp1 = lp0
        for k in range(K):
            mom[k] += 0.5 * e * grad[k]
        steps = 0
        for step in range(n):
            for k in range(K):
                acc = 0.0
                for l in range(K):
                    acc += Minv[s, k, l] * mom[l]
                u[k] += e * acc
            lp1, _ = _lp_grad(u, lb, g, a, itau2, occ_i, occ_c, nocc, eta, gbar, grad, drop_norm)
            steps += 1
            if not np.isfinite(lp1):
                ok = False
                break
            f = e if step < n - 1 else 0.5 * e
            for k in range(K):
                mom[k] += f * grad[k]
        kin1 = 0.0
        if ok:
            for k in range(K):
                acc = 0.0
                for l in range(K):
                    acc += Minv[s, k, l] * mom[l]
                kin1 += 0.5 * mom[k] * acc
        dH = (lp1 - kin1) - (lp0 - kin0) if ok else -np.inf
        if not np.isfinite(dH) or dH < -1000.0:
            stats[s, 3] += 1
        aprob = 0.0
        if np.isfinite(dH):
            aprob = 1.0 if dH >= 0.0 else math.exp(dH)
        if np.isfinite(dH) and (skip_accept or math.log(_uniform_open(rng, s)) < dH):
            for k in range(K):
                U[s, k] = u[k]
            stats[s, 1] += 1
        stats[s, 0] += 1
        stats[s, 2] += aprob
        stats[s, 4] += steps
        if adapt:
            t = da[s, 4] + 1.0
            hb = (1.0 - 1.0 / (t + DA_T0)) * da[s, 3] + (delta - aprob) / (t + DA_T0)
            le = da[s, 0] - math.sqrt(t) / DA_GAMMA * hb
            w = t ** (-DA_KAPPA)
            da[s, 2] = w * le + (1.0 - w) * da[s, 2]
            da[s, 1] = le
            da[s, 3] = hb
            da[s, 4] = t


@njit(cache=True)
def _newton_mode(u0, lb, g, a, itau2, occ_i, occ_c, nocc, eta, gbar, grad, d, floor, nmax, tol,
                 drop_norm, use_fix, Hfix):
    """Newton's method for the mode of ``π(u | C)`` from ``u0`` (module
    notes); returns the mode, the floored negative Hessian there, the
    iterations, the floored eigenvalues and whether it converged. With
    ``use_fix`` the steps use the fixed precision ``Hfix`` instead of the
    Hessian (chord iterations), and ``Hfix`` is returned in its place."""
    K = u0.size
    u = u0.copy()
    H = np.empty((K, K))
    Hf = Hfix
    gr2 = np.empty(K)
    un = np.empty(K)
    lp, _ = _lp_grad(u, lb, g, a, itau2, occ_i, occ_c, nocc, eta, gbar, grad, drop_norm)
    it = 0
    conv = False
    while it < nmax:
        if not use_fix:
            _neg_hess(u, lb, g, a, itau2, occ_i, occ_c, nocc, eta, gbar, gr2, d, H)
            if not drop_norm:
                for k in range(K):
                    grad[k] = gr2[k]
            Hf, _ = _floor_pd(H, floor)
        step = np.linalg.solve(Hf, grad)
        it += 1
        t = 1.0
        moved = False
        while t >= 1e-6:
            for k in range(K):
                un[k] = u[k] + t * step[k]
            lpn, _ = _lp_grad(un, lb, g, a, itau2, occ_i, occ_c, nocc, eta, gbar, gr2, drop_norm)
            if np.isfinite(lpn) and lpn >= lp:
                moved = True
                break
            t *= 0.5
        if not moved:
            conv = True                                  # no ascent left: at the mode (rounding)
            break
        big = 0.0
        size = 0.0
        for k in range(K):
            size = max(size, abs(t * step[k]))
            u[k] = un[k]
            big = max(big, abs(u[k]))
        lp = lpn
        for k in range(K):
            grad[k] = gr2[k]
        if size < tol * (1.0 + big):
            conv = True
            break
    if use_fix:
        return u, Hfix, it, 0, conv
    _neg_hess(u, lb, g, a, itau2, occ_i, occ_c, nocc, eta, gbar, gr2, d, H)
    Hf, nf = _floor_pd(H, floor)
    return u, Hf, it, nf, conv


@njit(parallel=True, cache=True)
def _indep_kernel(U, counts, zone_of, Nslot, logbase, g, a_slot, itau2, anchor, adapt, scale,
                  floor, nmax, tol, drop_norm, use_fix, Pfix, rng, stats, modes):
    """One independence MH update of ``u_s | C_s`` in every slot (module
    notes); ``modes[s]`` receives the proposal's mean. ``use_fix``: the
    frozen precisions ``Pfix[s]`` in place of the Hessians (module notes)."""
    S, K = U.shape
    M = g.shape[0]
    for s in prange(S):
        if Nslot[s] <= 0:
            continue
        lb = logbase[zone_of[s]]
        a = a_slot[s]
        occ_i = np.empty(M, dtype=np.int64)
        occ_c = np.empty(M, dtype=np.int64)
        nocc = _occupied(counts, s, occ_i, occ_c)
        eta = np.empty(M)
        gbar = np.empty(K)
        grad = np.empty(K)
        d = np.empty(K)
        m, Hf, it, nf, conv = _newton_mode(anchor[s].copy(), lb, g, a, itau2, occ_i, occ_c, nocc,
                                           eta, gbar, grad, d, floor, nmax, tol, drop_norm,
                                           use_fix, Pfix[s])
        P = Hf / (scale * scale)
        L = np.linalg.cholesky(P)
        z = np.empty(K)
        _fill_normal(z, rng, s)
        x = np.linalg.solve(L.T, z)                      # L'x = z: x ~ N(0, P⁻¹)
        un = m + x
        lq_new = 0.0
        for k in range(K):
            lq_new -= 0.5 * z[k] * z[k]
        uo = U[s].copy()
        dv = uo - m
        lq_old = -0.5 * (dv @ (P @ dv))
        lp_new, _ = _lp_grad(un, lb, g, a, itau2, occ_i, occ_c, nocc, eta, gbar, grad, False)
        lp_old, _ = _lp_grad(uo, lb, g, a, itau2, occ_i, occ_c, nocc, eta, gbar, grad, False)
        lr = (lp_new - lq_new) - (lp_old - lq_old)
        aprob = 0.0
        if np.isfinite(lr):
            aprob = 1.0 if lr >= 0.0 else math.exp(lr)
        if np.isfinite(lr) and math.log(_uniform_open(rng, s)) < lr:
            for k in range(K):
                U[s, k] = un[k]
            stats[s, 1] += 1
        if not np.isfinite(lr):
            stats[s, 3] += 1
        stats[s, 0] += 1
        stats[s, 2] += aprob
        stats[s, 5] += it
        stats[s, 6] += nf
        if not conv:
            stats[s, 7] += 1
        for k in range(K):
            modes[s, k] = m[k]
        if adapt:
            for k in range(K):
                anchor[s, k] = m[k]


# --------------------------------------------------------------------------
# Python-side helpers
# --------------------------------------------------------------------------


def u_stream_states(seed: int, n_streams: int) -> np.ndarray:
    """``(n_streams, 4)`` xoshiro256** states for the ``U`` updates (spawn
    key 2; module notes)."""
    out = np.empty((n_streams, 4), dtype=np.uint64)
    for k in range(n_streams):
        st = np.random.SeedSequence(int(seed), spawn_key=(2, k)).generate_state(4, np.uint64)
        if not st.any():
            st[0] = np.uint64(1)
        out[k] = st
    return out


def log_conditional(u, counts_b, logbase_b, g, a: float, tau: float, *,
                    drop_normalizer: bool = False) -> tuple[float, np.ndarray]:
    """``log π(u_b | C_b)`` (up to a constant) and its gradient for one zone
    (checks)."""
    u = np.atleast_2d(np.asarray(u, float))
    lp, gr = _lp_grad_slots(np.ascontiguousarray(u),
                            np.ascontiguousarray(np.atleast_2d(counts_b), dtype=np.int64),
                            np.zeros(1, dtype=np.int64),
                            np.ascontiguousarray(np.atleast_2d(logbase_b), dtype=float),
                            np.ascontiguousarray(g, dtype=float), np.array([float(a)]),
                            1.0 / tau ** 2, bool(drop_normalizer))
    return float(lp[0]), gr[0]


def neg_hessian(u, counts_b, logbase_b, g, a: float, tau: float) -> np.ndarray:
    """``-∇² log π(u_b | C_b)`` for one zone (analytic, unfloored; checks)."""
    u = np.atleast_2d(np.asarray(u, float))
    return _neg_hess_slots(np.ascontiguousarray(u),
                           np.ascontiguousarray(np.atleast_2d(counts_b), dtype=np.int64),
                           np.zeros(1, dtype=np.int64),
                           np.ascontiguousarray(np.atleast_2d(logbase_b), dtype=float),
                           np.ascontiguousarray(g, dtype=float), np.array([float(a)]),
                           1.0 / tau ** 2)[0]


def zone_probabilities(U: np.ndarray, logbase: np.ndarray, g: np.ndarray) -> np.ndarray:
    """``(Z, M)``: ``p_b(u_b)`` for ``U`` ``(Z, K)`` (the kernel's arithmetic)."""
    U = np.ascontiguousarray(np.atleast_2d(U), dtype=float)
    out = np.empty((U.shape[0], g.shape[0]))
    _probabilities(U, np.arange(U.shape[0], dtype=np.int64),
                   np.ascontiguousarray(logbase, dtype=float), np.ascontiguousarray(g, dtype=float),
                   out)
    return out


# --------------------------------------------------------------------------
# The joint sampler
# --------------------------------------------------------------------------


class JointSampler:
    """The Gibbs scheme of the module notes around a C sampler ``cs``
    (:class:`~pmedm_vb.latent.sampler_numba.NumbaSampler`, finite ``κ``,
    its proposal tables built at ``Û``). ``logbase``: ``(Z, M)`` zone log
    bases on ``cs``'s atoms (``-inf`` off a zone's support, which must be
    ``cs``'s support); ``g``: ``(M, K)``; ``tau``; ``U0``: ``(n, Z, K)`` or
    ``(Z, K)`` start. ``arm``: ``"hmc"`` or ``"indep"``. On construction the
    C sampler's target is set to ``α = κ s_b p_b(U0)`` (per chain) and the
    HMC metric is the floored negative Hessian at the start state (or
    ``adaptation``'s, :meth:`adaptation_state`, with ``source_slots``)."""

    def __init__(self, cs: NumbaSampler, logbase: np.ndarray, g: np.ndarray, tau: float,
                 U0: np.ndarray, *, arm: str = "hmc", seed: int = 0, hmc_steps: int = 6,
                 step_jitter: float = 0.2, eps_jitter: float = 0.1, target_accept: float = 0.8,
                 eps0: float = 0.5, c_sweeps_per_u: int = 1, indep_scale: float = 1.0,
                 hess_floor: float = 1.0, newton_max: int = 30, newton_tol: float = 1e-9,
                 indep_hessian: str = "mode",
                 refresh_alpha: bool = True, skip_accept: bool = False,
                 drop_normalizer: bool = False, adaptation: dict | None = None,
                 source_slots: np.ndarray | None = None):
        if not HAVE_NUMBA:
            raise ImportError("numba is not installed: JointSampler needs it")
        if arm not in ("hmc", "indep"):
            raise ValueError("arm must be 'hmc' or 'indep'")
        if indep_hessian not in ("mode", "frozen"):
            raise ValueError("indep_hessian must be 'mode' or 'frozen'")
        if not cs.finite:
            raise ValueError("the joint sampler needs a finite kappa (Dirichlet-multinomial)")
        if cs.cov.kind != "block":
            raise ValueError("the joint sampler is built for the block covariance backend")
        self.cs, self.arm = cs, arm
        self.n, self.Z, self.M, self.S = cs.n, cs.Z, cs.M, cs.S
        self.logbase = np.ascontiguousarray(logbase, dtype=float)
        self.g = np.ascontiguousarray(g, dtype=float)
        if self.logbase.shape != (self.Z, self.M) or self.g.shape[0] != self.M:
            raise ValueError("logbase must be (Z, M) and g (M, K) on the sampler's atoms")
        self.K = self.g.shape[1]
        sup = np.isfinite(self.logbase)[cs.zone_of]
        if not np.array_equal(sup, cs.support):
            raise ValueError("logbase's support differs from the C sampler's")
        if np.any(cs.Nslot <= 0):
            raise ValueError("every slot needs N_b >= 1")
        self.tau = float(tau)
        self.itau2 = 1.0 / self.tau ** 2
        self.kappa = float(cs.inputs.kappa)
        self.a_slot = np.ascontiguousarray(self.kappa * cs.inputs.shares.reshape(self.S))
        U0 = np.asarray(U0, float)
        if U0.shape == (self.Z, self.K):
            U0 = np.broadcast_to(U0, (self.n, self.Z, self.K))
        if U0.shape != (self.n, self.Z, self.K):
            raise ValueError(f"U0 must be ({self.n}, {self.Z}, {self.K}) or ({self.Z}, {self.K})")
        self.U = np.ascontiguousarray(U0.reshape(self.S, self.K)).copy()
        self.seed = int(seed)
        self.rng = u_stream_states(self.seed, self.S)
        self.hmc_steps = int(hmc_steps)
        lo = max(1, int(round((1.0 - step_jitter) * hmc_steps)))
        hi = max(lo, int(round((1.0 + step_jitter) * hmc_steps)))
        self.nmin, self.nmax = lo, hi
        self.eps_jitter = float(eps_jitter)
        self.target_accept = float(target_accept)
        self.c_sweeps_per_u = int(c_sweeps_per_u)
        if self.c_sweeps_per_u < 1:
            raise ValueError("c_sweeps_per_u must be at least 1")
        self.indep_scale = float(indep_scale)
        self.floor = float(hess_floor) * self.itau2
        self.newton_max, self.newton_tol = int(newton_max), float(newton_tol)
        self.indep_hessian = indep_hessian
        self.frozen = False                              # frozen precisions in use (indep)
        self.refresh_alpha = bool(refresh_alpha)
        self.skip_accept = bool(skip_accept)
        self.drop_normalizer = bool(drop_normalizer)
        self.stats = np.zeros((self.S, len(U_STATS)))
        self.modes = self.U.copy()
        self.p = np.empty((self.S, self.M))
        self.seconds = {"c": 0.0, "u": 0.0, "refresh": 0.0, "mass": 0.0}
        self.sweep = 0
        self.mass_floored = np.zeros(self.S, dtype=np.int64)
        if adaptation is not None:
            self.set_adaptation(adaptation, source_slots)
        else:
            self.eps = np.full(self.S, float(eps0))
            self.da = np.zeros((self.S, 5))
            self._restart_dual_averaging()
            self.anchor = self.U.copy()
            self.Pfix = np.zeros((self.S, self.K, self.K))
            self.update_mass()
        self._refresh(force=True)

    # -- target refresh ------------------------------------------------------

    def _refresh(self, force: bool = False) -> None:
        t0 = time.perf_counter()
        _probabilities(self.U, self.cs.zone_of, self.logbase, self.g, self.p)
        if self.refresh_alpha or force:
            self.cs.set_target_p(self.p)
        self.seconds["refresh"] += time.perf_counter() - t0

    def probabilities(self) -> np.ndarray:
        """``(n, Z, M)``: ``p_b(u_b)`` at the current ``U`` (a copy)."""
        return self.p.reshape(self.n, self.Z, self.M).copy()

    # -- adaptation ------------------------------------------------------------

    def _restart_dual_averaging(self) -> None:
        self.da[:, 0] = np.log(10.0 * self.eps)          # μ
        self.da[:, 1] = np.log(self.eps)                 # log ε
        self.da[:, 2] = 0.0                              # log ε̄
        self.da[:, 3] = 0.0                              # H̄
        self.da[:, 4] = 0.0                              # t

    def update_mass(self) -> None:
        """The HMC metric from the floored negative Hessian at the current
        state (module notes)."""
        t0 = time.perf_counter()
        H = _neg_hess_slots(self.U, self.cs.counts, self.cs.zone_of, self.logbase, self.g,
                            self.a_slot, self.itau2)
        self.Hmass = np.empty_like(H)
        self.Lmass = np.empty_like(H)
        self.Minv = np.empty_like(H)
        for s in range(self.S):
            w, V = np.linalg.eigh(0.5 * (H[s] + H[s].T))
            self.mass_floored[s] = int((~(w >= self.floor)).sum())
            w = np.maximum(w, self.floor)
            Hf = (V * w) @ V.T
            Hf = 0.5 * (Hf + Hf.T)
            self.Hmass[s] = Hf
            self.Lmass[s] = np.linalg.cholesky(Hf)
            self.Minv[s] = (V / w) @ V.T
        self.Minv = np.ascontiguousarray(0.5 * (self.Minv + self.Minv.transpose(0, 2, 1)))
        self.seconds["mass"] += time.perf_counter() - t0

    def end_warmup(self) -> None:
        """Freeze the step size at ``exp(log ε̄)`` (HMC), the anchor (indep)
        and, with ``indep_hessian="frozen"``, the proposal precisions: the
        floored negative Hessians at the anchors (the last modes)."""
        if self.arm == "hmc":
            self.eps = np.exp(self.da[:, 2])
        elif self.indep_hessian == "frozen":
            H = _neg_hess_slots(self.anchor, self.cs.counts, self.cs.zone_of, self.logbase,
                                self.g, self.a_slot, self.itau2)
            for s in range(self.S):
                w, V = np.linalg.eigh(0.5 * (H[s] + H[s].T))
                w = np.maximum(w, self.floor)
                self.Pfix[s] = 0.5 * ((V * w) @ V.T + ((V * w) @ V.T).T)
            self.frozen = True

    def adaptation_state(self) -> dict:
        return {"eps": self.eps.copy(), "Hmass": self.Hmass.copy(), "Lmass": self.Lmass.copy(),
                "Minv": self.Minv.copy(), "anchor": self.anchor.copy(), "da": self.da.copy(),
                "mass_floored": self.mass_floored.copy(), "Pfix": self.Pfix.copy(),
                "frozen": self.frozen}

    def set_adaptation(self, state: dict, source_slots: np.ndarray | None = None) -> None:
        """Take another sampler's adaptation (slot ``s`` from
        ``source_slots[s]``; default the same slot)."""
        src = np.arange(self.S) if source_slots is None else np.asarray(source_slots, int)
        self.eps = np.ascontiguousarray(state["eps"][src])
        self.Hmass = np.ascontiguousarray(state["Hmass"][src])
        self.Lmass = np.ascontiguousarray(state["Lmass"][src])
        self.Minv = np.ascontiguousarray(state["Minv"][src])
        self.anchor = np.ascontiguousarray(state["anchor"][src])
        self.da = np.ascontiguousarray(state["da"][src])
        self.mass_floored = np.ascontiguousarray(state["mass_floored"][src])
        self.Pfix = np.ascontiguousarray(state["Pfix"][src])
        self.frozen = bool(state["frozen"])

    # -- moves -------------------------------------------------------------------

    def u_update(self, adapt: bool) -> None:
        """One update of every ``u_b | C_b``, then the ``α`` refresh."""
        t0 = time.perf_counter()
        cs = self.cs
        if self.arm == "hmc":
            _hmc_kernel(self.U, cs.counts, cs.zone_of, cs.Nslot, self.logbase, self.g, self.a_slot,
                        self.itau2, self.eps, self.da, bool(adapt), self.target_accept, self.nmin,
                        self.nmax, self.eps_jitter, self.Lmass, self.Minv, self.skip_accept,
                        self.drop_normalizer, self.rng, self.stats)
        else:
            _indep_kernel(self.U, cs.counts, cs.zone_of, cs.Nslot, self.logbase, self.g,
                          self.a_slot, self.itau2, self.anchor, bool(adapt), self.indep_scale,
                          self.floor, self.newton_max, self.newton_tol, self.drop_normalizer,
                          bool(self.frozen and not adapt), self.Pfix, self.rng, self.stats,
                          self.modes)
        self.seconds["u"] += time.perf_counter() - t0
        self._refresh()

    def joint_sweep(self, adapt: bool = False) -> tuple[float, float]:
        """``c_sweeps_per_u`` C sweeps, then the ``U`` update and the refresh
        (module notes); returns the seconds of the two parts."""
        t0 = time.perf_counter()
        self.cs.run_sweeps(self.c_sweeps_per_u)
        t1 = time.perf_counter()
        self.seconds["c"] += t1 - t0
        self.u_update(adapt)
        self.sweep += 1
        return t1 - t0, time.perf_counter() - t1

    def warmup(self, sweeps: int, record=None) -> None:
        """``sweeps`` adapting joint sweeps (module notes): the metric is
        recomputed at the midpoint and dual averaging restarted; the step
        size frozen at the end. ``record(self)`` after every sweep."""
        half = sweeps // 2
        for k in range(sweeps):
            if k == half and k > 0 and self.arm == "hmc":
                self.eps = np.exp(self.da[:, 2])
                self.update_mass()
                self._restart_dual_averaging()
            c, u = self.joint_sweep(adapt=True)
            if record is not None:
                record(self, c, u)
        self.end_warmup()

    def run(self, sweeps: int, record=None) -> None:
        for _ in range(sweeps):
            c, u = self.joint_sweep(adapt=False)
            if record is not None:
                record(self, c, u)

    # -- state and summaries -------------------------------------------------------

    def U_numpy(self) -> np.ndarray:
        return self.U.reshape(self.n, self.Z, self.K).copy()

    def log_target(self) -> np.ndarray:
        """``(n,)``: the joint log target (up to a constant): the C sampler's
        log target at the refreshed concentrations plus ``-‖U‖²/(2τ²)``."""
        prior = -0.5 * self.itau2 * (self.U * self.U).sum(1).reshape(self.n, self.Z).sum(1)
        return self.cs.log_target() + prior

    def reset_stats(self) -> None:
        self.stats[:] = 0.0

    def stats_summary(self) -> dict:
        st = self.stats
        tr = st[:, 0]
        out = {"arm": self.arm, "transitions": int(tr.sum()),
               "acceptance": float(st[:, 1].sum() / max(tr.sum(), 1)),
               "mean_accept_prob": float(st[:, 2].sum() / max(tr.sum(), 1)),
               "acceptance_by_slot_min": float(np.min(st[:, 1] / np.maximum(tr, 1))),
               "acceptance_by_slot_max": float(np.max(st[:, 1] / np.maximum(tr, 1))),
               "divergent": int(st[:, 3].sum())}
        if self.arm == "hmc":
            out.update({"step_size_median": float(np.median(self.eps)),
                        "step_size_min": float(self.eps.min()),
                        "step_size_max": float(self.eps.max()),
                        "steps_range": [self.nmin, self.nmax],
                        "mean_leapfrog_steps": float(st[:, 4].sum() / max(tr.sum(), 1)),
                        "mass_floored_eigenvalues": int(self.mass_floored.sum())})
        else:
            out.update({"indep_hessian": self.indep_hessian,
                        "mean_newton_iterations": float(st[:, 5].sum() / max(tr.sum(), 1)),
                        "floored_eigenvalues_per_update": float(st[:, 6].sum() / max(tr.sum(), 1)),
                        "newton_unconverged": int(st[:, 7].sum()),
                        "indep_scale": self.indep_scale})
        return out


__all__ = [
    "U_STATS",
    "JointSampler",
    "digamma",
    "digamma_check",
    "log_conditional",
    "neg_hessian",
    "trigamma",
    "u_stream_states",
    "zone_probabilities",
]
