"""Step 5b, phases 1 and 2: the joint MCMC of the deviations ``U`` and the
realized populations ``C`` given the zone totals (``PLAN_latent_step5b.md``
version 1, §2–§5; :mod:`pmedm_vb.latent.joint_numba`, around step 5's
sampler :mod:`pmedm_vb.latent.sampler_numba`).

    # phase 1, the exactness gate (no project data):
    PYTHONPATH=src python experiments/latent/step5b_joint.py --gate --out /tmp/s5b_gate --threads 4
    # phase 2, the pilot (one U arm per job; the two arms can run at the same time):
    R=/lustre/isaac24/proj/UTK0533/pmedm_vb_runs
    PYTHONPATH=src python experiments/latent/step5b_joint.py \\
        --config experiments/embed/stage1_v2.json --regions experiments/latent/regions_tn.json \\
        --run $R/embed/stage1_v2/d16_g0.5_r0.01 --step1 $R/latent/step1_sigma \\
        --step3 $R/latent/step3 --step3b $R/latent/step3b --step4 $R/latent/step4 \\
        --step4c $R/latent/step4c --out $R/latent/step5b_pilot_hmc --u-arm hmc --threads 16
    #   (and the same with --u-arm indep --out $R/latent/step5b_pilot_indep)
    # the dry run of the pilot path, no project data:
    PYTHONPATH=src python experiments/latent/step5b_joint.py --synthetic --out /tmp/s5b_syn \\
        --sweeps 300 --burn 100 --draw-sweeps 100 --threads 4 --u-arm hmc

**Gate** (``--gate``; §4 item 1, §5's first bullet). A toy region whose
joint target is computed exactly: 2 zones, 20 atoms (atom 19 off zone 1's
support), 5 cells, ``N = (3, 4)``, ``K = 1``, ``τ = 1``, ``κ = 8``
(``κ s_b`` 3.4 and 4.6), ``Σ`` block-diagonal (a dense random block per
zone), the C sampler's default moves (single-unit mix 0.3/0.2/0.2/0.3 with a
small kernel, one occupied-record pile move per unit, second record from
``r̂``). With a block ``Σ`` the joint target factorizes over zones, so each
zone's ``π(u_b, C_b)`` is computed on a grid of ``u_b`` (``[-7, 7]``, step
0.005, trapezoid weights) times its enumerated compositions (1,540 and
8,855). ``--gate-chains`` (256) chains, ``--gate-warmup`` (300) adapting
joint sweeps, then ``--gate-sweeps`` (4,000) recorded sweeps, the state
recorded after *every* sweep whatever moved; the short run is the first
tenth. Per zone: ``u_b``'s Kolmogorov–Smirnov distance from the exact
marginal and its total variation over 40 bins of equal exact probability;
the total variation of the zone's composition and the mean over the five
cells of the total variation of the cell's count. **Noise reference** (as
step 5's gate, averaged over ``--gate-splits`` (16) random splits of the
chains into halves to steady it): the same distance between two halves of
the chains, halved (for KS: two halves of ``n/2`` draws have ``E KS ≈
2 E KS(all, F)``; derived here, a heuristic); exact: distance/noise about 1
at both lengths, the distance shrinking about ``√10``. Rows: HMC; independence MH; HMC with two
C sweeps per ``U`` update; independence MH with the frozen precision (the
``--indep-hessian frozen`` option); broken variants: ``α`` not refreshed after a
``U`` update (HMC and independence), HMC's accept step skipped (from the
end of the warm-up, so with the tuned step size; skipped during the warm-up
too, dual averaging's early large steps carry ``U`` off to where ``p``
underflows and the run stops, which is also a detection), the gradient's
``-ḡ_b`` term left out. A broken variant whose run fails is reported as
detected. The last is *not* expected to move the
distributions: leapfrog with any position-dependent force is
volume-preserving and reversible, so the chain stays exact; it is caught by
the gradient check (below) and by its acceptance rate, both printed. The
flag column (chosen here, a heuristic): ``ok`` when every distance/noise is
below 1.6 at the long run, ``DETECTED`` when one is above 3.
**Gradient check:** the analytic gradient against central differences
(Richardson-extrapolated, steps ``1e-3`` and ``5e-4``) on the toy and on a
random zone with 400 atoms, ``K = 6``, 40 occupied records; the Hessian
(used for the metric and Newton) likewise against differences of the
gradient; the broken gradient too. ``ψ`` and ``ψ'`` against scipy
(:func:`~pmedm_vb.latent.joint_numba.digamma_check`); ``p`` of the kernels
against a numpy softmax. Writes ``<out>/gate.txt`` and ``gate.json``.

**Pilot** (§4 item 2): units ``--region`` (knoxville_core, nashville_core),
replicate ``--replicate`` (0) of simulation S at step 4c's pairs, the totals
at the module's mean rounded as step 5 does, built by
:func:`step5_pilot.build_real_unit` (``Û`` the cut MAP), with the engine's
zone log bases and basis ``g`` (from ``parts``) restricted to the sampler's
atoms (``p`` at ``Û`` checked against the engine's). ``--chains`` (4) joint
chains: ``U`` started at ``Û``, at 0, at the fixed-covariance fit
(:func:`~pmedm_vb.latent.fixed_covariance.fit_cut_U_fixed_covariance`) and
at ``Û`` plus a draw of its Laplace approximation (the cut information, as
``build_real_unit``'s parameter draws), cycling; ``C`` from step 5's
dispersed starts. The C sampler's proposal tables at ``Û``; moves as step 5's
phase 3 (``--mix``, ``--pile-moves 1N``, ``--pile-first occupied``,
``--pile-second r_hat``); ``--c-sweeps-per-u`` (1) C sweeps per ``U``
update; ``--u-arm`` ``hmc`` (``--hmc-steps`` 6, jittered ±20%, step size
jittered ±10%, target acceptance ``--hmc-target`` 0.8) or ``indep``
(``--indep-scale`` 1; ``--indep-hessian mode``, the plan's Laplace
precision at each mode, or ``frozen``, a cheaper option: see
:mod:`~pmedm_vb.latent.joint_numba`). ``--burn`` (1,000) adapting sweeps, then
``--sweeps`` (5,000), every sweep recorded: ``U``, the prior's
household-size cells under ``p(U)`` (``N_b Σ_i p_bi x_ij``, ``x`` the fitted
table ``household_size``'s cells), the traced functionals of ``C`` (step
5's classes, at most ``--max-per-class`` per class, ``hhsize`` included),
the joint log target, seconds of the C and ``U`` parts.

Reported (``summary.txt``, ``pilot.json``): mixing (arviz's rank-normalized
split ``R̂``, bulk and tail ESS; ESS per sweep = ESS over chains × kept
sweeps) for every ``u_bk`` (class ``U``), the prior's household-size cells
(class ``hh_prior``) and the functionals by class; the burn-in diagnostic
of step 5 on the joint log target; ``U``'s acceptance, step sizes, leapfrog
steps, divergences (Newton's iterations for ``indep``), warm-up and kept
separately; seconds per sweep (C, ``U``, total); the warm-started chains'
re-burn: ``--param-draws`` (4) chains, one per totals draw of the module
(``build_real_unit``'s draws: totals and their refitted ``r̂``), each from
joint chain ``d mod chains``'s final state with its totals adjusted
(:func:`step5_pilot.warm_starts`) and ``U`` carried over, the adaptation
(step size, metric, anchor) taken from that chain and frozen,
``--draw-sweeps`` (1,000) sweeps; :func:`step5_pilot.reburn` on the log
target and on the prior's 7+ households (summed over zones); the posterior
mean of ``U`` against ``Û``, the fixed-covariance fit and 0 (in posterior
sd); household sizes against the truth: the prior's under the joint
posterior of ``U`` (posterior mean of ``N_b Σ_i p_bi x_ij``), at ``Û``, at
0 and at the fixed-covariance fit, and the posterior's (the ``hhsize``
functionals of ``C``), summed over zones; the mixing rule (§5, below) and
the diagnosis (§5).

**Mixing rule** (§5, fixed before results): projected over 60 minutes per
unit on one 16-core node, step 5's cost model and projection
(:func:`step5_pilot.rule_v3`'s, the budget 3,600 s instead of 1,800 s; 50
totals draws per unit, one cold burn-in of the chains, the draws'
re-burn the largest seen, on either re-burn statistic), the median ``u_bk``
and the median functional of every class at least 100 effective draws (bulk
and tail), and ``R̂ < 1.01`` for at least 95% and ``< 1.05`` for all (``U``
and functionals; the ``hh_prior`` class reported beside, not in the verdict).

**Diagnosis** (§5, reported): the prior's 7+ households under the joint
posterior of ``U``, pooled over the regions' zones, over the truth: within
2% (``|ratio - 1| ≤ 0.02``): the lean is an artifact of the Gaussian
collapse; 5% or more short (``ratio ≤ 0.95``): the lean is the model's;
otherwise between. Printed per region and pooled over the regions done
(``<out>/diagnosis.json``, rewritten after each region).

**Files** (``<out>/<region>/``): ``traces.npz`` (``U``, ``hh_prior``,
functionals as float32, log target, seconds, totals check),
``u_mixing.csv`` (per ``u_bk``: mean, sd, ``R̂``, ESS, ``Û``, the
fixed-covariance fit), ``functionals.csv``, ``draws_traces.npz``,
``summary.txt`` and ``pilot.json`` (written last: a region with it is
skipped, so a job can be resubmitted unchanged).

**Synthetic** (``--synthetic``): the pilot path on step 5's made-up units
(:func:`step5_pilot.build_synthetic_unit`, 4 and 6 zones), with what they
lack made up: ``g`` the standardized kernel features of the synthetic
kernel's centres (``K`` = the kernel basis's size), the log base ``log p``
(so ``p(0)`` is the unit's ``p``), ``τ = --synthetic-tau``; the four ``U``
starts are stand-ins: a random tilt ``N(0, (τ/2)²)`` for ``Û``, 0, another
random tilt for the fixed-covariance fit, ``Û`` plus ``N(0, (τ/3)²)``; the
household-size "cells" are the ``hhsize`` functionals' 7 household columns,
the truth the made-up population's. For checking the driver; its numbers
say nothing about simulation S.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.special import gammaln, logsumexp

import step5_pilot as s5p

#: Seed tag of step 5b (apart from steps 4c–5).
STEP5B_TAG = 5005
#: The plan's §5: budget per unit, totals draws per unit, the node's cores.
BUDGET_SECONDS = 3600.0
BUDGET_DRAWS = 50
NODE_THREADS = 16
ESS_UNIT_MIN = 100.0
RHAT_MAX = 1.01
RHAT_SHARE_MIN = 0.95
RHAT_ALL_MAX = 1.05
#: The diagnosis's thresholds (§5).
DIAG_WITHIN = 0.02
DIAG_SHORT = 0.05
#: The gate's flag thresholds (chosen here, a heuristic).
GATE_OK = 1.6
GATE_BAD = 3.0
U_START_NAMES = ("U_hat", "zero", "fixedcov", "U_hat_laplace")


# ==========================================================================
# Phase 1: the gate
# ==========================================================================


def gate_problem() -> dict:
    """The toy of the module notes."""
    from pmedm_vb.latent.sampler import BlockCovariance
    from pmedm_vb.latent.sampler_numba import KernelSpec

    rng = np.random.default_rng(20261130)
    Z, M, C = 2, 20, 5
    T = rng.integers(1, 3, (M, C)) * (rng.random((M, C)) < 0.35)
    for i in range(M):
        if not T[i].any():
            T[i, rng.integers(C)] = 1
    T0 = sp.csr_matrix(T.astype(float))
    N = np.array([3, 4])
    logbase = rng.normal(0.0, 0.5, (Z, M))
    logbase[1, 19] = -np.inf
    g = rng.normal(0.0, 1.0, (M, 1))
    g = (g - g.mean(0)) / g.std(0)
    tau, kappa = 1.0, 8.0
    p0 = np.exp(logbase - logsumexp(logbase, axis=1, keepdims=True))
    sup = np.isfinite(logbase)
    r_hat = 0.5 * p0 + 0.5 * sup / sup.sum(1, keepdims=True)
    rows = np.arange(C)[None, :] * Z + np.arange(Z)[:, None]
    true = np.zeros((Z, M), dtype=int)
    true[0, [0, 3, 7]] = 1
    true[1, [1, 5, 12]] = [2, 1, 1]
    Y = np.zeros(C * Z)
    blocks = []
    for b in range(Z):
        A = rng.normal(0.0, 0.6, (C, C))
        blocks.append(A @ A.T + 0.8 * np.eye(C))
        Y[rows[b]] = true[b] @ T + rng.normal(0.0, 1.0, C)
    cov = BlockCovariance(np.array(blocks))
    z = rng.normal(0.0, 1.0, (M, 2))
    kernel = KernelSpec(z, rng.normal(0.0, 1.0, (3, 2)), 0.8)
    return {"Z": Z, "M": M, "C": C, "T0": T0, "N": N, "logbase": logbase, "g": g, "tau": tau,
            "kappa": kappa, "p0": p0, "r_hat": r_hat, "Y": Y, "cov": cov, "rows": rows,
            "kernel": kernel}


def compositions(N: int, M: int) -> np.ndarray:
    """All ``(n, M)`` compositions of ``N`` into ``M`` parts (multisets)."""
    out = [np.bincount(c, minlength=M) for c in itertools.combinations_with_replacement(range(M), N)]
    return np.array(out, dtype=np.int64)


def exact_zone(prob: dict, b: int, grid: np.ndarray) -> dict:
    """Zone ``b``'s exact joint ``π(u_b, C_b)`` on ``grid`` × compositions,
    its marginals (``u``: density and CDF on the grid; ``C``: probabilities)."""
    M, N = prob["M"], int(prob["N"][b])
    comps = compositions(N, M)
    T = prob["T0"].toarray()
    lb, g, tau = prob["logbase"][b], prob["g"][:, 0], prob["tau"]
    a = prob["kappa"] * N / prob["N"].sum()
    sup = np.isfinite(lb)
    off = (comps[:, ~sup] > 0).any(1)
    Sb = prob["cov"].blocks[b]
    e = prob["Y"][prob["rows"][b]][None, :] - comps @ T
    const = (gammaln(N + 1.0) - gammaln(comps + 1.0).sum(1)
             - 0.5 * np.einsum("ci,ij,cj->c", e, np.linalg.inv(Sb), e))
    const = np.where(off, -np.inf, const)
    cs = np.where(sup[None, :], comps, 0)
    lj = np.empty((grid.size, comps.shape[0]))
    ar = np.arange(M)
    for k, u in enumerate(grid):
        eta = np.where(sup, lb + g * u, -np.inf)
        p = np.exp(eta - logsumexp(eta))
        al = a * p
        L = np.zeros((N + 1, M))
        alpos = np.where(sup, al, 1.0)
        for v in range(1, N + 1):
            L[v] = np.where(sup, gammaln(v + alpos) - gammaln(alpos), 0.0)
        lj[k] = (L[cs, ar[None, :]].sum(1) + gammaln(a) - gammaln(N + a)
                 - 0.5 * u * u / tau ** 2)
    lj += const[None, :]
    w = np.full(grid.size, grid[1] - grid[0])
    w[[0, -1]] *= 0.5
    mx = lj[np.isfinite(lj)].max()
    W = np.exp(lj - mx)
    fu = W.sum(1)
    Zn = float(w @ fu)
    dens = fu / Zn
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(grid))])
    pc = (w @ W) / Zn
    radix = (N + 1) ** np.arange(M, dtype=np.int64)
    codes = comps @ radix
    order = np.argsort(codes)
    cells = comps @ T.astype(np.int64)                      # (n_comps, C) cell totals
    return {"grid": grid, "dens": dens, "cdf": cdf / cdf[-1], "pc": pc / pc.sum(),
            "codes_sorted": codes[order], "order": order, "radix": radix, "cells": cells,
            "n_states": int((pc > 0).sum()), "mass_at_edges": float(dens[[0, -1]].max())}


def _ks_exact(x: np.ndarray, ex: dict) -> float:
    xs = np.sort(x)
    F = np.interp(xs, ex["grid"], ex["cdf"])
    n = xs.size
    i = np.arange(1, n + 1)
    return float(max((i / n - F).max(), (F - (i - 1) / n).max()))


def _ks2(x: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import ks_2samp
    return float(ks_2samp(x, y).statistic)


def _tv(f, g_) -> float:
    return 0.5 * float(np.abs(np.asarray(f) - np.asarray(g_)).sum())


def _freq(idx: np.ndarray, K: int) -> np.ndarray:
    return np.bincount(idx.ravel(), minlength=K) / idx.size


def gate_distances(u: np.ndarray, cidx: np.ndarray, ex: dict, bins: np.ndarray,
                   splits: np.ndarray) -> dict:
    """``u``: ``(T, chains)`` draws of ``u_b``; ``cidx``: ``(T, chains)``
    composition indices; ``splits``: ``(R, chains)`` random permutations of
    the chains. Distances to the exact marginals, and their noise references:
    the distance between two halves of the chains, halved, averaged over the
    ``R`` random splits (module notes)."""
    n = u.shape[1]
    h = n // 2
    K = ex["pc"].size
    pb = np.diff(np.interp(bins, ex["grid"], ex["cdf"]))
    ub = np.clip(np.searchsorted(bins, u, side="right") - 1, 0, bins.size - 2)
    cells = []
    for j in range(ex["cells"].shape[1]):
        vals = ex["cells"][:, j]
        V = int(vals.max()) + 1
        cells.append((vals[cidx], np.bincount(vals, weights=ex["pc"], minlength=V), V))
    nb = bins.size - 1

    def dist(sel_a, sel_b=None):
        """Distances of chains ``sel_a`` to the exact marginals (``sel_b``
        None) or to chains ``sel_b``."""
        if sel_b is None:
            ks = _ks_exact(u[:, sel_a].ravel(), ex)
            tu = _tv(_freq(ub[:, sel_a], nb), pb)
            tc = _tv(_freq(cidx[:, sel_a], K), ex["pc"])
            tl = np.mean([_tv(_freq(cv[:, sel_a], V), pe) for cv, pe, V in cells])
        else:
            ks = _ks2(u[:, sel_a].ravel(), u[:, sel_b].ravel())
            tu = _tv(_freq(ub[:, sel_a], nb), _freq(ub[:, sel_b], nb))
            tc = _tv(_freq(cidx[:, sel_a], K), _freq(cidx[:, sel_b], K))
            tl = np.mean([_tv(_freq(cv[:, sel_a], V), _freq(cv[:, sel_b], V)) for cv, _pe, V in cells])
        return np.array([ks, tu, tc, tl])

    full = dist(np.arange(n))
    noise = np.mean([dist(perm[:h], perm[h:]) for perm in splits], axis=0) / 2
    keys = ("ks", "tv_u", "tv_c", "tv_cell")
    return {**{k: float(v) for k, v in zip(keys, full)},
            **{f"{k}_noise": float(v) for k, v in zip(keys, noise)}}


def gate_configs() -> list:
    return [
        ("HMC", "hmc", {}),
        ("independence MH", "indep", {}),
        ("HMC, 2 C sweeps per U update", "hmc", {"c_sweeps_per_u": 2}),
        ("indep MH, frozen Hessian (option)", "indep", {"indep_hessian": "frozen"}),
        ("BROKEN: HMC, alpha not refreshed", "hmc", {"refresh_alpha": False}),
        ("BROKEN: indep, alpha not refreshed", "indep", {"refresh_alpha": False}),
        ("BROKEN: HMC, accept step skipped", "hmc", {"skip_accept_after_warmup": True}),
        ("BROKEN: HMC, gradient without -gbar", "hmc", {"drop_normalizer": True}),
    ]


def run_gate_config(prob: dict, exacts: list, name: str, arm: str, flags: dict, args,
                    seed: int) -> list:
    from pmedm_vb.latent.joint_numba import JointSampler
    from pmedm_vb.latent.sampler import SamplerInputs
    from pmedm_vb.latent.sampler_numba import NumbaSampler, ProposalMix4

    n = args.gate_chains
    Z, M = prob["Z"], prob["M"]
    N = np.repeat(prob["N"][None, :], n, 0)
    inputs = SamplerInputs(prob["T0"], prob["Y"], N, prob["p0"], prob["r_hat"], prob["kappa"])
    cs = NumbaSampler(inputs, prob["cov"], ProposalMix4(0.3, 0.2, 0.2, 0.3), seed=seed,
                      threads=args.threads, kernel=prob["kernel"], pile_moves=N,
                      pile_first="occupied", pile_second="r_hat")
    flags = dict(flags)
    late_skip = flags.pop("skip_accept_after_warmup", False)
    js = JointSampler(cs, prob["logbase"], prob["g"], prob["tau"], np.zeros((Z, 1)), arm=arm,
                      seed=seed + 1, hmc_steps=args.hmc_steps, **flags)
    js.warmup(args.gate_warmup)
    js.skip_accept = bool(late_skip)              # the broken variant, with the tuned step size
    warm = js.stats_summary()
    js.reset_stats()
    L = args.gate_sweeps
    us = np.empty((L, n, Z))
    codes = np.empty((L, n, Z), dtype=np.int64)
    radix = [ex["radix"] for ex in exacts]

    def record(j, _c, _u):
        k = j.sweep - args.gate_warmup - 1
        us[k] = j.U.reshape(n, Z)
        cnt = j.cs.counts.reshape(n, Z, M)
        for b in range(Z):
            codes[k, :, b] = cnt[:, b, :] @ radix[b]

    t0 = time.perf_counter()
    js.run(L, record=record)
    secs = time.perf_counter() - t0
    st = js.stats_summary()
    rows = []
    for b, ex in enumerate(exacts):
        pos = np.searchsorted(ex["codes_sorted"], codes[:, :, b])
        if np.any(ex["codes_sorted"][np.minimum(pos, ex["codes_sorted"].size - 1)]
                  != codes[:, :, b]):
            raise RuntimeError("a recorded state is not a composition of N_b")
        cidx = ex["order"][pos]
        bins = np.interp(np.linspace(0, 1, args.gate_bins + 1), ex["cdf"], ex["grid"])
        bins[0], bins[-1] = -np.inf, np.inf
        res = {}
        splits = np.stack([np.random.default_rng([seed, b, r]).permutation(n)
                           for r in range(args.gate_splits)])
        for tag, T_ in (("short", L // 10), ("long", L)):
            res[tag] = gate_distances(us[:T_, :, b], cidx[:T_], ex, bins, splits)
        rows.append({"config": name, "arm": arm, "zone": b, **{
            f"{k}_{tag}": v for tag in ("short", "long") for k, v in res[tag].items()},
            "acceptance": st["acceptance"], "mean_accept_prob": st["mean_accept_prob"],
            "warmup_acceptance": warm["acceptance"],
            "step_size": st.get("step_size_median", np.nan),
            "newton_iterations": st.get("mean_newton_iterations", np.nan),
            "c_acceptance": {k: v["rate"] for k, v in cs.acceptance().items()},
            "seconds": secs})
    return rows


def gradient_checks() -> dict:
    """Module notes: gradient and Hessian against finite differences."""
    from pmedm_vb.latent.joint_numba import log_conditional, neg_hessian

    def fd_grad(f, u, h):
        K = u.size
        out = np.empty(K)
        for k in range(K):
            e = np.zeros(K)
            e[k] = h
            out[k] = (f(u + e) - f(u - e)) / (2 * h)
        return out

    def rich(f, u):
        return (4 * fd_grad(f, u, 5e-4) - fd_grad(f, u, 1e-3)) / 3

    out = {}
    rng = np.random.default_rng(5)
    prob = gate_problem()
    cases = []
    cnt = np.zeros(prob["M"], dtype=np.int64)
    cnt[[0, 2, 5, 9]] = [1, 2, 1, 3]
    for u in (-1.5, -0.3, 0.4, 2.0):
        cases.append(("toy", np.array([u]), cnt, prob["logbase"][0], prob["g"],
                      prob["kappa"] * 3 / 7, prob["tau"]))
    M, K = 400, 6
    g = rng.normal(size=(M, K))
    lb = rng.normal(0.0, 1.0, M)
    lb[:20] = -np.inf
    c2 = np.zeros(M, dtype=np.int64)
    idx = rng.choice(np.arange(20, M), 40, replace=False)
    c2[idx] = rng.integers(1, 6, 40)
    for _ in range(4):
        cases.append(("M400_K6", rng.normal(0.0, 0.5, K), c2, lb, g, 5.0, 0.7))
    err, err_b, err_h = {}, {}, {}
    for tag, u, cn, lb_, g_, a, tau in cases:
        case = (cn, lb_, g_, a, tau)

        def value(x, case=case):
            return log_conditional(x, *case)[0]

        fd = rich(value, u)
        an = log_conditional(u, *case)[1]
        br = log_conditional(u, *case, drop_normalizer=True)[1]
        H = neg_hessian(u, *case)
        Kk = u.size
        Hfd = np.empty((Kk, Kk))
        for k in range(Kk):
            def minus_grad_k(x, case=case, k=k):
                return -log_conditional(x, *case)[1][k]

            Hfd[k] = rich(minus_grad_k, u)
        sc = max(np.abs(fd).max(), 1e-300)
        err.setdefault(tag, []).append(float(np.abs(an - fd).max() / sc))
        err_b.setdefault(tag, []).append(float(np.abs(br - fd).max() / sc))
        err_h.setdefault(tag, []).append(float(np.abs(H - Hfd).max() / np.abs(Hfd).max()))
    for tag, e_ in err.items():
        out[tag] = {"grad_max_rel": max(e_), "broken_grad_max_rel": max(err_b[tag]),
                    "broken_grad_min_rel": min(err_b[tag]), "hessian_max_rel": max(err_h[tag])}
    out["pass"] = bool(all(v["grad_max_rel"] <= 1e-6 for v in out.values() if isinstance(v, dict)))
    out["broken_detected"] = bool(all(v["broken_grad_min_rel"] > 1e-6 for k, v in out.items()
                                      if isinstance(v, dict)))
    return out


def _gate_part(r: dict, keys: tuple, ratios: dict, t: str) -> str:
    return " ".join(f"{r[f'{a}_{t}']:{7 if a == 'ks' else 6}.4f} {q:5.2f}"
                    for (a, _), q in zip(keys, ratios[t]))


def run_gate(args) -> None:
    import numba

    from pmedm_vb.latent.joint_numba import digamma_check, zone_probabilities
    from pmedm_vb.progress import write_text

    t_all = time.perf_counter()
    lines = [f"step 5b phase 1 gate; numba {numba.__version__}, threads {numba.get_num_threads()}"]
    print(lines[0], flush=True)
    dg = digamma_check()
    gc = gradient_checks()
    prob = gate_problem()
    U = np.array([[0.7], [-1.1]])
    P = zone_probabilities(U, prob["logbase"], prob["g"])
    eta = prob["logbase"] + prob["g"][:, 0][None, :] * U
    ref = np.exp(eta - logsumexp(eta, axis=1, keepdims=True))
    p_err = float(np.abs(P - ref).max())
    lines += [f"digamma/trigamma vs scipy on {dg['points']} log-spaced points in {dg['range']}: "
              f"digamma max rel {dg['digamma_max_rel']:.2e} (beyond 1e-3 of its zero "
              f"{dg['digamma_max_rel_away_from_root']:.2e}; |err|/max(1,|psi|) "
              f"{dg['digamma_max_err_over_max1']:.2e}), trigamma max rel "
              f"{dg['trigamma_max_rel']:.2e}",
              f"p of the kernels vs a numpy softmax (toy, 2 zones): max abs diff {p_err:.2e}",
              "gradient vs central differences (Richardson), max relative error over the points "
              "(analytic; broken = without -gbar; Hessian vs differences of the gradient):"]
    for tag, v in gc.items():
        if isinstance(v, dict):
            lines.append(f"  {tag:8s}: analytic {v['grad_max_rel']:.2e}; broken "
                         f"{v['broken_grad_min_rel']:.2e}..{v['broken_grad_max_rel']:.2e}; "
                         f"Hessian {v['hessian_max_rel']:.2e}")
    lines.append(f"  gradient within 1e-6: {'PASS' if gc['pass'] else 'FAIL'}; broken gradient "
                 f"detected (> 1e-6 at every point): {'yes' if gc['broken_detected'] else 'NO'}")
    print("\n".join(lines[1:]), flush=True)
    grid = np.arange(-7.0, 7.0 + 1e-9, 0.005)
    t0 = time.perf_counter()
    exacts = [exact_zone(prob, b, grid) for b in range(prob["Z"])]
    step = grid[1] - grid[0]
    m1 = [float((e["grid"] * e["dens"]).sum() * step) for e in exacts]
    m2 = [float((e["grid"] ** 2 * e["dens"]).sum() * step) for e in exacts]
    lines.append(f"exact target: zones' states {[e['n_states'] for e in exacts]} x {grid.size} grid "
                 f"points of u ({time.perf_counter() - t0:.1f} s); density at the grid's ends "
                 f"{max(e['mass_at_edges'] for e in exacts):.1e}; exact E[u_b] "
                 f"{[round(m, 4) for m in m1]}, sd "
                 f"{[round(float(np.sqrt(b - a * a)), 4) for a, b in zip(m1, m2)]}")
    lines.append(f"chains {args.gate_chains}, warm-up {args.gate_warmup} adapting sweeps, then "
                 f"{args.gate_sweeps // 10} (short) and {args.gate_sweeps} (long) recorded sweeps, "
                 "state recorded after every sweep; distance/noise (noise = distance between halves "
                 f"of the chains / 2); flag: ok if every ratio < {GATE_OK} at the long run, "
                 f"DETECTED if one > {GATE_BAD}")
    print("\n".join(lines[-2:]), flush=True)
    rows = []
    head = (f"  {'config':38s} z | {'KS(u)':>7s} {'r':>5s} {'TVu':>6s} {'r':>5s} {'TV(C)':>6s} "
            f"{'r':>5s} {'TVcell':>6s} {'r':>5s} || long: {'KS(u)':>7s} {'r':>5s} {'TVu':>6s} "
            f"{'r':>5s} {'TV(C)':>6s} {'r':>5s} {'TVcell':>6s} {'r':>5s} | shrink KS/TVC | "
            "U acc | flag")
    lines += ["", head, "  " + "-" * (len(head) - 2)]
    print("\n".join(lines[-3:]), flush=True)
    for k, (name, arm, flags) in enumerate(gate_configs()):
        if args.gate_only and not any(t in name for t in args.gate_only):
            continue
        try:
            rs = run_gate_config(prob, exacts, name, arm, flags, args,
                                 seed=1000 + 17 * k + 100003 * args.gate_seed)
        except (ValueError, FloatingPointError, ZeroDivisionError) as err:
            if not name.startswith("BROKEN"):
                raise
            line = f"  {name:38s} - | failed: {err!r} | DETECTED (the chain broke down)"
            lines.append(line)
            print(line, flush=True)
            rows.append({"config": name, "arm": arm, "flag": "DETECTED", "failed": repr(err)})
            continue
        for r in rs:
            keys = (("ks", "ks_noise"), ("tv_u", "tv_u_noise"), ("tv_c", "tv_c_noise"),
                    ("tv_cell", "tv_cell_noise"))
            ratios = {t: [r[f"{a}_{t}"] / max(r[f"{b}_{t}"], 1e-12) for a, b in keys]
                      for t in ("short", "long")}
            r["ratios_short"], r["ratios_long"] = ratios["short"], ratios["long"]
            r["shrink_ks"] = r["ks_short"] / max(r["ks_long"], 1e-12)
            r["shrink_tv_c"] = r["tv_c_short"] / max(r["tv_c_long"], 1e-12)
            mx = max(ratios["long"])
            r["flag"] = "ok" if mx < GATE_OK else ("DETECTED" if mx > GATE_BAD else "unclear")

            line = (f"  {name:38s} {r['zone']} | {_gate_part(r, keys, ratios, 'short')} || "
                    f"long: {_gate_part(r, keys, ratios, 'long')} | "
                    f"{r['shrink_ks']:5.2f} {r['shrink_tv_c']:5.2f} | {r['acceptance']:.3f} | "
                    f"{r['flag']}")
            lines.append(line)
            print(line, flush=True)
            rows.append(r)
    exact_rows = [r for r in rows if not r["config"].startswith("BROKEN")]
    if not exact_rows or not any(r["config"] == "HMC" for r in rows) or not any(
            "without -gbar" in r["config"] for r in rows):
        lines.append(f"(a subset of the rows: --gate-only; total {time.perf_counter() - t_all:.0f} s)")
        print(lines[-1], flush=True)
        args.out.mkdir(parents=True, exist_ok=True)
        write_text(args.out / "gate.txt", "\n".join(lines) + "\n")
        return
    broken = {}
    for r in rows:
        if r["config"].startswith("BROKEN"):
            broken.setdefault(r["config"], []).append(r["flag"] == "DETECTED")
    hmc = next(r for r in rows if r["config"] == "HMC")
    nodrop = next(r for r in rows if "without -gbar" in r["config"])
    nodrop_acc = nodrop.get("acceptance", float("nan"))
    lines += ["",
              f"exact configurations: every ratio < {GATE_OK} at the long run: "
              f"{'yes' if all(r['flag'] == 'ok' for r in exact_rows) else 'NO'}; median shrink "
              f"KS {np.median([r['shrink_ks'] for r in exact_rows]):.2f}, TV(C) "
              f"{np.median([r['shrink_tv_c'] for r in exact_rows]):.2f} (sqrt(10) = 3.16)",
              "broken variants detected by the distributions: "
              + "; ".join(f"{k}: {'yes' if any(v) else 'no'}" for k, v in broken.items()),
              f"  the gradient without -gbar: caught by the gradient check "
              f"({'yes' if gc['broken_detected'] else 'NO'}) and by U's acceptance "
              f"({nodrop_acc:.3f} against HMC's {hmc['acceptance']:.3f}); its "
              "distributions are expected exact (module notes)",
              f"total {time.perf_counter() - t_all:.0f} s"]
    print("\n".join(lines[-5:]), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    write_text(args.out / "gate.txt", "\n".join(lines) + "\n")
    write_text(args.out / "gate.json", json.dumps(
        {"digamma": dg, "gradient": gc, "p_error": p_err, "rows": rows,
         "settings": {"chains": args.gate_chains, "warmup": args.gate_warmup,
                      "sweeps": args.gate_sweeps, "bins": args.gate_bins,
                      "hmc_steps": args.hmc_steps}}, indent=1, default=s5p._json_default))


# ==========================================================================
# Phase 2: the pilot
# ==========================================================================


@dataclass
class JointUnit:
    """A pilot unit plus what the joint sampler needs (module notes)."""

    unit: s5p.PilotUnit
    logbase: np.ndarray                  # (Z, M) on the support's atoms
    g: np.ndarray                        # (M, K)
    tau: float
    starts: dict                         # name -> (Z, K)
    xhh: sp.csr_matrix                   # (M, J) household-size cells
    hh_labels: list
    hh_truth: np.ndarray                 # (Z, J)
    hhfun_truth: np.ndarray              # (Z, n hhsize functionals)
    info: dict = field(default_factory=dict)

    @property
    def K(self) -> int:
        return self.g.shape[1]


def seven_plus(labels: list) -> int:
    """Position of the 7+ household-size cell (``size_ge_7``; else the last)."""
    for j, lab in enumerate(labels):
        if "ge_7" in str(lab) or "7plus" in str(lab):
            return j
    return len(labels) - 1


def build_joint_real(rid: str, args) -> JointUnit:
    import step4c_joint as s4c
    from scipy.linalg import cholesky, solve_triangular

    from pmedm_vb.latent.fixed_covariance import fit_cut_U_fixed_covariance
    from pmedm_vb.latent.free_shares import cut_information, shares_to_psi
    from pmedm_vb.latent.joint_numba import zone_probabilities
    from pmedm_vb.latent.posterior import Functionals, zone_truth

    t0 = time.perf_counter()
    parts: dict = {}
    unit = s5p.build_real_unit(rid, args, tag=STEP5B_TAG, parts=parts)
    engine, fit, rep = parts["engine"], parts["fit"], parts["rep"]
    keep = unit.keep
    logbase = np.ascontiguousarray(np.asarray(engine.logb_zones, float)[keep].T)
    g = np.ascontiguousarray(np.asarray(engine.H, float)[keep])
    tau = float(unit.info["tau"])
    if abs(tau - float(fit.tau)) > 1e-12 * tau:
        raise RuntimeError("tau differs between the unit and the fit")
    P = zone_probabilities(fit.U, logbase, g)
    sup = unit.p > 0
    if not np.array_equal(np.isfinite(logbase), sup):
        raise RuntimeError("the engine's log bases' support differs from p's")
    p_abs = float(np.abs(P - unit.p).max())
    p_rel = float((np.abs(P - unit.p)[sup] / unit.p[sup]).max())
    seconds_unit = time.perf_counter() - t0
    # the fixed-covariance fit and a Laplace draw around U-hat
    theta0 = np.zeros(g.shape[1])
    psi = shares_to_psi(parts["shares"])
    t1 = time.perf_counter()
    fc, _st, rec = fit_cut_U_fixed_covariance(engine, theta0, tau, psi, gtol=args.map_gtol,
                                              max_iter=args.map_max_iter)
    seconds_fc = time.perf_counter() - t1
    ev0 = engine.evaluate(theta0, fit.U, fit.psi, gradient=False)
    R = cholesky(cut_information(engine, ev0, fit.tau), lower=False)
    rng = np.random.default_rng([args.seed, s4c.SIM_INDEX["S"], rep.index, args.replicate,
                                 STEP5B_TAG, 9])
    U_lap = fit.U + solve_triangular(R, rng.standard_normal(fit.U.size), lower=False).reshape(
        fit.U.shape)
    starts = {"U_hat": np.asarray(fit.U, float), "zero": np.zeros_like(fit.U),
              "fixedcov": np.asarray(fc.U, float), "U_hat_laplace": U_lap}
    # household-size cells of the fitted table, and the truth
    names = list(rep.pA.cells)
    C = len(names)
    if C != unit.T0.shape[1]:
        raise RuntimeError("the fitted cells' names do not match T0's columns")
    hh = [j for j, nm in enumerate(names) if nm.split(":", 1)[0] == "household_size"]
    if not hh:
        raise RuntimeError("no household_size cells among the fitted cells")
    labels = [names[j].split(":", 1)[1] for j in hh]
    xhh = sp.csr_matrix(unit.T0)[:, hh].tocsr()
    hh_truth = np.asarray(rep.true_pop.Y, float)[:, :C][:, hh]
    s = s4c._SHARED
    fun = s["fun"]
    cols = parts["cols"]
    sel = cols[fun.cls[cols] == "hhsize"]
    if not np.array_equal(fun.names[sel], unit.names[unit.cls == "hhsize"]):
        raise RuntimeError("the hhsize functionals' order differs")
    weight = np.zeros(s["data"].weight.size)
    weight[rep.joint.units] = rep.true_pop.counts
    hhfun_truth = zone_truth(Functionals(G=fun.G[:, sel].tocsc(), cls=fun.cls[sel],
                                         names=fun.names[sel]), rep.ref["zone"], weight, rep.Z)
    info = {"p_check_max_abs": p_abs, "p_check_max_rel": p_rel, "K": int(g.shape[1]),
            "tau": tau, "seconds_unit": seconds_unit, "seconds_fixedcov": seconds_fc,
            "fixedcov": {k: v for k, v in rec.items() if k != "outer_steps"},
            "U_hat_norm_by_zone": np.linalg.norm(fit.U, axis=1).tolist(),
            "fixedcov_minus_U_hat_max": float(np.abs(fc.U - fit.U).max()),
            "laplace_minus_U_hat_max": float(np.abs(U_lap - fit.U).max())}
    return JointUnit(unit=unit, logbase=logbase, g=g, tau=tau, starts=starts, xhh=xhh,
                     hh_labels=labels, hh_truth=hh_truth, hhfun_truth=hhfun_truth, info=info)


def build_joint_synthetic(name: str, Z: int, args) -> JointUnit:
    from pmedm_vb.latent.basis import kernel_features
    from pmedm_vb.latent.joint_numba import zone_probabilities

    parts: dict = {}
    unit = s5p.build_synthetic_unit(name, Z, args, args.seed, kappa_c=args.synthetic_kappa_c,
                                    parts=parts)
    F = kernel_features(unit.z, unit.kernel["centres"], unit.kernel["ell"])
    g = np.ascontiguousarray((F - F.mean(0)) / np.maximum(F.std(0), 1e-12))
    with np.errstate(divide="ignore"):
        logbase = np.ascontiguousarray(np.log(unit.p))
    tau = float(args.synthetic_tau)
    rng = np.random.default_rng([args.seed, Z, STEP5B_TAG, 1])
    K = g.shape[1]
    U_hat = rng.normal(0.0, tau / 2, (Z, K))
    starts = {"U_hat": U_hat, "zero": np.zeros((Z, K)),
              "fixedcov": rng.normal(0.0, tau / 2, (Z, K)),
              "U_hat_laplace": U_hat + rng.normal(0.0, tau / 3, (Z, K))}
    hcols = np.flatnonzero(unit.cls == "hhsize")
    xhh = sp.csr_matrix(unit.G)[:, hcols[:s5p.HHSIZE_MAX]].tocsr()
    labels = [str(x).split(":", 1)[1] for x in unit.names[hcols[:s5p.HHSIZE_MAX]]]
    truth = np.asarray(parts["truth"], float)[:, unit.keep]
    hh_truth = np.asarray(sp.csr_matrix(truth) @ xhh.toarray())
    hhfun_truth = np.asarray(truth @ sp.csr_matrix(unit.G)[:, hcols].toarray())
    P = zone_probabilities(np.zeros((Z, K)), logbase, g)
    info = {"p_check_max_abs": float(np.abs(P - unit.p).max()), "K": K, "tau": tau,
            "synthetic_starts": "made-up stand-ins (module notes)"}
    return JointUnit(unit=unit, logbase=logbase, g=g, tau=tau, starts=starts, xhh=xhh,
                     hh_labels=labels, hh_truth=hh_truth, hhfun_truth=hhfun_truth, info=info)


def moves(args, unit: s5p.PilotUnit):
    from pmedm_vb.latent.sampler_numba import ProposalMix4

    mix = ProposalMix4(*args.mix)
    spec = s5p.parse_pile_moves(args.pile_moves)
    kspec = None
    if mix.kernel > 0 or (s5p.pile_counts(spec, unit.N).max() > 0
                          and args.pile_second == "kernel"):
        kspec = unit.kernel_spec(args.kernel_trunc, args.kernel_weights)
    return mix, kspec, spec


def make_joint(ju: JointUnit, inputs, start_counts, U0, args, *, seed: int,
               adaptation=None, source_slots=None):
    from pmedm_vb.latent.joint_numba import JointSampler
    from pmedm_vb.latent.sampler_numba import NumbaSampler

    mix, kspec, spec = moves(args, ju.unit)
    cs = NumbaSampler(inputs, ju.unit.cov, mix, seed=seed, start_counts=start_counts,
                      threads=args.threads, kernel=kspec,
                      pile_moves=s5p.pile_counts(spec, inputs.N), pile_first=args.pile_first,
                      pile_second=args.pile_second)
    return JointSampler(cs, ju.logbase, ju.g, ju.tau, U0, arm=args.u_arm, seed=seed + 1,
                        hmc_steps=args.hmc_steps, target_accept=args.hmc_target,
                        c_sweeps_per_u=args.c_sweeps_per_u, indep_scale=args.indep_scale,
                        indep_hessian=args.indep_hessian, hess_floor=args.hess_floor,
                        adaptation=adaptation,
                        source_slots=source_slots)


class Recorder:
    """Per sweep: ``U``, the prior's household-size cells, functionals, log
    target, seconds, totals check (module notes)."""

    def __init__(self, T: int, js, G: sp.csr_matrix, xhh: sp.csr_matrix):
        n, Z, K = js.n, js.Z, js.K
        self.G, self.xhh = sp.csr_matrix(G), sp.csr_matrix(xhh)
        J = self.xhh.shape[1]
        self.U = np.empty((T, n, Z, K))
        self.hh = np.empty((T, n, Z, J))
        self.fun = np.empty((T, n, Z, self.G.shape[1]), dtype=np.float32)
        self.lt = np.empty((T, n))
        self.sec_c = np.empty(T)
        self.sec_u = np.empty(T)
        self.err = np.empty(T, dtype=np.int64)
        self.t = 0
        self.seconds = 0.0

    def __call__(self, js, c: float, u: float) -> None:
        t0 = time.perf_counter()
        k = self.t
        n, Z = js.n, js.Z
        self.U[k] = js.U.reshape(n, Z, -1)
        hh = np.asarray((self.xhh.T @ js.p.T).T)                       # (S, J)
        self.hh[k] = (hh * js.cs.Nslot[:, None]).reshape(n, Z, -1)
        self.fun[k] = js.cs.functionals(self.G)
        self.lt[k] = js.log_target()
        self.sec_c[k], self.sec_u[k] = c, u
        self.err[k] = js.cs.totals_error()
        self.t += 1
        self.seconds += time.perf_counter() - t0


def class_tables(rec: Recorder, kept: slice, cls_fun: np.ndarray, n: int,
                 seconds_kept: float) -> tuple[pd.DataFrame, dict]:
    """Per-class mixing (step 5's :func:`step5_pilot.class_table`) for the
    functionals, ``U`` and the prior's household-size cells, plus the
    share of ``R̂`` below 1.05; returns the table and the raw mixing."""
    draws = n * (kept.stop - kept.start)
    mx_f = s5p.mixing(np.moveaxis(rec.fun[kept], 0, 1))
    mx_u = s5p.mixing(np.moveaxis(rec.U[kept], 0, 1))
    mx_h = s5p.mixing(np.moveaxis(rec.hh[kept], 0, 1))
    K, J = rec.U.shape[-1], rec.hh.shape[-1]
    tabs = []
    for mx, cls in ((mx_u, np.array(["U"] * K)), (mx_h, np.array(["hh_prior"] * J)),
                    (mx_f, cls_fun)):
        t_ = s5p.class_table(cls, mx, draws, seconds_kept)
        sh = []
        for c in t_["cls"]:
            sel = (np.broadcast_to(cls[None, :], mx["rhat"].shape) == c) if c != "all" \
                else np.ones(mx["rhat"].shape, bool)
            live = sel & ~mx["constant"]
            sh.append(float(np.mean(mx["rhat"][live] < RHAT_ALL_MAX)) if live.any() else np.nan)
        t_["rhat_share_below_1.05"] = sh
        tabs.append(t_[t_["cls"] != "all"])
    return pd.concat(tabs, ignore_index=True), {"U": mx_u, "hh": mx_h, "fun": mx_f}


def rule_5b(tab: pd.DataFrame, *, seconds_per_sweep: float, slots: int, threads: int,
            chains: int, Z: int, burn_cold: int, burn_warm: int) -> tuple[pd.DataFrame, dict]:
    """§5's mixing rule: :func:`step5_pilot.rule_v3`'s projection and cost
    model with the 60-minute budget (module notes); ``hh_prior`` reported,
    not in the verdict."""
    c_slot = seconds_per_sweep * min(threads, slots) / slots
    s_cold = chains * Z
    t_cold = c_slot * s_cold / min(NODE_THREADS, s_cold)
    s_draw = BUDGET_DRAWS * Z
    t_draw = c_slot * s_draw / min(NODE_THREADS, s_draw)
    left = BUDGET_SECONDS - burn_cold * t_cold
    per_draw = left / t_draw
    kept = per_draw - burn_warm
    live = tab[tab["ess_bulk_per_sweep_median"].notna()].copy()
    k_eff = max(kept, 0.0)
    live["proj_bulk"] = BUDGET_DRAWS * k_eff * live["ess_bulk_per_sweep_median"]
    live["proj_tail"] = BUDGET_DRAWS * k_eff * live["ess_tail_per_sweep_median"]
    live["rhat_ok"] = ((live["rhat_share_below"] >= RHAT_SHARE_MIN)
                       & (live["rhat_max"] < RHAT_ALL_MAX))
    live["ess_ok"] = (live["proj_bulk"] >= ESS_UNIT_MIN) & (live["proj_tail"] >= ESS_UNIT_MIN)
    live["in_rule"] = live["cls"] != "hh_prior"
    judged = live[live["in_rule"]]
    ok = bool(len(judged) and kept > 0 and judged["ess_ok"].all() and judged["rhat_ok"].all())
    cost = {"seconds_per_sweep_measured": seconds_per_sweep, "slots_measured": slots,
            "threads_measured": threads, "thread_seconds_per_slot_sweep": c_slot,
            "seconds_per_sweep_cold": t_cold, "slots_cold": s_cold,
            "seconds_per_sweep_draws": t_draw, "slots_draws": s_draw,
            "burn_cold": burn_cold, "seconds_burn_cold": burn_cold * t_cold,
            "burn_warm": burn_warm, "sweeps_per_draw": per_draw, "kept_per_draw": kept,
            "budget_seconds": BUDGET_SECONDS, "draws": BUDGET_DRAWS,
            "node_threads": NODE_THREADS, "pass": ok}
    cols = ["cls", "n", "ess_bulk_per_sweep_median", "ess_tail_per_sweep_median", "proj_bulk",
            "proj_tail", "rhat_share_below", "rhat_max", "ess_ok", "rhat_ok", "in_rule"]
    return live[cols].reset_index(drop=True), cost


def diagnosis_verdict(ratio: float) -> str:
    if not np.isfinite(ratio):
        return "undetermined"
    if abs(ratio - 1.0) <= DIAG_WITHIN:
        return ("7+ within 2% of the truth: the lean is an artifact of the Gaussian collapse; "
                "go to the regional run")
    if ratio <= 1.0 - DIAG_SHORT:
        return ("7+ still 5% or more short: the lean is the model's; review the model (basis, "
                "kappa), do not run phase 3")
    return "between (neither within 2% nor 5% or more short): report and decide at review"


def u_against(Ubar: np.ndarray, sd: np.ndarray, ref: np.ndarray) -> dict:
    d = np.abs(Ubar - ref) / np.where(sd > 0, sd, np.nan)
    nref = np.linalg.norm(ref, axis=1)
    rn = np.where(nref > 0, np.linalg.norm(Ubar - ref, axis=1) / np.where(nref > 0, nref, 1.0),
                  np.nan)
    corr = float(np.corrcoef(Ubar.ravel(), ref.ravel())[0, 1]) if np.std(ref) > 0 else np.nan
    return {"median_abs_diff_in_sd": float(np.nanmedian(d)), "max_abs_diff_in_sd": float(np.nanmax(d)),
            "share_beyond_2sd": float(np.nanmean(d > 2)),
            "rel_norm_diff_by_zone": [float(x) for x in rn], "corr": corr}


def pilot_region(ju: JointUnit, args, out: Path, seed_base: list) -> dict:
    from pmedm_vb.progress import logger, save_npz, write_text

    out.mkdir(parents=True, exist_ok=True)
    unit = ju.unit
    n, Z, K = args.chains, unit.Z, ju.K
    rng = np.random.default_rng(seed_base)
    C0 = s5p.dispersed_starts(unit, n, rng)
    names = [U_START_NAMES[k % len(U_START_NAMES)] for k in range(n)]
    U0 = np.stack([ju.starts[nm] for nm in names])
    inputs = unit.inputs(n)
    t0 = time.perf_counter()
    js = make_joint(ju, inputs, C0, U0, args, seed=int(rng.integers(2 ** 31)))
    seconds_setup = time.perf_counter() - t0
    T = args.burn + args.sweeps
    rec = Recorder(T, js, unit.G, ju.xhh)
    t1 = time.perf_counter()
    js.warmup(args.burn, record=rec)
    warm_u = js.stats_summary()
    warm_c = js.cs.acceptance()
    js.reset_stats()
    js.cs.stats[:] = 0
    js.cs.pstats[:] = 0
    js.run(args.sweeps, record=rec)
    wall = time.perf_counter() - t1
    kept = slice(args.burn, T)
    kept_u = js.stats_summary()
    secs = rec.sec_c + rec.sec_u
    seconds_kept = float(secs[kept].sum())
    tab, mx = class_tables(rec, kept, unit.cls, n, seconds_kept)
    lt_mix = s5p.mixing(rec.lt[kept].T[:, :, None])
    bi = s5p.burn_in(rec.lt)

    # -- U against U-hat, the fixed-covariance fit and 0 ------------------------
    Uk = rec.U[kept].reshape(-1, Z, K)
    Ubar, Usd = Uk.mean(0), Uk.std(0, ddof=1)
    u_cmp = {nm: u_against(Ubar, Usd, ju.starts[nm]) for nm in ("U_hat", "fixedcov", "zero")}
    u_cmp["U_hat_vs_fixedcov_in_post_sd"] = float(np.nanmedian(
        np.abs(ju.starts["U_hat"] - ju.starts["fixedcov"]) / Usd))
    Zi, Ki = np.meshgrid(np.arange(Z), np.arange(K), indexing="ij")
    write_text(out / "u_mixing.csv", pd.DataFrame({
        "zone": Zi.ravel(), "k": Ki.ravel(), "mean": Ubar.ravel(), "sd": Usd.ravel(),
        "rhat": mx["U"]["rhat"].ravel(), "ess_bulk": mx["U"]["ess_bulk"].ravel(),
        "ess_tail": mx["U"]["ess_tail"].ravel(), "U_hat": ju.starts["U_hat"].ravel(),
        "fixedcov": ju.starts["fixedcov"].ravel()}).to_csv(index=False))
    Zf, Ff = np.meshgrid(np.arange(Z), np.arange(unit.G.shape[1]), indexing="ij")
    write_text(out / "functionals.csv", pd.DataFrame({
        "zone": Zf.ravel(), "cls": unit.cls[Ff.ravel()], "functional": unit.names[Ff.ravel()],
        "mean": mx["fun"]["mean"].ravel(), "var": mx["fun"]["var"].ravel(),
        "rhat": mx["fun"]["rhat"].ravel(), "ess_bulk": mx["fun"]["ess_bulk"].ravel(),
        "ess_tail": mx["fun"]["ess_tail"].ravel(), "constant": mx["fun"]["constant"].ravel(),
        "stage2_mean": unit.stage2_mean.ravel(), "stage2_var": unit.stage2_var.ravel()}
    ).to_csv(index=False))

    # -- household sizes ----------------------------------------------------------
    J = ju.xhh.shape[1]
    j7 = seven_plus(ju.hh_labels)
    Nz = unit.N.astype(float)
    from pmedm_vb.latent.joint_numba import zone_probabilities

    def prior_at(U):
        return Nz[:, None] * np.asarray((ju.xhh.T @ zone_probabilities(U, ju.logbase, ju.g).T).T)

    hk = rec.hh[kept].reshape(-1, Z, J)
    tot_draws = hk.sum(1)                                              # (draws, J) zone sums
    truth = ju.hh_truth.sum(0)
    prior_rows = {"posterior_of_U": hk.mean(0).sum(0)}
    for nm in ("U_hat", "zero", "fixedcov"):
        prior_rows[nm] = prior_at(ju.starts[nm]).sum(0)
    hh_tab = pd.DataFrame({nm: v / truth for nm, v in prior_rows.items()},
                          index=ju.hh_labels).T
    hh_tab["sd_post_7plus_ratio"] = np.nan
    hh_tab.loc["posterior_of_U", "sd_post_7plus_ratio"] = float(tot_draws[:, j7].std() / truth[j7])
    hcols = np.flatnonzero(unit.cls == "hhsize")
    fk = rec.fun[kept][:, :, :, hcols].astype(float).reshape(-1, Z, hcols.size).sum(1)
    tf = ju.hhfun_truth.sum(0)
    post_tab = pd.DataFrame({"truth": tf, "posterior_mean": fk.mean(0), "posterior_sd": fk.std(0),
                             "ratio": fk.mean(0) / np.where(tf > 0, tf, np.nan),
                             "z_truth": (tf - fk.mean(0)) / np.where(fk.std(0) > 0, fk.std(0),
                                                                    np.nan)},
                            index=[str(x) for x in unit.names[hcols]])
    ratio7 = float(prior_rows["posterior_of_U"][j7] / truth[j7])
    # plan version 2: the diagnosis judges the posterior's 7+ households (the hhsize
    # functional of C), the prior's ratio is reported beside it
    # matched by prefix: the synthetic units' names are cut by numpy's fixed string width
    i7 = [nm for nm in post_tab.index if nm.startswith("hhsize:7p")]
    if len(i7) != 1:
        raise RuntimeError(f"no single 7+ households functional among {list(post_tab.index)}")
    p7 = post_tab.loc[i7[0]]
    post7 = float(p7["posterior_mean"] / p7["truth"])
    diag = {"posterior_7plus_sum": float(p7["posterior_mean"]),
            "posterior_truth_7plus_sum": float(p7["truth"]), "ratio_posterior": post7,
            "verdict_region_posterior": diagnosis_verdict(post7),
            "prior_7plus_posterior_mean_sum": float(prior_rows["posterior_of_U"][j7]),
            "prior_7plus_U_hat_sum": float(prior_rows["U_hat"][j7]),
            "prior_7plus_zero_sum": float(prior_rows["zero"][j7]),
            "prior_7plus_fixedcov_sum": float(prior_rows["fixedcov"][j7]),
            "truth_7plus_sum": float(truth[j7]), "ratio": ratio7,
            "verdict_region": diagnosis_verdict(ratio7), "label_7plus": ju.hh_labels[j7]}

    lines = [f"step 5b pilot: {unit.name} ({unit.info.get('simulation')}), U arm {args.u_arm}",
             "unit: " + json.dumps({k: v for k, v in {**unit.info, **ju.info}.items()
                                    if not isinstance(v, (list, dict))}, default=float),
             f"zone totals N_b = {unit.N.tolist()}; atoms on the support {unit.T0.shape[0]}; "
             f"K = {K} (U has {Z * K} coordinates); tau {ju.tau:.4g}; kappa {unit.kappa:.1f}; "
             f"p at U-hat vs the engine's: max abs {ju.info.get('p_check_max_abs', np.nan):.2e}"
             + (f", max rel {ju.info['p_check_max_rel']:.2e}" if "p_check_max_rel" in ju.info else ""),
             f"chains {n}: U starts {names}, C starts {s5p.start_names(n)}; {args.burn} adapting + "
             f"{args.sweeps} kept joint sweeps, {args.c_sweeps_per_u} C sweep(s) per U update; "
             f"C moves: mix {[round(float(w), 3) for w in js.cs.w]}, pile moves {args.pile_moves} "
             f"({args.pile_first}/{args.pile_second}); set-up of the samplers {seconds_setup:.1f} s",
             "",
             f"== timing: seconds per joint sweep (median): C {np.median(rec.sec_c[kept]):.3f}, "
             f"U {np.median(rec.sec_u[kept]):.3f} (of which the alpha refresh "
             f"{js.seconds['refresh'] / max(js.sweep, 1):.3f} on average), total "
             f"{np.median(secs[kept]):.3f}; warm-up median "
             f"{np.median(secs[:args.burn]) if args.burn else float('nan'):.3f}; "
             f"wall {wall:.0f} s (recording {rec.seconds:.0f} s); threads {js.cs._set_threads()}",
             f"== U updates ({args.u_arm}): warm-up {json.dumps(warm_u, default=float)}",
             f"   kept: {json.dumps(kept_u, default=float)}",
             f"== C moves (kept): {s5p.acceptance_text(js.cs.acceptance())}; "
             f"{s5p.pile_text(js.cs.pile_stats())}",
             f"   zone totals check: max |sum C_b - N_b| = {int(rec.err.max())} (0 = holds)",
             f"== joint log target: R-hat {lt_mix['rhat'][0]:.4f}, bulk ESS "
             f"{lt_mix['ess_bulk'][0]:.0f} ({lt_mix['ess_bulk'][0] / (n * args.sweeps):.4f} per "
             f"sweep); burn-in: first crossings {bi['first_crossing']}; R-hat from sweep t: "
             + ", ".join(f"{t}: {r:.3f}" for t, r in bi["rhat_from"].items())
             + f"; suggested burn-in {bi['suggested_burn']} (used {args.burn})",
             "== mixing by class (ESS per sweep = ESS / (chains x kept sweeps); U = every u_bk; "
             "hh_prior = the prior's household-size cells N_b sum_i p_bi x_ij):",
             s5p._indent(tab.to_string(index=False, float_format=lambda v: f"{v:.4g}"))]

    # -- warm-started chains (re-burn) ------------------------------------------------
    draws_summary = None
    rb_max = 0
    if unit.draws:
        D = len(unit.draws)
        Nd = np.stack([d["N"] for d in unit.draws])
        rd = np.stack([d["r_hat"] for d in unit.draws])
        from pmedm_vb.latent.sampler import SamplerInputs

        dinp = SamplerInputs(unit.T0, unit.Y, Nd, unit.p, rd, unit.kappa)
        pseudo = s5p.PilotUnit(name=unit.name, T0=unit.T0, Y=unit.Y, N=unit.N, p=unit.p,
                               r_hat=unit.r_hat, kappa=unit.kappa, cov=unit.cov, G=unit.G,
                               cls=unit.cls, names=unit.names, stage2_mean=unit.stage2_mean,
                               stage2_var=unit.stage2_var,
                               draws=[{"N": d["N"], "p": unit.p, "r_hat": d["r_hat"]}
                                      for d in unit.draws])
        final_counts = js.cs.counts_numpy()
        dstart, winfo = s5p.warm_starts(final_counts, pseudo,
                                        np.random.default_rng([*seed_base, 3]))
        src = np.arange(D) % n
        Ud = js.U_numpy()[src]
        slots = (src[:, None] * Z + np.arange(Z)[None, :]).ravel()
        jd = make_joint(ju, dinp, dstart, Ud, args, seed=int(rng.integers(2 ** 31)),
                        adaptation=js.adaptation_state(), source_slots=slots)
        rd_rec = Recorder(args.draw_sweeps, jd, unit.G, ju.xhh)
        t2 = time.perf_counter()
        jd.run(args.draw_sweeps, record=rd_rec)
        wall_d = time.perf_counter() - t2
        rb = s5p.reburn(rd_rec.lt)
        hh7 = rd_rec.hh[:, :, :, j7].sum(2)                              # (T, D)
        rb_hh = s5p.reburn(hh7)
        rb_max = max(rb["max"], rb_hh["max"])
        draws_summary = {"draws": D, "sweeps": args.draw_sweeps, "totals": Nd.tolist(),
                         "warm": winfo, "reburn_log_target": rb, "reburn_hh7_prior": rb_hh,
                         "u_stats": jd.stats_summary(), "wall": wall_d,
                         "seconds_per_sweep": float(np.median(rd_rec.sec_c + rd_rec.sec_u)),
                         "totals_error_max": int(rd_rec.err.max())}
        save_npz(out / "draws_traces.npz", U=rd_rec.U, hh_prior=rd_rec.hh,
                 functionals=rd_rec.fun, log_target=rd_rec.lt, seconds_c=rd_rec.sec_c,
                 seconds_u=rd_rec.sec_u, N=Nd)
        lines += ["", f"== warm-started chains: {D} totals draws, each from joint chain d mod "
                  f"{n}'s final state (totals adjusted; U and the adaptation carried over), "
                  f"{args.draw_sweeps} sweeps; totals {Nd.tolist()}",
                  f"   units added {winfo['added']}, removed {winfo['removed']}",
                  f"   re-burn (first crossing of each chain's own second-half median): log target "
                  f"{rb['first_crossing']} (start {[round(z_, 1) for z_ in rb['start_z']]} sd); "
                  f"prior 7+ households {rb_hh['first_crossing']} (start "
                  f"{[round(z_, 1) for z_ in rb_hh['start_z']]} sd); largest {rb_max}",
                  f"   U: {json.dumps(draws_summary['u_stats'], default=float)}; totals check "
                  f"{draws_summary['totals_error_max']}"]

    # -- the mixing rule (§5) ------------------------------------------------------------
    burn_cold = bi["suggested_burn"]
    cold_note = "the chains' suggested burn-in (joint log target)"
    if burn_cold is None:
        burn_cold, cold_note = args.burn, "no suggested burn-in: the burn-in used (fallback)"
    burn_warm = rb_max if draws_summary else int(burn_cold)
    rule_tab, rule = rule_5b(tab, seconds_per_sweep=float(np.median(secs[kept])), slots=n * Z,
                             threads=int(js.cs._set_threads()), chains=n, Z=Z,
                             burn_cold=int(burn_cold), burn_warm=int(burn_warm))
    rule["burn_cold_source"] = cold_note
    lines += ["", f"== mixing rule (plan §5): {BUDGET_DRAWS} totals draws per unit, "
              f"{BUDGET_SECONDS:.0f} s on one {NODE_THREADS}-core node; step 5's cost model: "
              f"c = {rule['thread_seconds_per_slot_sweep']:.4g} thread-s per slot-sweep "
              f"(t = {rule['seconds_per_sweep_measured']:.4g} s with {rule['slots_measured']} "
              f"slots on {rule['threads_measured']} threads)",
              f"   cold burn-in {rule['burn_cold']} ({cold_note}): {rule['seconds_burn_cold']:.0f} s; "
              f"draw chains {rule['seconds_per_sweep_draws']:.4g} s per sweep, "
              f"{rule['sweeps_per_draw']:.0f} sweeps each, re-burn {rule['burn_warm']}, kept "
              f"{rule['kept_per_draw']:.0f}",
              s5p._indent(rule_tab.to_string(index=False, float_format=lambda v: f"{v:.4g}")),
              f"   DECISION (plan §5): projected bulk and tail >= {ESS_UNIT_MIN:g} for the median "
              f"u_bk and every class's median functional, R-hat < {RHAT_MAX} for >= "
              f"{RHAT_SHARE_MIN:.0%} and < {RHAT_ALL_MAX} for all: "
              + ("PASS" if rule["pass"] else "FAIL")]

    lines += ["", "== U: posterior mean against U-hat, the fixed-covariance fit and 0 (|diff| in "
              "posterior sd; relative norm of the difference by zone; correlation)"]
    for nm in ("U_hat", "fixedcov", "zero"):
        v = u_cmp[nm]
        lines.append(f"   vs {nm:9s}: median {v['median_abs_diff_in_sd']:.2f} sd, max "
                     f"{v['max_abs_diff_in_sd']:.2f}, beyond 2 sd {v['share_beyond_2sd']:.3f}; "
                     f"rel norm {[round(x, 3) for x in v['rel_norm_diff_by_zone']]}; corr "
                     f"{v['corr']:.3f}")
    lines.append(f"   U-hat vs the fixed-covariance fit: median "
                 f"{u_cmp['U_hat_vs_fixedcov_in_post_sd']:.2f} "
                 "posterior sd")
    lines += ["", "== household sizes, summed over zones, over the truth: the prior "
              "(N_b sum_i p_bi x_ij) under the joint posterior of U, at U-hat, at 0, at the "
              "fixed-covariance fit",
              s5p._indent(hh_tab.to_string(float_format=lambda v: f"{v:.4f}")),
              "   the posterior (the hhsize functionals of C):",
              s5p._indent(post_tab.to_string(float_format=lambda v: f"{v:.4g}")),
              f"== diagnosis (this region alone; plan version 2): posterior 7+ households "
              f"(hhsize:7plus) over the truth {post7:.4f}: {diag['verdict_region_posterior']}; "
              f"for reference, the prior's 7+ ({ju.hh_labels[j7]}) under the joint posterior "
              f"of U {ratio7:.4f}"]

    summary = {
        "region": unit.name, "u_arm": args.u_arm, "info": {**unit.info, **ju.info},
        "chains": n, "sweeps": args.sweeps, "burn": args.burn, "u_starts": names,
        "c_sweeps_per_u": args.c_sweeps_per_u, "hmc_steps": args.hmc_steps,
        "hmc_target": args.hmc_target, "indep_scale": args.indep_scale,
        "indep_hessian": args.indep_hessian,
        "mix": [float(w) for w in js.cs.w], "pile_moves": args.pile_moves,
        "pile_first": args.pile_first,
        "pile_second": args.pile_second,
        "seconds_per_sweep": {"c": float(np.median(rec.sec_c[kept])),
                              "u": float(np.median(rec.sec_u[kept])),
                              "total": float(np.median(secs[kept]))},
        "seconds_setup": seconds_setup, "wall": wall,
        "u_stats_warmup": warm_u, "u_stats_kept": kept_u, "c_acceptance_warmup": warm_c,
        "c_acceptance": js.cs.acceptance(), "piles": js.cs.pile_stats(),
        "totals_error_max": int(rec.err.max()),
        "log_target": {"rhat": float(lt_mix["rhat"][0]), "ess_bulk": float(lt_mix["ess_bulk"][0])},
        "burn_in": bi, "mixing": tab.to_dict(orient="records"), "rule": rule,
        "rule_table": rule_tab.to_dict(orient="records"), "rule_pass": rule["pass"],
        "u_compare": u_cmp, "hh_prior_over_truth": hh_tab.reset_index().to_dict(orient="records"),
        "hh_posterior": post_tab.reset_index().to_dict(orient="records"), "diagnosis": diag,
        "draws": draws_summary}
    save_npz(out / "traces.npz", U=rec.U, hh_prior=rec.hh, functionals=rec.fun, log_target=rec.lt,
             seconds_c=rec.sec_c, seconds_u=rec.sec_u, totals_error=rec.err, cls=unit.cls,
             names=unit.names, hh_labels=np.array(ju.hh_labels), N=unit.N, burn=args.burn,
             u_starts=np.array(names), **{f"start_{k}": v for k, v in ju.starts.items()})
    text = "\n".join(lines) + "\n"
    write_text(out / "summary.txt", text)
    write_text(out / "pilot.json", json.dumps(summary, indent=1, default=s5p._json_default))
    print(text, flush=True)
    logger.info("step 5b pilot %s (%s): mixing rule %s; 7+ prior/truth %.4f", unit.name,
                args.u_arm, "PASS" if rule["pass"] else "FAIL", ratio7)
    return summary


def pooled_diagnosis(out: Path, regions: list) -> dict | None:
    """§5's diagnosis pooled over the regions with a ``pilot.json``."""
    from pmedm_vb.progress import write_text

    # plan version 2: the posterior's 7+ households (the hhsize functional of C), read from
    # each pilot.json's hh_posterior table (present in pilot.json files of either version);
    # the prior's ratio (version 1's criterion) pooled beside it
    num = den = pnum = pden = 0.0
    used, per, per_prior = [], {}, {}
    for r in regions:
        path = out / r / "pilot.json"
        if not path.exists():
            continue
        js_ = json.loads(path.read_text())
        rows = [row for row in js_["hh_posterior"] if str(row.get("index")).startswith("hhsize:7p")]
        if len(rows) != 1:
            raise RuntimeError(f"{path}: no single 7+ households row in hh_posterior")
        row = rows[0]
        num += float(row["posterior_mean"])
        den += float(row["truth"])
        d = js_["diagnosis"]
        pnum += d["prior_7plus_posterior_mean_sum"]
        pden += d["truth_7plus_sum"]
        used.append(r)
        per[r] = float(row["posterior_mean"]) / float(row["truth"])
        per_prior[r] = d["ratio"]
    if not used:
        return None
    ratio = num / den if den > 0 else float("nan")
    pratio = pnum / pden if pden > 0 else float("nan")
    res = {"criterion": "posterior 7+ households over the truth (plan version 2)",
           "regions": used, "ratio_by_region": per, "posterior_7plus_sum": num,
           "truth_7plus_sum": den, "ratio_pooled": ratio, "verdict": diagnosis_verdict(ratio),
           "prior_ratio_by_region": per_prior, "prior_ratio_pooled": pratio,
           "complete": len(used) == len(regions)}
    write_text(out / "diagnosis.json", json.dumps(res, indent=1))
    print(f"DIAGNOSIS (plan §5, version 2), pooled over {used}"
          f"{'' if res['complete'] else ' (incomplete)'}: posterior 7+ households over the truth "
          f"{ratio:.4f}: {res['verdict']} (the prior's 7+ under the joint posterior of U: "
          f"{pratio:.4f})",
          flush=True)
    return res


# ==========================================================================
# Main
# ==========================================================================


def parse_args(argv=None):
    import step4d_free_shares as s4d

    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    s4d.common_arguments(parser)
    parser.set_defaults(region=list(s5p.DEFAULT_REGIONS))
    parser.add_argument("--gate", action="store_true", help="phase 1: the exactness gate")
    parser.add_argument("--gate-chains", type=int, default=256)
    parser.add_argument("--gate-warmup", type=int, default=300)
    parser.add_argument("--gate-sweeps", type=int, default=4000)
    parser.add_argument("--gate-bins", type=int, default=40)
    parser.add_argument("--gate-only", nargs="+", default=None,
                        help="run only the gate rows whose name contains one of these")
    parser.add_argument("--gate-seed", type=int, default=0, help="offset of the gate rows' seeds")
    parser.add_argument("--gate-splits", type=int, default=16,
                        help="random half-splits of the chains averaged for the noise reference")
    parser.add_argument("--replicate", type=int, default=0)
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--sweeps", type=int, default=5000, help="kept joint sweeps")
    parser.add_argument("--burn", type=int, default=1000, help="adapting joint sweeps (traced)")
    parser.add_argument("--u-arm", default="hmc", choices=("hmc", "indep"))
    parser.add_argument("--c-sweeps-per-u", type=int, default=1)
    parser.add_argument("--hmc-steps", type=int, default=6)
    parser.add_argument("--hmc-target", type=float, default=0.8)
    parser.add_argument("--indep-scale", type=float, default=1.0)
    parser.add_argument("--indep-hessian", default="mode", choices=("mode", "frozen"),
                        help="independence arm: the Laplace precision at each mode (the plan's) "
                             "or frozen at the warm-up's end (a cheaper option)")
    parser.add_argument("--hess-floor", type=float, default=1.0,
                        help="eigenvalue floor of the negative Hessian, in units of 1/tau^2")
    parser.add_argument("--mix", type=lambda x: [float(v) for v in x.split(",")],
                        default=[0.3, 0.2, 0.2, 0.3])
    parser.add_argument("--kernel-basis", default="kern30", choices=("kern30", "kern100"))
    parser.add_argument("--kernel-trunc", type=float, default=0.0)
    parser.add_argument("--kernel-weights", default="p", choices=("p", "r_hat"))
    parser.add_argument("--pile-moves", default="1N")
    parser.add_argument("--pile-first", default="occupied", choices=("r_hat", "occupied"))
    parser.add_argument("--pile-second", default="r_hat", choices=("kernel", "r_hat"))
    parser.add_argument("--max-per-class", type=int, default=100)
    parser.add_argument("--param-draws", type=int, default=4,
                        help="warm-started chains (totals draws) for the re-burn")
    parser.add_argument("--draw-rhat", default="refit", choices=("refit", "map"))
    parser.add_argument("--draw-sweeps", type=int, default=1000)
    parser.add_argument("--synthetic", action="store_true",
                        help="made-up units, no project data (a dry run)")
    parser.add_argument("--synthetic-atoms", type=int, default=3000)
    parser.add_argument("--synthetic-N", type=int, default=6000)
    parser.add_argument("--synthetic-kappa-c", type=float, default=0.25)
    parser.add_argument("--synthetic-tau", type=float, default=0.5)
    if "--synthetic" in argv or "--gate" in argv:
        for action in parser._actions:
            if action.required and action.dest != "out":
                action.required = False
    args = parser.parse_args(argv)
    if len(args.mix) == 3:
        args.mix = [*args.mix, 0.0]
    if len(args.mix) != 4:
        parser.error("--mix takes four weights a,b,c,e (or three, with e = 0)")
    try:
        s5p.parse_pile_moves(args.pile_moves)
    except ValueError as err:
        parser.error(f"--pile-moves: {err}")
    if args.pile_first == "r_hat" and args.pile_second != "kernel":
        parser.error("--pile-second r_hat needs --pile-first occupied")
    if args.c_sweeps_per_u < 1 or args.chains < 2 or args.sweeps < 8:
        parser.error("--c-sweeps-per-u >= 1, --chains >= 2 and --sweeps >= 8 are needed")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    import numba

    from pmedm_vb.progress import logger, record_run

    if args.threads:
        numba.set_num_threads(min(args.threads, numba.config.NUMBA_NUM_THREADS))
    args.threads = numba.get_num_threads()
    logger.info("numba %s, %d threads (NUMBA_NUM_THREADS %d)", numba.__version__,
                numba.get_num_threads(), numba.config.NUMBA_NUM_THREADS)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.gate:
        record_run(args.out, args)
        run_gate(args)
        return
    if args.synthetic:
        if args.seed is None:
            args.seed = 0
        record_run(args.out, args)
        names = [(f"synthetic_z{Z}", Z) for Z in (4, 6)]
        for name, Z in names:
            if (args.out / name / "pilot.json").exists():
                logger.info("%s: done", name)
                continue
            ju = build_joint_synthetic(name, Z, args)
            pilot_region(ju, args, args.out / name, [args.seed, STEP5B_TAG, Z])
        pooled_diagnosis(args.out, [nm for nm, _ in names])
        return
    import step4c_joint as s4c
    import step4d_free_shares as s4d

    regions_all = list(dict.fromkeys([*s5p.DEFAULT_REGIONS, *args.region]))
    pending = [r for r in args.region if not (args.out / r / "pilot.json").exists()]
    for r in set(args.region) - set(pending):
        logger.info("%s: done", r)
    if pending:
        args.region = pending
        _regions, chosen, choice = s4d.setup(args, {
            "step": "5b pilot", "tag": STEP5B_TAG, "replicate": args.replicate,
            "sweeps": args.sweeps, "burn": args.burn, "chains": args.chains,
            "u_arm": args.u_arm, "c_sweeps_per_u": args.c_sweeps_per_u,
            "hmc_steps": args.hmc_steps, "hmc_target": args.hmc_target,
            "indep_scale": args.indep_scale, "indep_hessian": args.indep_hessian,
            "hess_floor": args.hess_floor, "mix": args.mix,
            "kernel_basis": args.kernel_basis, "pile_moves": args.pile_moves,
            "pile_first": args.pile_first, "pile_second": args.pile_second,
            "max_per_class": args.max_per_class, "param_draws": args.param_draws,
            "draw_sweeps": args.draw_sweeps})
        s4c._SHARED["choice"] = choice
        s5p.prepare_version2(s4c._SHARED, args)
        for rid in chosen:
            ju = build_joint_real(rid, args)
            pilot_region(ju, args, args.out / rid,
                         [args.seed, s4c.SIM_INDEX["S"], sum(map(ord, rid)), args.replicate,
                          STEP5B_TAG])
    pooled_diagnosis(args.out, regions_all)


if __name__ == "__main__":
    main()
