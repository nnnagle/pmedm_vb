"""Step 5b, phase 3: the regional run of the joint MCMC of the deviations
``U`` and the realized populations ``C`` given the zone totals
(``PLAN_latent_step5b.md`` version 3, §2–§4 item 3, §5's calibration rule,
§8's settings for phase 3; :mod:`pmedm_vb.latent.joint_numba`), beside step
5's arm C3 (``step5_regional.py``) on the same units.

    R=/lustre/isaac24/proj/UTK0533/pmedm_vb_runs
    PYTHONPATH=src python experiments/latent/step5b_regional.py \\
        --config experiments/embed/stage1_v2.json --regions experiments/latent/regions_tn.json \\
        --run $R/embed/stage1_v2/d16_g0.5_r0.01 --step1 $R/latent/step1_sigma \\
        --step3 $R/latent/step3 --step3b $R/latent/step3b --step4 $R/latent/step4 \\
        --step4c $R/latent/step4c --out $R/latent/step5b --threads 16 --replicates 1 \\
        [--region <id> ...]
    python experiments/latent/collect_step5.py --root $R/latent/step5b --compare-c3 \\
        $R/latent/step5 --step4e $R/latent/step4e --step4d $R/latent/step4d --step4c $R/latent/step4c
    python experiments/latent/diagnose_step5.py --root $R/latent/step5b --replicates 0
    # the dry run, no project data needed:
    PYTHONPATH=src python experiments/latent/step5b_regional.py --synthetic --out /tmp/s5b3 \\
        --threads 4 --param-draws 10 --cold-burn 100 --cold-sweeps 100 --reburn 20 --thin 5

**Units:** every ``(region, replicate)`` of simulation S at step 4c's chosen
``(τ, c)`` (:func:`step4d_free_shares.units_at_s_pairs`; ``--region``
narrows the regions, ``--replicates`` (default 1: replicate 0, the plan's
13 units) the replicates), one at a time in one process on ``--threads``
(16) numba threads. Output ``<out>/C3/<region>/r<k>/``, the layout of step
5's regional run, so that ``collect_step5.py`` and ``diagnose_step5.py`` read
it unchanged (the arm directory is named ``C3`` for that reason only; the
arm is the joint chain, ``settings.arm`` = ``"joint HMC"`` in ``done.json``).
A unit with ``done.json`` is skipped, so a timed-out job can be resubmitted
unchanged.

**The unit** as the pilot's (:func:`step5_pilot.build_real_unit`, then
what ``step5b_joint.build_joint_real`` adds: the engine's zone log bases and
basis ``g`` on the sampler's atoms, ``p`` at ``Û`` checked against the
engine's, the fixed-covariance fit, the household-size cells and truths),
for replicate ``k``, with ``--param-draws`` (50) parameter draws seeded as
step 5's (``(seed, S, region, replicate, 2, τ multiple, κ, tag)``) with the
tag :data:`STEP5B3_TAG`. Of each draw only the **totals** are used (the
module's draw, rounded to integers summing to ``N_A``, as step 5): ``U`` is
not drawn from its Laplace approximation here, it is sampled by the joint
chain (``build_real_unit`` still draws the Laplace ``U`` first, so that the
totals come from the same stream position as step 5's; they are discarded,
and no ``r̂`` is refitted at them). The draws' ``r̂`` (a proposal table only,
§3(a)): ``--draw-rhat map`` (default) the realized MAP's ``r̂`` at ``Û`` and
the rounded mean totals, ``refit`` refitted at ``Û`` and the draw's totals
(on the support's atoms; 50 conditional PMEDM solves). The proposal tables
(kernel weights ``p``, ``r̂``) are at ``Û`` throughout.

**Point scores** of the realized MAP at ``Û`` and the prior ``q`` at the
rounded shares, exactly as step 5's (:func:`step4d_free_shares.write_scores`:
``scores.csv``, ``rare.csv``, ``misfit.csv``, ``transfer.csv``; ``fits.csv``,
``starts.csv``).

**Cold phase:** ``--chains`` (4) joint chains at the rounded module-mean
totals, the pilot's starts (``U``: ``Û``, 0, the fixed-covariance fit, ``Û``
plus a draw of its Laplace approximation; ``C``: step 5's dispersed starts),
the HMC arm (``--hmc-steps`` 6, ``--hmc-target`` 0.8), ``--cold-burn``
(1,500) adapting sweeps then ``--cold-sweeps`` (1,000) kept, every sweep
recorded (``step5b_joint.Recorder``: ``U``, the prior's household-size
cells, the traced functionals, the log target, seconds). Written:
``mixing.csv`` (per class, as the pilot's table: ``U`` (every ``u_bk``),
``hh_prior`` (the prior's household-size cells ``N_b Σ_i p_bi x_ij``) and
the functional classes with ``all``), ``map_functionals.csv.gz`` (per zone
and traced functional, step 5's columns: the cold chains' kept sweeps'
mean, variance, ``R̂``, ESS, ESS per sweep, and stage 2's moments at ``Û``
as the reference), ``agreement.csv`` (:func:`step5_pilot.agreement`
against stage 2 at ``Û``: *not like-for-like*, since the joint chains also
vary ``U``; ``done.json`` records it), ``u_mixing.csv`` (per ``u_bk``),
``map_log_target.csv``; the log target's ``R̂`` and the burn-in diagnostic
(:func:`step5_pilot.burn_in`) as the pilot. ``done.json``'s ``mixing`` holds
the functional classes and ``U`` (``hh_prior`` apart, reported, as the
pilot's rule), so ``collect_step5.py``'s per-unit ``R̂`` rule covers ``U``.

**Draw chains:** one joint chain per totals draw, warm-started from cold
chain ``d mod chains``'s final state (``C``'s totals adjusted by
:func:`step5_regional.warm_start`, generator ``(…, 3, d)``; ``U`` and the
HMC adaptation (step size, metric) carried over from that chain, frozen),
``--reburn`` (150) sweeps, then ``--draws-per-chain`` (4) stored states
``--thin`` (20) sweeps apart (after sweeps ``reburn + thin, …, reburn + 4
thin``): 200 states per unit. *Batches and streams:* ``--draw-batch`` (25)
chains per sampler (memory), and after construction every draw's streams
are replaced by ones that depend on ``(seed, unit, d)`` only: the C
sampler's (``stream_states(s_d, Z)``, spawn key 1) and the ``U`` updates'
(``u_stream_states(s_d, Z)``, spawn key 2), ``s_d`` =
:func:`step5_regional.draw_seed` with this unit's seed base. Slots are
independent in the block backend and in the ``U`` kernel, so every output is
the same for any ``--draw-batch`` (checked by the dry run). Recorded at
every sweep: the log target, the totals check, the traced functionals and
the prior's household-size cells; the re-burn diagnostic
(:func:`step5_pilot.reburn`) on the log target and on the prior's 7+
households (summed over zones), per chain; the draws' one-chain ESS per
sweep after the re-burn.

**Posterior:** each stored state's functionals over *all* F (``G'C_b``, the
``hhsize`` class appended), ``(200, Z, F)``, written by
:func:`step4d_free_shares.write_posterior` (``posterior.csv.gz``, scored as
steps 4c–5). Checked per stored state: zone totals equal to the draw's
``N_b`` exactly, no negative count, the traced columns equal to the trace at
that sweep (recorded at every sweep); and the totals at every sweep of every
chain, cold and draw. ``draw_states.npz``: the stored states' ``U``, the
prior's household-size cells, the totals. ``--save-counts``: the stored
states' counts (as step 5's ``counts.npz``).

**Files** as step 5's units: ``posterior.csv.gz``, the scores, ``fits``,
``starts``, ``map.npz`` (step 5's keys, ``U`` = ``Û``, plus ``U_hat``,
``U_fixedcov``, ``U_joint_mean`` and ``U_joint_sd`` (the cold chains' kept
sweeps), ``U_draws_mean`` (the 200 stored states)), ``draws_log_target.csv``,
``summary.txt`` and ``done.json`` (written last; step 5's keys, the
MAP-related ones from ``Û``'s fit; ``map_chains`` means the cold chains).

**Progress:** a log line every ``--log-every`` (100) sweeps in both phases
(sweep, seconds per sweep of the C and ``U`` parts, ``U``'s acceptance and
divergent transitions since the last line, the log target per chain), and
one when each draw batch starts and ends.

**Synthetic** (``--synthetic``): the same pipeline on step 5's made-up units
(``synthetic_z4``, ``synthetic_z6``; replicate ``k`` seeded ``seed + 1000
k``), with what the joint chain needs made up as ``step5b_joint``'s
synthetic path (``g`` the standardized kernel features, the log base ``log
p``, ``τ = --synthetic-tau``, random stand-ins for ``Û`` and the
fixed-covariance fit). ``write_scores`` and ``write_posterior`` need the
project's data: ``posterior.csv.gz`` holds the interval statistics against
the made-up truth (:func:`~pmedm_vb.latent.calibration.interval_stats`, as
step 5's synthetic path), ``samples.npz`` the ``(200, Z, F)`` array;
``map.npz`` carries made-up ``totals_mean`` (the made-up ``N``) and
``totals_cov`` (the synthetic draws' noise, ``(0.01 mean N)²`` per zone, its
sum adjustment ignored) so that ``diagnose_step5.py``'s totals path runs. For
checking the driver; its numbers say nothing about simulation S.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import step5_pilot as s5p
import step5_regional as s5r
import step5b_joint as s5b

#: The output layout's arm directory (collect_step5.py and diagnose_step5.py read <root>/C3/).
ARM = "C3"
ARM_NAME = "joint HMC"
#: Seed tag of phase 3 (apart from steps 4c–5's 4003–4006, 5002 and the pilot's 5005).
STEP5B3_TAG = 5006


# --------------------------------------------------------------------------
# Arguments
# --------------------------------------------------------------------------


def parse_args(argv=None):
    import step4d_free_shares as s4d

    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    s4d.common_arguments(parser)
    parser.set_defaults(threads=16, replicates=1, draws=None)
    parser.add_argument("--chains", type=int, default=4, help="cold joint chains")
    parser.add_argument("--cold-burn", type=int, default=1500, help="adapting cold sweeps")
    parser.add_argument("--cold-sweeps", type=int, default=1000, help="kept cold sweeps")
    parser.add_argument("--c-sweeps-per-u", type=int, default=1)
    parser.add_argument("--hmc-steps", type=int, default=6)
    parser.add_argument("--hmc-target", type=float, default=0.8)
    parser.add_argument("--hess-floor", type=float, default=1.0,
                        help="eigenvalue floor of the negative Hessian, in units of 1/tau^2")
    parser.add_argument("--mix", type=lambda x: [float(v) for v in x.split(",")],
                        default=[0.3, 0.2, 0.2, 0.3], help="proposal weights a,b,c,e")
    parser.add_argument("--kernel-basis", default="kern30", choices=("kern30", "kern100"))
    parser.add_argument("--kernel-trunc", type=float, default=0.0)
    parser.add_argument("--kernel-weights", default="p", choices=("p", "r_hat"))
    parser.add_argument("--pile-moves", default="1N")
    parser.add_argument("--pile-first", default="occupied", choices=("r_hat", "occupied"))
    parser.add_argument("--pile-second", default="r_hat", choices=("kernel", "r_hat"))
    parser.add_argument("--max-per-class", type=int, default=100)
    parser.add_argument("--param-draws", type=int, default=50, help="totals draws per unit")
    parser.add_argument("--draw-rhat", default="map", choices=("map", "refit"),
                        help="the draws' r_hat (a proposal table): the MAP's at U-hat, or "
                             "refitted at U-hat and the draw's totals")
    parser.add_argument("--reburn", type=int, default=150)
    parser.add_argument("--draws-per-chain", type=int, default=4)
    parser.add_argument("--thin", type=int, default=20)
    parser.add_argument("--draw-batch", type=int, default=25,
                        help="draw chains per sampler (memory; results do not depend on it)")
    parser.add_argument("--log-every", type=int, default=100,
                        help="a progress line every this many sweeps (0: none)")
    parser.add_argument("--save-counts", action="store_true",
                        help="also write the stored states' counts (counts.npz)")
    parser.add_argument("--save-traces", action="store_true",
                        help="also write the cold and draw chains' traces")
    parser.add_argument("--synthetic", action="store_true",
                        help="made-up units, no project data (a dry run)")
    parser.add_argument("--synthetic-atoms", type=int, default=3000)
    parser.add_argument("--synthetic-N", type=int, default=6000)
    parser.add_argument("--synthetic-kappa-c", type=float, default=0.25)
    parser.add_argument("--synthetic-tau", type=float, default=0.5)
    if "--synthetic" in argv:                          # the data arguments are not needed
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
    for name in ("param_draws", "draws_per_chain", "thin", "draw_batch", "c_sweeps_per_u",
                 "hmc_steps", "replicates"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be at least 1")
    if args.chains < 2 or args.cold_sweeps < 8 or args.cold_burn < 10:
        parser.error("--chains >= 2, --cold-sweeps >= 8 and --cold-burn >= 10 are needed")
    if args.reburn < 0 or args.log_every < 0:
        parser.error("--reburn and --log-every must be non-negative")
    n_states = args.param_draws * args.draws_per_chain
    if args.draws is None:
        args.draws = n_states
    elif args.draws != n_states:
        parser.error(f"--draws {args.draws} differs from --param-draws x --draws-per-chain "
                     f"= {n_states}")
    if args.workers != 1:
        parser.error("--workers: units run one at a time in one process (use --threads)")
    # step5b_joint.make_joint's arguments: the HMC arm only (plan version 3)
    args.u_arm, args.indep_scale, args.indep_hessian = "hmc", 1.0, "mode"
    return args


def settings(args) -> dict:
    return {"step": "5b regional (phase 3)", "arm": ARM_NAME, "arm_directory": ARM,
            "step5b3_tag": STEP5B3_TAG, "u_arm": args.u_arm, "chains": args.chains,
            "cold_burn": args.cold_burn, "cold_sweeps": args.cold_sweeps,
            "c_sweeps_per_u": args.c_sweeps_per_u, "hmc_steps": args.hmc_steps,
            "hmc_target": args.hmc_target, "hess_floor": args.hess_floor, "mix": args.mix,
            "kernel_basis": args.kernel_basis, "kernel_trunc": args.kernel_trunc,
            "kernel_weights": args.kernel_weights, "pile_moves": args.pile_moves,
            "pile_first": args.pile_first, "pile_second": args.pile_second,
            "max_per_class": args.max_per_class, "param_draws": args.param_draws,
            "draw_rhat": args.draw_rhat, "draw_start": "warm (U and adaptation carried over)",
            "reburn": args.reburn, "draws_per_chain": args.draws_per_chain, "thin": args.thin,
            "draw_batch": args.draw_batch, "log_every": args.log_every,
            "save_counts": args.save_counts, "threads": args.threads,
            "synthetic": args.synthetic,
            **({"synthetic_atoms": args.synthetic_atoms, "synthetic_N": args.synthetic_N,
                "synthetic_kappa_c": args.synthetic_kappa_c,
                "synthetic_tau": args.synthetic_tau} if args.synthetic else {})}


# --------------------------------------------------------------------------
# Units
# --------------------------------------------------------------------------


def totals_only_draws(unit: s5p.PilotUnit, args, Sigma, N_A: float, phi: float) -> float:
    """Keep the draws' totals only (module notes): ``p`` at ``Û`` (unused by
    the joint chain's target, which ``U`` sets), ``r̂`` the MAP's or refitted
    at ``Û`` and the draw's totals; returns the refits' seconds."""
    from pmedm_vb.latent.free_shares import solve_conditional_fixed_shares

    t0 = time.perf_counter()
    for d in unit.draws:
        d["p"] = unit.p
        if args.draw_rhat == "refit":
            N = np.asarray(d["N"], float)
            res = solve_conditional_fixed_shares(unit.T0, unit.p.T, N / N.sum(), N_A, N_A / phi,
                                                 unit.Y, Sigma, tol=args.cond_tol,
                                                 max_iter=args.cond_max_iter)
            d["r_hat"] = np.ascontiguousarray(res.r)
        else:
            d["r_hat"] = unit.r_hat
    unit.info["draw_rhat"] = args.draw_rhat
    unit.info["draws_use"] = "totals only (U sampled by the joint chains)"
    return time.perf_counter() - t0


def build_real(region_id: str, k: int, args) -> tuple[s5b.JointUnit, dict]:
    """The unit of the module notes (``step5b_joint.build_joint_real`` for
    replicate ``k`` with this step's tag), and ``build_real_unit``'s parts."""
    import step4c_joint as s4c
    from scipy.linalg import cholesky, solve_triangular

    from pmedm_vb.latent.fixed_covariance import fit_cut_U_fixed_covariance
    from pmedm_vb.latent.free_shares import cut_information, shares_to_psi
    from pmedm_vb.latent.joint_numba import zone_probabilities
    from pmedm_vb.latent.posterior import Functionals, zone_truth

    t0 = time.perf_counter()
    parts: dict = {}
    a = argparse.Namespace(**vars(args))
    a.draw_rhat = "map"                                    # no refits at the Laplace draws' U
    unit = s5p.build_real_unit(region_id, a, tag=STEP5B3_TAG, replicate=k, parts=parts)
    engine, fit, rep = parts["engine"], parts["fit"], parts["rep"]
    seconds_unit = time.perf_counter() - t0
    seconds_rhat = totals_only_draws(unit, args, rep.sigma_dense, rep.N_A, unit.info["phi"])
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
    theta0 = np.zeros(g.shape[1])
    psi = shares_to_psi(parts["shares"])
    t1 = time.perf_counter()
    fc, _st, rec = fit_cut_U_fixed_covariance(engine, theta0, tau, psi, gtol=args.map_gtol,
                                              max_iter=args.map_max_iter)
    seconds_fc = time.perf_counter() - t1
    ev0 = engine.evaluate(theta0, fit.U, fit.psi, gradient=False)
    R = cholesky(cut_information(engine, ev0, fit.tau), lower=False)
    rng = np.random.default_rng([args.seed, s4c.SIM_INDEX["S"], rep.index, k, STEP5B3_TAG, 9])
    U_lap = fit.U + solve_triangular(R, rng.standard_normal(fit.U.size), lower=False).reshape(
        fit.U.shape)
    starts = {"U_hat": np.asarray(fit.U, float), "zero": np.zeros_like(fit.U),
              "fixedcov": np.asarray(fc.U, float), "U_hat_laplace": U_lap}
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
            "seconds_rhat_refits": seconds_rhat,
            "fixedcov": {k_: v for k_, v in rec.items() if k_ != "outer_steps"},
            "fixedcov_minus_U_hat_max": float(np.abs(fc.U - fit.U).max()),
            "laplace_minus_U_hat_max": float(np.abs(U_lap - fit.U).max())}
    parts["seconds"]["fixedcov"] = seconds_fc
    parts["seconds"]["draws_rhat"] = seconds_rhat
    ju = s5b.JointUnit(unit=unit, logbase=logbase, g=g, tau=tau, starts=starts, xhh=xhh,
                       hh_labels=labels, hh_truth=hh_truth, hhfun_truth=hhfun_truth, info=info)
    return ju, parts


def build_synthetic(name: str, Z: int, k: int, args) -> tuple[s5b.JointUnit, dict]:
    """``step5b_joint.build_joint_synthetic`` for replicate ``k`` (seeded as
    step 5's synthetic units), with ``build_synthetic_unit``'s parts."""
    from pmedm_vb.latent.basis import kernel_features
    from pmedm_vb.latent.joint_numba import zone_probabilities

    parts: dict = {}
    a = argparse.Namespace(**vars(args))
    a.draw_rhat = "map"
    seed = args.seed + 1000 * k
    unit = s5p.build_synthetic_unit(name, Z, a, seed, kappa_c=args.synthetic_kappa_c,
                                    parts=parts)
    seconds_rhat = totals_only_draws(unit, args, parts["Sigma"], unit.info["N_A"],
                                     unit.info["phi"])
    F = kernel_features(unit.z, unit.kernel["centres"], unit.kernel["ell"])
    g = np.ascontiguousarray((F - F.mean(0)) / np.maximum(F.std(0), 1e-12))
    with np.errstate(divide="ignore"):
        logbase = np.ascontiguousarray(np.log(unit.p))
    tau = float(args.synthetic_tau)
    rng = np.random.default_rng([seed, Z, STEP5B3_TAG, 1])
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
            "seconds_rhat_refits": seconds_rhat,
            "synthetic_starts": "made-up stand-ins (module notes)"}
    ju = s5b.JointUnit(unit=unit, logbase=logbase, g=g, tau=tau, starts=starts, xhh=xhh,
                       hh_labels=labels, hh_truth=hh_truth, hhfun_truth=hhfun_truth, info=info)
    return ju, parts


# --------------------------------------------------------------------------
# Progress
# --------------------------------------------------------------------------


class Progress:
    """A ``record(js, c, u)`` hook: calls ``inner`` (if any), then every
    ``every`` sweeps logs the sweep, seconds per sweep (C, ``U``) since the
    last line, ``U``'s acceptance and divergent transitions since the last
    line, and the log target per chain (``last_lt()``)."""

    def __init__(self, label: str, total: int, every: int, last_lt, inner=None, burn: int = 0):
        self.label, self.total, self.every = label, total, every
        self.last_lt, self.inner, self.burn = last_lt, inner, burn
        self.k = 0
        self.sc = self.su = 0.0
        self.m = 0
        self.prev = np.zeros(3)
        self.divergent = 0

    def __call__(self, js, c: float, u: float) -> None:
        from pmedm_vb.progress import logger

        if self.inner is not None:
            self.inner(js, c, u)
        self.k += 1
        self.sc += c
        self.su += u
        self.m += 1
        if not self.every or (self.k % self.every and self.k != self.total):
            return
        st = js.stats
        cur = np.array([st[:, 0].sum(), st[:, 1].sum(), st[:, 3].sum()])
        if cur[0] < self.prev[0]:                        # statistics reset (warm-up's end)
            self.prev = np.zeros(3)
        d = cur - self.prev
        self.prev = cur
        self.divergent += int(d[2])
        stage = (" (warm-up)" if self.k <= self.burn else " (kept)") if self.burn else ""
        lt = np.asarray(self.last_lt(), float)
        logger.info("%s sweep %d/%d%s: %.3f s/sweep (C %.3f, U %.3f); U acceptance %.3f, "
                    "divergent %d (%d so far); log target %s", self.label, self.k, self.total,
                    stage, (self.sc + self.su) / self.m, self.sc / self.m, self.su / self.m,
                    d[1] / d[0] if d[0] else float("nan"), int(d[2]), self.divergent,
                    " ".join(f"{v:.1f}" for v in lt))
        self.sc = self.su = 0.0
        self.m = 0


# --------------------------------------------------------------------------
# Cold phase
# --------------------------------------------------------------------------


def household_tables(ju: s5b.JointUnit, hh_prior: np.ndarray, hh_fun: np.ndarray) -> dict:
    """Household sizes summed over zones, over the truth: the prior's
    (``hh_prior``: ``(draws, Z, J)``) under the sampled ``U`` and at ``Û``,
    0 and the fixed-covariance fit; the posterior's (``hh_fun``: ``(draws,
    Z, n hhsize)``, the ``hhsize`` functionals of ``C``)."""
    from pmedm_vb.latent.joint_numba import zone_probabilities

    unit = ju.unit
    Nz = unit.N.astype(float)
    truth = ju.hh_truth.sum(0)

    def prior_at(U):
        return (Nz[:, None] * np.asarray((ju.xhh.T @ zone_probabilities(
            U, ju.logbase, ju.g).T).T)).sum(0)

    j7 = s5b.seven_plus(ju.hh_labels)
    rows = {"sampled_U": hh_prior.sum(1).mean(0)}
    for nm in ("U_hat", "zero", "fixedcov"):
        rows[nm] = prior_at(ju.starts[nm])
    prior = pd.DataFrame({nm: v / truth for nm, v in rows.items()}, index=ju.hh_labels).T
    hcols = np.flatnonzero(unit.cls == "hhsize")
    fk = hh_fun.sum(1)
    tf = ju.hhfun_truth.sum(0)
    sd = fk.std(0, ddof=1) if fk.shape[0] > 1 else np.full(tf.shape, np.nan)
    post = pd.DataFrame({"truth": tf, "posterior_mean": fk.mean(0), "posterior_sd": sd,
                         "ratio": fk.mean(0) / np.where(tf > 0, tf, np.nan),
                         "z_truth": (tf - fk.mean(0)) / np.where(sd > 0, sd, np.nan)},
                        index=[str(x) for x in unit.names[hcols]])
    i7 = [nm for nm in post.index if nm.startswith("hhsize:7p")]
    p7 = post.loc[i7[0]] if len(i7) == 1 else None
    return {"prior": prior, "posterior": post,
            "prior_7plus_ratio_sampled_U": float(rows["sampled_U"][j7] / truth[j7]),
            "prior_7plus_ratio_U_hat": float(rows["U_hat"][j7] / truth[j7]),
            "posterior_7plus_ratio": (float(p7["posterior_mean"] / p7["truth"])
                                      if p7 is not None and p7["truth"] > 0 else float("nan")),
            "label_7plus": ju.hh_labels[j7]}


def cold_phase(ju: s5b.JointUnit, args, rng: np.random.Generator, out: Path, tag: dict) -> dict:
    """The cold chains and their files (module notes)."""
    from pmedm_vb.progress import logger, save_npz, write_text

    unit = ju.unit
    n, Z, K = args.chains, unit.Z, ju.K
    C0 = s5p.dispersed_starts(unit, n, rng)
    u_names = [s5b.U_START_NAMES[j % len(s5b.U_START_NAMES)] for j in range(n)]
    c_names = s5p.start_names(n)
    U0 = np.stack([ju.starts[nm] for nm in u_names])
    t0 = time.perf_counter()
    js = s5b.make_joint(ju, unit.inputs(n), C0, U0, args, seed=int(rng.integers(2 ** 31)))
    seconds_setup = time.perf_counter() - t0
    T = args.cold_burn + args.cold_sweeps
    rec = s5b.Recorder(T, js, unit.G, ju.xhh)
    prog = Progress(f"{unit.name} cold", T, args.log_every, lambda: rec.lt[rec.t - 1],
                    inner=rec, burn=args.cold_burn)
    logger.info("%s cold phase: %d joint chains (U starts %s), %d adapting + %d kept sweeps, "
                "%d slots", unit.name, n, u_names, args.cold_burn, args.cold_sweeps, n * Z)
    t1 = time.perf_counter()
    js.warmup(args.cold_burn, record=prog)
    warm_u, warm_c = js.stats_summary(), js.cs.acceptance()
    js.reset_stats()
    js.cs.stats[:] = 0
    js.cs.pstats[:] = 0
    js.run(args.cold_sweeps, record=prog)
    wall = time.perf_counter() - t1
    kept = slice(args.cold_burn, T)
    kept_u = js.stats_summary()
    secs = rec.sec_c + rec.sec_u
    seconds_kept = float(secs[kept].sum())
    draws_total = n * args.cold_sweeps

    # -- mixing: U, hh_prior (the pilot's class_tables) and the functionals with "all" ----
    tab_uh, mx = s5b.class_tables(rec, kept, unit.cls, n, seconds_kept)
    tab_f = s5p.class_table(unit.cls, mx["fun"], draws_total, seconds_kept)
    sh = []
    for c in tab_f["cls"]:
        sel = (np.broadcast_to(unit.cls[None, :], mx["fun"]["rhat"].shape) == c) if c != "all" \
            else np.ones(mx["fun"]["rhat"].shape, bool)
        live = sel & ~mx["fun"]["constant"]
        sh.append(float(np.mean(mx["fun"]["rhat"][live] < s5p.RHAT_ALL_MAX)) if live.any()
                  else np.nan)
    tab_f["rhat_share_below_1.05"] = sh
    tab = pd.concat([tab_uh[tab_uh["cls"].isin(["U", "hh_prior"])], tab_f], ignore_index=True)
    write_text(out / "mixing.csv", tab.assign(**tag).to_csv(index=False))
    mf = mx["fun"]
    Zi, Fi = np.meshgrid(np.arange(Z), np.arange(unit.G.shape[1]), indexing="ij")
    pd.DataFrame({"zone_index": Zi.ravel(), "cls": unit.cls[Fi.ravel()],
                  "functional": unit.names[Fi.ravel()],
                  "mean": mf["mean"].ravel(), "var": mf["var"].ravel(),
                  "rhat": mf["rhat"].ravel(), "ess_bulk": mf["ess_bulk"].ravel(),
                  "ess_tail": mf["ess_tail"].ravel(),
                  "ess_bulk_per_sweep": mf["ess_bulk"].ravel() / draws_total,
                  "ess_tail_per_sweep": mf["ess_tail"].ravel() / draws_total,
                  "constant": mf["constant"].ravel(),
                  "stage2_mean": unit.stage2_mean.ravel(), "stage2_var": unit.stage2_var.ravel()}
                 ).assign(**tag).to_csv(out / "map_functionals.csv.gz", index=False)
    agree_tab, agree = s5p.agreement(mf["mean"], mf["var"], mf["ess_bulk"], unit.stage2_mean,
                                     unit.stage2_var, unit.cls)
    write_text(out / "agreement.csv", agree_tab.assign(**tag).to_csv(index=False))
    lt_mix = s5p.mixing(rec.lt[kept].T[:, :, None])
    bi = s5p.burn_in(rec.lt)
    write_text(out / "map_log_target.csv", pd.DataFrame(
        {"sweep": np.arange(1, T + 1), "seconds": secs, "seconds_c": rec.sec_c,
         "seconds_u": rec.sec_u, "totals_error": rec.err,
         **{f"chain{j}_{u_names[j]}_{c_names[j]}": rec.lt[:, j] for j in range(n)}}
    ).to_csv(index=False))

    # -- U: the joint posterior against U-hat, the fixed-covariance fit and 0 -----------
    Uk = rec.U[kept].reshape(-1, Z, K)
    Ubar, Usd = Uk.mean(0), Uk.std(0, ddof=1)
    u_cmp = {nm: s5b.u_against(Ubar, Usd, ju.starts[nm]) for nm in ("U_hat", "fixedcov", "zero")}
    Zu, Ku = np.meshgrid(np.arange(Z), np.arange(K), indexing="ij")
    write_text(out / "u_mixing.csv", pd.DataFrame({
        "zone": Zu.ravel(), "k": Ku.ravel(), "mean": Ubar.ravel(), "sd": Usd.ravel(),
        "rhat": mx["U"]["rhat"].ravel(), "ess_bulk": mx["U"]["ess_bulk"].ravel(),
        "ess_tail": mx["U"]["ess_tail"].ravel(), "U_hat": ju.starts["U_hat"].ravel(),
        "fixedcov": ju.starts["fixedcov"].ravel()}).to_csv(index=False))
    hcols = np.flatnonzero(unit.cls == "hhsize")
    hh = household_tables(ju, rec.hh[kept].reshape(-1, Z, rec.hh.shape[-1]),
                          rec.fun[kept][:, :, :, hcols].astype(float).reshape(-1, Z, hcols.size))
    if args.save_traces:
        save_npz(out / "map_traces.npz", U=rec.U, hh_prior=rec.hh, functionals=rec.fun,
                 log_target=rec.lt, seconds_c=rec.sec_c, seconds_u=rec.sec_u, cls=unit.cls,
                 names=unit.names)
    res = {"final_counts": js.cs.counts_numpy(), "U_final": js.U_numpy(),
           "adaptation": js.adaptation_state(), "threads": int(js.cs._set_threads()),
           "table": tab, "agreement_table": agree_tab, "agreement": agree, "burn_in": bi,
           "lt_mix": lt_mix, "U_mean": Ubar, "U_sd": Usd, "u_compare": u_cmp, "households": hh,
           "summary": {
               "chains": n, "burn": args.cold_burn, "sweeps": args.cold_sweeps,
               "starts": [f"{a}/{b}" for a, b in zip(u_names, c_names)],
               "u_starts": u_names, "c_starts": c_names, "wall": wall,
               "seconds_setup": seconds_setup, "seconds_recording": rec.seconds,
               "seconds_per_sweep_median": float(np.median(secs[kept])),
               "seconds_per_sweep_c_median": float(np.median(rec.sec_c[kept])),
               "seconds_per_sweep_u_median": float(np.median(rec.sec_u[kept])),
               "seconds_per_sweep_warmup_median": float(np.median(secs[:args.cold_burn])),
               "slots": n * Z, "threads": int(js.cs._set_threads()),
               "u_stats_warmup": warm_u, "u_stats_kept": kept_u,
               "c_acceptance_warmup": warm_c, "acceptance": js.cs.acceptance(),
               "piles": js.cs.pile_stats() if js.cs.has_piles else None,
               "kernel": js.cs.kernel_info(), "totals_error_max": int(rec.err.max()),
               "log_target": {"rhat": float(lt_mix["rhat"][0]),
                              "ess_bulk": float(lt_mix["ess_bulk"][0])},
               "burn_in": bi}}
    logger.info("%s cold phase done in %.0f s: log target R-hat %.4f, suggested burn-in %s "
                "(used %d); U acceptance %.3f, divergent %d; %.3f s per sweep (C %.3f, U %.3f)",
                unit.name, wall, lt_mix["rhat"][0], bi["suggested_burn"], args.cold_burn,
                kept_u["acceptance"], kept_u["divergent"], np.median(secs[kept]),
                np.median(rec.sec_c[kept]), np.median(rec.sec_u[kept]))
    return res


# --------------------------------------------------------------------------
# Draw chains
# --------------------------------------------------------------------------


def projected_draw_seconds(seconds_per_sweep: float, slots: int, threads: int, Z: int, D: int,
                           batch: int, sweeps: int) -> float:
    """The draw chains' seconds by the pilot's cost model
    (``step5b_joint.rule_5b``): ``c = t min(P, S)/S`` thread-seconds per
    slot-sweep, ``S'`` slots taking ``c S'/min(P, S')`` seconds per sweep."""
    c = seconds_per_sweep * min(threads, slots) / slots
    tot = 0.0
    for lo in range(0, D, batch):
        s_ = min(batch, D - lo) * Z
        tot += sweeps * c * s_ / min(threads, s_)
    return tot


def draw_phase(ju: s5b.JointUnit, args, cold: dict, seed_base: list, G_all: sp.csr_matrix,
               cols: np.ndarray) -> dict:
    """The totals draws' joint chains in batches (module notes): the stored
    states' functionals ``(D K, Z, F)`` (draw-major), ``U`` and the prior's
    household-size cells; the log target and the prior's 7+ households at
    every sweep ``(T, D)``; the checks and statistics."""
    from pmedm_vb.latent.joint_numba import u_stream_states
    from pmedm_vb.latent.sampler import SamplerInputs
    from pmedm_vb.latent.sampler_numba import stream_states
    from pmedm_vb.progress import logger

    unit = ju.unit
    D, Z, Kst, Ku = len(unit.draws), unit.Z, args.draws_per_chain, ju.K
    T = args.reburn + Kst * args.thin
    store = {args.reburn + args.thin * (j + 1): j for j in range(Kst)}      # sweep -> j
    G_all = sp.csr_matrix(G_all, dtype=float)
    F, Ft = G_all.shape[1], unit.G.shape[1]
    cols = np.asarray(cols)
    if (G_all[:, cols] != sp.csr_matrix(unit.G)).nnz:
        raise RuntimeError("the traced functionals are not G_all's columns cols")
    Gt = sp.csr_matrix(unit.G, dtype=float)
    xhh = sp.csr_matrix(ju.xhh)
    J = xhh.shape[1]
    j7 = s5b.seven_plus(ju.hh_labels)
    n_cold = cold["U_final"].shape[0]
    samples = np.empty((D * Kst, Z, F))
    U_st = np.empty((D * Kst, Z, Ku))
    hh_st = np.empty((D * Kst, Z, J))
    lt = np.empty((T, D))
    hh7 = np.empty((T, D))
    te = np.empty((T, D), dtype=np.int64)
    nb = (D + args.draw_batch - 1) // args.draw_batch
    secs_c = np.empty((T, nb))
    secs_u = np.empty((T, nb))
    trace = np.empty((T, D, Z, Ft), dtype=np.float32) if args.save_traces else None
    U_trace = np.empty((T, D, Z, Ku)) if args.save_traces else None
    counts_rows = [None] * (D * Kst) if args.save_counts else None
    ess_rows, warm, acc, piles, kinfo, ustats = [], [], [], [], [], []
    checks = {"totals_max_abs": 0, "count_min": None, "stored_vs_traced_max_abs": 0.0,
              "stored_U_vs_traced_max_abs": 0.0, "stored_sweeps": sorted(store)}
    t_setup = t_sweeps = t_rec = 0.0
    for bi, lo in enumerate(range(0, D, args.draw_batch)):
        idx = list(range(lo, min(lo + args.draw_batch, D)))
        b = len(idx)
        tb = time.perf_counter()
        logger.info("%s draw batch %d/%d: draws %d-%d (%d chains, %d slots), %d sweeps "
                    "(re-burn %d, then %d stored states %d apart)", unit.name, bi + 1, nb,
                    idx[0], idx[-1], b, b * Z, T, args.reburn, Kst, args.thin)
        starts = []
        for d in idx:
            s_, w_ = s5r.warm_start(cold["final_counts"], unit, d, seed_base)
            starts.append(s_)
            warm.append(w_)
        src = np.asarray(idx) % n_cold
        U0 = cold["U_final"][src]
        slots = (src[:, None] * Z + np.arange(Z)[None, :]).ravel()
        dr = [unit.draws[d] for d in idx]
        inputs = SamplerInputs(unit.T0, unit.Y, np.stack([x["N"] for x in dr]), unit.p,
                               np.stack([x["r_hat"] for x in dr]), unit.kappa)
        t0 = time.perf_counter()
        js = s5b.make_joint(ju, inputs, np.stack(starts), U0, args, seed=0,
                            adaptation=cold["adaptation"], source_slots=slots)
        del starts
        # the streams bound to (draw, zone), not to the slot's position in the batch
        seeds = [s5r.draw_seed(seed_base, d) for d in idx]
        c_states = np.concatenate([stream_states(s, Z) for s in seeds])
        u_states = np.concatenate([u_stream_states(s, Z) for s in seeds])
        if js.cs.rng.shape != c_states.shape or js.cs.rng.dtype != c_states.dtype \
                or js.rng.shape != u_states.shape or js.rng.dtype != u_states.dtype:
            raise RuntimeError("a sampler's stream array is not (slots, 4) uint64")
        js.cs.rng = np.ascontiguousarray(c_states)
        js.rng = np.ascontiguousarray(u_states)
        kinfo.append(js.cs.kernel_info())
        t_setup += time.perf_counter() - t0
        Nb = inputs.N
        tr = np.empty((T, b, Z, Ft))
        ut = np.empty((T, b, Z, Ku))
        last = {"lt": np.full(b, np.nan)}
        prog = Progress(f"{unit.name} draws {idx[0]}-{idx[-1]}", T, args.log_every,
                        lambda last=last: last["lt"])
        for t in range(1, T + 1):
            c, u = js.joint_sweep(adapt=False)
            t_sweeps += c + u
            secs_c[t - 1, bi], secs_u[t - 1, bi] = c, u
            t1 = time.perf_counter()
            lt_t = js.log_target()
            lt[t - 1, idx] = lt_t
            last["lt"] = lt_t
            te[t - 1, idx] = js.cs.totals_error()
            tr[t - 1] = js.cs.functionals(Gt)
            ut[t - 1] = js.U.reshape(b, Z, Ku)
            hh_t = (np.asarray((xhh.T @ js.p.T).T) * js.cs.Nslot[:, None]).reshape(b, Z, J)
            hh7[t - 1, idx] = hh_t[:, :, j7].sum(1)
            if t in store:
                j = store[t]
                cnt = js.cs.counts.reshape(b, Z, -1)
                tot = int(np.abs(cnt.sum(2) - Nb).max())
                cmin = int(cnt.min())
                checks["totals_max_abs"] = max(checks["totals_max_abs"], tot)
                checks["count_min"] = cmin if checks["count_min"] is None \
                    else min(checks["count_min"], cmin)
                fa = js.cs.functionals(G_all)                                  # (b, Z, F)
                diff = float(np.abs(fa[:, :, cols] - tr[t - 1]).max()) if Ft else 0.0
                checks["stored_vs_traced_max_abs"] = max(checks["stored_vs_traced_max_abs"],
                                                         diff)
                Ust = js.U_numpy()
                checks["stored_U_vs_traced_max_abs"] = max(
                    checks["stored_U_vs_traced_max_abs"], float(np.abs(Ust - ut[t - 1]).max()))
                for i, d in enumerate(idx):
                    samples[d * Kst + j] = fa[i]
                    U_st[d * Kst + j] = Ust[i]
                    hh_st[d * Kst + j] = hh_t[i]
                    if counts_rows is not None:
                        counts_rows[d * Kst + j] = sp.csr_matrix(cnt[i].astype(np.int32))
            t_rec += time.perf_counter() - t1
            prog(js, c, u)
        acc.append(js.cs.acceptance())
        piles.append(js.cs.pile_stats() if js.cs.has_piles else None)
        ustats.append(js.stats.copy())
        if trace is not None:
            trace[:, idx] = tr
            U_trace[:, idx] = ut
        # the draws' one-chain mixing after the re-burn (functionals and U)
        for i, d in enumerate(idx):
            m1 = s5p.mixing(np.moveaxis(tr[args.reburn:, i:i + 1], 0, 1))
            t_ = s5p.class_table(unit.cls, m1, T - args.reburn, float("nan"))
            mu = s5p.mixing(np.moveaxis(ut[args.reburn:, i:i + 1], 0, 1))
            tu = s5p.class_table(np.array(["U"] * Ku), mu, T - args.reburn, float("nan"))
            t_ = pd.concat([tu[tu["cls"] == "U"], t_], ignore_index=True)
            t_.insert(0, "draw", d)
            ess_rows.append(t_)
        st_b = js.stats
        logger.info("%s draw batch %d/%d done in %.0f s: U acceptance %.3f, divergent %d; "
                    "%.3f s per sweep", unit.name, bi + 1, nb, time.perf_counter() - tb,
                    st_b[:, 1].sum() / max(st_b[:, 0].sum(), 1), int(st_b[:, 3].sum()),
                    float(np.median(secs_c[:, bi] + secs_u[:, bi])))
        del js, tr, ut
    rb_lt = s5p.reburn(lt)
    rb_hh = s5p.reburn(hh7)
    first = np.maximum(np.asarray(rb_lt["first_crossing"]), np.asarray(rb_hh["first_crossing"]))
    us = np.concatenate(ustats)
    u_summary = {"transitions": int(us[:, 0].sum()),
                 "acceptance": float(us[:, 1].sum() / max(us[:, 0].sum(), 1)),
                 "mean_accept_prob": float(us[:, 2].sum() / max(us[:, 0].sum(), 1)),
                 "divergent": int(us[:, 3].sum()),
                 "mean_leapfrog_steps": float(us[:, 4].sum() / max(us[:, 0].sum(), 1)),
                 "step_size_median_of_sources": float(np.median(cold["adaptation"]["eps"]))}
    return {"samples": samples, "U": U_st, "hh_prior": hh_st, "log_target": lt, "hh7": hh7,
            "totals_error": te, "seconds_c": secs_c, "seconds_u": secs_u, "trace": trace,
            "U_trace": U_trace, "counts": counts_rows, "checks": checks,
            "reburn": {"log_target": rb_lt, "prior_hh7": rb_hh,
                       "first_crossing": first.tolist(), "max": int(first.max()),
                       "median": float(np.median(first))},
            "warm": warm, "acceptance": s5r.merge_acceptance(acc),
            "piles": s5r.merge_piles(piles), "kernel": kinfo, "u_stats": u_summary,
            "ess": pd.concat(ess_rows, ignore_index=True), "sweeps": T, "store": sorted(store),
            "seconds_setup": t_setup, "seconds_sweeps": t_sweeps, "seconds_trace": t_rec}


# --------------------------------------------------------------------------
# One unit
# --------------------------------------------------------------------------


def _table_text(tab: pd.DataFrame) -> str:
    return s5p._indent(tab.to_string(index=False, float_format=lambda v: f"{v:.4g}"))


def run_unit(ju: s5b.JointUnit, args, out: Path, tag: dict, seed_base: list,
             G_all: sp.csr_matrix, cols: np.ndarray, cls_all: np.ndarray,
             names_all: np.ndarray) -> dict:
    """Cold phase, draw chains, the shared files (module notes); returns the
    samples, the summary for ``done.json`` and what ``map.npz`` adds."""
    from pmedm_vb.progress import logger, save_npz, write_text

    unit = ju.unit
    rng = np.random.default_rng(seed_base)
    t0 = time.perf_counter()
    cold = cold_phase(ju, args, rng, out, tag)
    seconds_cold = time.perf_counter() - t0
    cs = cold["summary"]
    proj = projected_draw_seconds(cs["seconds_per_sweep_median"], cs["slots"], cs["threads"],
                                  unit.Z, len(unit.draws), args.draw_batch,
                                  args.reburn + args.draws_per_chain * args.thin)
    logger.info("%s draw chains: %d, projected %.0f s by the pilot's cost model", unit.name,
                len(unit.draws), proj)

    t1 = time.perf_counter()
    dc = draw_phase(ju, args, cold, seed_base, G_all, cols)
    del cold["final_counts"]
    seconds_draws = time.perf_counter() - t1
    D, Kst = len(unit.draws), args.draws_per_chain
    write_text(out / "draws_log_target.csv", pd.DataFrame(
        {"sweep": np.arange(1, dc["sweeps"] + 1),
         **{f"draw{d}": dc["log_target"][:, d] for d in range(D)}}).to_csv(index=False))
    Nd = np.stack([d["N"] for d in unit.draws])
    save_npz(out / "draw_states.npz", U=dc["U"], hh_prior=dc["hh_prior"],
             N=np.repeat(Nd, Kst, axis=0), draw=np.repeat(np.arange(D), Kst),
             store_sweeps=np.array(dc["store"]), hh7_prior_trace=dc["hh7"],
             hh_labels=np.array(ju.hh_labels))
    if args.save_traces:
        save_npz(out / "draws_traces.npz", functionals=dc["trace"], U=dc["U_trace"],
                 log_target=dc["log_target"], cls=unit.cls, names=unit.names)
    if args.save_counts:
        Cm = sp.vstack(dc["counts"]).tocsr()
        save_npz(out / "counts.npz", data=Cm.data, indices=Cm.indices, indptr=Cm.indptr,
                 shape=np.array(Cm.shape), keep=unit.keep, N=Nd, draws_per_chain=Kst,
                 store_sweeps=np.array(dc["store"]))
    ess = dc["ess"]
    ess_med = (ess[ess["cls"] != "all"].groupby("cls")[["ess_bulk_per_sweep_median",
                                                        "ess_tail_per_sweep_median"]]
               .median().round(4).to_dict(orient="index"))
    checks = dict(dc["checks"])
    checks["totals_error_trace_max"] = int(dc["totals_error"].max())
    checks["map_totals_error_max"] = cs["totals_error_max"]
    checks["ok"] = bool(checks["totals_max_abs"] == 0 and checks["count_min"] >= 0
                        and checks["stored_vs_traced_max_abs"] == 0.0
                        and checks["stored_U_vs_traced_max_abs"] == 0.0
                        and checks["totals_error_trace_max"] == 0
                        and checks["map_totals_error_max"] == 0)
    if not checks["ok"]:
        raise RuntimeError(f"{out}: a check of the stored states failed: {checks}")
    rb = dc["reburn"]

    # -- household sizes over the stored states -------------------------------------
    hall = np.flatnonzero(np.asarray(cls_all) == "hhsize")
    if not np.array_equal(np.asarray(names_all)[hall], unit.names[unit.cls == "hhsize"]):
        raise RuntimeError("the hhsize functionals differ between G_all and the traced ones")
    hh_draws = household_tables(ju, dc["hh_prior"], dc["samples"][:, :, hall])
    hh_cold = cold["households"]

    tab, mix_rows = cold["table"], cold["table"].to_dict(orient="records")
    summary = {
        "map_chains": {**cs, "note": "the cold joint chains at the rounded module-mean totals "
                                     "(U sampled; step 5's MAP chains held U at U-hat)"},
        "mixing": [r for r in mix_rows if r["cls"] != "hh_prior"],
        "mixing_hh_prior": [r for r in mix_rows if r["cls"] == "hh_prior"],
        "agreement": cold["agreement_table"].to_dict(orient="records"),
        "agreement_pass": cold["agreement"]["pass"], "agreement_n": cold["agreement"]["n"],
        "agreement_like_for_like": False,
        "agreement_note": "stage 2's moments are at U-hat, the joint chains vary U: the "
                          "agreement is not like-for-like (a reference only)",
        "draw_chains": {"draws": D, "draws_per_chain": Kst, "thin": args.thin,
                        "reburn": args.reburn, "sweeps": dc["sweeps"],
                        "store_sweeps": dc["store"], "batch": args.draw_batch,
                        "seconds_per_sweep_median_by_batch":
                            np.median(dc["seconds_c"] + dc["seconds_u"], axis=0).tolist(),
                        "seconds_per_sweep_c_median_by_batch":
                            np.median(dc["seconds_c"], axis=0).tolist(),
                        "seconds_per_sweep_u_median_by_batch":
                            np.median(dc["seconds_u"], axis=0).tolist(),
                        "acceptance": dc["acceptance"], "piles": dc["piles"],
                        "u_stats": dc["u_stats"],
                        "kernel_tables_megabytes": [k["megabytes"] if k else 0.0
                                                    for k in dc["kernel"]],
                        "warm": dc["warm"], "ess_per_sweep_median_over_draws": ess_med,
                        "adaptation": "U and the HMC adaptation (step size, metric) from cold "
                                      "chain d mod chains, frozen"},
        "reburn": {**rb, "share_crossing_after_reburn":
                   float(np.mean(np.asarray(rb["first_crossing"]) > args.reburn)),
                   "statistic": "max of the log target's and the prior 7+ households' first "
                                "crossings, per chain"},
        "checks": checks,
        "u_compare_cold": cold["u_compare"],
        "households": {
            "cold": {"prior_over_truth": hh_cold["prior"].reset_index().to_dict(orient="records"),
                     "posterior": hh_cold["posterior"].reset_index().to_dict(orient="records"),
                     **{k: hh_cold[k] for k in ("prior_7plus_ratio_sampled_U",
                                                "prior_7plus_ratio_U_hat",
                                                "posterior_7plus_ratio", "label_7plus")}},
            "draws": {"prior_over_truth":
                      hh_draws["prior"].reset_index().to_dict(orient="records"),
                      "posterior": hh_draws["posterior"].reset_index().to_dict(orient="records"),
                      **{k: hh_draws[k] for k in ("prior_7plus_ratio_sampled_U",
                                                  "prior_7plus_ratio_U_hat",
                                                  "posterior_7plus_ratio", "label_7plus")}}},
        "projected_draw_seconds": proj,
        "timings": {"map_chains": seconds_cold, "draw_chains": seconds_draws,
                    "draw_chains_setup": dc["seconds_setup"],
                    "draw_chains_sweeps": dc["seconds_sweeps"],
                    "draw_chains_trace": dc["seconds_trace"]}}

    lines = [f"step 5b phase 3 ({ARM_NAME}): {unit.name}, replicate {tag.get('replicate')}",
             (f"zone totals (rounded mean) {unit.N.tolist()}; atoms on the support "
              f"{unit.T0.shape[0]}; K = {ju.K}; tau {ju.tau:.4g}; kappa {unit.kappa:.1f}"),
             "",
             (f"== cold phase: {cs['chains']} chains ({cs['starts']}), {cs['burn']} adapting + "
              f"{cs['sweeps']} kept sweeps, wall {cs['wall']:.0f} s; seconds per sweep (median) "
              f"C {cs['seconds_per_sweep_c_median']:.3f}, U "
              f"{cs['seconds_per_sweep_u_median']:.3f}, total {cs['seconds_per_sweep_median']:.3f}"),
             f"   U (warm-up): {json.dumps(cs['u_stats_warmup'], default=float)}",
             f"   U (kept): {json.dumps(cs['u_stats_kept'], default=float)}",
             f"   C moves: {s5p.acceptance_text(cs['acceptance'])}",
             (f"   joint log target: R-hat {cs['log_target']['rhat']:.4f}; burn-in: first "
              f"crossings {cs['burn_in']['first_crossing']}; R-hat from sweep t: "
              + ", ".join(f"{t}: {r:.3f}" for t, r in cs["burn_in"]["rhat_from"].items())
              + f"; suggested burn-in {cs['burn_in']['suggested_burn']} (used {cs['burn']})"),
             "   mixing by class (ESS per sweep = ESS / (chains x kept sweeps)):",
             _table_text(tab),
             ("   U's posterior mean against U-hat / the fixed-covariance fit / 0: median |diff| "
              + ", ".join(f"{nm} {v['median_abs_diff_in_sd']:.2f} sd (corr {v['corr']:.3f})"
                          for nm, v in cold["u_compare"].items())),
             "",
             (f"== draw chains: {D} totals draws, re-burn {args.reburn}, {Kst} states "
              f"{args.thin} apart, batch {args.draw_batch}; wall {seconds_draws:.0f} s "
              f"(projected {proj:.0f})"),
             f"   U: {json.dumps(dc['u_stats'], default=float)}",
             (f"   re-burn (first crossing of each chain's own second-half median; max of the "
              f"log target's and the prior 7+'s): max {rb['max']}, median {rb['median']:.0f}, "
              f"share after the re-burn {summary['reburn']['share_crossing_after_reburn']:.3f}; "
              f"log target max {rb['log_target']['max']}, prior 7+ max {rb['prior_hh7']['max']}"),
             f"   checks: {json.dumps(checks, default=float)}",
             "",
             "== household sizes, summed over zones, over the truth",
             "   prior (N_b sum_i p_bi x_ij), cold chains (sampled_U) and at U-hat, 0, fixedcov:",
             s5p._indent(hh_cold["prior"].to_string(float_format=lambda v: f"{v:.4f}")),
             "   posterior (hhsize functionals of C), cold chains at the mean totals:",
             s5p._indent(hh_cold["posterior"].to_string(float_format=lambda v: f"{v:.4g}")),
             "   posterior, the stored states over the totals draws:",
             s5p._indent(hh_draws["posterior"].to_string(float_format=lambda v: f"{v:.4g}"))]
    write_text(out / "summary.txt", "\n".join(lines) + "\n")
    return {"samples": dc["samples"], "summary": summary,
            "npz": {"U_joint_mean": cold["U_mean"], "U_joint_sd": cold["U_sd"],
                    "U_draws_mean": dc["U"].mean(0), "U_hat": ju.starts["U_hat"],
                    "U_fixedcov": ju.starts["fixedcov"]}}


def log_unit(name: str, info: dict) -> None:
    from pmedm_vb.progress import logger

    mc = info["map_chains"]
    logger.info("%s %s: cold log target R-hat %.4f, re-burn max %d (used %d), U acceptance "
                "%.3f, checks %s, %.0fs, peak %.1f GB", ARM_NAME, name,
                mc["log_target"]["rhat"], info["reburn"]["max"],
                info["draw_chains"]["reburn"], info["draw_chains"]["u_stats"]["acceptance"],
                "ok" if info["checks"]["ok"] else "FAILED", info["seconds"], info["peak_gb"])


def fit_real_unit(unit_key: tuple, args) -> str:
    import step4c_joint as s4c
    import step4d_free_shares as s4d

    from pmedm_vb.progress import save_npz, write_text

    region_id, c, m, k = unit_key
    out = args.out / ARM / region_id / f"r{k}"
    if (out / "done.json").exists():
        return f"{region_id} r{k}: done"
    out.mkdir(parents=True, exist_ok=True)
    s = s4c._SHARED
    t0 = time.perf_counter()
    ju, parts = build_real(region_id, k, args)
    unit = ju.unit
    seconds_setup = time.perf_counter() - t0
    info0 = unit.info
    if (info0["c"], info0["tau_multiple"]) != (c, m):
        raise RuntimeError(f"{region_id} r{k}: the unit's pair differs from S's chosen pair")
    rep, fit, starts, res = parts["rep"], parts["fit"], parts["starts"], parts["res"]
    tag = s5r.unit_tag(info0, region_id, k)
    N_int = parts["N_int"]
    q = (N_int / N_int.sum())[:, None] * parts["p"].T
    b1 = s4d.write_scores(rep, res.r, q, tag, out)
    values = [f.objective for f in starts]
    write_text(out / "starts.csv", pd.DataFrame(
        [{**tag, **f.info(), "selected": f is fit} for f in starts]).to_csv(index=False))
    write_text(out / "fits.csv", pd.DataFrame(
        [{**tag, "model": "cut_fixed_shares_rounded", **res.info()}]).to_csv(index=False))

    fun = s["fun"]                                         # with hhsize (prepare_version2)
    G_all = fun.G.tocsr()[unit.keep]
    seed_base = [args.seed, s4c.SIM_INDEX["S"], rep.index, k, STEP5B3_TAG]
    t1 = time.perf_counter()
    run = run_unit(ju, args, out, tag, seed_base, G_all, parts["cols"], fun.cls, fun.names)
    t2 = time.perf_counter()
    b1_logdens = s4d.write_posterior(rep, run["samples"], tag, out)
    seconds_write = time.perf_counter() - t2

    mean, tcov, x, Sx = parts["totals_mean"], parts["totals_cov"], parts["x"], parts["Sx"]
    N_true = rep.true_pop.N.astype(float)
    sd = np.sqrt(np.clip(np.diag(tcov), 0.0, None))
    Nd = np.stack([d["N"] for d in unit.draws]).astype(float)
    save_npz(out / "map.npz", U=fit.U, shares=parts["shares"], totals_mean=mean,
             totals_cov=tcov, totals_int=N_int, x_direct=x, x_var=np.diag(Sx),
             shares_survey=rep.shares, shares_realized=res.shares, N_hat=rep.N_hat,
             N_true=N_true, Y=rep.draw.Y, var=rep.draw.var, N_draws=Nd, **run["npz"])

    def rel_rms(est):
        return float(np.sqrt(np.mean(((est - N_true) / N_true) ** 2)))

    sec = parts["seconds"]
    info = {**tag, "map_start": fit.start, "map_objective": fit.objective,
            "map_grad_max": fit.grad_max, "map_grad_max_U": fit.grad_max_U,
            "map_grad_max_psi": 0.0, "map_converged": fit.converged,
            "spread": max(values) - min(values),
            "evaluations_all_starts": sum(f.evaluations for f in starts),
            "b1_rms_z": b1, "b1_logdens": b1_logdens, "seconds_map": sec["map"],
            "realized_outer_iterations": 1, "realized_converged": bool(res.converged),
            "realized_share_change_units": float(np.abs(res.shares - N_int / N_int.sum()).max()
                                                 * rep.N_A),
            "conditional_converged": bool(res.converged), "conditional_gap": res.gap,
            "totals_rel_rms": {"map": rel_rms(mean), "survey": rel_rms(rep.N_A * rep.shares),
                               "realized_map": rel_rms(rep.N_A * res.shares),
                               "direct": rel_rms(x), "rounded": rel_rms(N_int)},
            "totals_posterior_sd_rel_mean": float(np.mean(sd / N_true)),
            "totals_draws_sd_rel_mean": float(np.mean(Nd.std(0, ddof=1) / N_true)),
            "draws": int(run["samples"].shape[0]),
            "seconds_posterior": time.perf_counter() - t1,
            "seconds_per_draw": (time.perf_counter() - t1) / max(run["samples"].shape[0], 1),
            # stage 2's at U-hat (the cold chains' reference; not like-for-like)
            "negative_variances": int(info0["stage2_negative_variances"]),
            "unit": {**info0, **ju.info},
            **run["summary"], "settings": settings(args)}
    info["timings"] = {"setup": seconds_setup, "setup_map": sec["map"],
                       "setup_realized_map": sec["realized"], "setup_stage2": sec["stage2"],
                       "setup_param_draws": sec["draws"], "setup_rhat_refits": sec["draws_rhat"],
                       "setup_fixedcov": sec["fixedcov"],
                       **info["timings"], "write_posterior": seconds_write}
    info["seconds"] = time.perf_counter() - t0
    info["peak_gb"] = s5r.peak_gb()
    write_text(out / "done.json", json.dumps(info, default=s5p._json_default))
    log_unit(f"{region_id} r{k}", info)
    return f"{region_id} r{k}"


def fit_synthetic_unit(name: str, Z: int, k: int, args) -> str:
    from pmedm_vb.latent.calibration import interval_stats
    from pmedm_vb.progress import save_npz, write_text

    out = args.out / ARM / name / f"r{k}"
    if (out / "done.json").exists():
        return f"{name} r{k}: done"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    ju, parts = build_synthetic(name, Z, k, args)
    unit = ju.unit
    seconds_setup = time.perf_counter() - t0
    tag = s5r.unit_tag(unit.info, name, k)
    write_text(out / "fits.csv", pd.DataFrame(
        [{**tag, "model": "synthetic_conditional", **parts["res"].info()}]).to_csv(index=False))
    G_all = sp.csr_matrix(parts["G_all"])[unit.keep]
    cls_all, names_all = parts["cls_all"], parts["names_all"]
    seed_base = [args.seed, Z, k, STEP5B3_TAG]
    t1 = time.perf_counter()
    run = run_unit(ju, args, out, tag, seed_base, G_all, parts["cols"], cls_all, names_all)
    samples = run["samples"]
    truth = np.asarray(sp.csr_matrix(parts["G_all"]).T @ np.asarray(parts["truth"], float).T).T
    st = interval_stats(samples, truth)
    frame = pd.DataFrame({"zone": np.repeat(np.arange(unit.Z), cls_all.size),
                          "cls": np.tile(cls_all, unit.Z),
                          "functional": np.tile(names_all, unit.Z), "truth": truth.ravel(),
                          **{key: np.asarray(v).ravel() for key, v in st.items()}})
    frame["width90_over_truth"] = np.where(frame["truth"] > 0,
                                           frame["width90"] / frame["truth"], np.nan)
    frame.assign(**tag).to_csv(out / "posterior.csv.gz", index=False)
    save_npz(out / "samples.npz", samples=samples, cls=cls_all, names=names_all)
    Nd = np.stack([d["N"] for d in unit.draws])
    # made-up totals module (module notes): the synthetic draws' generating noise
    N_mean = unit.N.astype(float)
    t_sd = 0.01 * N_mean.mean()
    save_npz(out / "map.npz", totals_int=unit.N, N_draws=Nd,
             N_true=np.asarray(parts["truth"]).sum(1), keep=unit.keep, totals_mean=N_mean,
             totals_cov=np.eye(unit.Z) * t_sd ** 2, **run["npz"])
    post = pd.DataFrame({"cls": np.tile(cls_all, unit.Z), "below_zero": st["below_zero"].ravel(),
                         "cover90": st["cover90"].ravel(), "cover50": st["cover50"].ravel()})
    info = {**tag, "draws": int(samples.shape[0]), "seconds_posterior": time.perf_counter() - t1,
            "unit": {**unit.info, **ju.info}, **run["summary"],
            "coverage": post.groupby("cls")[["cover50", "cover90", "below_zero"]].mean()
            .round(4).to_dict(orient="index"),
            "settings": settings(args)}
    info["timings"] = {"setup": seconds_setup, **info["timings"]}
    info["seconds"] = time.perf_counter() - t0
    info["peak_gb"] = s5r.peak_gb()
    write_text(out / "done.json", json.dumps(info, default=s5p._json_default))
    log_unit(f"{name} r{k}", info)
    return f"{name} r{k}"


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------


def main(argv=None) -> None:
    args = parse_args(argv)
    import numba

    from pmedm_vb.progress import logger, record_run, write_text

    numba.set_num_threads(min(args.threads, numba.config.NUMBA_NUM_THREADS))
    args.threads = numba.get_num_threads()
    logger.info("numba %s, %d threads (NUMBA_NUM_THREADS %d)", numba.__version__,
                numba.get_num_threads(), numba.config.NUMBA_NUM_THREADS)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.synthetic:
        if args.seed is None:
            args.seed = 0
        record_run(args.out, args)
        write_text(args.out / "settings.json", json.dumps(
            {**settings(args), "seed": args.seed, "draws": args.draws,
             "replicates": args.replicates}, indent=1, default=str))
        names = dict(s5r.SYNTHETIC)
        chosen = args.region or list(names)
        for name in chosen:
            if name not in names:
                raise SystemExit(f"--synthetic: no unit {name!r} (have {list(names)})")
        for k in range(args.replicates):
            for name in chosen:
                logger.info("%s %s", ARM_NAME, fit_synthetic_unit(name, names[name], k, args))
        return
    import step4c_joint as s4c
    import step4d_free_shares as s4d

    choice = json.loads((args.step4c / "choice.json").read_text())
    regions_all = [k.split("/", 1)[1] for k in choice if k.startswith("S/")]
    wanted = args.region or regions_all
    pending = [r for r in wanted if not all((args.out / ARM / r / f"r{k}" / "done.json").exists()
                                            for k in range(args.replicates))]
    for r in set(wanted) - set(pending):
        logger.info("%s %s: all %d replicates done", ARM_NAME, r, args.replicates)
    if not pending:
        return
    args.region = pending
    regions, chosen, choice = s4d.setup(args, settings(args))
    s4c._SHARED["choice"] = choice
    s5p.prepare_version2(s4c._SHARED, args)
    units = s4d.units_at_s_pairs(regions, chosen, choice, args.replicates)
    logger.info("%s: %d units at S's chosen pairs (%s)", ARM_NAME, len(units), ", ".join(chosen))
    for u in units:
        logger.info("%s unit %s", ARM_NAME, fit_real_unit(u, args))


if __name__ == "__main__":
    main()
