"""Step 4e of the latent-population PMEDM: the cut arm FScut
(``PLAN_latent_step4e.md`` version 1; model ``MODEL_latent_v5_draft.md`` §7).

    python experiments/latent/step4e_cut.py --config experiments/embed/stage1_v2.json \
        --regions experiments/latent/regions_tn.json \
        --run $PMEDM_VB_RUNS/embed/stage1_v2/d16_g0.5_r0.01 \
        --step1 $PMEDM_VB_RUNS/latent/step1_sigma --step3 $PMEDM_VB_RUNS/latent/step3 \
        --step3b $PMEDM_VB_RUNS/latent/step3b --step4 $PMEDM_VB_RUNS/latent/step4 \
        --step4c $PMEDM_VB_RUNS/latent/step4c --out $PMEDM_VB_RUNS/latent/step4e \
        --workers 16 --threads 1
    python experiments/latent/collect_step4e.py --root $PMEDM_VB_RUNS/latent/step4e \
        --step4d $PMEDM_VB_RUNS/latent/step4d --step4c $PMEDM_VB_RUNS/latent/step4c

**Design** (§2): as step 4d's arm FS (S's data built by step 4c's
``Replicate``, step 4c's pair for S in each region, all replicates, 200
draws, from scratch), with the cut form of model version 5:

* **totals module:** each zone's direct unit total ``x_b`` (the sum of its
  fitted ``unit_type:*`` cells) and its variance from S's ``Σ̂`` block (the
  cells' block summed, plus their zero-cell floors; zones independent), then
  Gaussian conditioning on ``Σ_b N_b = N_A``
  (:func:`~pmedm_vb.latent.free_shares.cut_totals`);
* **U given the totals:** the MAP of ``U`` with the shares fixed at the
  module's mean (two starts at ``U = 0``, ``gn`` and ``m10``; the lower),
  and its Laplace approximation;
* **realized MAP:** the conditional PMEDM with the zone totals fixed at the
  module's mean (:func:`~pmedm_vb.latent.free_shares.solve_conditional_fixed_shares`);
* **posterior:** for each draw, totals from the module, ``U`` from its
  Laplace approximation, each zone's functionals conditioned on ``Y`` given
  its total (:func:`~pmedm_vb.latent.free_shares.cut_posterior_samples`).

Writes step 4d's unit files under ``<out>/FScut/<region>/r<k>/``; finished
units are skipped. Runs offline (``PMEDM_VB_OFFLINE=1`` unless set).

**Step 5c** (``PLAN_latent_step5c.md``): ``--simulation Scal_r`` fits the
same arm on S-calR (step 4c's ``Replicate("Scal_r")``: S's seeds and S's
chosen pair, the calibrated sample, the replicate-weight covariance of rank
at most 80) as the arm ``FScut_r`` (``<out>/FScut_r/<region>/r<k>/``; use its
own ``--out``). ``--sigma-shrink λ`` (step 5c §8) shrinks S-calR's replicate
covariance toward its diagonal, ``(1 - λ) LL' + λ diag(v)``
(:class:`~pmedm_vb.latent.calibration.ReplicateSigma`), as the arm
``FScut_r_s<λ>``; every unit's ``done.json`` records the direct check
``e'Σ⁻¹e / dim`` (:func:`direct_check`). The totals module takes the covariance of the direct totals
from the replicate factor (:func:`direct_unit_totals`); calibrated totals
already sum to ``N_A``, and :func:`~pmedm_vb.latent.free_shares.cut_totals`'s
guard passes them unchanged. Collected with
``collect_step4e.py --arm FScut_r``.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

import step4c_joint as s4c
import step4d_free_shares as s4d
from pmedm_vb.latent.free_shares import (
    cut_posterior_samples,
    cut_totals,
    fit_cut_U,
    free_share_engine,
    shares_to_psi,
    solve_conditional_fixed_shares,
)
from pmedm_vb.latent.overdispersed import dirmult_phi
from pmedm_vb.latent.region_reference import zone_log_bases
from pmedm_vb.progress import logger, save_npz, write_text

ARM = "FScut"
#: The arm's name by simulation (``--simulation``): S's is step 4e's.
ARMS = {"S": "FScut", "Scal_r": "FScut_r"}
#: Tag of the posterior draws' seed, apart from steps 4c and 4d.
CUT_TAG = 4005
_SHARED = s4c._SHARED


def direct_unit_totals(rep) -> tuple[np.ndarray, np.ndarray]:
    """``x`` (each zone's direct unit total) and its covariance: diagonal for
    simulation S (each zone sampled on its own; its ``Σ̂`` blocks), full for
    S-calR (step 5c: ``Lx Lx'`` with ``Lx`` the replicate factor's unit-type
    rows summed per zone, plus the cells' zero-cell floors on the diagonal)."""
    cells = np.array([j for j, name in enumerate(rep.pA.cells) if name.startswith("unit_type:")])
    if cells.size == 0:
        raise ValueError("no unit_type cells among the fitted cells")
    draw = rep.draw
    x = draw.Y[:, cells].sum(axis=1)
    if draw.blocks is not None:
        v = (np.array([B[np.ix_(cells, cells)].sum() for B in draw.blocks])
             + draw.floor[:, cells].sum(axis=1))
        return x, np.diag(v)
    if draw.factor is not None:
        Z = draw.Y.shape[0]
        Lx = draw.factor[cells[:, None] * Z + np.arange(Z)[None, :]].sum(axis=0)    # (Z, R)
        return x, Lx @ Lx.T + np.diag(draw.floor[:, cells].sum(axis=1))
    raise ValueError("the totals module expects simulation S's per-zone covariance blocks "
                     "or S-calR's replicate factor")


#: Shrinkages at which the direct check is reported (step 5c §8).
CHECK_SHRINKS = (0.0, 0.5, 1.0)


def direct_check(rep) -> dict:
    """Step 5c §8's direct check: with the survey error of the fitted cells
    ``e = Y - T'C`` (stacked: cell-major, zone fastest; ``C`` the realized
    population), ``e'Σ_λ⁻¹e / dim`` for S-calR's covariance shrunk by each
    ``λ`` in :data:`CHECK_SHRINKS` (``ω²`` and the floor included), and for
    ``ω² I`` plus the floor alone. About 1 if ``Σ_λ`` describes the error."""
    from pmedm_vb.latent.calibration import ReplicateSigma

    nA = len(rep.pA.cells)
    e = (rep.draw.Y[:, :nA] - rep.true_pop.Y[:, :nA]).T.ravel()
    sig = rep.sigma
    L = rep.draw.factor
    floor = rep.draw.floor[:, :nA].T.ravel()
    out = {"dim": int(e.size)}
    for lam in CHECK_SHRINKS:
        S = ReplicateSigma(L, floor, sig.prior_var, shrink=lam).to_dense()
        out[f"lambda_{lam:g}"] = float(e @ np.linalg.solve(S, e)) / e.size
    out["omega_only"] = float(np.sum(e * e / (floor + sig.prior_var))) / e.size
    return out


def totals_record(x: np.ndarray, Sx: np.ndarray, N_A: float) -> dict:
    """What the totals module saw (step 5c): the direct totals' sum against
    ``N_A``, ``1'Sx 1`` against ``trace Sx`` and whether
    :func:`~pmedm_vb.latent.free_shares.cut_totals`'s guard applied."""
    from pmedm_vb.latent.free_shares import CUT_TOTALS_REL_TOL

    V, tr = float(np.sum(Sx)), float(np.trace(Sx))
    return {"sum_minus_N_A": float(np.sum(x) - N_A), "var_of_sum": V, "trace": tr,
            "guard": bool(V <= CUT_TOTALS_REL_TOL * max(tr, 1e-300))}


def arm_name(args) -> str:
    """The arm: step 4e's ``FScut`` (S), ``FScut_r`` (S-calR), or
    ``FScut_r_s<λ>`` (S-calR, shrunk covariance; step 5c §8)."""
    sim = getattr(args, "simulation", "S")
    lam = getattr(args, "sigma_shrink", 0.0)
    return ARMS[sim] + (f"_s{lam:g}" if lam else "")


def fit_unit(unit: tuple) -> str:
    region_id, c, m, k = unit
    s, args = _SHARED, _SHARED["args"]
    sim = getattr(args, "simulation", "S")
    arm = arm_name(args)
    out = args.out / arm / region_id / f"r{k}"
    if (out / "done.json").exists():
        return f"{region_id} r{k}: done"
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    rep = s4c.Replicate(sim, region_id, k)           # S's (or S-calR's) data, S's seeds
    kappa = c * rep.n_A
    tau = m * s["tau_ref_g"]
    x, Sx = direct_unit_totals(rep)
    mean, cov = cut_totals(x, Sx, rep.N_A)
    if not np.all(mean > 0):
        raise ValueError(f"{region_id} r{k}: the totals module gave a non-positive total")
    shares = mean / rep.N_A
    psi = shares_to_psi(shares)
    engine = free_share_engine(rep.area, s["H"], rep.ref["theta"], s["G"],
                               zone_log_bases(rep.ref["logb"], rep.ref["zone"], rep.Z, s4c.MODE),
                               s["pairs"], rep.N_A, kappa)
    fit, starts = fit_cut_U(engine, rep.theta0, tau, psi, gtol=args.map_gtol,
                            max_iter=args.map_max_iter)
    seconds_map = time.perf_counter() - t0
    phi = dirmult_phi(rep.N_A, kappa)
    p = engine.probabilities(rep.theta0, fit.U)                           # (M, Z)
    res = solve_conditional_fixed_shares(s["X"]["A"], p, shares, rep.N_A, rep.N_A / phi,
                                         rep.pA.inputs.targets(), rep.sigma_dense,
                                         tol=args.cond_tol, max_iter=args.cond_max_iter)
    q = shares[:, None] * p.T
    tag = {"simulation": arm, "region": region_id, "replicate": k, "c": c, "phase": "final",
           "tau_multiple": m, "tau": tau, "kappa": kappa, "phi": phi}
    b1 = s4d.write_scores(rep, res.r, q, tag, out)
    values = [f.objective for f in starts]
    write_text(out / "starts.csv", pd.DataFrame(
        [{**tag, **f.info(), "selected": f is fit} for f in starts]).to_csv(index=False))
    write_text(out / "fits.csv", pd.DataFrame(
        [{**tag, "model": "cut_fixed_shares", **res.info()}]).to_csv(index=False))

    t1 = time.perf_counter()
    post_rng = np.random.default_rng([args.seed, s4c.SIM_INDEX["S"], rep.index, k, 2,
                                      int(round(m * 1000)), int(round(kappa)), CUT_TAG])
    sample = cut_posterior_samples(engine, rep.theta0, fit, mean, cov, s["fun"], s["X"]["A"],
                                   args.draws, post_rng)
    b1_logdens = s4d.write_posterior(rep, sample.samples, tag, out)

    N_true = rep.true_pop.N.astype(float)
    sd = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    save_npz(out / "map.npz", U=fit.U, shares=shares, totals_mean=mean, totals_cov=cov,
             x_direct=x, x_var=np.diag(Sx), shares_survey=rep.shares,
             shares_realized=res.shares, N_hat=rep.N_hat, N_true=N_true, Y=rep.draw.Y,
             var=rep.draw.var)

    def rel_rms(est):
        return float(np.sqrt(np.mean(((est - N_true) / N_true) ** 2)))

    info = {**tag, "map_start": fit.start, "map_objective": fit.objective,
            "map_grad_max": fit.grad_max, "map_grad_max_U": fit.grad_max_U,
            "map_grad_max_psi": 0.0, "map_converged": fit.converged,
            "spread": max(values) - min(values),
            "evaluations_all_starts": sum(f.evaluations for f in starts),
            "b1_rms_z": b1, "b1_logdens": b1_logdens, "seconds_map": seconds_map,
            "realized_outer_iterations": 1, "realized_converged": bool(res.converged),
            "realized_share_change_units": float(np.abs(res.shares - shares).max() * rep.N_A),
            "conditional_converged": bool(res.converged), "conditional_gap": res.gap,
            "totals_rel_rms": {"map": rel_rms(mean), "survey": rel_rms(rep.N_A * rep.shares),
                               "realized_map": rel_rms(rep.N_A * res.shares),
                               "direct": rel_rms(x)},
            "totals_posterior_sd_rel_mean": float(np.mean(sd / N_true)),
            "draws": args.draws, "seconds_posterior": time.perf_counter() - t1,
            "seconds_per_draw": sample.seconds_per_draw,
            "negative_variances": sample.negative_variances,
            "seconds": time.perf_counter() - t0, "peak_gb": s4c.peak_gb()}
    if sim != "S":      # S-calR: the draw's raking diagnostics and the totals module's case
        info["calibration"] = rep.draw.info
        info["totals_module"] = totals_record(x, Sx, rep.N_A)
        info["sigma_shrink"] = float(getattr(args, "sigma_shrink", 0.0))
        info["direct_check"] = direct_check(rep)
    write_text(out / "done.json", json.dumps(info, default=float))
    logger.info("%s %s r%d: B1 log density %.1f, totals rel. RMS module %.4f, %.0fs",
                arm, region_id, k, b1_logdens, info["totals_rel_rms"]["map"], info["seconds"])
    return f"{region_id} r{k}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    s4d.common_arguments(parser)
    parser.add_argument("--simulation", default="S", choices=list(ARMS),
                        help="S (step 4e) or Scal_r (step 5c's S-calR; arm FScut_r)")
    parser.add_argument("--sigma-shrink", type=float, default=0.0,
                        help="Scal_r only: shrink the replicate covariance toward its diagonal, "
                             "(1 - λ) LL' + λ diag(v), λ in [0, 1] (step 5c §8; arm FScut_r_s<λ>)")
    args = parser.parse_args()
    if args.sigma_shrink and args.simulation != "Scal_r":
        parser.error("--sigma-shrink applies to --simulation Scal_r only")
    if not 0.0 <= args.sigma_shrink <= 1.0:
        parser.error("--sigma-shrink must be in [0, 1]")
    arm = arm_name(args)
    totals = ("unit_type cells + N_A, Gaussian conditioning, zones independent"
              if args.simulation == "S" else
              "unit_type cells + N_A, Gaussian conditioning, covariance from the replicate "
              "factor; guard: sum already N_A -> x unchanged, covariance projected")
    regions, chosen, choice = s4d.setup(args, {
        "arm": arm, "simulation": args.simulation, "sigma_shrink": args.sigma_shrink,
        "cut_tag": CUT_TAG,
        "map_starts": ["zero_gn", "zero_m10"], "totals_module": totals})
    units = s4d.units_at_s_pairs(regions, chosen, choice, args.replicates)
    logger.info("%s: %d units at S's chosen pairs (simulation %s)", arm, len(units),
                args.simulation)
    s4c.run_units(fit_unit, units, args)


if __name__ == "__main__":
    main()
