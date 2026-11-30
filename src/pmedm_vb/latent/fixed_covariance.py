"""``U`` given the totals with the Dirichlet-multinomial scatter covariance
held fixed: the estimating equation ``J(U)' S(U)⁻¹ (Y - m(U)) = U/τ²``, the
cut MAP's equation without the derivative of ``log det S(U)`` (derived here;
step 5's household-size diagnostics, ``experiments/latent/diagnose_fixed_covariance.py``).

The collapsed likelihood ``Y ~ N(m(U), S(U))``,
``S(U) = Σ + c_b T'(diag p - pp')T`` per zone, carries ``-½ log det S(U)``,
which rewards ``p`` with less mass on atoms that add much scatter variance
(small cells, households with many persons). Holding ``S`` fixed while ``U``
is fitted, then re-evaluating it, removes that incentive and keeps ``S`` as
the misfits' weights.

* :class:`FrozenCovarianceObjective` -- ``½ e(U)'S₀⁻¹e(U) + ‖U‖²/(2τ²)`` with
  ``S₀`` from a given evaluation; its gradient and Gauss–Newton Hessian.
* :func:`fit_fixed_covariance` -- the outer loop: ``S`` at the current ``U``,
  the inner fit from there (Gauss–Newton-preconditioned L-BFGS), a damped step
  (the step halves, down to 1/8, whenever the outer step grew), until ``U``
  moves by less than ``outer_tol``.
* :func:`fit_cut_U_fixed_covariance` -- the cut MAP of ``U`` (the start) and
  the fixed-covariance fit from it, returned as a
  :class:`~pmedm_vb.latent.free_shares.FreeShareFit` (``start =
  "fixedcov"``; ``grad_max`` = the estimating equation's largest residual).
* :func:`household_size_basis` -- ``g`` with standardized household-size
  indicator columns appended (every size but one).
"""

from __future__ import annotations

import time
from dataclasses import replace

import numpy as np

from pmedm_vb.latent.free_shares import FreeShareFit, FreeShareLikelihood, fit_cut_U
from pmedm_vb.latent.map_fit import _gn_lbfgs


class FrozenCovarianceObjective:
    """``½ e(U)'S₀⁻¹e(U) + ‖U‖²/(2τ²)`` with ``S₀`` the covariance of the
    evaluation ``ev0``; shares fixed at ``psi``."""

    def __init__(self, engine: FreeShareLikelihood, theta, tau: float, psi, ev0):
        self.engine, self.theta, self.tau = engine, np.asarray(theta, float), float(tau)
        self.psi, self.ev0 = np.asarray(psi, float), ev0
        self.shape = (engine.Z * engine.K,)
        self.evaluations = 0

    def _solve(self, x):
        ev0 = self.ev0
        return self.engine._solve(ev0.factors, ev0.X, ev0.K_factor, x)

    def value_grad(self, x):
        eng, ev0 = self.engine, self.ev0
        Z, C, K = eng.Z, eng.area.J_B, eng.K
        U = np.asarray(x, float).reshape(Z, K)
        p = eng.probabilities(self.theta, U)
        mu = eng.pairs.TuT @ eng.pairs.aggregate(p)
        e = eng.area.Y - (mu * ev0.n[None, :]).ravel()
        r = self._solve(e)
        A = eng.pairs.Tu @ r.reshape(C, Z)
        grad_ll = eng.covariance_with_h(p, eng.pairs.expand(ev0.n[None, :] * A))
        self.evaluations += 1
        prec = 1.0 / self.tau ** 2
        return (0.5 * float(e @ r) + 0.5 * prec * float(np.sum(U * U)),
                (-grad_ll + prec * U).ravel())

    def gn_hessian(self, x):
        eng = self.engine
        U = np.asarray(x, float).reshape(eng.Z, eng.K)
        ev = eng.evaluate(self.theta, U, self.psi, gradient=False)
        self.evaluations += 1
        J = eng.jacobian(ev)[:, :eng.Z * eng.K]
        info = J.T @ self._solve(J)
        info = 0.5 * (info + info.T)
        info[np.diag_indices_from(info)] += 1.0 / self.tau ** 2
        return info


def fit_fixed_covariance(engine: FreeShareLikelihood, theta, tau: float, psi, U0, *,
                         gtol: float = 1e-4, ftol: float = 1e-14, max_iter: int = 20000,
                         outer_tol: float = 1e-4, outer_max: int = 60) -> tuple[np.ndarray, dict]:
    """The outer loop (module notes); returns ``U`` and a record."""
    U = np.asarray(U0, float).copy()
    steps, omega, ok_inner, evaluations = [], 1.0, True, 0
    for it in range(outer_max):
        ev0 = engine.evaluate(theta, U, psi, gradient=False)
        obj = FrozenCovarianceObjective(engine, theta, tau, psi, ev0)
        x, _nit, ok, _msg = _gn_lbfgs(obj, U.ravel(), gtol, ftol, max_iter, [])
        evaluations += obj.evaluations
        ok_inner = ok_inner and bool(ok)
        delta = x.reshape(U.shape) - U
        step = float(np.abs(delta).max())
        if steps and step > steps[-1]:
            omega = max(omega / 2, 0.125)
        steps.append(step)
        if step < outer_tol:
            U = U + delta
            return U, {"outer_iterations": it + 1, "outer_converged": True,
                       "inner_converged": ok_inner, "outer_steps": steps, "damping": omega,
                       "evaluations": evaluations}
        U = U + omega * delta
    return U, {"outer_iterations": outer_max, "outer_converged": False,
               "inner_converged": ok_inner, "outer_steps": steps, "damping": omega,
               "evaluations": evaluations}


def equation_residual(engine: FreeShareLikelihood, theta, tau: float, psi, U) -> float:
    """Largest ``|J'S⁻¹(Y - m) - U/τ²|`` at ``U`` with ``S`` at ``U``."""
    ev = engine.evaluate(theta, U, psi, gradient=False)
    _, g = FrozenCovarianceObjective(engine, theta, tau, psi, ev).value_grad(np.ravel(U))
    return float(np.abs(g).max())


def fit_cut_U_fixed_covariance(engine: FreeShareLikelihood, theta, tau: float, psi, *,
                               gtol: float = 1e-4, max_iter: int = 20000,
                               outer_tol: float = 1e-4, outer_max: int = 60
                               ) -> tuple[FreeShareFit, list, dict]:
    """The cut MAP of ``U`` (two starts, :func:`fit_cut_U`), then the
    fixed-covariance fit from it. Returns the fixed-covariance fit (as a
    :class:`FreeShareFit`), the MAP's starts and the outer loop's record."""
    t0 = time.perf_counter()
    fit_map, starts = fit_cut_U(engine, theta, tau, psi, gtol=gtol, max_iter=max_iter)
    U, rec = fit_fixed_covariance(engine, theta, tau, psi, fit_map.U, gtol=gtol,
                                  max_iter=max_iter, outer_tol=outer_tol, outer_max=outer_max)
    ev = engine.evaluate(theta, U, psi, gradient=False)
    resid = equation_residual(engine, theta, tau, psi, U)
    prec = 1.0 / tau ** 2
    fit = replace(fit_map, x=U.ravel(), U=U, shares=ev.shares,
                  objective=float(-ev.loglik + 0.5 * prec * np.sum(U * U)),
                  loglik=float(ev.loglik), grad_max=resid, grad_max_U=resid,
                  iterations=rec["outer_iterations"], evaluations=rec["evaluations"],
                  converged=bool(rec["outer_converged"] and rec["inner_converged"]),
                  message=f"fixed covariance: {rec['outer_iterations']} outer loops, "
                          f"damping {rec['damping']}",
                  seconds=time.perf_counter() - t0, start="fixedcov", optimizer="fixedcov")
    rec = {**rec, "map_objective": fit_map.objective, "equation_residual": resid,
           "U_change_from_map": float(np.abs(U - fit_map.U).max())}
    return fit, starts, rec


def household_size_basis(G: np.ndarray, indicators: np.ndarray, labels: list[str],
                         weight: np.ndarray, drop: str = "size_2_to_3"
                         ) -> tuple[np.ndarray, list[str]]:
    """``[G, standardized size indicators]``: every size but ``drop`` (whose
    indicator the others and the group-quarters columns span), each centred
    and scaled with the base weights as the basis's own columns are."""
    q = np.asarray(weight, float) / np.sum(weight)
    cols, names = [], []
    for j, lab in enumerate(labels):
        if lab == drop:
            continue
        x = np.asarray(indicators[:, j], float)
        m = q @ x
        sd = np.sqrt(q @ (x - m) ** 2)
        cols.append((x - m) / sd)
        names.append(lab)
    return np.column_stack([np.asarray(G, float), *cols]), names
