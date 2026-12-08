"""The data-generating process and the moments for §29's component tests
(``PLAN_latent_step6.md`` version 29).

**DGP-A** (:func:`draw_truth_atoms`): SBG-M (``heldout_split.draw_truth_model``)
over **every atom**: ``U ~ N(0, τ²I)`` per block group (drawn first, as
there, so that the same generator gives the same ``U``), then per block
group ``p_b ∝ exp(log b + offset + G U_b)`` (:func:`atom_probabilities`,
computed here, not by the engine) and the Dirichlet-multinomial with
``α_b = κ (N_b / N_A) p_b``. Atoms off the support (log base ``-∞``) get no
mass.

**The Dirichlet-multinomial's moments** (:func:`dirmult_moments`, standard):
for ``x ~ DirMult(N, α p)``, ``E x = N p`` and
``Cov x = N (N + α)/(1 + α) (diag p − p p')``, so a functional ``g'x`` has mean
``N E_p g`` and variance ``N (N + α)/(1 + α) (E_p g² − (E_p g)²)``.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def atom_probabilities(log_base: np.ndarray, G: np.ndarray, U: np.ndarray) -> np.ndarray:
    """``(M, B)``: ``p_b ∝ exp(log_base + G U_b)`` (``log_base`` the atoms'
    log base plus any fixed offset; ``-∞`` off the support)."""
    log_base = np.asarray(log_base, float)
    eta = log_base[:, None] + np.asarray(G, float) @ np.asarray(U, float).T
    eta -= np.max(eta, axis=0)[None, :]
    p = np.exp(eta)
    p /= p.sum(axis=0)[None, :]
    return p


def draw_truth_atoms(log_base: np.ndarray, G: np.ndarray, tau: float, kappa: float,
                     N: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """DGP-A (module notes): ``(counts, U)``, counts ``(B, M)`` over every
    atom."""
    N = np.asarray(N, dtype=np.int64)
    G = np.asarray(G, float)
    N_A = float(N.sum())
    U = rng.normal(0.0, tau, size=(N.size, G.shape[1]))
    P = atom_probabilities(log_base, G, U)
    counts = np.zeros((N.size, P.shape[0]), dtype=np.int64)
    for b in range(N.size):
        if N[b] == 0:
            continue
        live = P[:, b] > 0
        g = np.zeros(P.shape[0])
        g[live] = rng.gamma(np.maximum(kappa * (N[b] / N_A) * P[live, b], 1e-300))
        total = g.sum()
        if not total > 0:
            raise ValueError(f"block group {b}: the Dirichlet draw underflowed")
        counts[b] = rng.multinomial(int(N[b]), g / total)
    return counts, U


def dirmult_moments(P: np.ndarray, N: np.ndarray, alpha: np.ndarray, G: sp.spmatrix
                    ) -> tuple[np.ndarray, np.ndarray]:
    """``(mean, var)`` (``B × F``) of the functionals ``G'x`` per block group
    for ``x_b ~ DirMult(N_b, α_b p_b)`` (module notes; ``P``: ``M × B``)."""
    G = sp.csr_matrix(G, dtype=float)
    Eg = np.asarray(G.T @ P).T
    E2 = np.asarray(G.multiply(G).T @ P).T
    N = np.asarray(N, float)
    alpha = np.asarray(alpha, float)
    factor = N * (N + alpha) / (1.0 + alpha)
    return N[:, None] * Eg, factor[:, None] * np.maximum(E2 - Eg ** 2, 0.0)


def gaussian_prior_draw(P: np.ndarray, n: np.ndarray, c: np.ndarray, rng: np.random.Generator
                        ) -> np.ndarray:
    """``(M, B)``: one draw of the model's Gaussian for the counts,
    ``x_b ~ N(n_b p_b, c_b (diag p_b − p_b p_b'))`` (the engine's prior given
    ``U`` and the shares; §29's (I) tests). Exact: with ``a = √p`` and
    ``ε ~ N(0, I)``, ``(diag a − p a')ε`` has covariance ``diag p − p p'``
    (``diag(a) a = p``, ``a'a = 1``; derived here). Each column sums to
    ``n_b``."""
    P = np.asarray(P, float)
    A = np.sqrt(P)
    E = rng.standard_normal(P.shape)
    dev = A * E - P * np.sum(A * E, axis=0)[None, :]
    return P * np.asarray(n, float)[None, :] + dev * np.sqrt(np.asarray(c, float))[None, :]


__all__ = ["atom_probabilities", "dirmult_moments", "draw_truth_atoms", "gaussian_prior_draw"]
