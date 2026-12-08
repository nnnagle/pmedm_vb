"""An oracle ``Σ`` from the survey redrawn with the truth fixed
(``PLAN_latent_step6.md`` version 27, §28 item 1).

**The oracle** (:func:`tract_oracle`). Per tract, the errors (published −
true) on its leaf rows over ``S`` redraws, ``E`` (``S × p``); their second
moment about the truth, ``C = E'E / S`` (not centred: the likelihood's mean
is the truth, so a bias belongs in it), shrunk toward its diagonal:
standardized by each row's root mean square, the Ledoit–Wolf intensity
(:func:`ledoit_wolf_shrinkage`) applied to the correlation toward the
identity, the scales put back. A row with every error 0 (a true zero) keeps
variance 0 and no correlation.

**Ledoit–Wolf** (:func:`ledoit_wolf_shrinkage`): Ledoit and Wolf (2004,
*J. Multivariate Anal.* 88, 365–411), as scikit-learn 1.9.1's
``ledoit_wolf_shrinkage`` computes it (checked against its source): for
uncentred ``X`` (``n × p``), ``S = X'X/n``, ``μ = tr S / p``, ``δ =
‖S − μI‖²_F / p``, ``β = (Σ_k ‖x_k‖⁴ / n − ‖S‖²_F) / (n p)``; the intensity
``min(β, δ) / δ`` (0 when ``β`` is 0), the estimate ``(1 − s) S + s μ I``.

**Into ``Σ``** (:func:`oracle_blocks`). In each tract's block of
:func:`~pmedm_vb.latent.stage2_sigma.sigma_blocks` (at the truth), the leaf
rows' entries are replaced by ``C + ω²I`` (with ``cross_table=False`` the
entries between different tables set to 0 first); the composition tables'
totals get ``KAPPA``'s inflation as there (``κ_j = KAPPA · u_j'Σ_g u_j`` on
the table's own block), and the rows that are not leaves stay as
``sigma_blocks`` carries them (uncorrelated, unobserved).
"""

from __future__ import annotations

import numpy as np

from pmedm_vb.latent.stage2_sigma import (
    COMPOSITION,
    KAPPA,
    StageSigma,
    composition_directions,
)
from pmedm_vb.latent.table_covariance import RowStructure


def ledoit_wolf_shrinkage(X: np.ndarray) -> float:
    """The Ledoit–Wolf intensity for uncentred ``X`` (``n × p``; module
    notes)."""
    X = np.asarray(X, float)
    n, p = X.shape
    if p == 1:
        return 0.0
    S = X.T @ X / n
    mu = np.trace(S) / p
    s2 = float(np.sum(S * S))
    delta = (s2 - 2.0 * mu * np.trace(S) + p * mu ** 2) / p
    x2 = np.sum(X * X, axis=1)
    beta = (float(np.sum(x2 ** 2)) / n - s2) / (n * p)
    beta = min(beta, delta)
    return 0.0 if beta == 0 else beta / delta


def tract_oracle(E: np.ndarray) -> tuple[np.ndarray, dict]:
    """``(C, info)``: the shrunk second moment of the errors ``E`` (``S × p``)
    about 0 (module notes); ``info``: the intensity, the rows with every error
    0, and the raw second moments' diagonal."""
    E = np.asarray(E, float)
    S = E.shape[0]
    raw = np.sum(E * E, axis=0) / S
    live = raw > 0
    C = np.zeros((E.shape[1], E.shape[1]))
    shrink = 0.0
    if live.any():
        scale = np.sqrt(raw[live])
        Z = E[:, live] / scale
        shrink = ledoit_wolf_shrinkage(Z)
        R = Z.T @ Z / S
        R = (1.0 - shrink) * R + shrink * np.eye(R.shape[0])     # μ = 1 (unit diagonal)
        C[np.ix_(live, live)] = R * np.outer(scale, scale)
    return C, {"shrinkage": float(shrink), "zero_rows": int((~live).sum()), "raw_diag": raw}


def tract_leaf_rows(rs: RowStructure, n_tracts: int) -> list:
    """Per tract, its leaves' rows of the full layout (in group order, then
    the group's leaf order)."""
    out = [[] for _ in range(n_tracts)]
    for g, (tract, _) in enumerate(rs.groups):
        out[int(tract)].extend(rs.leaf_rows[np.flatnonzero(rs.x_group == g)].tolist())
    return [np.asarray(r, int) for r in out]


def oracle_blocks(st: StageSigma, rs: RowStructure, oracle: list, omega2: float, *,
                  cross_table: bool = True, composition=COMPOSITION,
                  kappa: float = KAPPA) -> StageSigma:
    """``st`` with each tract's leaf entries from the oracle (module notes).
    ``oracle[t]``: ``(rows, C)``, tract ``t``'s leaf rows of the full layout
    and their covariance (:func:`tract_oracle`)."""
    composition = set(composition)
    blocks = []
    for t, (rows, S_t) in enumerate(st.blocks):
        rows = np.asarray(rows, int)
        o_rows, C = oracle[t]
        pos = {int(r): i for i, r in enumerate(rows)}
        here = np.array([pos.get(int(r), -1) for r in o_rows], int)
        if not np.array_equal(np.sort(o_rows[here >= 0]),
                              np.sort(rows[np.asarray(rs.is_leaf, bool)[rows]])):
            raise ValueError(f"tract {t}: the oracle's leaf rows are not the block's")
        ok = here >= 0
        idx, Cs = here[ok], C[np.ix_(ok, ok)]
        if not cross_table:
            tab = np.asarray(rs.row_table)[o_rows[ok]]
            Cs = np.where(tab[:, None] == tab[None, :], Cs, 0.0)
        S_new = S_t.copy()
        S_new[idx, :] = 0.0
        S_new[:, idx] = 0.0
        S_new[np.ix_(idx, idx)] = Cs + omega2 * np.eye(idx.size)
        for g, (tract, table) in enumerate(rs.groups):
            if int(tract) != t or table not in composition:
                continue
            xs = np.flatnonzero(rs.x_group == g)
            gi = np.array([pos[int(r)] for r in rs.leaf_rows[xs]], int)
            U = composition_directions(rs, xs)
            Sg = S_new[np.ix_(gi, gi)]
            k = kappa * np.einsum("ij,ik,kj->j", U, Sg, U)
            S_new[np.ix_(gi, gi)] = Sg + (U * k[None, :]) @ U.T
        blocks.append((rows, 0.5 * (S_new + S_new.T)))
    return StageSigma(blocks=blocks, reweighting=st.reweighting, leaf_var=st.leaf_var,
                      total_var=st.total_var)


__all__ = ["ledoit_wolf_shrinkage", "oracle_blocks", "tract_leaf_rows", "tract_oracle"]
