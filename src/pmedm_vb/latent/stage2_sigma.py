"""Stage 2's covariance at block-group scale (``PLAN_latent_step6.md``
version 17, §24 items 1–5): ``Σ`` dense per tract from B at the fitted mean,
and the totals module's covariance from the household module.

**The variance model** (:class:`VarianceModel`, §18–19, §24 item 2).
``f = aY + bY²`` per table, level and series (``leaves``, ``totals``),
fitted once to the published (or survey) pairs
(:func:`~pmedm_vb.latent.variance_function.fit_variance_function`). At a
fitted mean ``m̂`` over the stacked rows, a leaf's variance is
``f_leaves(max(m̂, 1))`` and an area's table total's ``f_totals(max(m̂_total,
1))``, ``m̂_total`` the sum of the area's default leaves of the table; a
series without a fit keeps its published (floored) variance.

**``Σ`` per tract** (:func:`sigma_blocks`, §24 items 1–3). B with totals
(:func:`~pmedm_vb.latent.table_covariance.total_precisions`, ``ω²`` on the
targets, the table totals clipped) gives each group's leaf precision
``P_g``; ``Σ_g = P_g⁻¹``. A composition-only table's group adds
``U diag(κ_j) U'`` (``U`` its areas' totals, ``κ_j = KAPPA · u_j'Σ_g u_j``):
a large finite variance along its totals in place of ``τ → ∞`` (derived
here: the likelihood then differs from the limit by ``O(1/KAPPA)`` and a
constant). The rows that are not leaves (subtotals, the core tract rows,
rows ``row_structure`` dropped) are carried uncorrelated at
``UNOBSERVED · max(v, 1)`` (``v`` the row's published floored variance):
"not observed" by the same device, with the layout of the stacked rows kept.

**The totals module's covariance** (:func:`totals_covariance`, §24 item 4,
§12 item 2): per tract the household module
(:func:`~pmedm_vb.latent.table_covariance.household_module`) over its block
groups' household totals at ``f_households,bg(max(x̂_b, 1))``, the tract's
at ``f_households,tract(max(Σ x̂_b, 1))``, clipped (a level without a
fitted function keeps the published variances); plus the group
quarters' split, ``share_b share_b' v_gq,t`` within tract ``t``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve

from pmedm_vb.latent.table_covariance import (
    HouseholdModule,
    RowStructure,
    TotalReweighting,
    household_module,
    total_precisions,
)
from pmedm_vb.latent.variance_function import VarianceFunction, fit_variance_function

COMPOSITION = ("B03002", "B19001", "B25003")
HOUSEHOLDS = "B25003"
GQ = "B26001"
CLIP = 0.05
KAPPA = 1e4
UNOBSERVED = 1e4


def leaf_sums(rs: RowStructure, values: np.ndarray) -> dict:
    """``(level, area, table) ->`` the sum of the area's default leaves of the
    table (per block group for block-group tables; per tract for every
    table)."""
    frame = pd.DataFrame({"level": rs.x_level, "area": rs.x_area, "table": rs.x_table,
                          "tract": rs.row_tract[rs.leaf_rows],
                          "value": np.asarray(values, float)[rs.leaf_rows]})
    out = {}
    bg = frame[frame["level"] == "block group"]
    for (a, t), s in bg.groupby(["area", "table"])["value"].sum().items():
        out[("block group", int(a), str(t))] = float(s)
    for (a, t), s in frame.groupby(["tract", "table"])["value"].sum().items():
        out[("tract", int(a), str(t))] = float(s)
    return out


def fit_series(rs: RowStructure, Y: np.ndarray, v: np.ndarray, est: dict, var: dict) -> dict:
    """``(table, level, series) -> VarianceFunction | None``: the leaves'
    pairs per table and level, and the published totals' (``est``, ``var``
    keyed ``(level, area, table)``)."""
    fits = {}
    for table in np.unique(rs.x_table):
        mask = rs.x_table == table
        level = str(rs.x_level[mask][0])
        rows = rs.leaf_rows[mask]
        fits[(str(table), level, "leaves")] = fit_variance_function(Y[rows], v[rows])
    keys = pd.DataFrame([(k[0], k[2], est[k], var[k]) for k in est if k in var],
                        columns=["level", "table", "Y", "v"])
    for (level, table), sub in keys.groupby(["level", "table"]):
        fits[(str(table), str(level), "totals")] = fit_variance_function(sub["Y"], sub["v"])
    return fits


@dataclass
class VarianceModel:
    """The fitted variance functions and the fallbacks (module notes)."""

    rs: RowStructure
    fits: dict                     # (table, level, series) -> VarianceFunction | None
    leaf_fallback: np.ndarray      # (n_rows,) published (floored) variances
    total_fallback: dict           # (level, area, table) -> published total's variance

    def function(self, table: str, level: str, series: str) -> VarianceFunction | None:
        return self.fits.get((table, level, series))

    def leaf_variances(self, m: np.ndarray) -> np.ndarray:
        """``(n_rows,)``: ``f_leaves(max(m, 1))`` on the leaves; every other
        row (and a series without a fit) its fallback."""
        rs, m = self.rs, np.asarray(m, float)
        out = np.asarray(self.leaf_fallback, float).copy()
        for table in np.unique(rs.x_table):
            mask = rs.x_table == table
            f = self.function(str(table), str(rs.x_level[mask][0]), "leaves")
            if f is None:
                continue
            rows = rs.leaf_rows[mask]
            vals = f(np.maximum(m[rows], 1.0))
            out[rows] = np.where(vals > 0, vals, out[rows])
        return out

    def total_variances(self, m: np.ndarray) -> dict:
        """``(level, area, table) ->`` ``f_totals(max(m̂_total, 1))`` for every
        published total; without a fit, the published variance."""
        sums = leaf_sums(self.rs, m)
        out = dict(self.total_fallback)
        for k in out:
            f = self.function(k[2], k[0], "totals")
            if f is None or k not in sums:
                continue
            val = float(f(np.array([max(sums[k], 1.0)]))[0])
            if val > 0:
                out[k] = val
        return out


def variance_model(rs: RowStructure, Y: np.ndarray, v: np.ndarray, total_est: dict,
                   total_var: dict) -> VarianceModel:
    """Fit the variance functions to ``(Y, v)`` (stacked rows, ``v`` floored)
    and the published totals."""
    return VarianceModel(rs=rs, fits=fit_series(rs, np.asarray(Y, float), np.asarray(v, float),
                                                total_est, total_var),
                         leaf_fallback=np.asarray(v, float).copy(),
                         total_fallback=dict(total_var))


def composition_directions(rs: RowStructure, xs: np.ndarray) -> np.ndarray:
    """``U`` (``xs.size × areas``) of a group: each block group's total for a
    block-group table, the tract's for a tract-only table (as
    :func:`~pmedm_vb.latent.table_covariance.total_targets`)."""
    areas = rs.x_area[xs]
    if np.all(rs.x_level[xs] == "block group"):
        bgs = np.unique(areas)
        return (areas[:, None] == bgs[None, :]).astype(float)
    return np.ones((xs.size, 1))


@dataclass
class StageSigma:
    """``Σ`` per tract over the full layout's rows and B's report."""

    blocks: list                   # per tract: (full rows in local order, dense Σ_tt)
    reweighting: TotalReweighting  # B (unprojected precisions), its table and clips
    leaf_var: np.ndarray           # (n_rows,) the leaves' targets before ω²
    total_var: dict                # the totals' targets before ω² and clipping

    def for_area(self, full_rows_per_tract: list) -> list:
        """The blocks restricted to an area's rows (``full_rows_per_tract[t]``:
        the full layout's rows of the area's tract ``t`` in its local order),
        a marginal of ``Σ``."""
        out = []
        for (rows, S), want in zip(self.blocks, full_rows_per_tract):
            pos = {int(r): i for i, r in enumerate(rows)}
            idx = np.array([pos[int(r)] for r in want], int)
            out.append(S[np.ix_(idx, idx)])
        return out


def sigma_blocks(rs: RowStructure, model: VarianceModel, m: np.ndarray, tract_rows: list, *,
                 omega2: float, composition=COMPOSITION, clip: float | None = CLIP,
                 kappa: float = KAPPA, unobserved: float = UNOBSERVED, **kw) -> StageSigma:
    """``Σ`` per tract at the fitted mean ``m`` (module notes).
    ``tract_rows[t]``: tract ``t``'s rows of the full layout in its local
    order."""
    v_leaf = model.leaf_variances(m)
    v_tot = model.total_variances(m)
    rw = total_precisions(rs, v_leaf, v_tot, tract_cells=False, composition=(), omega2=omega2,
                          clip=clip, **kw)
    composition = set(composition)
    cov = {}
    for (xs, P), (tract, table) in zip(rw.precision_x, rs.groups):
        S = cho_solve(cho_factor(P, lower=True), np.eye(xs.size))
        S = 0.5 * (S + S.T)
        if table in composition:
            U = composition_directions(rs, xs)
            k = kappa * np.einsum("ij,ik,kj->j", U, S, U)
            S = S + (U * k[None, :]) @ U.T
        for i, x in enumerate(xs):
            cov[int(rs.leaf_rows[x])] = (int(tract), xs, i, S)
    floor_v = np.maximum(np.asarray(model.leaf_fallback, float), 1.0)
    blocks = []
    for t, rows in enumerate(tract_rows):
        rows = np.asarray(rows, int)
        n = rows.size
        S_t = np.zeros((n, n))
        pos = {int(r): i for i, r in enumerate(rows)}
        done = set()
        for i, r in enumerate(rows):
            r = int(r)
            if r not in cov:
                S_t[i, i] = unobserved * floor_v[r]
                continue
            tract, xs, _, S = cov[r]
            if tract != t:
                raise AssertionError("a leaf row in another tract's layout")
            key = id(S)
            if key in done:
                continue
            done.add(key)
            lr = rs.leaf_rows[xs]
            here = np.array([pos.get(int(x), -1) for x in lr])
            ok = here >= 0
            S_t[np.ix_(here[ok], here[ok])] = S[np.ix_(ok, ok)]
        blocks.append((rows, S_t))
    return StageSigma(blocks=blocks, reweighting=rw, leaf_var=v_leaf, total_var=v_tot)


def totals_covariance(model: VarianceModel, x_households: np.ndarray, gq_share: np.ndarray,
                      gq_var_tract: np.ndarray, bg_tract: np.ndarray, keep: np.ndarray, *,
                      omega2: float, clip: float | None = CLIP, **kw
                      ) -> tuple[np.ndarray, HouseholdModule, np.ndarray, np.ndarray]:
    """The totals module's covariance over the kept block groups (module
    notes): ``x_households`` the fitted (or published) household totals per
    block group, ``gq_share`` each block group's share of its tract's group
    quarters, ``gq_var_tract`` the tract totals' variances. Returns ``Sx``
    (kept × kept), the household module and the block-group and tract
    household variances used."""
    bg_tract, keep = np.asarray(bg_tract), np.asarray(keep, bool)
    n_tracts = int(bg_tract.max()) + 1
    xh = np.maximum(np.asarray(x_households, float), 1.0)
    f_bg = model.function(HOUSEHOLDS, "block group", "totals")
    f_tr = model.function(HOUSEHOLDS, "tract", "totals")
    fb = model.total_fallback
    v_bg = f_bg(xh) if f_bg is not None else np.array(
        [fb.get(("block group", b, HOUSEHOLDS), np.nan) for b in range(xh.size)])
    hh_tract = np.bincount(bg_tract[keep], weights=xh[keep], minlength=n_tracts)
    v_tr = f_tr(np.maximum(hh_tract, 1.0)) if f_tr is not None else np.array(
        [fb.get(("tract", t, HOUSEHOLDS), np.nan) for t in range(n_tracts)])
    hm = household_module(v_bg, v_tr, bg_tract, keep, omega2=omega2, clip=clip, **kw)
    B = bg_tract.size
    Sx = np.zeros((B, B))
    for _, b, P in hm.blocks:
        Sx[np.ix_(b, b)] = cho_solve(cho_factor(P, lower=True), np.eye(b.size))
    share = np.asarray(gq_share, float)
    gv = np.asarray(gq_var_tract, float)
    same = bg_tract[:, None] == bg_tract[None, :]
    Sx += np.where(same, np.outer(share, share) * gv[bg_tract][:, None], 0.0)
    Sx = 0.5 * (Sx + Sx.T)
    return Sx[np.ix_(keep, keep)], hm, v_bg, v_tr


__all__ = [
    "CLIP",
    "COMPOSITION",
    "GQ",
    "HOUSEHOLDS",
    "KAPPA",
    "UNOBSERVED",
    "StageSigma",
    "VarianceModel",
    "composition_directions",
    "fit_series",
    "leaf_sums",
    "sigma_blocks",
    "totals_covariance",
    "variance_model",
]
