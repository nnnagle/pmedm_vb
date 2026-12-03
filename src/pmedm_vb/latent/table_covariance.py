"""Step 6's covariance check (``PLAN_latent_step6.md`` versions 5–6, §§13–14):
the rows of a block-group problem as leaves and aggregates, the
maximum-determinant reweighting B, and the direct and score checks.

**Rows as leaves and aggregates** (:func:`row_structure`). A problem's
stacked rows ``[vec(Y_T); vec(Y_B)]`` (cell-major, area fastest). The
*leaves* ``x`` are the block-group rows of non-subtotal cells and the tract
rows of non-subtotal cells published at tract only. Every other row is an
aggregate ``a'x``: a block group's subtotal (its leaves under it), a tract
cell also published by block group (its block groups' cells summed), a tract
subtotal. ``K`` (rows × leaves) holds each row as a sum of leaves. A subtotal
that is not exactly the sum of its leaves (``TreeLine.additive`` false, or a
subtotal above one) is *dropped*, as is any row whose sum repeats a leaf's or
an earlier row's. Leaves and aggregates fall in groups (tract, table): an
aggregate never crosses one.

**B** (:func:`maxdet_weights`; derived here, the determinant-maximization
setting of Vandenberghe, Boyd and Wu 1998, from memory). Per group, with
leaf variances ``v_x`` and aggregate variances ``v_a`` (rows ``a_j`` of
``A``), the ``Σ_x`` of largest determinant with ``diag Σ_x = v_x`` and
``a_j'Σ_x a_j = v_a,j`` has ``Σ_x⁻¹ = P = diag(μ) + A' diag(ν) A``; ``(μ, ν)``
minimize the convex dual ``−log det P + μ'v_x + ν'v_a``, whose gradient is
``(v_x − diag P⁻¹, v_a − diag(A P⁻¹ A'))`` and Hessian ``(b_i'P⁻¹b_j)²``
(``b`` the unit vectors and the ``a_j``); Newton from ``μ = 1/v_x``,
``ν = 0``. **The diagonal form:** with ``Σ_s = diag(1/μ on leaf rows, 1/ν on
aggregate rows, ∞ on dropped rows)``, ``K'Σ_s⁻¹K = P``, and by Woodbury the
likelihood of the rows under ``Σ_s + KCK'`` equals that of the leaves under
``Σ_x + C`` up to a constant (§14). It needs ``μ, ν > 0``.

**Targets** (:func:`group_targets`): from ``Σ_0 = diag(v − s) + (4/80) LL'``
over a group's leaves (``v`` the floored variance, ``s = (4/80) Σ_r l_r²`` its
replicate part), which matches every leaf's variance and gives each
aggregate ``Σ_{k∈a}(v_k − s_k) + (4/80)‖a'L‖²``; with ``ω²``, ``Σ_0 + ω² I``.

**Checks** (:func:`score_check`, :func:`direct_check`), ``e`` the survey
error against the truth over the stacked rows, ``Σ`` given per tract
(:class:`TractCovariance`): ``e'Σ⁻¹e / dim``, and for directions
``a = K a_x`` (each leaf; each area's table total) the score ratio
``(a'Σ⁻¹e)² / (a'Σ⁻¹a)``, 1 on average where ``Σ`` carries the right
information along ``a``, above 1 where it overstates it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.linalg import LinAlgError, cho_factor, cho_solve

from pmedm_vb.assemble.allcells import SUBTOTAL_MARK
from pmedm_vb.data.variance import SDR_FACTOR

# --------------------------------------------------------------------------
# Rows as leaves and aggregates
# --------------------------------------------------------------------------


@dataclass
class RowStructure:
    """The stacked rows as sums of leaves (module notes)."""

    n_rows: int
    K: sp.csr_matrix              # (n_rows, n_x); a dropped row is empty
    leaf_rows: np.ndarray         # (n_x,) the row holding each leaf
    is_leaf: np.ndarray           # (n_rows,) bool
    dropped: np.ndarray           # (n_rows,) bool
    drop_reason: np.ndarray       # (n_rows,) "", "not additive", "missing leaf", "duplicate"
    x_group: np.ndarray           # (n_x,) group index
    groups: list                  # (tract, table) per group
    row_tract: np.ndarray         # (n_rows,)
    row_level: np.ndarray         # "tract" / "block group"
    row_area: np.ndarray          # tract or block-group index
    row_table: np.ndarray
    row_cell: np.ndarray          # the cell's name
    x_level: np.ndarray = field(default=None)
    x_area: np.ndarray = field(default=None)
    x_table: np.ndarray = field(default=None)

    @property
    def n_x(self) -> int:
        return self.leaf_rows.size

    def aggregate_rows(self) -> np.ndarray:
        return np.flatnonzero(~self.is_leaf & ~self.dropped)


def _split(name: str) -> tuple[str, str]:
    table, category = name.split(".", 1)
    return table, category


def _visit(name: str, children: dict, additive: dict, memo: dict) -> tuple[list[str], bool]:
    """The leaves under ``name`` and whether it is their exact sum."""
    if name not in memo:
        kids = children.get(name, [])
        if not kids:
            memo[name] = ([name], True)
        else:
            leaves, exact = [], additive[name]
            for kid in kids:
                kl, ke = _visit(kid, children, additive, memo)
                leaves += kl
                exact = exact and ke
            memo[name] = (leaves, exact)
    return memo[name]


def _tree_leaves(trees: dict | None) -> dict:
    """Per table: ``category -> (leaves under it, exact)``, ``exact`` when it
    is the sum of those leaves (every subtotal on the way additive)."""
    out = {}
    for table, lines in (trees or {}).items():
        children: dict[str, list[str]] = {}
        additive = {line.name: bool(line.additive) for line in lines}
        for line in lines:
            if line.parent is not None:
                children.setdefault(line.parent, []).append(line.name)
        memo: dict = {}
        out[table] = {line.name: _visit(line.name, children, additive, memo) for line in lines}
    return out


def row_structure(tract_names: list[str], bg_names: list[str], bg_tract: np.ndarray,
                  n_tracts: int, trees: dict | None = None) -> RowStructure:
    """The rows of a problem as leaves and aggregates (module notes).
    ``trees``: :func:`~pmedm_vb.assemble.allcells.trees` (needed only when
    the names carry subtotals)."""
    bg_tract = np.asarray(bg_tract)
    B, J_T, J_B = bg_tract.size, len(tract_names), len(bg_names)
    n_rows = J_T * n_tracts + J_B * B
    tree = _tree_leaves(trees)
    if trees is None and any(n.endswith(SUBTOTAL_MARK) for n in [*tract_names, *bg_names]):
        raise ValueError("subtotals among the names: the tables' trees are needed")
    bg_index = {n: k for k, n in enumerate(bg_names)}
    members = [np.flatnonzero(bg_tract == t) for t in range(n_tracts)]

    def trow(k, t):
        return k * n_tracts + t

    def brow(k, b):
        return J_T * n_tracts + k * B + b

    row_tract = np.empty(n_rows, int)
    row_level = np.empty(n_rows, object)
    row_area = np.empty(n_rows, int)
    row_table = np.empty(n_rows, object)
    row_cell = np.empty(n_rows, object)
    for k, name in enumerate(tract_names):
        for t in range(n_tracts):
            r = trow(k, t)
            row_tract[r], row_level[r], row_area[r] = t, "tract", t
            row_table[r], row_cell[r] = _split(name)[0], name
    for k, name in enumerate(bg_names):
        for b in range(B):
            r = brow(k, b)
            row_tract[r], row_level[r], row_area[r] = bg_tract[b], "block group", b
            row_table[r], row_cell[r] = _split(name)[0], name

    def leaves_of(name):
        table, cat = _split(name)
        if not cat.endswith(SUBTOTAL_MARK):
            return [name], True
        if table not in tree or cat not in tree[table]:
            raise ValueError(f"{name}: not in its table's tree")
        leaves, exact = tree[table][cat]
        return [f"{table}.{c}" for c in leaves], exact

    # leaves
    x_of: dict[int, int] = {}
    leaf_rows = []
    for k, name in enumerate(bg_names):
        if not _split(name)[1].endswith(SUBTOTAL_MARK):
            for b in range(B):
                x_of[brow(k, b)] = len(leaf_rows)
                leaf_rows.append(brow(k, b))
    for k, name in enumerate(tract_names):
        if not _split(name)[1].endswith(SUBTOTAL_MARK) and name not in bg_index:
            for t in range(n_tracts):
                x_of[trow(k, t)] = len(leaf_rows)
                leaf_rows.append(trow(k, t))
    leaf_rows = np.array(leaf_rows, int)
    tract_index = {n: k for k, n in enumerate(tract_names)}

    rows_cols: list[list[int]] = [[] for _ in range(n_rows)]
    reason = np.full(n_rows, "", dtype=object)
    for r, x in x_of.items():
        rows_cols[r] = [x]
    for k, name in enumerate(bg_names):
        if not _split(name)[1].endswith(SUBTOTAL_MARK):
            continue
        leaves, exact = leaves_of(name)
        for b in range(B):
            r = brow(k, b)
            if not exact:
                reason[r] = "not additive"
            elif any(n not in bg_index for n in leaves):
                reason[r] = "missing leaf"
            else:
                rows_cols[r] = [x_of[brow(bg_index[n], b)] for n in leaves]
    for k, name in enumerate(tract_names):
        is_sub = _split(name)[1].endswith(SUBTOTAL_MARK)
        if not is_sub and name not in bg_index:
            continue                                   # a tract-only leaf
        leaves, exact = leaves_of(name)
        for t in range(n_tracts):
            r = trow(k, t)
            if not exact:
                reason[r] = "not additive"
                continue
            if all(n in bg_index for n in leaves):
                rows_cols[r] = [x_of[brow(bg_index[n], b)] for n in leaves for b in members[t]]
            elif all(n in tract_index and n not in bg_index for n in leaves):
                rows_cols[r] = [x_of[trow(tract_index[n], t)] for n in leaves]
            else:
                reason[r] = "missing leaf"
    # duplicates: a row repeating a leaf or an earlier row (leaves first)
    seen: dict[tuple, int] = {}
    order = [*leaf_rows.tolist(), *[r for r in range(n_rows) if r not in x_of]]
    for r in order:
        if not rows_cols[r]:
            continue
        key = tuple(sorted(rows_cols[r]))
        if key in seen:
            reason[r] = "duplicate"
            rows_cols[r] = []
        else:
            seen[key] = r
    dropped = reason != ""
    indptr = np.r_[0, np.cumsum([len(c) for c in rows_cols])]
    indices = np.array([i for c in rows_cols for i in c], int)
    K = sp.csr_matrix((np.ones(indices.size), indices, indptr), shape=(n_rows, leaf_rows.size))
    is_leaf = np.zeros(n_rows, bool)
    is_leaf[leaf_rows] = True
    keys = list(zip(row_tract[leaf_rows].tolist(), row_table[leaf_rows].tolist()))
    groups = sorted(set(keys))
    gid = {g: i for i, g in enumerate(groups)}
    x_group = np.array([gid[g] for g in keys], int)
    out = RowStructure(n_rows=n_rows, K=K, leaf_rows=leaf_rows, is_leaf=is_leaf,
                       dropped=dropped, drop_reason=reason, x_group=x_group, groups=groups,
                       row_tract=row_tract, row_level=row_level, row_area=row_area,
                       row_table=row_table, row_cell=row_cell,
                       x_level=row_level[leaf_rows], x_area=row_area[leaf_rows],
                       x_table=row_table[leaf_rows])
    # an aggregate must stay within one group
    for r in out.aggregate_rows():
        g = np.unique(x_group[K[r].indices])
        if g.size != 1:
            raise AssertionError(f"row {r} ({row_cell[r]}) crosses groups")
    return out


# --------------------------------------------------------------------------
# B: the maximum-determinant reweighting
# --------------------------------------------------------------------------


@dataclass
class MaxdetResult:
    mu: np.ndarray
    nu: np.ndarray
    converged: bool
    iterations: int
    max_rel_grad: float
    message: str = ""


def maxdet_weights(A: np.ndarray, v_x: np.ndarray, v_a: np.ndarray, *, tol: float = 1e-9,
                   max_iter: int = 200) -> MaxdetResult:
    """``(μ, ν)`` of the maximum-determinant ``Σ_x`` (module notes). ``A``:
    ``(m × n)`` 0/1, ``v_x`` ``(n,)``, ``v_a`` ``(m,)``, all positive."""
    A = np.asarray(A, float)
    v_x, v_a = np.asarray(v_x, float), np.asarray(v_a, float)
    n, m = v_x.size, v_a.size
    if A.shape != (m, n):
        raise ValueError("A must be (aggregates x leaves)")
    Bm = np.vstack([np.eye(n), A])
    target = np.concatenate([v_x, v_a])

    def evaluate(z):
        P = np.diag(z[:n]) + A.T @ (z[n:, None] * A)
        try:
            c = cho_factor(P, lower=True, check_finite=False)
        except LinAlgError:
            return None
        return c, float(-2.0 * np.log(np.diag(c[0])).sum() + z @ target)

    z = np.concatenate([1.0 / v_x, np.zeros(m)])
    state = evaluate(z)
    if state is None:
        return MaxdetResult(z[:n], z[n:], False, 0, np.inf, "start not positive definite")
    rel = np.inf
    for it in range(max_iter + 1):
        c, value = state
        Q = cho_solve(c, np.eye(n), check_finite=False)
        G = Bm @ Q @ Bm.T
        grad = target - np.diag(G)
        rel = float(np.max(np.abs(grad) / target))
        if rel <= tol:
            return MaxdetResult(z[:n], z[n:], True, it, rel)
        if it == max_iter:
            break
        H = G * G
        step = np.linalg.lstsq(H, -grad, rcond=None)[0]
        slope = float(grad @ step)
        if slope >= 0:
            step, slope = -grad, -float(grad @ grad)
        t = 1.0
        for _ in range(60):
            cand = evaluate(z + t * step)
            if cand is not None and cand[1] <= value + 1e-4 * t * slope:
                break
            t *= 0.5
        else:
            return MaxdetResult(z[:n], z[n:], False, it, rel, "line search failed")
        z = z + t * step
        state = cand
    return MaxdetResult(z[:n], z[n:], False, max_iter, rel, "iteration limit")


def group_targets(rs: RowStructure, g: int, v: np.ndarray, L: np.ndarray | None,
                  omega2: float = 0.0
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Group ``g``'s leaves (indices into ``x``), its aggregate rows, ``A``
    and the targets ``v_x``, ``v_a`` from ``Σ_0 + ω² I`` (module notes)."""
    xs = np.flatnonzero(rs.x_group == g)
    rows_x = rs.leaf_rows[xs]
    agg_all = rs.aggregate_rows()
    first = np.array([rs.K[r].indices[0] for r in agg_all], int)
    agg = agg_all[rs.x_group[first] == g] if agg_all.size else agg_all
    pos = {x: i for i, x in enumerate(xs)}
    A = np.zeros((agg.size, xs.size))
    for j, r in enumerate(agg):
        A[j, [pos[x] for x in rs.K[r].indices]] = 1.0
    vx = np.asarray(v, float)[rows_x]
    if L is None:
        v_a = A @ vx
    else:
        Lx = np.asarray(L, float)[rows_x]
        s = SDR_FACTOR * np.square(Lx).sum(axis=1)
        v_a = SDR_FACTOR * np.square(A @ Lx).sum(axis=1) + A @ (vx - s)
    return xs, agg, A, vx + omega2, v_a + omega2 * A.sum(axis=1)


@dataclass
class Reweighting:
    """B over a problem: the diagonal variances of the stacked rows and the
    groups' solutions."""

    d: np.ndarray                 # (n_rows,) 1/μ, 1/ν (negative where μ or ν is); inf on dropped rows

    @property
    def representable(self) -> bool:
        """Whether the diagonal form is a covariance (every ``μ, ν > 0``)."""
        return bool(np.all(self.d > 0))
    precision_x: list             # per group: (leaf indices, P)
    table: pd.DataFrame           # per group: sizes, convergence, sign counts
    rows: pd.DataFrame            # per row: target and reweighted variance


def reweight(rs: RowStructure, v: np.ndarray, L: np.ndarray | None, omega2: float = 0.0,
             **kw) -> Reweighting:
    """B for every group (module notes)."""
    d = np.full(rs.n_rows, np.inf)
    rec, rowrec, precision = [], [], []
    for g, (tract, table) in enumerate(rs.groups):
        xs, agg, A, vx, va = group_targets(rs, g, v, L, omega2)
        res = maxdet_weights(A, vx, va, **kw)
        P = np.diag(res.mu) + A.T @ (res.nu[:, None] * A)
        precision.append((xs, P))
        with np.errstate(divide="ignore"):
            d[rs.leaf_rows[xs]] = 1.0 / res.mu
            d[agg] = np.where(res.nu == 0, np.inf, 1.0 / np.where(res.nu == 0, 1.0, res.nu))
        rec.append({"tract": tract, "table": table, "leaves": int(xs.size),
                    "aggregates": int(agg.size), "converged": res.converged,
                    "iterations": res.iterations, "max_rel_grad": res.max_rel_grad,
                    "message": res.message, "mu_nonpositive": int((res.mu <= 0).sum()),
                    "nu_negative": int((res.nu < 0).sum()),
                    "nu_zero": int((res.nu == 0).sum())})
        for r, target, w in zip(rs.leaf_rows[xs], vx, res.mu):
            rowrec.append((r, "leaf", target, w))
        for r, target, w in zip(agg, va, res.nu):
            rowrec.append((r, "aggregate", target, w))
    rows = pd.DataFrame(rowrec, columns=["row", "kind", "target", "weight"])
    rows["level"] = rs.row_level[rows["row"]]
    rows["table"] = rs.row_table[rows["row"]]
    with np.errstate(divide="ignore"):
        rows["reweighted"] = np.where(rows["weight"] != 0, 1.0 / rows["weight"], np.inf)
    return Reweighting(d=d, precision_x=precision, table=pd.DataFrame(rec), rows=rows)


# --------------------------------------------------------------------------
# Covariances per tract and the checks
# --------------------------------------------------------------------------


class TractCovariance:
    """``Σ`` block diagonal by tract: per tract its rows and either a
    variance vector (``inf`` = the row left out) or a dense block."""

    def __init__(self, row_tract: np.ndarray, n_tracts: int):
        self.rows = [np.flatnonzero(row_tract == t) for t in range(n_tracts)]
        self.blocks: list = [None] * n_tracts
        self.kind = None

    @classmethod
    def diagonal(cls, d: np.ndarray, row_tract: np.ndarray, n_tracts: int, *,
                 allow_negative: bool = False):
        """``diag(d)``; ``allow_negative`` admits B's diagonal form where some
        ``μ`` or ``ν`` is negative (an indefinite matrix: the algebra of the
        checks still holds, the fit's does not)."""
        out = cls(row_tract, n_tracts)
        d = np.asarray(d, float)
        if np.any(d == 0) or (not allow_negative and np.any(d < 0)):
            raise ValueError("a diagonal covariance needs positive variances")
        out.blocks = [d[r] for r in out.rows]
        out.kind = "diagonal"
        return out

    @classmethod
    def tapered(cls, v: np.ndarray, L: np.ndarray, alpha: float, row_tract: np.ndarray,
                n_tracts: int, omega2: float = 0.0):
        """``diag(v − (1−α)s) + (1−α)(4/80) LL'`` within each tract, ``+ ω² I``."""
        out = cls(row_tract, n_tracts)
        scale = (1.0 - alpha) * SDR_FACTOR
        s = SDR_FACTOR * np.square(L).sum(axis=1)
        D = np.asarray(v, float) - (1.0 - alpha) * s + omega2
        out.blocks = [cho_factor(np.diag(D[r]) + scale * (L[r] @ L[r].T), lower=True)
                      for r in out.rows]
        out.kind = "dense"
        return out

    def solve(self, t: int, X: np.ndarray) -> np.ndarray:
        """``Σ_tt⁻¹ X`` (rows of tract ``t``; a left-out row's precision is 0)."""
        blk = self.blocks[t]
        if self.kind == "diagonal":
            inv = np.where(np.isinf(blk), 0.0, 1.0 / np.where(np.isinf(blk), 1.0, blk))
            return inv[:, None] * X if X.ndim == 2 else inv * X
        return cho_solve(blk, X)

    def dim(self) -> int:
        if self.kind == "diagonal":
            return int(sum(np.isfinite(b).sum() for b in self.blocks))
        return int(sum(r.size for r in self.rows))


def directions(rs: RowStructure, keep_bg: np.ndarray | None = None) -> pd.DataFrame:
    """The check's directions in the leaves: each leaf, each block group's and
    each tract's table total (block groups outside ``keep_bg`` left out).
    Columns: family, level, table, tract, leaves (an index array)."""
    keep = np.ones(int(rs.row_area[rs.row_level == "block group"].max(initial=-1)) + 1, bool) \
        if keep_bg is None else np.asarray(keep_bg, bool)
    xb = rs.x_level == "block group"
    ok = np.ones(rs.n_x, bool)
    ok[xb] = keep[rs.x_area[xb]]
    tract_of_x = rs.row_tract[rs.leaf_rows]
    rec = []
    for x in np.flatnonzero(ok):
        rec.append(("leaf", rs.x_level[x], rs.x_table[x], tract_of_x[x], np.array([x])))
    frame = pd.DataFrame({"x": np.flatnonzero(ok), "level": rs.x_level[ok],
                          "area": rs.x_area[ok], "table": rs.x_table[ok],
                          "tract": tract_of_x[ok]})
    for (area, table), sub in frame[frame["level"] == "block group"].groupby(["area", "table"]):
        rec.append(("total", "block group", table, int(sub["tract"].iloc[0]),
                    sub["x"].to_numpy()))
    for (tract, table), sub in frame.groupby(["tract", "table"]):
        rec.append(("total", "tract", table, int(tract), sub["x"].to_numpy()))
    return pd.DataFrame(rec, columns=["family", "level", "table", "tract", "leaves"])


def direction_matrix(rs: RowStructure, dirs: pd.DataFrame) -> sp.csc_matrix:
    """``(n_rows × n_directions)``: each direction ``a = K a_x`` over the rows."""
    cols = [np.asarray(rs.K[:, idx].sum(axis=1)).ravel() if len(idx) > 1 else
            rs.K[:, idx[0]].toarray().ravel() for idx in dirs["leaves"]]
    return sp.csc_matrix(np.column_stack(cols)) if cols else sp.csc_matrix((rs.n_rows, 0))


def score_check(cov: TractCovariance, e: np.ndarray, dirs: pd.DataFrame,
                Amat: sp.csc_matrix) -> pd.DataFrame:
    """Per direction (``Amat``'s columns, :func:`direction_matrix`):
    ``(a'Σ⁻¹e)²``, ``a'Σ⁻¹a`` and their ratio."""
    num = np.zeros(len(dirs))
    den = np.zeros(len(dirs))
    tract_of = dirs["tract"].to_numpy()
    for t, rows in enumerate(cov.rows):
        sel = np.flatnonzero(tract_of == t)
        if sel.size == 0:
            continue
        sub = Amat[:, sel]
        outside = np.setdiff1d(sub.indices, rows)
        if outside.size:
            raise AssertionError("a direction leaves its tract")
        Adir = sub[rows].toarray()
        w = cov.solve(t, e[rows])
        num[sel] = (Adir.T @ w) ** 2
        den[sel] = np.einsum("ij,ij->j", Adir, cov.solve(t, Adir))
    out = dirs.drop(columns="leaves").copy()
    out["score2"], out["information"] = num, den
    out["ratio"] = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    return out


def direct_check(cov: TractCovariance, e: np.ndarray) -> tuple[float, int]:
    """``e'Σ⁻¹e`` and its dimension."""
    q = sum(float(e[r] @ cov.solve(t, e[r])) for t, r in enumerate(cov.rows))
    return q, cov.dim()


def direct_check_leaves(rw: Reweighting, e_x: np.ndarray) -> tuple[float, int]:
    """B's ``e_x'Σ_x⁻¹e_x`` over the leaves (``Σ_x⁻¹ = P`` per group)."""
    q = sum(float(e_x[xs] @ P @ e_x[xs]) for xs, P in rw.precision_x)
    return q, int(sum(xs.size for xs, _ in rw.precision_x))


__all__ = ["MaxdetResult", "Reweighting", "RowStructure", "TractCovariance", "direct_check",
           "direct_check_leaves", "direction_matrix", "directions", "group_targets", "maxdet_weights", "reweight",
           "row_structure", "score_check"]
