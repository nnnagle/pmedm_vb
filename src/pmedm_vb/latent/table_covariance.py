"""Step 6's covariance check (``PLAN_latent_step6.md`` versions 5–8, §§13–16):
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

**B with totals** (:func:`total_precisions`; §16). The leaves alone
observed; per group the aggregates are each area's table total and the
tract's (at the totals' own variances, not the leaves' summed) and, on
request, each core tract cell (at its own variance: the tract MOE sets the
cross-block-group covariance). A table given as *composition only* has
``Σ_x + τUU'`` with ``τ → ∞`` (``U`` its areas' totals), precision
``P − PU(U'PU)⁻¹U'P`` of rank ``n − |U|`` (derived here).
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
# Pruned cells: each area's zeros merged (step 6 §15)
# --------------------------------------------------------------------------


def pruned_cells(rs: RowStructure, Y: np.ndarray, v: np.ndarray, L: np.ndarray | None,
                 tract_names: list[str], bg_names: list[str], n_tracts: int, partition
                 ) -> tuple[RowStructure, sp.csr_matrix, np.ndarray, np.ndarray | None]:
    """The rows of an all-cell problem with each area's zeros merged, as a new
    layout: the *cells* (each area's partition of its leaves, ``partition``
    the roll-up ``"prunedleaves"``: every nonzero leaf, the merged zero cells)
    are its leaves, and each area's nonzero subtotals that are unions of
    cells (not one cell) its aggregates. The core tables' tract rows (those
    published by block group too) are left out: they are sums of the block
    groups' rows. ``rs``: :func:`row_structure` of the all-cell problem.

    Returns the new layout's :class:`RowStructure`, ``M`` (new rows × old
    rows: a cell sums its leaf rows, an aggregate is its own row) and the
    new rows' variances and replicate deviations (a zero cell's variance is
    the largest of its members', once; a nonzero cell's its own)."""
    J_T, B = len(tract_names), rs.row_level[rs.row_level == "block group"].size // max(len(bg_names), 1)
    bg_tables = {_split(n)[0] for n in bg_names}
    cell_rows: list[np.ndarray] = []
    cell_zero, cell_info = [], []

    def run(level, names, area, rowfn):
        tables = dict.fromkeys(_split(n)[0] for n in names)
        counts = np.array([Y[rowfn(k)] for k in range(len(names))])
        for table in tables:
            if level == "tract" and table in bg_tables:
                continue
            cats = np.array([k for k, n in enumerate(names) if _split(n)[0] == table])
            for members, zero in partition(counts, names, cats, None, level):
                cell_rows.append(np.array([rowfn(k) for k in members], int))
                cell_zero.append(bool(zero))
                cell_info.append((level, area, table))

    for t in range(n_tracts):
        run("tract", tract_names, t, lambda k, t=t: k * n_tracts + t)
    for b in range(B):
        run("block group", bg_names, b, lambda k, b=b: J_T * n_tracts + k * B + b)
    n_c = len(cell_rows)
    leaf_set = set(rs.leaf_rows.tolist())
    cell_of = {}
    for c, rows in enumerate(cell_rows):
        if not set(rows.tolist()) <= leaf_set:
            raise AssertionError(f"cell {c} holds a non-leaf row")
        for r in rows:
            if r in cell_of:
                raise AssertionError(f"row {r} in two cells")
            cell_of[int(r)] = c
    if len(cell_of) != sum(1 for r in rs.leaf_rows
                           if not (rs.row_level[r] == "tract" and rs.row_table[r] in bg_tables)):
        raise AssertionError("the cells do not cover the leaves")
    # aggregates: within-area subtotals, nonzero, unions of two or more cells
    agg, agg_cells, seen = [], [], set()
    for r in rs.aggregate_rows():
        leaves = rs.leaf_rows[rs.K[r].indices]
        if rs.row_level[r] == "tract" and np.any(rs.row_level[leaves] == "block group"):
            continue                                   # a tract row of a core table
        if Y[r] == 0:
            continue
        cs = sorted({cell_of[int(x)] for x in leaves})
        covered = sum(cell_rows[c].size for c in cs)
        if covered != leaves.size or len(cs) < 2 or tuple(cs) in seen:
            continue
        seen.add(tuple(cs))
        agg.append(int(r))
        agg_cells.append(cs)
    n_new = n_c + len(agg)
    old = rs.n_rows
    Mi, Mj = [], []
    for c, rows in enumerate(cell_rows):
        Mi += [c] * rows.size
        Mj += rows.tolist()
    for j, r in enumerate(agg):
        Mi.append(n_c + j)
        Mj.append(r)
    M = sp.csr_matrix((np.ones(len(Mi)), (Mi, Mj)), shape=(n_new, old))
    Ki = list(range(n_c)) + [n_c + j for j, cs in enumerate(agg_cells) for _ in cs]
    Kj = list(range(n_c)) + [c for cs in agg_cells for c in cs]
    K = sp.csr_matrix((np.ones(len(Ki)), (Ki, Kj)), shape=(n_new, n_c))
    v = np.asarray(v, float)
    L_new = None if L is None else np.asarray(M @ L)
    v_new = np.empty(n_new)
    for c, rows in enumerate(cell_rows):
        if cell_zero[c]:
            v_new[c] = v[rows].max()
        elif L is None:
            v_new[c] = v[rows].sum()
        else:
            s_rows = SDR_FACTOR * np.square(L[rows]).sum(axis=1)
            v_new[c] = SDR_FACTOR * np.square(L_new[c]).sum() + np.maximum(v[rows] - s_rows, 0).sum()
    v_new[n_c:] = v[agg]
    level = np.array([i[0] for i in cell_info] + [rs.row_level[r] for r in agg], dtype=object)
    area = np.array([i[1] for i in cell_info] + [rs.row_area[r] for r in agg], int)
    table = np.array([i[2] for i in cell_info] + [rs.row_table[r] for r in agg], dtype=object)
    tract = np.array([rs.row_tract[rows[0]] for rows in cell_rows] + [rs.row_tract[r] for r in agg],
                     int)
    name = np.array(["zero cell" if z else "cell" for z in cell_zero] + ["subtotal"] * len(agg),
                    dtype=object)
    keys = list(zip(tract[:n_c].tolist(), table[:n_c].tolist()))
    groups = sorted(set(keys))
    gid = {g: i for i, g in enumerate(groups)}
    is_leaf = np.zeros(n_new, bool)
    is_leaf[:n_c] = True
    out = RowStructure(n_rows=n_new, K=K, leaf_rows=np.arange(n_c), is_leaf=is_leaf,
                       dropped=np.zeros(n_new, bool), drop_reason=np.full(n_new, "", object),
                       x_group=np.array([gid[g] for g in keys], int), groups=groups,
                       row_tract=tract, row_level=level, row_area=area, row_table=table,
                       row_cell=name, x_level=level[:n_c], x_area=area[:n_c], x_table=table[:n_c])
    return out, M, v_new, L_new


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


def _newton_step(H: np.ndarray, grad: np.ndarray) -> np.ndarray:
    """``-H⁻¹ grad`` for ``H = G∘G``, positive semidefinite by the Schur
    product theorem: by Cholesky; if that fails, least squares; if that
    fails too (MKL 2022.1's ``gelsd`` raised "SVD did not converge" on a
    positive definite ``H`` of condition about 1e6, ``PLAN_latent_step6.md``
    §27 item 5), the gradient step (the caller's line search follows)."""
    try:
        step = cho_solve(cho_factor(H, lower=True, check_finite=False), -grad,
                         check_finite=False)
        if np.all(np.isfinite(step)):
            return step
    except LinAlgError:
        pass
    try:
        step = np.linalg.lstsq(H, -grad, rcond=None)[0]
        if np.all(np.isfinite(step)):
            return step
    except LinAlgError:
        pass
    return -grad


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
        step = _newton_step(G * G, grad)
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
# B with totals: the leaves observed, totals and tract cells as targets (§16)
# --------------------------------------------------------------------------


def total_targets(rs: RowStructure, g: int, v: np.ndarray, totals: dict, tract_rows: np.ndarray,
                  extra: dict | None = None
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list, np.ndarray]:
    """Group ``g``'s leaves and aggregates for B with totals: each block
    group's table total and the tract's (``totals[(level, area, table)]``,
    the total's own variance; an absent key, no target); ``extra[(level,
    area, table)]``: further subtotals, a list of (the cells' names, the
    subtotal's own variance), over that block group's leaves or the tract's;
    and each of ``tract_rows`` in the group (rows of ``rs`` summing block
    groups' leaves, at ``v[row]``). An aggregate repeating a leaf or an
    earlier aggregate is left out. Returns ``xs``, ``A``, ``v_x``, ``v_a``, the aggregates' kinds
    and ``U`` (``xs.size × areas``: each area's total, for composition
    only)."""
    tract, table = rs.groups[g]
    xs = np.flatnonzero(rs.x_group == g)
    pos = {int(x): i for i, x in enumerate(xs)}
    seen = {(i,) for i in range(xs.size)}
    rows_a, v_a, kind = [], [], []

    def add(idx, target, k):
        key = tuple(sorted(int(i) for i in idx))
        if not key or key in seen or not np.isfinite(target):
            return
        seen.add(key)
        row = np.zeros(xs.size)
        row[list(key)] = 1.0
        rows_a.append(row)
        v_a.append(float(target))
        kind.append(k)

    areas = rs.x_area[xs]
    names = rs.row_cell[rs.leaf_rows[xs]].astype(str)
    if np.all(rs.x_level[xs] == "block group"):
        bgs = np.unique(areas)
        U = (areas[:, None] == bgs[None, :]).astype(float)
        for b in bgs:
            key = ("block group", int(b), table)
            if key in totals:
                add(np.flatnonzero(areas == b), totals[key], "block-group total")
            for cells, target in (extra or {}).get(key, []):
                add(np.flatnonzero((areas == b) & np.isin(names, list(cells))), target,
                    "subtotal")
    else:
        U = np.ones((xs.size, 1))
    key = ("tract", int(tract), table)
    if key in totals:
        add(np.arange(xs.size), totals[key], "tract total")
    for cells, target in (extra or {}).get(key, []):
        add(np.flatnonzero(np.isin(names, list(cells))), target, "subtotal")
    for r in tract_rows:
        idx = [pos[int(x)] for x in rs.K[r].indices]
        add(idx, v[r], "tract cell")
    A = np.array(rows_a) if rows_a else np.zeros((0, xs.size))
    return xs, A, np.asarray(v, float)[rs.leaf_rows[xs]], np.array(v_a, float), kind, U


def feasible_range(parts: np.ndarray) -> tuple[float, float]:
    """The variances an aggregate of parts with variances ``parts`` can have
    under some covariance (§19, derived here): ``[L, U]``,
    ``L = (max(0, √v_max − Σ_others √v))²``, ``U = (Σ √v)²``."""
    r = np.sqrt(np.asarray(parts, float))
    top, total = float(r.max()), float(r.sum())
    return max(0.0, top - (total - top)) ** 2, total ** 2


def clip_totals(A: np.ndarray, vx: np.ndarray, va: np.ndarray, kinds: list,
                leaf_area: np.ndarray, margin: float) -> tuple[np.ndarray, list]:
    """The table totals' targets clipped into ``[L(1 + m), U(1 − m)]``
    (§19, as corrected): a block group's against its
    leaves; a tract's against its block groups' clipped totals (a block group
    with one leaf: that leaf), else against its leaves. Other aggregates are
    left alone. Returns the targets and per clipped total (kind, area,
    target, clipped, L, U)."""
    va = np.asarray(va, float).copy()
    rec, part = [], {}

    def clip(j, parts, kind, area):
        L, U = feasible_range(parts)
        lo, hi = L * (1.0 + margin), U * (1.0 - margin)
        new = min(max(va[j], lo), hi)
        if new != va[j]:
            rec.append((kind, area, float(va[j]), float(new), L, U))
        va[j] = new
        return new

    for j, k in enumerate(kinds):
        if k == "block-group total":
            idx = A[j] > 0
            b = int(np.unique(leaf_area[idx])[0])
            part[b] = clip(j, vx[idx], k, b)
    for j, k in enumerate(kinds):
        if k != "tract total":
            continue
        idx = A[j] > 0
        parts = []
        if kinds.count("block-group total") or np.unique(leaf_area[idx]).size > 1:
            for b in np.unique(leaf_area[idx]):
                m = idx & (leaf_area == b)
                parts.append(part.get(int(b), vx[m][0] if m.sum() == 1 else None))
        if not parts or any(x is None for x in parts):
            parts = vx[idx]
        clip(j, np.asarray(parts, float), k, -1)
    return va, rec


@dataclass
class TotalReweighting:
    """B with totals over a problem: per group the leaves' precision."""

    precision_x: list             # per group: (leaf indices, P)
    rank: int                     # the precision's rank
    table: pd.DataFrame           # per group: sizes, convergence, signs, stated tract total
    clips: pd.DataFrame = field(default=None)   # per clipped total (with ``clip``)


def total_precisions(rs: RowStructure, v: np.ndarray, totals: dict, *, tract_cells: bool,
                     composition=(), omega2: float = 0.0, extra: dict | None = None,
                     clip: float | None = None, **kw) -> TotalReweighting:
    """B with totals for every group (module notes): ``totals`` as in
    :func:`total_targets`; ``tract_cells`` adds the core tract cells (``rs``'s
    aggregate rows at tract level summing block groups' leaves);
    ``composition``: tables with no information along their areas' totals;
    ``ω²`` on each leaf, ``|a| ω²`` on an aggregate. With no totals and no
    tract cells it is ``diag(v + ω²)`` over the leaves. ``extra``: further
    subtotals (:func:`total_targets`). ``clip``: the margin ``m`` of
    :func:`clip_totals`, applied to the targets with ``ω²``."""
    by_group: dict[int, list[int]] = {}
    if tract_cells:
        for r in rs.aggregate_rows():
            leaves = rs.leaf_rows[rs.K[r].indices]
            if rs.row_level[r] == "tract" and np.all(rs.row_level[leaves] == "block group"):
                by_group.setdefault(int(rs.x_group[rs.K[r].indices[0]]), []).append(int(r))
    composition = set(composition)
    precision, rec, rank, clips = [], [], 0, []
    for g, (tract, table) in enumerate(rs.groups):
        xs, A, vx, va, kinds, U = total_targets(rs, g, v, totals,
                                                np.array(by_group.get(g, []), int), extra)
        vx = vx + omega2
        va = va + omega2 * A.sum(axis=1)
        n_clipped = 0
        if clip is not None and A.shape[0]:
            va, crec = clip_totals(A, vx, va, kinds, rs.x_area[xs], clip)
            n_clipped = len(crec)
            clips += [(tract, table, *c) for c in crec]
        if A.shape[0]:
            res = maxdet_weights(A, vx, va, **kw)
        else:
            res = MaxdetResult(1.0 / vx, np.zeros(0), True, 0, 0.0)
        P = np.diag(res.mu) + A.T @ (res.nu[:, None] * A)
        one = np.ones(xs.size)
        try:
            stated = float(one @ np.linalg.solve(P, one))
        except np.linalg.LinAlgError:
            stated = np.nan
        comp = table in composition
        if comp:
            PU = P @ U
            P = P - PU @ np.linalg.solve(U.T @ PU, PU.T)
            P = 0.5 * (P + P.T)
            stated = np.inf
        r_g = xs.size - (U.shape[1] if comp else 0)
        rank += r_g
        precision.append((xs, P))
        counts = {k: kinds.count(k)
                  for k in ("block-group total", "tract total", "tract cell", "subtotal")}
        rec.append({"tract": tract, "table": table, "leaves": int(xs.size),
                    "bg_totals": counts["block-group total"], "tract_totals": counts["tract total"],
                    "tract_cells": counts["tract cell"], "subtotals": counts["subtotal"],
                    "composition": comp, "rank": r_g,
                    "converged": res.converged, "iterations": res.iterations,
                    "max_rel_grad": res.max_rel_grad, "message": res.message,
                    "mu_nonpositive": int((res.mu <= 0).sum()),
                    "nu_negative": int((res.nu < 0).sum()),
                    "stated_tract_total": stated, "clipped": n_clipped})
    clip_frame = pd.DataFrame(clips, columns=["tract", "table", "kind", "area", "target",
                                              "clipped", "L", "U"])
    return TotalReweighting(precision_x=precision, rank=rank, table=pd.DataFrame(rec),
                            clips=clip_frame)


@dataclass
class HouseholdModule:
    """The household totals module per tract (``PLAN_latent_step6.md`` §22):
    per tract its block groups and their precision."""

    blocks: list                  # per tract: (tract, block-group indices, P)
    table: pd.DataFrame           # per tract: sizes, target, clipping, convergence


def household_module(v_bg: np.ndarray, v_tract: np.ndarray, bg_tract: np.ndarray,
                     keep: np.ndarray, *, omega2: float = 0.0, clip: float | None = None,
                     **kw) -> HouseholdModule:
    """Per tract, B (maximum determinant) over its kept block groups'
    household totals, each at its variance ``v_bg + ω²``, with the tract's
    total at ``v_tract + k ω²`` as the aggregate, clipped into
    ``[L(1 + m), U(1 − m)]`` of its feasible range with ``clip = m``. A tract
    with one block group, or no positive tract variance, keeps its block
    groups independent. Block groups without a positive variance are left
    out."""
    v_bg, v_tract = np.asarray(v_bg, float), np.asarray(v_tract, float)
    bg_tract, keep = np.asarray(bg_tract), np.asarray(keep, bool)
    blocks, rec = [], []
    for t in np.unique(bg_tract[keep]):
        b = np.flatnonzero(keep & (bg_tract == t) & (v_bg > 0))
        if b.size == 0:
            continue
        vx = v_bg[b] + omega2
        va = float(v_tract[t]) + omega2 * b.size if t < v_tract.size else np.nan
        row = {"tract": int(t), "block_groups": int(b.size), "target": va, "clipped": va,
               "L": np.nan, "U": np.nan, "converged": True, "iterations": 0,
               "max_rel_grad": 0.0, "nu": 0.0, "message": ""}
        if b.size > 1 and np.isfinite(va) and va > 0:
            L, U = feasible_range(vx)
            row["L"], row["U"] = L, U
            if clip is not None:
                va = min(max(va, L * (1.0 + clip)), U * (1.0 - clip))
                row["clipped"] = va
            res = maxdet_weights(np.ones((1, b.size)), vx, np.array([va]), **kw)
            P = np.diag(res.mu) + res.nu[0] * np.ones((b.size, b.size))
            row.update(converged=res.converged, iterations=res.iterations,
                       max_rel_grad=res.max_rel_grad, nu=float(res.nu[0]), message=res.message)
        else:
            P = np.diag(1.0 / vx)
            row["message"] = "independent"
        blocks.append((int(t), b, P))
        rec.append(row)
    return HouseholdModule(blocks=blocks, table=pd.DataFrame(rec))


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
        self.rank = None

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

    @classmethod
    def precision(cls, rs: RowStructure, precision_x: list, n_tracts: int, rank: int):
        """``Σ⁻¹`` given per group over the leaves (``precision_x``: (leaf
        indices, ``P``)); every other row's precision is 0. ``rank``: the
        precision's rank (the direct check's dimension)."""
        out = cls(rs.row_tract, n_tracts)
        local = np.full(rs.n_rows, -1)
        for rows in out.rows:
            local[rows] = np.arange(rows.size)
        parts: list[list] = [[] for _ in range(n_tracts)]
        for xs, P in precision_x:
            rows = rs.leaf_rows[xs]
            t = np.unique(rs.row_tract[rows])
            if t.size != 1:
                raise AssertionError("a group crosses tracts")
            parts[int(t[0])].append((local[rows], P))
        blocks = []
        for t, rows in enumerate(out.rows):
            I, J, V = [], [], []
            for loc, P in parts[t]:
                I.append(np.repeat(loc, loc.size))
                J.append(np.tile(loc, loc.size))
                V.append(np.asarray(P).ravel())
            if I:
                blocks.append(sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))),
                                            shape=(rows.size, rows.size)))
            else:
                blocks.append(sp.csr_matrix((rows.size, rows.size)))
        out.blocks = blocks
        out.kind = "precision"
        out.rank = int(rank)
        return out

    def solve(self, t: int, X: np.ndarray) -> np.ndarray:
        """``Σ_tt⁻¹ X`` (rows of tract ``t``; a left-out row's precision is 0)."""
        blk = self.blocks[t]
        if self.kind == "precision":
            return np.asarray(blk @ X)
        if self.kind == "diagonal":
            inv = np.where(np.isinf(blk), 0.0, 1.0 / np.where(np.isinf(blk), 1.0, blk))
            return inv[:, None] * X if X.ndim == 2 else inv * X
        return cho_solve(blk, X)

    def dim(self) -> int:
        if self.kind == "precision":
            return self.rank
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


def shared_directions(rs: RowStructure, pairs, keep_bg: np.ndarray | None = None) -> pd.DataFrame:
    """Per pair of core tables ``(a, b)`` whose totals coincide, the leaves of
    both summed, per block group and per tract (``table`` ``"a+b"``):
    the family ``"shared total"`` (§16)."""
    xb = rs.x_level == "block group"
    tract_of_x = rs.row_tract[rs.leaf_rows]
    rec = []
    for a, b in pairs:
        sel = xb & np.isin(rs.x_table, [a, b])
        frame = pd.DataFrame({"x": np.flatnonzero(sel), "area": rs.x_area[sel],
                              "tract": tract_of_x[sel], "table": rs.x_table[sel]})
        if keep_bg is not None:
            frame = frame[np.asarray(keep_bg, bool)[frame["area"].to_numpy()]]
        name = f"{a}+{b}"
        for _, sub in frame.groupby("area"):
            if sub["table"].nunique() == 2:
                rec.append(("shared total", "block group", name, int(sub["tract"].iloc[0]),
                            sub["x"].to_numpy()))
        for tract, sub in frame.groupby("tract"):
            if sub["table"].nunique() == 2:
                rec.append(("shared total", "tract", name, int(tract), sub["x"].to_numpy()))
    return pd.DataFrame(rec, columns=["family", "level", "table", "tract", "leaves"])


def direction_matrix(rs: RowStructure, dirs: pd.DataFrame) -> sp.csc_matrix:
    """``(n_rows × n_directions)``: each direction ``a = K a_x`` over the rows."""
    cols = [np.asarray(rs.K[:, idx].sum(axis=1)).ravel() if len(idx) > 1 else
            rs.K[:, idx[0]].toarray().ravel() for idx in dirs["leaves"]]
    return sp.csc_matrix(np.column_stack(cols)) if cols else sp.csc_matrix((rs.n_rows, 0))


def score_check(cov: TractCovariance, e: np.ndarray, dirs: pd.DataFrame,
                Amat: sp.csc_matrix) -> pd.DataFrame:
    """Per direction (``Amat``'s columns, :func:`direction_matrix`):
    ``(a'Σ⁻¹e)²``, ``a'Σ⁻¹a``, their ratio and the signed score
    ``z = a'Σ⁻¹e / √(a'Σ⁻¹a)``."""
    num = np.zeros(len(dirs))
    signed = np.zeros(len(dirs))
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
        signed[sel] = Adir.T @ w
        num[sel] = signed[sel] ** 2
        den[sel] = np.einsum("ij,ij->j", Adir, cov.solve(t, Adir))
    out = dirs.drop(columns="leaves").copy()
    out["score2"], out["information"] = num, den
    out["ratio"] = np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)
    out["z"] = np.where(den > 0, signed / np.sqrt(np.where(den > 0, den, 1.0)), np.nan)
    return out


def direct_check(cov: TractCovariance, e: np.ndarray) -> tuple[float, int]:
    """``e'Σ⁻¹e`` and its dimension."""
    q = sum(float(e[r] @ cov.solve(t, e[r])) for t, r in enumerate(cov.rows))
    return q, cov.dim()


def direct_check_leaves(rw: Reweighting, e_x: np.ndarray) -> tuple[float, int]:
    """B's ``e_x'Σ_x⁻¹e_x`` over the leaves (``Σ_x⁻¹ = P`` per group)."""
    q = sum(float(e_x[xs] @ P @ e_x[xs]) for xs, P in rw.precision_x)
    return q, int(sum(xs.size for xs, _ in rw.precision_x))


__all__ = [
    "HouseholdModule",
    "MaxdetResult",
    "Reweighting",
    "RowStructure",
    "TotalReweighting",
    "TractCovariance",
    "clip_totals",
    "direct_check",
    "direct_check_leaves",
    "direction_matrix",
    "directions",
    "feasible_range",
    "group_targets",
    "household_module",
    "maxdet_weights",
    "pruned_cells",
    "reweight",
    "row_structure",
    "score_check",
    "shared_directions",
    "total_precisions",
    "total_targets",
]
