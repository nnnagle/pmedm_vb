"""How strong is the population-weighted prior, and how far is the mode from it?

The model: weights ``w_ib`` with prior mean ``d_ib = d_i N_b / sum(N_b)``, a
truth ``y = X'w + v`` and a survey ``Yhat = y + e``, ``e ~ (0, Sigma)``. The
prior is a scaled Poisson: ``w_ib = kappa * Poisson(d_ib / kappa)``, given each
block group's total, so its variance is ``kappa d_ib`` and ``N / kappa`` is the
notional sample size. The submitted paper's entropy term has ``kappa = N / n``.

``N_b`` is the published occupied households (B25003). The assembled ``q`` is
not used: it spreads each record evenly over block groups.

**1. Concentration.** For a cell with residual ``r = Yhat - X'd``,

    E r^2 = kappa P + tau^2 + s,    P = sum_i d_ib x_ik^2 - (X'd)^2 / N_b,

``s`` the survey variance of ``r`` (from the replicates; ``N_b``'s own error is
in it). ``kappa`` is the weighted moment estimate, with weights that depend on
the prior only. Three choices matter:

- ``s`` is the replicate variance, zero for a published zero. Census's modelled
  zero variance is an upper-end value for a cell already seen to be zero;
  averaged over cells it overstates the survey variance of small ones.
- cells are grouped by their *prior* count, never the published one, which
  would select on the noise.
- leaf cells only: totals and subtotals are sums of them.

The interval resamples tracts. If one concentration fits, ``kappa`` is the same
in every row of the tables, and at tract level as at block group level.

**2. Strength.** ``kappa P / (kappa P + tau^2 + s)``, on group averages: the share
of a cell's variance about ``X'd`` that is real, so the weight a cell's own
published value would get against the prior. Near 1, the prior is weak.

**3. Distance.** The posterior mode ``w*`` from ``solve_map``, with ``n`` set to
``N / kappa`` and ``tau`` held fixed: how far the fitted cells move in prior
standard deviations, the size of the tilts ``w* / d``, and the effective number
of records per block group.

    python experiments/prior_concentration.py --puma 4701502 --out DIR
"""

from __future__ import annotations

import argparse
import dataclasses
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from pmedm_vb.assemble.hierarchy import level_name
from pmedm_vb.assemble.inputs import PMEDMInputs
from pmedm_vb.assemble.prior import prior_level
from pmedm_vb.config import processed_dir
from pmedm_vb.data.variance import SDR_FACTOR
from pmedm_vb.solvers.base import ConstraintOperator
from pmedm_vb.solvers.map_dual import solve_map

HOUSEHOLDS = "B25003.total:"
SIZE_EDGES = [0, 1, 3, 10, 30, 100, 300, np.inf]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--area", default="knoxall-2024-5yr")
    parser.add_argument("--puma", default="4701502")
    parser.add_argument("--tau", type=float, default=None,
                        help="model error sd in people (default: the paper's N / (3 n))")
    parser.add_argument("--alpha", type=float, default=0.01, help="Sigma's shrinkage, for the mode")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args()


def base_weights(inputs: PMEDMInputs) -> np.ndarray:
    """``d``, ``(n_zones, n_units)``: design weights spread by published households."""
    households = inputs.Y_B[:, inputs.bg_constraints.index(HOUSEHOLDS)]
    return np.outer(households / households.sum(), inputs.units["weight"].to_numpy(float))


def leaf_mask(inputs: PMEDMInputs, names: list[str]) -> np.ndarray:
    """Which columns are leaves of their table's published tree."""
    leaves = set()
    for table, tree in inputs.trees.items():
        parents = set(tree["parents"])
        leaves |= {f"{table}.{line}" for i, line in enumerate(tree["lines"]) if i not in parents}
    return np.array([name in leaves for name in names])


def cell_table(inputs: PMEDMInputs, d: np.ndarray) -> pd.DataFrame:
    """One row per published cell: prior mean ``m``, ``P``, residual ``r``, survey variance ``s``."""
    n_t, n_b = inputs.Y_T.shape[0], inputs.n_zones
    A_T = sp.csr_matrix(inputs.A_T)
    L_T = inputs.sigma_l[: inputs.Y_T.size].reshape(n_t, -1, inputs.sigma_l.shape[1], order="F")
    L_B = inputs.sigma_l[inputs.Y_T.size:].reshape(n_b, -1, inputs.sigma_l.shape[1], order="F")
    hh = inputs.bg_constraints.index(HOUSEHOLDS)
    households, L_hh = inputs.Y_B[:, hh], L_B[:, hh, :]
    total = d.sum(axis=1)
    shared = set(inputs.bg_constraints)

    frames = []
    for level, X, Y, L, names, areas in (
        ("block group", inputs.X_B, inputs.Y_B, L_B, inputs.bg_constraints, np.arange(n_b)),
        ("tract", inputs.X_T, inputs.Y_T, L_T, inputs.tract_constraints, np.arange(n_t)),
    ):
        X = sp.csr_matrix(X)
        m = (X.T @ d.T).T
        square = (X.multiply(X).T @ d.T).T
        P = square - np.divide(m**2, total[:, None], out=np.zeros_like(m), where=total[:, None] > 0)
        rate = (X.T @ inputs.units["weight"].to_numpy(float)) / households.sum()
        L_n = L_hh
        if level == "tract":
            m, P, L_n = A_T @ m, A_T @ P, A_T @ L_hh
        L_r = L - rate[None, :, None] * L_n[:, None, :]
        s = SDR_FACTOR * np.square(L_r).sum(axis=2)
        tract = inputs.zone_tracts() if level == "block group" else np.arange(n_t)
        keep = np.flatnonzero(leaf_mask(inputs, names))
        a, k = np.meshgrid(areas, keep, indexing="ij")
        a, k = a.ravel(), k.ravel()
        frames.append(pd.DataFrame({
            "level": level, "area": a, "tract": tract[a],
            "cell": np.array(names)[k], "table": [names[j].split(".")[0] for j in k],
            "tract_only": [names[j] not in shared for j in k],
            "Y": Y[a, k], "m": m[a, k], "P": P[a, k], "s": s[a, k], "r": Y[a, k] - m[a, k],
        }))
    cells = pd.concat(frames, ignore_index=True)
    return cells[cells["P"] > 0].reset_index(drop=True)


def kappa_estimate(cells: pd.DataFrame, tau2: float, reference: float,
                   rng: np.random.Generator, reps: int) -> dict:
    """The weighted moment estimate of ``kappa`` and its tract-bootstrap 90% interval."""
    P = cells["P"].to_numpy()
    weight = 1.0 / (P * (P + reference))  # about 1 / Var(r^2) for a scaled Poisson
    top = weight * (cells["r"].to_numpy() ** 2 - cells["s"].to_numpy() - tau2)
    sums = pd.DataFrame({"t": cells["tract"], "a": top, "b": weight * P}).groupby("t").sum()
    a, b = sums["a"].to_numpy(), sums["b"].to_numpy()
    pick = rng.integers(0, a.size, (reps, a.size))
    draws = a[pick].sum(axis=1) / b[pick].sum(axis=1)
    kappa = a.sum() / b.sum()
    signal = kappa * P.mean()
    noise = cells["s"].mean() + tau2
    return {"cells": len(cells), "prior_count": cells["m"].median(),
            "bias": cells["r"].sum() / cells["m"].sum(),
            "kappa": kappa, "lo": np.quantile(draws, 0.05), "hi": np.quantile(draws, 0.95),
            "survey_scale": (weight * cells["s"]).sum() / (weight * P).sum(),
            "data_weight": signal / (signal + noise)}


def concentration(cells: pd.DataFrame, tau2: float, reference: float, seed: int, reps: int
                  ) -> pd.DataFrame:
    """``kappa`` overall, by level, by prior count and by table."""
    fitted = (cells["level"] == "block group") | cells["tract_only"]
    size = pd.cut(cells["m"], SIZE_EDGES, right=False).astype(str)
    block = cells["level"] == "block group"
    groups = [("all fitted leaves", fitted), ("block group", block),
              ("same tables at tract", (cells["level"] == "tract") & ~cells["tract_only"]),
              ("tract-only tables", cells["tract_only"])]
    groups += [(f"bg, prior count {s}", block & (size == s))
               for s in pd.cut(pd.Series(SIZE_EDGES[:-1]), SIZE_EDGES, right=False).astype(str)]
    groups += [(table, fitted & (cells["table"] == table)) for table in cells["table"].unique()]
    rng = np.random.default_rng(seed)
    return pd.DataFrame([{"group": name, **kappa_estimate(cells[mask], tau2, reference, rng, reps)}
                         for name, mask in groups if mask.any()])


def distance(path: Path, kappa: float, tau: float, alpha: float) -> tuple[dict, pd.DataFrame]:
    """The mode at this ``kappa`` and how far it is from ``d``."""
    inputs = PMEDMInputs.load(path)
    d = base_weights(inputs)
    N = d.sum()
    problem = dataclasses.replace(inputs, q=d / N, n=N / kappa)
    level = prior_level(level_name("puma", None, "pruned"), kappa / tau)
    fit = solve_map(problem, alpha=alpha, hierarchy=level)

    cells = cell_table(inputs, d)
    op = ConstraintOperator(inputs)
    fitted = op.forward(fit.W)
    split = inputs.Y_T.size
    fit_T = fitted[:split].reshape(inputs.Y_T.shape, order="F")
    fit_B = fitted[split:].reshape(inputs.Y_B.shape, order="F")
    column = {"block group": {n: j for j, n in enumerate(inputs.bg_constraints)},
              "tract": {n: j for j, n in enumerate(inputs.tract_constraints)}}
    cells["fit"] = [
        (fit_B if level == "block group" else fit_T)[a, column[level][c]]
        for level, a, c in zip(cells["level"], cells["area"], cells["cell"])]
    cells["move"] = (cells["fit"] - cells["m"]) / np.sqrt(kappa * cells["P"])

    on = d > 0
    w, ratio = fit.W[on], fit.W[on] / d[on]
    order = np.argsort(ratio)
    share = np.cumsum(w[order]) / w.sum()
    tilt = {f"tilt_q{int(100 * q)}": ratio[order][np.searchsorted(share, q)] for q in (0.5, 0.9, 0.99)}
    gq = inputs.units["is_group_quarters"].to_numpy(bool)
    households = inputs.Y_B[:, inputs.bg_constraints.index(HOUSEHOLDS)]
    big = households > 100

    def records(W: np.ndarray) -> np.ndarray:
        W = W[big][:, ~gq]
        return W.sum(axis=1) ** 2 / np.square(W).sum(axis=1)

    use = (cells["level"] == "block group") | cells["tract_only"]
    move = cells.loc[use & (cells["m"] >= 1), "move"].abs()
    return {
        "kappa": kappa, "notional_n": N / kappa, "converged": fit.converged,
        "iterations": fit.n_iter, "KL_nats": float((w * np.log(ratio)).sum() / kappa),
        "move_rms": float(np.sqrt((move**2).mean())), "move_median": move.median(),
        "move_p99": move.quantile(0.99), "move_max": move.max(), **tilt,
        "tilt_over_10": float(w[ratio > 10].sum() / w.sum()),
        "records_prior": float(np.median(records(d))),
        "records_mode": float(np.median(records(fit.W))),
        "records_mode_min": float(records(fit.W).min()),
    }, cells


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    path = processed_dir() / "inputs" / args.area / args.puma
    inputs = PMEDMInputs.load(path)
    reference = inputs.N / inputs.n
    tau = reference / 3 if args.tau is None else args.tau
    cells = cell_table(inputs, base_weights(inputs))
    print(f"PUMA {args.puma}: n {inputs.n:,}, N {inputs.N:,.0f}, N/n {reference:.1f}, tau {tau:.1f}")

    tables = {}
    for label, tau2 in (("no model error", 0.0), (f"tau = {tau:.1f}", tau**2)):
        tables[label] = concentration(cells, tau2, reference, args.seed, args.bootstrap)
        print(f"\nConcentration, {label} (kappa with a 90% tract-bootstrap interval; bias = "
              f"sum(Yhat - X'd) / sum(X'd))")
        print(tables[label].to_string(index=False, float_format=lambda x: f"{x:,.2f}"))
    pd.concat(tables, names=["model_error"]).reset_index(0).to_csv(
        args.out / "concentration.csv", index=False)

    kappas = {"paper, N/n": reference}
    for label, table in tables.items():
        if table["kappa"][0] > 0:
            kappas[f"estimated, {label}"] = float(table["kappa"][0])
    with ProcessPoolExecutor(max_workers=len(kappas)) as pool:
        jobs = {name: pool.submit(distance, path, k, tau, args.alpha) for name, k in kappas.items()}
        results = {name: job.result() for name, job in jobs.items()}
    summary = pd.DataFrame({name: row for name, (row, _) in results.items()})
    summary.to_csv(args.out / "distance.csv")
    print("\nDistance from d to the mode (moves in prior sds, cells with prior count >= 1)")
    print(summary.to_string(float_format=lambda x: f"{x:,.2f}"))

    for name, (_, moved) in results.items():
        use = ((moved["level"] == "block group") | moved["tract_only"]) & (moved["m"] >= 1)
        far = moved[use].assign(size=lambda f: f["move"].abs()).nlargest(12, "size")
        print(f"\nFarthest cells, {name}")
        print(far[["level", "area", "cell", "m", "Y", "fit", "move"]].to_string(
            index=False, float_format=lambda x: f"{x:,.1f}"))
        moved.to_csv(args.out / f"cells_kappa{kappas[name]:.1f}.csv", index=False)


if __name__ == "__main__":
    main()
