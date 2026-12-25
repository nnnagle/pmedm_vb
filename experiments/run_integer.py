"""Sample integer populations for one PUMA and check them.

Needs the PUMA's assembled inputs and a saved MAP fit (``run_map.py solve``),
which is one of the starting points and names the model::

    python experiments/run_integer.py run --inputs INPUTS/4701502 \\
        --map RUNS/map/4701502_none_a0.01_hpuma-rpruned+prior3.npz --out OUT
    python experiments/run_integer.py report --inputs INPUTS/4701502 --out OUT

**run** draws ``--chains`` chains of :func:`~pmedm_vb.solvers.integer.sample_integer`
at each ``--scale``, a multiple of the default concentration, in parallel
processes. Even-numbered chains start from the MAP's weights and odd ones from
the base weights, so that agreement between them says something. Each chain is
written to ``<out>/s<scale>_c<chain>.npz``; one that exists is not run again.

**report** drops the first half of each chain and writes ``<out>/report.csv``,
one row per scale:

- *mixing*: R-hat and effective sample size of the leaf cells' counts, fitted
  and held out, at both levels;
- *fit*: ``e'Pe`` per constraint direction; for leaf cells, the 90th percentile
  of ``|z|`` and the share of published values inside the 90% interval. A
  published value carries its own sampling error, so ``covers_pred`` widens the
  interval by that error: it is the column that should be near 0.90;
- *diversity*: distinct household records per household in a block group, over
  block groups with more than 100 published households. ``dh`` counts the
  records in the population itself; ``dh_paper`` is the expected number under
  redrawing from its shares, the measure used for the fractional methods.
"""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from pmedm_vb.assemble.allcells import is_subtotal, table_leaves
from pmedm_vb.assemble.heldout import HeldOut
from pmedm_vb.assemble.inputs import PMEDMInputs
from pmedm_vb.compare import import_arviz
from pmedm_vb.progress import logger, record_run
from pmedm_vb.solvers.integer import IntegerModel, default_concentration, sample_integer

Z90 = 1.6448536269514722


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["run", "report"])
    parser.add_argument("--inputs", type=Path, required=True, help="one PUMA's assembled inputs")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--map", type=Path, help="run: the PUMA's saved MAP fit")
    parser.add_argument("--scale", type=float, nargs="+", default=[1.0],
                        help="run: concentrations, as multiples of the default (about n)")
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--sweeps", type=int, default=1000)
    parser.add_argument("--thin", type=int, default=5)
    parser.add_argument("--within", type=float, default=0.8,
                        help="share of single replacements kept inside the household's block group")
    parser.add_argument("--relabel", type=float, default=0.5,
                        help="share of proposals that relabel a whole clump of copies")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cores", type=int, default=None,
                        help="processes (default: $SLURM_CPUS_PER_TASK, else all)")
    args = parser.parse_args()
    if args.step == "run" and args.map is None:
        parser.error("run needs --map")
    return args


# -- run ---------------------------------------------------------------------


def run_chain(inputs_path: Path, map_path: Path, scale: float, chain: int, path: Path,
              sweeps: int, thin: int, within: float, relabel: float, seed: int) -> str:
    """Worker: one chain, saved to ``path``."""
    inputs = PMEDMInputs.load(inputs_path)
    with np.load(map_path) as fit:
        weights, alpha = fit["W"], float(fit["alpha"])
        hierarchy, taper = str(fit["hierarchy"]), str(fit["taper"])
        floor = str(fit["variance_floor"])
    if floor not in ("none", "zero"):
        floor = float(floor)
    model = IntegerModel.build(
        inputs, alpha=alpha, hierarchy=hierarchy, taper=None if taper == "none" else taper,
        variance_floor=None if floor == "none" else floor,
        concentration=scale * default_concentration(inputs.n, inputs.N),
    )
    start = "map" if chain % 2 == 0 else "base"
    result = sample_integer(model, weights if start == "map" else model.q, sweeps=sweeps,
                            thin=thin, seed=1000 * seed + chain, within=within, relabel=relabel)
    np.savez_compressed(
        path, draws=result.draws, quadratic=result.quadratic, occupied=result.occupied,
        accepted=result.accepted, seconds=result.seconds, start=start, scale=scale, thin=thin,
        concentration=model.concentration, n_free=model.n_free,
        map_quadratic=model.quadratic(model.errors(weights.ravel())),
    )
    return (f"{path.name}: start={start}, {result.seconds / sweeps:.2f}s/sweep, accepted "
            f"{result.accepted[0]:.2f} PUMA-wide, {result.accepted[1]:.2f} within block group, "
            f"{result.accepted[2]:.2f} relabelling")


def run(args: argparse.Namespace) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    record_run(args.out, args)
    cores = args.cores or int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 1)
    jobs = [(scale, chain, args.out / f"s{scale:g}_c{chain}.npz")
            for scale in args.scale for chain in range(args.chains)]
    todo = [job for job in jobs if not job[2].exists()]
    logger.info("integer sampler: %d chains to run, %d already in %s",
                len(todo), len(jobs) - len(todo), args.out)
    with ProcessPoolExecutor(max_workers=cores) as pool:
        futures = [pool.submit(run_chain, args.inputs, args.map, scale, chain, path, args.sweeps,
                               args.thin, args.within, args.relabel, args.seed)
                   for scale, chain, path in todo]
        for future in as_completed(futures):
            logger.info("%s", future.result())


# -- report ------------------------------------------------------------------


def cell_sets(inputs: PMEDMInputs, heldout: HeldOut) -> dict[str, dict]:
    """The scored leaf cells: loadings, level, published values and SEs."""
    split = inputs.Y_T.size
    fitted = {
        "tract": (inputs.X_T, inputs.Y_T, inputs.sigma_v[:split], inputs.tract_constraints),
        "block group": (inputs.X_B, inputs.Y_B, inputs.sigma_v[split:], inputs.bg_constraints),
    }
    sets = {}
    for level, (X, Y, v, names) in fitted.items():
        sets[f"fitted_{level}"] = (level, X, Y, v.reshape(Y.shape, order="F"), names)
    for level in fitted:
        sets[f"heldout_{level}"] = (level, heldout.X[level], heldout.Y[level], heldout.v[level],
                                    heldout.names[level])
    out = {}
    for name, (level, X, Y, v, names) in sets.items():
        leaf = [k for k, cell in enumerate(names) if not is_subtotal(cell)]
        out[name.replace(" ", "_")] = dict(level=level, X=sp.csc_matrix(X)[:, leaf],
                                           Y=Y[:, leaf], se=np.sqrt(v[:, leaf]))
    return out


def tabulate(draws: np.ndarray, inputs: PMEDMInputs, sets: dict[str, dict]
             ) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Per kept population: each set's counts ``(draws, cells)``, and the two
    distinct-records-per-household measures ``(draws, block groups)``."""
    A_T = sp.csr_matrix(inputs.A_T)
    published = inputs.Y_B[:, table_leaves(inputs.bg_constraints, "B25003")].sum(axis=1)
    zones = np.flatnonzero(published > 100)
    households = ~inputs.units["is_group_quarters"].to_numpy(bool)
    counts = {name: [] for name in sets}
    literal, redrawn = [], []
    for cells in draws:
        w = np.bincount(cells, minlength=inputs.q.size).reshape(inputs.q.shape)
        for name, s in sets.items():
            table = np.asarray((s["X"].T @ w.T).T)
            if s["level"] == "tract":
                table = A_T @ table
            counts[name].append(table.ravel())
        own = w[np.ix_(zones, households)]
        total = own.sum(axis=1)
        literal.append((own > 0).sum(axis=1) / np.maximum(total, 1))
        H = published[zones]
        share = own / np.maximum(total, 1)[:, None]
        with np.errstate(divide="ignore"):
            redrawn.append(-np.expm1(H[:, None] * np.log1p(-share)).sum(axis=1) / H)
    return ({name: np.array(value) for name, value in counts.items()},
            np.array(literal), np.array(redrawn))


def report(args: argparse.Namespace) -> None:
    az = import_arviz()
    inputs, heldout = PMEDMInputs.load(args.inputs), HeldOut.load(args.inputs)
    sets = cell_sets(inputs, heldout)
    by_scale: dict[float, list[Path]] = {}
    for path in sorted(args.out.glob("s*_c*.npz")):
        with np.load(path) as saved:
            by_scale.setdefault(float(saved["scale"]), []).append(path)
    rows = []
    for scale, paths in sorted(by_scale.items()):
        chains, quadratic, dh, dh_paper, seconds = [], [], [], [], 0.0
        for path in paths:
            with np.load(path) as saved:
                draws = saved["draws"]
                table, literal, redrawn = tabulate(draws[len(draws) // 2:], inputs, sets)
                q = saved["quadratic"]
                quadratic.append(q[len(q) // 2:] / float(saved["n_free"]))
                seconds += float(saved["seconds"])
                row = {"scale": scale, "concentration": float(saved["concentration"]),
                       "chains": len(paths), "sweeps": q.size,
                       "map_quadratic": float(saved["map_quadratic"]) / float(saved["n_free"])}
            chains.append(table)
            dh.append(literal)
            dh_paper.append(redrawn)
        row["quadratic"] = float(np.median(np.concatenate(quadratic)))
        for name, s in sets.items():
            x = np.stack([c[name] for c in chains]).astype(float)   # (chains, draws, cells)
            moving = x.std(axis=(0, 1)) > 0
            data = az.convert_to_dataset(x[:, :, moving])
            rhat = az.rhat(data)["x"].to_numpy()
            ess = az.ess(data)["x"].to_numpy()
            flat = x.reshape(-1, x.shape[-1])
            Y, se = s["Y"].ravel(), np.maximum(s["se"].ravel(), 1e-9)
            low, high = np.quantile(flat, [0.05, 0.95], axis=0)
            mean, sd = flat.mean(axis=0), flat.std(axis=0)
            row |= {
                f"{name}.rhat_p50": np.nanmedian(rhat), f"{name}.rhat_p99": np.nanquantile(rhat, .99),
                f"{name}.ess_p50": np.nanmedian(ess), f"{name}.ess_p1": np.nanquantile(ess, .01),
                f"{name}.z90": np.quantile(np.abs(mean - Y) / se, 0.90),
                f"{name}.sd_over_se": np.median(sd[Y > 0] / se[Y > 0]),
                f"{name}.covers": np.mean((low <= Y) & (Y <= high)),
                f"{name}.covers_pred": np.mean(np.abs(mean - Y) <= Z90 * np.hypot(sd, se)),
            }
        for name, value in (("dh", np.concatenate(dh)), ("dh_paper", np.concatenate(dh_paper))):
            row[f"{name}.median_bg"] = np.median(np.median(value, axis=1))
            row[f"{name}.least_bg"] = np.median(value.min(axis=1))
            row[f"{name}.worst"] = value.min()
        row["cpu_minutes"] = seconds / 60
        rows.append(row)
    if not rows:
        raise SystemExit(f"no chains in {args.out}; run the run step first")
    frame = pd.DataFrame(rows)
    frame.to_csv(args.out / "report.csv", index=False)
    print(frame.set_index("scale").T.to_string(float_format=lambda x: f"{x:.3g}"))


if __name__ == "__main__":
    arguments = parse_args()
    run(arguments) if arguments.step == "run" else report(arguments)
