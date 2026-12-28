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

With ``--model latent`` the chains are those of
:func:`~pmedm_vb.solvers.latent.sample_latent`, ``latent_c<chain>.npz``:
``--sweeps`` counts iterations after ``--warmup``, each of ``--inner`` household
sweeps, and the odd chains also start with smaller scales. There is no
concentration to set. ``--model seeded`` is the same model in two steps
(:func:`~pmedm_vb.solvers.seeded.sample_seeded`): ``--sweeps`` counts trajectories
of the multipliers and one population is drawn for every ``--thin`` of them, by
``--settle`` household sweeps.

``--model dual`` draws populations from the paper's posterior over the multipliers
(:mod:`~pmedm_vb.solvers.dual_hmc`). Its chains run side by side in one process,
``--warmup`` and ``--sweeps`` count HMC trajectories (80 and 60 are reasonable), and
``--settle`` household sweeps move each population towards the tables (default none).

With ``--address-error`` each block group is a known number of addresses, occupied
or vacant (:mod:`pmedm_vb.assemble.addresses`). The **addresses** step first
downloads the address counts and writes ``addresses.npz`` beside the inputs::

    python experiments/run_integer.py addresses --inputs INPUTS --name NAME --out OUT
    python experiments/run_integer.py run --model dual --address-error 0.08 ...

With ``--dims`` the block groups' base weights follow their positions on that many
neighbourhood dimensions (:mod:`pmedm_vb.neighborhoods`). The **dimensions** step first
learns them from the state's other block groups and writes ``dimensions.npz`` beside the
inputs::

    python experiments/run_integer.py dimensions --inputs INPUTS --name NAME --out OUT
    python experiments/run_integer.py run --model dual --dims 3 ...

**report** drops the first half of each chain (none of a dual one) and writes ``<out>/report.csv``,
one row per scale or model:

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

It also writes ``<out>/intervals_<model>.csv``: every leaf cell's estimate and
90% interval for the true count. The populations hold only the survey's own
households, so their spread leaves out the error from households the survey
missed; :func:`true_count_interval` adds it here, and the populations are left
as they are. For the dual model the interval is the populations' own 5th to 95th
percentile: their spread already covers that error in ``calibrate_integer.py``.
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
from pmedm_vb.assemble.addresses import Addresses, apply_addresses, build_addresses
from pmedm_vb.assemble.heldout import HeldOut
from pmedm_vb.assemble.hierarchy import Hierarchy
from pmedm_vb.assemble.inputs import PMEDMInputs
from pmedm_vb.config import StudyArea
from pmedm_vb.compare import import_arviz
from pmedm_vb.neighborhoods import Dimensions, build_dimensions, neighborhood_weights
from pmedm_vb.progress import logger, record_run
from pmedm_vb.solvers.dual_hmc import DualPosterior, draw_populations, sample_dual
from pmedm_vb.solvers.integer import IntegerModel, default_concentration, sample_integer
from pmedm_vb.solvers.latent import Multipliers, sample_latent
from pmedm_vb.solvers.seeded import SmoothModel, category_rows, sample_seeded

Z90 = 1.6448536269514722
#: Error of a true count from households missing from the survey, as an sd per
#: ``sqrt(count * N / n)``: for tables the model was fitted to, and held-out ones.
#: Set on split halves of PUMA 4701502's records (``calibrate_integer.py``).
MISSING_ERROR = (0.255, 0.39)


def true_count_interval(mean, sd, *, tau: float, missing_var: float):
    """90% interval for true counts: the populations' ``sd``, the constant model
    error ``tau`` and ``missing_var`` per unit of count, taken as independent."""
    spread = Z90 * np.sqrt(np.square(sd) + tau**2 + missing_var * mean)
    return np.maximum(mean - spread, 0.0), mean + spread


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["addresses", "dimensions", "run", "report"])
    parser.add_argument("--inputs", type=Path, required=True, help="one PUMA's assembled inputs")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--map", type=Path, help="run: the PUMA's saved MAP fit")
    parser.add_argument("--model", choices=["dm", "latent", "seeded", "dual"], default="dm",
                        help="run: Dirichlet-multinomial base, or multinomial with latent lambda, "
                             "sampled exactly or in two steps; or the paper's posterior")
    parser.add_argument("--address-error", type=float,
                        help="run, dual: fix the block groups' addresses, with this relative error")
    parser.add_argument("--dims", type=int, default=0,
                        help="run, dual: neighbourhood dimensions of the base weights, 0 for none")
    parser.add_argument("--rate", type=float, default=1.0,
                        help="run, dual: learning rate, the loss's weight in the posterior")
    parser.add_argument("--name", help="addresses, dimensions: study area name, as run_map.py")
    parser.add_argument("--year", type=int, default=2024, help="addresses, dimensions: last year of the 5-year file")
    parser.add_argument("--warmup", type=int, default=300, help="latent, seeded, dual: iterations discarded")
    parser.add_argument("--settle", type=int,
                        help="household sweeps per population (default: seeded 20, dual 0)")
    parser.add_argument("--inner", type=int, default=1, help="latent: household sweeps per iteration")
    parser.add_argument("--scale", type=float, nargs="+", default=[1.0],
                        help="run: concentrations, as multiples of the default (about n)")
    parser.add_argument("--chains", type=int, default=4)
    parser.add_argument("--sweeps", type=int, default=1000)
    parser.add_argument("--thin", type=int, default=5)
    parser.add_argument("--within", type=float, default=0.8,
                        help="share of single replacements kept inside the household's block group")
    parser.add_argument("--relabel", type=float, default=0.5,
                        help="share of proposals that relabel a whole clump of copies")
    parser.add_argument("--prior-sd", type=float, default=3.0,
                        help="report: the +prior<sd> of the fitted hierarchy, for the intervals")
    parser.add_argument("--missing-error", type=float, nargs=2, default=MISSING_ERROR,
                        metavar=("FITTED", "HELDOUT"),
                        help="report: error from missing households, sd per sqrt(count * N / n)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cores", type=int, default=None,
                        help="processes (default: $SLURM_CPUS_PER_TASK, else all)")
    args = parser.parse_args()
    if args.settle is None:
        args.settle = 0 if args.model == "dual" else 20
    if args.step == "run" and args.map is None:
        parser.error("run needs --map")
    if args.step in ("addresses", "dimensions") and not args.name:
        parser.error(f"{args.step} needs --name")
    if args.dims and args.model != "dual":
        parser.error("--dims is for the dual model")
    if args.address_error is not None and (args.model != "dual" or args.settle):
        parser.error("--address-error is for the dual model without household sweeps")
    if args.rate != 1 and (args.model != "dual" or args.settle):
        parser.error("--rate is for the dual model without household sweeps")
    return args


# -- run ---------------------------------------------------------------------


def load_problem(args: argparse.Namespace):
    """The inputs, the MAP's weights, its hierarchy level and its error options."""
    with np.load(args.map) as fit:
        weights, alpha = fit["W"], float(fit["alpha"])
        hierarchy, taper = str(fit["hierarchy"]), str(fit["taper"])
        floor = str(fit["variance_floor"])
    if floor not in ("none", "zero"):
        floor = float(floor)
    options = dict(alpha=alpha, taper=None if taper == "none" else taper,
                   variance_floor=None if floor == "none" else floor)
    return PMEDMInputs.load(args.inputs), weights, hierarchy, options


def write_addresses(args: argparse.Namespace) -> None:
    inputs = PMEDMInputs.load(args.inputs)
    area = StudyArea(name=args.name, state=inputs.puma[:2], year=args.year)
    build_addresses(area, inputs).save(args.inputs)


def write_dimensions(args: argparse.Namespace) -> None:
    puma = PMEDMInputs.load(args.inputs).puma
    area = StudyArea(name=args.name, state=puma[:2], year=args.year)
    build_dimensions(area, puma).save(args.inputs)


def run_dual(args: argparse.Namespace) -> str:
    """Every chain of the dual sampler, saved to ``dual_c<chain>.npz``."""
    inputs, weights, hierarchy, options = load_problem(args)
    if args.dims:
        inputs = neighborhood_weights(inputs, Dimensions.load(args.inputs),
                                      Hierarchy.build(inputs, hierarchy, **options),
                                      count=args.dims, **options)
    sizes = None
    if args.address_error is not None:
        inputs, sizes = Addresses.load(args.inputs).apply(inputs, args.address_error)
        weights = np.hstack([weights, np.zeros((len(weights), 1))])
    model = IntegerModel.build(inputs, hierarchy=hierarchy, **options)
    tempered = inputs.tempered(args.rate)
    post = DualPosterior(tempered, Hierarchy.build(tempered, hierarchy, **options), sizes=sizes,
                         **options)
    result = sample_dual(post, chains=args.chains, warmup=args.warmup, iterations=args.sweeps,
                         seed=1000 * args.seed)
    for c in range(args.chains):
        draws, quadratic = draw_populations(post, model, result.xi[::args.thin, c],
                                            sweeps=args.settle, within=args.within,
                                            seed=1000 * args.seed + c)
        np.savez_compressed(
            args.out / f"dual_c{c}.npz", draws=draws, xi=result.xi[::args.thin, c],
            quadratic=quadratic, accepted=result.accepted, seconds=result.seconds / args.chains,
            thin=args.thin, settle=args.settle, n_free=model.n_free, scale=np.nan,
            concentration=np.nan,
            address_error=np.nan if sizes is None else args.address_error, rate=args.rate,
            dims=args.dims,
            map_quadratic=model.quadratic(model.errors(weights.ravel())))
    return f"dual: {args.chains} chains, {result.seconds / 60:.1f} min, accepted {result.accepted:.2f}"


def run_chain(args: argparse.Namespace, scale: float | None, chain: int, path: Path) -> str:
    """Worker: one chain, saved to ``path``; ``scale`` is None for the latent models."""
    inputs, weights, hierarchy, options = load_problem(args)
    model = IntegerModel.build(
        inputs, hierarchy=hierarchy, **options,
        concentration=(scale or 1.0) * default_concentration(inputs.n, inputs.N),
    )
    start = "map" if chain % 2 == 0 else "base"
    start_weights = weights if start == "map" else model.q
    common = dict(thin=args.thin, seed=1000 * args.seed + chain, within=args.within)
    first = 0.5 if start == "map" else 0.1
    if args.model == "seeded":
        rows = category_rows(inputs, Hierarchy.build(inputs, hierarchy, **options))
        smooth = SmoothModel(model, Multipliers.build(inputs, (first, first)), rows)
        result = sample_seeded(smooth, start_weights, warmup=args.warmup, iterations=args.sweeps,
                               sweeps=args.settle, **common)
        extra = dict(scale=np.nan, concentration=np.nan, scales=result.scales, step=result.step)
        kinds = ("between block groups", "within", "HMC")
    elif scale is None:
        result = sample_latent(model, Multipliers.build(inputs, (first, first)), start_weights,
                               warmup=args.warmup, iterations=args.sweeps, sweeps=args.inner,
                               **common)
        extra = dict(scale=np.nan, concentration=np.nan, scales=result.scales, step=result.step)
        kinds = ("between block groups", "within", "HMC", "tract scale", "block group scale")
    else:
        result = sample_integer(model, start_weights, sweeps=args.sweeps, relabel=args.relabel,
                                **common)
        extra = dict(scale=scale, concentration=model.concentration)
        kinds = ("PUMA-wide", "within block group", "relabelling")
    np.savez_compressed(
        path, draws=result.draws, quadratic=result.quadratic, occupied=result.occupied,
        accepted=result.accepted, seconds=np.sum(result.seconds), stages=result.seconds, start=start, thin=args.thin,
        n_free=model.n_free, map_quadratic=model.quadratic(model.errors(weights.ravel())), **extra,
    )
    rates = ", ".join(f"{rate:.2f} {kind}" for rate, kind in zip(result.accepted, kinds))
    return f"{path.name}: start={start}, {np.sum(result.seconds) / 60:.1f} min, accepted {rates}"


def run(args: argparse.Namespace) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    record_run(args.out, args)
    cores = args.cores or int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 1)
    models = ([(a, f"s{a:g}") for a in args.scale] if args.model == "dm"
              else [(None, args.model)])
    jobs = [(scale, chain, args.out / f"{name}_c{chain}.npz")
            for scale, name in models for chain in range(args.chains)]
    todo = [job for job in jobs if not job[2].exists()]
    logger.info("integer sampler: %d chains to run, %d already in %s",
                len(todo), len(jobs) - len(todo), args.out)
    if args.model == "dual":  # its chains run together
        if todo:
            logger.info("%s", run_dual(args))
        return
    with ProcessPoolExecutor(max_workers=cores) as pool:
        futures = [pool.submit(run_chain, args, scale, chain, path) for scale, chain, path in todo]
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
                                           Y=Y[:, leaf], se=np.sqrt(v[:, leaf]),
                                           names=[names[k] for k in leaf])
    return out


def tabulate(draws: np.ndarray, inputs: PMEDMInputs, sets: dict[str, dict]
             ) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Per kept population: each set's counts ``(draws, cells)``, and the two
    distinct-records-per-household measures ``(draws, block groups)``."""
    A_T = sp.csr_matrix(inputs.A_T)
    published = inputs.Y_B[:, table_leaves(inputs.bg_constraints, "B25003")].sum(axis=1)
    zones = np.flatnonzero(published > 100)
    households = ~inputs.units["is_group_quarters"].to_numpy(bool)
    if "is_vacant" in inputs.units:
        households &= ~inputs.units["is_vacant"].to_numpy(bool)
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
    plain = inputs, cell_sets(inputs, heldout)
    by_model: dict[str, list[Path]] = {}
    for path in sorted(args.out.glob("*_c*.npz")):
        by_model.setdefault(path.stem.rsplit("_c", 1)[0], []).append(path)
    rows = []
    for name, paths in sorted(by_model.items()):
        chains, scales, quadratic, dh, dh_paper, seconds = [], [], [], [], [], 0.0
        inputs, sets = plain
        with np.load(paths[0]) as saved:
            error = float(saved["address_error"]) if "address_error" in saved else np.nan
        if np.isfinite(error):  # the draws have a vacant record; score the published tables
            inputs, wider, _ = apply_addresses(plain[0], heldout, args.inputs, error)
            sets = {name: s | {k: plain[1][name][k] for k in ("Y", "se")}
                    for name, s in cell_sets(inputs, wider).items()}
        for path in paths:
            with np.load(path) as saved:
                draws, q = saved["draws"], saved["quadratic"]
                skip = 0.0 if name == "dual" else 0.5  # a dual chain has no warmup left
                first = int(skip * len(draws))
                table, literal, redrawn = tabulate(draws[first:], inputs, sets)
                quadratic.append(q[int(skip * len(q)):] / float(saved["n_free"]))
                seconds += float(saved["seconds"])
                row = {"model": name, "concentration": float(saved["concentration"]),
                       "chains": len(paths), "sweeps": q.size, "populations": len(paths) * (len(draws) - first),
                       "map_quadratic": float(saved["map_quadratic"]) / float(saved["n_free"])}
                if "scales" in saved:
                    scales.append(saved["scales"][len(saved["scales"]) // 2:])
            chains.append(table)
            dh.append(literal)
            dh_paper.append(redrawn)
        row["quadratic"] = float(np.median(np.concatenate(quadratic)))
        if scales:
            x = np.stack(scales)
            rhat = az.rhat(az.convert_to_dataset(x))["x"].to_numpy()
            for k, level in enumerate(("tract", "block_group")):
                row[f"lambda_sd.{level}"] = np.median(x[..., k])
                row[f"lambda_sd.{level}.rhat"] = rhat[k]
        intervals = []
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
            areas = (inputs.tracts["tract_geoid"] if s["level"] == "tract"
                     else inputs.block_groups["block_group_geoid"]).to_numpy()
            true_low, true_high = true_count_interval(
                mean, sd, tau=inputs.N / (inputs.n * args.prior_sd),
                missing_var=args.missing_error[name.startswith("heldout")]**2 * inputs.N / inputs.n)
            if row["model"] == "dual":
                true_low, true_high = low, high
            intervals.append(pd.DataFrame({
                "set": name.split("_")[0], "level": s["level"],
                "area": np.repeat(areas, len(s["names"])), "cell": np.tile(s["names"], areas.size),
                "published": Y, "published_se": s["se"].ravel(), "estimate": mean,
                "population_sd": sd, "low90": true_low, "high90": true_high}))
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
        pd.concat(intervals).to_csv(args.out / f"intervals_{row['model']}.csv", index=False,
                                    float_format="%.6g")
        row["cpu_minutes"] = seconds / 60
        rows.append(row)
    if not rows:
        raise SystemExit(f"no chains in {args.out}; run the run step first")
    frame = pd.DataFrame(rows)
    frame.to_csv(args.out / "report.csv", index=False)
    print(frame.set_index("model").T.to_string(float_format=lambda x: f"{x:.3g}"))


if __name__ == "__main__":
    arguments = parse_args()
    {"addresses": write_addresses, "dimensions": write_dimensions, "run": run,
     "report": report}[arguments.step](arguments)
