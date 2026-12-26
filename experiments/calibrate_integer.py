"""Known-truth calibration of the integer populations on one PUMA: the latent
sampler (:mod:`pmedm_vb.solvers.latent`), or with ``--model dual`` the paper's
posterior over the multipliers (:mod:`pmedm_vb.solvers.dual_hmc`).

Each replicate takes a whole population as the truth, simulates its published
tables, fits them and scores the posterior against the truth itself::

    python experiments/calibrate_integer.py run --inputs INPUTS/4701502 \\
        --draws OUT/latent --out CAL --truths 2
    python experiments/calibrate_integer.py report --inputs INPUTS/4701502 --out CAL

**Truths**, ``--truths`` of each kind:

- ``model``: the last population of a chain in ``--draws`` (``run_integer.py
  --model latent``), so the fitted model's own kind of population;
- ``ipf``: a multinomial draw of ``N`` units from the PUMA's IPF fit, stopped
  after :data:`IPF_SWEEPS` sweeps;
- ``unseen``: as ``ipf``, but the truth uses a random half of the survey records
  and the fit has only the other half (``--split`` sets both shares), so no record of the truth is available to
  it. The multiplier prior sd is rescaled to leave ``tau`` in people unchanged;
- ``unseenmodel``: the same split as ``unseen``, but the truth is the last
  population of a latent chain fitted to the real tables with the truth's records
  (``--warmup`` iterations), which repeats records less than the IPF draw.

**Published tables**: the truth's totals on the fitted constraint rows plus
``N(0, Sigma)`` at the run's ``alpha``, without the model-error term ``tau^2``,
which only the fit adds. The rows, roll-up included, are the real PUMA's.

``--count-error c`` adds variance ``c^2`` times the published value to every
row's error in the fit, never in the truth. Fits with different ``c`` need
their own ``--out``; copy the ``truth_*.npz`` files to give them the same truths.
So do different ``--model``s.

``--model dual`` runs a truth's chains side by side in one process, so ``--cores``
is the number of truths fitted at once; ``--warmup`` and ``--iterations`` count HMC
trajectories, and ``--settle`` the household sweeps given to each population.

**report** scores leaf cells, by kind, set and true count: the share of truths
inside the central 90% interval, and inside the wider one of
:func:`run_integer.true_count_interval` (with ``N / n_fit``, plus ``N / n_truth``
when the truth is itself a sample, in place of ``N / n``); the mean and sd of
``(posterior mean - truth) / posterior sd`` (0 and 1 if calibrated); the interval's median width; and the posterior
mean's root mean square error over the published standard error's.
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pmedm_vb.assemble.heldout import HeldOut  # noqa: E402
from pmedm_vb.assemble.hierarchy import Hierarchy  # noqa: E402
from pmedm_vb.assemble.inputs import PMEDMInputs  # noqa: E402
from pmedm_vb.compare import import_arviz  # noqa: E402
from pmedm_vb.progress import logger, record_run  # noqa: E402
from pmedm_vb.rake import rake_ipf  # noqa: E402
from pmedm_vb.solvers.dual_hmc import DualPosterior, draw_populations, sample_dual  # noqa: E402
from pmedm_vb.solvers.integer import IntegerModel  # noqa: E402
from pmedm_vb.solvers.latent import Multipliers, sample_latent  # noqa: E402
from run_integer import MISSING_ERROR, cell_sets, tabulate, true_count_interval  # noqa: E402

#: A truth has to be plausible, not a converged fit.
IPF_SWEEPS = 60
#: Chains, warmup, iterations and thinning when not given.
DEFAULTS = {"latent": dict(chains=2, warmup=500, iterations=1500, thin=5),
            "dual": dict(chains=8, warmup=80, iterations=60, thin=1)}
KINDS = ("model", "ipf", "unseen", "unseenmodel")
SIZES = [-1, 0, 9, 49, np.inf]
SIZE_NAMES = ["0", "1-9", "10-49", "50+"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["run", "report"])
    parser.add_argument("--inputs", type=Path, required=True, help="one PUMA's assembled inputs")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=Path, help="run: folder of latent_c*.npz")
    parser.add_argument("--truths", type=int, default=2, help="of each kind")
    parser.add_argument("--kinds", nargs="+", choices=KINDS, default=list(KINDS))
    parser.add_argument("--model", choices=list(DEFAULTS), default="latent")
    parser.add_argument("--chains", type=int, help="default: 2 latent, 8 dual")
    parser.add_argument("--warmup", type=int, help="default: 500 latent, 80 dual")
    parser.add_argument("--iterations", type=int, help="default: 1500 latent, 60 dual")
    parser.add_argument("--thin", type=int, help="default: 5 latent, 1 dual")
    parser.add_argument("--settle", type=int, default=0, help="dual: household sweeps per population")
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--rollup", default="puma-rpruned", help="hierarchy level, without a prior")
    parser.add_argument("--prior-sd", type=float, default=3.0)
    parser.add_argument("--count-error", type=float, default=0.0, help="c")
    parser.add_argument("--missing-error", type=float, nargs=2, default=MISSING_ERROR,
                        metavar=("FITTED", "HELDOUT"), help="report: as in run_integer.py")
    parser.add_argument("--split", type=float, nargs=2, default=(0.5, 0.5),
                        metavar=("TRUTH", "FIT"), help="shares of the records, unseen kinds")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--cores", type=int, default=None)
    args = parser.parse_args()
    for name, value in DEFAULTS[args.model].items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    if args.model == "dual" and args.count_error:
        parser.error("--count-error is for the latent model")
    if min(args.split) <= 0.0 or sum(args.split) > 1.0:
        parser.error("--split needs two positive shares that sum to at most 1")
    if args.step == "run" and "model" in args.kinds and args.draws is None:
        parser.error("truths of kind 'model' need --draws")
    return args


def n_cores(args) -> int:
    return args.cores or int(os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 1)


# -- truths ------------------------------------------------------------------


def with_units(inputs: PMEDMInputs, units: np.ndarray) -> PMEDMInputs:
    """The problem with only these survey records."""
    return dataclasses.replace(
        inputs, q=inputs.q[:, units], X_T=sp.csr_matrix(inputs.X_T)[units],
        X_B=sp.csr_matrix(inputs.X_B)[units], n=units.size,
        units=inputs.units.iloc[units].reset_index(drop=True))


def problem(inputs: PMEDMInputs, args, full_n: int, **options) -> tuple[Hierarchy, IntegerModel]:
    level = f"{args.rollup}+prior{args.prior_sd * full_n / inputs.n:.12g}"
    return (Hierarchy.build(inputs, level, alpha=args.alpha),
            IntegerModel.build(inputs, alpha=args.alpha, hierarchy=level, **options))


def latent_truth(args, pool: np.ndarray, seed: int) -> np.ndarray:
    """Worker: one latent population of the real tables from these records."""
    inputs = PMEDMInputs.load(args.inputs)
    full_n = inputs.n
    inputs = with_units(inputs, pool)
    model = problem(inputs, args, full_n)[1]
    result = sample_latent(model, Multipliers.build(inputs, (0.5, 0.5)), model.q,
                           warmup=args.warmup, iterations=args.thin, thin=args.thin, seed=seed)
    logger.info("latent truth: lambda sds %s", result.scales[-1].round(2))
    return np.bincount(result.draws[-1], minlength=inputs.q.size).reshape(inputs.q.shape)


def split_records(args, i: int, n: int, rng=None) -> tuple[np.ndarray, np.ndarray]:
    """Split ``i`` of the records: the truth's and the fit's."""
    rng = rng or np.random.default_rng([args.seed, KINDS.index("unseen"), i])
    order = rng.permutation(n)
    first, second = (int(round(share * n)) for share in args.split)
    return np.sort(order[:first]), np.sort(order[first:first + second])


def make_truths(inputs: PMEDMInputs, args) -> None:
    """Write ``truth_<kind><i>.npz``: the truth ``T`` over all records, the records
    the fit may use, and the simulated tables ``y``."""
    h, model = problem(inputs, args, inputs.n)
    sigma = h.sigma(inputs, args.alpha, None, None)
    N, shape = model.N, inputs.q.shape
    fits = {}
    latent = {}
    if "unseenmodel" in args.kinds:
        todo = [i for i in range(args.truths)
                if not (args.out / f"truth_unseenmodel{i}.npz").exists()]
        with ProcessPoolExecutor(max_workers=n_cores(args)) as workers:
            jobs = {i: workers.submit(latent_truth, args, split_records(args, i, shape[1])[0],
                                      1000 * args.seed + 500 + i) for i in todo}
            latent = {i: job.result() for i, job in jobs.items()}
    for kind in args.kinds:
        for i in range(args.truths):
            path = args.out / f"truth_{kind}{i}.npz"
            if path.exists():
                continue
            rng = np.random.default_rng([args.seed, KINDS.index(kind), i])
            everyone = np.arange(shape[1])
            pool = fitted = everyone
            if kind == "model":
                source = sorted(args.draws.glob("latent_c*.npz"))[i]
                with np.load(source) as saved:
                    T = np.bincount(saved["draws"][-1], minlength=inputs.q.size).reshape(shape)
            elif kind == "unseenmodel":
                pool, fitted = split_records(args, i, shape[1])
                T = np.zeros(shape, dtype=np.int64)
                T[:, pool] = latent[i]
            else:
                if kind == "unseen":
                    pool, fitted = split_records(args, i, shape[1], rng)
                key = pool.tobytes()
                if key not in fits:
                    fits[key] = rake_ipf(with_units(inputs, pool), max_sweeps=IPF_SWEEPS).W
                W = np.clip(fits[key], 0.0, None)
                T = np.zeros(shape, dtype=np.int64)
                T[:, pool] = rng.multinomial(N, (W / W.sum()).ravel()).reshape(W.shape)
            y = model.X.T @ T.ravel().astype(float)
            y += np.sqrt(np.maximum(sigma.d - sigma.prior_var, 0.0)) * rng.standard_normal(y.size)
            if sigma.b is not None:
                y += sigma.b @ rng.standard_normal(sigma.b.shape[1])
            np.savez_compressed(path, T=T.astype(np.int32), fitted=fitted, y=y,
                                tau=np.sqrt(sigma.prior_var))
            logger.info("%s: %d records in the truth, %d open to the fit", path.name,
                        (T.sum(axis=0) > 0).sum(), fitted.size)


# -- fits --------------------------------------------------------------------


def load_fit(args, name: str) -> tuple[PMEDMInputs, HeldOut, np.ndarray, int]:
    """One truth's problem: the fit's records, simulated tables and the PUMA's ``n``."""
    inputs, heldout = PMEDMInputs.load(args.inputs), HeldOut.load(args.inputs)
    with np.load(args.out / f"truth_{name}.npz") as saved:
        units, y = saved["fitted"], saved["y"]
    full_n = inputs.n
    inputs = with_units(inputs, units)
    heldout = dataclasses.replace(
        heldout, X={level: sp.csr_matrix(X)[units] for level, X in heldout.X.items()})
    return inputs, heldout, y, full_n


def fit_dual(args, name: str) -> str:
    """Worker: every chain of the dual sampler on one simulated problem."""
    inputs, heldout, y, full_n = load_fit(args, name)
    hierarchy, model = problem(inputs, args, full_n, targets=y)
    post = DualPosterior(inputs, hierarchy, alpha=args.alpha, targets=y)
    result = sample_dual(post, chains=args.chains, warmup=args.warmup,
                         iterations=args.iterations, seed=1000 * args.seed)
    sets = cell_sets(inputs, heldout)
    for c in range(args.chains):
        draws, quadratic = draw_populations(post, model, result.xi[::args.thin, c],
                                            sweeps=args.settle, seed=1000 * args.seed + c)
        counts, distinct, _ = tabulate(draws, inputs, sets)
        np.savez_compressed(args.out / f"fit_{name}_c{c}.npz", settle=args.settle,
                            seconds=result.seconds / args.chains, distinct=distinct,
                            quadratic=quadratic / model.n_free,
                            **{f"counts_{key}": value for key, value in counts.items()})
    return f"{name}: {result.seconds / 60:.1f} min, accepted {result.accepted:.2f}"


def fit_chain(args, name: str, chain: int, path: Path) -> str:
    """Worker: one chain on one simulated problem; saves the scored cells' counts."""
    inputs, heldout, y, full_n = load_fit(args, name)
    model = problem(inputs, args, full_n, targets=y, count_error=args.count_error)[1]
    first = (0.5, 0.2)[chain % 2]
    result = sample_latent(model, Multipliers.build(inputs, (first, first)), model.q,
                           warmup=args.warmup, iterations=args.iterations, thin=args.thin,
                           seed=1000 * args.seed + chain)
    counts, distinct, _ = tabulate(result.draws, inputs, cell_sets(inputs, heldout))
    np.savez_compressed(path, count_error=args.count_error, scales=result.scales, seconds=result.seconds, distinct=distinct,
                        quadratic=result.quadratic / model.n_free,
                        **{f"counts_{key}": value for key, value in counts.items()})
    return (f"{path.name}: {result.seconds / 60:.1f} min, lambda sds "
            f"{np.median(result.scales, axis=0).round(2)}")


def run(args) -> None:
    args.out.mkdir(parents=True, exist_ok=True)
    record_run(args.out, args)
    make_truths(PMEDMInputs.load(args.inputs), args)
    jobs = [(f"{kind}{i}", c) for i in range(args.truths) for kind in args.kinds
            for c in range(args.chains)]
    todo = [(name, c, args.out / f"fit_{name}_c{c}.npz") for name, c in jobs]
    todo = [job for job in todo if not job[2].exists()]
    logger.info("calibration: %d chains to run", len(todo))
    if args.model == "dual":
        work = [(fit_dual, name) for name in dict.fromkeys(job[0] for job in todo)]
    else:
        work = [(fit_chain, *job) for job in todo]
    with ProcessPoolExecutor(max_workers=n_cores(args)) as pool:
        for future in as_completed([pool.submit(job[0], args, *job[1:]) for job in work]):
            logger.info("%s", future.result())


# -- report ------------------------------------------------------------------


def report(args) -> None:
    az = import_arviz()
    inputs, heldout = PMEDMInputs.load(args.inputs), HeldOut.load(args.inputs)
    sets = cell_sets(inputs, heldout)
    cells, mixing = [], []
    for truth in sorted(args.out.glob("truth_*.npz")):
        name = truth.stem.removeprefix("truth_")
        paths = sorted(args.out.glob(f"fit_{name}_c*.npz"))
        if not paths:
            continue
        with np.load(truth) as saved:
            T, tau, n_fit = saved["T"], float(saved["tau"]), saved["fitted"].size
        kind = name.rstrip("0123456789")
        used = (T.sum(axis=0) > 0).sum()
        weight = inputs.N * (1 / n_fit + (1 / used if kind.startswith("unseen") else 0.0))
        members = np.repeat(np.arange(T.size), T.ravel())
        true_counts, true_distinct, _ = tabulate(members[None], inputs, sets)
        chains = [dict(np.load(path)) for path in paths]
        c = float(chains[0].get("count_error", 0.0))
        row = {"truth": name, "chains": len(paths), "count_error": c,
               "minutes": sum(float(c["seconds"]) for c in chains) / 60,
               "quadratic": np.median([c["quadratic"] for c in chains]),
               "distinct": np.median([np.median(c["distinct"]) for c in chains]),
               "true_distinct": np.median(true_distinct)}
        if "scales" in chains[0]:
            scales = np.stack([c["scales"] for c in chains])
            row |= {"sd_tract": np.median(scales[..., 0]), "sd_bg": np.median(scales[..., 1]),
                    "sd_rhat": float(az.rhat(az.convert_to_dataset(scales))["x"].max())}
        for key, s in sets.items():
            x = np.stack([c[f"counts_{key}"] for c in chains]).astype(float)
            data = az.convert_to_dataset(x[..., x.std(axis=(0, 1)) > 0])
            row[f"rhat_{key}"] = float(az.rhat(data)["x"].quantile(0.5))
            row[f"ess_{key}"] = float(az.ess(data)["x"].quantile(0.5))
            flat, t = x.reshape(-1, x.shape[-1]), true_counts[key][0]
            low, high = np.quantile(flat, [0.05, 0.95], axis=0)
            mean, sd = flat.mean(axis=0), flat.std(axis=0)
            true_low, true_high = true_count_interval(
                mean, sd, tau=tau,
                missing_var=args.missing_error[key.startswith("heldout")]**2 * weight)
            cells.append(pd.DataFrame({
                "kind": kind, "truth": name, "set": key, "true": t, "mean": mean, "sd": sd,
                "low": low, "high": high, "se": s["se"].ravel(),
                "true_low": true_low, "true_high": true_high}))
        mixing.append(row)
    if not cells:
        raise SystemExit(f"no fits in {args.out}; run the run step first")
    mixing = pd.DataFrame(mixing).set_index("truth")
    mixing.to_csv(args.out / "mixing.csv")
    print(mixing.T.to_string(float_format=lambda x: f"{x:.3g}"))

    f = pd.concat(cells, ignore_index=True)
    f["error"] = f["mean"] - f["true"]
    f["covers"] = (f["low"] <= f["true"]) & (f["true"] <= f["high"])
    f["covers_error"] = (f["true_low"] <= f["true"]) & (f["true"] <= f["true_high"])
    f["z"] = np.where(f["sd"] > 0, f["error"] / f["sd"].where(f["sd"] > 0), np.nan)
    f["size"] = pd.cut(f["true"], SIZES, labels=SIZE_NAMES)
    f["width"] = f["high"] - f["low"]

    def score(g):
        return pd.Series({
            "cells": len(g), "covers": g["covers"].mean(), "covers_error": g["covers_error"].mean(),
            "width_error": (g["true_high"] - g["true_low"]).median(),
            "bias_z": g["z"].mean(), "sd_z": g["z"].std(), "width": g["width"].median(),
            "rmse_over_se": np.sqrt(np.square(g["error"]).mean() / np.square(g["se"]).mean())})

    by_truth = f[f["true"] > 0].groupby(["set", "kind", "truth"]).apply(score)
    by_size = f.groupby(["set", "kind", "size"], observed=True).apply(score)
    by_truth.to_csv(args.out / "by_truth.csv")
    by_size.to_csv(args.out / "by_size.csv")
    for title, table in (("cells with a true count above 0", by_truth), ("by true count", by_size)):
        print(f"\n{title}\n{table.to_string(float_format=lambda x: f'{x:.2f}')}")


if __name__ == "__main__":
    arguments = parse_args()
    run(arguments) if arguments.step == "run" else report(arguments)
