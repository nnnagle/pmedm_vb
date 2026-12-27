"""Repeat the ACS on a known population and score the integer populations.

One population stands for the truth; systematic samples of it give the published
estimates, their replicate covariance and the survey records, all from the same
households, and each sample is fitted as a real PUMA is::

    python experiments/repeat_acs.py truth  --name plainfield --state 34 --puma 3401903 --out OUT
    python experiments/repeat_acs.py design --out OUT
    python experiments/repeat_acs.py fit    --out OUT --samples 3
    python experiments/repeat_acs.py report --out OUT

**truth**: ``N`` units of the PUMA, from the whole state's PUMS records. The
state's records are tilted to the PUMA's published totals; ``--pool`` of them,
drawn in proportion to those weights, are fitted to the PUMA's published tract
and block group tables (the mode, with the run's ``alpha`` and prior), and the
population is one multinomial draw from that fit. With ``--match all`` the truth
is fitted to the held-out tables as well, so that they too look like the PUMA's
real ones; every published line is then its own row with its published variance
(``alpha = 1``, no roll-up). The fits to the samples never see those tables.

**A sample** sorts the population by tract and block group, at random within a
block group, and takes every ``--interval``-th unit from a random start. Weights
are the interval: no nonresponse and no raking. The 80 successive difference
replicates follow the ACS Design and Methodology report (2022, chapter 12): two
rows of a Hadamard matrix of order 80 to each sampled unit in sort order, the
first row unused, from a sequence of 780 row pairs that repeats. Which 780 pairs
the ACS uses is not in the report; here they are loops through the 79 rows in
steps of 1, 2, ..., 10. Deviations carry the finite population correction
``sqrt(1 - 1/interval)``, as the ACS 5-year replicate weights include one. A cell
without replicate spread gets the modelled variance ``w k``, as published ones do.

The **survey records** are a simple random part of the sample, as many as the
PUMA's real PUMS records.

**design** draws ``--repeats`` samples without fitting any, and compares the
estimates' actual errors with their replicate variances.

**report** scores leaf cells against the truth: the coverage of the populations'
central 90% intervals, and of ``estimate +- 1.645 se`` for the simulated
published tables themselves (``direct``).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))

from calibrate_integer import SIZE_NAMES, SIZES, problem  # noqa: E402
from pmedm_vb.assemble.heldout import HeldOut  # noqa: E402
from pmedm_vb.assemble.inputs import PMEDMInputs  # noqa: E402
from pmedm_vb.compare import import_arviz  # noqa: E402
from pmedm_vb.data.variance import N_REPLICATES, SDR_FACTOR, k_value  # noqa: E402
from pmedm_vb.progress import logger, record_run  # noqa: E402
from pmedm_vb.solvers.dual_hmc import (DualPosterior, draw_populations, find_mode,  # noqa: E402
                                       sample_dual)
from run_integer import cell_sets, tabulate  # noqa: E402

LEVELS = ("tract", "block group")
#: Row pairs before the replicate assignment repeats.
ROW_PAIRS = 780
Z90 = 1.6448536269514722


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("truth", "design", "fit", "report"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--name", help="study area name, as run_map.py")
    parser.add_argument("--state", help="state FIPS code")
    parser.add_argument("--year", type=int, default=2024, help="last year of the 5-year file")
    parser.add_argument("--puma", help="state and PUMA code")
    parser.add_argument("--inputs", type=Path, help="the PUMA's assembled inputs")
    parser.add_argument("--pool", type=int, default=40000, help="state records open to the truth")
    parser.add_argument("--match", choices=("fitted", "all"), default="fitted",
                        help="the real tables the truth is fitted to")
    parser.add_argument("--interval", type=int, default=12)
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=200, help="samples of the design step")
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--rollup", default="puma-rpruned")
    parser.add_argument("--prior-sd", type=float, default=3.0)
    parser.add_argument("--chains", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=80)
    parser.add_argument("--iterations", type=int, default=60)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if args.step == "truth" and not (args.state and args.puma and args.inputs):
        parser.error("the truth step needs --state, --puma and --inputs")
    return args


# -- truth -------------------------------------------------------------------


def state_records(args, inputs: PMEDMInputs, heldout: HeldOut):
    """Every record of the state: its weight, whether it is a group-quarters person,
    and its loadings on the fitted and held-out tables."""
    from pmedm_vb.assemble.allcells import constraint_tables, heldout_set
    from pmedm_vb.assemble.households import build_units, person_counts
    from pmedm_vb.config import StudyArea

    area = StudyArea(name=args.name or args.puma, state=args.state, year=args.year)
    fitted = constraint_tables(area, "all")
    held = [t for level in LEVELS for t in heldout_set(area, level, "all")]
    units = build_units(area, None, [*fitted, *held])
    X = {}
    for part, tables, names in (
            ("fitted", fitted, {"tract": inputs.tract_constraints,
                                "block group": inputs.bg_constraints}),
            ("heldout", held, heldout.names)):
        for level in LEVELS:
            # One table at a time: a dense frame of them all does not fit in memory.
            blocks = [person_counts(units, [t]) for t in tables if t.geography == level]
            labels = [name for b in blocks for name in b.columns]
            if labels != list(names[level]):
                raise ValueError(f"{part} {level}: the state's columns are not the PUMA's")
            X[part, level] = sp.hstack([sp.csr_matrix(b.to_numpy(np.float32)) for b in blocks],
                                       format="csr")
    frame = units.units.reset_index()[["SERIALNO", "weight", "is_group_quarters"]]
    keep = np.flatnonzero(frame["weight"].to_numpy() > 0)
    return frame.iloc[keep].reset_index(drop=True), {key: x[keep] for key, x in X.items()}


def tilt_to_totals(X: sp.csr_matrix, weight: np.ndarray, inputs: PMEDMInputs) -> np.ndarray:
    """The records' shares, closest to their weights, meeting the PUMA's tract-table
    totals within their published error."""
    split = inputs.Y_T.size
    y = inputs.Y_T.sum(axis=0) / inputs.N
    v = inputs.sigma_v[:split].reshape(inputs.Y_T.shape, order="F").sum(axis=0)
    ridge = inputs.n * v / inputs.N**2
    log_q, lam = np.log(weight / weight.sum()), np.zeros(y.size)

    def value(lam):
        a = log_q - X @ lam
        top = a.max()
        p = np.exp(a - top)
        total = p.sum()
        return y @ lam + top + np.log(total) + 0.5 * ridge @ lam**2, p / total

    f, p = value(lam)
    for _ in range(200):
        mean = X.T @ p
        gradient = y - mean + ridge * lam
        H = (X.T @ sp.diags(p) @ X).toarray() - np.outer(mean, mean) + np.diag(ridge)
        step = -np.linalg.solve(H, gradient)
        if -gradient @ step < 1e-10:
            return p
        length = 1.0
        while True:
            new_f, new_p = value(lam + length * step)
            if new_f <= f + 1e-4 * length * (gradient @ step):
                break
            length /= 2
            if length < 1e-10:
                return p
        lam, f, p = lam + length * step, new_f, new_p
    raise RuntimeError("the tilt to the PUMA's totals did not converge")


def with_heldout(inputs: PMEDMInputs, heldout: HeldOut) -> PMEDMInputs:
    """The problem with the held-out tables as further constraints, no covariances."""
    split = inputs.Y_T.size
    t, b = heldout.names["tract"], heldout.names["block group"]
    return dataclasses.replace(
        inputs, X_T=sp.hstack([inputs.X_T, heldout.X["tract"]], format="csr"),
        X_B=sp.hstack([inputs.X_B, heldout.X["block group"]], format="csr"),
        Y_T=np.hstack([inputs.Y_T, heldout.Y["tract"]]),
        Y_B=np.hstack([inputs.Y_B, heldout.Y["block group"]]),
        sigma_v=np.concatenate([
            inputs.sigma_v[:split], heldout.v["tract"].ravel(order="F"),
            inputs.sigma_v[split:], heldout.v["block group"].ravel(order="F")]),
        sigma_l=None, tract_constraints=[*inputs.tract_constraints, *t],
        bg_constraints=[*inputs.bg_constraints, *b])


def draw_pool(p: np.ndarray, size: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """About ``size`` records, each kept with a chance in proportion to ``p`` up to 1,
    and the shares that make up for the chances."""
    chance = np.minimum(1.0, size * p)
    for _ in range(50):
        free = chance < 1
        chance[free] = np.minimum(1.0, p[free] * (size - (~free).sum()) / p[free].sum())
    pool = np.flatnonzero(rng.random(p.size) < chance)
    share = p[pool] / chance[pool]
    keep = share > 0
    return pool[keep], share[keep] / share[keep].sum()


def make_truth(args) -> None:
    """Write ``truth.npz`` (units by block group and record, the records' loadings
    beside it) and ``truth.json``."""
    clock = time.perf_counter()
    rng = np.random.default_rng([args.seed, 0])
    inputs, heldout = PMEDMInputs.load(args.inputs), HeldOut.load(args.inputs)
    frame, X = state_records(args, inputs, heldout)
    logger.info("truth: %d state records, %.0f s", len(frame), time.perf_counter() - clock)
    level, alpha = f"{args.rollup}+prior{args.prior_sd:g}", args.alpha
    XT, XB = X["fitted", "tract"], X["fitted", "block group"]
    if args.match == "all":
        level, alpha = f"tract+prior{args.prior_sd:g}", 1.0
        inputs = with_heldout(inputs, heldout)
        XT = sp.hstack([XT, X["heldout", "tract"]], format="csr")
        XB = sp.hstack([XB, X["heldout", "block group"]], format="csr")
    p = tilt_to_totals(XT.astype(float), frame["weight"].to_numpy(float), inputs)
    pool, share = draw_pool(p, args.pool, rng)
    logger.info("truth: tilted to the PUMA's totals (as many as %.0f equal records), "
                "%d in the pool, %.0f s", 1 / np.square(p).sum(), pool.size,
                time.perf_counter() - clock)
    pooled = dataclasses.replace(
        inputs, X_T=XT[pool].astype(float), X_B=XB[pool].astype(float),
        q=np.outer(np.full(inputs.n_zones, 1 / inputs.n_zones), share),
        units=frame.iloc[pool].reset_index(drop=True))
    from pmedm_vb.assemble.hierarchy import Hierarchy

    h = Hierarchy.build(pooled, level, alpha=alpha)
    post = DualPosterior(pooled, h, alpha=alpha)
    W = post.weights(find_mode(post))
    logger.info("truth: fitted to the PUMA's tables, %.0f s", time.perf_counter() - clock)
    N = int(round(inputs.N))
    T = rng.multinomial(N, (W / W.sum()).ravel()).reshape(W.shape)
    used = np.flatnonzero(T.sum(axis=0))
    T = T[:, used]
    zone, record = np.nonzero(T)
    args.out.mkdir(parents=True, exist_ok=True)
    pooled.units.iloc[used].reset_index(drop=True).to_parquet(args.out / "truth_units.parquet")
    for (part, level), x in X.items():
        sp.save_npz(args.out / f"truth_X_{part}_{level.replace(' ', '_')}.npz", x[pool][used])
    np.savez_compressed(args.out / "truth.npz", zone=np.repeat(zone, T[zone, record]),
                        record=np.repeat(record, T[zone, record]))
    copies = T.sum(axis=0)
    summary = {"inputs": str(args.inputs.resolve()), "N": N, "state_records": len(frame),
               "pool": int(pool.size), "records_in_truth": int(used.size),
               "share_of_units_with_a_copy": float(copies[copies > 1].sum() / N),
               "mean_copies": float((copies * copies).sum() / N),
               "seconds": time.perf_counter() - clock}
    (args.out / "truth.json").write_text(json.dumps(summary, indent=1) + "\n")
    logger.info("truth: %s", summary)


# -- the survey --------------------------------------------------------------


def hadamard_80() -> np.ndarray:
    """Paley's Hadamard matrix of order 79 + 1, its first row all ones."""
    q = 79
    character = -np.ones(q, dtype=int)
    character[np.unique(np.arange(1, q) ** 2 % q)] = 1
    character[0] = 0
    H = np.ones((q + 1, q + 1), dtype=int)
    H[1:, 1:] = character[(np.arange(q)[:, None] - np.arange(q)) % q] - np.eye(q, dtype=int)
    H[0] = 1
    H[1:, 0] = 1
    if not np.array_equal(H @ H.T, (q + 1) * np.eye(q + 1, dtype=int)):
        raise AssertionError("not a Hadamard matrix")
    return H


def replicate_factors() -> np.ndarray:
    """``(ROW_PAIRS, 80)`` replicate factors less one."""
    H = hadamard_80()
    rows = 79
    step = np.arange(ROW_PAIRS) // rows + 1
    first = np.arange(ROW_PAIRS) % rows * step % rows
    return 2**-1.5 * (H[1 + first] - H[1 + (first + step) % rows])


class Truth:
    """The population, its tables and its samples."""

    def __init__(self, out: Path) -> None:
        self.about = json.loads((out / "truth.json").read_text())
        self.inputs = PMEDMInputs.load(self.about["inputs"])
        self.heldout = HeldOut.load(self.about["inputs"])
        self.units = pd.read_parquet(out / "truth_units.parquet")
        with np.load(out / "truth.npz") as saved:
            self.zone, self.record = saved["zone"], saved["record"]
        self.X = {(part, level): sp.load_npz(
            out / f"truth_X_{part}_{level.replace(' ', '_')}.npz").astype(float)
            for part in ("fitted", "heldout") for level in LEVELS}
        self.zone_tract = self.inputs.zone_tracts()
        self.areas = {"tract": len(self.inputs.tracts), "block group": self.inputs.n_zones}
        self.factors = replicate_factors()
        ones = np.ones(self.zone.size)
        self.tables = {key: self._cells(key, self.zone, self.record) @ ones for key in self.X}
        self.people = np.asarray(sum(self.X["fitted", "tract"][:, k] for k in self._people()).todense())[:, 0]

    def _people(self) -> list[int]:
        """The tract columns that count every resident once."""
        from pmedm_vb.assemble.allcells import table_leaves

        return table_leaves(self.inputs.tract_constraints, "B03002")

    def _cells(self, key, zone, record) -> sp.csr_matrix:
        """``(areas * categories, units)`` loadings, areas running fastest."""
        level = key[1]
        area = self.zone_tract[zone] if level == "tract" else zone
        x = self.X[key][record].tocoo()
        rows = area[x.row] + self.areas[level] * x.col
        return sp.csr_matrix((x.data, (rows, x.row)),
                             shape=(self.areas[level] * x.shape[1], zone.size))

    def sample(self, interval: int, rng) -> tuple[np.ndarray, dict, dict, dict]:
        """One systematic sample: its units, and per table set the estimates, their
        replicate deviations and their variances."""
        order = np.lexsort((rng.random(self.zone.size), self.zone))
        taken = order[rng.integers(interval)::interval]
        zone, record = self.zone[taken], self.record[taken]
        deviation = (interval * np.sqrt(1 - 1 / interval)
                     * self.factors[np.arange(taken.size) % ROW_PAIRS])
        y, L, v = {}, {}, {}
        for key in self.X:
            level = key[1]
            C = self._cells(key, zone, record)
            y[key] = interval * np.asarray(C.sum(axis=1)).ravel()
            L[key] = C @ deviation
            s = SDR_FACTOR * np.square(L[key]).sum(axis=1)
            area = self.zone_tract[zone] if level == "tract" else zone
            people = interval * np.bincount(area, weights=self.people[record],
                                            minlength=self.areas[level])
            zero = interval * np.array([k_value(p) for p in people], dtype=float)
            v[key] = np.where(s > 1e-9, s, np.tile(zero, s.size // zero.size))
        return taken, y, L, v

    def shape(self, key, x: np.ndarray) -> np.ndarray:
        return x.reshape(self.areas[key[1]], -1, order="F")

    def problem(self, interval: int, rng) -> tuple[PMEDMInputs, HeldOut]:
        """One sample as a PUMA's inputs and held-out tables."""
        taken, y, L, v = self.sample(interval, rng)
        n = min(self.inputs.n, taken.size)
        units = np.sort(self.record[rng.choice(taken, n, replace=False)])
        N = float(interval * taken.size)
        frame = self.units.iloc[units].reset_index(drop=True)
        frame["weight"] = N / n
        fitted = [("fitted", level) for level in LEVELS]
        X = {key: sp.csr_matrix(x[units]) for key, x in self.X.items()}
        inputs = dataclasses.replace(
            self.inputs, X_T=X[fitted[0]], X_B=X[fitted[1]],
            q=np.full((self.inputs.n_zones, n), 1 / (n * self.inputs.n_zones)), n=n, N=N,
            Y_T=self.shape(fitted[0], y[fitted[0]]), Y_B=self.shape(fitted[1], y[fitted[1]]),
            sigma_v=np.concatenate([v[key] for key in fitted]),
            sigma_l=np.vstack([L[key] for key in fitted]), units=frame)
        inputs.validate()
        held = {level: ("heldout", level) for level in LEVELS}
        return inputs, HeldOut(X={level: X[key] for level, key in held.items()},
                               Y={level: self.shape(key, y[key]) for level, key in held.items()},
                               v={level: self.shape(key, v[key]) for level, key in held.items()},
                               names=self.heldout.names)


def leaves(names) -> np.ndarray:
    from pmedm_vb.assemble.allcells import is_subtotal

    return np.array([not is_subtotal(name) for name in names])


def truth_leaves(truth: Truth) -> dict[str, np.ndarray]:
    """Per scored set (:func:`run_integer.cell_sets`), the true counts."""
    names = {("fitted", "tract"): truth.inputs.tract_constraints,
             ("fitted", "block group"): truth.inputs.bg_constraints,
             ("heldout", "tract"): truth.heldout.names["tract"],
             ("heldout", "block group"): truth.heldout.names["block group"]}
    return {f"{key[0]}_{key[1].replace(' ', '_')}":
            truth.shape(key, truth.tables[key])[:, leaves(names[key])].ravel()
            for key in truth.X}


def design(args) -> None:
    """Compare the estimates' errors over repeated samples with their variances."""
    truth = Truth(args.out)
    rng = np.random.default_rng([args.seed, 1])
    sums = {key: np.zeros((5, t.size)) for key, t in truth.tables.items()}
    totals = {key: [] for key in truth.tables}
    for _ in range(args.repeats):
        _, y, L, v = truth.sample(args.interval, rng)
        for key, t in truth.tables.items():
            error = y[key] - t
            s = SDR_FACTOR * np.square(L[key]).sum(axis=1)
            sums[key] += [error, error**2, s, v[key], np.abs(error) <= Z90 * np.sqrt(v[key])]
            shape = (truth.areas[key[1]], -1)
            whole = L[key].reshape(*shape, N_REPLICATES, order="F").sum(axis=0)
            totals[key].append([error.reshape(shape, order="F").sum(axis=0)**2,
                                SDR_FACTOR * np.square(whole).sum(axis=1)])
    rows = []
    for key, t in truth.tables.items():
        names = {"tract": truth.inputs.tract_constraints, "block group": truth.inputs.bg_constraints}
        name = (names if key[0] == "fitted" else truth.heldout.names)[key[1]]
        leaf = np.repeat(leaves(name), truth.areas[key[1]])
        mean, square, s, v, covers = sums[key] / args.repeats
        size = pd.cut(t, SIZES, labels=SIZE_NAMES)
        for label in SIZE_NAMES:
            g = leaf & (np.asarray(size) == label)
            rows.append({"set": " ".join(key), "size": label, "cells": g.sum(),
                         "bias": mean[g].mean(), "variance": square[g].mean(),
                         "sdr": s[g].mean(), "sdr_ratio": s[g].sum() / max(square[g].sum(), 1e-9),
                         "used_ratio": v[g].sum() / max(square[g].sum(), 1e-9),
                         "covers": covers[g].mean()})
        square, s = np.mean(totals[key], axis=0)
        g = leaves(name) & (square > 0)
        rows.append({"set": " ".join(key), "size": "PUMA", "cells": g.sum(),
                     "variance": square[g].mean(), "sdr": s[g].mean(),
                     "sdr_ratio": np.median(s[g] / square[g])})
    frame = pd.DataFrame(rows).set_index(["set", "size"])
    frame.to_csv(args.out / "design.csv")
    print(frame.to_string(float_format=lambda x: f"{x:.3g}"))


# -- fits --------------------------------------------------------------------


def fit(args) -> None:
    truth = None
    for i in range(1, args.samples + 1):
        folder = args.out / f"sample{i}"
        if (folder / "fit.npz").exists():
            continue
        truth = truth or Truth(args.out)
        inputs, heldout = truth.problem(args.interval, np.random.default_rng([args.seed, 2, i]))
        inputs.save(folder)
        heldout.save(folder)
        h, model = problem(inputs, args, inputs.n)
        post = DualPosterior(inputs, h, alpha=args.alpha)
        result = sample_dual(post, chains=args.chains, warmup=args.warmup,
                             iterations=args.iterations, seed=1000 * args.seed + i)
        sets = cell_sets(inputs, heldout)
        counts, quadratic, distinct = {name: [] for name in sets}, [], []
        for c in range(args.chains):
            draws, e = draw_populations(post, model, result.xi[:, c],
                                        seed=1000 * args.seed + 100 * i + c)
            table, literal, _ = tabulate(draws, inputs, sets)
            for name, value in table.items():
                counts[name].append(value.astype(np.int32))
            quadratic.append(e / model.n_free)
            distinct.append(literal)
        np.savez_compressed(folder / "fit.npz", quadratic=quadratic, distinct=distinct,
                            seconds=result.seconds, accepted=result.accepted,
                            **{f"counts_{name}": np.stack(x) for name, x in counts.items()})
        logger.info("sample %d: %.1f min, accepted %.2f", i, result.seconds / 60, result.accepted)


def report(args) -> None:
    az = import_arviz()
    truth = Truth(args.out)
    true = truth_leaves(truth)
    cells, mixing = [], []
    for path in sorted(args.out.glob("sample*/fit.npz")):
        i = int(path.parent.name.removeprefix("sample"))
        sets = cell_sets(PMEDMInputs.load(path.parent), HeldOut.load(path.parent))
        with np.load(path) as saved:
            row = {"sample": i, "minutes": float(saved["seconds"]) / 60,
                   "quadratic": np.median(saved["quadratic"]),
                   "distinct": np.median(saved["distinct"])}
            for name, s in sets.items():
                x = saved[f"counts_{name}"].astype(float)
                data = az.convert_to_dataset(x[..., x.std(axis=(0, 1)) > 0])
                rhat = az.rhat(data)["x"]
                row |= {f"rhat_{name}": float(rhat.quantile(0.5)),
                        f"rhat95_{name}": float(rhat.quantile(0.95))}
                flat = x.reshape(-1, x.shape[-1])
                low, high = np.quantile(flat, [0.05, 0.95], axis=0)
                cells.append(pd.DataFrame({
                    "sample": i, "set": name, "true": true[name], "mean": flat.mean(axis=0),
                    "sd": flat.std(axis=0), "low": low, "high": high,
                    "published": s["Y"].ravel(), "se": s["se"].ravel()}))
        mixing.append(row)
    if not cells:
        raise SystemExit(f"no fits in {args.out}; run the fit step first")
    mixing = pd.DataFrame(mixing).set_index("sample")
    mixing.to_csv(args.out / "mixing.csv")
    print(mixing.T.to_string(float_format=lambda x: f"{x:.3g}"))
    f = pd.concat(cells, ignore_index=True)
    f["covers"] = (f["low"] <= f["true"]) & (f["true"] <= f["high"])
    f["direct"] = (f["published"] - f["true"]).abs() <= Z90 * f["se"]
    f["width"], f["direct_width"] = f["high"] - f["low"], 2 * Z90 * f["se"]
    f["error"], f["direct_error"] = f["mean"] - f["true"], f["published"] - f["true"]
    f["size"] = pd.cut(f["true"], SIZES, labels=SIZE_NAMES)

    def score(g):
        return pd.Series({
            "cells": len(g), "covers": g["covers"].mean(), "direct": g["direct"].mean(),
            "width": g["width"].median(), "direct_width": g["direct_width"].median(),
            "bias": g["error"].mean(), "rmse": np.sqrt(np.square(g["error"]).mean()),
            "direct_rmse": np.sqrt(np.square(g["direct_error"]).mean())})

    by_sample = f[f["true"] > 0].groupby(["set", "sample"])[list(f.columns)].apply(score)
    by_size = f.groupby(["set", "size"], observed=True)[list(f.columns)].apply(score)
    by_sample.to_csv(args.out / "by_sample.csv")
    by_size.to_csv(args.out / "by_size.csv")
    for title, table in (("cells with a true count above 0", by_sample), ("by true count", by_size)):
        print(f"\n{title}\n{table.to_string(float_format=lambda x: f'{x:.2f}')}")


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.step in ("truth", "fit"):
        arguments.out.mkdir(parents=True, exist_ok=True)
        record_run(arguments.out, arguments)
    {"truth": make_truth, "design": design, "fit": fit, "report": report}[arguments.step](arguments)
