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

With ``--source donors`` the truth comes from no model. Each block group gets a donor,
one of the ``DONORS`` other PUMAs of the state whose households are most like its
published tables (the distance is the sum over its tables of the absolute
differences in shares). As many households as it has published, and as many group
quarters residents as the PUMA's own truth (``--sizes``) puts there, are drawn whole
from the donor's records by their weights. Neighbourhoods sort by more than their
PUMA: a block group's mix of household types (tenure by income third by its members'
main race or ethnicity) is a Dirichlet draw around the donor's. One concentration for
the PUMA makes block groups differ, in those three tables, as much as the published
ones do beyond their sampling error. The PUMA's own records are never used, and no
household is chosen to meet a table.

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

**A more realistic sample** (``--survey followup``) needs the ``vacant`` step first,
which gives the truth vacant units at the PUMA's published rates. Addresses are
sampled, occupied ones answer with chance ``RESPONSE``, and one in ``FOLLOWUP`` of
the rest, vacant units among them, is followed up at that many times the weight.
Weights also vary at random until they are as unequal as the PUMA's own PUMS
weights, and the interval is set so that published variances match the PUMA's.
Housing unit weights are controlled to the PUMA's housing units, replicate by
replicate. The survey records are a simple random part of the interviews.

**The paper's sample** (``--survey weighted``) has unequal weights but no model of
nonresponse. It needs the ``vacant`` step and then ``scale``, which finds from published
interview counts how many interviews lie behind the PUMA's PUMS records
(:mod:`pmedm_vb.data.interviews`). Every housing unit and group quarters resident is given
a weight from the PUMA's own PUMS records, a weight's chance in proportion to its records'
total weight, scaled to that number of interviews. Units are sorted by block group and
sampled systematically with probability one over their weight. The weights, replicate by
replicate, are then controlled to each tract's housing units, vacant ones included, as the
ACS controls its 5-year weights to its address list. The survey records are a systematic
sample of the interviews at the interval of the state's PUMS file::

    python experiments/repeat_acs.py scale --name plainfield --state 34 --puma 3401903 --out OUT

``fit --addresses`` also gives the fit an address list, the true housing units with
independent errors of ``--address-error``, and fixes the block groups' sizes from it
(:mod:`pmedm_vb.assemble.addresses`).

``fit --dims`` gives the fit base weights that follow each block group's position on
that many neighbourhood dimensions (:mod:`pmedm_vb.neighborhoods`). The **dimensions**
step first learns them from the state's published block groups outside the PUMA::

    python experiments/repeat_acs.py dimensions --name plainfield --state 34 --puma 3401903 --out OUT

``fit --density`` replaces the dual loss by the primal one, with the same prior, alone or with
the surface's volume element (:mod:`pmedm_vb.solvers.primal_hmc`).

``fit --rate`` weighs the loss by a learning rate (:meth:`PMEDMInputs.tempered`).

**cases** compares, for one fit made with ``--keep-states``, the fractional populations
``w(lambda)``, whole-number ones drawn from them (a multinomial, as every other step uses,
and the nearest rounding), and the rounded ones after short runs of household swaps under
the primal misfit (:mod:`pmedm_vb.solvers.refine`). All start from the same ``--populations``
draws of the multipliers per chain. It takes the options that made the fit::

    python experiments/repeat_acs.py cases --out OUT --survey weighted --alpha 1 --dims 3

**calibrate** chooses that rate. ``--out`` holds one folder per PUMA, each with fits
at several rates. The rate minimizes the mean interval score of the 90% intervals
(Gneiting and Raftery, 2007): an interval's width, plus ``2 / 0.1`` times the distance by
which it misses the truth. Every leaf cell counts, those the survey did not find
included; scores are averaged over the four table sets and then the PUMAs, using samples
up to ``--samples``, and the minimum is that of a parabola in the rate's logarithm
through the best rate and its neighbours. Coverage is shown by published count. Later
samples, fitted at the chosen rate, test it. It reads the fits of one ``--alpha`` and
``--dims``, and also shows how well each rate covers shares, diversity and segregation,
which do not enter the choice.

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
from pmedm_vb.assemble.addresses import Addresses  # noqa: E402
from pmedm_vb.assemble.heldout import HeldOut  # noqa: E402
from pmedm_vb.assemble.inputs import PMEDMInputs  # noqa: E402
from pmedm_vb.compare import import_arviz  # noqa: E402
from pmedm_vb.data.variance import N_REPLICATES, SDR_FACTOR, k_value  # noqa: E402
from pmedm_vb.neighborhoods import (MIN_HOUSEHOLDS, Dimensions, build_dimensions,  # noqa: E402
                                    neighborhood_weights)
from pmedm_vb.progress import logger, record_run  # noqa: E402
from pmedm_vb.solvers.dual_hmc import (DualPosterior, draw_populations, find_mode,  # noqa: E402
                                       sample_dual)
from pmedm_vb.solvers.primal_hmc import PrimalPosterior, sample_primal  # noqa: E402
from pmedm_vb.solvers.refine import record_order, round_near, swap_path  # noqa: E402
from run_integer import cell_sets, tabulate  # noqa: E402

LEVELS = ("tract", "block group")
#: Donor PUMAs a block group chooses from at random, the closest ones.
DONORS = 3
#: Row pairs before the replicate assignment repeats.
ROW_PAIRS = 780
#: Household income cells of $100,000 and over.
HIGH_INCOME = ("100000_125000", "125000_150000", "150000_200000", "ge_200000")
#: The follow-up survey: chance that a sampled household answers by itself, and
#: one in how many of the other addresses is visited (the ACS visits a third in
#: tracts where more than half answer).
RESPONSE, FOLLOWUP = 0.6, 3
Z90 = 1.6448536269514722
#: Published counts by which the calibration shows coverage: upper ends of the groups.
PUBLISHED = (0, 10, 20, 30, 40, 60, 80, 120, 160, 240, 320, 640, np.inf)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("truth", "vacant", "scale", "tune", "dimensions", "design", "fit", "cases", "report",
                                         "calibrate"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--name", help="study area name, as run_map.py")
    parser.add_argument("--state", help="state FIPS code")
    parser.add_argument("--year", type=int, default=2024, help="last year of the 5-year file")
    parser.add_argument("--puma", help="state and PUMA code")
    parser.add_argument("--inputs", type=Path, help="the PUMA's assembled inputs")
    parser.add_argument("--pool", type=int, default=40000, help="state records open to the truth")
    parser.add_argument("--match", choices=("fitted", "all"), default="fitted",
                        help="the real tables the truth is fitted to")
    parser.add_argument("--source", choices=("model", "donors"), default="model",
                        help="truth: a fit to the real tables, or households of similar PUMAs")
    parser.add_argument("--sizes", type=Path,
                        help="truth from donors: the model truth that gives group quarters' sizes")
    parser.add_argument("--interval", type=int, default=12)
    parser.add_argument("--survey", choices=("plain", "followup", "weighted"), default="plain",
                        help="fit, report: the kind of sample")
    parser.add_argument("--addresses", action="store_true",
                        help="fit, report: with known address counts")
    parser.add_argument("--address-error", type=float, default=0.08,
                        help="relative error of the address list")
    parser.add_argument("--rate", type=float, default=1.0,
                        help="fit, report: learning rate, the loss's weight in the posterior")
    parser.add_argument("--dims", type=int, default=0,
                        help="fit: neighbourhood dimensions of the base weights, 0 for none")
    parser.add_argument("--density", choices=("dual", "primal", "jacobian"), default="dual",
                        help="fit: the posterior's loss; jacobian is the primal with the "
                             "surface's volume element")
    parser.add_argument("--keep-states", action="store_true",
                        help="fit: also save the draws of the multipliers, for the cases step")
    parser.add_argument("--populations", type=int, default=20,
                        help="cases: draws of the multipliers from each chain")
    parser.add_argument("--sweeps", type=int, nargs="+", default=[1, 5, 20, 100],
                        help="cases: household swaps after which to score, per household")
    parser.add_argument("--first", type=int, default=1, help="fit: the first sample")
    parser.add_argument("--samples", type=int, default=1,
                        help="fit: the last sample; calibrate: the last one the rate is chosen on")
    parser.add_argument("--repeats", type=int, default=200, help="samples of the design step")
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--rollup", default="puma-rpruned")
    parser.add_argument("--prior-sd", type=float, default=3.0)
    parser.add_argument("--chains", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=80)
    parser.add_argument("--iterations", type=int, default=60)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if args.addresses and args.survey != "followup":
        parser.error("--addresses needs --survey followup")
    if args.step == "scale" and not (args.state and args.puma):
        parser.error("the scale step needs --state and --puma")
    if args.step == "vacant" and not args.state:
        parser.error("the vacant step needs --state")
    if args.step == "truth" and not (args.state and args.puma and args.inputs):
        parser.error("the truth step needs --state, --puma and --inputs")
    if args.step == "truth" and args.source == "donors" and not args.sizes:
        parser.error("--source donors needs --sizes")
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


def household_types(X: sp.csr_matrix, inputs: PMEDMInputs) -> np.ndarray:
    """Each record's type: tenure by income third by its members' main race or ethnicity."""
    from pmedm_vb.assemble.allcells import table_leaves

    def main(name):
        x = np.asarray(X[:, table_leaves(inputs.bg_constraints, name)].todense(), dtype=float)
        return np.where(x.sum(axis=1) > 0, x.argmax(axis=1), 0), x.sum(axis=0)

    tenure, income, race = main("B25003"), main("B19001"), main("B03002")
    third = np.minimum(3 * (np.cumsum(income[1]) - income[1] / 2) / income[1].sum(), 2).astype(int)
    # The three most common groups, and everyone else.
    rank = np.minimum(np.argsort(np.argsort(-race[1])), 3)
    return tenure[0] * 12 + third[income[0]] * 4 + rank[race[0]]


def make_donor_truth(args) -> None:
    """A truth of whole households from similar PUMAs, in :func:`make_truth`'s files."""
    from pmedm_vb.assemble.allcells import is_subtotal, table_leaves
    from pmedm_vb.config import StudyArea
    from pmedm_vb.data.pums import load_pums

    clock = time.perf_counter()
    rng = np.random.default_rng([args.seed, 5])
    inputs, heldout = PMEDMInputs.load(args.inputs), HeldOut.load(args.inputs)
    frame, X = state_records(args, inputs, heldout)
    housing = load_pums(StudyArea(name=args.name or args.puma, state=args.state, year=args.year),
                        ["SERIALNO"], record_type="housing", replicate_weights=False).reset_index()
    puma = frame["SERIALNO"].map(housing.drop_duplicates("SERIALNO").set_index("SERIALNO")["puma_geoid"])
    if puma.isna().any():
        raise ValueError("some records have no PUMA")
    weight, resident = frame["weight"].to_numpy(float), frame["is_group_quarters"].to_numpy(bool)
    names, home = np.unique(puma.to_numpy(str), return_inverse=True)
    others = np.flatnonzero(names != inputs.puma)

    # Shares of each table's leaf cells, per block group and per donor.
    leaf = [k for k, cell in enumerate(inputs.bg_constraints) if not is_subtotal(cell)]
    table = np.array([inputs.bg_constraints[k].split("_")[0].split(".")[0] for k in leaf])
    by_puma = sp.csr_matrix((weight, (home, np.arange(weight.size))), shape=(names.size, weight.size))
    donor = np.asarray((by_puma @ X["fitted", "block group"][:, leaf]).todense(), dtype=float)
    distance = np.zeros((inputs.n_zones, others.size))
    for name in np.unique(table):
        own, theirs = inputs.Y_B[:, leaf][:, table == name], donor[others][:, table == name]
        own = own / np.maximum(own.sum(axis=1, keepdims=True), 1e-9)
        theirs = theirs / np.maximum(theirs.sum(axis=1, keepdims=True), 1e-9)
        distance += np.abs(own[:, None] - theirs[None]).sum(axis=2)
    nearest = np.argsort(distance, axis=1)[:, :DONORS]
    chosen = others[nearest[np.arange(inputs.n_zones), rng.integers(DONORS, size=inputs.n_zones)]]

    kinds, spread = household_types(X["fitted", "block group"], inputs), []
    split = inputs.Y_T.size
    v = inputs.sigma_v[split:].reshape(inputs.Y_B.shape, order="F")[:, leaf]
    own_type = sp.csr_matrix((weight * ~resident, (home * kinds.max() + home + kinds,
                                                   np.arange(weight.size))),
                             shape=(names.size * (kinds.max() + 1), weight.size))
    for name in ("B03002", "B19001", "B25003"):
        cells = table == name
        y = inputs.Y_B[:, leaf][:, cells]
        big = y.sum(axis=1) > 100
        total = y[big].sum(axis=1, keepdims=True)
        share = y[big] / total
        noise = (v[big][:, cells] / total**2 * (1 - share)).sum(axis=1).mean()
        real = np.square(share - y.sum(axis=0) / y.sum()).sum(axis=1).mean() - noise
        theirs = donor[chosen[big]][:, cells]
        theirs = theirs / theirs.sum(axis=1, keepdims=True)
        between = np.square(theirs - theirs.mean(axis=0)).sum(axis=1).mean()
        # The variance added when each block group is all of one type.
        by_type = np.asarray((own_type @ X["fitted", "block group"][:, leaf][:, cells]).todense(), float)
        by_type = by_type.reshape(names.size, -1, cells.sum())[chosen[big]]
        size = by_type.sum(axis=2, keepdims=True)
        within = np.where(size > 0, by_type / np.maximum(size, 1e-9), 0.0) - theirs[:, None]
        most = (size[..., 0] / size.sum(axis=1) * np.square(within).sum(axis=2)).sum(axis=1).mean()
        spread.append((real - between) / most)
    sorting = float(np.clip(np.mean(spread), 0.0, 0.8))   # 1 / (1 + concentration)

    households = np.rint(inputs.Y_B[:, table_leaves(inputs.bg_constraints, "B25003")]
                         .sum(axis=1)).astype(int)
    with np.load(args.sizes / "truth.npz") as saved:
        inside = pd.read_parquet(args.sizes / "truth_units.parquet")["is_group_quarters"].to_numpy(bool)
        residents = np.bincount(saved["zone"][inside[saved["record"]]], minlength=inputs.n_zones)
    zone, record = [], []
    for b in range(inputs.n_zones):
        for kind, count in ((False, households[b]), (True, residents[b])):
            open_to = np.flatnonzero((home == chosen[b]) & (resident == kind))
            if count and not open_to.size:   # a donor without group quarters
                open_to = np.flatnonzero((home != np.searchsorted(names, inputs.puma))
                                         & (resident == kind))
            if count:
                p = weight[open_to]
                if not kind and sorting > 0:
                    mix = np.bincount(kinds[open_to], p) / p.sum()
                    mixed = rng.dirichlet(np.maximum(mix, 1e-12) * (1 / sorting - 1))
                    p = p * np.where(mix > 0, mixed / np.maximum(mix, 1e-12), 0)[kinds[open_to]]
                record.append(rng.choice(open_to, count, p=p / p.sum()))
                zone.append(np.full(count, b))
    zone, record = np.concatenate(zone), np.concatenate(record)
    used, record = np.unique(record, return_inverse=True)
    args.out.mkdir(parents=True, exist_ok=True)
    frame.iloc[used].reset_index(drop=True).to_parquet(args.out / "truth_units.parquet")
    for (part, level), x in X.items():
        sp.save_npz(args.out / f"truth_X_{part}_{level.replace(' ', '_')}.npz", x[used])
    np.savez_compressed(args.out / "truth.npz", zone=zone, record=record)
    summary = {"inputs": str(args.inputs.resolve()), "source": "donors", "N": int(zone.size),
               "sorting": sorting, "sorting_by_table": [float(x) for x in spread],
               "donors": [str(names[k]) for k in chosen], "records_in_truth": int(used.size),
               "seconds": time.perf_counter() - clock}
    (args.out / "truth.json").write_text(json.dumps(summary, indent=1) + "\n")
    logger.info("donor truth: %d units, %d records, %d donors, %.0f s", zone.size, used.size,
                np.unique(chosen).size, summary["seconds"])


def make_truth(args) -> None:
    """Write ``truth.npz`` (units by block group and record, the records' loadings
    beside it) and ``truth.json``."""
    if args.source == "donors":
        return make_donor_truth(args)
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


def make_vacant(args) -> None:
    """Write ``vacant.npy``: the truth's vacant units in each block group, drawn at a
    rate halfway between the block group's published one and the PUMA's."""
    from pmedm_vb.config import StudyArea
    from pmedm_vb.data.variance import fetch_replicates

    truth = Truth(args.out)
    geoids = truth.inputs.block_groups["block_group_geoid"].astype(str).tolist()
    area = StudyArea(name=args.name or "area", state=args.state, year=args.year)
    table = fetch_replicates(area, ["B25002"], geography="block group", geoids=geoids)
    total, vacant = (table["estimate"].xs(f"B25002_{cell}", level="cell").reindex(geoids)
                     .to_numpy(float) for cell in ("001", "003"))
    overall = vacant.sum() / total.sum()
    rate = 0.5 * overall + 0.5 * np.divide(vacant, total, out=np.full(total.size, overall),
                                           where=total > 0)
    occupied = np.bincount(truth.zone[~truth.resident], minlength=len(geoids))
    rng = np.random.default_rng([args.seed, 3])
    np.save(args.out / "vacant.npy", rng.poisson(occupied * rate / (1 - rate)))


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
        # A truth copied from another machine carries its PUMA's inputs along.
        folder = out / "inputs" if (out / "inputs").is_dir() else self.about["inputs"]
        self.inputs, self.heldout = PMEDMInputs.load(folder), HeldOut.load(folder)
        self.units = pd.read_parquet(out / "truth_units.parquet")
        with np.load(out / "truth.npz") as saved:
            self.zone, self.record = saved["zone"], saved["record"]
        self.X = {(part, level): sp.load_npz(
            out / f"truth_X_{part}_{level.replace(' ', '_')}.npz").astype(float)
            for part in ("fitted", "heldout") for level in LEVELS}
        self.zone_tract = self.inputs.zone_tracts()
        self.areas = {"tract": len(self.inputs.tracts), "block group": self.inputs.n_zones}
        self.factors = replicate_factors()
        self.resident = self.units["is_group_quarters"].to_numpy(bool)[self.record]
        path = out / "vacant.npy"
        self.vacant = np.load(path) if path.exists() else None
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

    def interview(self, interval: float, noise: float, rng) -> dict:
        """One follow-up survey: its interviews' block group, record (-1 vacant),
        weight and replicate weight deviations."""
        vacant = np.repeat(np.arange(self.vacant.size), self.vacant)
        zone = np.concatenate([self.zone, vacant])
        record = np.concatenate([self.record, np.full(vacant.size, -1)])
        resident = np.concatenate([self.resident, np.zeros(vacant.size, bool)])
        order = np.lexsort((rng.random(zone.size), zone))
        taken = np.arange(rng.random() * interval, zone.size, interval).astype(int)
        zone, record, resident = (x[order[taken]] for x in (zone, record, resident))
        answers = resident | ((record >= 0) & (rng.random(zone.size) < RESPONSE))
        weight = np.where(answers, interval, 0.0)
        rest = np.flatnonzero(~answers)
        weight[rest[rng.integers(FOLLOWUP)::FOLLOWUP]] = interval * FOLLOWUP
        spread = np.sqrt(np.log1p(noise**2))
        weight *= np.exp(rng.normal(-0.5 * spread**2, spread, zone.size))
        replicates = weight[:, None] * (1 + np.sqrt(1 - 1 / interval)
                                        * self.factors[np.arange(zone.size) % ROW_PAIRS])
        # Every replicate is controlled to the PUMA's housing units, as the ACS is.
        total = (~self.resident).sum() + self.vacant.sum()
        weight[~resident] *= total / weight[~resident].sum()
        replicates[~resident] *= total / replicates[~resident].sum(axis=0)
        kept = weight > 0
        return {"zone": zone[kept], "record": record[kept], "resident": resident[kept],
                "weight": weight[kept], "deviation": (replicates - weight[:, None])[kept]}

    def weighted(self, mean: float, rng) -> dict:
        """One survey with the PUMA's own unequal weights, as :meth:`interview` gives it.
        ``mean`` is the average weight of the units sampled."""
        own = self.inputs.units
        group, weights = own["is_group_quarters"].to_numpy(bool), own["weight"].to_numpy(float)
        vacant = np.repeat(np.arange(self.vacant.size), self.vacant)
        zone = np.concatenate([self.zone, vacant])
        record = np.concatenate([self.record, np.full(vacant.size, -1)])
        resident = np.concatenate([self.resident, np.zeros(vacant.size, bool)])
        weight = np.empty(zone.size)
        for units, x in ((~resident, weights[~group]),
                         (resident, weights[group] if group.any() else weights)):
            if units.any():
                weight[units] = rng.choice(x, units.sum(), p=x / x.sum())
                weight[units] *= mean * (1 / weight[units]).mean()
        weight = np.maximum(weight, 1.0)
        order = np.lexsort((rng.random(zone.size), zone))
        reached = np.cumsum(1 / weight[order])
        taken = order[np.searchsorted(reached, np.arange(rng.random(), reached[-1], 1.0))]
        w, housing = weight[taken], ~resident[taken]
        replicates = w[:, None] * (1 + np.sqrt(1 - 1 / w)[:, None]
                                   * self.factors[np.arange(taken.size) % ROW_PAIRS])
        # The estimates and every replicate meet each tract's housing units.
        tract, tracts = self.zone_tract[zone], self.areas["tract"]
        known = np.bincount(tract[~resident], minlength=tracts).astype(float)
        at = tract[taken][housing]
        w[housing] *= (known / np.maximum(np.bincount(at, w[housing], tracts), 1e-9))[at]
        totals = np.zeros((tracts, replicates.shape[1]))
        np.add.at(totals, at, replicates[housing])
        replicates[housing] *= (known[:, None] / np.maximum(totals, 1e-9))[at]
        return {"zone": zone[taken], "record": record[taken], "resident": resident[taken],
                "weight": w, "deviation": replicates - w[:, None]}

    def weighted_problem(self, interval: float, mean: float, rng) -> tuple[PMEDMInputs, HeldOut]:
        """One weighted survey as a PUMA's inputs and held-out tables; the survey records
        are every ``interval``-th interview, their weights raised to the full totals."""
        s = self.weighted(mean, rng)
        y, L, v = self.tabulate(s)
        real = s["record"] >= 0
        record, full, resident = s["record"][real], s["weight"][real], s["resident"][real]
        picked = np.arange(rng.random() * interval, record.size, interval).astype(int)
        weight = full[picked]
        for kind in (True, False):
            chosen = resident[picked] == kind
            if chosen.any():
                weight[chosen] *= full[resident == kind].sum() / weight[chosen].sum()
        return self._problem(record[picked], weight, y, L, v)

    def tabulate(self, s: dict) -> tuple[dict, dict, dict]:
        """Per table set the estimates, their replicate deviations and variances."""
        real = s["record"] >= 0
        zone, record, weight = s["zone"][real], s["record"][real], s["weight"][real]
        average = weight.mean()
        y, L, v = {}, {}, {}
        for key in self.X:
            level = key[1]
            C = self._cells(key, zone, record)
            y[key], L[key] = C @ weight, C @ s["deviation"][real]
            variance = SDR_FACTOR * np.square(L[key]).sum(axis=1)
            area = self.zone_tract[zone] if level == "tract" else zone
            people = np.bincount(area, weights=weight * self.people[record],
                                 minlength=self.areas[level])
            zero = average * np.array([k_value(p) for p in people], dtype=float)
            v[key] = np.where(variance > 1e-9, variance, np.tile(zero, variance.size // zero.size))
        return y, L, v

    def tune(self) -> tuple[float, float]:
        """The follow-up survey's interval and weight noise that give the PUMA's
        published variances and the inequality of its PUMS weights."""
        def inequality(w):
            return w.size * np.square(w).sum() / w.sum() ** 2

        own = self.inputs.units
        target = inequality(own["weight"].to_numpy(float)[~own["is_group_quarters"]])
        split = self.inputs.Y_T.size
        real = {"tract": (self.inputs.Y_T.ravel(order="F"), self.inputs.sigma_v[:split]),
                "block group": (self.inputs.Y_B.ravel(order="F"), self.inputs.sigma_v[split:])}
        rng = np.random.default_rng(0)
        interval, noise = 10.0, 0.0
        for _ in range(4):
            surveys = [self.interview(interval, noise, rng) for _ in range(4)]
            now = np.mean([inequality(s["weight"][(s["record"] >= 0) & ~s["resident"]])
                           for s in surveys])
            noise = np.sqrt(max((1 + noise**2) * target / now - 1, 0.0))
            surveys = [self.interview(interval, noise, rng) for _ in range(4)]
            gaps = []
            for s in surveys:
                y, _, v = self.tabulate(s)
                for level, (Y, V) in real.items():
                    a, b, u = y["fitted", level], Y, v["fitted", level]
                    gaps.append(np.log(np.median(V[b >= 50] / b[b >= 50])
                                       / np.median(u[a >= 50] / a[a >= 50])))
            interval = 1 + (interval - 1) * np.exp(np.mean(gaps))
        return float(interval), float(noise)

    def followup_problem(self, interval: float, noise: float, error: float, rng):
        """One follow-up survey as a PUMA's inputs, held-out tables and addresses."""
        s = self.interview(interval, noise, rng)
        y, L, v = self.tabulate(s)
        vacant = s["record"] < 0
        size = min(vacant.size, int(round(self.inputs.n * vacant.size / (~vacant).sum())))
        picked = np.sort(rng.choice(vacant.size, size, replace=False))
        # The records' weights add up to the published housing units and residents.
        weight, kind = s["weight"][picked].copy(), np.where(vacant, 2, s["resident"])
        for k in range(3):
            weight[kind[picked] == k] *= (s["weight"][kind == k].sum()
                                          / max(weight[kind[picked] == k].sum(), 1e-9))
        units, w = s["record"][picked[~vacant[picked]]], weight[~vacant[picked]]
        housing = ~s["resident"]
        published = np.bincount(s["zone"][housing], s["weight"][housing], self.areas["block group"])
        deviations = np.zeros((published.size, N_REPLICATES))
        np.add.at(deviations, s["zone"][housing], s["deviation"][housing])
        true = np.bincount(self.zone[~self.resident], minlength=published.size) + self.vacant
        addresses = Addresses(true * np.exp(rng.normal(0, error, true.size)), published, deviations,
                              int(vacant[picked].sum()), float(weight[vacant[picked]].sum()))
        return *self._problem(units, w, y, L, v), addresses

    def shape(self, key, x: np.ndarray) -> np.ndarray:
        return x.reshape(self.areas[key[1]], -1, order="F")

    def problem(self, interval: int, rng) -> tuple[PMEDMInputs, HeldOut]:
        """One sample as a PUMA's inputs and held-out tables."""
        taken, y, L, v = self.sample(interval, rng)
        n = min(self.inputs.n, taken.size)
        units = np.sort(self.record[rng.choice(taken, n, replace=False)])
        N = float(interval * taken.size)
        return self._problem(units, np.full(n, N / n), y, L, v)

    def _problem(self, units, weight, y, L, v) -> tuple[PMEDMInputs, HeldOut]:
        """The inputs and held-out tables of these records and estimates."""
        n, N = units.size, float(weight.sum())
        frame = self.units.iloc[units].reset_index(drop=True)
        frame["weight"] = weight
        fitted = [("fitted", level) for level in LEVELS]
        X = {key: sp.csr_matrix(x[units]) for key, x in self.X.items()}
        inputs = dataclasses.replace(
            self.inputs, X_T=X[fitted[0]], X_B=X[fitted[1]],
            q=np.tile(weight / (N * self.inputs.n_zones), (self.inputs.n_zones, 1)), n=n, N=N,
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


def names(args) -> tuple[str, str]:
    """The stem of a sample's folder and its fit's file."""
    return ("sample" if args.survey == "plain" else args.survey,
            f"fit{fit_tag(args)}{rate_tag(args.rate)}.npz")


def fit_tag(args) -> str:
    """What sets a fit apart from others of its survey, but for the learning rate. Fits at
    the first runs' ``alpha`` of 0.01 are not marked."""
    return ("_addresses" * args.addresses + (f"_a{args.alpha:g}" if args.alpha != 0.01 else "")
            + (f"_d{args.dims}" if args.dims else "")
            + (f"_{args.density}" if args.density != "dual" else ""))


def rate_tag(rate: float) -> str:
    return "" if rate == 1 else f"_r{rate:g}"


def survey_design(args, truth: "Truth | None" = None) -> dict:
    """The follow-up survey's tuned interval and weight noise, from ``followup.json``."""
    path = args.out / "followup.json"
    if not path.exists():
        interval, noise = (truth or Truth(args.out)).tune()
        path.write_text(json.dumps({"interval": interval, "noise": noise}) + "\n")
    return json.loads(path.read_text())


def make_scale(args) -> None:
    """Write ``scale.json``: the weighted survey's PUMS interval and average weight."""
    from pmedm_vb.config import StudyArea
    from pmedm_vb.data.interviews import interview_scale

    area = StudyArea(name=args.name or args.puma, state=args.state, year=args.year)
    scale = interview_scale(area, args.puma)
    (args.out / "scale.json").write_text(json.dumps(scale) + "\n")
    logger.info("scale: one PUMS record to %.3f interviews, average weight %.1f",
                scale["interval"], scale["mean"])


def make_dimensions(args) -> None:
    from pmedm_vb.config import StudyArea

    area = StudyArea(name=args.name or args.puma, state=args.state, year=args.year)
    build_dimensions(area, args.puma).save(args.out)


def fit(args) -> None:
    truth, (stem, file) = None, names(args)
    for i in range(args.first, args.samples + 1):
        folder = args.out / f"{stem}{i}"
        if (folder / file).exists():
            continue
        truth = truth or Truth(args.out)
        if args.survey == "followup":
            tuned = survey_design(args, truth)
            logger.info("follow-up survey: one address in %.1f, weight noise %.2f",
                        tuned["interval"], tuned["noise"])
            inputs, heldout, addresses = truth.followup_problem(
                tuned["interval"], tuned["noise"], args.address_error,
                np.random.default_rng([args.seed, 4, i]))
            folder.mkdir(parents=True, exist_ok=True)
            addresses.save(folder)
        elif args.survey == "weighted":
            scale = json.loads((args.out / "scale.json").read_text())
            inputs, heldout = truth.weighted_problem(
                scale["interval"], scale["mean"], np.random.default_rng([args.seed, 6, i]))
        else:
            inputs, heldout = truth.problem(args.interval, np.random.default_rng([args.seed, 2, i]))
        inputs.save(folder)
        heldout.save(folder)
        h, published = problem(inputs, args, inputs.n)
        if args.dims:
            # The same at every learning rate, with or without address counts.
            base = folder / f"base_a{args.alpha:g}_d{args.dims}.npy"
            if base.exists():
                inputs = dataclasses.replace(inputs, q=np.load(base))
            else:
                inputs = neighborhood_weights(inputs, Dimensions.load(args.out), h,
                                              count=args.dims, alpha=args.alpha)
                np.save(base, inputs.q)
        sizes = None
        if args.addresses:
            inputs, sizes = addresses.apply(inputs, args.address_error)
            empty = {level: sp.csr_matrix((1, X.shape[1])) for level, X in heldout.X.items()}
            heldout = dataclasses.replace(heldout, X={
                level: sp.vstack([X, empty[level]], format="csr") for level, X in heldout.X.items()})
        model = problem(inputs, args, inputs.n)[1]
        tempered = inputs.tempered(args.rate)
        h = problem(tempered, args, tempered.n)[0]
        if args.density == "dual":
            post, sample = DualPosterior(tempered, h, alpha=args.alpha, sizes=sizes), sample_dual
        else:
            post = PrimalPosterior(tempered, h, alpha=args.alpha, sizes=sizes,
                                   jacobian=args.density == "jacobian")
            sample = sample_primal
        result = sample(post, chains=args.chains, warmup=args.warmup,
                        iterations=args.iterations, seed=1000 * args.seed + i)
        sets = cell_sets(inputs, heldout)
        counts, quadratic, distinct = {name: [] for name in sets}, [], []
        for c in range(args.chains):
            draws, e = draw_populations(post, model, result.xi[:, c],
                                        seed=1000 * args.seed + 100 * i + c)
            table, literal, _ = tabulate(draws, inputs, sets)
            for name, value in table.items():
                counts[name].append(value.astype(np.int32))
            if sizes is not None:   # score the published tables, not the adjusted ones
                shape = (inputs.n_zones, inputs.n_units)
                e = [published.quadratic(published.errors(
                    np.bincount(d, minlength=inputs.q.size).reshape(shape)[:, :-1]
                    .ravel().astype(float))) for d in draws]
            quadratic.append(np.asarray(e) / published.n_free)
            distinct.append(literal)
        if args.keep_states:
            np.save(folder / f"states{file.removeprefix('fit').removesuffix('.npz')}.npy",
                    result.xi.astype(np.float32))
        np.savez_compressed(folder / file, quadratic=quadratic, distinct=distinct,
                            seconds=result.seconds, accepted=result.accepted,
                            **{f"counts_{name}": np.stack(x) for name, x in counts.items()})
        logger.info("sample %d: %.1f min, accepted %.2f", i, result.seconds / 60, result.accepted)


def table_counts(w: np.ndarray, inputs: PMEDMInputs, sets: dict) -> dict[str, np.ndarray]:
    """Each scored set's counts in one ``(zones, units)`` population, whole or fractional."""
    A, out = sp.csr_matrix(inputs.A_T), {}
    for name, s in sets.items():
        table = np.asarray((s["X"].T @ w.T).T)
        out[name] = (A @ table if s["level"] == "tract" else table).ravel()
    return out


def cases(args) -> None:
    """Score fractional, rounded and swapped populations from one fit's multipliers."""
    if args.density != "dual" or args.addresses:
        raise SystemExit("the cases step is for dual fits without address counts")
    stem, file = names(args)
    tag = file.removeprefix("fit").removesuffix(".npz")
    true = truth_leaves(Truth(args.out))
    for i in range(args.first, args.samples + 1):
        folder = args.out / f"{stem}{i}"
        states = folder / f"states{tag}.npy"
        if not states.exists():
            raise SystemExit(f"{states} is missing; fit with --keep-states")
        inputs, heldout = PMEDMInputs.load(folder), HeldOut.load(folder)
        if args.dims:
            inputs = dataclasses.replace(
                inputs, q=np.load(folder / f"base_a{args.alpha:g}_d{args.dims}.npy"))
        tempered = inputs.tempered(args.rate)
        h, model = problem(tempered, args, tempered.n)
        post, sets = DualPosterior(tempered, h, alpha=args.alpha), cell_sets(inputs, heldout)
        order, shape, N = record_order(inputs), inputs.q.shape, model.N
        housing = ~inputs.units["is_group_quarters"].to_numpy(bool)
        xi = np.load(states, mmap_mode="r")
        kept = np.unique(np.linspace(0, xi.shape[0] - 1, args.populations).astype(int))
        labels = ["w(lambda)", "multinomial", "rounded", *(f"{k} sweeps" for k in args.sweeps)]
        counts = {label: {name: [] for name in sets} for label in labels}
        misfit, distinct = ({label: [] for label in labels} for _ in range(2))
        clock = time.perf_counter()
        for c in range(xi.shape[1]):
            for k in kept:
                rng = np.random.default_rng([args.seed, 7, i, c, k])
                p = post.weights(np.asarray(xi[k, c], dtype=float)).reshape(shape)
                near = round_near(p, N, order, rng)
                whole = [np.repeat(np.arange(p.size), rng.multinomial(N, p.ravel() / p.sum())), near,
                         *swap_path(model, near, args.sweeps, seed=int(rng.integers(2**31)))]
                populations = [p * N / p.sum(), *(np.bincount(x, minlength=p.size).reshape(shape)
                                                  .astype(float) for x in whole)]
                for label, w in zip(labels, populations, strict=True):
                    for name, table in table_counts(w, inputs, sets).items():
                        counts[label][name].append(table.astype(np.float32))
                    misfit[label].append(model.quadratic(model.errors(w.ravel())) / model.n_free)
                    own = w[:, housing]  # fractional weights have no distinct households
                    distinct[label].append(np.nan if label == "w(lambda)" else np.median(
                        (own > 0).sum(axis=1) / np.maximum(own.sum(axis=1), 1)))
            logger.info("cases: chain %d of %d, %.0f s", c + 1, xi.shape[1], time.perf_counter() - clock)
        rows, saved = [], {}
        for label in labels:
            for name in sets:
                x = np.stack(counts[label][name])
                saved[f"{label}|{name}"] = x
                low, high = np.quantile(x, [0.05, 0.95], axis=0)
                t = true[name]
                rows.append({"case": label, "set": name, "interval_score": interval_score(low, high, t).mean(),
                             "coverage": 100 * np.mean((low <= t) & (t <= high)),
                             "coverage_80": 100 * np.mean(((low <= t) & (t <= high))[s_big(sets[name])]),
                             "width": np.mean(high - low),
                             "rmse": np.sqrt(np.square(x.mean(axis=0) - t).mean())})
        table = pd.DataFrame(rows)
        for column, values in (("misfit", misfit), ("distinct", distinct)):
            table[column] = table["case"].map({label: np.median(v) for label, v in values.items()})
        table.to_csv(folder / f"cases{tag}.csv", index=False)
        np.savez_compressed(folder / f"cases{tag}.npz", **saved)
        mean = table.drop(columns="set").groupby("case", sort=False).mean()
        print(f"\n{args.out.name} {stem} {i}, averages over the four table sets, "
              f"{len(kept) * xi.shape[1]} populations\n{mean.round(3).to_string()}")


def s_big(s: dict) -> np.ndarray:
    """The cells of a scored set with a published count of 80 or more."""
    return s["Y"].ravel() >= 80


def report(args) -> None:
    az = import_arviz()
    truth = Truth(args.out)
    true = truth_leaves(truth)
    cells, mixing = [], []
    stem, file = names(args)
    tag = ("" if (stem, file) == ("sample", "fit.npz")
           else f"_{stem}{fit_tag(args)}{rate_tag(args.rate)}")
    for path in sorted(args.out.glob(f"{stem}*/{file}")):
        i = int(path.parent.name.removeprefix(stem))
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
    mixing.to_csv(args.out / f"mixing{tag}.csv")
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
    by_sample.to_csv(args.out / f"by_sample{tag}.csv")
    by_size.to_csv(args.out / f"by_size{tag}.csv")
    for title, table in (("cells with a true count above 0", by_sample), ("by true count", by_size)):
        print(f"\n{title}\n{table.to_string(float_format=lambda x: f'{x:.2f}')}")


def neighborhood_statistics(counts: np.ndarray, cells, use: np.ndarray) -> dict[str, np.ndarray]:
    """Shares, diversity and segregation of populations' block group cells ``counts``,
    ``(populations, zones, cells)``. Block group statistics are ``(populations, zones in
    use)`` and the PUMA's are ``(populations, 1)``."""
    def table(prefix):
        return counts[:, :, [k for k, c in enumerate(cells) if c.startswith(prefix)]].astype(float)

    def entropy(x):
        p = x / np.maximum(x.sum(axis=-1, keepdims=True), 1e-9)
        return -(p * np.log(np.where(p > 0, p, 1.0))).sum(axis=-1)

    def segregation(x):   # Theil's H
        total = x.sum(axis=2)
        whole = entropy(x.sum(axis=1))
        return 1 - (total * entropy(x)).sum(axis=1) / (total.sum(axis=1) * whole)

    race, income = table("B03002"), table("B19001")
    owners, renters = table("B25003.owner").sum(axis=2), table("B25003.renter").sum(axis=2)
    white, people = table("B03002.not_hispanic_white").sum(axis=2), race.sum(axis=2)
    high = sum(table(f"B19001.{c}").sum(axis=2) for c in HIGH_INCOME)
    other = people - white
    share = lambda a, b: (a / np.maximum(b, 1e-9))[:, use]  # noqa: E731
    return {
        "owner share": share(owners, owners + renters),
        "white share": share(white, people),
        "$100k+ share": share(high, income.sum(axis=2)),
        "racial diversity": entropy(race)[:, use],
        "income diversity": entropy(income)[:, use],
        "white/other dissimilarity": 0.5 * np.abs(
            white / white.sum(axis=1, keepdims=True)
            - other / other.sum(axis=1, keepdims=True)).sum(axis=1)[:, None],
        "racial segregation": segregation(race)[:, None],
        "income segregation": segregation(income)[:, None],
    }


def interval_score(low, high, true, level: float = 0.9) -> np.ndarray:
    """Width plus ``2 / (1 - level)`` times the distance by which an interval misses."""
    return high - low + 2 / (1 - level) * (np.maximum(low - true, 0) + np.maximum(true - high, 0))


def lowest(rates: np.ndarray, score: np.ndarray) -> float:
    """The rate of the lowest score, from a parabola in the rate's logarithm through the
    best of the increasing ``rates`` and its neighbours."""
    k = int(np.argmin(score))
    if not 0 < k < len(rates) - 1:
        raise SystemExit(f"\nthe interval score is lowest at {rates[k]:g}, an end of the rates "
                         "fitted; fit a rate beyond it")
    a, b, _ = np.polyfit(np.log(rates[k - 1:k + 2]), score[k - 1:k + 2], 2)
    return float(np.exp(-b / (2 * a)))


def calibrate(args) -> None:
    """Choose the learning rate from the PUMAs' fits and test it on later samples."""
    stem, base = names(argparse.Namespace(survey=args.survey, addresses=args.addresses,
                                            alpha=args.alpha, dims=args.dims,
                                            density=args.density, rate=1.0))
    base = base.removesuffix(".npz")
    rows, extra, strata = [], [], []
    for home in sorted(p.parent for p in args.out.glob("*/truth.json")):
        true = truth_leaves(Truth(home))
        for folder in sorted(p for p in home.glob(f"{stem}*") if p.is_dir()):
            i, sets = int(folder.name.removeprefix(stem)), None
            for path in [folder / f"{base}.npz", *folder.glob(f"{base}_r*.npz")]:
                if not path.exists():
                    continue
                sets = sets or cell_sets(PMEDMInputs.load(folder), HeldOut.load(folder))
                rate = float(path.stem.removeprefix(base).removeprefix("_r") or 1)
                with np.load(path) as saved:
                    for name, s in sets.items():
                        x = saved[f"counts_{name}"]
                        low, high = np.quantile(x.reshape(-1, x.shape[-1]), [0.05, 0.95], axis=0)
                        covers = (low <= true[name]) & (true[name] <= high)
                        found = s["Y"].ravel() > 0
                        missed = ~found & (true[name] > 0)
                        group = np.searchsorted(PUBLISHED, s["Y"].ravel())
                        strata.append(pd.DataFrame({
                            "puma": home.name, "sample": i, "rate": rate, "set": name,
                            "published": np.arange(len(PUBLISHED)),
                            "cells": np.bincount(group, minlength=len(PUBLISHED)),
                            "covered": np.bincount(group, covers, len(PUBLISHED))}))
                        rows.append({"puma": home.name, "sample": i, "rate": rate, "set": name,
                                     "score": interval_score(low, high, true[name]).mean(),
                                     "found": covers[found].mean(),
                                     "missed": covers[missed].mean(),
                                     "rmse": np.sqrt(np.square(
                                         x.mean(axis=(0, 1)) - true[name])[true[name] > 0].mean())})
                    s, shape = sets["fitted_block_group"], sets["fitted_block_group"]["Y"].shape
                    cells = s["names"]
                    truth = true["fitted_block_group"].reshape(1, *shape)
                    tenure = [k for k, c in enumerate(cells) if c.startswith("B25003")]
                    use = truth[0][:, tenure].sum(axis=1) > MIN_HOUSEHOLDS
                    of_truth = neighborhood_statistics(truth, cells, use)
                    x = saved["counts_fitted_block_group"].reshape(-1, *shape)
                    for name, value in neighborhood_statistics(x, cells, use).items():
                        low, high = np.quantile(value, [0.05, 0.95], axis=0)
                        t = of_truth[name][0]
                        extra.append({"puma": home.name, "sample": i, "rate": rate, "statistic": name,
                                      "covers": np.mean((low <= t) & (t <= high)),
                                      "bias": np.mean(value.mean(axis=0) - t), "truth": t.mean()})
    if not rows:
        raise SystemExit(f"no fits under {args.out}")
    f = pd.DataFrame(rows)
    chosen_on = f[f["sample"] <= args.samples]
    # Only the samples fitted at every rate, so that rates are compared on the same surveys.
    grid = chosen_on.pivot_table(index=["puma", "sample"], columns="rate", values="found")
    full = grid.dropna().index
    part = chosen_on.set_index(["puma", "sample"]).loc[full].reset_index()
    if part.empty:
        raise SystemExit("no sample is fitted at every rate")

    def average(g, column):
        return g.groupby(["puma", "set"])[column].mean().groupby("set").mean()

    table = pd.DataFrame({(column, rate): average(g, column)
                          for column in ("found", "missed") for rate, g in part.groupby("rate")})
    cover = table["found"].mean().sort_index()
    print(f"{len(full)} surveys of {part['puma'].nunique()} PUMAs; coverage of 90% intervals where "
          f"the survey found someone, and where it missed someone, by learning rate\n"
          f"{(100 * table).to_string(float_format=lambda x: f'{x:.1f}')}")
    print(f"\nby PUMA, where the survey found someone\n"
          f"{(100 * part.pivot_table(index='puma', columns='rate', values='found')).round(1).to_string()}")
    b = pd.concat(strata).set_index(["puma", "sample"])
    b = b.loc[b.index.isin(full)].groupby(["set", "published", "rate"])[["cells", "covered"]].sum()
    ends = [f"{x:g}" for x in PUBLISHED]
    labels = {k: "0" if k == 0 else f"over {ends[k - 1]}" if k == len(ends) - 1
              else f"{ends[k - 1]}-{ends[k]}" for k in range(len(ends))}
    b = (100 * b["covered"] / b["cells"]).unstack().join(
        b["cells"].groupby(level=[0, 1]).first()).rename(index=labels, level=1)
    print(f"\ncoverage by published count\n{b.round(1).to_string()}")
    scores = pd.DataFrame({rate: average(g, "score") for rate, g in part.groupby("rate")})
    print(f"\ninterval score, lower is better\n{scores.round(2).to_string()}\n"
          f"average {scores.mean().round(2).to_dict()}")
    errors = pd.DataFrame({rate: average(g, "rmse") for rate, g in part.groupby("rate")})
    print(f"\nrms error of the average population, true counts above 0\n{errors.round(1).to_string()}")
    e = pd.DataFrame(extra).set_index(["puma", "sample"])
    e = e.loc[e.index.isin(full)].groupby(["statistic", "rate"], sort=False).mean(numeric_only=True)
    e["covers"] *= 100
    print("\nshares, diversity and segregation: coverage of 90% intervals, then average error and "
          "truth\n" + e["covers"].unstack().sort_index(axis=1).round(0).to_string() + "\n\n"
          + e["bias"].unstack().sort_index(axis=1).assign(truth=e["truth"].groupby("statistic").first())
          .round(3).to_string())
    total = scores.mean().sort_index()
    rate = round(lowest(total.index.to_numpy(), total.to_numpy()), 2)
    out = args.out / f"calibration_{stem}{fit_tag(args)}.json"
    out.write_text(json.dumps({"rate": rate, "surveys": len(full), "coverage": {
        f"{r:g}": round(float(v), 4) for r, v in cover.items()}, "interval_score": {
        f"{r:g}": round(float(v), 3) for r, v in total.items()}}, indent=1) + "\n")
    print(f"\nchosen learning rate {rate:g} (saved to {out})")
    later = f[(f["sample"] > args.samples) & (f["rate"] == rate)]
    if len(later):
        test = pd.DataFrame({column: average(later, column) for column in ("found", "missed")})
        s = average(later, "score")
        print(f"\ntest at {rate:g}: {len(later) // len(test)} later surveys\n"
              f"{(100 * test).round(1).to_string()}\naverage {100 * test['found'].mean():.1f}, "
              f"interval score {s.mean():.2f}")


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.step in ("truth", "fit"):
        arguments.out.mkdir(parents=True, exist_ok=True)
        record_run(arguments.out, arguments)
    {"truth": make_truth, "vacant": make_vacant, "scale": make_scale, "tune": survey_design, "dimensions": make_dimensions,
     "design": design, "fit": fit, "cases": cases, "report": report, "calibrate": calibrate}[arguments.step](arguments)
