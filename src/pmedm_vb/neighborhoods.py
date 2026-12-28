"""Base weights that let block groups differ along a few neighbourhood dimensions.

The usual base weights give every block group the PUMA's mix of households. The
entropy term then lets a block group differ from it about as much as a random sample
of those households would. Published block groups differ more than that, but mostly
along a few broad lines, such as tenure, income and race. Here each block group's base
weights are the PUMA's, tilted to that block group's position on ``D`` such lines.

**The dimensions** (:func:`build_dimensions`) come from published block groups of the
state outside the PUMA. ``y_b`` holds block group ``b``'s leaf cells per household,
each divided by its typical standard error, and ``V_b`` its survey covariance, from the
replicates. The dimensions ``U`` are the leading eigenvectors of ``cov(y_b) - mean(V_b)``.

**The positions** (:func:`neighborhood_weights`). A household record scores ``u = x U``,
centred on the PUMA's records, with covariance ``C`` over them. A block group with about
``n_b`` sampled households has position ``m_b ~ N(0, Phi)``, and its published tables
give the score ``z_b`` with survey covariance ``N_b``. ``Phi`` is ``cov(z_b) - mean(N_b)
- mean(C / n_b)``: what survey error and the entropy term do not account for already.
The first positions are ``Phi (Phi + C / n_b + N_b)^-1 z_b``. The base weights
``q_b(i) ~ q(i) exp(theta_b' u_i)`` have mean score ``m_b``; the problem is fitted with
them, the fit's mean scores ``a_b`` give ``m_b = Phi (Phi + C / n_b)^-1 a_b``, and the two
steps repeat. With the entropy taken as quadratic in the scores, that finds the joint
mode of the weights and the positions.

``Phi`` and the positions are then held fixed, so intervals leave out their
uncertainty, and the published tables are used twice: an empirical Bayes prior. Group
quarters residents keep their base weights.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.linalg import eigh, solve

from pmedm_vb.assemble.allcells import constraint_tables, is_subtotal
from pmedm_vb.assemble.build import build_targets
from pmedm_vb.assemble.inputs import PMEDMInputs
from pmedm_vb.config import StudyArea
from pmedm_vb.data.geography import puma_crosswalk_whole
from pmedm_vb.data.variance import SDR_FACTOR
from pmedm_vb.progress import logger
from pmedm_vb.solvers.dual_hmc import DualPosterior, find_mode

#: File the dimensions are saved in.
DIMENSIONS_FILE = "dimensions.npz"
#: Block groups the dimensions are learned from, and how many dimensions are kept.
SAMPLE, KEPT = 1600, 10
#: Block groups need more households than this to count, and fewer people per
#: household than this: group quarters residents are in the person tables.
MIN_HOUSEHOLDS, MAX_PERSONS = 150, 4.5
#: A cell needs a published count above 0 in more than this share of block groups.
MIN_PRESENT = 0.05
#: The positions have converged when their rms change, in sds of ``Phi``, is below
#: ``TOLERANCE``. Each round moves them ``RELAXATION`` times the plain update.
TOLERANCE, RELAXATION, MAX_ROUNDS = 0.03, 1.6, 5

HOUSEHOLDS, PERSONS = "B25003", "B03002"


def _columns(names, table: str) -> list[int]:
    return [k for k, name in enumerate(names)
            if name.startswith(table) and not is_subtotal(name)]


def _per_household(Y: np.ndarray, L: np.ndarray, tenure: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Cells per household, ``(zones, cells)``, and the deviations whose outer product
    is their survey covariance, ``(zones, cells, replicates)``. ``L`` are the counts'
    replicate deviations; the household count's own error is carried through."""
    households = Y[:, tenure].sum(axis=1)
    ratio = Y / households[:, None]
    deviation = L - ratio[:, :, None] * L[:, tenure].sum(axis=1, keepdims=True)
    return ratio, deviation * (np.sqrt(SDR_FACTOR) / households[:, None, None])


@dataclass(frozen=True)
class Dimensions:
    """Neighbourhood dimensions of a state's block groups, leading one first."""

    cells: np.ndarray        # (cells,) the block group cells they load on
    scale: np.ndarray        # (cells,) 1 / typical standard error of a cell per household
    vectors: np.ndarray      # (cells, KEPT) orthonormal
    variance: np.ndarray     # (cells,) every eigenvalue, decreasing
    block_groups: int        # block groups they were learned from

    @classmethod
    def estimate(cls, Y: np.ndarray, L: np.ndarray, names, kept: int = KEPT) -> "Dimensions":
        """From published leaf cells ``Y``, ``(zones, cells)``, and their replicate
        deviations ``L``, ``(zones, cells, replicates)``."""
        names, tenure = np.asarray(names), _columns(names, HOUSEHOLDS)
        households, persons = (Y[:, k].sum(axis=1) for k in (tenure, _columns(names, PERSONS)))
        use = (households > MIN_HOUSEHOLDS) & (persons < MAX_PERSONS * households)
        y, d = _per_household(Y[use], L[use].astype(float), tenure)
        present = (Y[use] > 0).mean(axis=0) > MIN_PRESENT
        y, d = y[:, present], d[:, present]
        scale = 1.0 / np.sqrt(np.maximum(np.square(d).sum(axis=2).mean(axis=0), 1e-8))
        y, d = y * scale, d * scale[None, :, None]
        y = y - y.mean(axis=0)
        flat = d.transpose(1, 0, 2).reshape(len(scale), -1)
        values, vectors = eigh((y.T @ y - flat @ flat.T) / len(y))
        return cls(cells=names[present], scale=scale, vectors=vectors[:, ::-1][:, :kept],
                   variance=values[::-1], block_groups=len(y))

    def save(self, folder: Path | str) -> Path:
        path = Path(folder) / DIMENSIONS_FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, cells=self.cells.astype(str), scale=self.scale,
                            vectors=self.vectors, variance=self.variance,
                            block_groups=self.block_groups)
        return path

    @classmethod
    def load(cls, folder: Path | str) -> "Dimensions":
        with np.load(Path(folder) / DIMENSIONS_FILE) as f:
            return cls(cells=f["cells"], scale=f["scale"], vectors=f["vectors"],
                       variance=f["variance"], block_groups=int(f["block_groups"]))


def build_dimensions(area: StudyArea, puma: str, *, sample: int = SAMPLE, seed: int = 0) -> Dimensions:
    """The dimensions of ``area``'s state from a random ``sample`` of its block groups
    outside ``puma``. Downloads the state's tables if they are not cached."""
    zones = puma_crosswalk_whole(area)
    outside = np.array(sorted(zones.loc[zones["puma_geoid"] != puma, "block_group_geoid"].unique()))
    rng = np.random.default_rng(seed)
    geoids = sorted(rng.choice(outside, min(sample, outside.size), replace=False))
    tables = [t for t in constraint_tables(area, "all") if t.geography == "block group"]
    built = build_targets(area, tables, geography="block group", geoids=geoids, policy="model")
    keep = [k for k, name in enumerate(built.names) if not is_subtotal(name)]
    m = len(geoids)
    L = np.stack([built.L[m * k: m * (k + 1)] for k in keep], axis=1).astype(np.float32)
    dimensions = Dimensions.estimate(built.Y[:, keep], L, [built.names[k] for k in keep])
    share = dimensions.variance[:5].sum() / dimensions.variance[dimensions.variance > 0].sum()
    logger.info("neighbourhood dimensions from %d block groups: the first 5 hold %.0f%% of "
                "their variation", dimensions.block_groups, 100 * share)
    return dimensions


@dataclass(frozen=True)
class Scores:
    """The PUMA's records and block groups on the dimensions."""

    u: np.ndarray            # (units, D) records' scores, 0 for group quarters residents
    housing: np.ndarray      # (units,) household records
    base: np.ndarray         # (units,) their share of the PUMA's households
    C: np.ndarray            # (D, D) covariance of the scores over households
    z: np.ndarray            # (zones, D) block groups' scores from the published tables
    noise: np.ndarray        # (zones, D, D) their survey covariance
    n: np.ndarray            # (zones,) sampled households, about
    known: np.ndarray        # (zones,) enough published households to use z
    Phi: np.ndarray          # (D, D) covariance of the positions

    @classmethod
    def build(cls, inputs: PMEDMInputs, dimensions: Dimensions, count: int) -> "Scores":
        if not 1 <= count <= dimensions.vectors.shape[1]:
            raise ValueError(f"1 to {dimensions.vectors.shape[1]} dimensions are saved, not {count}")
        where = {name: k for k, name in enumerate(inputs.bg_constraints)}
        missing = [c for c in dimensions.cells if c not in where]
        if missing or inputs.sigma_l is None:
            raise ValueError(f"the inputs need replicates and every block group cell; missing {missing[:5]}")
        U, columns = dimensions.vectors[:, :count], [where[c] for c in dimensions.cells]

        housing = ~inputs.units["is_group_quarters"].to_numpy(bool)
        base = inputs.q.sum(axis=0) * housing
        base = base / base.sum()
        u = (inputs.X_B.tocsc()[:, columns].toarray() * dimensions.scale) @ U
        centre = base @ u
        u = np.where(housing[:, None], u - centre, 0.0)
        C = (u * base[:, None]).T @ u

        tenure = _columns(inputs.bg_constraints, HOUSEHOLDS)
        both, zones, first = tenure + columns, inputs.n_zones, inputs.Y_T.size
        Y = np.maximum(inputs.Y_B[:, both], 0.0)
        households = Y[:, : len(tenure)].sum(axis=1)
        known = households > MIN_HOUSEHOLDS
        L = np.stack([inputs.sigma_l[first + zones * k: first + zones * (k + 1)] for k in both], axis=1)
        y, d = _per_household(Y[known], L[known], list(range(len(tenure))))
        z, noise = np.zeros((zones, count)), np.zeros((zones, count, count))
        z[known] = (y[:, len(tenure):] * dimensions.scale) @ U - centre
        d = np.einsum("bkr,kd->bdr", d[:, len(tenure):] * dimensions.scale[None, :, None], U)
        noise[known] = np.einsum("bdr,ber->bde", d, d)

        n = np.maximum(households, 1.0) * inputs.n / inputs.N
        values, vectors = eigh(np.cov(z[known].T, bias=True).reshape(count, count)
                               - noise[known].mean(axis=0) - C * np.mean(1.0 / n[known]))
        Phi = (vectors * np.maximum(values, 1e-6 * np.trace(C))) @ vectors.T
        return cls(u=u, housing=housing, base=base, C=C, z=z, noise=noise, n=n, known=known, Phi=Phi)

    def shrink(self, score: np.ndarray, noise: np.ndarray | None = None) -> np.ndarray:
        """Positions given scores: ``Phi (Phi + C / n_b + N_b)^-1`` of each."""
        total = self.Phi + self.C / self.n[:, None, None] + (0.0 if noise is None else noise)
        return np.linalg.solve(total, score[:, :, None])[:, :, 0] @ self.Phi

    def tilt(self, target: np.ndarray) -> np.ndarray:
        """Household shares, proportional to ``base exp(theta'u)``, with mean score
        ``target``, by damped Newton."""
        u, log_base = self.u[self.housing], np.log(np.maximum(self.base[self.housing], 1e-300))
        theta, close = np.zeros(u.shape[1]), 1e-4 * np.sqrt(np.diag(self.C).max())
        for _ in range(60):
            logits = log_base + u @ theta
            p = np.exp(logits - logits.max())
            p /= p.sum()
            mean = p @ u
            if np.abs(target - mean).max() < close:
                return p
            curvature = (u * p[:, None]).T @ u - np.outer(mean, mean)
            step = solve(curvature + 1e-3 * self.C, target - mean, assume_a="pos")
            theta += step * min(1.0, 3.0 / max(np.abs(u @ step).max(), 1e-9))
        logger.warning("neighbourhoods: a position the records cannot reach, off by %.2g",
                       np.abs(target - mean).max())
        return p

    def weights(self, positions: np.ndarray, q: np.ndarray) -> np.ndarray:
        """``q`` with each block group's households tilted to its position."""
        out = q.copy()
        for b, position in enumerate(positions):
            out[b, self.housing] = self.tilt(position) * q[b, self.housing].sum()
        return out


def neighborhood_weights(inputs: PMEDMInputs, dimensions: Dimensions, hierarchy, *,
                         count: int = 3, **options) -> PMEDMInputs:
    """``inputs`` with base weights that follow each block group's position on the first
    ``count`` dimensions. ``hierarchy`` and ``options`` (``alpha``, ``taper``,
    ``variance_floor``) are the fit's. Call it on the problem at learning rate 1 and
    before fixing any sizes; the positions do not depend on either."""
    clock = time.perf_counter()
    scores = Scores.build(inputs, dimensions, count)
    post = DualPosterior(inputs, hierarchy, **options)
    positions = np.where(scores.known[:, None], scores.shrink(scores.z, scores.noise), 0.0)
    sd = np.sqrt(np.diag(scores.Phi))
    for r in range(MAX_ROUNDS):
        q = scores.weights(positions, inputs.q)
        post.set_base(q)
        p = post.weights(find_mode(post))[:, scores.housing]
        fitted = (p @ scores.u[scores.housing]) / p.sum(axis=1, keepdims=True)
        change = scores.shrink(fitted) - positions
        size = np.sqrt(np.mean(np.square(change / sd)))
        logger.info("neighbourhoods: round %d, positions moved %.3f sd, %.0f s",
                    r + 1, size, time.perf_counter() - clock)
        if size < TOLERANCE:
            break
        positions = positions + RELAXATION * change
    else:
        logger.warning("neighbourhoods: positions still moving %.3f sd after %d rounds",
                       size, MAX_ROUNDS)
    return replace(inputs, q=q)
