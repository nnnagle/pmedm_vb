"""Calibration of the stage 2 posterior on the regional run with survey error
(step 4, D2 coverage of ``PLAN_latent.md``; ``PLAN_latent_step4.md`` version 2,
§3 and §4.4).

**Truth** (both simulations; :func:`draw_truth`): a realized population per
replicate. Zone ``b``'s population is ``N_b`` units (its design-weighted unit
total, rounded) drawn independently from the zone's own records with
probability ``∝ w_i``: ``c ~ Multinomial(N_b, w/Σw)`` over the records
(households carry their members, since ``t(x_i)`` is the whole unit's
contribution). Its tables ``A(C_true) = Σ_i c_i t(x_i)`` are the replicate's
target, and every functional's truth is computed from ``c``. The region's
records and ``θ_A`` are not perturbed; ``N_b`` is known.

**Simulation G** (:func:`draw_gaussian`): ``Y = A(C_true) + ε``,
``ε ~ N(0, Σ_survey)`` with the region's replicate covariance (untapered,
``α = 0.01``; ``build_region``'s variances with their one-case floor). The
draw is joint over the fitted cells and the held-out sets B1 and B2 (one
replicate covariance over all of them, ``Σ = D + BB'``:
``ε = D^{1/2} ξ + B η``), so the sets' errors are correlated as one survey's
are (a choice made here; the plan says B1 and B2 are drawn the same way as
the fitted tables). Fitting uses the same ``Σ_survey`` plus ``ω² I``
(:func:`~pmedm_vb.latent.region_engine.region_sigma`).

**Simulation S** (:func:`draw_bernoulli`): a 1-in-8 Bernoulli sample of the
replicate's realized population. Record ``i`` of zone ``b`` contributes
``n_i ~ Binomial(c_i, π)`` sampled units, ``π = 1/8`` (a household with its
members); no Gaussian error is added;
``Ŷ = π⁻¹ Σ_i n_i t(x_i)`` (Horvitz–Thompson) and
``Σ̂ = (1 - π)/π² Σ_i n_i t(x_i) t(x_i)'`` over all of the zone's cells
(fitted, B1, B2), zones independent. A cell with ``Ŷ = 0`` gets the variance
of one sampled unit, ``(1 - π)/π²``, on the diagonal. Fitting uses ``Σ̂`` of
the fitted cells plus ``ω² I`` (:class:`BlockSigma`); the held-out sets'
standard errors are ``sqrt(diag Σ̂)``.

:class:`BlockSigma` carries ``Σ̂ + ω² I`` in the form the engine reads
(``d``, a factor ``b`` with ``Σ = diag(d) + bb'``, untapered): each zone's
``Σ̂_b = V Λ V'`` (eigendecomposition, eigenvalues above ``1e-10`` of the
largest kept) gives that zone's columns of ``b`` on its own rows; the floor
and ``ω²`` are in ``d``.

**Interval statistics** (:func:`interval_stats`, §4.4), from the posterior
sample of each functional: the mean and sd over the sample, the 50% and 90%
intervals from its empirical 25/75% and 5/95% quantiles, coverage of the
truth, the standardized error ``z = (truth - mean)/sd``, the PIT (share of the
sample below the truth; ties counted half), widths, and whether the 90%
interval's lower end is below zero. :func:`summarize` pools them by
simulation and functional class (§4.4); :func:`decide` applies §6.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from pmedm_vb.latent.regions import RegionProblem

PI = 1.0 / 8.0
SIMULATIONS = ("G", "S")
LEVELS = (0.5, 0.9)
#: §6 coverage bands.
BANDS = {0.9: (0.85, 0.95), 0.5: (0.42, 0.58)}


# --------------------------------------------------------------------------
# Simulated surveys
# --------------------------------------------------------------------------


@dataclass
class SurveyDraw:
    """One replicate's published tables over all cells (``Z × C_all``), their
    variances, and per zone the estimated covariance (simulation S only)."""

    Y: np.ndarray
    var: np.ndarray                     # (Z, C_all) published variance
    blocks: list | None = None          # S: Σ̂_b (C_all × C_all) before the floor
    floor: np.ndarray | None = None     # S: (Z, C_all) floor added on the diagonal
    sampled_units: np.ndarray | None = None
    full: np.ndarray | None = None      # S-cal: Σ̂ over the fitted cells, stacked, before the floor
    info: dict | None = None            # S-cal: calibration diagnostics
    factor: np.ndarray | None = None    # S-calR: Σ̂ = LL' over the fitted cells, L stacked (rows) x 80


@dataclass
class TruthDraw:
    """A replicate's realized population: ``counts`` (units per record of the
    region, in ``problem_all``'s unit order), the zones' ``N_b`` and tables
    (``Z × C_all``)."""

    counts: np.ndarray
    N: np.ndarray
    Y: np.ndarray


def draw_truth(problem_all: RegionProblem, rng: np.random.Generator) -> TruthDraw:
    """The realized population (module notes)."""
    inputs = problem_all.inputs
    X = inputs.X_B.tocsr()
    w = inputs.units["weight"].to_numpy(dtype=float)
    Z, C = inputs.Y_B.shape
    counts = np.zeros(w.size, dtype=np.int64)
    N = np.zeros(Z, dtype=np.int64)
    for b in range(Z):
        own = np.flatnonzero(problem_all.zone_of_unit == b)
        N[b] = int(np.rint(w[own].sum()))
        counts[own] = rng.multinomial(N[b], w[own] / w[own].sum())
    Y = np.zeros((Z, C))
    for b in range(Z):
        own = np.flatnonzero(problem_all.zone_of_unit == b)
        Y[b] = np.asarray(X[own].T @ counts[own].astype(float)).ravel()
    return TruthDraw(counts=counts, N=N, Y=Y)


def draw_gaussian(problem_all: RegionProblem, truth: TruthDraw, rng: np.random.Generator,
                  alpha: float = 0.01) -> SurveyDraw:
    """Simulation G (module notes)."""
    inputs = problem_all.inputs
    sigma = inputs.sigma(alpha, taper=None, variance_floor=None)
    n = sigma.d.size
    eps = np.sqrt(sigma.d) * rng.standard_normal(n)
    if sigma.b is not None:
        eps += sigma.b @ rng.standard_normal(sigma.b.shape[1])
    Z, C = inputs.Y_B.shape
    E = eps.reshape(C, Z).T                      # stacked: cell-major, zone fastest
    var = sigma.diagonal().reshape(C, Z).T
    return SurveyDraw(Y=truth.Y + E, var=var)


def draw_bernoulli(problem_all: RegionProblem, truth: TruthDraw, rng: np.random.Generator,
                   pi: float = PI) -> SurveyDraw:
    """Simulation S (module notes)."""
    inputs = problem_all.inputs
    X = inputs.X_B.tocsr()
    n = rng.binomial(truth.counts, pi)
    Z, C = inputs.Y_B.shape
    Y, var, blocks, floor = np.zeros((Z, C)), np.zeros((Z, C)), [], np.zeros((Z, C))
    c = (1.0 - pi) / pi ** 2
    for b in range(Z):
        own = np.flatnonzero(problem_all.zone_of_unit == b)
        Xb = X[own]
        nb = n[own].astype(float)
        Y[b] = np.asarray(Xb.T @ nb).ravel() / pi
        S = c * np.asarray((Xb.T @ Xb.multiply(nb[:, None])).todense())
        blocks.append(S)
        floor[b] = np.where(Y[b] == 0, c, 0.0)
        var[b] = np.diag(S) + floor[b]
    return SurveyDraw(Y=Y, var=var, blocks=blocks, floor=floor, sampled_units=n)


def with_tables(problem: RegionProblem, columns: np.ndarray, draw: SurveyDraw
                ) -> RegionProblem:
    """``problem`` with its tables (``Y_B``) and variances (``sigma_v``)
    replaced by the draw's for ``columns`` (positions in the joint cells)."""
    Y = draw.Y[:, columns]
    sigma_v = draw.var[:, columns].T.ravel()               # stacked order
    inputs = problem.inputs
    # Simulations S, S-cal and S-calR have no replicate factor: their covariance is Σ̂.
    sigma_l = (inputs.sigma_l if draw.blocks is None and draw.full is None
               and draw.factor is None else None)
    return replace(problem, inputs=replace(inputs, Y_B=Y, sigma_v=sigma_v, sigma_l=sigma_l))


class BlockSigma:
    """``Σ̂ + ω² I`` in the engine's form (module notes)."""

    is_tapered = False
    groups = None

    def __init__(self, blocks: list[np.ndarray], floor: np.ndarray, Z: int, prior_var: float,
                 rel_tol: float = 1e-10):
        C = blocks[0].shape[0]
        self.prior_var = float(prior_var)
        self.d = floor.T.ravel() + self.prior_var          # stacked: cell-major, zone fastest
        factors = []
        for b, S in enumerate(blocks):
            lam, V = np.linalg.eigh(0.5 * (S + S.T))
            keep = lam > rel_tol * max(float(lam.max()), 1e-300)
            col = np.zeros((C * Z, int(keep.sum())))
            col[np.arange(C) * Z + b] = V[:, keep] * np.sqrt(lam[keep])
            factors.append(col)
        self.b = np.hstack(factors) if factors else None
        self.rank = 0 if self.b is None else self.b.shape[1]

    def diagonal(self) -> np.ndarray:
        return self.d + (np.square(self.b).sum(axis=1) if self.b is not None else 0.0)

    def to_dense(self) -> np.ndarray:
        out = np.diag(self.d)
        if self.b is not None:
            out += self.b @ self.b.T
        return out


# --------------------------------------------------------------------------
# Interval statistics
# --------------------------------------------------------------------------


def interval_stats(samples: np.ndarray, truth: np.ndarray) -> dict[str, np.ndarray]:
    """Per (zone, functional) statistics of a posterior sample ``(S, Z, F)``
    against ``truth`` ``(Z, F)`` (module notes)."""
    s = np.asarray(samples, float)
    q05, q25, q75, q95 = np.quantile(s, [0.05, 0.25, 0.75, 0.95], axis=0)
    mean, sd = s.mean(axis=0), s.std(axis=0, ddof=1)
    pit = ((s < truth[None]).mean(axis=0) + 0.5 * (s == truth[None]).mean(axis=0))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(sd > 0, (truth - mean) / sd, np.nan)
    return {"mean": mean, "sd": sd, "q05": q05, "q25": q25, "q75": q75, "q95": q95,
            "cover50": (truth >= q25) & (truth <= q75), "cover90": (truth >= q05) & (truth <= q95),
            "z": z, "pit": pit, "width50": q75 - q25, "width90": q95 - q05,
            "below_zero": q05 < 0}


def summarize(frame: pd.DataFrame, keys=("simulation", "cls")) -> pd.DataFrame:
    """Pooled calibration by ``keys`` (§4.4): coverage, RMS z, widths, the
    share of 90% intervals below zero, the direct-estimate reference (fitted
    cells), and the variation of coverage across replicates."""
    keys = list(keys)
    g = frame.groupby(keys)
    out = pd.DataFrame({
        "n": g.size(),
        "cover50": g["cover50"].mean(), "cover90": g["cover90"].mean(),
        "rms_z": g["z"].apply(lambda z: float(np.sqrt(np.nanmean(np.square(z))))),
        "median_width90": g["width90"].median(),
        "median_width90_over_se": g["width90_over_se"].median()
        if "width90_over_se" in frame else np.nan,
        "median_width90_over_truth": g["width90_over_truth"].median(),
        "share_below_zero": g["below_zero"].mean(),
    })
    if "direct_cover90" in frame:
        out["direct_cover90"] = g["direct_cover90"].mean()
    per_rep = frame.groupby([*keys, "replicate"])[["cover50", "cover90"]].mean()
    spread = per_rep.groupby(level=list(range(len(keys)))).agg(["std", "min", "max"])
    spread.columns = [f"{a}_rep_{b}" for a, b in spread.columns]
    return out.join(spread)


def pit_histogram(frame: pd.DataFrame, bins: int = 10, keys=("simulation", "cls")
                  ) -> pd.DataFrame:
    edges = np.linspace(0, 1, bins + 1)
    rows = {}
    for key, sub in frame.groupby(list(keys)):
        counts, _ = np.histogram(np.clip(sub["pit"], 0, 1), bins=edges)
        rows[key] = counts / max(counts.sum(), 1)
    return pd.DataFrame(rows, index=[f"{a:.1f}-{b:.1f}" for a, b in zip(edges[:-1], edges[1:])]).T


def decide(table: pd.DataFrame, primary: str = "S") -> tuple[dict, list[str]]:
    """§6 on :func:`summarize`'s table (keys simulation, cls)."""
    lines, verdict = [], {}
    for sim in [s for s in (primary, *[x for x in SIMULATIONS if x != primary])
                if s in table.index.get_level_values(0)]:
        sub = table.loc[sim]
        ok = {}
        for cls, row in sub.iterrows():
            ok[cls] = all(BANDS[lv][0] <= row[f"cover{int(lv * 100)}"] <= BANDS[lv][1]
                          for lv in LEVELS)
        others = {c: v for c, v in ok.items() if c != "rare"}
        others_pass = all(others.values()) if others else False
        rare = ok.get("rare")
        if others_pass and rare:
            out = "calibrated, rare groups included: stage 2 is the posterior; go to step 6"
        elif others_pass and rare is False:
            out = "calibrated except rare groups: step 5 (samplers)"
        else:   # other classes fail, whether rare groups pass or fail (plan v2, §6)
            out = ("not calibrated outside rare groups: stop and review the posterior "
                   "approximation (Laplace, tau fixed, theta_A fixed) before any sampler"
                   + (" (rare groups pass; plan version 2: also stop and review)"
                      if rare else ""))
        verdict[sim] = {"classes": ok, "others_pass": others_pass, "rare_pass": rare,
                        "decision": out}
        role = "primary" if sim == primary else "diagnostic"
        lines.append(f"Simulation {sim} ({role}): " + ", ".join(
            f"{c} {'pass' if v else 'FAIL'}" for c, v in ok.items()) + f" -> {out}")
    if primary in verdict and "G" in verdict and primary != "G":
        if not verdict[primary]["others_pass"] and verdict["G"]["others_pass"]:
            lines.append("  S fails where G passes: the failure is in the survey error's form "
                         "or in estimating Sigma, not in the posterior approximation.")
    decision = verdict.get(primary, {}).get("decision", "incomplete")
    lines.append(f"DECISION (section 6, simulation {primary}): {decision}")
    return {"decision": decision, "per_simulation": verdict}, lines


# --------------------------------------------------------------------------
# Step 4c: simulation S-cal, a post-stratified survey (PLAN_latent_step4c.md §2)
# --------------------------------------------------------------------------
#
# The same Bernoulli sample as S (draw_bernoulli with the same generator), its
# weights d_i = n_i/π calibrated to region-level controls from the realized
# population: total households, group-quarters persons, and persons by sex x
# broad age (0-17, 18-64, 65+). Raking (Deville and Särndal 1992's
# multiplicative distance, w = d exp(x'λ), solved by Newton for
# Σ w x = T), with the generalized-regression (GREG) weights
# w = d (1 + x'λ) as the fallback when raking does not converge. Tables from
# the calibrated weights. Covariance: the residual (linearization) estimator
# for calibration estimators (Deville and Särndal 1992, JASA 87:376-382;
# Särndal, Swensson and Wretman 1992, ch. 6; as implemented in R's
# sampling::calibev), V = ΣΣ (Δ_kl/π_kl)(w_k e_k)(w_l e_l), which under
# Bernoulli sampling (Δ_kl = 0 for k ≠ l, Δ_kk/π_kk = 1 - π) is
# (1 - π) Σ_k (w_k e_k)(w_k e_k)' = (1 - π)/π² Σ_i n_i g_i² e_i e_i', with
# g_i = w_i/d_i and e_i the residual of unit i's domain contributions (its
# cells in its own zone, zero elsewhere) after the design-weighted regression
# on the calibration variables over the region's sample. It covers every
# zone's cells jointly, so zones' errors are correlated. Cells whose
# calibrated estimate is zero get S's one-unit floor (1 - π)/π².

SEX_AGE_BANDS = (("male", 0, 18), ("male", 18, 65), ("male", 65, 200),
                 ("female", 0, 18), ("female", 18, 65), ("female", 65, 200))


def _lower_age(category: str) -> int:
    import re

    if re.search(r"_lt_\d+$", category):
        return 0
    found = re.search(r"_(?:ge_)?(\d+)(?:_to_\d+)?$", category)
    return int(found.group(1))


def calibration_variables(data, units: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Per region unit: [household, group-quarters persons, persons by sex x
    broad age] (8 columns)."""
    ut = [c.name for c in data.tables["unit_type"].categories]
    U = data.counts["unit_type"][units].toarray()
    hh = U[:, ut.index("household")]
    gq = U[:, ut.index("institutional")] + U[:, ut.index("noninstitutional")]
    cats = [c.name for c in data.tables["age_sex"].categories]
    A = data.counts["age_sex"][units].toarray()
    cols, names = [hh, gq], ["households", "gq_persons"]
    for sex, lo, hi in SEX_AGE_BANDS:
        pick = [j for j, c in enumerate(cats)
                if c.startswith(sex + "_") and lo <= _lower_age(c) < hi]
        cols.append(A[:, pick].sum(axis=1))
        names.append(f"{sex}_{lo}_{hi if hi < 200 else 'plus'}")
    return np.column_stack(cols).astype(float), names


def rake(d: np.ndarray, X: np.ndarray, T: np.ndarray, *, tol: float = 1e-10,
         max_iter: int = 100) -> tuple[np.ndarray, dict]:
    """Calibrated weights ``w`` with ``X'w = T``: raking (``w = d exp(x'λ)``,
    Newton), else GREG (``w = d (1 + x'λ)``) (notes above)."""
    lam = np.zeros(X.shape[1])
    scale = np.maximum(np.abs(T), 1.0)
    for it in range(1, max_iter + 1):
        w = d * np.exp(np.clip(X @ lam, -50, 50))
        gap = X.T @ w - T
        if np.abs(gap / scale).max() <= tol:
            return w, {"method": "raking", "iterations": it,
                       "max_rel_gap": float(np.abs(gap / scale).max())}
        Hm = (X * w[:, None]).T @ X
        try:
            lam = lam - np.linalg.solve(Hm, gap)
        except np.linalg.LinAlgError:
            break
    lam = np.linalg.solve((X * d[:, None]).T @ X, T - X.T @ d)
    w = d * (1.0 + X @ lam)
    gap = X.T @ w - T
    return w, {"method": "greg", "iterations": max_iter,
               "max_rel_gap": float(np.abs(gap / scale).max())}


def draw_calibrated(problem_all: RegionProblem, truth: TruthDraw, rng: np.random.Generator,
                    Xcal: np.ndarray, n_fitted: int, pi: float = PI) -> SurveyDraw:
    """Simulation S-cal (notes above). ``Xcal`` the calibration variables of the
    region's units (``problem_all``'s order); ``n_fitted`` the number of
    fitted cells (the first columns), whose joint covariance across zones is
    returned in ``full`` (stacked: cell-major, zone fastest)."""
    base = draw_bernoulli(problem_all, truth, rng, pi)        # the same sample as S
    n = base.sampled_units
    inputs = problem_all.inputs
    X = inputs.X_B.tocsr()
    Z, C = inputs.Y_B.shape
    zone = problem_all.zone_of_unit
    s = np.flatnonzero(n > 0)
    d = n[s] / pi
    Tc = Xcal.T @ truth.counts.astype(float)
    w, info = rake(d, Xcal[s], Tc)
    g = w / d
    Y = np.zeros((Z, C))
    for b in range(Z):
        own = zone[s] == b
        Y[b] = np.asarray(X[s[own]].T @ w[own]).ravel()
    Xs = Xcal[s]
    gram = (Xs * d[:, None]).T @ Xs
    c = (1.0 - pi) / pi ** 2
    amp = np.sqrt(c * n[s]) * g                              # per sampled record
    var = np.zeros((Z, C))
    Xr = X[s]
    for b in range(Z):
        own = (zone[s] == b).astype(float)
        Yb = Xr.multiply(own[:, None]).tocsc()               # domain contributions
        B = np.linalg.solve(gram, np.asarray(Yb.T @ (Xs * d[:, None])).T)   # (p, C)
        for lo in range(0, C, 256):
            hi = min(C, lo + 256)
            E = Yb[:, lo:hi].toarray() - Xs @ B[:, lo:hi]
            var[b, lo:hi] = np.square(amp[:, None] * E).sum(axis=0)
    # the fitted cells' joint covariance across zones
    Efull = np.zeros((s.size, n_fitted * Z))
    for b in range(Z):
        own = (zone[s] == b).astype(float)
        Yb = Xr[:, :n_fitted].multiply(own[:, None]).toarray()
        B = np.linalg.solve(gram, (Xs * d[:, None]).T @ Yb)
        Efull[:, np.arange(n_fitted) * Z + b] = amp[:, None] * (Yb - Xs @ B)
    full = Efull.T @ Efull
    floor = np.where(Y == 0, c, 0.0)
    info = {**info, "controls": Tc.tolist(), "achieved": (Xs.T @ w).tolist(),
            "sampled_records": int(s.size), "g_min": float(g.min()), "g_max": float(g.max())}
    return SurveyDraw(Y=Y, var=var + floor, floor=floor, sampled_units=n, full=full, info=info)


class FullSigma:
    """``Σ̂ + ω² I`` in the engine's form for a covariance that couples zones
    (S-cal): ``Σ̂ = V Λ V'`` (eigenvalues above ``1e-10`` of the largest kept) as
    the factor ``b``; the floor and ``ω²`` in ``d``."""

    is_tapered = False
    groups = None

    def __init__(self, full: np.ndarray, floor_stacked: np.ndarray, prior_var: float,
                 rel_tol: float = 1e-10):
        self.prior_var = float(prior_var)
        self.d = np.asarray(floor_stacked, float) + self.prior_var
        lam, V = np.linalg.eigh(0.5 * (full + full.T))
        keep = lam > rel_tol * max(float(lam.max()), 1e-300)
        self.b = V[:, keep] * np.sqrt(lam[keep])
        self.rank = int(keep.sum())

    def diagonal(self) -> np.ndarray:
        return self.d + np.square(self.b).sum(axis=1)

    def to_dense(self) -> np.ndarray:
        return np.diag(self.d) + self.b @ self.b.T


# --------------------------------------------------------------------------
# Step 5c: simulation S-calR, S-cal's sample with a replicate-weight
# covariance (PLAN_latent_step5c.md §2)
# --------------------------------------------------------------------------
#
# A systematic 1-in-8 sample of the realized population, S-calR's own (not
# S's Bernoulli sample: successive difference replication is designed for
# systematic samples and does not see a Bernoulli sample's random sizes;
# PLAN_latent_step5c.md §2, version 2): the population's units (each
# record's truth.counts copies, households and group-quarters persons) are
# sorted by zone, then at random within the zone (the draw's generator),
# and every 8th unit from a random start is taken. Weights d_i = n_i/π
# (n_i: record i's sampled units) raked to S-cal's region-level controls
# (calibration_variables, rake). Replicate weights by successive difference
# replication (SDR) in the same sort order: the sampled unit in position k
# (among the sampled units) gets, in replicate r,
#     f_kr = 1 + 2^(-3/2) H[R1(k), r] - 2^(-3/2) H[R2(k), r],
#     R1(k) = 1 + (k mod 79), R2(k) = 1 + ((k+1) mod 79)
# from H, a Hadamard matrix of order 80 (Paley's construction, q = 79) whose
# first row (all ones) is not used, so f_kr is 1 - 1/√2, 1 or 1 + 1/√2
# (about 0.3, 1.0 and 1.7). The factor formula, the unused first row, the
# order 80 and the multiplier 4/80 are the ACS's (ACS and PRCS Design and
# Methodology, version 3.0, 2022, ch. 12, citing Fay & Train 1995); the
# consecutive pairs (2,3), (3,4), ..., (80,2), ... follow that chapter's
# worked example (Table 12-1); the ACS's own repeating sequence of 780 row
# pairs (Navarro 2001a) is not reproduced. Successive units share one row,
# which makes (4/80) Σ_r (Σ_k (f_kr - 1) z_k)^2 the successive difference
# estimator Σ_k z_k^2 - Σ_k z_k z_{k+1} (derived here, H's rows orthogonal;
# the pairs cycle every 79 units). A record's replicate base weight is
# (1/π) Σ over its copies of f_kr; each replicate is raked to the same
# controls (the ACS reruns its weighting per replicate, ch. 12). Tables Y (full sample) and Y_r (each replicate) over
# every cell; covariance the ACS formula Σ̂ = (4/80) Σ_r (Y_r - Y)(Y_r - Y)'
# (its diagonal the published variance formula), held for the fitted cells
# as the factor L = √(4/80) [Y_1 - Y, ..., Y_80 - Y] (stacked: cell-major,
# zone fastest; rank at most 80); every cell's variance from the same
# formula (the held-out cells' are scored only). Cells whose calibrated
# estimate is zero get S's one-unit floor (1 - π)/π², as S and S-cal.

#: The ACS's successive-difference factor 4/R for its R = 80 replicates.
SDR_FACTOR = 4.0 / 80.0
#: The number of replicates, the order of the Hadamard matrix.
SDR_REPLICATES = 80


def hadamard_paley(q: int = SDR_REPLICATES - 1) -> np.ndarray:
    """A Hadamard matrix of order ``q + 1`` by Paley's first construction
    (``q`` a prime with ``q ≡ 3 mod 4``): ``H = I + S``, ``S`` the skew
    matrix bordering the Jacobsthal matrix ``Q[i, j] = χ(j - i)`` (``χ`` the
    quadratic character mod ``q``). Checked: ``H H' = (q + 1) I``."""
    if q < 3 or q % 4 != 3 or any(q % a == 0 for a in range(2, int(q ** 0.5) + 1)):
        raise ValueError("q must be a prime with q = 3 mod 4")
    chi = -np.ones(q, dtype=np.int64)
    chi[0] = 0
    chi[(np.arange(1, q) ** 2) % q] = 1
    idx = np.arange(q)
    Q = chi[(idx[None, :] - idx[:, None]) % q]
    S = np.zeros((q + 1, q + 1), dtype=np.int64)
    S[0, 1:] = 1
    S[1:, 0] = -1
    S[1:, 1:] = Q
    H = np.eye(q + 1, dtype=np.int64) + S
    if not np.array_equal(H @ H.T, (q + 1) * np.eye(q + 1, dtype=np.int64)):
        raise RuntimeError("Paley construction failed")
    return H.astype(float)


def sdr_factors(position: np.ndarray, H: np.ndarray) -> np.ndarray:
    """SDR replicate factors (notes above) of the units in sort positions
    ``position``: ``1 + 2^(-3/2) (H[R1(k)] - H[R2(k)])`` with ``R1(k) = 1 +
    (k mod (R-1))``, ``R2(k) = 1 + ((k+1) mod (R-1))``, H's first row (all
    ones) unused; (units × R)."""
    R = H.shape[0]
    if not np.all(H[0] == 1):
        raise ValueError("the Hadamard matrix's first row must be all ones")
    k = np.asarray(position, dtype=np.int64)
    return 1.0 + 2.0 ** -1.5 * (H[1 + k % (R - 1)] - H[1 + (k + 1) % (R - 1)])


def draw_calibrated_replicates(problem_all: RegionProblem, truth: TruthDraw,
                               rng: np.random.Generator, Xcal: np.ndarray,
                               n_fitted: int, pi: float = PI) -> SurveyDraw:
    """Simulation S-calR (notes above). ``Xcal``: the calibration variables of
    the region's units (``problem_all``'s unit order); ``n_fitted``: the
    number of fitted cells (the first columns), whose replicate factor is
    returned in ``factor`` (stacked rows × 80)."""
    inputs = problem_all.inputs
    X = inputs.X_B.tocsr()
    Z, C = inputs.Y_B.shape
    zone = problem_all.zone_of_unit
    step = round(1.0 / pi)
    if not np.isclose(step * pi, 1.0):
        raise ValueError("a systematic sample needs 1/pi to be an integer")
    # the population's units in sort order (zone, then at random); every step-th
    pop_rec = np.repeat(np.arange(truth.counts.size), truth.counts)
    order = np.lexsort((rng.random(pop_rec.size), zone[pop_rec]))
    picked = order[int(rng.integers(step))::step]              # sort order kept
    copy_of = pop_rec[picked]                                  # sampled unit -> record
    n = np.bincount(copy_of, minlength=truth.counts.size)
    H = hadamard_paley()
    R = H.shape[0]
    s = np.flatnonzero(n > 0)
    d = n[s] / pi
    Xs = Xcal[s]
    Tc = Xcal.T @ truth.counts.astype(float)
    w, info = rake(d, Xs, Tc)
    # SDR factors in the sampling order; the sampled units of a record summed
    copy_rec = np.searchsorted(s, copy_of)                     # sampled unit -> position in s
    f_copy = sdr_factors(np.arange(copy_rec.size), H)
    F = np.zeros((s.size, R))
    np.add.at(F, copy_rec, f_copy)                            # Σ over a record's copies
    W = np.empty((s.size, R))
    rep_info = []
    for r in range(R):
        W[:, r], ri = rake(F[:, r] / pi, Xs, Tc)
        rep_info.append(ri)
    Y = np.zeros((Z, C))
    Yr = np.zeros((Z, C, R))
    Xr = X[s]
    for b in range(Z):
        own = np.flatnonzero(zone[s] == b)
        Xb = Xr[own]
        Y[b] = np.asarray(Xb.T @ w[own]).ravel()
        Yr[b] = np.asarray(Xb.T @ W[own])
    D = Yr - Y[:, :, None]
    var = SDR_FACTOR * np.square(D).sum(axis=2)
    L = np.sqrt(SDR_FACTOR) * D[:, :n_fitted, :].transpose(1, 0, 2).reshape(n_fitted * Z, R)
    c = (1.0 - pi) / pi ** 2
    floor = np.where(Y == 0, c, 0.0)
    scale = np.maximum(np.abs(Tc), 1.0)
    gaps = np.abs(Xs.T @ W - Tc[:, None]) / scale[:, None]           # (controls, R)
    methods = [ri["method"] for ri in rep_info]
    g = w / d
    values, counts = np.unique(np.round(f_copy, 4), return_counts=True)
    info = {**info, "controls": Tc.tolist(), "achieved": (Xs.T @ w).tolist(),
            "sampled_records": int(s.size), "sampled_units": int(copy_rec.size),
            "population_units": int(pop_rec.size), "systematic_step": step,
            "g_min": float(g.min()), "g_max": float(g.max()),
            "replicates": int(R),
            "replicate_methods": {m: methods.count(m) for m in sorted(set(methods))},
            "replicate_iterations": [int(ri["iterations"]) for ri in rep_info],
            "replicate_max_rel_gap": float(gaps.max()) if R else 0.0,
            "replicate_max_rel_gaps": gaps.max(axis=0).tolist(),
            "unit_factor_values": {f"{v:.4f}": int(k) for v, k in zip(values, counts)},
            "factor_rank": int(np.linalg.matrix_rank(L)) if L.size else 0}
    return SurveyDraw(Y=Y, var=var + floor, floor=floor, sampled_units=n, info=info, factor=L)


class ReplicateSigma:
    """``Σ̂ + ω² I`` in the engine's form for S-calR: ``d`` = the zero-cell
    floor plus ``ω²``, the factor ``b = L`` (stacked rows × 80, rank at most
    80; :func:`draw_calibrated_replicates`), untapered.

    ``shrink`` = ``λ`` (step 5c §8): ``Σ̂_λ = (1 - λ) LL' + λ diag(v)``,
    ``v = diag(LL')`` the replicate variances, so ``d`` gains ``λ v`` and
    ``b = √(1 - λ) L``; every row's variance is unchanged. ``λ = 0`` is the
    replicate covariance itself; ``λ = 1`` its diagonal (``b`` then zero)."""

    is_tapered = False
    groups = None

    def __init__(self, L: np.ndarray, floor_stacked: np.ndarray, prior_var: float,
                 shrink: float = 0.0):
        if not 0.0 <= shrink <= 1.0:
            raise ValueError("shrink must be in [0, 1]")
        self.prior_var = float(prior_var)
        self.shrink = float(shrink)
        self.d = np.asarray(floor_stacked, float) + self.prior_var
        self.b = np.ascontiguousarray(L, dtype=float)
        if self.b.ndim != 2 or self.b.shape[0] != self.d.size:
            raise ValueError("L must have one row per stacked row")
        if self.shrink > 0.0:
            self.d = self.d + self.shrink * np.square(self.b).sum(axis=1)
            self.b = np.ascontiguousarray(np.sqrt(1.0 - self.shrink) * self.b)
        self.rank = int(self.b.shape[1])

    def diagonal(self) -> np.ndarray:
        return self.d + np.square(self.b).sum(axis=1)

    def to_dense(self) -> np.ndarray:
        return np.diag(self.d) + self.b @ self.b.T


#: Step 4c §3 bands: B2 wider; every other class step 4's.
BANDS_4C = {"B2": {0.9: (0.80, 0.95), 0.5: (0.40, 0.60)}}


def decide_bands(table: pd.DataFrame, primary: str = "S", wider: dict = BANDS_4C
                 ) -> tuple[dict, list[str]]:
    """Step 4c §3: every class within its band (``wider`` for the classes it
    names, step 4's otherwise; rare groups included), on ``primary``."""
    lines, verdict = [], {}
    for sim in [x for x in table.index.get_level_values(0).unique()]:
        sub = table.loc[sim]
        ok = {}
        for cls, row in sub.iterrows():
            bands = wider.get(cls, BANDS)
            ok[cls] = all(bands[lv][0] <= row[f"cover{int(lv * 100)}"] <= bands[lv][1]
                          for lv in LEVELS)
        verdict[sim] = {"classes": ok, "calibrated": all(ok.values())}
        role = "primary" if sim == primary else "reported"
        lines.append(f"Simulation {sim} ({role}): " + ", ".join(
            f"{c} {'pass' if v else 'FAIL'}" for c, v in ok.items()))
    if primary in verdict:
        fails = [c for c, v in verdict[primary]["classes"].items() if not v]
        decision = ("calibrated: model version 4 with (tau, c) chosen by B1 is the posterior; "
                    "go to step 6") if not fails else \
            f"stop and review (failing on {primary}: {', '.join(fails)})"
    else:
        decision = "incomplete"
    lines.append(f"DECISION (step 4c section 3, simulation {primary}): {decision}")
    return {"decision": decision, "per_simulation": verdict}, lines
