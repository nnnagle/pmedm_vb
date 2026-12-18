"""The generative pathway's simulator (``PLAN_generative.md`` version 17, §1).
This version: layers L0–L6, the atoms' distributions, the population, the
sample, the estimation and the publication.

**L0–L2, the distributions over atoms.** Every atom is a household or a
group-quarters (GQ) person (``Atoms.unit_type``); one status atom, vacant,
is added for the frame.

* Households (:func:`household_probabilities`): block group ``b``'s
  ``p^H_b ∝ exp(log_base_i + g(z_i)'u_b)`` over the household atoms, with
  ``log_base_i = log q_i + d(P,i) log γ + θ_P'h(z_i)`` (the PUMA's tilt, L1)
  and ``u_b ~ N(0, τ_H² I)`` (L2), ``g = h`` = ``kern100``.
* GQ (:func:`gq_probabilities`): ``p^G ∝ q_i γ^{d(P,i)}`` over the GQ atoms,
  the same in every block group (no PUMA or block-group tilt).

**L3, the population** (:func:`draw_population`), given the frame
(:class:`Frame`: housing units ``A_b`` per block group, GQ persons ``G_t`` per
tract, the PUMA's vacancy rate ``s``):

1. ``u_b`` per block group (all block groups, in order).
2. GQ persons split across each tract's ``B_t`` block groups that may hold
   them (:func:`split_gq`; ``Frame.gq_ok``, plan version 36: those with a GQ
   address): ``(G_b)_{b∈t} ~ DirMult(G_t, (β/B_t) 1)``, the others 0.
3. Housing units, per block group: one Dirichlet-multinomial over the
   household atoms and the vacant atom,
   ``DirMult(A_b, α_b π_b)``, ``π_b = ((1 − s) p^H_b, s)``.
4. GQ persons, per block group: ``DirMult(G_b, α^G_b p^G)``.

**Overdispersion** (derived here, the plan's "same rule"): one concentration
per unit, ``κ / U_P``, with ``U_P = Σ_b A_b + Σ_t G_t`` (housing units and GQ
persons), so ``α_b = κ A_b / U_P`` and ``α^G_b = κ G_b / U_P``, as
``α_b = κ N_b / N_A`` in ``PLAN_latent_step6.md`` §29's DGP-A.

**L4, the sample** (:func:`frame_units`, :func:`draw_sample`; constant
rates, the step 6 code's constants):

1. Two separate frames, each its own systematic 1-in-8 sample (``PI``) from
   its own random start: the housing units (households and vacant units),
   sorted by tract, block group, then at random; and the GQ persons, sorted
   the same way (the user, 2026-12-11: GQ a completely separate frame; D&M
   ch. 4 §4.5, a separate sample, about 2.5% a year in 2006–07, so about 1/8
   over five years; facilities and their groups of 10 not modeled).
2. A selected household self-responds with ``SELF_RESPONSE``; the other
   selected households and every selected vacant unit form the CAPI universe,
   in sampling order, from which a systematic ``CAPI_RATE`` subsample is
   kept from a random start (factor ``1/CAPI_RATE``; the rest factor 0); a
   subsampled household completes with ``CAPI_COMPLETION``; a subsampled
   vacant unit is identified (D&M §11.9).
3. A selected GQ person responds with ``GQ_RESPONSE``.

The random draws, in order: the housing units' sort keys, their start; the GQ
persons' sort keys, their start; self-response; the CAPI start; completion;
GQ response.

**L5, the estimation** (:func:`controls`, :func:`weight`, :func:`estimate`;
D&M ch. 11 and 12, plan version 17), each weight one per unit, the controls
the truth's:

1. Base weights ``8 ×`` the CAPI factor; GQ persons ``8``.
2. Noninterview adjustment by tract cells (``noninterview_cells``, at least
   10 responding households, fixed from the full sample): the responding
   households carry the cell's live households' weight; vacant units keep
   theirs; noninterviews get 0.
3. Tracts with at least 300 housing units (``FRAME_MIN``): interviewed
   households and vacant units ratio-adjusted to the tract's housing units.
4. All of them scaled to the PUMA's housing units.
5. Interviewed households raked (``rake``) to the PUMA's household persons by
   the six sex × age bands, their own total held at step 4's; vacant units
   unchanged.
6. Responding GQ persons ratio-adjusted to the GQ persons by tract × major
   type, then by major type at the PUMA (which spreads a cell without
   respondents over its type); if a type has no respondent, all of them to
   the PUMA's GQ persons.
7. 80 SDR replicates (``sdr_factors``, ``hadamard_paley``): housing units in
   their sampling order, factors with the ACS's two-tier tract finite
   population correction (:func:`fpc_factors`; self-responders and the CAPI
   subsample each their own); GQ persons their own sequence, no correction;
   steps 1–6 per replicate. Estimates per block group and tract,
   ``v = (4/80) Σ_r (Y_r − Y)²``.

**L6, the publication** (:func:`publish`, :func:`zero_count_weight`; plan §1
L6): the selected cells at their levels (block-group tables at block group
and tract, tract-only tables at tract), each table's total where its
published root is additive, and B25001/B25002. A cell estimated as zero gets
the Census zero-count variance ``w·k`` (``census_data_sources.md`` §3–4):
``w`` the larger of the PUMA's average final housing-unit and person weights
(the state's stand-in), ``k`` by the area's estimated total population
(:data:`K_VALUES`).

A Dirichlet-multinomial is drawn as independent gammas, normalized, then a
multinomial (:func:`dirmult`; standard). The gammas are drawn on the log
scale, ``log Gamma(a) = log Gamma(a + 1) + log(V)/a`` with ``V`` uniform (an
exact identity), and normalized there: at the small shapes a small
concentration gives, gammas drawn directly fall below the smallest double
and can all be 0. Its moments in closed form are
:func:`~pmedm_vb.latent.components.dirmult_moments`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp

from pmedm_vb.latent.components import atom_probabilities

#: The GQ split's concentration across a tract's block groups (§5 item 4).
BETA = 0.5

# L4's rates: the step 6 code's values (``calibration.PI``; ``block_groups``'s
# ``SELF_RESPONSE``, ``CAPI_RATE``, ``CAPI_COMPLETION``, ``GQ_RESPONSE``), kept
# here so that this module does not import them (their modules import torch);
# ``experiments/latent/generative.py`` checks that they agree.
PI = 1.0 / 8.0
SELF_RESPONSE = 0.55
CAPI_RATE = 1.0 / 3.0
CAPI_COMPLETION = 0.63
GQ_RESPONSE = 0.74


@dataclass
class Frame:
    """The fixed frame (L3): ``A`` housing units per block group, ``G_tract``
    GQ persons per tract, ``bg_tract`` each block group's tract, ``vacancy``
    the PUMA's vacancy rate ``s``, ``beta`` the GQ split's concentration,
    ``gq_ok`` the block groups that may hold GQ persons (``None``: all)."""

    A: np.ndarray
    G_tract: np.ndarray
    bg_tract: np.ndarray
    vacancy: float
    beta: float = BETA
    gq_ok: np.ndarray | None = None

    def __post_init__(self):
        self.A = np.asarray(self.A, dtype=np.int64)
        self.G_tract = np.asarray(self.G_tract, dtype=np.int64)
        self.bg_tract = np.asarray(self.bg_tract, dtype=np.int64)
        if self.A.shape != self.bg_tract.shape:
            raise ValueError("A and bg_tract need one entry per block group")
        if (self.A < 0).any() or (self.G_tract < 0).any():
            raise ValueError("A and G_tract must be non-negative")
        if not 0.0 <= self.vacancy < 1.0:
            raise ValueError("vacancy must be in [0, 1)")
        if not self.beta > 0:
            raise ValueError("beta must be positive")
        if self.bg_tract.min() < 0 or self.bg_tract.max() >= self.G_tract.size:
            raise ValueError("bg_tract out of range")
        if self.gq_ok is None:
            self.gq_ok = np.ones(self.A.size, dtype=bool)
        self.gq_ok = np.asarray(self.gq_ok, dtype=bool)
        if self.gq_ok.shape != self.A.shape:
            raise ValueError("gq_ok needs one entry per block group")
        has_bg = np.bincount(self.bg_tract, weights=self.gq_ok.astype(float),
                             minlength=self.G_tract.size) > 0
        if (self.G_tract[~has_bg] > 0).any():
            raise ValueError("a tract with GQ persons has no block group that may hold them")

    def gq_members(self, t: int) -> np.ndarray:
        """Tract ``t``'s block groups that may hold GQ persons, in order."""
        return np.flatnonzero((self.bg_tract == t) & self.gq_ok)

    @property
    def B(self) -> int:
        return int(self.A.size)

    @property
    def units(self) -> int:
        """``U_P``: housing units and GQ persons."""
        return int(self.A.sum() + self.G_tract.sum())


@dataclass
class Population:
    """One draw of L3. ``U`` the household tilts ``(B × K)``; ``households``
    and ``gq`` the counts over the atoms ``(B × M)``, zero off their own
    atoms; ``vacant`` and ``gq_b`` per block group."""

    U: np.ndarray
    households: sp.csr_matrix
    gq: sp.csr_matrix
    vacant: np.ndarray
    gq_b: np.ndarray

    @property
    def occupied(self) -> np.ndarray:
        """Households per block group."""
        return np.asarray(self.households.sum(axis=1)).ravel().astype(np.int64)

    def counts(self) -> sp.csr_matrix:
        """Every unit (households and GQ persons) by block group and atom."""
        return (self.households + self.gq).tocsr()


def dirmult(N: int, alpha: float, p: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One draw of ``DirMult(N, α p)`` (``p`` sums to 1; zeros get nothing):
    gammas of shape ``α p``, drawn and normalized on the log scale (module
    notes), then a multinomial."""
    p = np.asarray(p, float)
    x = np.zeros(p.size, dtype=np.int64)
    if N == 0:
        return x
    live = np.flatnonzero(p > 0)
    a = np.maximum(alpha * p[live], 1e-300)
    log_g = np.log(rng.gamma(a + 1.0)) + np.log1p(-rng.random(a.size)) / a
    log_g -= log_g.max()
    w = np.exp(log_g)
    x[live] = rng.multinomial(int(N), w / w.sum())
    return x


def household_probabilities(log_base: np.ndarray, basis: np.ndarray, U: np.ndarray,
                            household: np.ndarray) -> np.ndarray:
    """``(M_H, B)``: ``p^H_b`` over the household atoms (``household`` their
    indices among the atoms; ``log_base`` and ``basis`` over every atom)."""
    household = np.asarray(household)
    return atom_probabilities(np.asarray(log_base, float)[household],
                              np.asarray(basis, float)[household], U)


def gq_probabilities(log_base_gq: np.ndarray, gq: np.ndarray) -> np.ndarray:
    """``(M_G,)``: ``p^G ∝ exp(log_base_gq)`` over the GQ atoms (``gq`` their
    indices; ``log_base_gq = log q + d log γ``, over every atom)."""
    lb = np.asarray(log_base_gq, float)[np.asarray(gq)]
    p = np.exp(lb - lb.max())
    return p / p.sum()


def split_gq(frame: Frame, rng: np.random.Generator) -> np.ndarray:
    """``(B,)``: each tract's GQ persons split across its block groups that
    may hold them (module notes, item 2)."""
    out = np.zeros(frame.B, dtype=np.int64)
    for t in range(frame.G_tract.size):
        members = frame.gq_members(t)
        if frame.G_tract[t] == 0:
            continue
        out[members] = dirmult(int(frame.G_tract[t]), frame.beta,
                               np.full(members.size, 1.0 / members.size), rng)
    return out


def unit_concentration(frame: Frame, kappa: float) -> float:
    """``κ / U_P`` (module notes)."""
    return float(kappa) / frame.units


def draw_housing_units(A_b: int, alpha: float, p_hh: np.ndarray, vacancy: float,
                       rng: np.random.Generator) -> tuple[np.ndarray, int]:
    """Block group ``b``'s housing units (module notes, item 3):
    ``(households over the household atoms, vacant)``."""
    x = dirmult(int(A_b), alpha, np.append((1.0 - vacancy) * np.asarray(p_hh, float), vacancy),
                rng)
    return x[:-1], int(x[-1])


def draw_population(frame: Frame, log_base: np.ndarray, basis: np.ndarray, tau: float,
                    log_base_gq: np.ndarray, unit_type: np.ndarray, kappa: float,
                    rng: np.random.Generator) -> Population:
    """One draw of L3 (module notes, items 1–4, in that order). ``log_base``
    the household atoms' (L1 included), ``log_base_gq`` the GQ atoms'
    (``log q + d log γ``), both over every atom; ``basis`` ``g`` over every
    atom; ``unit_type`` as ``Atoms.unit_type``."""
    unit_type = np.asarray(unit_type)
    hh = np.flatnonzero(unit_type == "household")
    gq = np.flatnonzero(unit_type != "household")
    M, B = unit_type.size, frame.B
    U = rng.normal(0.0, tau, size=(B, np.asarray(basis).shape[1]))
    gq_b = split_gq(frame, rng)
    a = unit_concentration(frame, kappa)
    P = household_probabilities(log_base, basis, U, hh)
    rows, cols, vals = [], [], []
    vacant = np.zeros(B, dtype=np.int64)
    for b in range(B):
        if frame.A[b] == 0:
            continue
        x, vacant[b] = draw_housing_units(frame.A[b], a * frame.A[b], P[:, b], frame.vacancy,
                                          rng)
        nz = np.flatnonzero(x)
        rows.append(np.full(nz.size, b))
        cols.append(hh[nz])
        vals.append(x[nz])
    households = _csr(rows, cols, vals, B, M)
    pG = gq_probabilities(log_base_gq, gq)
    rows, cols, vals = [], [], []
    for b in range(B):
        if gq_b[b] == 0:
            continue
        x = dirmult(int(gq_b[b]), a * gq_b[b], pG, rng)
        nz = np.flatnonzero(x)
        rows.append(np.full(nz.size, b))
        cols.append(gq[nz])
        vals.append(x[nz])
    return Population(U=U, households=households, gq=_csr(rows, cols, vals, B, M),
                      vacant=vacant, gq_b=gq_b)


def _csr(rows, cols, vals, B, M) -> sp.csr_matrix:
    if not rows:
        return sp.csr_matrix((B, M), dtype=np.int64)
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(B, M), dtype=np.int64)


# --------------------------------------------------------------------------
# L4, the sample
# --------------------------------------------------------------------------


@dataclass
class Units:
    """A population's units in a fixed enumeration (the frames before any
    sort): per housing unit its block group and household atom (``-1``
    vacant); per GQ person its block group and atom."""

    hu_bg: np.ndarray
    hu_atom: np.ndarray
    gq_bg: np.ndarray
    gq_atom: np.ndarray


@dataclass
class Sample:
    """One draw of L4. ``hu`` and ``gq``: the selected units' indices into
    :class:`Units`, in sampling order; per selected housing unit ``ssf`` (1
    self-responded, ``1/CAPI_RATE`` in the CAPI subsample, 0 neither),
    ``self_resp``, ``in_capi`` and ``interviewed`` (a household interview or
    an identified vacant unit); per selected GQ person ``gq_resp``."""

    hu: np.ndarray
    ssf: np.ndarray
    self_resp: np.ndarray
    in_capi: np.ndarray
    interviewed: np.ndarray
    gq: np.ndarray
    gq_resp: np.ndarray


def _expand(counts: sp.csr_matrix) -> tuple[np.ndarray, np.ndarray]:
    """One entry per unit of a ``(B, M)`` count matrix: block group, atom."""
    counts = counts.tocsr()
    rows = np.repeat(np.arange(counts.shape[0]), np.diff(counts.indptr))
    reps = counts.data.astype(np.int64)
    return np.repeat(rows, reps), np.repeat(counts.indices.astype(np.int64), reps)


def frame_units(pop: Population) -> Units:
    """The population's housing units (households, then vacant units, by
    block group) and GQ persons (module notes, L4)."""
    hb, ha = _expand(pop.households)
    vb = np.repeat(np.arange(pop.vacant.size), pop.vacant)
    gb, ga = _expand(pop.gq)
    return Units(hu_bg=np.concatenate([hb, vb]),
                 hu_atom=np.concatenate([ha, np.full(vb.size, -1, dtype=np.int64)]),
                 gq_bg=gb, gq_atom=ga)


def systematic(n: int, step: int, rng: np.random.Generator) -> np.ndarray:
    """Positions ``start, start + step, ...`` below ``n``, ``start`` uniform
    on ``0..step−1``."""
    return np.arange(int(rng.integers(step)), n, step)


#: The frames' sort (``by_block_group``: tract, block group, then at random,
#: the design; ``False``: tract, then at random, a diagnostic).
def _sorted(bg: np.ndarray, bg_tract: np.ndarray, rng: np.random.Generator,
            by_block_group: bool = True) -> np.ndarray:
    key = bg if by_block_group else np.zeros_like(bg)
    return np.lexsort((rng.random(bg.size), key, np.asarray(bg_tract)[bg]))


def draw_sample(units: Units, bg_tract: np.ndarray, rng: np.random.Generator, *,
                pi: float = PI, self_response: float = SELF_RESPONSE,
                capi_rate: float = CAPI_RATE, capi_completion: float = CAPI_COMPLETION,
                gq_response: float = GQ_RESPONSE, sort_block_group: bool = True) -> Sample:
    """One draw of L4 (module notes). ``sort_block_group=False`` (a
    diagnostic) sorts the frames by tract, then at random."""
    step, capi_step = round(1.0 / pi), round(1.0 / capi_rate)
    if not (np.isclose(step * pi, 1.0) and np.isclose(capi_step * capi_rate, 1.0)):
        raise ValueError("systematic sampling needs 1/pi and 1/capi_rate to be integers")
    order = _sorted(units.hu_bg, bg_tract, rng, sort_block_group)
    hu = order[systematic(order.size, step, rng)]
    order_gq = _sorted(units.gq_bg, bg_tract, rng, sort_block_group)
    gq = order_gq[systematic(order_gq.size, step, rng)]
    is_vac = units.hu_atom[hu] < 0
    is_hh = ~is_vac
    n = hu.size
    self_resp = is_hh & (rng.random(n) < self_response)
    universe = np.flatnonzero(~self_resp)                 # the other households, every vacant
    in_capi = np.zeros(n, bool)
    in_capi[universe[systematic(universe.size, capi_step, rng)]] = True
    completes = rng.random(n) < capi_completion
    ssf = np.where(self_resp, 1.0, np.where(in_capi, float(capi_step), 0.0))
    interviewed = self_resp | (in_capi & is_hh & completes) | (in_capi & is_vac)
    gq_resp = rng.random(gq.size) < gq_response
    return Sample(hu=hu, ssf=ssf, self_resp=self_resp, in_capi=in_capi,
                  interviewed=interviewed, gq=gq, gq_resp=gq_resp)


# --------------------------------------------------------------------------
# L5, the estimation
# --------------------------------------------------------------------------

#: Major GQ types the atoms carry, in the column order of the GQ cells.
GQ_TYPES = ("noninstitutional", "institutional")


@dataclass
class Controls:
    """L5's controls, from the truth (exact): ``hu_tract`` the housing units
    per tract (the frame's; their sum the PUMA's), ``hh_persons`` the
    household persons by the six sex × age bands, ``gq_cell`` the GQ persons
    by tract × major type (``GQ_TYPES``' order)."""

    hu_tract: np.ndarray
    hh_persons: np.ndarray
    gq_cell: np.ndarray


def controls(pop: Population, units: Units, frame: Frame, bands: np.ndarray,
             institutional: np.ndarray) -> Controls:
    """The truth's controls. ``bands``: persons per atom by the six bands
    (``M × 6``); ``institutional``: per atom, an institutional GQ atom."""
    hh_per_atom = np.asarray(pop.households.sum(axis=0)).ravel().astype(float)
    nT = frame.G_tract.size
    cell = frame.bg_tract[units.gq_bg] * 2 + institutional[units.gq_atom].astype(np.int64)
    return Controls(
        hu_tract=np.bincount(frame.bg_tract, weights=frame.A, minlength=nT).astype(float),
        hh_persons=bands.T @ hh_per_atom,
        gq_cell=np.bincount(cell, minlength=2 * nT).reshape(nT, 2).astype(float))


@dataclass
class Weights:
    """One draw of L5: per selected housing unit (``hu``) and GQ person
    (``gq``), in sampling order, the full-sample weight (column 0) and the
    replicates' (columns 1…R); 0 for a unit without an interview."""

    hu: np.ndarray
    gq: np.ndarray
    info: dict


#: The tract finite population correction's forms (plan version 18): ``two``
#: the ACS's two-tier correction (the design), ``single`` one correction for
#: every housing unit, ``off`` none (the last two diagnostics).
FPC_MODES = ("two", "single", "off")
#: L5 weighting: the design and two diagnostics (:func:`weight`).
WEIGHTING = ("full", "no-rake", "base")


def fpc_factors(units: Units, smp: Sample, frame: Frame, fpc: str = "two") -> np.ndarray:
    """Per selected housing unit, the finite population correction on its
    replicate factor. ``two`` (Starsinic & Navarro 2010, ACS09-V-3; plan
    version 18), per tract with ``N`` its housing units and ``R`` the share of
    its selected units that self-respond (all base weights equal):
    self-responders ``√(1 − F₁)``, ``F₁ = n_self / (N R)``; units in the CAPI
    subsample ``√(1 − F₂)``, ``F₂ = n_CAPI / (N (1 − R))``, ``n_CAPI`` the
    subsample's interviewed households and identified vacant units; other
    units (weight 0) 1. ``single``: ``√(1 − n/N)`` for every unit, ``n`` the
    tract's selected units. ``off``: 1."""
    if fpc not in FPC_MODES:
        raise ValueError(f"fpc must be one of {FPC_MODES}")
    nT = frame.G_tract.size
    tract = frame.bg_tract[units.hu_bg[smp.hu]]
    if fpc == "off":
        return np.ones(smp.hu.size)
    N = np.bincount(frame.bg_tract, weights=frame.A, minlength=nT).astype(float)
    n_sel = np.bincount(tract, minlength=nT).astype(float)
    safe = np.where(N > 0, N, 1.0)
    if fpc == "single":
        return np.sqrt(np.clip(1.0 - n_sel / safe, 0.0, 1.0))[tract]
    n_self = np.bincount(tract[smp.self_resp], minlength=nT).astype(float)
    n_capi = np.bincount(tract[smp.in_capi & smp.interviewed], minlength=nT).astype(float)
    R = np.where(n_sel > 0, n_self / np.where(n_sel > 0, n_sel, 1.0), 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        F1 = np.where(N * R > 0, n_self / (safe * R), 0.0)
        F2 = np.where(N * (1.0 - R) > 0, n_capi / (safe * (1.0 - R)), 0.0)
    corr = np.ones(smp.hu.size)
    corr[smp.self_resp] = np.sqrt(np.clip(1.0 - F1, 0.0, 1.0))[tract[smp.self_resp]]
    corr[smp.in_capi] = np.sqrt(np.clip(1.0 - F2, 0.0, 1.0))[tract[smp.in_capi]]
    return corr


def replicate_factors(units: Units, smp: Sample, frame: Frame, H: np.ndarray, *,
                      fpc: str = "two") -> tuple[np.ndarray, np.ndarray]:
    """SDR factors (``sdr_factors``) for the selected housing units, each with
    its finite population correction ``1 + (f − 1) × corr``
    (:func:`fpc_factors`), and for the selected GQ persons, their own
    sequence, no correction (plan versions 17–18)."""
    from pmedm_vb.latent.calibration import sdr_factors

    corr = fpc_factors(units, smp, frame, fpc)
    f_hu = 1.0 + (sdr_factors(np.arange(smp.hu.size), H) - 1.0) * corr[:, None]
    f_gq = sdr_factors(np.arange(smp.gq.size), H)
    return f_hu, f_gq


def _rel(gap: np.ndarray, target: np.ndarray) -> float:
    gap = np.abs(np.asarray(gap, float))
    return float((gap / np.maximum(np.abs(target), 1.0)).max()) if gap.size else 0.0


def weight(units: Units, smp: Sample, frame: Frame, ctl: Controls, bands: np.ndarray,
           institutional: np.ndarray, *, replicates: bool = True, pi: float = PI,
           fpc: str = "two", steps: str = "full") -> Weights:
    """L5's weighting (module notes; plan §1 L5, version 17), the full sample
    and, with ``replicates``, the 80 SDR replicates (``fpc``: the tract
    correction, :func:`replicate_factors`). ``info['gaps']``: per control, the
    largest relative gap over the full sample and replicates. ``steps``
    (``WEIGHTING``): ``full`` the design; diagnostics ``no-rake`` (step 5
    left out) and ``base`` (steps 3–5 left out: base weights and the
    noninterview adjustment only, GQ as the design)."""
    if steps not in WEIGHTING:
        raise ValueError(f"steps must be one of {WEIGHTING}")
    from pmedm_vb.latent.block_groups import (
        FRAME_MIN,
        MIN_RESPONSES,
        noninterview_cells,
    )
    from pmedm_vb.latent.calibration import hadamard_paley, rake

    nT = frame.G_tract.size
    bg_tract = frame.bg_tract
    hu_tract = bg_tract[units.hu_bg[smp.hu]]
    is_vac = units.hu_atom[smp.hu] < 0
    is_hh = ~is_vac
    live = smp.ssf > 0
    hh_live = is_hh & live
    resp = hh_live & smp.interviewed
    vac_id = is_vac & live & smp.interviewed
    kept = resp | vac_id
    # noninterview cells, from the full sample (fixed for the replicates)
    cell_of_tract = noninterview_cells(hu_tract[hh_live], smp.interviewed[hh_live], nT,
                                       MIN_RESPONSES)
    cell = cell_of_tract[hu_tract]
    n_cells = int(cell_of_tract.max()) + 1
    framed = ctl.hu_tract >= FRAME_MIN
    if np.any(framed & (np.bincount(hu_tract[kept], minlength=nT) == 0)):
        raise ValueError("a framed tract has no interviewed household or vacant unit")
    hu_P = float(ctl.hu_tract.sum())
    Xp = bands[units.hu_atom[smp.hu[resp]]]
    Xr = np.column_stack([np.ones(Xp.shape[0]), Xp])        # [household, six bands]
    # GQ
    gq_tract = bg_tract[units.gq_bg[smp.gq]]
    gq_type = institutional[units.gq_atom[smp.gq]].astype(np.int64)
    gq_cell = gq_tract * 2 + gq_type
    g_resp = smp.gq_resp
    G_cell = ctl.gq_cell.ravel()
    has_resp = np.bincount(gq_cell[g_resp], minlength=2 * nT) > 0
    empty = (G_cell > 0) & ~has_resp
    G_type = ctl.gq_cell.sum(axis=0)
    resp_type = np.bincount(gq_type[g_resp], minlength=2) > 0
    type_spread = bool(np.any((G_type > 0) & ~resp_type))
    clean_type = ~np.bincount(np.arange(2 * nT) % 2, weights=empty, minlength=2).astype(bool)
    if G_cell.sum() > 0 and not g_resp.any():
        raise ValueError("GQ persons in the truth but no responding GQ person")
    gaps: dict[str, float] = {}
    methods: list[str] = []

    def note(name, value):
        gaps[name] = max(gaps.get(name, 0.0), value)

    def gq_weights(f_gq: np.ndarray) -> np.ndarray:
        # 6. GQ
        g = np.zeros(smp.gq.size)
        if g_resp.any():
            bg0 = f_gq / pi
            g[g_resp] = bg0[g_resp]
            cur = np.bincount(gq_cell[g_resp], weights=g[g_resp], minlength=2 * nT)
            ratio = np.where(has_resp, G_cell / np.where(cur > 0, cur, 1.0), 0.0)
            g[g_resp] *= ratio[gq_cell[g_resp]]
            if type_spread:
                g[g_resp] *= G_type.sum() / g[g_resp].sum()
                note("PUMA GQ persons (no respondent of a type)",
                     _rel([g.sum() - G_type.sum()], [G_type.sum()]))
            else:
                cur = np.bincount(gq_type[g_resp], weights=g[g_resp], minlength=2)
                r = np.where(G_type > 0, G_type / np.where(cur > 0, cur, 1.0), 1.0)
                g[g_resp] *= r[gq_type[g_resp]]
                cur = np.bincount(gq_type[g_resp], weights=g[g_resp], minlength=2)
                note("PUMA GQ persons by major type", _rel(cur - G_type, G_type))
                cur = np.bincount(gq_cell[g_resp], weights=g[g_resp], minlength=2 * nT)
                ok = has_resp & clean_type[np.arange(2 * nT) % 2]
                note("tract x major type GQ cells", _rel((cur - G_cell)[ok], G_cell[ok]))
        return g

    def one(f_hu: np.ndarray, f_gq: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        # 1. base weights
        b0 = f_hu * smp.ssf / pi
        w = b0.copy()
        # 2. noninterview
        num = np.bincount(cell[hh_live], weights=b0[hh_live], minlength=n_cells)
        den = np.bincount(cell[resp], weights=b0[resp], minlength=n_cells)
        w[resp] *= (num / den)[cell[resp]]
        w[~kept] = 0.0
        note("noninterview cells", _rel(np.bincount(cell[resp], weights=w[resp],
                                                    minlength=n_cells) - num, num))
        if steps == "base":
            return w, gq_weights(f_gq)
        # 3. tract frame step
        tot = np.bincount(hu_tract[kept], weights=w[kept], minlength=nT)
        adj = np.where(framed, ctl.hu_tract / np.where(tot > 0, tot, 1.0), 1.0)
        w[kept] *= adj[hu_tract[kept]]
        tot = np.bincount(hu_tract[kept], weights=w[kept], minlength=nT)
        note("framed tracts' housing units", _rel((tot - ctl.hu_tract)[framed],
                                                  ctl.hu_tract[framed]))
        # 4. the PUMA's housing units
        w[kept] *= hu_P / w[kept].sum()
        note("PUMA housing units (step 4)", _rel([w[kept].sum() - hu_P], [hu_P]))
        if steps == "no-rake":
            return w, gq_weights(f_gq)
        # 5. persons, households held at the occupied estimate
        T = np.concatenate([[w[resp].sum()], ctl.hh_persons])
        w[resp], ri = rake(w[resp], Xr, T)
        methods.append(ri["method"])
        note("household persons by band, households", _rel(Xr.T @ w[resp] - T, T))
        note("PUMA housing units (step 5)", _rel([w[kept].sum() - hu_P], [hu_P]))
        return w, gq_weights(f_gq)

    R = 0
    if replicates:
        H = hadamard_paley()
        R = H.shape[0]
        f_hu, f_gq = replicate_factors(units, smp, frame, H, fpc=fpc)
    W_hu = np.zeros((smp.hu.size, 1 + R))
    W_gq = np.zeros((smp.gq.size, 1 + R))
    W_hu[:, 0], W_gq[:, 0] = one(np.ones(smp.hu.size), np.ones(smp.gq.size))
    for r in range(R):
        W_hu[:, 1 + r], W_gq[:, 1 + r] = one(f_hu[:, r], f_gq[:, r])
    d = smp.ssf[resp] / pi
    info = {"gaps": gaps,
            "rake_methods": {m: methods.count(m) for m in sorted(set(methods))},
            "negative_weights": int((W_hu < 0).sum() + (W_gq < 0).sum()),
            "noninterview_cells": n_cells, "framed_tracts": int(framed.sum()),
            "gq_empty_cells": int(empty.sum()), "gq_in_empty_cells": float(G_cell[empty].sum()),
            "gq_type_spread": type_spread,
            "household_g": (float((W_hu[resp, 0] / d).min()), float((W_hu[resp, 0] / d).max())),
            "replicates": R, "fpc": fpc, "steps": steps}
    return Weights(hu=W_hu, gq=W_gq, info=info)


@dataclass
class Estimates:
    """L5's estimates: per block group (``_B``) and tract (``_T``) the
    full-sample totals ``Y`` and the replicate variances ``v``
    ``(4/R) Σ_r (Y_r − Y)²`` (no zero-count rule: that is L6's). Columns: the
    functionals, then housing units, then vacant units. ``E_B``, with
    ``estimate(..., replicates=True)``: per block group the full-sample and
    replicate totals ``(B × (1 + R) × columns)``, from which the replicate
    covariance of any cells follows; otherwise ``None``."""

    Y_B: np.ndarray
    v_B: np.ndarray
    Y_T: np.ndarray
    v_T: np.ndarray
    E_B: np.ndarray | None = None


def estimate(units: Units, smp: Sample, W: Weights, G: sp.spmatrix, frame: Frame, *,
             replicates: bool = False) -> Estimates:
    """The weighted totals and their replicate variances (``SDR_FACTOR``);
    ``replicates``: also the block groups' replicate totals (``E_B``)."""
    from pmedm_vb.latent.calibration import SDR_FACTOR

    G = sp.csr_matrix(G, dtype=float)
    F = G.shape[1]
    atom_hu = units.hu_atom[smp.hu]
    hu_on = W.hu[:, 0] != 0
    gq_on = W.gq[:, 0] != 0
    a_hu, a_gq = atom_hu[hu_on], units.gq_atom[smp.gq[gq_on]]
    vac = a_hu < 0
    extra_hu = sp.csr_matrix(np.column_stack([np.ones(a_hu.size), vac.astype(float)]))
    rows_hu = sp.hstack([G[np.where(vac, 0, a_hu)].multiply((~vac)[:, None]), extra_hu])
    rows_gq = sp.hstack([G[a_gq], sp.csr_matrix((a_gq.size, 2))])
    C = sp.vstack([rows_hu, rows_gq]).tocsr()
    Wk = np.vstack([W.hu[hu_on], W.gq[gq_on]])
    bg = np.concatenate([units.hu_bg[smp.hu[hu_on]], units.gq_bg[smp.gq[gq_on]]])
    order = np.argsort(bg, kind="stable")
    C, Wk, bg = C[order], Wk[order], bg[order]
    bounds = np.searchsorted(bg, np.arange(frame.B + 1))
    E = np.zeros((frame.B, Wk.shape[1], F + 2))
    for b in range(frame.B):
        lo, hi = bounds[b], bounds[b + 1]
        if hi > lo:
            E[b] = (C[lo:hi].T @ Wk[lo:hi]).T
    nT = frame.G_tract.size
    ET = np.zeros((nT,) + E.shape[1:])
    np.add.at(ET, frame.bg_tract, E)

    def moments(X):
        Y = X[:, 0]
        return Y, SDR_FACTOR * np.square(X[:, 1:] - Y[:, None]).sum(axis=1)

    Y_B, v_B = moments(E)
    Y_T, v_T = moments(ET)
    return Estimates(Y_B=Y_B, v_B=v_B, Y_T=Y_T, v_T=v_T, E_B=E if replicates else None)



# --------------------------------------------------------------------------
# L6, the publication
# --------------------------------------------------------------------------

#: The Census k-values by the area's total population (``census_data_sources.md``
#: §4, Table APP2): ``(upper bound, k)``, the bound exclusive.
K_VALUES = ((5_000, 4), (10_000, 8), (20_000, 10), (30_000, 14), (50_000, 18), (np.inf, 22))


def k_value(population: np.ndarray) -> np.ndarray:
    """Per area, the k-value of its total population (:data:`K_VALUES`)."""
    population = np.asarray(population, float)
    bounds = np.array([b for b, _ in K_VALUES])
    ks = np.array([k for _, k in K_VALUES])
    return ks[np.searchsorted(bounds, population, side="right")]


def zero_count_weight(units: Units, smp: Sample, W: Weights, persons: np.ndarray
                      ) -> tuple[float, dict]:
    """``w`` of the zero-count variance ``w·k`` (plan §1 L6, version 17): the
    larger of the PUMA's average final housing-unit weight (over the
    interviewed housing units, vacant included) and its average final person
    weight (over the responding households' persons and GQ persons), both
    from the full sample. ``persons``: per atom, its persons (a household's;
    1 for a GQ person)."""
    w_hu = W.hu[:, 0]
    on = w_hu > 0
    atom = units.hu_atom[smp.hu]
    occ = on & (atom >= 0)
    n_p = np.asarray(persons, float)[atom[occ]]
    g = W.gq[:, 0]
    g_on = g > 0
    avg_hu = float(w_hu[on].mean())
    avg_person = float((w_hu[occ] @ n_p + g[g_on].sum()) / (n_p.sum() + g_on.sum()))
    return max(avg_hu, avg_person), {"average_hu_weight": avg_hu,
                                     "average_person_weight": avg_person}


@dataclass
class Published:
    """L6's published cells: ``names`` (``"table.category"``), and per level
    the estimates and variances, ``(areas × cells)``, NaN where the cell is
    not published at that level. ``zero_var_B``/``_T``: per area ``w·k``."""

    names: np.ndarray
    Y_B: np.ndarray
    v_B: np.ndarray
    Y_T: np.ndarray
    v_T: np.ndarray
    zero_var_B: np.ndarray
    zero_var_T: np.ndarray
    info: dict


def publish(est: Estimates, columns: np.ndarray, names: Sequence[str], at_bg: np.ndarray,
            w: float, population_B: np.ndarray, population_T: np.ndarray) -> Published:
    """L6 (plan §1): the published cells are the estimates' ``columns``
    (named ``names``); every one at tract, those with ``at_bg`` also at block
    group. A cell estimated as zero has variance ``w·k`` (k by the area's
    estimated total population, ``population_B``/``_T``); the others keep
    their replicate variance."""
    columns = np.asarray(columns)
    at_bg = np.asarray(at_bg, bool)
    out = {}
    for lv, Y, v, pop in (("B", est.Y_B, est.v_B, population_B),
                          ("T", est.Y_T, est.v_T, population_T)):
        Yc, vc = Y[:, columns].astype(float), v[:, columns].astype(float)
        zv = w * k_value(pop)
        vc = np.where(Yc == 0, zv[:, None], vc)
        if lv == "B":
            Yc[:, ~at_bg] = np.nan
            vc[:, ~at_bg] = np.nan
        out[lv] = (Yc, vc, zv)
    return Published(names=np.asarray(names), Y_B=out["B"][0], v_B=out["B"][1],
                     Y_T=out["T"][0], v_T=out["T"][1], zero_var_B=out["B"][2],
                     zero_var_T=out["T"][2], info={"w": w})


__all__ = [
    "BETA",
    "CAPI_COMPLETION",
    "CAPI_RATE",
    "FPC_MODES",
    "GQ_RESPONSE",
    "GQ_TYPES",
    "K_VALUES",
    "PI",
    "SELF_RESPONSE",
    "WEIGHTING",
    "Controls",
    "Estimates",
    "Frame",
    "Population",
    "Published",
    "Sample",
    "Units",
    "Weights",
    "controls",
    "dirmult",
    "draw_housing_units",
    "draw_population",
    "draw_sample",
    "estimate",
    "fpc_factors",
    "frame_units",
    "gq_probabilities",
    "household_probabilities",
    "k_value",
    "publish",
    "replicate_factors",
    "split_gq",
    "systematic",
    "unit_concentration",
    "weight",
    "zero_count_weight",
]
