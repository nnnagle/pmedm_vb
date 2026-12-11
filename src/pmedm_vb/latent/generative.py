"""The generative pathway's simulator (``PLAN_generative.md`` version 15, §1).
This version: layers L0–L4, the atoms' distributions, the population and
the sample. The estimation and the publication (L5–L6) come later.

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
2. GQ persons split across each tract's ``B_t`` block groups
   (:func:`split_gq`): ``(G_b)_{b∈t} ~ DirMult(G_t, (β/B_t) 1)``.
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

A Dirichlet-multinomial is drawn as independent gammas, normalized, then a
multinomial (:func:`dirmult`; standard). The gammas are drawn on the log
scale, ``log Gamma(a) = log Gamma(a + 1) + log(V)/a`` with ``V`` uniform (an
exact identity), and normalized there: at the small shapes a small
concentration gives, gammas drawn directly fall below the smallest double
and can all be 0. Its moments in closed form are
:func:`~pmedm_vb.latent.components.dirmult_moments`.
"""

from __future__ import annotations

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
    the PUMA's vacancy rate ``s``, ``beta`` the GQ split's concentration."""

    A: np.ndarray
    G_tract: np.ndarray
    bg_tract: np.ndarray
    vacancy: float
    beta: float = BETA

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
        has_bg = np.bincount(self.bg_tract, minlength=self.G_tract.size) > 0
        if (self.G_tract[~has_bg] > 0).any():
            raise ValueError("a tract with GQ persons has no block group")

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
    """``(B,)``: each tract's GQ persons split across its block groups
    (module notes, item 2)."""
    out = np.zeros(frame.B, dtype=np.int64)
    for t in range(frame.G_tract.size):
        members = np.flatnonzero(frame.bg_tract == t)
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


def _sorted(bg: np.ndarray, bg_tract: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return np.lexsort((rng.random(bg.size), bg, np.asarray(bg_tract)[bg]))


def draw_sample(units: Units, bg_tract: np.ndarray, rng: np.random.Generator, *,
                pi: float = PI, self_response: float = SELF_RESPONSE,
                capi_rate: float = CAPI_RATE, capi_completion: float = CAPI_COMPLETION,
                gq_response: float = GQ_RESPONSE) -> Sample:
    """One draw of L4 (module notes)."""
    step, capi_step = round(1.0 / pi), round(1.0 / capi_rate)
    if not (np.isclose(step * pi, 1.0) and np.isclose(capi_step * capi_rate, 1.0)):
        raise ValueError("systematic sampling needs 1/pi and 1/capi_rate to be integers")
    order = _sorted(units.hu_bg, bg_tract, rng)
    hu = order[systematic(order.size, step, rng)]
    order_gq = _sorted(units.gq_bg, bg_tract, rng)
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


__all__ = ["BETA", "CAPI_COMPLETION", "CAPI_RATE", "GQ_RESPONSE", "PI", "SELF_RESPONSE", "Frame", "Population", "Sample", "Units", "dirmult", "draw_housing_units",
           "draw_population", "draw_sample", "frame_units", "gq_probabilities",
           "household_probabilities", "split_gq", "systematic", "unit_concentration"]
