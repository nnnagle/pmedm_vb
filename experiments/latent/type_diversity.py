"""How many distinct household types the PUMA holds, from its PUMS sample, set
beside the model's distributions (``PLAN_generative.md`` version 13). A
reported diagnostic only: no pass or fail, and nothing in the plan depends on
it.

**A type** is a distinct row of the functional matrix (``fs.fun.G``) over the
household atoms: two households that contribute identically to every
functional cannot be told apart by any table fitted.

**From the PUMA's PUMS household records** (``n`` records, weights ``w``;
``N`` = ``Σ w`` households; sampling fraction ``f = n/N``):

* ``S_obs`` distinct types; ``f1``, ``f2`` the types seen once and twice.
* Chao1, ``S_obs + ((n−1)/n) f1²/(2 f2)`` (Chao 1984): a lower bound on the
  richness of the distribution the records are drawn from (with replacement).
* The without-replacement form, ``S_obs + f1² / ((n/(n−1)) 2 f2 + (f/(1−f)) f1)``
  (Chao and Lin 2012, *Biometrics* 68: 912–921; the formula as a secondary
  source gives it, not checked against the paper): a lower bound on the types
  in the finite population of ``N`` households. Both assume equal-probability
  sampling; the PUMS is weighted.
* The inverse Simpson number ``1/Σ p_t²``: unweighted from
  ``Σ n_t(n_t−1)/(n(n−1))`` (unbiased for ``Σ p_t²``: ``E n_t(n_t−1) =
  n(n−1)p_t²``), and weighted, over pairs of distinct records,
  ``(Σ_t W_t² − Σ_r w_r²)/(W² − Σ_r w_r²)`` (derived here; a ratio, not
  unbiased).

**From the model**, on the same types (``P_t`` the household atoms'
probabilities summed over a type):

* The PUMA's ``p`` (``u_b = 0``): inverse Simpson; the expected distinct types
  in ``n`` and in ``N`` independent draws, ``Σ_t 1 − (1 − P_t)^k``.
* Per block group, its ``A_b`` housing units, households a share ``1 − s``:
  the expected distinct household types,
  multinomial ``Σ_t 1 − (1 − π_t)^{A_b}`` with ``π_t = (1 − s)P_t``, and
  Dirichlet-multinomial at concentration ``α_b = c n_A A_b/U_P``, from each
  type's beta-binomial chance of zero,
  ``Γ(α)Γ(A_b + α(1−π_t)) / (Γ(α(1−π_t))Γ(A_b + α))``; at ``u_b = 0`` (no
  clustering: the ceiling) and at ``u_b = m τ_ref z_b`` with G2's ``z``
  (``TAG_SWEEP``) for ``m`` in ``--multiples``; and the same from the PUMS's
  weighted shares (seen types only, so lower).

**Duplicates in a PUMS-sized sample** (plan version 14; reported only): at
each resolution (every functional, then each functional class alone), the
identical pairs among the PUMA's ``n`` PUMS records, ``Σ_t C(n_t, 2)``, beside
the expected identical pairs in a simple random sample of ``n`` households
without replacement from a population of ``N`` with type counts ``N_t``,
``n(n−1)/(N(N−1)) Σ_t N_t(N_t−1)/2`` (exact), for each ``--settings`` truth
(``generative.truth``, replicates ``0..--replicates−1``). Beside them, for
``n`` independent draws, ``C(n, 2) Σ_t P_t²``: with ``P`` spread evenly over
every household atom (the floor any population made of these atoms has), and
with the model's PUMA mix (``u_b = 0``). The PUMS is in truth a weighted
subsample of the interviewed ACS sample; a simple random sample is the
simplification.

Uses ``generative.setup`` (the step 6 driver's setup and the frame).
"""

from __future__ import annotations

import os
from pathlib import Path

import generative as gen
import numpy as np
import pandas as pd
import scipy.sparse as sp
import step6_stage2 as drv
from scipy.special import gammaln

from pmedm_vb.data.cache import OFFLINE_ENV
from pmedm_vb.progress import write_text

Q = [0, 0.1, 0.5, 0.9, 1]


def type_index(G: sp.csr_matrix) -> tuple[np.ndarray, int]:
    """Each row's type (``0..K−1``, in order of first appearance) and ``K``:
    rows equal in every entry share a type."""
    G = G.tocsr()
    G.sort_indices()
    seen: dict = {}
    out = np.empty(G.shape[0], dtype=np.int64)
    for i in range(G.shape[0]):
        a, b = G.indptr[i], G.indptr[i + 1]
        keep = G.data[a:b] != 0
        key = (G.indices[a:b][keep].tobytes(), G.data[a:b][keep].tobytes())
        out[i] = seen.setdefault(key, len(seen))
    return out, len(seen)


def sample_measures(t: np.ndarray, w: np.ndarray, K: int) -> dict:
    """The PUMS measures (module notes) of records with types ``t`` and
    weights ``w``."""
    n, N = t.size, float(w.sum())
    f = n / N
    counts = np.bincount(t, minlength=K)
    f1, f2 = int((counts == 1).sum()), int((counts == 2).sum())
    S = int((counts > 0).sum())
    chao1 = S + (n - 1) / n * f1 ** 2 / (2 * f2) if f2 > 0 else np.nan
    chao_lin = S + f1 ** 2 / (n / (n - 1) * 2 * f2 + f / (1 - f) * f1) if f2 > 0 else np.nan
    simpson = float((counts * (counts - 1)).sum() / (n * (n - 1)))
    W_t = np.bincount(t, weights=w, minlength=K)
    simpson_w = float(((W_t ** 2).sum() - (w ** 2).sum()) / (N ** 2 - (w ** 2).sum()))
    return {"n": n, "N": N, "f": f, "S_obs": S, "f1": f1, "f2": f2, "chao1": chao1,
            "chao_lin": chao_lin,
            "inv_simpson": 1 / simpson if simpson > 0 else np.inf,      # no type seen twice
            "inv_simpson_w": 1 / simpson_w if simpson_w > 0 else np.inf,
            "shares_w": W_t / N}


def expected_distinct(P: np.ndarray, k: np.ndarray) -> np.ndarray:
    """``Σ_t 1 − (1 − P_t)^k`` per column of ``P`` (types × columns), ``k``
    draws per column."""
    return (1.0 - np.exp(np.asarray(k, float)[None, :] * np.log1p(-np.minimum(P, 1 - 1e-16)))
            ).sum(axis=0)


def expected_distinct_dm(P: np.ndarray, k: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """The same under ``DirMult(k, α π)`` per column (module notes)."""
    k = np.asarray(k, float)[None, :]
    a = np.asarray(alpha, float)[None, :]
    rest = np.maximum(a * (1.0 - P), 1e-300)
    log_zero = gammaln(a) + gammaln(k + rest) - gammaln(rest) - gammaln(k + a)
    return (1.0 - np.exp(log_zero)).sum(axis=0)


def q(x) -> list:
    return np.round(np.quantile(np.asarray(x, float), Q), 3).tolist()


def resolutions(G_hh: sp.csr_matrix, fun, with_t: np.ndarray, K: int) -> dict:
    """``{name: (types, K)}``: every functional, then each class alone (but
    the one-column total)."""
    G_hh = G_hh.tocsc()
    out = {"all": (with_t, K)}
    for c in pd.unique(fun.cls):
        cols = np.flatnonzero(fun.cls == c)
        if c != "total":
            out[f"{c} ({cols.size})"] = type_index(G_hh[:, cols].tocsr())
    return out


def resolution(out, G_hh: sp.csr_matrix, fun, res: dict, own: np.ndarray) -> None:
    """What makes the household atoms distinct: types and the PUMA's distinct
    records by functional class, and the functionals taking the most
    distinct values (a reported aid to choosing the types' resolution)."""
    out(f"  the PUMA's records: {int(own.sum())}, distinct types among them "
        f"{np.unique(res['all'][0][own]).size}")
    G_hh = G_hh.tocsc()
    out("  by functional class alone (types statewide; distinct among the PUMA's records):")
    for name, (t, K) in res.items():
        if name != "all":
            out(f"    {name}: {K} types; {np.unique(t[own]).size}")
    n_values, frac = [], []
    for j in range(G_hh.shape[1]):
        v = G_hh.data[G_hh.indptr[j]:G_hh.indptr[j + 1]]
        n_values.append(np.unique(v).size + 1)                  # with 0
        frac.append(bool(np.any(v != np.round(v))))
    n_values = np.array(n_values)
    out(f"  functionals with non-integer values: {int(np.sum(frac))}")
    for j in np.argsort(-n_values)[:15]:
        out(f"    {n_values[j]} distinct values: {fun.names[j]} ({fun.cls[j]})")


def run(out, args) -> None:
    from pmedm_vb.latent.generative import household_probabilities, unit_concentration

    gen.setup(args)
    s, g = drv._S, gen._G
    atoms, frame, hh = g["atoms"], g["frame"], g["hh"]
    Gf = s["fs"].fun.G.tocsr()
    with_t, K = type_index(Gf[hh])
    out(f"types: {K} distinct functional rows among {hh.size} household atoms statewide "
        f"({Gf.shape[1]} functionals)")
    own = np.asarray(atoms.puma).astype(str)[hh] == str(args.puma)
    res = resolutions(Gf[hh], s["fs"].fun, with_t, K)
    resolution(out, Gf[hh], s["fs"].fun, res, own)
    m = sample_measures(with_t[own], np.asarray(atoms.weight, float)[hh][own], K)
    out()
    out(f"--- the PUMA's PUMS household records ({args.puma}) ---")
    out(f"  records n {m['n']}, households N (sum of weights) {m['N']:.0f}, "
        f"sampling fraction {m['f']:.4f}")
    out(f"  distinct types {m['S_obs']}; seen once f1 {m['f1']}, twice f2 {m['f2']}")
    out(f"  Chao1 (with replacement; the generating distribution's richness, a lower bound): "
        f"{m['chao1']:.0f}")
    out(f"  Chao-Lin (without replacement; the PUMA's N households, a lower bound): "
        f"{m['chao_lin']:.0f}")
    out(f"  inverse Simpson: unweighted {m['inv_simpson']:.1f}; weighted {m['inv_simpson_w']:.1f}")

    T = sp.csr_matrix((np.ones(hh.size), (np.arange(hh.size), with_t)), shape=(hh.size, K))
    P0 = household_probabilities(g["log_base_hh"], s["H"], np.zeros((1, s["H"].shape[1])), hh)
    P0t = np.asarray(T.T @ P0)                          # (K, 1)
    out()
    out("--- the model's PUMA distribution (u_b = 0), on the same types ---")
    out(f"  inverse Simpson {1 / float((P0t ** 2).sum()):.1f}; types holding 99% of p "
        f"{int(np.searchsorted(np.cumsum(np.sort(P0t[:, 0])[::-1]), 0.99) + 1)}")
    k = np.array([m["n"], round(m["N"])])
    e = expected_distinct(np.repeat(P0t, 2, axis=1), k)
    out(f"  expected distinct types in n = {m['n']} draws {e[0]:.0f} (the PUMS saw "
        f"{m['S_obs']}); in N = {k[1]} draws {e[1]:.0f}")

    live = np.flatnonzero(frame.A > 0)
    A = frame.A[live].astype(float)
    occ = (1 - frame.vacancy) * A
    z = np.random.default_rng([args.seed, gen.TAG_SWEEP]).standard_normal(
        (frame.B, s["H"].shape[1]))
    out()
    out(f"--- per block group: expected distinct household types (quantiles {Q} over "
        f"{live.size} block groups; households about {q(occ)}) ---")
    out("  rows: the distribution; columns: multinomial, then Dirichlet-multinomial at each c; "
        "each as types and as types per household")

    def row(label, Pt):
        pi = (1 - frame.vacancy) * Pt
        cells = [f"multinomial {q(expected_distinct(pi, A))} "
                 f"per household {q(expected_distinct(pi, A) / occ)}"]
        for c in args.c:
            alpha = unit_concentration(frame, c * s["n_A"]) * A
            d = expected_distinct_dm(pi, A, alpha)
            cells.append(f"c {c:g}: {q(d)} per household {q(d / occ)}")
        out(f"  {label}:")
        for cell in cells:
            out(f"      {cell}")

    row("PUMS weighted shares (seen types only)", np.repeat(m["shares_w"][:, None], live.size, 1))
    row("u_b = 0 (the model's PUMA mix; no clustering)", np.repeat(P0t, live.size, axis=1))
    for mult in args.multiples:
        P = household_probabilities(g["log_base_hh"], s["H"], mult * g["tau_ref"] * z[live], hh)
        row(f"u_b = {mult:g} tau_ref z", np.asarray(T.T @ P))

    duplicates(out, args, res, own, P0[:, 0], m["n"])


def pairs(counts: np.ndarray) -> float:
    counts = np.asarray(counts, float)
    return float((counts * (counts - 1)).sum() / 2)


def duplicates(out, args, res: dict, own: np.ndarray, P0: np.ndarray, n: int) -> None:
    """Identical pairs in a PUMS-sized sample (module notes)."""
    g = gen._G
    hh = g["hh"]
    settings = [tuple(map(float, x.split(":"))) for x in args.settings]
    rows = {name: {"types": K, "PUMS pairs": pairs(np.bincount(t[own], minlength=K))}
            for name, (t, K) in res.items()}
    C2 = n * (n - 1) / 2
    for name, (t, K) in res.items():
        even = np.bincount(t, minlength=K) / t.size
        rows[name]["even floor"] = C2 * float((even ** 2).sum())
        rows[name]["PUMA mix"] = C2 * float((np.bincount(t, weights=P0, minlength=K) ** 2).sum())
    for c, mult in settings:
        col = f"c{c:g}-t{mult:g}"
        vals = {name: [] for name in res}
        for k in range(args.replicates):
            pop = gen.truth(c, mult, k)
            x = np.asarray(pop.households.sum(axis=0)).ravel()[hh]     # per household atom
            N = float(x.sum())
            scale = n * (n - 1) / (N * (N - 1))
            for name, (t, K) in res.items():
                vals[name].append(scale * pairs(np.bincount(t, weights=x, minlength=K)))
        for name in res:
            v = np.array(vals[name])
            rows[name][col] = f"{v.mean():.1f} [{v.min():.1f}, {v.max():.1f}]"
    out()
    out(f"--- identical pairs among n = {n} households (PUMS: observed; the rest: expected; "
        f"settings: mean [min, max] over {args.replicates} truths, a simple random sample "
        "without replacement) ---")
    table = pd.DataFrame(rows).T
    for col in ("PUMS pairs", "even floor", "PUMA mix"):
        table[col] = table[col].astype(float).round(1)
    out(table.to_string())


def main() -> None:
    parser = drv.build_parser()
    for action in parser._actions:          # the step 6 driver's --phase: unused here
        if action.dest == "phase":
            action.required, action.default = False, "final"
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--c", type=float, nargs="+", default=[2.0, 0.25])
    parser.add_argument("--multiples", type=float, nargs="+", default=[1.0, 0.5, 0.25, 0.125])
    parser.add_argument("--settings", nargs="+",
                        default=["2:0.5", "2:0.125", "0.25:0.5", "0.25:0.125"],
                        help="c:m pairs for the duplicates' truths")
    args = parser.parse_args()
    os.environ.setdefault(OFFLINE_ENV, "1")
    lines = []

    def out(text=""):
        print(text, flush=True)
        lines.append(str(text))
        write_text(args.report, "\n".join(lines) + "\n")

    pd.set_option("display.width", 200)
    (args.out / str(args.puma)).mkdir(parents=True, exist_ok=True)
    out(f"PLAN_generative.md version 13: household type diversity (reported only), "
        f"PUMA {args.puma}, seed {args.seed}")
    run(out, args)
    out()
    out("done")


if __name__ == "__main__":
    main()
