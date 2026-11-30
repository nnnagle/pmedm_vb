"""Where C3's lean on household size comes from: data, prior or the other
tables (step 5's regional run, arm C3).

    # level 1, the units' files only (minutes):
    python experiments/latent/diagnose_step5_hhsize.py --root $PMEDM_VB_RUNS/latent/step5
    # level 2, with the prior and the realized MAP rebuilt (S's data; a node):
    python experiments/latent/diagnose_step5_hhsize.py --root $PMEDM_VB_RUNS/latent/step5 \\
        --prior --config experiments/embed/stage1_v2.json \\
        --regions experiments/latent/regions_tn.json \\
        --run $PMEDM_VB_RUNS/embed/stage1_v2/d16_g0.5_r0.01 \\
        --step1 $PMEDM_VB_RUNS/latent/step1_sigma --step3 $PMEDM_VB_RUNS/latent/step3 \\
        --step3b $PMEDM_VB_RUNS/latent/step3b --step4 $PMEDM_VB_RUNS/latent/step4 \\
        --step4c $PMEDM_VB_RUNS/latent/step4c --prior-replicates 0 --threads 16

The cells are the fitted table ``household_size`` (occupied units by persons,
1–6 and 7 or more), which by its definition counts the same households as
the ``hhsize:1`` … ``hhsize:7plus`` functionals; ``hhsize:persons_in_7plus``
(no published estimate) is reported from the posterior alone. Writes
``<root>/diagnose_hhsize/`` (``summary.txt``, ``cells.csv``, ``by_size.csv``).

**Level 1** (every finished unit; ``posterior.csv.gz``): per cell the truth,
the published estimate ``Y`` (simulation S's survey estimate) and its se,
C3's posterior mean and sd. Per size category, pooled over zones and units:
sums relative to the truth's (``Y``, posterior); mean standardized gaps
``(Y - truth)/se`` (the survey's error: mean near 0 if unbiased),
``(post - Y)/se`` (how far the posterior moves from the data) and
``(truth - post)/sd`` (the posterior's z).

**Level 2** (``--prior``; units of ``--prior-replicates``, default replicate
0 of every region): S's data rebuilt as step 4e does
(:func:`step4d_free_shares.setup`, :class:`step4c_joint.Replicate`), the
probabilities ``p`` at the unit's saved ``Û`` (``map.npz``), and per cell:

* ``prior``: the prior mean of ``C`` given the totals, ``N_b Σ_i p_bi x_ij``
  (``N_b`` the rounded totals the sampler used);
* ``map``: the realized MAP with those totals fixed
  (:func:`~pmedm_vb.latent.free_shares.solve_conditional_fixed_shares`, as
  the run computed it), ``N_A Σ_i r_bi x_ij``;
* ``toward_prior`` (derived here): ``(post - Y)/(prior - Y)``, the share of
  the way from the data to the prior at which the posterior sits (0: at
  ``Y``; 1: at the prior; outside ``[0, 1]``: beyond either), its median
  over the cells where ``|prior - Y| > se``.

* ``prior0``: the same at ``U = 0`` (the reference: the support, the
  distance weights and the fixed ``θ' h(z)``, before any table), so that
  ``prior0`` against ``prior`` shows what the tables did to ``p`` through
  ``U``.

**Level 2, the tilt family** (statewide atoms, households only, base weights
``q``; once per run):

* *kernel mixing:* for each kernel column ``k`` of the deviation basis ``g``
  (``kern30``; the group-quarters indicators skipped), the household-size
  mix of the atoms under its bump, weighted ``q_i F_ik``. ``F_ik`` is the
  raw kernel value, recovered from the standardized column as
  ``G_ik - min_i G_ik`` (exact up to the column's smallest kernel value,
  which is near 0, and a positive factor that cancels); then the range of
  each size's share across the centres against its overall share. A narrow
  range means no tilt of ``U`` moves that size without moving everything
  near it.
* *span:* the ``q``-weighted R² of each size's indicator on ``[1, g(z)]``,
  on ``[1, h(z)]`` and on ``[1, h(z), g(z)]`` (least squares): how much of
  household size the tilt family can express at all.

**Level 2, random tilts** (``--random-draws`` per unit and kind, default
50; no data): the prior's expected household-size mix under tilts ``U``
drawn at random, against ``U = 0`` and against ``Û``: ``tau``, ``U ~ N(0,
τ² I)`` with the unit's ``τ``; ``signflip``, ``Û`` with an independent
random sign on every element (the fitted magnitudes, random directions).
Derived here: under ``p_i ∝ base_i exp(u'g_i)`` with ``u ~ N(0, τ² I)``,
``E exp(u'g_i) = exp(τ²‖g_i‖²/2)``, so atoms with a small ``‖g_i‖`` (in the
standardized basis) lose mass to the others under tilts of any direction.
Whether those are the atoms far from every kernel centre depends on the
basis: such atoms share one ``g_i`` (``-mean_k/scale_k`` in every kernel
column), whose norm can be smaller or larger than a typical atom's (a toy
check gave larger). So the test, not the argument, decides: if random tilts
alone take mass from large households as ``Û`` does, the geometry explains
the lean; if not, the fitted directions (the tables) do.

**Level 2, geometry** (statewide households, weights ``q``): by household
size, the mean ``‖g_i‖``, the mean of the atom's largest kernel value (each
kernel column scaled to a maximum of 1) and the share of atoms whose largest
kernel value is below 0.1 (far from every centre).

Reading (derived here, not a test with a fixed rule): if ``prior0`` is
already short on large sizes, the deficit comes from the base (support,
leave-zone-out, ``θ``, ``h``, ``z``) and ``U`` does not repair it; if
``prior0`` is near the truth and ``prior`` is short, the tables made it
worse through ``U``. Then, if the prior's large
sizes are below the truth and the posterior sits between ``Y`` and the
prior, the lean is the prior's pull; if the prior is near the truth while
the posterior (and the MAP) sit below ``Y``, the other tables pull.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TABLE = "household_size"


def unit_dirs(root: Path) -> list[Path]:
    return sorted(d for d in root.glob("C3/*/r*") if (d / "done.json").exists())


def size_order(names) -> list[str]:
    return list(pd.unique(pd.Series(list(names))))


def read_unit(d: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    info = json.loads((d / "done.json").read_text())
    post = pd.read_csv(d / "posterior.csv.gz", dtype={"zone": str})
    cells = post[(post["cls"] == "fitted")
                 & post["functional"].str.startswith(f"{TABLE}:")].copy()
    if cells.empty:
        raise SystemExit(f"{d}: no fitted {TABLE} cells in posterior.csv.gz")
    hh = post[post["functional"] == "hhsize:persons_in_7plus"].copy()
    zones = list(pd.unique(post["zone"]))
    for x in (cells, hh):
        x["zone_index"] = x["zone"].map({z: i for i, z in enumerate(zones)})
        x["region"], x["replicate"] = info["region"], info["replicate"]
    return info, cells, hh


def by_size(cells: pd.DataFrame, order: list[str], extra: tuple[str, ...] = ()) -> pd.DataFrame:
    c = cells.copy()
    c["se"] = c["se"].where(c["se"] > 0)                  # no gap where the se is 0
    c["sd"] = c["sd"].where(c["sd"] > 0)
    c["gap_Y_truth_se"] = (c["published"] - c["truth"]) / c["se"]
    c["gap_post_Y_se"] = (c["mean"] - c["published"]) / c["se"]
    c["z_post"] = (c["truth"] - c["mean"]) / c["sd"]
    agg = {"n": ("truth", "size"), "truth": ("truth", "sum"), "Y": ("published", "sum"),
           "post": ("mean", "sum"), "gap_Y_truth_se": ("gap_Y_truth_se", "mean"),
           "gap_post_Y_se": ("gap_post_Y_se", "mean"), "z_post": ("z_post", "mean"),
           "cover90": ("cover90", "mean")}
    for col in extra:
        c[f"gap_{col}_Y_se"] = (c[col] - c["published"]) / c["se"]
        agg[col] = (col, "sum")
        agg[f"gap_{col}_Y_se"] = (f"gap_{col}_Y_se", "mean")
    out = c.groupby("functional").agg(**agg).reindex(order)
    for col in ("Y", "post", *extra):
        out[f"{col}_over_truth"] = out[col] / out["truth"]
    if "prior" in extra:
        far = c[np.abs(c["prior"] - c["published"]) > c["se"]]
        out["toward_prior_median"] = (
            ((far["mean"] - far["published"]) / (far["prior"] - far["published"]))
            .groupby(far["functional"]).median().reindex(order))
        out["cells_prior_far"] = far.groupby("functional").size().reindex(order)
    keep = ["n", "Y_over_truth", "post_over_truth"] + [f"{c}_over_truth" for c in extra] + \
        ["gap_Y_truth_se", "gap_post_Y_se"] + [f"gap_{c}_Y_se" for c in extra] + \
        ["z_post", "cover90"] + (["toward_prior_median", "cells_prior_far"]
                                 if "prior" in extra else [])
    return out[keep]


def level2(dirs: list[Path], args) -> pd.DataFrame:
    """Prior and realized-MAP counts of the household_size cells for the
    units of ``--prior-replicates`` (module notes)."""
    import step4c_joint as s4c
    import step4d_free_shares as s4d
    from pmedm_vb.latent.free_shares import free_share_engine, solve_conditional_fixed_shares
    from pmedm_vb.latent.overdispersed import dirmult_phi
    from pmedm_vb.latent.region_reference import zone_log_bases
    from pmedm_vb.progress import logger

    wanted = [d for d in dirs if int(d.name[1:]) in set(args.prior_replicates)]
    regions = sorted({d.parent.name for d in wanted})
    args.region, args.out = regions, args.root / "diagnose_hhsize" / "setup"
    _regions, _chosen, choice = s4d.setup(args, {"diagnostic": "step 5 hhsize, level 2"})
    s = s4c._SHARED
    rows, norm_rows = [], []
    for d in wanted:
        info = json.loads((d / "done.json").read_text())
        rid, k = info["region"], int(info["replicate"])
        pick = choice[f"S/{rid}"]
        rep = s4c.Replicate("S", rid, k)
        kappa = pick["c"] * rep.n_A
        if not np.isclose(kappa, info["kappa"]):
            raise SystemExit(f"{d}: kappa {kappa} differs from the run's {info['kappa']}")
        mp = np.load(d / "map.npz")
        N = mp["totals_int"].astype(float)
        engine = free_share_engine(rep.area, s["H"], rep.ref["theta"], s["G"],
                                   zone_log_bases(rep.ref["logb"], rep.ref["zone"], rep.Z,
                                                  s4c.MODE),
                                   s["pairs"], rep.N_A, kappa)
        p = engine.probabilities(rep.theta0, mp["U"])                       # (M, Z)
        p0 = engine.probabilities(rep.theta0, np.zeros_like(mp["U"]))      # U = 0
        X = s["X"]["A"].tocsc()
        names = np.asarray(rep.pA.cells)
        cols = np.flatnonzero(np.char.startswith(names.astype(str), f"{TABLE}:"))
        Xc = X[:, cols]
        prior = N[:, None] * np.asarray((Xc.T @ p).T)                       # (Z, cells)
        prior0 = N[:, None] * np.asarray((Xc.T @ p0).T)
        res = solve_conditional_fixed_shares(X, p, N / N.sum(), rep.N_A,
                                             rep.N_A / dirmult_phi(rep.N_A, kappa),
                                             rep.pA.inputs.targets(), rep.sigma_dense,
                                             tol=args.cond_tol, max_iter=args.cond_max_iter)
        rmap = rep.N_A * np.asarray((Xc.T @ res.r.T).T)                    # (Z, cells)
        if not np.allclose(res.shares, mp["shares_realized"], atol=1e-8):
            logger.info("%s r%d: the realized MAP's shares differ from the run's by %.2e", rid,
                        k, float(np.abs(res.shares - mp["shares_realized"]).max()))
        rand = {}
        Uh = np.asarray(mp["U"], float)
        rrng = np.random.default_rng([args.random_seed, s4c.SIM_INDEX["S"], rep.index, k])
        for kind in ("tau", "signflip"):
            acc = np.zeros_like(prior0)
            norms = []
            for _ in range(args.random_draws):
                if kind == "tau":
                    Ur = float(info["tau"]) * rrng.standard_normal(Uh.shape)
                else:
                    Ur = Uh * rrng.choice([-1.0, 1.0], size=Uh.shape)
                norms.append(float(np.sqrt((Ur ** 2).sum(axis=1)).mean()))
                pr = engine.probabilities(rep.theta0, Ur)
                acc += N[:, None] * np.asarray((Xc.T @ pr).T)
            rand[kind] = acc / args.random_draws
            norm_rows.append({"region": rid, "replicate": k, "kind": kind,
                              "mean_row_norm": float(np.mean(norms)),
                              "u_hat_mean_row_norm":
                                  float(np.sqrt((Uh ** 2).sum(axis=1)).mean())})
        for b in range(rep.Z):
            for j, c in enumerate(cols):
                rows.append({"region": rid, "replicate": k, "zone_index": b,
                             "functional": str(names[c]), "prior0": float(prior0[b, j]),
                             "prior": float(prior[b, j]),
                             "rand_tau": float(rand["tau"][b, j]),
                             "rand_signflip": float(rand["signflip"][b, j]),
                             "map": float(rmap[b, j])})
        logger.info("%s r%d: prior, random tilts and realized MAP rebuilt", rid, k)
    return pd.DataFrame(rows), tilt_family(s, names, cols), pd.DataFrame(norm_rows)


def tilt_family(s: dict, names: np.ndarray, cols: np.ndarray) -> dict:
    """Kernel mixing and span of the household-size indicators (module
    notes), over the statewide households with base weights ``q``."""
    X = s["X"]["A"].tocsc()[:, cols]
    Ind = np.asarray(X.todense(), dtype=float)                          # (M, sizes)
    hh = Ind.sum(axis=1) > 0
    if not np.all(Ind[hh].sum(axis=1) == 1):
        raise SystemExit("household_size: a household is not in exactly one size category")
    w = np.asarray(s["data"].weight, float)[hh]
    q = w / w.sum()
    Ind = Ind[hh]
    labels = [str(n).split(":", 1)[1] for n in names[cols]]
    G = np.asarray(s["G"], float)[hh]
    H = np.asarray(s["H"], float)[hh]
    kern = [j for j in range(G.shape[1]) if np.unique(G[:, j]).size > 2]
    F = G[:, kern] - G[:, kern].min(axis=0, keepdims=True)              # raw kernel, up to scale
    mass = q @ F                                                         # (centres,)
    mix = (F * q[:, None]).T @ Ind / mass[:, None]                        # (centres, sizes)
    overall = q @ Ind
    ess = (q @ F) ** 2 / ((q ** 2) @ (F ** 2))                           # Kish n per centre
    mixing = pd.DataFrame({"size": labels, "overall": overall,
                           "centre_min": mix.min(0), "centre_q25": np.quantile(mix, 0.25, 0),
                           "centre_median": np.median(mix, 0),
                           "centre_q75": np.quantile(mix, 0.75, 0), "centre_max": mix.max(0)})
    mixing["max_over_min"] = mixing["centre_max"] / mixing["centre_min"]
    centres = pd.DataFrame(mix, columns=labels)
    centres.insert(0, "centre_mass", mass / mass.sum())
    centres.insert(1, "kish_n", ess)

    sw = np.sqrt(q)[:, None]

    def r2(B):
        A = np.column_stack([np.ones(len(q)), B]) * sw
        out = []
        for j in range(Ind.shape[1]):
            y = Ind[:, j]
            coef, *_ = np.linalg.lstsq(A, y * sw[:, 0], rcond=None)
            resid = y - (A @ coef) / sw[:, 0]
            sst = float(q @ (y - q @ y) ** 2)
            out.append(1.0 - float(q @ resid ** 2) / sst if sst > 0 else np.nan)
        return out

    Fn = F / F.max(axis=0, keepdims=True)                               # each kernel's max 1
    fmax = Fn.max(axis=1)
    gnorm = np.sqrt((G ** 2).sum(axis=1))
    size_of = Ind.argmax(axis=1)

    def by_size_mean(v):
        return [float(np.average(v[size_of == j], weights=q[size_of == j]))
                if np.any(size_of == j) else np.nan for j in range(len(labels))]

    geometry = pd.DataFrame({"size": labels, "mean_norm_g": by_size_mean(gnorm),
                             "mean_max_kernel": by_size_mean(fmax),
                             "share_max_kernel_below_0_1": by_size_mean(fmax < 0.1)})
    span = pd.DataFrame({"size": labels, "share": overall, "r2_g": r2(G), "r2_h": r2(H),
                         "r2_h_and_g": r2(np.column_stack([H, G]))})
    return {"mixing": mixing, "centres": centres, "span": span, "geometry": geometry,
            "info": {"households": int(hh.sum()), "kernel_columns": len(kern),
                     "g_columns": int(G.shape[1]), "h_columns": int(H.shape[1])}}


def parse_args(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", required=True, type=Path, help="step 5 regional output root")
    parser.add_argument("--prior", action="store_true", help="level 2 (module notes)")
    parser.add_argument("--prior-replicates", type=int, nargs="+", default=[0])
    parser.add_argument("--random-draws", type=int, default=50,
                        help="random tilts per unit and kind (level 2)")
    parser.add_argument("--random-seed", type=int, default=5007)
    if "--prior" in argv:
        import step4d_free_shares as s4d

        s4d.common_arguments(parser)
        for action in parser._actions:
            if action.dest == "out":
                action.required = False
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    out = args.root / "diagnose_hhsize"
    out.mkdir(parents=True, exist_ok=True)
    dirs = unit_dirs(args.root)
    if not dirs:
        raise SystemExit(f"no finished C3 units under {args.root / 'C3'}")
    parts, hh = [], []
    for d in dirs:
        _info, c, h = read_unit(d)
        parts.append(c)
        hh.append(h)
    cells, hh = pd.concat(parts, ignore_index=True), pd.concat(hh, ignore_index=True)
    order = size_order(cells["functional"])
    text = [f"Step 5, households by size: {len(dirs)} C3 units; cells of the fitted table "
            f"{TABLE} ({', '.join(order)})", ""]
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        tab1 = by_size(cells, order)
        text += ["Level 1 (every unit): sums over zones and units relative to the truth's; mean "
                 "standardized gaps (Y - truth)/se, (post - Y)/se; posterior z (truth - post)/sd",
                 tab1.round(4).to_string(),
                 (f"   persons in households of 7 or more (no published estimate): posterior "
                  f"sum over truth {hh['mean'].sum() / hh['truth'].sum():.4f}, mean z "
                  f"{((hh['truth'] - hh['mean']) / hh['sd']).mean():.3f}, 90% coverage "
                  f"{hh['cover90'].astype(bool).mean():.3f}" if len(hh) else
                  "   persons in households of 7 or more: not among the functionals"), ""]
        tab1.to_csv(out / "by_size.csv")
        if args.prior:
            lv2, fam, norms = level2(dirs, args)
            sub = cells.merge(lv2, on=["region", "replicate", "zone_index", "functional"],
                              how="inner")
            if len(sub) != len(lv2):
                raise SystemExit(f"level 2: {len(lv2)} rebuilt cells, {len(sub)} matched the "
                                 "posterior's (names or zones differ)")
            tab2 = by_size(sub, order, extra=("prior0", "prior", "map"))
            g = sub.groupby("functional")[["prior0", "prior", "rand_tau", "rand_signflip"]].sum()
            rnd = pd.DataFrame({"fitted_U_over_U0": g["prior"] / g["prior0"],
                                "random_tau_over_U0": g["rand_tau"] / g["prior0"],
                                "random_signflip_over_U0": g["rand_signflip"] / g["prior0"]}
                               ).reindex(order)
            nrm = norms.groupby("kind")[["mean_row_norm", "u_hat_mean_row_norm"]].mean()
            text += [f"Level 2 (replicates {args.prior_replicates}: {sub['region'].nunique()} "
                     f"regions, {len(sub)} cells): the prior mean and the realized MAP beside the "
                     "data and the posterior; toward_prior: (post - Y)/(prior - Y), median over "
                     "cells with |prior - Y| > se",
                     tab2.round(4).to_string(), "",
                     f"Tilt family (statewide households: {fam['info']['households']}; g: "
                     f"{fam['info']['g_columns']} columns, {fam['info']['kernel_columns']} "
                     f"kernels; h: {fam['info']['h_columns']} columns)",
                     "   kernel mixing: each size's share among the atoms under each kernel "
                     "bump (weights q F), across the centres, beside its overall share",
                     fam["mixing"].round(4).to_string(index=False), "",
                     "   span: q-weighted R^2 of each size's indicator on [1, g], [1, h], "
                     "[1, h, g]",
                     fam["span"].round(4).to_string(index=False), "",
                     "   geometry: by size, mean ||g_i||, mean largest kernel value (each "
                     "kernel scaled to max 1), share of atoms with largest kernel value < 0.1",
                     fam["geometry"].round(4).to_string(index=False), "",
                     f"Random tilts ({args.random_draws} draws per unit and kind, no data): "
                     "the prior's household-size sums relative to U = 0, for the fitted U-hat "
                     "and for random U (tau: N(0, tau^2 I); signflip: U-hat with random signs)",
                     rnd.round(4).to_string(), "",
                     "   size of the tilts (mean over zones of ||u_b||, averaged over units):",
                     nrm.round(4).to_string(), ""]
            rnd.to_csv(out / "random_tilts.csv")
            fam["geometry"].to_csv(out / "geometry.csv", index=False)
            tab2.to_csv(out / "by_size_level2.csv")
            fam["mixing"].to_csv(out / "kernel_mixing.csv", index=False)
            fam["centres"].to_csv(out / "kernel_centres.csv", index=False)
            fam["span"].to_csv(out / "span.csv", index=False)
            sub.to_csv(out / "cells_level2.csv", index=False)
    cells.to_csv(out / "cells.csv", index=False)
    (out / "summary.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
