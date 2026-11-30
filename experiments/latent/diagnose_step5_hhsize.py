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

Reading (derived here, not a test with a fixed rule): if the prior's large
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
    rows = []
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
        X = s["X"]["A"].tocsc()
        names = np.asarray(rep.pA.cells)
        cols = np.flatnonzero(np.char.startswith(names.astype(str), f"{TABLE}:"))
        Xc = X[:, cols]
        prior = N[:, None] * np.asarray((Xc.T @ p).T)                       # (Z, cells)
        res = solve_conditional_fixed_shares(X, p, N / N.sum(), rep.N_A,
                                             rep.N_A / dirmult_phi(rep.N_A, kappa),
                                             rep.pA.inputs.targets(), rep.sigma_dense,
                                             tol=args.cond_tol, max_iter=args.cond_max_iter)
        rmap = rep.N_A * np.asarray((Xc.T @ res.r.T).T)                    # (Z, cells)
        if not np.allclose(res.shares, mp["shares_realized"], atol=1e-8):
            logger.info("%s r%d: the realized MAP's shares differ from the run's by %.2e", rid,
                        k, float(np.abs(res.shares - mp["shares_realized"]).max()))
        for b in range(rep.Z):
            for j, c in enumerate(cols):
                rows.append({"region": rid, "replicate": k, "zone_index": b,
                             "functional": str(names[c]), "prior": float(prior[b, j]),
                             "map": float(rmap[b, j])})
        logger.info("%s r%d: prior and realized MAP rebuilt", rid, k)
    return pd.DataFrame(rows)


def parse_args(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", required=True, type=Path, help="step 5 regional output root")
    parser.add_argument("--prior", action="store_true", help="level 2 (module notes)")
    parser.add_argument("--prior-replicates", type=int, nargs="+", default=[0])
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
            lv2 = level2(dirs, args)
            sub = cells.merge(lv2, on=["region", "replicate", "zone_index", "functional"],
                              how="inner")
            if len(sub) != len(lv2):
                raise SystemExit(f"level 2: {len(lv2)} rebuilt cells, {len(sub)} matched the "
                                 "posterior's (names or zones differ)")
            tab2 = by_size(sub, order, extra=("prior", "map"))
            text += [f"Level 2 (replicates {args.prior_replicates}: {sub['region'].nunique()} "
                     f"regions, {len(sub)} cells): the prior mean and the realized MAP beside the "
                     "data and the posterior; toward_prior: (post - Y)/(prior - Y), median over "
                     "cells with |prior - Y| > se",
                     tab2.round(4).to_string(), ""]
            tab2.to_csv(out / "by_size_level2.csv")
            sub.to_csv(out / "cells_level2.csv", index=False)
    cells.to_csv(out / "cells.csv", index=False)
    (out / "summary.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
