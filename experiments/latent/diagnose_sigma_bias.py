"""Does the household-size lean come from simulation S's estimated covariance?
Step 4c's simulations S and G side by side (files only).

    python experiments/latent/diagnose_sigma_bias.py --step4c $PMEDM_VB_RUNS/latent/step4c

Simulation S draws its survey as a Bernoulli sample of the true population and
estimates each replicate's covariance from that same sample
(``Σ̂_b = (1-π)/π² X' diag(n) X``, :func:`~pmedm_vb.latent.calibration.draw_bernoulli`),
so a cell's variance estimate rises with its estimate; simulation G draws
``Y`` from a Gaussian with a covariance fixed in advance
(:func:`~pmedm_vb.latent.calibration.draw_gaussian`), the same truths.
Hypothesis (derived here): with ``Σ̂`` correlated with ``Y``, cells drawn high
are down-weighted and cells drawn low trusted, pulling the posterior below
the truth, most for small cells (large households). If so, S leans and G
does not.

Reads step 4c's ``posterior.csv.gz`` (stage 2's posterior) for every arm at
its chosen pair (:func:`collect_step4c.unit_dirs`: S and G, and P0 and Scal
if present) and reports, per arm:

1. the fitted table ``household_size``'s cells by size (the same households
   as step 5's ``hhsize`` functionals): median relative bias of the posterior
   mean, mean z, 90% coverage, the PIT's tails;
2. every fitted cell, by its true count (bins): mean z and the PIT's tails;
3. the fitted class pooled.

Writes ``<out>/summary.txt`` (default ``<step4c>/diagnose_sigma_bias``).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from collect_step4c import unit_dirs

TABLE = "household_size"
BINS = (0, 300, 1000, 3000, np.inf)


def read_fitted(dirs: list[Path]) -> pd.DataFrame:
    parts = []
    for d in dirs:
        f = d / "posterior.csv.gz"
        if not f.exists():
            continue
        x = pd.read_csv(f, dtype={"zone": str},
                        usecols=["zone", "cls", "functional", "truth", "mean", "z", "pit",
                                 "cover90"])
        parts.append(x[x["cls"] == "fitted"])
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def tails(x: pd.DataFrame) -> dict:
    return {"n": len(x), "z_mean": float(x["z"].mean()),
            "cover90": float(x["cover90"].astype(bool).mean()),
            "pit_above_0_9": float((x["pit"] > 0.9).mean()),
            "pit_below_0_1": float((x["pit"] < 0.1).mean())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--step4c", required=True, type=Path, help="step 4c output root")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    choice = json.loads((args.step4c / "choice.json").read_text())
    groups = {k: v for k, v in unit_dirs(args.step4c, choice).items()
              if "(final only)" not in k}
    sizes, bins, pooled = [], [], []
    for arm, dirs in groups.items():
        x = read_fitted(dirs)
        if x.empty:
            continue
        hh = x[x["functional"].str.startswith(f"{TABLE}:")].copy()
        hh["rel_bias"] = np.where(hh["truth"] > 0, (hh["mean"] - hh["truth"]) / hh["truth"],
                                  np.nan)
        order = list(dict.fromkeys(hh["functional"]))
        for f in order:
            g = hh[hh["functional"] == f]
            sizes.append({"arm": arm, "size": f.split(":", 1)[1],
                          "rel_bias_median": float(g["rel_bias"].median()), **tails(g)})
        x["bin"] = pd.cut(x["truth"], BINS, right=False)
        for b, g in x.groupby("bin", observed=True):
            bins.append({"arm": arm, "true_count": str(b), **tails(g)})
        pooled.append({"arm": arm, "units": len(dirs), **tails(x)})
    sizes, bins, pooled = pd.DataFrame(sizes), pd.DataFrame(bins), pd.DataFrame(pooled)
    with pd.option_context("display.width", 200, "display.max_columns", 20,
                           "display.max_rows", 200):
        text = ["Simulations S (estimated covariance) and G (fixed covariance): stage 2's "
                "posterior in step 4c, fitted cells", "",
                f"1. {TABLE} cells by size: median relative bias of the posterior mean, mean z "
                "(truth - mean)/sd, 90% coverage, PIT tails",
                sizes.round(4).to_string(index=False), "",
                "2. every fitted cell, by its true count",
                bins.round(4).to_string(index=False), "",
                "3. the fitted class pooled", pooled.round(4).to_string(index=False)]
    out = args.out or args.step4c / "diagnose_sigma_bias"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.txt").write_text("\n".join(text) + "\n")
    sizes.to_csv(out / "household_size.csv", index=False)
    bins.to_csv(out / "fitted_by_count.csv", index=False)
    print("\n".join(text))


if __name__ == "__main__":
    main()
