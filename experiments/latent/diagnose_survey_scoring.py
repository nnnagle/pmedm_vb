"""Scored against the survey or against the truth? Step 5c §9's diagnostic
(files only).

    python experiments/latent/diagnose_survey_scoring.py \\
        --root $PMEDM_VB_RUNS/latent/step5c_fscut \\
        --arms FScut_r FScut_r_s0.5 FScut_r_s1 \\
        --compare-fscut $PMEDM_VB_RUNS/latent/step4e

The paper on the Bayesian PMEDM found the replicate correlations improve the
held-out tables when scored against the *published* estimates (coverage
0.85 at α = 0.01 against 0.72 at α = 1), and raised the possibility that
the gain reflects "which households happened to be sampled, which the
held-out estimates share". Step 5c's stage 2 runs scored against the
*truth* show no gain on the held-out tables from the correlations. This
scores the same posteriors both ways.

For every stage 2 unit of each arm (``<root>/<arm>/<region>/r<k>/``, the
unit files of ``step4e_cut.py``), and of S's ``FScut`` on the same (region,
replicate) units if ``--compare-fscut`` is given, per class (fitted, B1, B2):

* **against the truth:** 90% coverage (``posterior.csv.gz``'s ``cover90``);
* **against the survey's own estimate** ``y`` of the cell (``map.npz``'s
  ``Y``, every cell; its variance ``var``): 90% coverage of ``y`` by the
  posterior's interval ``[q05, q95]``, and ``|z|90``, the 90th percentile of
  ``|y - mean| / se``, ``se = √var`` (the paper's measures, in the survey's
  standard errors);
* the survey's own error against the truth, ``|y - truth| / se``'s 90th
  percentile (about 1.645 if the variances are right).

The posterior file's rows per zone are its functionals in order; the
fitted, B1 and B2 classes' rows match ``Y``'s columns in that order (fitted
first, then B1, then B2), as :func:`step4d_free_shares.write_posterior`
pairs them; checked here by the counts. Writes ``<out>/summary.txt`` and
``<out>/by_unit.csv`` (default ``<root>/diagnose_survey_scoring``).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ("fitted", "B1", "B2")


def unit_dirs(root: Path, arm: str) -> list[Path]:
    return sorted(d for d in (root / arm).glob("*/r*") if (d / "done.json").exists())


def score_unit(d: Path) -> list[dict]:
    post = pd.read_csv(d / "posterior.csv.gz", dtype={"zone": str},
                       usecols=["zone", "cls", "truth", "mean", "q05", "q95", "cover90"])
    mp = np.load(d / "map.npz")
    Y, var = np.asarray(mp["Y"], float), np.asarray(mp["var"], float)
    zones = list(dict.fromkeys(post["zone"]))
    if len(zones) != Y.shape[0]:
        raise SystemExit(f"{d}: {len(zones)} zones in the posterior, {Y.shape[0]} in Y")
    first = post[post["zone"] == zones[0]]
    sizes = [int((first["cls"] == c).sum()) for c in CLASSES]
    if sum(sizes) != Y.shape[1]:
        raise SystemExit(f"{d}: fitted + B1 + B2 = {sum(sizes)} functionals, Y has "
                         f"{Y.shape[1]} cells")
    cuts = np.cumsum([0, *sizes])
    rows = []
    for j, cls in enumerate(CLASSES):
        parts = []
        for b, zone in enumerate(zones):
            p = post[(post["zone"] == zone) & (post["cls"] == cls)]
            if len(p) != sizes[j]:
                raise SystemExit(f"{d}: zone {zone} has {len(p)} {cls} rows, not {sizes[j]}")
            y = Y[b, cuts[j]:cuts[j + 1]]
            se = np.sqrt(np.clip(var[b, cuts[j]:cuts[j + 1]], 0, None))
            parts.append(pd.DataFrame({
                "y": y, "se": se, "truth": p["truth"].to_numpy(), "mean": p["mean"].to_numpy(),
                "q05": p["q05"].to_numpy(), "q95": p["q95"].to_numpy(),
                "cover90_truth": p["cover90"].astype(bool).to_numpy()}))
        x = pd.concat(parts, ignore_index=True)
        ok = x["se"] > 0
        rows.append({"cls": cls, "n": len(x),
                     "cover90_truth": float(x["cover90_truth"].mean()),
                     "cover90_survey": float(((x["y"] >= x["q05"]) & (x["y"] <= x["q95"])).mean()),
                     "absz90_survey": float(np.quantile(
                         np.abs(x["y"] - x["mean"])[ok] / x["se"][ok], 0.9)),
                     "survey_error_absz90": float(np.quantile(
                         np.abs(x["y"] - x["truth"])[ok] / x["se"][ok], 0.9))})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", required=True, type=Path, help="root of the arms' units")
    parser.add_argument("--arms", nargs="+", required=True, help="arms under --root")
    parser.add_argument("--compare-fscut", type=Path, default=None,
                        help="step 4e root: S's FScut on the same (region, replicate) units")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    groups = {arm: unit_dirs(args.root, arm) for arm in args.arms}
    if not any(groups.values()):
        raise SystemExit(f"no finished units of {args.arms} under {args.root}")
    keys = {(d.parent.name, d.name) for dirs in groups.values() for d in dirs}
    if args.compare_fscut is not None:
        groups["FScut (S)"] = [d for d in unit_dirs(args.compare_fscut, "FScut")
                               if (d.parent.name, d.name) in keys]
    rows = []
    for arm, dirs in groups.items():
        for d in dirs:
            for r in score_unit(d):
                rows.append({"arm": arm, "region": d.parent.name, "replicate": d.name, **r})
    by_unit = pd.DataFrame(rows)
    w = by_unit.assign(cov_t=by_unit["cover90_truth"] * by_unit["n"],
                       cov_s=by_unit["cover90_survey"] * by_unit["n"])
    g = w.groupby(["arm", "cls"], sort=False)
    pooled = pd.DataFrame({
        "units": g.size(), "n": g["n"].sum(),
        "cover90_truth": g["cov_t"].sum() / g["n"].sum(),
        "cover90_survey": g["cov_s"].sum() / g["n"].sum(),
        "absz90_survey_median_unit": g["absz90_survey"].median(),
        "survey_error_absz90_median_unit": g["survey_error_absz90"].median()})
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        text = [("Stage 2's posteriors scored against the truth and against the survey's own "
                 "estimates (step 5c section 9)"), "",
                ("cover90_truth: the truth in the 90% interval; cover90_survey: the survey "
                 "estimate y in it; absz90_survey: 90th percentile of |y - mean| / se (median "
                 "over units); survey_error_absz90: the same for |y - truth| / se "
                 "(about 1.645 if the variances are right)"), "",
                pooled.round(3).to_string()]
    out = args.out or args.root / "diagnose_survey_scoring"
    out.mkdir(parents=True, exist_ok=True)
    by_unit.to_csv(out / "by_unit.csv", index=False)
    (out / "summary.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
