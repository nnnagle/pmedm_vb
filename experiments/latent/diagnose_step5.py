"""Diagnose the two classes step 5's regional run (arm C3) failed on
calibration: the zone totals and the households by size.

    python experiments/latent/diagnose_step5.py --root $PMEDM_VB_RUNS/latent/step5 \\
        [--step4e $PMEDM_VB_RUNS/latent/step4e]

Reads the finished C3 units (``<root>/C3/<region>/r<k>/`` with ``done.json``)
and writes ``<root>/diagnose/`` (``summary.txt``, ``totals.csv``,
``totals_pit.csv``, ``hhsize.csv``).

1. **Zone totals.** C3's totals are the parameter draws' totals, drawn from
   the totals module (Gaussian, each zone's mean and variance in the unit's
   ``map.npz``: ``totals_mean``, ``totals_cov``), constant within a draw's
   chain: ``D`` (50) independent values per unit, each stored ``K`` (4)
   times. Per zone:

   * ``exact``: the module's own coverage of the true total, with no Monte
     Carlo: ``|N - m| <= z_q s`` (``z_q`` the normal quantile), and its PIT
     ``Φ((N - m)/s)``;
   * ``expected_draws``: the coverage expected of C3's interval from ``D``
     draws of the module (derived here): ``interval_stats`` takes linear
     quantiles of the ``D K`` stored values, which with ``K`` copies of each
     draw land on order statistics ``x_(lo), x_(hi)`` of the ``D`` draws
     (``lo``, ``hi`` found by applying the same quantiles to the ranks; the
     script stops if they are not integers). The interval covers ``N`` iff
     ``lo <= #{x < N} <= hi - 1``, and ``#{x < N} ~ Binomial(D, u)`` with
     ``u = Φ((N - m)/s)``;
   * ``observed``: C3's coverage from its ``posterior.csv.gz`` (class
     ``total``); and FScut's (``--step4e``) on the same units.

   Also checked: the unit's ``N_draws`` (the draws' rounded totals) are the
   stored states' totals (their mean against ``posterior.csv.gz``'s).
2. **Households by size,** per functional (households of 1, …, 7+ persons,
   persons in households of 7+): coverage at 50% and 90%, the PIT's tails
   (share above 0.9 and below 0.1), the mean signed z and the relative bias
   of the posterior mean; and, at the MAP parameters (the MAP chains'
   ``map_functionals.csv.gz``), the sampler's mean minus stage 2's in stage
   2 sd (signed), to see whether stage 2 leans the same way. The fitted
   class is summarized alongside, as every arm shares its lean.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binom, norm

LEVELS = (0.5, 0.9)


def unit_dirs(root: Path, arm: str) -> list[Path]:
    return sorted(d for d in root.glob(f"{arm}/*/r*") if (d / "done.json").exists())


def order_statistics(D: int, K: int, level: float) -> tuple[int, int]:
    """``(lo, hi)``: the order statistics of ``D`` draws (1-based) that
    ``np.quantile`` gives for the central ``level`` interval of the ``D K``
    values with ``K`` copies of each draw."""
    ranks = np.repeat(np.arange(1, D + 1, dtype=float), K)
    a = (1 - level) / 2
    lo, hi = np.quantile(ranks, [a, 1 - a])
    if lo != round(lo) or hi != round(hi):
        raise SystemExit(f"the {level:.0%} interval of {D} draws x {K} copies does not land "
                         f"on order statistics ({lo}, {hi}); this derivation does not apply")
    return int(lo), int(hi)


def expected_cover(u: np.ndarray, D: int, lo: int, hi: int) -> np.ndarray:
    """P(lo <= Binomial(D, u) <= hi - 1)."""
    return binom.cdf(hi - 1, D, u) - binom.cdf(lo - 1, D, u)


def totals(dirs: list[Path], fscut: dict) -> pd.DataFrame:
    rows = []
    for d in dirs:
        info = json.loads((d / "done.json").read_text())
        mp = np.load(d / "map.npz")
        if "totals_mean" not in mp.files:
            continue                                        # a synthetic unit
        m, s = mp["totals_mean"], np.sqrt(np.clip(np.diag(mp["totals_cov"]), 0, None))
        N, Nd = mp["N_true"].astype(float), mp["N_draws"].astype(float)
        D, K = Nd.shape[0], int(info["draw_chains"]["draws_per_chain"])
        post = pd.read_csv(d / "posterior.csv.gz", dtype={"zone": str})
        tot = post[post["cls"] == "total"].reset_index(drop=True)
        if len(tot) != m.size:
            raise SystemExit(f"{d}: {len(tot)} total rows for {m.size} zones")
        check = float(np.abs(tot["mean"].to_numpy() - Nd.mean(0)).max())
        u = norm.cdf((N - m) / s)
        row = {"region": info["region"], "replicate": info["replicate"],
               "zone": tot["zone"].to_numpy(), "truth": N, "module_mean": m, "module_sd": s,
               "z_exact": (N - m) / s, "pit_exact": u, "pit_c3": tot["pit"].to_numpy(),
               "draws": D, "copies": K, "draws_mean_check": check}
        for lv in LEVELS:
            q = norm.ppf(0.5 + lv / 2)
            lo, hi = order_statistics(D, K, lv)
            tag = int(lv * 100)
            row[f"exact_cover{tag}"] = np.abs(N - m) <= q * s
            row[f"expected_draws_cover{tag}"] = expected_cover(u, D, lo, hi)
            row[f"order_stats{tag}"] = f"{lo},{hi}"
            row[f"c3_cover{tag}"] = tot[f"cover{tag}"].astype(bool).to_numpy()
            fs = fscut.get((info["region"], info["replicate"]))
            row[f"fscut_cover{tag}"] = (fs[f"cover{tag}"].astype(bool).to_numpy()
                                        if fs is not None and len(fs) == m.size
                                        else np.full(m.size, np.nan))
        rows.append(pd.DataFrame(row))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def fscut_totals(step4e: Path | None, arm: str = "FScut") -> dict:
    out = {}
    if step4e is None:
        return out
    for d in unit_dirs(step4e, arm):
        info = json.loads((d / "done.json").read_text())
        post = pd.read_csv(d / "posterior.csv.gz", dtype={"zone": str},
                           usecols=["zone", "cls", "cover50", "cover90"])
        out[(info["region"], info["replicate"])] = \
            post[post["cls"] == "total"].reset_index(drop=True)
    return out


def totals_summary(t: pd.DataFrame) -> pd.DataFrame:
    cols = [f"{k}_cover{lv}" for lv in (90, 50)
            for k in ("exact", "expected_draws", "c3", "fscut")]
    g = t.assign(**{c: t[c].astype(float) for c in cols})
    by = g.groupby("region")[cols].mean()
    by.insert(0, "zones", g.groupby("region").size())
    allrow = g[cols].mean().to_frame().T
    allrow.insert(0, "zones", len(g))
    allrow.index = ["all"]
    return pd.concat([by, allrow])


def by_functional(dirs: list[Path], cls: str) -> pd.DataFrame:
    parts, dm = [], []
    for d in dirs:
        post = pd.read_csv(d / "posterior.csv.gz", dtype={"zone": str})
        parts.append(post[post["cls"] == cls])
        cells = pd.read_csv(d / "map_functionals.csv.gz")
        cells = cells[cells["cls"] == cls]
        sd = np.sqrt(cells["stage2_var"].to_numpy(float))
        dm.append(pd.DataFrame({"functional": cells["functional"].to_numpy(),
                                "dm_sd": np.where(sd > 0, (cells["mean"] - cells["stage2_mean"])
                                                  / np.where(sd > 0, sd, 1), np.nan)}))
    x = pd.concat(parts, ignore_index=True)
    for col in ("cover50", "cover90"):
        x[col] = x[col].astype(bool)
    x["rel_bias"] = np.where(x["truth"] > 0, (x["mean"] - x["truth"]) / x["truth"], np.nan)
    out = x.groupby("functional").agg(
        n=("truth", "size"), truth_median=("truth", "median"),
        cover50=("cover50", "mean"), cover90=("cover90", "mean"),
        pit_above_0_9=("pit", lambda p: float(np.mean(p > 0.9))),
        pit_below_0_1=("pit", lambda p: float(np.mean(p < 0.1))),
        z_mean=("z", "mean"), rel_bias_median=("rel_bias", "median"))
    dmf = pd.concat(dm, ignore_index=True).groupby("functional")["dm_sd"].agg(
        dm_stage2_sd_median="median", dm_stage2_sd_mean="mean")
    out = out.join(dmf)
    total = x.agg({"truth": "size", "cover50": "mean", "cover90": "mean"})
    out.loc["all"] = {"n": total["truth"], "cover50": total["cover50"],
                      "cover90": total["cover90"],
                      "pit_above_0_9": float(np.mean(x["pit"] > 0.9)),
                      "pit_below_0_1": float(np.mean(x["pit"] < 0.1)),
                      "z_mean": float(x["z"].mean()),
                      "rel_bias_median": float(x["rel_bias"].median()),
                      "dm_stage2_sd_median": float(pd.concat(dm)["dm_sd"].median()),
                      "dm_stage2_sd_mean": float(pd.concat(dm)["dm_sd"].mean())}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", required=True, type=Path, help="step 5 regional output root")
    parser.add_argument("--step4e", type=Path, default=None,
                        help="step 4e output root (FScut's totals beside C3's)")
    parser.add_argument("--fscut-arm", default="FScut",
                        help="the arm read under --step4e: FScut (S), or FScut_r (step 5c's "
                             "S-calR, step4e_cut.py --simulation Scal_r)")
    parser.add_argument("--out", type=Path, default=None,
                        help="default <root>/diagnose (with --replicates: <root>/diagnose_r<k>...)")
    parser.add_argument("--replicates", type=int, nargs="+", default=None,
                        help="only these replicates' units (e.g. 0, to match a run on replicate 0)")
    args = parser.parse_args()
    tag = "" if args.replicates is None else "_r" + "_".join(str(k) for k in args.replicates)
    out = args.out or args.root / f"diagnose{tag}"
    out.mkdir(parents=True, exist_ok=True)
    dirs = unit_dirs(args.root, "C3")
    if args.replicates is not None:
        dirs = [d for d in dirs if int(d.name[1:]) in set(args.replicates)]
    if not dirs:
        raise SystemExit(f"no finished C3 units under {args.root / 'C3'}"
                         + ("" if args.replicates is None else f" for replicates {args.replicates}"))
    text = [f"Step 5 diagnostics: {len(dirs)} C3 units"
            + ("" if args.replicates is None else f" (replicates {args.replicates})"), ""]

    t = totals(dirs, fscut_totals(args.step4e, args.fscut_arm))
    with pd.option_context("display.width", 250, "display.max_columns", 40,
                           "display.max_rows", 500):
        if t.empty:
            text.append("1. Zone totals: no unit has the totals module (synthetic units only)")
        else:
            summ = totals_summary(t)
            pit = np.histogram(t["pit_exact"], bins=10, range=(0, 1))[0] / len(t)
            pit_c3 = np.histogram(t["pit_c3"], bins=10, range=(0, 1))[0] / len(t)
            text += [
                "1. Zone totals: coverage of the true totals (exact: the module itself, no Monte "
                "Carlo; expected_draws: expected of C3's interval from its draws of the module; "
                "c3, fscut: observed)",
                f"   draws per unit {sorted(t['draws'].unique())}, copies "
                f"{sorted(t['copies'].unique())}; order statistics of the 90% interval "
                f"{sorted(t['order_stats90'].unique())}, of the 50% "
                f"{sorted(t['order_stats50'].unique())}; check (posterior mean of the totals "
                f"against the draws' mean): max abs {t['draws_mean_check'].max():.3g}",
                summ.round(4).to_string(), "",
                "   PIT of the true totals, deciles: exact (module) "
                + " ".join(f"{v:.3f}" for v in pit),
                "                                    C3 (draws)     "
                + " ".join(f"{v:.3f}" for v in pit_c3),
                f"   z of the true totals under the module: RMS "
                f"{np.sqrt(np.mean(t['z_exact'] ** 2)):.3f}, mean {t['z_exact'].mean():.3f}", ""]
            t.to_csv(out / "totals.csv", index=False)
            summ.to_csv(out / "totals_summary.csv")
            pd.DataFrame({"decile": np.arange(10), "exact": pit, "c3": pit_c3}).to_csv(
                out / "totals_pit.csv", index=False)

        for k, cls in enumerate(("hhsize", "fitted"), start=2):
            tab = by_functional(dirs, cls)
            if cls == "fitted":
                tab = tab.loc[["all"]]
            text += [f"{k}. {cls}{' (pooled; every arm shares its lean)' if cls == 'fitted' else ''}"
                     ": C3's coverage, PIT tails, mean z, median relative bias of the posterior "
                     "mean; dm_stage2_sd: at the MAP parameters, the sampler's mean minus stage "
                     "2's in stage 2 sd (signed)", tab.round(4).to_string(), ""]
            tab.to_csv(out / f"{cls}.csv")
    (out / "summary.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
