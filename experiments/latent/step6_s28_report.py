"""§28's standard (``PLAN_latent_step6.md`` version 27, §28 item 0): SBG-M's
final units read against it, cells binned by their expected count under the
truth's model.

    python experiments/latent/step6_s28_report.py <step6_stage2.py's arguments> \\
        --phase final --sources sbgm --settings 2:2 0.25:2 \\
        --report-arms realized oracle oracle-block --report $HOME/s6_s28.txt

The driver's setup runs once (for the records' model terms); the units are
read from ``--out``'s ``final`` folder, ``--replicates`` per setting
(``c:τ multiple``), each arm of ``--report-arms`` at the true pair. Nothing
is written beside them.

**Expected count** of a functional in an area: ``N_b E_{p_b(U_true)}[g]``
over its block groups (``map.npz``'s ``U_true``), fixed before the Dirichlet
draw and the survey, so the grouping does not select on the outcome
(§27 item 5). ``e = (posterior mean − truth) / posterior sd``; cells with sd
0 are left out and counted.

**Per setting, arm, level and class** (cells: every class but ``total``;
totals: ``total``): per bin, the cells, mean ``e²``, mean ``e``, 50% and 90%
coverage and the share ``|e| > 3``; for bins from an expected count of 3,
§0's items 1–3 (``ok``/``FAIL`` per item). A verdict per setting and arm:
the cells meet §0 if every such bin passes at both levels (the totals'
verdict beside it). With ``oracle`` and ``oracle-block`` both present, §1's
reading's two facts per setting.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import step6_stage2 as drv

from pmedm_vb.data.cache import OFFLINE_ENV
from pmedm_vb.progress import write_text

EDGES = [-np.inf, 1, 3, 10, 30, 100, 300, 1000, np.inf]
RULED_FROM = 3.0                     # §0 item 4: bins below are reported only
COLS = ["level", "area", "functional", "cls", "truth", "mean", "sd", "cover50", "cover90"]


def expected_counts(U_kept: np.ndarray) -> dict:
    """``N_b E_{p_b(U)}[g]`` per block group and per tract (``U_kept``: the
    kept block groups' ``U``; the others have no units)."""
    s = drv._S
    base, Gd, Grec, N, keep = (s["base_records"], s["G_dev_records"], s["G_records"],
                               s["N_int"], s["keep"])
    E = np.zeros((N.size, Grec.shape[1]))
    for j, b in enumerate(np.flatnonzero(keep)):
        if N[b] == 0:
            continue
        eta = base + Gd @ U_kept[j]
        p = np.exp(eta - eta.max())
        p /= p.sum()
        E[b] = N[b] * np.asarray(Grec.T @ p).ravel()
    E_tr = np.zeros((s["nT"], E.shape[1]))
    np.add.at(E_tr, s["bg_tract"], E)
    return {"block group": E, "tract": E_tr}


def aligned(E: dict, scores: pd.DataFrame) -> np.ndarray:
    """``E`` in ``scores.csv.gz``'s row order (as the driver writes it)."""
    s = drv._S
    fs = s["fs"]
    parts = []
    for level, areas in (("block group", np.flatnonzero(s["keep"])), ("tract", np.arange(s["nT"]))):
        cols = np.flatnonzero((fs.level == level) | (level == "tract"))
        parts.append(pd.DataFrame({"area": np.repeat(areas, cols.size),
                                   "functional": np.tile(fs.fun.names[cols], areas.size),
                                   "expected": E[level][areas][:, cols].ravel()}))
    ref = pd.concat(parts, ignore_index=True)
    if not (len(ref) == len(scores)
            and np.array_equal(ref["functional"].to_numpy(), scores["functional"].to_numpy())
            and np.array_equal(ref["area"].to_numpy(), scores["area"].to_numpy())):
        raise SystemExit("scores.csv.gz's rows do not align with the functionals")
    return ref["expected"].to_numpy()


def binned(d: pd.DataFrame) -> pd.DataFrame:
    d = d.assign(bin=pd.cut(d["expected"], EDGES, right=False))
    t = d.groupby("bin", observed=True).agg(
        cells=("e", "size"), err2=("e", lambda x: float((x ** 2).mean())),
        mean_e=("e", "mean"), cover50=("cover50", "mean"), cover90=("cover90", "mean"),
        tail3=("e", lambda x: float((x.abs() > 3).mean())))
    ruled = np.array([iv.left >= RULED_FROM for iv in t.index])
    t["item1"] = np.where(ruled, np.where(t["err2"].between(0.8, 1.25), "ok", "FAIL"), "-")
    t["item2"] = np.where(ruled, np.where(t["cover90"].between(0.85, 0.95)
                                          & t["cover50"].between(0.42, 0.58), "ok", "FAIL"), "-")
    t["item3"] = np.where(ruled, np.where(t["tail3"] <= 0.01, "ok", "FAIL"), "-")
    return t


def main() -> None:
    parser = drv.build_parser()
    parser.add_argument("--settings", nargs="+", required=True, help="c:tau_multiple pairs")
    parser.add_argument("--report-arms", nargs="+", required=True, choices=drv.ARMS)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    os.environ.setdefault(OFFLINE_ENV, "1")
    settings = [tuple(map(float, x.split(":"))) for x in args.settings]
    lines = []

    def out(text=""):
        print(text, flush=True)
        lines.append(str(text))
        write_text(args.report, "\n".join(lines) + "\n")

    pd.set_option("display.width", 200)
    (args.out / str(args.puma)).mkdir(parents=True, exist_ok=True)
    drv.setup(args)
    final = args.out / str(args.puma) / "final"
    out(f"§28 standard: {final}; settings {args.settings}; arms {args.report_arms}; "
        f"{args.replicates} replicates")
    verdicts = {}
    for c, m in settings:
        frames = {arm: [] for arm in args.report_arms}
        for k in range(args.replicates):
            src = f"sbgm-c{c:g}-t{m:g}-{k}"
            E = None
            for arm in args.report_arms:
                u = final / src / f"c{c:g}" / f"t{m:g}" / arm
                if not (u / "done.json").exists():
                    out(f"  missing: {u}")
                    continue
                with np.load(u / "map.npz") as z:
                    U_true = z["U_true"]
                if E is None:
                    E, U_ref = expected_counts(U_true), U_true
                elif not np.array_equal(U_true, U_ref):
                    raise SystemExit(f"{u}: U_true differs between arms")
                sc = pd.read_csv(u / "scores.csv.gz", usecols=COLS)
                sc["expected"] = aligned(E, sc)
                sc["replicate"] = k
                frames[arm].append(sc)
        for arm, fr in frames.items():
            if not fr:
                continue
            d = pd.concat(fr, ignore_index=True)
            with np.errstate(divide="ignore", invalid="ignore"):
                d["e"] = (d["mean"] - d["truth"]) / d["sd"]
            bad = ~np.isfinite(d["e"])
            d = d[~bad]
            out()
            out(f"=== c{c:g}-t{m:g} {arm}: {len(fr)} units; {int(bad.sum())} cells with sd 0 "
                "left out ===")
            ok = {}
            for cls_name, sel in (("cells", d["cls"] != "total"), ("totals", d["cls"] == "total")):
                passed = True
                for lev, g in d[sel].groupby("level"):
                    t = binned(g)
                    out(f"{cls_name}, {lev}")
                    out(t.round(3).to_string())
                    passed &= not (t[["item1", "item2", "item3"]] == "FAIL").any().any()
                    ok[(cls_name, lev, "item1_fail_from_30")] = bool(
                        ((t["item1"] == "FAIL") & np.array([iv.left >= 30 for iv in t.index])).any())
                    ok[(cls_name, lev, "items123")] = not (
                        t[["item1", "item2", "item3"]] == "FAIL").any().any()
                ok[(cls_name, "all")] = passed
            verdicts[(c, m, arm)] = ok
            out(f"verdict c{c:g}-t{m:g} {arm}: cells {'meet' if ok[('cells', 'all')] else 'fail'} "
                f"§0; totals {'meet' if ok[('totals', 'all')] else 'fail'} §0")
    if {"oracle", "oracle-block"} <= set(args.report_arms):
        out()
        out("=== §1's reading: per setting, the two facts (cells) ===")
        for c, m in settings:
            o, b = verdicts.get((c, m, "oracle")), verdicts.get((c, m, "oracle-block"))
            if o is None or b is None:
                out(f"c{c:g}-t{m:g}: an arm is missing")
                continue
            fails30 = any(v for key, v in b.items() if key[0] == "cells"
                          and key[-1] == "item1_fail_from_30")
            out(f"c{c:g}-t{m:g}: oracle meets items 1-3: {o[('cells', 'all')]}; "
                f"oracle-block fails item 1 in a bin from 30: {fails30}")
    out()
    out(json.dumps({f"c{c:g}-t{m:g} {arm}": {"cells": v[("cells", "all")],
                                              "totals": v[("totals", "all")]}
                    for (c, m, arm), v in verdicts.items()}))
    out("done")


if __name__ == "__main__":
    main()
