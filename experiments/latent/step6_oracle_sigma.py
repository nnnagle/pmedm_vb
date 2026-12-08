"""§28 item 1 (``PLAN_latent_step6.md`` version 27): the oracle ``Σ`` per
SBG-M replicate, from the survey redrawn with the truth held fixed.

    python experiments/latent/step6_oracle_sigma.py <step6_stage2.py's arguments> \\
        --phase final --sources sbgm --true-c 2 --true-tau 2 --replicates 10 \\
        --oracle $PMEDM_VB_RUNS/latent/step6/oracle --redraws 400 --workers 8

Per replicate ``k`` of ``--sources sbgm`` at ``--true-c``, ``--true-tau``:
the truth as the driver draws it (:func:`step6_stage2.sbg_truth`), then
``--redraws`` surveys (``draw_survey_capi`` unchanged; seeds ``(seed, TAG_M,
k, c, τ, ORACLE_TAG, i)``) on ``--workers`` processes; per tract, the
errors (published − true) on its leaf rows and their shrunk second moment
(:func:`~pmedm_vb.latent.oracle_sigma.tract_oracle`).

**Writes** ``<oracle>/<puma>/<source>.npz``: ``n_tracts``, per tract
``rows_<t>`` (its leaf rows of the full layout) and ``cov_<t>``, ``true_leaf``
(the true values on those rows, concatenated, for the driver's check),
``raw_diag`` and ``bias`` (the raw second moments and the mean errors, same
order), ``shrinkage`` and ``zero_rows`` per tract; and ``<source>.json``:
the provenance, timings, the shrinkage's quantiles, the bias's share of the
second moments, and the ratio of the redraws' variances to the variance
model's at the truth (the unit's model, fitted to its own survey), by true
count and level. A replicate is skipped when its ``.json`` records this
provenance and ``--redraws``.
"""

from __future__ import annotations

import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import step6_stage2 as drv

from pmedm_vb.data.cache import OFFLINE_ENV
from pmedm_vb.progress import logger, record_run, save_npz, write_text

ORACLE_TAG = 628
TRUE_EDGES = [-0.5, 0.5, 3, 10, 30, 100, 300, 1000, np.inf]
_O: dict = {}


def redraw(i: int) -> np.ndarray:
    """The errors on the leaf rows of survey ``i`` (``_O``'s truth)."""
    from pmedm_vb.latent.block_groups import draw_survey_capi

    s, o = drv._S, _O
    rng = np.random.default_rng([s["args"].seed, drv.TAG_M, o["k"], round(o["c"] * 1000),
                                 round(o["m"] * 1000), ORACLE_TAG, i])
    sv = draw_survey_capi(o["truth"], s["V_b"], s["X_B"], s["X_T"], s["Xcal"], s["bg_tract"],
                          s["nT"], rng)
    return drv.default_rows(sv.Y_T, sv.Y_B)[o["rows"]] - o["true_leaf"]


def ratio_table(rs, rows: np.ndarray, true_leaf: np.ndarray, raw: np.ndarray,
                model_var: np.ndarray) -> list:
    level = np.asarray(rs.row_level)[rows]
    out = []
    for lev in ("block group", "tract"):
        sel = level == lev
        f = pd.DataFrame({"true": true_leaf[sel], "raw": raw[sel], "model": model_var[sel]})
        f["bin"] = pd.cut(f["true"], TRUE_EDGES, right=False).astype(str)
        for b, g in f.groupby("bin", sort=False):
            out.append({"level": lev, "true_bin": b, "rows": len(g),
                        "mean_true": float(g["true"].mean()),
                        "redraw_over_model": float(g["raw"].mean() / g["model"].mean())})
    return out


def run_source(source: str, args, prov: dict) -> None:
    from pmedm_vb.latent.oracle_sigma import tract_leaf_rows, tract_oracle
    from pmedm_vb.latent.stage2_sigma import variance_model

    s = drv._S
    path = drv.oracle_path(args, source)
    info_path = path.with_suffix(".json")
    if path.exists() and info_path.exists():
        old = json.loads(info_path.read_text())
        if (prov["code_commit"] and not prov["dirty"] and old.get("provenance") == prov
                and old.get("redraws") == args.redraws):
            logger.info("%s: done", path)
            return
    t0 = time.perf_counter()
    _, k, c, m = drv.parse_source(source)
    truth, _, _ = drv.sbg_truth(k, c, m)
    true_B, true_T = truth.tables(s["X_B"], s["X_T"], s["bg_tract"], s["nT"])
    true_rows = drv.default_rows(true_T, true_B)
    rs = s["rs"]
    per_tract = tract_leaf_rows(rs, s["nT"])
    rows = np.concatenate(per_tract)
    _O.update(truth=truth, k=k, c=c, m=m, rows=rows, true_leaf=true_rows[rows])
    if args.workers > 1:
        ctx = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
            E = np.vstack(list(pool.map(redraw, range(args.redraws), chunksize=4)))
    else:
        E = np.vstack([redraw(i) for i in range(args.redraws)])
    t_draws = time.perf_counter() - t0
    arrays, shrink, zero = {}, [], []
    start = 0
    for t, r in enumerate(per_tract):
        C, inf = tract_oracle(E[:, start:start + r.size])
        arrays[f"rows_{t}"], arrays[f"cov_{t}"] = r, C
        shrink.append(inf["shrinkage"])
        zero.append(inf["zero_rows"])
        start += r.size
    raw = np.mean(E ** 2, axis=0)
    bias = E.mean(axis=0)
    save_npz(path, n_tracts=np.int64(s["nT"]), true_leaf=true_rows[rows], raw_diag=raw, bias=bias,
             shrinkage=np.array(shrink), zero_rows=np.array(zero), **arrays)
    # the unit's variance model at the truth, for comparison
    d = drv.sbg_data(k, c, m)
    if not np.array_equal(d.true_rows[rows], true_rows[rows]):
        raise SystemExit(f"{source}: the redrawn truth is not the unit's")
    model = variance_model(rs, d.Y, d.v_fit, d.tot_est, d.tot_var)
    model.leaf_fallback = np.asarray(d.v_floor, float).copy()
    model.total_fallback = dict(d.tot_var_floor)
    model_var = model.leaf_variances(d.true_rows)[rows]
    info = {"source": source, "redraws": args.redraws, "leaf_rows": int(rows.size),
            "tracts": int(s["nT"]), "seconds_redraws": t_draws,
            "seconds": time.perf_counter() - t0,
            "shrinkage_quantiles": dict(zip(("min", "q25", "median", "q75", "max"),
                                            map(float, np.quantile(shrink, [0, .25, .5, .75, 1])))),
            "zero_rows": int(sum(zero)),
            "bias_share": float(np.sum(bias ** 2) / np.sum(raw)) if raw.sum() > 0 else None,
            "redraw_over_model": ratio_table(rs, rows, true_rows[rows], raw, model_var),
            "provenance": prov}
    write_text(info_path, json.dumps(info, indent=1, default=float))
    logger.info("%s: %d redraws in %.0fs, shrinkage median %.3f", path, args.redraws, t_draws,
                info["shrinkage_quantiles"]["median"])


def main() -> None:
    parser = drv.build_parser()
    parser.add_argument("--redraws", type=int, default=400)
    parser.add_argument("--replicate", type=int, default=None,
                        help="only this replicate (a job array's task)")
    args = parser.parse_args()
    if args.oracle is None:
        raise SystemExit("--oracle is required")
    if args.sources != ["sbgm"]:
        raise SystemExit("--sources sbgm only")
    os.environ.setdefault(OFFLINE_ENV, "1")
    sources = drv.source_names(args, args.replicates)
    if args.replicate is not None:
        sources = [src for src in sources if drv.parse_source(src)[1] == args.replicate]
        if not sources:
            raise SystemExit(f"--replicate {args.replicate}: not among {args.replicates}")
    (args.out / str(args.puma)).mkdir(parents=True, exist_ok=True)
    (args.oracle / str(args.puma)).mkdir(parents=True, exist_ok=True)
    record_run(args.oracle, args)
    prov = drv.provenance(args)
    drv.setup(args)
    for src in sources:
        run_source(src, args, prov)
    print("done;", args.oracle / str(args.puma))


if __name__ == "__main__":
    main()
