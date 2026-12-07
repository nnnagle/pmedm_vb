"""Where a step 6 stage 2 unit spends its time, and what the dominant dense
kernels cost on CPU threads and on a GPU (``PLAN_latent_step6.md`` §27
follow-up; a measurement, not part of the runs).

**Profile mode** (the default): runs one unit of ``step6_stage2.py`` with
timers wrapped around its steps, nothing else changed. The arguments after
``--`` go to the driver unchanged; give a scratch ``--out`` (so the unit
runs), ``--unit 0`` and a short unit, e.g.

    python experiments/profile/step6_profile.py --profile-out $R/latent/step6/profile/t1 -- \\
        $A --out $R/latent/step6/profile/t1 --phase final --final-c 2 --final-tau 2 \\
        --draws 4 --rounds 2 --unit 0

Threads are whatever ``OMP_NUM_THREADS`` / ``MKL_NUM_THREADS`` /
``OPENBLAS_NUM_THREADS`` say (``step6_profile.sbatch`` sets them from
``--cpus-per-task``). ``--workers`` is forced to 1 (timers do not cross
processes). Writes ``profile.json`` (each timer's count and inclusive
seconds, the problem's sizes, the threads) and ``sizes.json``, then runs
the kernel benchmark below on numpy and writes ``bench.json``.

**Bench mode** (``--bench sizes.json``): no project code is imported, only
numpy, scipy and (if present) torch. For the unit's own sizes it times, in
float64, the two dense kernels of a draw: a tract's Cholesky factor and
inverse (rows × rows; the factor in ``evaluate``, the inverse from it in
``tract_inverses``, LAPACK's ``potri`` on CPU) and the per-pair product of ``tract_joint_moments``
(``J0 × J0`` times ``J0 × F`` and the column-wise dot; ``n(n+1)/2`` per
tract of ``n`` block groups), on numpy and on torch's CUDA device when one
is visible; and projects their total per draw. The per-block-group ``k``
matrices (sparse products over the atoms) are not benchmarked: their CPU
time is in ``profile.json``.

Timers are inclusive (``evaluate`` contains its Cholesky factors). On the
first draw the ``k`` matrices from ``atom_products`` are compared with the
per-block-group sparse products they replaced (``k_check``).
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np

TIMERS: dict[str, list] = {}
SIZES: dict = {}
CHECK: dict = {}


def _add(name: str, seconds: float) -> None:
    entry = TIMERS.setdefault(name, [0, 0.0])
    entry[0] += 1
    entry[1] += seconds


def timed(name: str, fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            _add(name, time.perf_counter() - t0)
    return wrapper


def threads_info() -> dict:
    out = {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
                                          "OPENBLAS_NUM_THREADS", "SLURM_CPUS_PER_TASK")}
    try:
        from threadpoolctl import threadpool_info
        out["threadpools"] = [{k: p.get(k) for k in ("internal_api", "num_threads", "version")}
                              for p in threadpool_info()]
    except ImportError:
        out["threadpools"] = "threadpoolctl not installed"
    out["node"] = platform.node()
    return out


# --------------------------------------------------------------------------
# Profile mode
# --------------------------------------------------------------------------

def install_timers(ts, fsh, s2, drv) -> None:
    import scipy.sparse as sp

    base = ts.TractShareLikelihood
    evaluate = base.evaluate

    def evaluate_timed(self, theta_P, U, psi_free, *, gradient: bool = True):
        t0 = time.perf_counter()
        try:
            return evaluate(self, theta_P, U, psi_free, gradient=gradient)
        finally:
            _add("evaluate, with gradient (MAP)" if gradient else "evaluate, no gradient (draws)",
                 time.perf_counter() - t0)

    base.evaluate = evaluate_timed
    base.tract_inverse = staticmethod(timed("  tract_inverse (one tract)", base.tract_inverse))
    ts.cho_factor = timed("  cho_factor (one tract, in evaluate)", ts.cho_factor)
    ts.draw_joint = timed("draw_joint (eigh per tract and functional)", ts.draw_joint)
    ts.cut_information = timed("cut_information (Laplace of U)", ts.cut_information)
    ts.tract_cut_posterior_samples = timed("posterior draws (one set)",
                                           ts.tract_cut_posterior_samples)
    ts.solve_conditional_fixed_shares_tracts = timed(
        "realized MAP (conditional PMEDM)", ts.solve_conditional_fixed_shares_tracts)
    fsh.fit_cut_U = timed("MAP of U (fit_cut_U)", fsh.fit_cut_U)
    s2.sigma_blocks = timed("sigma_blocks (a round's Sigma)", s2.sigma_blocks)
    s2.totals_covariance = timed("totals_covariance (the module)", s2.totals_covariance)
    s2.variance_model = timed("variance_model", s2.variance_model)
    drv.setup = timed("driver setup (inputs, functionals)", drv.setup)
    drv.run_unit = timed("unit (all of run_unit)", drv.run_unit)

    ts.atom_products = timed("atom_products (H, once per draw set)", ts.atom_products)
    parts = ts.block_group_parts

    def parts_timed(ev, G, GG, H, J0):
        """``block_group_parts`` with a timer; on its first call, its ``k``
        matrices compared with the per-block-group sparse products it
        replaced (``k_check``)."""
        t0 = time.perf_counter()
        out = parts(ev, G, GG, H, J0)
        _add("  joint: k matrices, all block groups (H @ p)", time.perf_counter() - t0)
        if not CHECK and "_T0" in SIZES:
            T0 = SIZES["_T0"]
            K = out[2]
            diff = scale = 0.0
            for b in range(K.shape[2]):
                old = np.asarray((T0.multiply(ev.p[:, [b]]).T @ G).todense())
                diff = max(diff, float(np.abs(K[:, :, b] - old).max()))
                scale = max(scale, float(np.abs(old).max()))
            CHECK["k_max_rel_diff"] = diff / max(scale, 1e-300)
        return out

    ts.block_group_parts = parts_timed
    original = ts.tract_joint_moments

    def joint_timed(engine, ev, fun, T0, GG=None, H=None):
        """``tract_joint_moments`` with a timer; records the sizes."""
        if not SIZES:
            T0c = sp.csr_matrix(T0)
            SIZES.update({
                "J0": int(engine.pairs.J0), "F": int(fun.F), "K": int(engine.K),
                "atoms": int(T0c.shape[0]), "T0_nnz": int(T0c.nnz), "G_nnz": int(fun.G.nnz),
                "H_nnz": None if H is None else int(sum(h.nnz for h in H)
                                                       if isinstance(H, list) else H.nnz),
                "B": int(engine.area.B), "tracts": [{"rows": int(tr["rows"].size),
                                                     "n": len(tr["members"])}
                                                    for tr in engine.tracts],
                "_T0": T0c})
        t0 = time.perf_counter()
        out = original(engine, ev, fun, T0, GG, H)
        _add("tract_joint_moments (one draw)", time.perf_counter() - t0)
        return out

    ts.tract_joint_moments = joint_timed


def profile(profile_out: Path, driver_args: list[str]) -> None:
    repo = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(repo / "experiments" / "latent"))
    import step6_stage2 as drv

    import pmedm_vb.latent.free_shares as fsh
    import pmedm_vb.latent.stage2_sigma as s2
    import pmedm_vb.latent.tract_shares as ts

    install_timers(ts, fsh, s2, drv)
    args = list(driver_args)
    if "--workers" in args:
        i = args.index("--workers")
        del args[i:i + 2]
    args += ["--workers", "1"]
    sys.argv = ["step6_stage2.py", *args]
    t0 = time.perf_counter()
    drv.main()
    wall = time.perf_counter() - t0
    profile_out.mkdir(parents=True, exist_ok=True)
    rows = sorted(TIMERS.items(), key=lambda kv: -kv[1][1])
    SIZES.pop("_T0", None)
    result = {"wall_seconds": wall, "threads": threads_info(), "sizes": SIZES,
              "joint_check": CHECK, "driver_args": args,
              "timers": {name: {"count": c, "seconds": s, "per_call": s / max(c, 1)}
                         for name, (c, s) in rows}}
    (profile_out / "profile.json").write_text(json.dumps(result, indent=1))
    (profile_out / "sizes.json").write_text(json.dumps(SIZES, indent=1))
    print(f"\nwall {wall:.0f} s; threads {result['threads']}")
    print(f"sizes: J0 {SIZES.get('J0')}, F {SIZES.get('F')}, K {SIZES.get('K')}, "
          f"atoms {SIZES.get('atoms')}, B {SIZES.get('B')}, tracts {len(SIZES.get('tracts', []))}")
    print("joint check:", CHECK)
    print(f"{'timer (inclusive)':58s} {'count':>6s} {'seconds':>9s} {'per call':>9s}")
    for name, (c, s) in rows:
        print(f"{name:58s} {c:6d} {s:9.1f} {s / max(c, 1):9.3f}")
    bench(profile_out / "sizes.json", profile_out, reps=3, devices=("numpy",))


# --------------------------------------------------------------------------
# Bench mode
# --------------------------------------------------------------------------

def _spd(r: int, rng) -> np.ndarray:
    A = rng.standard_normal((r, r)) / np.sqrt(r)
    return A @ A.T + np.eye(r)


def _time(fn, reps: int, sync=None) -> float:
    fn()
    if sync:
        sync()
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        if sync:
            sync()
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def bench_device(device: str, sizes: dict, reps: int) -> dict:
    rng = np.random.default_rng(0)
    J0, F = sizes["J0"], sizes["F"]
    rows = sorted({t["rows"] for t in sizes["tracts"]})
    chol_inv, pair = {}, None
    if device == "numpy":
        from scipy.linalg import cho_factor, lapack

        for r in rows:
            A = _spd(r, rng)
            chol_inv[r] = _time(lambda A=A: lapack.dpotri(cho_factor(A, lower=True)[0], lower=True),
                                reps)
        Gm, Km = rng.standard_normal((J0, J0)), rng.standard_normal((J0, F))
        pair = _time(lambda: np.einsum("ij,ij->j", Km, Gm @ Km), reps)
        name = "numpy (CPU)"
    else:
        import torch

        dev = torch.device(device)
        sync = torch.cuda.synchronize if dev.type == "cuda" else None
        for r in rows:
            A = torch.tensor(_spd(r, rng), dtype=torch.float64, device=dev)
            chol_inv[r] = _time(lambda A=A: torch.cholesky_inverse(torch.linalg.cholesky(A)),
                                reps, sync)
        Gm = torch.tensor(rng.standard_normal((J0, J0)), dtype=torch.float64, device=dev)
        Km = torch.tensor(rng.standard_normal((J0, F)), dtype=torch.float64, device=dev)
        pair = _time(lambda: torch.einsum("ij,ij->j", Km, Gm @ Km), reps, sync)
        name = (f"torch {dev.type}: {torch.cuda.get_device_name(dev)}"
                if dev.type == "cuda" else f"torch {dev.type}")
    per_draw_chol = sum(chol_inv[t["rows"]] for t in sizes["tracts"])
    pairs = sum(t["n"] * (t["n"] + 1) // 2 for t in sizes["tracts"])
    return {"device": name, "chol_inv_seconds_by_rows": {str(k): v for k, v in chol_inv.items()},
            "pair_seconds": pair, "pairs_per_draw": pairs,
            "projected_per_draw": {"cholesky_and_inverse": per_draw_chol,
                                   "pair_products": pairs * pair,
                                   "total": per_draw_chol + pairs * pair}}


def bench(sizes_path: Path, out: Path, reps: int, devices=None) -> None:
    sizes = json.loads(Path(sizes_path).read_text())
    if devices is None:
        devices = ["numpy"]
        try:
            import torch

            if torch.cuda.is_available():
                devices.append("cuda")
        except ImportError:
            pass
    results = {"threads": threads_info(), "sizes": {k: v for k, v in sizes.items() if k != "tracts"},
               "tract_rows": [t["rows"] for t in sizes["tracts"]],
               "tract_block_groups": [t["n"] for t in sizes["tracts"]],
               "devices": [bench_device(d, sizes, reps) for d in devices]}
    out.mkdir(parents=True, exist_ok=True)
    (out / "bench.json").write_text(json.dumps(results, indent=1))
    print(f"\nkernel benchmark (float64), J0 {sizes['J0']}, F {sizes['F']}, "
          f"tract rows {min(results['tract_rows'])}-{max(results['tract_rows'])}")
    for d in results["devices"]:
        p = d["projected_per_draw"]
        print(f"{d['device']:40s} per draw: Cholesky+inverse {p['cholesky_and_inverse']:8.3f} s, "
              f"{d['pairs_per_draw']} pair products {p['pair_products']:8.3f} s, "
              f"total {p['total']:8.3f} s")


def main() -> None:
    if "--" in sys.argv:
        cut = sys.argv.index("--")
        own, driver_args = sys.argv[1:cut], sys.argv[cut + 1:]
    else:
        own, driver_args = sys.argv[1:], []
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--profile-out", type=Path, required=True,
                        help="where profile.json, sizes.json and bench.json go")
    parser.add_argument("--bench", type=Path, default=None,
                        help="bench mode: a profile run's sizes.json")
    parser.add_argument("--reps", type=int, default=5, help="bench repetitions (median)")
    args = parser.parse_args(own)
    if args.bench is not None:
        bench(args.bench, args.profile_out, args.reps)
        return
    if not driver_args:
        raise SystemExit("profile mode: give the driver's arguments after --")
    profile(args.profile_out, driver_args)


if __name__ == "__main__":
    main()
