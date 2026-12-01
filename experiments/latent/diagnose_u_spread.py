"""The Laplace approximation's spread of ``U`` against the joint chains' (step
5b's regional run): is a Gaussian centred on the fixed-covariance fit wide
enough to stand in for the joint posterior of ``U``?

    python experiments/latent/diagnose_u_spread.py --config experiments/embed/stage1_v2.json \\
        --regions experiments/latent/regions_tn.json \\
        --run $PMEDM_VB_RUNS/embed/stage1_v2/d16_g0.5_r0.01 \\
        --step1 $PMEDM_VB_RUNS/latent/step1_sigma --step3 $PMEDM_VB_RUNS/latent/step3 \\
        --step3b $PMEDM_VB_RUNS/latent/step3b --step4 $PMEDM_VB_RUNS/latent/step4 \\
        --step4c $PMEDM_VB_RUNS/latent/step4c --step5b $PMEDM_VB_RUNS/latent/step5b \\
        --out $PMEDM_VB_RUNS/latent/step5b/diagnose_u_spread --threads 16

For every finished step 5b unit (``<step5b>/C3/<region>/r<k>/``): the unit's
``U`` given the totals module's mean, rebuilt as step 5's regional run builds
it, and the Laplace standard deviations of each ``u_bk``, the square roots of
the diagonal of ``(J'S⁻¹J + τ⁻² I)⁻¹``
(:func:`~pmedm_vb.latent.free_shares.cut_information`), at the cut MAP ``Û``
(what step 5's C3 draws from) and at the fixed-covariance fit, against the
joint chains' standard deviations (``map.npz``'s ``U_joint_sd``: the 4 cold
chains' kept sweeps pooled). Per unit: quantiles of the ratio Laplace sd /
joint sd over the coordinates, and the joint chains' ``R̂`` share for ``U``
(where the chains disagree, their pooled sd mixes between-chain spread with
an under-explored posterior, so the comparison is weaker there). Writes
``<out>/summary.txt`` and ``<out>/coordinates.csv``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    import step4c_joint as s4c
    import step4d_free_shares as s4d
    import step4e_cut as s4e
    from pmedm_vb.latent.free_shares import (
        cut_information,
        cut_totals,
        free_share_engine,
        shares_to_psi,
    )
    from pmedm_vb.latent.region_reference import zone_log_bases
    from pmedm_vb.progress import logger, write_text

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    s4d.common_arguments(parser)
    parser.add_argument("--step5b", required=True, type=Path, help="step 5b regional root")
    args = parser.parse_args()
    dirs = sorted(d for d in (args.step5b / "C3").glob("*/r*") if (d / "done.json").exists())
    if not dirs:
        raise SystemExit(f"no finished step 5b units under {args.step5b / 'C3'}")
    args.region = sorted({d.parent.name for d in dirs})
    regions, chosen, choice = s4d.setup(args, {"diagnostic": "U spread"})
    s = s4c._SHARED
    G = np.asarray(s["G"], float)
    rows, units = [], []
    for d in dirs:
        info = json.loads((d / "done.json").read_text())
        rid, k = info["region"], int(info["replicate"])
        pick = choice[f"S/{rid}"]
        rep = s4c.Replicate("S", rid, k)
        kappa, tau = pick["c"] * rep.n_A, pick["tau_multiple"] * s["tau_ref_g"]
        if not np.isclose(kappa, info["kappa"]):
            raise SystemExit(f"{d}: kappa {kappa} differs from the run's {info['kappa']}")
        x, Sx = s4e.direct_unit_totals(rep)
        mean, _ = cut_totals(x, Sx, rep.N_A)
        psi = shares_to_psi(mean / rep.N_A)
        eng = free_share_engine(rep.area, s["H"], rep.ref["theta"], G,
                                zone_log_bases(rep.ref["logb"], rep.ref["zone"], rep.Z, s4c.MODE),
                                s["pairs"], rep.N_A, kappa)
        theta0 = np.zeros(G.shape[1])
        mp = np.load(d / "map.npz")
        sd_joint = np.asarray(mp["U_joint_sd"], float).reshape(rep.Z, -1)
        sd_lap = {}
        for name, key in (("U_hat", "U_hat"), ("fixedcov", "U_fixedcov")):
            U = np.asarray(mp[key], float).reshape(rep.Z, -1)
            ev = eng.evaluate(theta0, U, psi, gradient=False)
            cov = np.linalg.inv(cut_information(eng, ev, tau))
            sd_lap[name] = np.sqrt(np.clip(np.diag(cov), 0, None)).reshape(rep.Z, -1)
        u_row = next((r for r in info.get("mixing", []) if r.get("cls") == "U"), {})
        for b in range(rep.Z):
            for kk in range(sd_joint.shape[1]):
                rows.append({"region": rid, "replicate": k, "zone": b, "k": kk,
                             "sd_joint": sd_joint[b, kk], "sd_laplace_U_hat": sd_lap["U_hat"][b, kk],
                             "sd_laplace_fixedcov": sd_lap["fixedcov"][b, kk]})
        r_fc = (sd_lap["fixedcov"] / sd_joint).ravel()
        r_hat = (sd_lap["U_hat"] / sd_joint).ravel()
        units.append({"region": rid, "replicate": k,
                      "ratio_fixedcov_q10": np.quantile(r_fc, 0.1),
                      "ratio_fixedcov_median": np.median(r_fc),
                      "ratio_fixedcov_q90": np.quantile(r_fc, 0.9),
                      "ratio_U_hat_median": np.median(r_hat),
                      "U_rhat_share_below_1.01": u_row.get("rhat_share_below", np.nan),
                      "U_rhat_max": u_row.get("rhat_max", np.nan)})
        logger.info("%s r%d: Laplace sd / joint sd, median %.3f (fixed covariance), %.3f (U-hat)",
                    rid, k, np.median(r_fc), np.median(r_hat))
    coords = pd.DataFrame(rows)
    per_unit = pd.DataFrame(units)
    r = coords["sd_laplace_fixedcov"] / coords["sd_joint"]
    rh = coords["sd_laplace_U_hat"] / coords["sd_joint"]
    good = per_unit["U_rhat_share_below_1.01"] >= 0.95
    good_units = set(zip(per_unit.loc[good, "region"], per_unit.loc[good, "replicate"]))
    mask = [(a, b) in good_units for a, b in zip(coords["region"], coords["replicate"])]
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        text = [f"U spread: {len(per_unit)} units; Laplace sd over the joint chains' sd, per "
                "coordinate u_bk",
                f"   all units: fixed covariance median {r.median():.3f} (10%-90% "
                f"{r.quantile(0.1):.3f}-{r.quantile(0.9):.3f}); U-hat median {rh.median():.3f}",
                f"   units whose chains mix on U (R-hat share below 1.01 >= 0.95; "
                f"{int(good.sum())} units): fixed covariance median "
                f"{r[mask].median() if any(mask) else float('nan'):.3f}, U-hat median "
                f"{rh[mask].median() if any(mask) else float('nan'):.3f}", "",
                per_unit.round(3).to_string(index=False), ""]
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    coords.to_csv(out / "coordinates.csv", index=False)
    write_text(out / "summary.txt", "\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
