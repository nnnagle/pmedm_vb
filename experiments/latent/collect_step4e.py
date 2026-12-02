"""Pool step 4e's cut arm and apply its decision rule
(``PLAN_latent_step4e.md`` version 1, §3).

    python experiments/latent/collect_step4e.py --root $PMEDM_VB_RUNS/latent/step4e \
        --step4d $PMEDM_VB_RUNS/latent/step4d --step4c $PMEDM_VB_RUNS/latent/step4c

Reads ``step4e_cut.py``'s units (``<root>/FScut/<region>/r<k>/``) and, for
comparison, step 4d's FS and step 4c's S and P0, and writes the same files
as ``collect_step4d.py`` under ``<root>`` (:func:`collect_step4d.report`):
calibration of every class with FScut primary under step 4c's bands, the
zone totals side by side, the totals' point errors (``direct`` is the raw
Horvitz–Thompson total, ``map`` the totals module's mean), PIT histograms,
point accuracy and fit diagnostics.

**Step 5c:** ``--arm FScut_r`` reads ``step4e_cut.py --simulation Scal_r``'s
units (``<root>/FScut_r/<region>/r<k>/``, S-calR) as the primary arm;
``--compare-fscut <step 4e root>`` pools S's FScut beside it; ``--replicates``
the replicates per region a complete run has (10; 1 for a run on replicate 0
only, so that the decision is not reported as incomplete); ``--matched`` pools
the other arms on the primary arm's units only.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from collect_step4d import report, step4c_groups


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", required=True, type=Path, help="step 4e output root")
    parser.add_argument("--step4d", required=True, type=Path, help="step 4d output root")
    parser.add_argument("--step4c", required=True, type=Path, help="step 4c output root")
    parser.add_argument("--arm", default="FScut", choices=("FScut", "FScut_r"),
                        help="the primary arm under --root (FScut_r: step 5c's S-calR)")
    parser.add_argument("--compare-fscut", type=Path, default=None,
                        help="a step 4e root whose FScut units (S) are pooled beside --arm")
    parser.add_argument("--replicates", type=int, default=10,
                        help="replicates per region of a complete run (expected units)")
    parser.add_argument("--matched", action="store_true",
                        help="pool the other arms on the primary arm's (region, replicate) "
                             "units only (collect_step5.match_groups)")
    args = parser.parse_args()
    others, n_expected = step4c_groups(args.step4c)
    n_expected = n_expected // 10 * args.replicates
    groups = {args.arm: sorted(args.root.glob(f"{args.arm}/*/r*")),
              **({"FScut": sorted(args.compare_fscut.glob("FScut/*/r*"))}
                 if args.compare_fscut is not None and args.arm != "FScut" else {}),
              "FS": sorted(args.step4d.glob("FS/*/r*")), **others}
    if args.matched:
        from collect_step5 import match_groups

        groups, matched = match_groups(groups, args.arm)
        print(matched.to_string(index=False))
    simulation = "S" if args.arm == "FScut" else "S-calR (step 5c)"
    report(args.root, args.arm, groups, n_expected,
           f"Step 4e: the cut form of model version 5 (draft) on simulation {simulation}",
           "calibrated: model version 5 in its cut form, with step 4c's (tau, c), is the "
           "posterior; merge the draft into MODEL_latent.qmd and go to step 6", "step 4e")


if __name__ == "__main__":
    main()
