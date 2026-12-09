# Plan, step 6: block groups, one PUMA (4701502)

> **Status: fixed.** Step 6 of `PLAN_latent.md` (version 15), for model
> version 5 in its cut form (`MODEL_latent.qmd` version 5), with stage 2 and
> C3 as in steps 4e and 5. Once approved, change it only when the plan
> itself changes, and record each change below.
>
> | version | date | change |
> |---|---|---|
> | 1 | 2026-12-03 | approved; every item of §9 as drafted (item 4: `α` = 1; item 5: today's PMEDM's MAP only, draws left for later) |
> | 2 | 2026-12-03 | §6 corrected (the build's scope, no change of design): model version 4–5's likelihood, conditioning, cut fit and realized MAP refuse tract rows and are extended, not reused as they stand |
> | 3 | 2026-12-03 | the fitted set is the default (collapsed) constraint tables, not steps 1–2's `all` set, whose subtotals a diagonal `Σ` would double-count; statewide contributions rebuilt for it (§3) |
| 4 | 2026-12-03 | the build's open choices (§12): `N_A` the published sum of the block-group totals; each total's variance its own (not its leaves' summed); tract functionals as sums of the block groups' allocations, drawn jointly within a tract; step 4c's classes at block-group scale |
| 5 | 2026-12-03 | a covariance check before the stage 2 driver (§13): `λ = 1`, the tract-tapered replicate covariance (A) and a maximum-determinant table covariance (B) against SBG's survey error; the real data's tables checked for B's feasibility, replicate deviations and tract/block-group additivity |
| 6 | 2026-12-03 | §13 amended (§14): B across both levels (tract cells as aggregates of their block groups', the hierarchy's double counting), implemented as the `all` set's rows with reweighted diagonal variances; `λ = 1` on the `all` set for reference; a score ratio added to the direct check, which alone cannot see double counting |
| 7 | 2026-12-03 | §15: the first check's results; a second check: the core tract rows left out, each area's zeros merged (pruned cells), B over them, a per-row diagnostic and a scan for identities between tables |
| 8 | 2026-12-03 | §16: the second check's results (the pruned cells rejected; the core tract rows left out); a third check: B with each table's totals and, as a variant, its tract cells as targets, the leaves alone observed; composition only for tables whose total another carries; a shared-total direction; the tract MOEs' content (real and SBG) |
| 9 | 2026-12-03 | §17: the third check's results (totals fix the household tables and the tract totals; tract cells rejected; B01001 still overstated); a fourth check: variances from an independent survey, B01001's sex subtotals, the signed score |
| 10 | 2026-12-03 | §18: the fourth check's results (the overstatement is the variances' dependence on their own estimates; the sex subtotals dropped; `Σ`'s structure `noT_Btotal_dedup`); a fifth check: a generalized variance function evaluated at the estimates and at the truth |
| 11 | 2026-12-03 | §19: the fifth check's results (option 2 rejected; option 1's ceiling calibrated except B25003, whose targets under the variance function are infeasible); a sixth check: B's total targets clipped into their feasible range |
| 12 | 2026-12-03 | §20: the sixth check's results (the bias removed everywhere; B25003 overstated after clipping; clipping barely binds on the real data); a seventh check in stage 2's structure (B25003 composition only, a household totals module); SBG's implicit stratification kept, vacancy to be drafted |
| 13 | 2026-12-03 | §20: the seventh check's surveys with nonresponse missing at random (response 2/3), the replicate factors on the selected units' positions |
| 14 | 2026-12-03 | §21: the seventh check's results (option 1 adopted); the ACS's housing-unit weighting and replication (Design and Methodology 2024, ch. 11–12); SBG's revision with vacant housing units, a tract noninterview adjustment, tract frame counts and households controlled to their own estimate (approved) |
| 15 | 2026-12-04 | §22: the seventh check under §21's SBG (vacancy alone leaves the household totals far too stable; the household module's independence across block groups fails by tract); vacancy determined in CAPI (ch. 7); SBG with CAPI subsampling at published rates; a household module per tract (approved) |
| 16 | 2026-12-04 | §23: the eighth check's results (vacant counts' variance function matched; the replicate variances' overstatement confirmed on the PUMA; households by tract still far too stable); the real tract housing units not held to the frame; option 2 (the user): SBG's frame step kept, the gap recorded, no deletes or householder factor modelled |
| 17 | 2026-12-04 | §24: the stage 2 driver (approved): leaves observed, `Σ` dense per tract from B at the fitted mean, the household module as the totals module's covariance, option 1's alternation from the published values, `ω²` kept, composition only as a large finite `κ`, tract functionals drawn jointly, the ceiling beside it in SBG |
| 18 | 2026-12-05 | §25 (approved): the second selection's results; B1 and B2 enlarged from step 1's added tables; SBG-M, a model-true simulation at the real data's `(c, τ)`, for recovery and coverage |
| 19 | 2026-12-05 | §25 amended at the build: only added tables with Census variance replicate files (14 of 25), the split rebalanced; built |
| 20 | 2026-12-06 | §26: the real data's selection did not settle (22 of 30 units at the 8-round cap, a few targets in a 2-cycle); the alternation damped (the user, 2026-12-06), 16 rounds; built |
| 21 | 2026-12-06 | §26: the damped selection's results; the real data's pair set by the user to `c` 2, `τ` 2× (a tie with `c` 4 on B1), not by §25's edge rule; `--final-c`, `--final-tau` built |
| 22 | 2026-12-06 | §26: the MAP of `U` by the Gauss-Newton-preconditioned L-BFGS alone (plain L-BFGS only if it stops short), not the lower of both every round (the user) |
| 23 | 2026-12-06 | §27 (approved 2026-12-06, built): SBG-M's selection (recovery fails at `c` 0.25); the held-out values share survey error with the fitted tables; the posterior's spread misallocated (centres too wide, large cells' tails too heavy); diagnostics of `U`'s Laplace posterior, a variance decomposition and the ceiling arm at the true pair |
| 24 | 2026-12-07 | §27: the draws' per-block-group `T0'diag(p_b)G` from one precomputed sparse matrix (a speed change; the values equal to rounding) |
| 25 | 2026-12-08 | §27: the 40 units' results; item 2's grouping by the true count selects on the outcome, the diagnostics redone by the posterior mean and by the expected count under the truth; the survey's errors and their correlation across tables; the realized MAP on AMD nodes |
| 26 | 2026-12-08 | §28 drafted: the goal set as a posterior that matches SBG-M's data-generating process; an oracle-`Σ` test of the survey errors' correlation across tables first |
| 27 | 2026-12-08 | §28 approved (the user: "thresholds are good. build"); step A built (§28 item 8): the redraws, the oracle arms, the report against §0 |
| 28 | 2026-12-08 | §28 step A's result (the oracle fails §0 and is not a faithful `Σ`; the posterior's spread misscaled with count in every arm); §29 drafted: the model's components tested one at a time against SBG-M's truth |
| 29 | 2026-12-08 | §29 revised and approved (the user): DGP-A over every atom; surveys with an exact `Σ` (S0 Gaussian, S1 a Bernoulli sample), tested themselves (C4), the CAPI survey last; built stage by stage |
>
> "Derived here" marks derivations made for this project, not taken from
> the literature. "From memory" marks a literature claim not yet checked
> against its source.

## 1. Why

Steps 1–5c validated the model on the regional run, with PUMAs as the
zones. Block groups differ in ways none of those runs tested:

* **Survey error is large against the zone's counts.** A block group has
  hundreds of units, about a tenth of the sample per cell that a PUMA has.
  Step 5c §9 found the held-out tables' errors at PUMA scale dominated by
  the model (5.7–6.8 survey standard errors at the 90th percentile), so
  how the posterior behaves where the survey error dominates is open.
* **Tract rows couple block groups.** Tables published only by tract tie
  a tract's block groups together, in `Y`, in `Σ` and in C3's moves.
* **No records of their own.** A block group has no PUMS records. The
  support is the statewide atoms, and the truth of a simulation cannot be
  drawn from the zone's own records as `draw_truth` does.
* **The totals:** group quarters are published by tract (`area.py` splits
  them by occupied units); two block groups of 4701502 have `N_b = 0`.
* **The pinned covariance questions** (`PLAN_latent.md`, step 6 items):
  `λ = 1` drops the tract/block-group nesting and the overlap of tables that
  count the same households.

Step 6 answers, on one PUMA before any scaling: **is the posterior
calibrated at block-group scale (simulation), and does it predict held-out
published tables at least as well as today's PMEDM (real data)?**

## 2. The PUMA

4701502 (Knox): 24 tracts, 59 block groups (57 with `N_b > 0`), 22,592
published rows, `N_P` = 43,380 units, `n_P` = 2,329 records, `ω` = 6.21
(`STEP2_latent.qmd`). Step 2 built its inputs (`area.py`): `Y` and `Σ` from
`build_puma`, the nesting `D_b`, `N_b`, the base cells; its exact collapsed
likelihood took seconds per evaluation, and the deviations are well
identified (median 21 effective directions per block group over the five
test PUMAs).

## 3. The model at block-group scale

As the regional run, with the PUMA as the region and its block groups as
the zones:

* **Reference:** `θ_P` from step 1 (`h` = `kern100`, `γ` = 0.5).
* **Deviations:** `g` = `kern30`; `(τ, c)` chosen jointly on step 4c's grid
  (`τ ∈ {0.25, 0.5, 1, 2} × τ^g_ref`, `c ∈ {0.125, 0.25, 0.5}`) by the B1
  posterior predictive log density, separately for the simulation and the
  real data.
* **Totals:** the cut form's totals module (step 4e) on block-group unit
  totals: occupied units from the block group's tenure cells, group-quarters
  persons from the tract's split (`area.py`'s working rule). Block groups
  with `N_b = 0` are left out, as in step 2.
* **Covariance:** `Σ = diag(v) + floor + ω² I` (`λ = 1`, step 5c), `v` the
  replicate variances of every published row, tract and block group.
* **Tables:** the fitted set is `build_puma`'s **default** constraint
  tables at both levels (`constraint_tables(area, "default")`: collapsed
  leaves, run_map.py's default; not the regional run's set A), for the latent
  model and today's PMEDM alike. Not the `all` set that steps 1–2 built
  4701502's inputs from: its totals and subtotals are exact sums of their
  leaves, which `λ = 1`'s diagonal `Σ` would count again (the pinned
  double-counting, `PLAN_latent.md`). Step 1's statewide contributions are
  rebuilt for the default set (`build_contributions(..., "default")`, one
  job; its held-out cells with it). Overlaps between different tables (household
  size against household type's living-alone cells) remain, as pinned. Held
  out: `heldout_tables` (B25044, C17002, C24030, B12001, B15002, B25040 and
  the race-by-poverty tables, tract only), split into B1 (choosing `(τ, c)`)
  and B2 (scoring) (§9 item 3).
* **Inference:** stage 2 (FScut) first; then C3, with moves in a block group
  updating its own rows and its tract's (§6).

## 4. The block-group simulation (SBG)

**Truth.** Today's PMEDM fitted to 4701502's real tables (`run_map.py
solve`, the existing pipeline, unchanged) gives an allocation `W_bi` of the
PUMA's records to its block groups. Each replicate's realized population:
`c_b ~ Multinomial(N_b, W_b / Σ_i W_bi)` over the PUMA's own records
(households carry their members), `N_b` from §3. Every functional's truth
is computed from `c`.

**Survey** (S-calR's design, step 5c §2): a systematic 1-in-8 sample of the
realized units, sorted by tract, then block group, then at random, with a
random start; successive difference replicate factors (80, as step 5c); the
weights and each replicate raked to PUMA-level controls (households,
group-quarters persons, persons by sex × broad age). Every published row,
tract and block group, is estimated from the sample; its variance from the
80 replicates (`4/80`).

**Replicates:** `R` = 10 for stage 2 (the first 3 choose `(τ, c)`), C3 on
the chosen pair for all 10.

**Scoring:** against the truth, step 4c's measures and bands for every
class: fitted, B1, B2, joint, rare, households by size, zone totals; and
against the simulated survey's own estimates (`diagnose_survey_scoring.py`'s
measures). Reported beside the latent model: today's PMEDM fitted to the
simulated tables (its MAP; §9 item 5 for its intervals).

**What it favours** (by construction, stated in every report): the truth
is a PMEDM allocation, so its block groups differ from each other the way
the PMEDM tilts them (in the tables' own cells), which favours today's PMEDM
in a head-to-head; and every truth record is in the latent model's support
(analysis finding 4 of `PLAN_latent.md`).

## 5. The real data

Stage 2 and C3 on 4701502's published tables; `(τ, c)` by B1. Scored on B2
against the published estimates and their standard errors: 90% and 50%
coverage of the published estimate and `|z|90` (the paper's measures, as
`diagnose_survey_scoring.py`), beside today's PMEDM on the same tables.
Households by size and the overlapping tables (household size against
household type's living-alone cells) are reported among the fitted cells,
where published, to show whether `λ = 1`'s pinned issues matter here.

## 6. Code

New code under `src/pmedm_vb/latent/` and `experiments/latent/`
(`assemble/`, `solvers/`, existing `data/` modules and `embed/` imported,
unchanged).

* **The truth's allocation:** read from today's PMEDM run on 4701502 (a
  file, produced by the existing `run_map.py`).
* **SBG's draw:** the systematic sample, SDR factors and raking of
  `calibration.draw_calibrated_replicates`, generalized to block-group and
  tract rows (step 5c's code is per zone).
* **The stage 2 driver** at block-group scale: step 4e's cut form on
  `area.py`'s inputs. Only step 2's engine (model version 2,
  `collapsed.py`) takes the nesting; model version 4–5's likelihood
  (`overdispersed.PairLikelihood`), its conditional moments, the cut form's
  fit and posterior (`free_shares.py`) and the realized MAP assume a zone
  per tract and refuse tract rows. They are extended to tracts holding
  several block groups (per-tract blocks of `B̃`, the gradient's and the
  conditioning's `[S⁻¹]` restricted to `D_b`'s rows, as `collapsed.py` does;
  derived in the build and checked against the regional layout, which must
  stay byte-identical).
* **C3 with tract rows** (derived here, to be checked in the build): under
  a diagonal `Σ`, a move within block group `b` changes the residuals of
  `b`'s rows and its tract's rows only, so the energy change stays local; the
  block backend's per-zone row groups become per-tract groups, and chains
  update the block groups of one tract in turn (tracts in parallel).
* **Scoring:** step 4c's interval statistics; `diagnose_survey_scoring.py`'s
  measures for the real data.

## 7. Checks (gate, before any run on ISAAC)

* SBG's draw: the replicate variance against a Monte Carlo of the survey
  (step 5c §4's check), for block-group and tract rows.
* The stage 2 driver: at `τ → 0` the block groups share `θ_P`'s
  composition; on fake data its posterior matches a direct Gaussian
  conditioning.
* C3 with tract rows: enumeration on a toy (two block groups in one tract,
  a tract row), as step 5's gate; the stored-state checks of step 5.

## 8. Decision rules (fixed before results)

* **SBG passes** (step 4c's bands for every class, households by size
  included; C3's mixing rule and agreement as step 5c) **and the real data's
  B2 scores are at least today's PMEDM's** (coverage of the published
  estimates and `|z|90`): the five test PUMAs next (step 2's), then
  statewide.
* **SBG passes, the real data does not beat today's PMEDM:** report; review
  the comparison before scaling.
* **SBG fails on some class:** report and review before the real data's
  C3 (stage 2's real-data scores are still reported).

## 9. For approval

1. The scope: 4701502, SBG and the real data, stage 2 then C3.
2. SBG's truth from today's PMEDM's allocation (§4), with its bias toward
   today's PMEDM stated.
3. The held-out split: B1 = B25044, B12001, B25040 (choosing `(τ, c)`);
   B2 = C17002, C24030, B15002 and the race-by-poverty tables (scoring).
   Proposed here; any split that keeps related tables on both sides works.
4. Today's PMEDM's settings for the truth and the comparison: `α` = 1
   (classic diagonal PMEDM, the setting with an HMC reference on 4701502)
   or the user's choice.
5. Today's PMEDM's intervals in the comparison: its MAP only (a point), or
   with draws (VB or HMC, `HANDOFF.md`'s methods).
6. `R` = 10 for SBG.
7. The decision rules in §8.
8. The step's entry in `PLAN_latent.md` (step 6 split: this step on one
   PUMA, then the test PUMAs, then statewide).

## 10. Compute

Not yet projected. The scale is about one region of the regional run (57
zones against 4–6, but `N_P` about a fifth of a region's), so stage 2 at
minutes to an hour per replicate and C3 at tens of minutes per replicate are
plausible (derived here, not measured); the build's benchmark sets it.

## 11. The inputs (2026-12-03)

`step6_inputs.py` on 4701502 (default set): every check passes. 24 tracts,
59 block groups, 7,960 rows (135 tract cells, 80 block-group cells, each
block-group cell's column equal to the tract cell's of the same name); the
held-out tables 104 cells at each level; `T`'s rows equal `X` and the
held-out `X` for the PUMA's records; `Σ_b N_b` = 43,089 against `N` =
43,375 (0.993); one block group with `N_b = 0` (470930058103); group
quarters 680 published by tract against 966 by PUMS weights. Today's
PMEDM (`α` = 1, zero-count floor) converged in 8 iterations (max `|z|`
9.10). Its block-group totals differ from `N_b` by −20% to +23% (median
+3.7%) and it places 11.9 units on the block group with `N_b = 0`; SBG takes
`N_b` for the totals and `W` only for each block group's composition (§4),
so neither enters the truth.

## 12. The build's choices (version 4, 2026-12-03)

Settled with the user before the stage 2 driver:

1. **`N_A`** is the published sum of the block-group totals `Σ_b x_b`
   (43,089 on 4701502's real data), not the PUMS weight total (43,375).
   For SBG it is the truth's `Σ_b N_b`, which the raked survey's household
   and group-quarters totals equal. The totals module's conditioning on
   `Σ_b N_b = N_A` then leaves the means at `x` and projects their
   covariance onto the constraint; `N_A` is held fixed (its own uncertainty
   is not carried). **Today's PMEDM is refitted with the same total**
   (`N = Σ_b N_b`, `step6_inputs.py`; `build_puma`'s `N` replaced in a copy of
   the problem, `assemble/` and `solvers/` unchanged), so both methods share
   one total in the comparison and SBG's truth comes from that fit.
2. **Each block group's total, `x_b`,** = its households (B25003) plus its
   share of the tract's group quarters (B26001, split by households,
   `area.py`'s rule). **Its variance** is the household total's own: SBG's
   from the 80 replicates of the total; the real data's from the published
   B25003_001 margin of error (`(MOE/1.645)²`). It is not the sum of the
   leaves' variances, which leaves out their covariance. Group quarters:
   `share_b²` times the tract's variance, with covariance `share_b share_b'`
   between block groups of a tract. The driver reports, per block group,
   the total's variance against the leaves' sum (the real data's from the
   cached tables, no API call).
3. **Tract functionals** (the tract-only held-out tables, and tract cells
   generally) are the sums of the block groups' allocations. A tract's block
   groups are drawn jointly, per functional, with their conditional
   covariance given `Y` (derived here:
   `Cov(f_b, f_b' | Y, s) = δ_bb' c_b Var_{p_b}(g) − c_b c_b' κ_b'E'D_b'[S⁻¹]_tt D_b'E κ_b'`;
   checked against dense conditioning on the toy before use). A tract's
   value in each draw is the sum of its block groups' drawn values.
4. **Classes:** step 4c's at block-group scale: fitted (the default set's
   cells), B1 and B2 (§9 item 3), rare, joint, households by size, the
   block-group totals.

## 13. The covariance check (version 5, 2026-12-03)

**Why.** `λ = 1`'s diagonal `Σ` counts correlated estimates as independent
evidence: the leaves of a table whose total is known more precisely than
their variances' sum implies (a negative covariance overstates the
information about the table's composition, about twofold for two cells;
derived here), tables that overlap, and a tract cell beside the same cell of
its block groups. Two corrections are checked before the stage 2 driver
(a third, replacing a leaf by the table's total, is dropped: it skews the
altered leaf).

* **A. Tract-tapered replicate covariance:** `Σ = D + (1 − α)(4/80) LL'`, the
  low-rank term kept between rows of one tract (its rows and its block
  groups'), `Sigma`'s `groups` and today's PMEDM's `taper="tract"`. At
  PUMA scale a small `α` did not suit the primal problem (it did the dual's,
  with a separate regularizing term); this asks whether it does at
  block-group scale.
* **B. Maximum-determinant table covariance** (derived here; the
  determinant-maximization setting of Vandenberghe, Boyd and Wu 1998, from
  memory): per area and table, with leaves of variances `v` and the table's
  published aggregates (total, subtotals; rows `a_j` of `A`) of variances
  `v_A`, `Σ_t` maximizes `log det` subject to `diag Σ_t = v` and
  `a_j'Σ_t a_j = v_A,j`. Its optimality conditions give
  `Σ_t⁻¹ = diag(μ) + A' diag(ν) A`: the leaves and the aggregates as
  independent observations of variances `1/μ`, `1/ν`, chosen so the implied
  variances are the published ones (the `all` set with a diagonal `Σ` is
  this form with `μ = 1/v`, `ν = 1/v_A`, hence its double counting). Solved
  by Newton on the convex dual
  `−log det(diag μ + A'diag(ν)A) + μ'v + ν'v_A`. It leaves the overlaps
  between tables; it may be infeasible where published variances are
  rounded or modelled (zero cells).

**The check** (no fitting): `e'Σ⁻¹e / dim`, `e` the survey error against the
truth (step 5c §8's direct check), overall, by level and by table (each
table's marginal block of `Σ`), with and without `ω² I`.

1. **SBG**, 3 replicates: `λ = 1`; A at `α ∈ {0.01, 0.1, 0.25, 0.5, 1}`; B
   with the aggregates' variances from the replicates. `draw_survey`
   returns its replicate deviations.
2. **The real data** (4701502, cached tables only): whether each `all`-set
   subtotal is a sum of default leaves; the share of (area, table) pairs for
   which B is feasible; whether replicate deviations exist for every default
   table at both levels; whether the tract estimates equal the sums of their
   block groups' for the cells published at both levels.
3. **Decision:** `Σ` for stage 2 chosen from 1–2 and brought to the user
   before the driver.

## 14. The covariance check, amended (version 6, 2026-12-03)

**The nesting.** `constraints.default_tables` and `assemble/hierarchy.py`
record that a tract's estimate is the sum of its block groups' estimates,
replicate by replicate, for the six core tables; at `λ = 1` each core tract
total is counted twice. `hierarchy.py` removes the duplicate in the dual
(today's PMEDM, `hierarchy="tract"`). Item 2 of §13 checks the additivity on
4701502.

**B across levels** (derived here). Per tract and table, the variables are
the leaves `x`: the block groups' leaf cells of a core table, the tract's of
a tract-only table. Every other row is an aggregate `a_j'x`: a block group's
subtotal, a tract cell of a core table (its block groups' cell summed), a
tract subtotal. The maximum-determinant `Σ_x` (§13) matches every leaf's and
every aggregate's variance. Published subtotals that are not the sums of
their children (`TreeLine.additive` false, `B23001`'s 65-and-over groups),
and those above them, are left out; an aggregate equal to a leaf or to
another aggregate is kept once.

**The diagonal form** (derived here). With `y = Kx` the rows (leaves and
aggregates) and `Σ_s = diag(1/μ on leaf rows, 1/ν on aggregate rows)`,
`K'Σ_s⁻¹K = Σ_x⁻¹`, and by Woodbury `K'(Σ_s + KCK')⁻¹K = (Σ_x + C)⁻¹` with
determinants differing by a constant, for any `C`. So the `all` set's rows
with the diagonal `Σ_s` give the proper likelihood up to a constant, the
model's realization included, wherever `Y`, the mean and the realization
respect the aggregation (the tract cells share the block-group cells' base
columns; a subtotal's column is its leaves'). B is then `λ = 1`'s code path
with other variances. It fails where `ν_j < 0` (or `μ_k < 0`): the parts of
an aggregate correlated positively. Targets: from
`Σ_0 = diag(v − s) + (4/80) LL'` (`v` the floored variance, `s` its
replicate part), which matches every leaf and aggregate and makes B feasible
wherever `Σ_0` is nonsingular; with `ω²`, `ω²` on each leaf (`|a| ω²` on an
aggregate).

**Measures.** For each `Σ`, with `e` the survey error against the truth:
`e'Σ⁻¹e / dim` (§13), and the **score ratio**
`(a'Σ⁻¹e)² / (a'Σ⁻¹a)` over directions `a = K a_x`: each leaf, and each
area's table total. It averages 1 where `Σ` carries the right information
in that direction, above 1 where it overstates it. The direct check alone
cannot see double counting: for a diagonal `Σ` with the right variances
`E[e'Σ⁻¹e] = tr(Σ⁻¹Σ_true) = dim` whatever the correlations (derived here).
By table, level and family; with and without `ω²`.

**Arms** on SBG (3 replicates, one survey per replicate, every set estimated
from it): default set at `λ = 1`; A on the default set at
`α ∈ {0.01, 0.1, 0.25, 0.5, 1}`; the `all` set at `λ = 1` (the unweighted
double counting); B (the `all` set reweighted), its direct check computed in
the stacked form and over the leaves, which must agree.

**The real data** (§13 item 2) adds B's reweighting on the published
replicates: convergence, `ν < 0` and `μ < 0` counts, the reweighted
variances against the published by table and level, and each total's
variance against its leaves' sum.

## 15. The first check, and the second (version 7, 2026-12-03)

**Results of the first check** (SBG, 3 replicates; the real 4701502).

* The tract rows of the six core tables equal the sums of their block
  groups' rows exactly, in the estimate and in every replicate; every
  subtotal equals the sum of its leaves likewise.
* `λ = 1` on the default set: `e'Σ⁻¹e / dim` = 1.01 (the variances are
  right); score ratios (without `ω²`): leaves of the tract-only tables 1.01,
  block-group leaves 1.61, table totals 3.09 (block group) and 3.80 (tract):
  the information is overstated where rows duplicate (the tract rows) and
  along totals.
* A: at `α` = 0.01 the direct check is 37, the score ratios 58–134; it does
  not improve on `λ = 1` at any `α`.
* B (the `all` set reweighted): direct check 3.0 (stacked and over the
  leaves alike), score ratios 8.1 (block-group leaves), 5.1 and 3.5
  (totals). On the real replicates 4,023 of 8,079 aggregates have `ν < 0`
  and 30 leaves `μ ≤ 0`; not usable as built.
* Within-table covariance differs in sign by table (aggregate variance over
  its leaves' sum, real data, medians): B01001 1.26 (block group), B19001
  0.66, B25003 0.77 (tract), B17024 0.84.
* **Zero cells** (the user): a zero leaf and a zero subtotal carry the same
  modelled variance although the subtotal is the leaves' sum, a known
  inconsistency of the published MOEs. Merging each area's zeros in a table
  into one cell (`assemble/rollup.py`'s `"prunedleaves"`, today's PMEDM's
  roll-up) removes it: a set of zero cells says only that no sampled unit
  fell in their union (derived here). It does not address overlapping
  tables.

**The second check** (approved 2026-12-03), on the same SBG replicates:

1. `default_noT_l1`: the default set at `λ = 1` without the core tables'
   tract rows (their information is the block groups'; under a diagonal
   `Σ` the block groups carry each tract total at `Σ_b v_b`).
2. The pruned cells (each area's leaves by `"prunedleaves"` on its own
   estimates, the core tract rows left out): `λ = 1` over the cells, and B
   with each area's nonzero subtotals as aggregates; on the real replicates
   too.
3. Per row, `e²/v` by set, kind (leaf, merged zero cell, subtotal, tract
   aggregate), table and whether the estimate is zero; on the real data, a
   scan for lines of different tables with the same estimate and replicate
   deviations.

If 1 brings the score ratios near 1, the fit needs no engine change; if only
2 does, the engine is generalized to per-area cells (each block group's rows
its own aggregation of the base cells).

## 16. The second check, and the third (version 8, 2026-12-03)

**Results of the second check** (SBG, 3 replicates; the real 4701502). The
score ratio along one direction is `χ²₁` where `Σ` is right: mean 1, median
0.455. The log pools means, the per-table summary medians.

* `default_noT_l1` (the core tables' tract rows left out): direct check
  0.99; mean score ratios: block-group leaves 1.61 → 1.00, tract-only leaves
  1.01, totals 3.09 → 1.82 (block group), 3.80 → 3.08 (tract). The tract
  rows' double counting is gone; the totals remain overstated.
* The pruned cells are rejected: `pruned_l1` 1.43, 1.20, 3.72, 7.53 and
  `pruned_B` 20.9, 1.21, 3.08, 6.02 (same order). In SBG a zero estimate's
  error is its cell's true count; a merged zero cell's error is its members'
  summed, its variance one sampled unit's, `(1 − π)/π²` = 56: `e²/v` mean
  4.07, 90th percentile 10.3 (block group). No engine change for per-area
  cells.
* By table (`default_noT_l1`, median ratios against 0.455): information
  overstated along the totals of B01001 (4.23 block group, 12.3 tract),
  B17024 (2.39), B03002 (1.42 tract); variance overstated along those of
  B25003 (0.03), B08301 (0.07, 0.10), B19001 (0.33 block group). Removing
  the tract rows halves B08301's tract-total information (0.20 → 0.10): the
  default set has no totals, so a total's variance is its leaves' summed.
  From SBG's design (derived here, not tested): the sample is systematic in
  block-group order, so a block group's sampled households are nearly fixed
  (B25003's owners and renters nearly cancel); a sampled household adds to
  several person cells (B01001's leaves covary positively).
* Zero leaves (default set): `e²/v` median 0.02, largest 129: the floor is
  too large for most and too small for a few. Open.
* **Identities between tables** (real data, same estimate and replicate
  deviations): B01001 and B03002 totals (population) in 58 of 58 block
  groups; B19001 and B25003 totals (households) in 58 of 58; B08301 and
  C24010 totals in 36 of 58. Other pairs in at most 3 block groups each.
  Each table's leaves carry its total, so the default set fits the
  population twice and the households twice (three times with stage 2's
  totals module); a per-table direction cannot see it.
* **The tract MOEs** (the user): with the leaves' variances alone, a tract
  cell's variance is `Σ_b Var(e_b)`; the published tract variance adds
  `Σ_{b≠b'} Cov(e_b, e_b')`, one number per tract and cell. Given the
  replicates it is redundant; to a `Σ` built from variances it is new.
  Leaving the tract rows out at `λ = 1` loses it; keeping them counts the
  estimate twice instead of using it.

**The third check** (approved 2026-12-03), on SBG (3 replicates) and the
real data. Observed: the default set's leaves (block-group leaves of the
core tables, tract leaves of the tract-only tables), never the core tract
rows. `Σ_x` per (tract, table) by B (§13), the leaves' targets their own
variances, the aggregates':

1. `noT_Btotal`: each block group's table total and each tract's, each at
   the total's own variance (the `all` set's total row, not the leaves'
   floors summed).
2. `noT_Btract`: as 1, and each core tract cell (the sum of its block
   groups' cells) at the published tract variance: the tract MOEs set the
   cross-block-group covariance.
3. `_dedup` of each: composition only (`Σ_x + τ UU'`, `τ → ∞`, `U` the
   area totals; precision `P − PU(U'PU)⁻¹U'P`) for B03002 (its total is
   B01001's) and B19001 (B25003's; in stage 2 B25003's total moves to the
   totals module and B25003 becomes composition only as well).
4. `default_noT_l1` for reference; each arm with and without `ω²`.

Measures: the direct check (dimension: the precision's rank) and the score
ratios by family, as before, plus a **shared-total** direction per block
group and tract (B01001 + B03002 leaves; B19001 + B25003), and per tract and
table each arm's stated tract-total variance against the tract total's own.
On the real data and SBG: each core tract cell's variance against its block
groups' summed, and each table total's against its leaves' summed, by table
and level (does SBG's covariance resemble the ACS's); B with totals and
tract cells on the real variances: convergence and signs. Tables whose
default leaves do not sum to the published total are reported and left
without total targets.

If `noT_Btract_dedup` keeps the leaves near 1 and brings the totals, the
shared totals and the tract cells near calibration, it is stage 2's `Σ`; if
the tract cells break B (as in `all_B`), `noT_Btotal_dedup`, with what the
real ratio says it loses. Either way the realized MAP is extended to dense
per-tract `Σ` blocks (today it refuses all but a diagonal).

## 17. The third check, and the fourth (version 9, 2026-12-03)

**Results of the third check** (SBG, 3 replicates; the real 4701502).
Median score ratios against 0.455 unless marked.

* All default leaves sum to the published totals (no table left without
  total targets).
* B with totals is feasible on the real variances: 208 of 216 groups
  converged (`noT_Btract` 210); every group meets its targets within
  `2.5·10⁻⁷` relative; 213 aggregates with `ν < 0`, 7 groups with some
  `μ ≤ 0` (`P` stays positive definite; the diagonal stacked form is not
  used). SBG: 636–638 of 648.
* With totals, each tract total's stated variance equals its own (ratio 1.0;
  `λ = 1` without totals: 1.3–2.7, B25003 15.5, B19001 35.3). The tract
  MOEs' information on the totals is kept.
* Totals fix the household tables: B25003's total 0.03 → 0.29 (block group),
  0.39 (tract); B19001's tract total 0.81 → 0.40; the B19001 + B25003 shared
  total 0.29–0.44. Composition only lowers the shared block-group total from
  1.71 to 1.09.
* The tract cells are rejected: leaves 1.01 → 1.18, block-group totals 1.56
  → 2.19 (means, against `noT_Btotal_dedup`), `ν < 0` three times as often.
  A nonzero tract cell's variance over its block groups' summed: median
  0.92–0.97 (real), 0.95–1.00 (SBG); little cross-block-group covariance.
  A zero tract cell: 0.50 (p10 0.25–0.33), one floor against one per block
  group, the zero-floor inconsistency across geography.
* B01001 stays overstated with its total at its own variance:
  `noT_Btotal_dedup` 3.92 (block group), 10.17 (tract); the shared total
  with B03002 the same; B17024 2.46. A matched total variance with an
  overstated score: the cause is not the total's variance. Candidates (not
  tested): (a) each cell's variance estimated from its own survey, so a cell
  estimated low gets a small variance and a large weight and the weighted
  errors are not centred, more so with many small cells; (b) covariance
  within B01001 the totals miss.
* SBG against the real data, a table total's variance over its leaves'
  summed (block group): B01001 0.69 vs 1.72, B03002 0.64 vs 0.93, B08301
  0.73 vs 1.01, B19001 0.04 vs 0.67, B25003 0.10 vs 0.93, C24010 0.77 vs
  1.29. SBG's household totals are far more precise than the ACS's and
  B01001's covariance has the other sign; `Σ` tuned on SBG's totals does not
  transfer directly. SBG's design is the user's decision; no change yet.

**The fourth check** (approved 2026-12-03), on the same SBG replicates (the
first survey of each the third check's, so its arms reproduce), scored on
that survey's error:

1. A second, independent survey of the same truth; the variances (and B's
   targets) from it, independent of the errors scored. Arms `noT_l1` and
   `noT_Btotal_dedup`, each with its own survey's variances and the second's
   (`_indep`); with and without `ω²`. If B01001's ratios fall to about
   0.455 with the second's, (a) holds and the remedy is in the variance
   model, brought to the user before any build.
2. B01001's sex subtotals (the `all` set's, at their own variances) as
   further B targets, `noT_Btotal_dedup_sex`, with either survey's
   variances: read only if 1 does not explain it. Built in the same run.
3. The signed score `a'Σ⁻¹e / √(a'Σ⁻¹a)` per direction, its mean by table:
   0 where the weighted errors are centred.

## 18. The fourth check, and the fifth (version 10, 2026-12-03)

**Results of the fourth check** (SBG, 3 replicates; the first survey of
each the third check's, its arms reproduced to the printed digits). Median
score ratios against 0.455; `z` the signed score.

* With the variances of an independent survey of the same truth
  (`noT_Btotal_dedup_indep`), B01001's total 0.43 (block group), 0.38
  (tract), mean `z` 0.00, 0.03; the B01001 + B03002 shared total the same;
  B17024 0.39. With the survey's own variances: 3.92, 10.17, mean `z`
  −2.04, −3.07. Every table's mean `z` within ±0.13 with independent
  variances; −3.7 to +0.2 with its own.
* The overstatement along the totals is the variances' dependence on their
  own estimates: a cell estimated below its truth gets a small variance and
  a large weight, the weighted errors are biased low. Not covariance.
* B01001's sex subtotals (23 default leaves each, exact) change nothing
  (3.92 → 4.06, 10.17 → 9.82; 0.43 → 0.47, 0.38 → 0.45 independent):
  dropped.
* With independent variances the leaves' mean ratio is 0.92, the totals'
  0.63–0.95, the direct check 0.89: variance somewhat overstated (B08301
  0.13, B25003 0.27). Totals still matter: B25003's total 0.27 against 0.03
  at `λ = 1`.
* `Σ`'s structure: `noT_Btotal_dedup`. The published MOEs come from the
  sample that gives the estimates, so the real data behave as the arms with
  their own variances.

**Literature** (looked up 2026-12-03). Generalized variance functions
(GVFs) model an estimate's variance as a function of the estimate; a common
form relates the relative variance to its inverse, `v = aY + bY²` (Wolter,
*Introduction to Variance Estimation*, as cited by Cho 2013, BLS; Wolter
not read). The ACS publishes table MOEs from successive difference
replicates and gives design factors for PUMS users (ACS PUMS handbook 2021,
ch. 5). Fay–Herriot models commonly smooth the direct variances (You 2021,
*Survey Methodology* 47(2)); counts and their variances are also modelled
jointly (BLS / arXiv 2210.14366). That an outlying direct estimate from a
small sample also has a small estimated variance is stated in a University
of Washington technical report (no. 583, 2011; seen through a search
summary, not read). No formal derivation of the resulting bias of
inverse-variance weighting was found; the evidence here is SBG's.

**The variance function.** Per table, level and series (the default
leaves; the table totals): `f(Y) = aY + bY²`, `a, b ≥ 0`, by nonnegative
least squares of `v̂/Ŷ` on `(1, Ŷ)` over the series' nonzero estimates.

**The fifth check** (approved 2026-12-03), on the same SBG replicates and
first survey, `noT_Btotal_dedup` with and without `ω²`, the variances (and
B's targets) from:

1. `own`: survey 1's replicate variances (reference; the fourth check's);
2. `indep`: survey 2's (reference);
3. `gvf_est` (option 2): `f` fitted to survey 1's pairs at survey 1's
   estimates; a zero estimate keeps its floor (one sampled unit's
   variance);
4. `gvf_truth` (option 1's ceiling): the same `f` at `max(truth, 1)`.

Also, for SBG's survey 1 and for the published real data, `a`, `b` and the
fit's spread (median `|log(v̂/f(Ŷ))|`) per table, level and series.

**Rule** (at `ω² = 0`). Calibrated: every table's mean `z` within ±0.2 for
the totals and the shared totals, and the pooled median ratios within
0.3–0.6. If `gvf_est` is calibrated: option 2, a fixed `Σ` in stage 2. If
only `gvf_truth`: option 1, stage 2 alternating the fit and `f` at the
fitted mean, the driver comparing the realized fit with this ceiling. If
neither: the form is revisited (per-table design effects, zeros) and
brought back to the user.

Directions without information (a composition-only table's own totals,
`a'Σ⁻¹a` at rounding level) are left out of the summaries and the rule;
in §§16–17 they entered the pooled total medians as zeros (B03002 and
B19001 under `_dedup`), lowering them.

## 19. The fifth check, and the sixth (version 11, 2026-12-03)

**Results of the fifth check** (SBG, 3 replicates; `ω² = 0`; directions
without information left out).

* Option 2 is rejected: `gvf_est` leaves B01001's total at mean `z` −2.03
  (block group), −3.07 (tract), medians 3.99, 9.71, as `own` (−2.04,
  −3.07). The fitted functions are nearly linear (SBG's `b` ≈ 0): a cell
  estimated low still gets a small variance; the bias enters through `Ŷ`.
* Option 1's ceiling (`gvf_truth`): B01001's total mean `z` 0.04, 0.10,
  medians 0.49, 0.28; every table but B25003 within |mean `z`| ≤ 0.15
  (C24010's tract total the largest); pooled medians 0.37, 0.41 (leaves),
  0.50, 0.50 (totals).
* B25003 breaks B under both variance-function arms: 68–69 of its 72
  groups do not converge (relative gradient ~10⁹), every other table's
  65–72 converge (gradient ≤ 2·10⁻⁷). SBG's function for the household
  totals has `a` = 0.28 against 4.07 for B25003's leaves; with two leaves
  a total's variance cannot fall below `(√v_owner − √v_renter)²`, and
  `f`'s does (derived here). The B19001 + B25003 shared total's failure is
  B25003's. Read as an SBG artifact (block groups' household counts nearly
  fixed by the systematic sample in block-group order and the raking to the
  PUMA's households); real `a` 10.5 against 16.9.
* B08301 stays overstated in variance under every arm (totals 0.11–0.20):
  many zero leaves at the one-unit floor. Open.
* Variance functions, real against SBG (leaves, block group, `a`): B01001
  7.98 against 7.97; the other tables' real `a` two to four times SBG's;
  real `b` > 0 throughout, SBG's ≈ 0; household totals 10.5 against 0.28
  (block group), 3.87 against 0.20 (tract). The published variances scatter
  about `f` with median `|log(v̂/f)|` 0.3–0.5.

**Clipping** (derived here). For an aggregate over parts with variances
`v_j`, the feasible range of its variance is `[L, U]`,
`L = (max(0, √v_max − Σ_others √v_j))²`, `U = (Σ √v_j)²`. Each table
total's target (`ω²` included) is clipped into `[1.05 L, 0.95 U]`
(corrected in the build from the approved `[L + 0.05(U − L),
U − 0.05(U − L)]`: `U` grows as the square of the number of leaves, so
`0.05 U` alone exceeds a feasible own variance, B01001's for one): a block
group's against its leaves; a
tract's against its block groups' (clipped) totals, or its leaves where a
block group has several leaves and no total target, or for a tract-only
table. That this makes the targets jointly feasible is not proven;
convergence is reported. The leaves keep their variances; in stage 2 the
clip is part of each variance update.

**The sixth check** (approved 2026-12-03), on the same replicates and
surveys, `noT_Btotal_dedup` with and without `ω²`, every arm clipped:
`own`, `indep` (references; how often the clip binds), `gvf_truth_clip`.
On the real data, `f` fitted to the published pairs at the published
estimates (a zero estimate keeps its floored variance), clipped: per table
and level the targets clipped and the median factor moved, and B's
convergence.

**Rule.** If `gvf_truth_clip` meets §18's rule, option 1 is adopted and the
stage 2 driver's design (variances re-evaluated at the fitted mean and
clipped, `Σ` structured as `noT_Btotal_dedup`) is brought to the user;
otherwise it comes back to the user. SBG's household precision remains the
user's decision.

## 20. The sixth check, and the seventh (version 12, 2026-12-03)

**Results of the sixth check** (SBG, 3 replicates; `ω² = 0`; clip margin
`[1.05 L, 0.95 U]`).

* `gvf_truth_clip`: every table's mean `z` within ±0.15 (C24010's tract
  total 0.15; B01001 0.04, 0.10); pooled medians 0.37, 0.41 (leaves), 0.43,
  0.43 (totals); the shared totals 1.00, 0.85, from B19001 + B25003 (3.52,
  3.86; B25003's total the same; B01001 + B03002 0.49, 0.28). Not
  calibrated under §18's rule: B25003's information is overstated after
  clipping (why, not established).
* Clipping binds on B25003 only in SBG (132 of 177 block-group totals,
  median factor 4.8, largest 12.2; one B03002 total); never under `own` or
  `indep`. On the real data (`f` at the published estimates) 4 of 59
  B25003 block-group totals, by at most 1.14; B converges in 210 of 216
  groups, every group within `5·10⁻⁸`.

**SBG's household totals** (discussion with the user). The implicit
stratification of a systematic sample in geographic order is the ACS's own
(addresses arranged in each county by sampling-rate stratum and geography,
selected systematically; ACS Design and Methodology 2010, ch. 4), and
successive difference replication is built for it (Ash 2014, *Survey
Methodology* 40(1)); it stays. What SBG lacks is vacancy: the ACS samples
addresses, so a block group's sampled occupied units vary. Nonresponse
subsampling is left out by the user's choice. Vacancy will be drafted (§21)
after reading the ACS weighting chapter for the controls; rough estimate
(derived here): vacancy alone gives household totals `a ≈ 8r` (`r` the
vacancy rate), short of the real 10.5.

**The seventh check** (approved 2026-12-03), stage 2's structure, on the
same replicates and surveys:

* `Σ`: `noT_Btotal_dedup` with B25003 composition only too (B03002, B19001,
  B25003); the other tables' totals clipped as in §19.
* The totals module: per block group one observation of the household total
  (B25003's total), its error independent of the tables', its variance the
  arm's (`own`: survey 1's replicate variance; `indep`: survey 2's;
  `gvf_truth`: `f` for B25003's totals at `max(truth, 1)`), `+ ω²`.
* Scores: a family *household total*, `e/√v` per block group and
  `Σe/√Σv` per tract; the B19001 + B25003 shared total dropped; the direct
  check adds `Σ e²/v` over the block groups.
* Arms `own`, `indep`, `gvf_truth`, with and without `ω²`. Rule: §18's,
  the household family among the totals. If `gvf_truth` is calibrated,
  option 1 is adopted and the stage 2 driver's design is brought to the
  user; otherwise back to the user. Rerun after SBG's vacancy change.

**Nonresponse in the seventh check** (version 13, the user's choice,
2026-12-03). The user puts the response rate near 2/3 and asks that
nonresponse be treated as missing at random. Each unit of the 1-in-8
systematic sample responds independently with probability `ρ = 2/3`; the
nonrespondents are dropped and the respondents weighted `1/(πρ) = 12`
before raking; the zero floor is `(1 − πρ)/(πρ)² = 132`. Preferred to a
1-in-12 systematic sample, which keeps the respondents evenly spaced and so
removes the response's randomness. The replicate factors are those of the
selected units' positions in sampling order, a nonrespondent contributing
zero to every replicate: with factors over the respondents alone (the first
build, smoke test only), a block group's household count is treated as
nearly fixed and its variance missed (derived here; in the toy problem the
replicate variance of a block group's household total rose from about 1,300
to about 9,000, against `290 · (2/9) · 12² ≈ 9,300` for the binomial
count). How the ACS assigns replicate factors to nonrespondents and adjusts
for nonresponse is not verified here. `draw_survey` takes `response`
(default 1, which reproduces the earlier checks); only the seventh check
uses `2/3`.

## 21. The seventh check, and SBG with vacancy (version 14, 2026-12-03)

**Results of the seventh check** (SBG at response 2/3, 3 replicates;
`ω² = 0`). Response 66–67% of the selected units; the raking's `g` in
0.77–1.23.

* `gvf_truth`: every table's mean `z` within ±0.17 (C24010's tract total);
  the household totals' 0.01 (block group), −0.01 (tract); pooled medians
  0.23–0.50. Not calibrated under §18's rule, on the low side only: the
  block-group table totals 0.23 (B01001 0.36, C24010 0.29, B08301 0.13; B25003
  no longer among them) and the household totals by tract 0.28 (mean ratio
  0.98).
* `indep` fails the same way (0.25, 0.29): the low medians are SBG's
  replicate variances', not the variance function's. `own` keeps B01001's
  bias (`z` −2.34, −3.58).
* Direct check 0.84 (`gvf_truth`), 0.90 (`indep`), 0.93 (`own`).
* Clipping: 36 of 177 B25003 block-group totals under `gvf_truth`
  (composition only, so outside the scores); on the real data 4 of 59, at
  most 1.14; B converges in 211 of 216 groups.
* The household totals by tract (mean ratio near 1, median 0.28 in every
  arm): the variance right on average but not tract by tract; why, not
  established. One candidate (derived here, not tested): block groups'
  household errors negatively correlated within a tract under the
  systematic sample, so a tract's sum varies less than `Σv` says.

**Decision** (the user, 2026-12-03): option 1 adopted — `Σ` from the
variance function at the fitted mean, clipped, B25003 composition only and
the household totals module. The median shortfall is conservative and
shared by `indep`; B08301's zero floors and the tract household sums are
looked at again after the revision below.

**The ACS's housing-unit weighting** (ACS and PRCS Design and Methodology,
version 4.0, 20 December 2024, ch. 11 §11.7–11.11 and ch. 12; read for this
section):

* Noninterview adjustment (§11.9): cells are building type (single versus
  multi-unit) by tract, a cell with fewer than 10 interviews collapsed with
  the next tract; interviewed occupied units take the cell's factor,
  noninterviews 0, vacant units 1 ("it is assumed that all vacant units and
  deletes are properly identified in the field").
* 5-year model-assisted step (§11.11), after the noninterview adjustment:
  at tract level, generalized regression calibrates the weights so that the
  weighted housing units (interviews and field-determined ineligible units,
  vacant included) match the frame's counts, in tracts with at least 300
  housing-unit addresses, and, where the model passes, weighted
  administrative-record persons (age × sex, race/ethnicity) match their
  universe counts.
* Housing-unit control (§11.10): total housing units (occupied and vacant)
  per subcounty area (5-year: areas of at least 2,500 persons) to the
  Population Estimates Program's.
* Person weighting (§11.10): a three-way raking — household population per
  subcounty area; householders and partners, with "the estimate of
  households ... controlled to the estimate of occupied HUs" (the survey's
  own); race/Hispanic origin × sex × age (up to 156 cells) per weighting
  area. Households have no outside control.
* Replication (ch. 12): factors for every sampled housing unit in sort
  order; "the weighting adjustment process is repeated independently 80
  times", noninterview adjustment and controls included, with the full
  sample's collapsing. 5-year factors carry a tract-level finite population
  correction `√(1 − n/N)` on the deviation. A zero count's standard error is
  `√(K × average weight)`, 5-year `K` in {4, 8, 10, 14, 18, 22} by the
  area's population.

So (derived here) a published household count is the survey's own estimate
of occupied units: in a tract passing the frame criterion, the frame's
housing units less the estimated vacant ones, so its error is the vacant
estimate's; within the tract, block groups' counts move freely. SBG controls
households at the PUMA and has no vacant units, hence its near-fixed
household totals (`a` 0.28 against the real 10.5).

**SBG revised** (proposed; the rest of §4's design and §20's response
kept):

1. Vacant units: block group `b`'s `V_b` = the published B25002 vacant
   estimate, rounded (2020–2024 5-year; replicate files published for
   Tennessee at block group and tract, checked). The frame is the `N_b`
   households, the `V_b` vacant units and the group-quarters persons, sorted
   by tract, block group, at random.
2. Sample 1-in-8 systematic over the frame. Households and group-quarters
   persons respond with probability `ρ = 2/3` (§20); vacant units are always
   identified (the ACS's assumption).
3. Noninterview adjustment per tract (SBG has no building type): the
   responding households' weights times (responding + nonresponding
   households' weight) / (responding households' weight); a tract with
   fewer than 10 responding households collapsed with the next, the last
   with the previous (the ACS's footnote rule). Vacant units factor 1.
4. Tract frame counts: per tract with at least 300 housing units, the
   housing units' weights (responding households and vacant) ratio-adjusted
   to the tract's true housing units. The administrative-record part is
   left out.
5. Raking at the PUMA: housing units (true count), group-quarters persons
   and persons by sex × broad age as now; households to their own estimate
   after step 4 (the ACS's householders = occupied units), in place of the
   true household count.
6. Replicates: factors on every selected unit's position (§20), steps 3–5
   rerun per replicate with the full sample's collapsing.
7. A diagnostic: B25002's vacant count simulated alongside, its SBG variance
   function against the real data's; and the household totals' `a` in SBG
   against the real 10.5.

Rough expectation (derived here, not tested): a block group's household
count gains the vacant count's variance, about `8r` per household (`r` the
vacancy rate), and the response's, about `1/(πρ) − 1/π = 4`; at tract level
the noninterview adjustment removes the response's part. Still short of
10.5 if `r` is near 0.1: what else drives the real `a` is not established.

**Not adopted** (for the user): the 5-year finite population correction
(would scale SBG's variances by about `1 − 1/8`); the ACS's zero-count
standard error in place of SBG's floor (bears on B08301's zeros); the
administrative-record calibration; CAPI subsampling (the user's choice,
§20).

**Then**: rerun the seventh check under the revised SBG, the rule as before.

**Approved** by the user (2026-12-03), as drafted. Built as
`draw_survey_vacancy` (`latent/block_groups.py`; `draw_survey` unchanged),
`step6_vacancy_inputs.py` (B25002 for the PUMA's block groups and tracts,
run on a login node, written beside `step6_inputs`' outputs) and
`step6_household_check.py --vacancy` (with the household totals' and vacant
counts' variance functions, real against SBG). Every selected unit carries
its replicate factor, so §20's positions are no longer needed: the
nonrespondents enter each replicate's noninterview adjustment.

Toy check (scratch, 200 surveys of one fixed population; 12 block groups in
4 tracts, about 13% vacant, response 2/3): estimates unbiased; the
household totals' Monte Carlo variance over the mean replicate variance
0.81–1.04 by block group, 0.79–1.03 by tract; the vacant counts' 0.74–1.09.
Household `a`: 3.3–5.4 by block group, 0.7–1.7 by tract (with §20's survey
on the same population, 3.4–4.8 and 3.0–3.6: the tract noninterview
adjustment removes the response's part at tract level, as expected).

## 22. The seventh check with vacancy, CAPI subsampling and a household module per tract (version 15, 2026-12-04)

**Results of the seventh check under §21's SBG** (3 replicates, response
2/3; PUMA 4701502: 44,809 housing units, 2,400 vacant, 5.4%; 25 of 59
block groups publish no vacant units).

* Variance functions `aY + bY²`, SBG against the real data: household
  totals by block group `a` 2.9–3.1 against 10.5, by tract 0.44–0.59
  against 3.87; vacant counts by block group 7.3–7.7 against 20.7
  (`b` 0 against 0.15), by tract 7.0–7.9 against 18.0 (0.09). SBG's vacant
  `a` is a 1-in-8 sample's `1/π − 1 = 7` (derived here).
* The household totals by tract: median ratio 0.05, mean 0.16–0.30, in
  every arm. The module scores a tract by `Σe/√Σv`, its block groups
  independent; the tract noninterview adjustment and frame counts make a
  tract's households nearly fixed and its block groups move against each
  other (SBG's tract `a` about 0.5 against about 3 by block group). The real
  fits point the same way (3.87 against 10.5), with `b` terms not negligible
  at tract sizes; the real within-tract correlation not yet measured.
* Otherwise as §21: `gvf_truth` without bias (largest |mean `z`| 0.149);
  block-group totals' pooled median 0.21 (B08301 0.08); `own` keeps
  B01001's bias; B25003 clipped in 57 of 177 SBG block groups (composition
  only), 4 of 59 on the real data.

**How vacancy is determined and CAPI subsampled** (read for this section):

* ACS Design and Methodology v4.0 (2024), ch. 7 §7.2–7.3: mail returned
  undeliverable ("UAAs occur for many reasons, including ... vacant HUs")
  makes an address "eligible for the CAPI operations"; self-responses
  reporting a vacant address are coverage failures sent to telephone
  follow-up; in CAPI "a visit is needed to determine whether the HU exists
  and to determine the occupancy status", a vacant unit getting a "vacant
  interview" with a knowledgeable respondent. "Responding addresses are
  removed, and unmailable and UAA addresses are added back in to create
  the universe of addresses eligible for CAPI."
* Ch. 4 §4.4 and Table 4-4: CAPI is a systematic subsample "after sorting
  within county by CAPI sampling rate and geographic order"; mailable
  nonresponding addresses 1-in-3 by default (40% or 50% in tracts with low
  predicted completion), unmailable 2-in-3. "Because of the subsampling,
  CAPI cases generally have larger weights."
* Response rates (census.gov, Response Rates): housing units, Tennessee
  2020–2024 74.8, 87.3, 85.6, 85.6, 84.3 (mean 83.5); group-quarters
  persons, United States 2020–2024 47.2, 74.8, 81.2, 84.3, 80.6 (mean
  73.6). The rate counts all interviews after CAPI, weighted ("all eligible
  units in personal visit follow-up are given the appropriate weight").
* Mode (census.gov, "People and Households Represented in Each ACS Data
  Collection Mode"; weighted household estimates, 2010–2019 national 1-year
  data; the view read by the user, year not recorded, likely 2018 or 2019):
  internet 43.8%, mail 21.4%, telephone (TQA, counted with mail, ch. 7)
  about 0.7%, personal interview 34.1%.

**Parameters** (derived here, the 2010s national mode split carried to
Tennessee's 2020–2024 rate, an assumption): with `p_s` the occupied units'
self-response and `c` the CAPI completion, `p_s + (1 − p_s) c = 0.835` and
`(1 − p_s) c = 0.341 × 0.835`, so `p_s ≈ 0.55`, `c ≈ 0.63`. A vacant unit's
counts then carry `1/(π s) − 1 = 23` per unit at `s = 1/3` (real 20.7).

**SBG revised again** (proposed; §21 otherwise kept):

1. Occupied households self-respond with probability `p_s = 0.55`, at
   random. Vacant units never self-respond.
2. The CAPI universe: the households that did not self-respond and every
   vacant unit, in sampling order; a systematic 1-in-3 subsample (Table
   4-4's default; the raised rates for low-completion tracts left out),
   random start; the rest get weight 0 (the ACS's CAPI factor 0).
3. In CAPI, a household completes with probability `c = 0.63`; a vacant unit
   is always identified (§21's assumption, the ACS's).
4. Base weights `1/π`, times 3 in the CAPI subsample. Noninterview
   adjustment per tract cell (§21's rule) over the CAPI noninterviews only:
   interviewed households times (interviewed + noninterviewed households'
   weight) / (interviewed households' weight).
5. Group-quarters persons respond with probability 0.74 (the national
   2020–2024 mean), one cell, as §21.
6. Tract frame counts and raking as §21. Replicate factors on every first-
   phase selected unit; the CAPI subsample and the outcomes held fixed
   across replicates, the weighting steps rerun per replicate.
7. Zero-estimate floor at the expected interview rate
   `π_e = π (p_s + (1 − p_s) c / 3)` (about 0.081): `(1 − π_e)/π_e²`.

§20's flat response is retired with this (its 2/3 was well below the
published 84%).

**The household module per tract** (proposed): per tract, its block
groups' household totals (B25003's) as the leaves, each at its own variance,
and the tract's household total at its own as the aggregate: B (maximum
determinant) per tract, the tract target clipped into `[1.05 L, 0.95 U]` of
its feasible range (§19). In stage 2 this adds the published tract MOE. The
scores: each block group's `e/√v`, each tract's `Σe/√(1'Σ1)`; the direct
check `e'Σ⁻¹e` per tract. A real-data diagnostic alongside: per tract, the
published tract variance over the sum of its block groups', for the
household totals and the vacant counts.

**The eighth check**: the seventh's arms and rule, under this SBG, with the
household module per tract; the variance functions of the household totals
and vacant counts against the real ones again.

**Approved** by the user (2026-12-04), as drafted. Built as
`draw_survey_capi` (`latent/block_groups.py`; §21's weighting moved into a
shared helper, `draw_survey_vacancy`'s output on a toy unchanged to the
last digit), `household_module` (`latent/table_covariance.py`) and
`step6_household_check.py --capi --tract-module` (with
`household_tract_ratio.csv`: per tract, the total's variance over its block
groups' summed, real and SBG).

Toy check (scratch, 300 surveys of §21's toy population): estimates
unbiased; vacant counts' `a` 13.5–23.9 (derived 23); household `a` 4.3–7.3
by block group, 2.0–4.6 by tract. The replicate variances now overstate:
Monte Carlo over mean replicate variance 0.55–0.83 for block-group
household totals, 0.74–1.00 by tract, 0.59–0.85 for vacant counts. With the
CAPI subsample switched off (rate 1) they return to 0.74–1.08, as in §21:
the overstatement comes with the systematic 1-in-3 subsample. A likely
reason (derived here, not tested): the replicate factors follow the
first-phase positions (as the ACS's, ch. 12), so neighbours alternate
between weight 0 and 3/π and the successive differences read the evenly
spaced subsample as if it were random. Whether the ACS's published
variances carry the same is not established. The eighth check measures it
on the PUMA (the `own` and `indep` arms against the truth).

## 23. The eighth check, and the household gap recorded (version 16, 2026-12-04)

**Results of the eighth check** (§22's SBG, 3 replicates, household module
per tract; `ω² = 0` unless said).

* Variance functions `aY + bY²`, SBG against the real data: vacant counts
  `a` 22.6–22.9 by block group (real 20.7, `b` 0.15), 21.2–22.6 by tract
  (18.0, 0.09); household totals 6.1–6.4 by block group (10.5, 0.005),
  1.4–1.7 by tract (3.87, 0.003). At the PUMA's mean sizes (derived here
  from the fits) SBG's variance is about 0.84 of the real for vacant counts
  by block group (about 41 units), 0.8 by tract (about 100), 0.45 for
  household totals by block group (about 716) and 0.16 by tract (about
  1,760). SBG has no `b` term.
* Per tract, the household total's variance over its block groups' summed
  (quantiles 10/25/50/75/90%): SBG 0.02, 0.11, 0.24, 0.44, 0.61; real 0.46,
  0.54, 0.72, 0.86, 0.90. Vacant counts: SBG 0.50–1.0 (median 0.9), real
  0.83–1.0 (median 1.0).
* Bias: under `gvf_truth` every |mean `z`| ≤ 0.14 except the household
  totals by tract, −0.21 (about two standard errors over 66 tract scores;
  noise not ruled out). `own` keeps B01001's bias (shared totals' `z` −3.58,
  −5.14).
* The household totals by block group: mean ratio 0.55–0.61 in every arm,
  median 0.24–0.28; median over mean about 0.43, near `χ²₁`'s 0.455. So the
  replicate variances overstate them uniformly, by about 1.7×: §22's toy
  finding confirmed on the PUMA. By tract the module works for the
  replicate arms (medians `own` 0.35, `indep` 0.48; mean 0.88, 0.81;
  seventh check 0.05). Under `gvf_truth` median 0.16, mean 0.65: SBG's
  tract household variance follows its vacant count, which a function of the
  household count does not see.
* Medians otherwise (`gvf_truth`): leaves 0.33, 0.35; shared totals 0.55,
  0.49; block-group table totals 0.20 (B08301 0.07, C24010 0.24, B01001
  0.55), tract 0.36. No arm calibrated under §18's rule (`gvf_truth`:
  largest |mean `z`| 0.21, medians 0.16–0.55).
* Direct check 1.04 (`gvf_truth`), 1.32 (`indep`), 1.19 (`own`); §21's 0.84
  for `gvf_truth`.
* Clipping: B25003 in 26 of 177 SBG block groups under `gvf_truth`
  (composition only), 4 of 59 on the real data. The household module
  converged in 20–22 of 22 tracts per arm, none clipped; the unconverged
  tracts' gradients to be read from `household_module.csv`.

**The real housing units by tract** (B25002, the PUMA's replicate
variances; medians): housing units' variance over occupied units' 1.00 by
block group, 0.98 by tract; vacant over occupied 0.07, 0.17; housing units'
variance over their estimate 11.9, 7.3; no tract with zero variance. So a
real tract's housing units are not held to the frame, and its household
variance is nearly all theirs, little of it the vacant units'. In SBG the
vacant units carry most of it (about 0.8, derived here from the fits).

**What follows the frame step in the ACS** (Design and Methodology v4.0,
ch. 11, re-read for this section): the 5-year step calibrates "interview or
field-determined ineligible" housing units, deletes included, to the
tract's frame count of addresses (Tables 11-8, 11-9), then "the multiyear
weighting mirrors the single-year weighting, picking up again at the HPF
step": the subcounty housing-unit control, the person raking, and the
householder factor (an occupied unit's weight times its householder's
person post-stratification factor, so "the housing unit weight is equal to
the person weight of the householder"). The total housing units' departure
from the controls is given only by county ("typically within a tenth of a
percent"). Which of these makes the real tract variance is not established;
deletes alone would need about 30% of addresses at a vacant unit's variance
per unit (derived here; the PUMA's delete rate unknown).

**Toy, without the frame step** (scratch, 300 surveys of §21's toy
population, §22's design): the tract housing units' Monte Carlo variance
per unit 0.65–0.71 (0.12–0.17 with the step), the households' 2.6–5.1
(2.0–4.6); but their replicate variances about 9–11 per household (about
3–5), so Monte Carlo over replicate variance 0.23–0.48 by tract (0.74–1.00)
and 0.43–0.71 by block group (0.55–0.83). Without the frame step re-run per
replicate, the CAPI subsample's 0 and 3× weights reach every replicate's
tract total. The replicate variance then resembles the published one (about
9.5 per household at the PUMA's mean tract size, derived here from the real
fit; a different population). One reading, derived here and not
established: the published tract household variances overstate the actual
error in the same way, if the ACS's steps after the frame count undo its
effect on the replicates; a `Σ` built from them would then be conservative
there.

**Decision** (the user, 2026-12-04): option 2. SBG keeps §22's design,
tract frame step included (the ACS's documented mechanism); deletes, the
ACS's person raking and the householder factor are not modelled. The gap
is recorded: SBG cannot check the household variance function by tract.
Stage 2 takes the household variances from the published data through the
real variance function; the per-tract module's mechanics pass under the
replicate arms. The replicate variances' overstatement is left uncorrected
(conservative; whether the ACS's carry it is not established).

**Open**: B08301's zero floors (the ACS's zero-count standard error a
candidate); the module's unconverged tracts.

**Next**: the stage 2 driver design, drafted for approval: `Σ` =
`noT_Btotal_dedup`, the variance function at the fitted mean, clipped;
B25003 composition only with the household module per tract (block-group
and tract household totals at the real variance function); `N_A` the
published sum; tract functionals drawn jointly within a tract; step 4c's
classes at block-group scale.

## 24. The stage 2 driver (version 17, 2026-12-04)

Stage 2 (the cut form, FScut) at block-group scale on §23's settled `Σ`.
What exists: `tract_shares.py` (version 2's build) extends the cut form's
likelihood, gradient, conditional moments, posterior draws and realized MAP
to tract rows, with `Σ` **diagonal**; `free_shares.cut_totals` takes a full
covariance for the totals module. What changes is `Σ`, the totals module's
covariance, the variance updates and the tract functionals' joint draws.

1. **Observed rows**: the default set's leaves (`row_structure`'s leaves:
   each block group's leaf cells; the leaves of tables published by tract
   only). Subtotals and the core tract rows are not observed (`noT`); the
   table totals enter only as B's targets (`Btotal`), from the `all` set's
   published totals as in the checks.
2. **`Σ` on the leaves**, per group (tract, table), from B (§§16–19):
   leaf targets `f_leaves(max(m̂, 1))`, each table total's
   `f_totals(max(m̂_total, 1))` clipped into `[1.05 L, 0.95 U]`, `ω²` added
   to the targets as in the checks; B03002, B19001 and B25003 composition
   only. `f = aY + bY²` per table, level and series, fitted once: to the
   published pairs (real data) or to the survey's replicate pairs (SBG),
   as `fit_series`. `m̂` the fitted mean (item 5).
3. **The engine with a dense `Σ` per tract.** `TractShareLikelihood` and
   the realized MAP take `Σ_t` (the tract's groups, block diagonal, dense
   within a group) in place of `diag(d_t)`: the tract block
   `B_t = Σ_t + Σ_{b∈t} c_b E_b V_b E_b'` and the realized MAP's per-tract
   Newton are already dense, so only `Σ_t`'s source changes. A
   composition-only table's infinite variance along its totals is carried
   as `Σ_x + κ UU'`, `κ` large and finite (proposed `10⁴` times the
   total's own variance target; derived here: the likelihood's dependence
   on `κ` is `O(1/κ)` and a constant), checked insensitive at `κ × 10`.
   The diagonal path stays byte-identical (a gate check).
4. **The totals module**: `x_b` as §12 (households plus the tract's group
   quarters split); its covariance the household module per tract (§22):
   B over the tract's block-group household totals at
   `f_households,bg(max(x̂_b, 1))` with the tract total at
   `f_households,tract`, clipped, plus §12's group-quarters terms. Then
   `cut_totals(x, Sx, N_A)` unchanged. Block groups with `N_b = 0` left
   out, as §3.
5. **Option 1's alternation**: start at `m̂⁰ = max(Y, 1)` (the published
   or survey values; `x̂⁰ = x`); fit (the totals module, then `U`'s MAP
   given its mean); set `m̂` to the fitted mean of every published row
   (and `x̂` to the module's mean), recompute `Σ` and `Sx` (item 2, 4),
   refit from the previous `U`. Stop when every variance target moves by
   less than 1% or after 5 rounds; the rounds and the largest change
   reported. `(τ, c)` chosen per §3 with the alternation inside each grid
   point.
6. **Tract functionals drawn jointly** (§12 item 3, not yet built): a
   tract's block groups per functional with the conditional covariance
   given `Y` (§12's formula), checked against dense conditioning on the
   toy; a tract's value the sum.
7. **The ceiling (SBG only)**: each replicate also fitted with `Σ` at the
   truth (`f` at `max(truth, 1)`, no alternation), reported beside the
   realized fit, as §18 set out.
8. **Today's PMEDM** unchanged (its own diagonal `Σ`), as §4–5.
9. **Outputs per replicate** (SBG) and for the real data: the fit, the
   alternation's trace, B's convergence and clips per round, the totals
   module, the draws' scores (§4–5 classes and measures).

**Gate** (added to §7): the dense path with `Σ_t = diag(d_t)` reproduces
the diagonal engine; a toy with a dense `Σ_t` against direct Gaussian
conditioning; the `κ` check; the joint tract draws against dense
conditioning.

**For the user**: (a) `ω²` kept as the model's term (step 5c), the checks
having measured survey error only (proposed); (b) the alternation's start
at the published values, or at today's PMEDM's fitted values; (c) `κ` as
item 3, or an exact projection (more code: the realized MAP's dual needs
`Σ`, which a projection leaves infinite).

**Approved** by the user (2026-12-04): (a) `ω²` kept; (b) the alternation
starts at the published (or survey) values; (c) `κ` as item 3.

**Built** (2026-12-04): `DenseTractShareLikelihood` and the realized MAP
with a dense `Σ` per tract, `tract_joint_moments`/`draw_joint`
(`latent/tract_shares.py`); `latent/stage2_sigma.py` (the variance model,
`Σ` per tract from B, the totals module's covariance); `fit_cut_U` takes a
warm start; `step6_stage2.py` and its sbatch (`--phase select`: the
`(c, τ)` grid on the real data and SBG replicates 0–2, 50 draws, then
`choice.json` by the B1 log density per source kind; `--phase final`: the
chosen pairs, the real data and 10 SBG replicates with the ceiling, 200
draws). Choices made in the build: rows that are not leaves are carried
uncorrelated at `10⁴ · max(v, 1)` (not observed, the layout kept); SBG's
`N_A` is the survey's `Σ_b x_b` (the CAPI survey's households are raked to
their own estimate, so §12's "the truth's `Σ_b N_b`" no longer holds); a
household level without a fitted function keeps the published variances;
the B1 log density sums the block-group B1 cells and the tract-only ones
(as tract sums). Not built yet: today's PMEDM fitted to each SBG replicate's
tables, and the collection into step 4c's bands (§4–5).

Gate (scratch, toy of two tracts and five block groups): the diagonal path's
outputs identical before and after; dense blocks equal to the diagonal
reproduce it exactly; with dense blocks the likelihood, gradient
(finite differences 7·10⁻⁹), information and conditional moments agree with
brute-force Gaussian conditioning (≤ 3·10⁻¹⁵), the joint covariances too
(3·10⁻¹⁵), the joint draws' tract-sum variances with the exact ones (Monte
Carlo, 20,000 draws); the realized MAP agrees with BFGS on its dual
(6·10⁻⁹); `κ` 10⁴ against 10⁵ moves gradients and moments by at most
3·10⁻⁵. The driver on a toy problem: the alternation settles in 2–3 rounds
(largest target change below 10⁻³), B and the module converge throughout.

**Trial and run changes** (2026-12-04). The real data at `c` 0.25, `τ` 1×
(ISAAC, one worker): 30 minutes, 1.9 GB; the alternation hit the 5-round
cap with the largest target change 472, 17, 0.48, 0.33, 0.10, the objective
steady from round 2 (40749.99 → 40749.51). `trace.csv` now also reports the
changes' 50/90/99% quantiles, the count at or over the tolerance and the
largest's identity. Rerun with them: rounds 0–1's largest movers were leaves
with survey values 0 and 0.5 (fitted 119 and 18); rounds 2–4's, one leaf
(B01001.female_lt_5, block group 20, fitted mean about 80) oscillating with
each step about −0.4 times the previous (103.5 → 70.2 → 83.2 → 77.9); at
round 4 the 99% quantile was 0.014 and 118 of 6669 targets moved 1% or more.
By that ratio (derived here, from three steps) the 1% rule is met near
round 7, so the cap is 8 rounds for both phases (`--rounds 8`); the
stopping rule itself unchanged. The phases also run as a job array
(`step6_stage2_array.sbatch`, one unit per task, `--unit`; `--phase choose`
writes `choice.json` and stops if any `(c, τ)` pair lacks units) so small
tasks fit backfill.

**The first selection** (2026-12-03, 48 units): 47 units ran with a cap of 5
rounds (the job was submitted before the cap changed; the later array found
their `done.json` and skipped them), and 22 stopped at the cap with a change
of 1% or more, mostly at the larger `τ` and `c`. Both choices fell on the
grid's top `c` (0.5; the real data also at the top `τ`, 2×), the B1 log
density still rising with `c` (SBG, summed over replicates 0–2, `τ` 1×:
−26157.2 at `c` 0.25, −25643.6 at 0.5). Approved by the user (2026-12-04):
the grid extended upward (as step 1's rule for an edge), `c ∈ {0.125, 0.25,
0.5, 1, 2}`, `τ ∈ {0.25, 0.5, 1, 2, 4} × τ^g_ref` (100 selection units;
`choice.json` flags a top `c` as well as a top `τ`), and the selection rerun
fresh with the 8-round cap. A unit now counts as done only if its
`done.json` records this run's provenance: the last commit touching `src/`
or `experiments/latent/`, no uncommitted changes there, and the same inputs
and settings; otherwise it is rerun. The choose step uses only such units
and the final phase refuses a `choice.json` of other provenance.

## 25. Realistic simulation and a wider held-out set (version 18)

### Why

**The second selection** (2026-12-05; 100 units, the grid of §24's run
changes, 8 rounds, commit c5a3861). Both choices are at the top `c` (2):
the real data at `τ` 2× (B1 −8444.3; −8467.2 at `c` 1), SBG at `τ` 1×
(−25057.2 summed; −25267.2 at `c` 1). `τ` is now interior. The alternation
fails to settle at large `τ` with large `c` (final change 19–112 for the
real data at `c` 1–2, `τ` 2–4×), the chosen real pair included (22.0).

**SBG cannot inform `c`.** Its truth is `Multinomial(N_b, W_b/ΣW_b)` from
today's PMEDM's allocation (`draw_truth_allocation`): `κ = ∞`, so the
selection can only move toward larger `c`, and the score against the
truth agrees (summed over the three B1 tables, about +600 from `c` 1 to 2
at `τ` 0.5×). Its block-group departures are those of `W`, fitted to the
default tables, so none lie in the held-out variables' directions. SBG does
show B1's score tracking the truth's: both pick `c` 2, and `τ` 1× against
0.5× (truth: −21456.7 against −21451.0).

**B1 is three tables that disagree** (real data, per table, against the
published values): B12001 is best at `c` 2, `τ` 1×; B25044 at `c` 2, `τ` 4×;
B25040 (heating fuel, the "less related" table of `HELDOUT_RELATION`) is
flat in `c` (best values within about 4 at `c ≥ 0.5`) and at the top `τ`.
The median ratio of posterior to published variance is 0.6–0.8 for B12001
and B25044 at `c` 2 (4–6.5 at `c` 0.125), 0.1–0.4 for B25040: width enters
the score for two tables of three.

### 1. B1 and B2 enlarged

Step 1's added tables (`embed/tables.py`'s `TABLES`) are built to the
constraint tables' standard ("so that a later stage can constrain or score
them unchanged") and validated against the API's cell lists. None is in the
default fitted set; 20 are published at block group, 5 at tract only. They
join the held-out tables, grouped by their relation to the fitted variables
(age and sex, race and ethnicity, transport mode, household income, tenure,
occupation by sex; at tract, group quarters, age by poverty, employment by
sex and age). The grouping is a judgement made here.

| relation | B1 (choosing) | B2 (scoring) |
|---|---|---|
| near: crosses or margins of fitted variables | B25007 tenure × householder age; B19037 householder age × income; B23025 employment status | B25009 tenure × size; B08134 mode × travel time; C17002 poverty ratio; B17010A–I race × poverty (tract) |
| related: close correlates | B25044 vehicles; B12001 marital status; B11016 household type × size; B25014 occupants per room; B25075 value; B25070 rent burden; B27010 health insurance | B15002 education; C24030 industry; B11005 children present; B25091 owner costs; B25063 gross rent |
| less related: housing stock, language | B25040 heating fuel; B25032 units in structure; B25020 rooms; C16002 household language | B25036 year built; B25042 bedrooms |
| tract only | B09019 relationship; B18101 disability | B14001 school enrollment; B05002 place of birth; B07003 mobility |

* **The split:** today's B1 stays in B1 and today's B2 in B2 (step 4c's
  bands judge B2 as "never used in fitting or tuning"); the added tables
  alternate within each relation group, close pairs on opposite sides
  (rooms and bedrooms, rent burden and owner costs, gross rent and value),
  so that B2 tests whether B1's choice transfers. B11001 (a coarsening of
  B11016) and B08303 (a margin of B08134) are left out.
* **The score:** each table's log density averaged over its cells and
  areas, then summed over tables, so a table counts once whatever its size
  (today's raw sum lets the largest tables decide). Reported beside it: the
  choice of each table and of each relation group, and the raw sum.
* **A known difference:** step 1's embedding took the added tables'
  categories as targets (no published values), and its PUMA check
  constrained them; today's B1 and B2 were scoring tables there. The basis
  may therefore represent the added variables better than today's B1.
* **Inputs:** the added tables' published block-group and tract estimates
  and MOEs (API, login node, cached), their statewide contributions (new
  held-out columns of `T`) and the PUMA records' rows for SBG's survey.

### 2. SBG-M: a model-true truth at set `(c, τ)`

Per replicate `k`, the truth from the model itself (§3's model; derived
here from it):

1. **Deviations** `u_b ~ N(0, τ_true² I_K)` independently per block group,
   the cut objective's prior `‖U‖²/(2τ²)`, on the basis `g` (`kern30`).
2. **Probabilities** `p_bi ∝ exp(log b_i + h_i'θ_P + g_i'u_b)` over the
   PUMA's own records (as SBG's truth), the reference `θ_P` and log bases
   as in the fit.
3. **Counts** `C_b ~ DirMult(N_b, κ_true (N_b/N_A) p_b)`, `κ_true = c_true n_A`:
   the model's `DirMult(N_A, κ q)` restricted to block group `b` given its
   total (the Dirichlet's aggregation property), `N_b` the real totals as
   in SBG.
4. **Survey and fit** as SBG (§22's CAPI survey; §24's driver).

* **Settings:** `(c_true, τ_true)` = the real data's choice under item 1's
  B1, and a contrast `c_true` = 0.25 (step 4b's regional K2 value) at the
  same `τ_true`.
* **What it tests:** whether the selection recovers a known `(c, τ)`, and
  the posterior's coverage when the model is true. **What it does not:**
  how the model fares when the population is outside its family; the
  truth's support (the PUMA's own records) is the only gap.
* **SBG as now** is kept for the record (run, not used for choosing).

### 3. Runs

1. Inputs for item 1; the functionals and B1 score in the driver.
2. **Real data:** the selection on item 1's B1, the grid of §24's run
   changes; if a choice is at an edge, the grid is extended by doubling at
   that edge (step 1's rule) until it is not.
3. **SBG-M:** for each setting, the selection (3 replicates), then the
   final phase at the chosen pair (10 replicates, realized and ceiling).
4. **Real data, final** at its choice.

### 4. Reported, and the rules (fixed before results)

* **Recovery:** SBG-M's chosen `c` and `τ` each within one grid step of the
  true values in both settings; otherwise the selection rule is revisited
  before any final result is used.
* **Coverage** (SBG-M final, against the truth): step 4c's bands, B1 at
  the standard band (`[0.85, 0.95]` at 90%, `[0.42, 0.58]` at 50%), B2 at
  its wider band; per class and per relation group.
* **Transfer** (real data): B2's score at B1's choice against B2's best
  pair, per relation group.
* **The alternation:** the units that stop at the cap are listed with
  their traces; damping is not added without a separate decision.

### 5. For approval

1. Item 1's split, the relation groups and the per-table score.
2. SBG-M's truth (item 2), its two settings, and keeping today's SBG only
   for the record.
3. Extending an edge choice by doubling (item 3).
4. The recovery rule (one grid step) and the bands (item 4).
5. Cost: item 1 adds 25 tables to the functionals (their cell count not
   yet taken); draws may slow with them (not measured). SBG-M adds 150
   selection units (25 pairs, 3 replicates, 2 settings) and 20 final units
   per setting.

**Approved** by the user (2026-12-05), as drafted.

**Amended at the build (version 19).** The held-out tables' published
variances come from the Census variance replicate files (as every table's
here). Of the 25 added tables, the 2024 5-year directory listings (summary
levels 150 and 140, Tennessee) have them for 9 at block group and tract
(B25014, B25075, B25063, B11005, B23025, B25070, B25091, B27010, B08303) and
the 5 tract-only ones; none for B25032, B25036, B25020, B25042, B08134,
B11016, B25007, B25009, B19037, C16002. The user chose the replicate tables
alone (2026-12-05), not an API path with variances from the MOEs. The split,
rebalanced (B08303 in B08134's place):

| relation | B1 (choosing) | B2 (scoring) |
|---|---|---|
| near | B23025 employment status | C17002 poverty ratio; B17010A–I race × poverty (tract) |
| related | B25044 vehicles; B12001 marital status; B25014 occupants per room; B25075 value; B25070 rent burden; B27010 health insurance | B15002 education; C24030 industry; B11005 children present; B25091 owner costs; B25063 gross rent; B08303 travel time |
| less related | B25040 heating fuel | — |
| tract only | B09019 relationship; B18101 disability | B14001 school enrollment; B05002 place of birth; B07003 mobility |

The near crosses (tenure by age and by size of household, age by income)
and the housing-stock tables are lost; "less related" is heating fuel
alone, in B1.

**Built** (2026-12-05): `latent/heldout_split.py` (the split, the added
tables at their levels, their statewide contributions, the merges,
`draw_truth_model`); `step6_added_inputs.py` and its sbatch (`--prefetch`
on a login node for the replicate files; then the contributions
`<inputs>/T_added/`, the held-out values `<inputs>/<puma>/added/` and their
checks); the driver: B1 and B2 from the split, the per-table score
(`b1_logdens`; `b1_raw` the old sum; `b2_logdens`; `held_tables` per table),
cells scored where their value and variance exist (per area, no longer
dropping a cell missing anywhere), sources `sbgm-c<c>-t<m>-<k>`
(`--sources sbgm --true-c --true-tau`; seeds `(seed, 625, k, c, m)`),
`--phase choose` keeping other kinds' choices, reporting each table's and
group's choice, the raw sum's, and the edges with the next grid value;
`--sources` defaults to the real data. Checks (scratch): the toy runs the
real data and SBG-M through select and choose; `draw_truth_model`'s counts
have mean `N_b p_b` (within Monte Carlo error, 4,000 draws) and variance
`φ_b` times the multinomial's (ratio 0.99–1.01), `φ_b = (N_b + α_b)/(1 +
α_b)`, `α_b = κ N_b/N_A`.

## 26. Damping the alternation (version 20, 2026-12-06)

**Why.** The real data's selection under §25 (grid `c` 0.125–4, `τ`
0.25–4×, 8 rounds): 8 of 30 units met `--tol` (0.01), all at small `c` and
`τ`; the 22 others stopped at the cap, among them every unit with `c ≥ 1`
and `τ ≥ 1×`, the choice (`c` 2, `τ` 2×; final change 22) included. Their
traces (`c` 2 and 4 at 2×, `c` 2 at 4×) show two things: a slow drift (the
median target change falling about 0.6× per round at `c` 2, `τ` 2×; flat
near 0.03 at 4×), and a few targets in a 2-cycle whose amplitude does not
fall (area 30's `B03002.nh_black` between about 18 and 372 at `c` 2,
`τ` 2×; area 38's `B03002.hispanic` between 0.5 and 109 at `τ`
4×). A settled unit (`c` 0.25, `τ` 1×) oscillates with ratio about −0.4
and settles. B1 is scored after the last round only, so how far the
unsettled units' scores would move is not known.

**Change** (the user, 2026-12-06). Between rounds the realized arm's
targets and household totals become `α·new + (1 − α)·old`, `α` =
`--damping` (default 0.5; 1 is the old update). The stopping rule is
unchanged: the largest relative change from the round's variance targets to
those at its fit, a fixed-point residual that damping does not shrink by
itself. The round cap's default is 16. `α` is recorded in `done.json` and
`settings.json` and is part of a unit's settings (a change reruns it).

**Expected effect** (derived here, for a linear map with one mode of
ratio `λ`; not checked on the PUMA): the damped ratio is `1 − α + αλ`. At
`α` 0.5 a 2-cycle (`λ` = −1) goes to 0 and the settled units' −0.4 to 0.3,
but a slow drift of 0.6 becomes 0.8, so the drift may still not settle in
16 rounds.

**Built** (2026-12-06): `--damping` in `step6_stage2.py`; the array
sbatch's usage (30 real units, 90 SBG-M units per setting). Check
(scratch, the toy): the realized arm runs damped through select and choose,
the relative change falling about 0.5× per round from the second.

**Runs.** The real data's selection again (every unit reruns: the commit
and settings changed), then SBG-M's two settings, then §25 item 4's rules.

**The damped selection** (2026-12-06; 29 of 30 units, `c` 4 at `τ` 4×
rerun after the 4-hour limit). 19 of the 29 met `--tol`; the 10 others
all have `τ ≥ 1×`. The median target change falls about 0.55× per round in
the unsettled units (not 0.8 as expected above); what remains is a few small
race cells in a 2-cycle (`c` 2, `τ` 2×: 91 targets over `--tol` at the
last round; `c` 2 at 4× and `c` 4 at 2×: 770–920). B1 moved by at most
about 0.03 from the undamped run. `τ` 2× is best at every `c` from 0.25 to
4; at `τ` 2×, `c` 2 and `c` 4 differ by 0.0002 (−43.6543 and −43.6541).

**The real data's pair** (the user, 2026-12-06): `c` 2, `τ` 2×. Since `c`
2 and 4 tie on B1, this replaces §25 item 3's edge rule for the real data
(the rule would extend the grid to `c` 8 if the choose step picks `c` 4).
`--final-c` and `--final-tau` (phase final) set it; `done.json` records
`pair_from`. SBG-M's settings are unchanged (`c` 2 and 0.25, `τ` 2×) and
SBG-M chooses by its own selection.

**One optimizer** (the user, 2026-12-06). Each round's MAP of `U` ran two
full optimizations (Gauss-Newton-preconditioned L-BFGS, `gn`, and plain
L-BFGS with 10 pairs, `m10`) and kept the lower objective. The rule comes
from step 3 (version 2), where the collapsed objective, with `S` depending
on `U`, had local optima and optimizers stopped up to 24 units apart; step
4d's cut form fixes `Σ` given the targets, and step 4e kept two starts as a
precaution without testing it again. Step 4e's `starts.csv` (130 units):
the two objectives agree to `10⁻⁸` (median `6×10⁻⁹` at `τ` 0.5×, `2×10⁻⁸`
at 2×; at most `1.3×10⁻⁷`), with `gn` taking 9 and 23 iterations against
`m10`'s 60 and 202. In step 6 `m10` takes 280–390 iterations a round at
`τ` 4× (400–670 s), `gn` 40–80 (75–170 s). Now `gn` alone, from `U = 0` at
round 0 and warm after; `m10` as well only when `gn` stops short of
`--map-gtol` (the lower kept); `--map-optimizers both` restores the old
rule. `trace.csv` records each optimizer's objective, iterations, seconds
and convergence. The real data's selection and SBG-M rerun under it.

## 27. SBG-M's selection, and the posterior's calibration (version 23)

### 1. Results

**Recovery** (§25 item 4; SBG-M's selection under §26, 3 replicates, the
grid `c` 0.125–4 × `τ` 0.25–4×, 50 draws). B1 summed over the replicates:

| truth | chosen | each replicate | rule |
|---|---|---|---|
| `c` 2, `τ` 2× | `c` 2, `τ` 2× | (2, 2×), (2, 2×), (2, 4×) | met |
| `c` 0.25, `τ` 2× | `c` 1, `τ` 4× (`τ` at the top edge) | (1, 4×) in all three | **fails**: `c` two grid steps high |

At truth `c` 2 the surface is flat above the truth (`c` 2 against 4 at
`τ` 2×: 0.08 over 3 replicates; `τ` 2× against 4×: 0.03), as on the real
data. Every B1 table's own choice of `c` is higher at truth `c` 0.25 than
the truth or equal to it (B23025 and B25040 recover 0.25; B12001, B25070
and B27010 choose 2); at truth `c` 2 they range from 0.5 to 4. By the
rule, the selection is revisited before any final result is used.
Convergence under §26: 69% and 76% of units met `--tol`; the longest took
1.6 hours.

**The B1 score's parts** (per B1 table, at the true pair, ratios of mean
squared errors to mean variances; 1 is calibrated):

* the survey, `(y − truth)²` against the published variance `v`: 0.68–0.89
  in both settings, the simulated replicate variances too large;
* the posterior, `(truth − μ)²` against `s²`: 1.05–1.72 (truth `c` 0.25)
  and 1.36–4.02 (truth `c` 2), ratios of pooled means and so dominated by
  the largest errors (below);
* the score's own, `(y − μ)²` against `s² + v`: 0.20–1.30, well below the
  sum of the two parts for most tables. Derived here: the implied
  correlation of `y − truth` with `truth − μ` is about −0.8 for B23025,
  −0.65 for B18101, −0.4 for B12001 and B09019, −0.1 to −0.2 for B25040
  and B25075. The held-out values come from the same respondents as the
  fitted tables, so `y` and `μ` share survey error; scored against `y`,
  `N(μ, s² + v)` is too wide for most tables, and a larger `c` (narrower
  `s²`) is rewarded.

**Coverage against the truth** (the true pair, 50 draws; no cell has
posterior sd 0). Centres too wide: the robust z scale (median `|z|`/0.674)
is 0.35–0.60 at block-group level at truth `c` 0.25 and 0.60–0.87 at truth
`c` 2 (tract level 0.53–0.71 and 0.82–1.08); 50% coverage 0.54–0.88. Tails
too heavy: the share of `|z| > 2.576` is 0.017–0.059 against 0.01. The
`|z| > 3` cells are spread over block groups (the 10 worst of 174 block
groups × replicates hold 13%) and rise with the cell's size: 0.0001 and
0.003 for the smallest fifth of cells, 0.078 and 0.067 for the largest
(about 0.003 nominal). They sit in large tables of many categories
(B19001, B01001 among the fitted cells, B27010, C24030, B15002, B25003),
median true counts 30–160.

**A reading** (derived here from the model's form, not checked): the
allocation's Dirichlet-multinomial noise gives a cell a variance about
proportional to its mean `m`; an error in `U` gives a relative error, a
variance about proportional to `m²`. Too much of the first and too little of
the second gives small cells too wide and large cells too narrow, as
observed. SBG-M's truth comes from the model with `θ` at its true value,
so the candidates are `U`'s Laplace approximation, `Û`'s dependence on the
totals (ignored, §4e), and the alternation's `Σ`.

### 2. Diagnostics (proposed)

All at the true pair, SBG-M's final phase: both settings, 10 replicates,
both arms (realized; ceiling, `Σ` at the truth with no alternation), 200
draws: 40 units.

1. **`U` against its truth.** The driver keeps SBG-M's true `U` (drawn
   again from its seed; ``draw_truth_model`` is deterministic given it) and
   `U`'s Laplace sd (the diagonal of the inverse of
   ``cut_information``) in ``map.npz``; per coordinate
   `z_U = (Û − U_true)/sd`, the block groups the fit keeps only.
2. **The variance decomposition.** Per cell, the posterior variance split
   by the law of total variance: the conditional part (the mean over draws
   of each draw's conditional variance, the diagonal of
   ``tract_joint_moments``'s blocks) and the between-draw variance of the
   conditional means; that split again by a second set of draws with the
   totals held at the module's mean (`U` alone varying), the totals' part
   the remainder (with the interaction). Each part against the actual
   squared error, by fifths of the true count. The draws' time about
   doubles.
3. **The ceiling arm** against the realized, as reported.

**Code.** ``--final-at-truth`` (SBG-M kinds: the final phase at the kind's
true pair, ``choice.json`` not read for them; ``pair_from`` records it);
the final phase writes `U_true`, `U`'s sd and the last round's targets to
``map.npz`` and the decomposition's columns to ``scores.csv.gz``;
``tract_cut_posterior_samples`` optionally returns the draws' conditional
means and variances (its default unchanged). A code commit: earlier units
become stale under the provenance rule; none needs rerunning for this.

### 3. Reported, and the rules (fixed before results)

* **`U`:** the sd of `z_U` and the share of `|z_U| > 1.96`, per setting and
  arm. `U`'s posterior is **too tight** if the sd of `z_U` is at least 1.2
  in both settings (realized arm).
* **The decomposition:** per fifth of the true count, the ratio of mean
  squared error to mean posterior variance, and each part's share of the
  variance. Read, not a rule: it says which part to change.
* **The ceiling:** the `|z| > 3` share in the largest fifth of cells. The
  alternation's `Σ` is the **main source** if the ceiling's share is at most
  half the realized one in both settings.
* **Coverage** of every class by step 4c's bands, both arms (§25 item 4),
  for the record.

**What follows.** A fix (to `U`'s posterior, the totals' part or `Σ`, as
the diagnostics say) is a separate decision. The selection rule is revisited
after it, since a posterior with misallocated spread misleads any
criterion; the candidates then include scoring that accounts for the
survey error shared with the fitted tables (the replicates carry it: the
real VRE files and ``draw_survey``'s deviations). The real data's final
unit (`c` 2, `τ` 2×) stands as run, not interpreted until then.

### 4. For approval

1. The diagnostics (item 2) and the 40 units at the true pair.
2. The rules in item 3.
3. ``--final-at-truth`` and the added outputs.

**Approved** by the user (2026-12-06), as drafted.

**Built** (2026-12-06): ``tract_cut_posterior_samples(moments=True)``
(``FreeSharePosterior.moments``: per block group and per tract the mean
conditional variance and the conditional means' variance over draws, and
`U`'s Laplace sd; the draws unchanged); in the driver, ``--final-at-truth``,
the final phase's second set of draws (totals at the module's mean, its own
seed) and ``variance_parts`` (``scores.csv.gz``'s ``var_cond``, ``var_U``,
``var_totals``; ``var_totals`` is a difference of two Monte Carlo variances
and can be negative for a cell, so it is read pooled over cells), and
``map.npz``'s ``U_sd``, ``targets``, ``households``, and for SBG-M
``U_true`` and ``z_U`` (``done.json``: ``z_U_sd``, ``z_U_over_196``,
``z_U_mean``; the kept block groups). Check (scratch, the toy): SBG-M's
final phase at its true pair, both arms; the three parts sum to the draws'
variance (median ratio 1.0 at both levels, 40 draws).

**Speed** (2026-12-07, version 24). A profile of one real unit (sk131604)
put about 99% of a draw's 52 s in the block groups' ``T0'diag(p_b)G``
(sparse-sparse products, one per block group). They now come from
``atom_products``: the ``(J0·F) × M`` matrix whose column ``i`` is
``T0[i,:] ⊗ G[i,:]``, built once per set of draws, times the ``M × B``
shares in one sparse-dense product. The arithmetic is unchanged
(``Σ_i nnz(T0_i) nnz(G_i)`` per block group); the per-product overhead is
gone. Check (scratch): synthetic matrices of the unit's sizes and nonzeros
per atom (10.2 and 43.4), relative difference 6e-16, 35.6 s to 4.1 s per
draw single-threaded in this container; small random cases, 3e-16. The
profile's ``k_check`` repeats the comparison on real data. With ``--threads`` (the array's ``PMEDM_VB_THREADS``) the product runs on
that many threads over blocks of ``H``'s rows (scipy releases the GIL;
4 threads, 4.1 s to 1.4 s in the same check); the values are the same to
rounding, so ``--threads`` is not a unit setting.

### 5. Results and corrections (version 25, 2026-12-08)

**Runs.** The 40 units at the true pair (commit `ee79ae5`, `--threads 8`,
Intel nodes; 15–43 minutes each). 39 finished. SBG-M `c` 2, replicate 7,
realized arm failed in round 9 of the alternation: ``maxdet_weights``'s
least-squares step (``np.linalg.lstsq``, "SVD did not converge"), inside
``sigma_blocks``; a diagnostic run that saves the failing call's inputs is
pending. Every realized MAP converged.

**The rules of item 3, as fixed.**

* **`U`:** the sd of `z_U` (realized arm, pooled) is 1.095 at truth `c` 2
  and 1.206 at `c` 0.25: the rule (at least 1.2 in both) is not met. The
  share of `|z_U| > 1.96` is 0.074–0.106 (0.05 nominal) and the mean of
  `z_U` is +0.04 to +0.13 (`Û` above the truth) in every unit: `U` mildly
  too tight and shifted.
* **The ceiling:** the `|z| > 3` share in the largest fifth of cells is
  1.11–1.37 times the realized arm's: the alternation's `Σ` is not the
  main source.

**An error in item 2 and 3's design.** Cells were grouped by fifths of the
**true** count. For a calibrated posterior the truth is a draw from it, so
grouping by the truth selects on the outcome (derived here): cells whose
truth came out low show the posterior mean above it and small errors, cells
whose truth came out high the opposite, and a truth of 0 allows only
positive errors. The pattern of §27 item 1 ("centres too wide, tails heavy,
the tail rising with the cell's size") and item 3's fifths carry this
artifact to an unknown degree, and "A reading" in item 1 (variance
proportional to `m` against `m²`) is withdrawn. Redone (scratch, from the
units' ``scores.csv.gz`` and ``map.npz``):

* **By fifths of the posterior mean:** the bias disappears (mean of
  `e = (mean − truth)/sd` −0.12 to 0.00 in the realized arm, to −0.34 in
  the ceiling; bias at most 1% of the squared error in the realized arm,
  5% in the ceiling). The ceiling rule, recomputed on these fifths: ratio
  1.09–1.28, the same conclusion.
* **By the expected count under the truth**, `N_b E_{p_b(U_true)}[g]`
  (fixed before the Dirichlet draw and the survey, so no selection; `U_true`
  redrawn from each replicate's seed and checked against ``map.npz``).
  Mean `e²` (1 if calibrated), class `total` left out:

  | expected count | < 1 | 1–3 | 3–10 | 10–30 | 30–100 | 100–300 | 300–1000 | ≥ 1000 |
  |---|---|---|---|---|---|---|---|---|
  | `c` 2, block group, realized | 0.41 | 1.15 | 1.44 | 1.74 | 1.96 | 2.43 | 2.20 | 1.68 |
  | `c` 2, tract, realized | 0.40 | 1.06 | 1.24 | 1.74 | 1.97 | 2.22 | 2.60 | 2.60 |
  | `c` 0.25, block group, realized | 0.50 | 2.01 | 1.61 | 1.74 | 1.56 | 1.65 | 1.73 | 2.02 |
  | `c` 0.25, tract, realized | 0.83 | 2.03 | 1.49 | 1.80 | 1.76 | 1.73 | 1.79 | 2.06 |

  From an expected count of about 3 the posterior variance is too small by
  a factor of 1.2–2.6 in the realized arm (the ceiling's is no better);
  above 30, 50% coverage 0.35–0.54 and 90% coverage 0.71–0.88. Below 1
  the centre is too wide (50% coverage 0.91–0.99, mean `e²` 0.4–0.8); at
  1–3 the share of `|e| > 3` is 0.013–0.025 (0.0027 nominal). A small
  bias: mean `e` +0.01 to +0.19 below 3, mostly −0.06 to −0.48 above 30
  (at most about 10% of the squared error). Derived here: within
  groups fixed before the data, a linear conditioning with the right first
  and second moments is calibrated on average, so the shortfall is in the
  moments, not in the conditional variance's not responding to the data.
* **The conditional part** (the allocation given `U` and the totals) is
  62–96% of the posterior variance up to an expected count of 300; above
  it `U` 13–41% and the totals up to 44%.

**The survey's errors** (published − true per table row, 10 replicates per
setting, redrawn from the seeds), against the variance model at the truth:
ratio of mean squared error to mean variance 0.85–1.30 for true counts
1–300 (tract leaves of true count 1–2: 1.33–1.85), 0.54–0.86 above 300
(the model overstates); the published
(replicate) variances overstate cells of true count 1–10 2–8 times (ratio
0.13–0.53); a true 0 has error exactly 0. Cell by cell the survey's
variance can only make the posterior too wide.

**The survey's errors across tables.** Per (replicate, area), the error of
each table's total over its leaves: block group, the six fitted tables'
totals correlate with mean 0.72–0.76 pairwise (quartiles 0.61–0.75, a
sixth of the pairs above 0.8; both settings); tract, the three tract
tables' pairs have quartiles 0.05–0.66. Leaves of different tables in the
same area: average correlation 0.027–0.030 at block group (an area's sum of
standardized leaf errors 2.3–2.5 times the variance independent tables
give), 0.009–0.011 at tract (1.3 times); leaves of the same table about 0.
``sigma_blocks`` builds `Σ` per (tract, table) group, zero between tables
(``table_covariance.total_precisions``), the composition tables' totals
(B03002, B19001, B25003) carried as uninformative. Every table is a
tabulation of the same sampled households, so the model treats correlated
measurements as independent and over-trusts the data in the directions the
tables share (derived here). It fits the size gradient (large cells lean on
those directions, small ones on the allocation's prior), the ceiling's not
helping (the same structure), the magnitude (up to about 2.5 times), and
item 1's finding that held-out values share survey error with the fitted
tables. Not yet shown to be the cause: §28.

**Not explained:** at truth `c` 0.25 the ceiling's small cells (expected
count below 30) have mean `e²` 3.3–6.5 at block group and 3.7–3.9 at tract,
against 0.5–2.0 in the realized arm; the variance model at the truth matches
their survey errors, so the explanation offered at the time (a near-zero
`Σ` at a true count of 0) does not hold.

**The realized MAP on AMD nodes.** On ISAAC's AMD (Bergamo) nodes the
realized MAP ran to its 200-iteration cap (about 45 minutes) with gap
−7.7·10⁻¹⁰ and the shares within 2·10⁻¹¹ households of an Intel node's,
where it stopped in about 14 iterations: the stopping test (decrement at
most 10⁻¹⁰, absolute) does not fire, the answer is unaffected. Units run
with ``--constraint=intel``; a stopping rule is to be set after recording
the iterations' objective and decrement on both kinds of node.

## 28. A posterior that matches the data-generating process (version 26; approved 2026-12-08, step A built in version 27)

### 0. The goal and the standard

The goal (the user, 2026-12-08): in SBG-M, where the data-generating
process is known, the posterior matches it. Step 6's other work (the
selection rule, the real data's final unit, C3) waits on this, since a
miscalibrated posterior misleads every score.

**Calibrated**, for this section (fixed before results): SBG-M at the true
pair, realized arm, both settings, 10 replicates, 200 draws; cells grouped
by the expected count under the truth (§27 item 5's bins, class `total`
separately), each level:

1. mean `e²` within 0.8–1.25 in every bin from an expected count of 3;
2. 90% coverage within 0.85–0.95 and 50% within 0.42–0.58 in the same bins;
3. the share of `|e| > 3` at most 0.01 in every bin;
4. bins below 3 reported, not ruled on (their shape is item 4's).

### 1. Step A: an oracle `Σ` (the test)

For each replicate, the survey redrawn `S` = 400 times with the truth held
fixed (new seeds; ``draw_survey_capi`` unchanged), and per tract the
empirical covariance of the errors (published − true) on the tract's leaf
rows, shrunk toward its diagonal (Ledoit–Wolf, from memory: Ledoit and Wolf
2004, *J. Multivariate Anal.*; to be checked before use), since a tract has
215–455 rows. The rows ``sigma_blocks`` carries as unobserved stay so, and
the composition tables' totals stay uninformative (``KAPPA``), so that only
the leaves' covariance changes. Two new arms in place of the ceiling:

* **`oracle`:** the oracle `Σ`, cross-table covariances included;
* **`oracle-block`:** the same with the covariances between tables set to
  zero (the current structure, the oracle's variances).

Both at the true pair with no alternation (one round, as the ceiling), both
settings, 10 replicates: 40 units. The draws, the totals module and the
realized MAP are unchanged.

**Reading** (fixed before results): the survey errors' correlation across
tables is **the main source** if `oracle` meets items 1–3 of §0 in both
settings and `oracle-block` fails item 1 in some bin from 30 up. If neither
meets them, other sources remain (items 3–4) and are taken up before step B
is finished. If `oracle-block` meets them too, the correlation is not the
source and the variances are.

### 2. Step B: a `Σ` with the tables' correlation, for use (after A)

Candidates, each compared first with the oracle on the redraws (per tract,
the variance each gives to the directions the oracle ranks largest, and
items 1–3 of §0 when used in the fit):

1. **A replicate factor:** `Σ = D + L L'`, `L` the leaves' replicate
   deviations times `√(4/80)` (SBG-M's survey returns them with
   ``deviations=True``; the real data's from the Census variance replicate
   files, where they exist for the fitted tables: to be checked), `D` the
   diagonal left by the variance model. The engine has a replicate-factor
   path (``Lr``); the realized MAP refuses it and would be extended.
2. **A design-based covariance from the atoms** (derived here, unchecked):
   a cell's survey error is a weighted sum over sampled units, so two cells
   of a block group covary by about a design factor times the units counted
   in both, `d_b T0'diag(m_b)T0` over the targets (the same form as the
   allocation's term in `S`), less the raking's projection onto the
   controls; `d_b` from the variance model's diagonal. Needs no replicate
   files.

The choice after A and the comparison, with the real data in view.

### 3. Then `U`

If §0 still fails after B with the shortfall in the bins where `U`'s share
is large: `U`'s posterior (Laplace, `z_U` sd 1.1–1.2, mean +0.04 to +0.13)
by a sandwich covariance or by sampling (the repo's HMC); `U`'s
dependence on the totals (§4e) with it.

### 4. Then the allocation's shape

Bins below 3 (centre too wide, tails heavy): the Gaussian for counts that
are skewed and bounded at 0. Candidates: the Dirichlet layer kept explicit
(conjugate given the counts) with only the multinomial part Gaussian; or
draws on a logistic scale. Taken up after A–B, since the small cells'
calibration depends on `Σ` too.

### 5. Open items carried

* The ceiling's small cells at truth `c` 0.25 (§27 item 5): looked into
  with step A's units (the oracle arms replace the ceiling, but the
  difference between `Σ` at the truth and at the published values is to be
  explained, as it may be a fault).
* Replicate 7's failure in ``maxdet_weights`` (§27 item 5).
  **Found and fixed (2026-12-09):** not the inputs. The failing call
  (call 1934, round 9; a group of 30 leaves with three interleaved subtotals
  and their total) converges in 6 iterations with OpenBLAS; on ISAAC (MKL
  2022.1, conda-forge) ``np.linalg.lstsq`` (``gelsd``) raises "SVD did not
  converge" on its Newton matrix ``H = G∘G``, which is positive definite
  (eigenvalues 2.75e3 to 1.9e9). The step is now solved by Cholesky, with
  ``lstsq`` and then the gradient step as fallbacks (``_newton_step``); on
  the saved inputs the result equals the old one to 8e-16, and on 500 random
  nested problems to 8e-9 (both converged).
* The realized MAP's stopping rule (§27 item 5).

### 6. Code

``step6_oracle_sigma.py`` (experiments/latent/): per SBG-M replicate, the
redraws and the shrunk per-tract covariance, saved per replicate; in the
driver, arms ``oracle`` and ``oracle-block`` (SBG-M, final phase, with
``--final-at-truth``) reading them in place of ``sigma_blocks``; a report
script for §0 (the expected-count bins, as the scratch check of §27 item 5)
so every step is read the same way. A code commit: earlier units become
stale under the provenance rule; none needs rerunning.

### 7. For approval

1. The goal and the standard (§0), its thresholds.
2. Step A: the oracle, its two arms, 40 units, and the reading.
3. The order: B after A; `U` and the allocation's shape after B, as the
   standard requires.


### 8. Step A as built (version 27)

* **The oracle** (``latent/oracle_sigma.py``). Per tract, the errors on its
  leaf rows over the redraws; their **second moment about the truth**
  (not centred: the likelihood's mean is the truth, so a survey bias belongs
  in the oracle; its share is recorded), shrunk toward its diagonal by
  standardizing each row by its root mean square and shrinking the
  correlation toward the identity with the Ledoit–Wolf intensity, then
  rescaling. The intensity's formula was checked against scikit-learn
  1.9.1's ``ledoit_wolf_shrinkage`` source (which cites Ledoit and Wolf
  2004, *J. Multivariate Anal.* 88, 365–411) and against a direct
  computation of its definition on random data (equal to rounding). A row
  whose errors are all 0 (a true zero: the survey publishes 0) keeps
  variance 0, so its `Σ` entry is `ω²` alone: the oracle says the cell is
  known.
* **Into `Σ`:** in each tract's block of ``sigma_blocks`` at the truth, the
  leaf entries replaced by the oracle plus `ω²I` (``oracle-block``: the
  entries between tables set to 0 first), then the composition tables'
  ``KAPPA`` inflation along their totals on their own block, as
  ``sigma_blocks`` does; non-leaf rows unchanged. Checked in scratch on a
  small stand-in.
* **Redraws** (``step6_oracle_sigma.py``, ``.sbatch``): the truth drawn as
  the driver draws it (a shared helper, the same generator), 400 surveys
  with seeds `(seed, 625, k, c, τ, 628, i)` on `--workers` processes; per
  replicate an ``.npz`` (the per-tract oracle, the true values on its rows,
  which the driver checks against the unit's truth) and a ``.json`` (time,
  the intensities, the bias's share, the redraws' variance over the unit's
  variance model at the truth by true count: a direct check of item 5's
  model diagonal).
* **Units:** the driver's ``--arms`` (final phase; default ``realized
  ceiling``) and ``--oracle``; the oracle arms at the truth, one round, the
  totals module as the ceiling's; their draws' seeds differ from the other
  arms' by the arm's index.
* **Report** (``step6_s28_report.py``): §0's bins by expected count, items
  1–3 marked per bin from 3, a verdict per setting and arm (cells; totals
  beside), and §1's two facts when both oracle arms are given.
* **The redraws' results** (20 replicates, commit `bb3dd18`; 6040 leaf rows
  each, 400 redraws in 10–12 s on 8 processes):
  - rows with every error 0: 1039–1338 (c 2) and 1993–2241 (c 0.25) per
    replicate, the true zeros' count (on average 1147 and 2141 true-zero
    leaves);
  - the bias's share of the second moments 0.21–0.29%;
  - shrinkage intensity per tract, median 0.20–0.23 (c 2) and 0.11–0.13
    (c 0.25);
  - the redraws' variance over the variance model's at the truth, by true
    count (range over replicates in brackets), much the same in both
    settings and levels: 1.05–1.16 for 0.5–100 (0.94–1.22), 0.96–1.07 for
    100–300, 0.78–0.88 for 300–1000 (0.72–0.91), 0.59–0.70 above 1000
    (0.55–0.77). Item 5's single-survey figures confirmed with the noise
    removed: the model's diagonal is about 10–15% short below 100 and
    overstates the largest cells by 1.2–1.7×.
  - So the large cells' overconfidence (§27 item 5) is not a diagonal that
    is too small there: it is too large. `oracle-block` keeps the oracle's
    variances, so the two arms still separate the correlation from the
    variances.
  - The oracle knows the true zeros (variance `ω²` alone, 19% of leaves at
    c 2, 35% at c 0.25), which the published data cannot show (a published
    0 can be a sampled 0). Bins below 3 are therefore read with that in
    mind; they are reported only (§0 item 4).

* **Step A's result** (version 28; `~/s6_s28.txt`, `~/s6_oracle_check.txt`):
  - neither oracle arm meets §0 in either setting (§1's reading: "neither");
    the order of every bin's mean `e²` is realized < ceiling ≤ oracle-block
    < oracle (e.g. c 0.25, block groups, 30–100: 1.56, 2.13, 2.86, 5.38);
  - the substitution is aligned: the oracle's `Σ`, variances only, against
    each unit's own survey (`qd`, over rows with truth > 0) 0.88 (c 2) and
    0.86 (c 0.25), as the ceiling's 0.90 and 0.88 (the 12–14% below 1 not
    explained: `ω²` added, or rows whose error is always 0, unchecked);
  - but the oracle is not a faithful `Σ`: its full form gives `q` 0.67 and
    0.42 against its own `qd`. Unchecked reading: the survey's errors have
    near-exact combinations (raking, shared totals) that 400 redraws over
    215–455 rows cannot resolve and the shrinkage inflates;
  - the oracle moved the centres (raw squared error up to 3.4× the realized
    arm's at c 0.25), so the arm tests nothing about the correlation;
  - in **every** arm, raw squared error over posterior variance rises with
    the expected count (realized, c 2, block groups: 0.45 below 1, 1.04 at
    3–10, 1.87 at 100–300): the spread is misscaled with count whatever
    the survey's `Σ`.

## 29. The model's components against the truth, one at a time (version 29; approved 2026-12-08)

### 0. Why, and the rule

§27–28 changed one part at a time and read the whole posterior, so each
result had several possible causes. Here each component of the posterior is
tested **alone**, everything upstream of it held at SBG-M's truth, in the
order of the data-generating process, each with a pass rule fixed before
results. **The ladder stops at the first failure**: it is fixed (or the
difference between model and DGP is decided on with the user) and the
ladder resumes there. Two kinds of test:

* **(M) model = DGP?** The layer's distribution under the DGP (simulated,
  or exact where deterministic) against the one the model states, all else
  at the truth.
* **(I) inference = model?** Data simulated from the model's **own**
  assumptions at the truth; the code's posterior should then be calibrated
  (simulation-based calibration). A pass separates the code from the
  model's misspecification.

### 1. The data-generating process and the surveys (the user, 2026-12-08)

The true `Σ` of SBG-M's CAPI survey is not known (§28), so every test
through it is confounded. The components are therefore tested on surveys
whose `Σ` is known exactly, the CAPI survey last; and the DGP's support is
the model's.

* **DGP-A (all atoms).** As SBG-M (§25 item 2: `U_b ~ N(0, τ²I)`, the
  Dirichlet-multinomial with `α_b = κ (N_b/N_A) p_b`, the same seeds), but
  over **every atom**: `p_b ∝ exp(log b + Hθ + G U_b)` with the model's log
  base (`log q + d log γ`, ``log_base``), computed by the DGP's own code,
  not the engine's (so that C2 compares two computations). The truth's
  tables are `T0'` counts through the columns' map (checked by C1 on the
  PUMA's records), its functionals `G'` counts. Group quarters as now.
* **S0 (Gaussian, `Σ` by construction).** The leaves: true + `N(0, Σ_L)`,
  `Σ_L` the model's leaf covariance at the truth (``sigma_blocks`` at the
  true rows, composition inflation off); the rows that are not leaves the
  sums of the noisy leaves; the household totals the sum of the household
  table's noisy leaves, the totals module given that sum's exact covariance
  in place of its variance functions; group quarters exact. The model given
  `Σ_L` (composition totals inflated as always: their information goes
  through the totals module).
* **S1 (Bernoulli sample, `Σ` exact by design).** Every unit of the
  realized population (households and group-quarters persons) sampled
  independently with `π` = the CAPI design's effective interview rate,
  `1/8 × (0.55 + 0.45 × 0.63/3) = 0.0806`; Horvitz–Thompson estimates of
  every row and of the household totals; no raking, no nonresponse
  adjustment. Given the truth, per block group
  `Cov = (1 − π)/π · Σ_units t_i t_i'` (`t_i` a unit's row contributions;
  tract rows the sums; the standard variance of a Horvitz–Thompson total
  under Bernoulli sampling); the model given it on the leaves and the
  totals module the households' exact covariance. Errors discrete and
  skewed for small cells, cross-table correlation included.
* **CAPI** (today's survey) last: only `Σ`'s estimation is then new (§28
  step B).

### 2. The components and their tests

DGP-A unless said; both settings (c 2 and 0.25, τ 2×); the replicates'
seeds as the driver's; "pass" pooled over replicates unless said.

| | component | kind | test | pass |
|---|---|---|---|---|
| C1 | tables from counts (`T0`, the columns' map, `E`, `D_b`) | M, exact | the model's operator on the current SBG-M truth (the PUMA's records) against ``truth.tables`` (the problem's own `X`) on the default rows | max abs difference ≤ 1e-6 |
| C2 | mean structure `p_b(U)`, `n_b E_p[g]` | M, exact | at `U_true`, the engine's `p_b` against DGP-A's; and, recorded only, against today's SBG-M (records only: the support difference, §3) | max abs difference ≤ 1e-10 (p), relative ≤ 1e-8 (means) |
| C3 | counts given `U` and `N_b` | M, closed form + simulation | the Dirichlet-multinomial's mean and covariance in closed form against the model's `n_b E_p[g]`, `c_b Var_p(g)` per functional at the true shares; 1000 draws per block group for the small cells' shape | variance ratio per expected-count bin 0.99–1.01 (exact: no Monte Carlo); mean equal to 1e-8; shape below 3 reported |
| C4 | the survey's `Σ` | M, simulation | S0 and S1: 400 redraws per replicate, the truth fixed: per row the variance against the exact `Σ`; per tract, each unit's own survey `q = e'S⁻¹e` against its exact expectation `tr(S⁻¹Σ)` (`S` = `Σ` + `ω²I`, as the model) | variance ratio by bin 0.95–1.05; pooled `q / E q` 0.97–1.03 |
| C5 | totals module | M | S0, S1: its mean and covariance of `N_b` against the truth | z sd 0.9–1.1; 90% coverage 0.85–0.95 |
| C6 | conditional allocation | I | `U_true`, true shares, `Σ_L`; the functionals drawn from the model's own Gaussian prior, `Y = T0'x + N(0, Σ_L)`; the exact conditional moments (``tract_joint_moments``, no sampling) | §0 items 1–3 in **every** bin |
| C7 | conditional allocation on the DGP | M | as C6 with DGP-A's counts and the S0, then S1, survey | §0 items 1–3 |
| C8 | `U`'s MAP and Laplace | I | `Y` from the model's collapsed likelihood at `U_true` and the true shares; `z_U` | z sd 0.9–1.1; share \|z\| > 1.96 0.04–0.06; \|mean\| ≤ 0.05 |
| C9 | `U` on the DGP | M | the same fit to S0's, then S1's, survey of DGP-A (true shares) | as C8 |
| C10 | the assembly (the draws of `U` and the totals, then the allocation) | I, then M | the full posterior on model-simulated data; then DGP-A with S0, then S1 | §0 |

The stages: **no survey** (C1–C3), **S0** (C4–C10), **S1** (C4, C5, C7,
C9, C10), **CAPI** (`Σ`'s estimation). The rule of §0 throughout.

### 3. Differences already visible in the code (measured, not assumed)

1. **Support.** Today's SBG-M draws counts over the PUMA's records only;
   the model's `p_b` is over every atom with a finite log base, which
   includes other PUMAs' atoms unless `γ` is 0. DGP-A removes the
   difference; C2 records its size against today's SBG-M (whether the
   model's support is realistic is a question for the real data, later).
2. **The overdispersion factor: no difference** (corrected in version 29;
   the draft said otherwise). The engine's ``covariance_weights`` gives
   each block group its own `c_b = N_A (N_A + κ) s_b² / (1 + κ s_b)`, which
   is the DGP's `N_b (N_b + α_b)/(1 + α_b)` with `N_b = N_A s_b`,
   `α_b = κ s_b` (algebra, and equal to rounding on a small example). The
   single `φ = (N_A + κ)/(1 + κ)` (``dirmult_phi``) enters only the realized
   MAP, whose shares are recorded, not drawn from. C3 checks it on the data.

### 4. Code and order

``experiments/latent/step6_components.py``: the driver's setup, DGP-A,
S0 and S1, and a ``--component`` per test, each writing a short report;
the DGP and the surveys in ``latent/`` (``latent/components.py``). Built
and run stage by stage: first DGP-A and C1–C3 (one short job); S0 and
C4–C10 after their results are in this section; then S1.

* **Stage 1 as built** (version 29): ``latent/components.py`` (DGP-A, its
  own ``p_b``; the Dirichlet-multinomial's closed-form moments, checked
  against 40,000 simulated draws on a small example: within 1%);
  ``step6_components.py --components c1 c2 c3``. C3's shape: 1000 draws in
  10 block groups spread over the kept ones, replicate 0 of each setting.
* **Stage 1's results** (`~/s6_c123.txt`, commit `80df9fa`; both settings,
  10 replicates):
  - **C1 passes exactly** (0 difference on 7880 kept rows, every replicate).
  - **C2 passes** (max |p| difference 1.5e-15; means 2e-14): DGP-A and the
    engine have the same mean structure. **But the model's support is not
    today's SBG-M's.** The log base is finite on all 155,047 atoms
    (`γ` > 0); the PUMA's records are 2,329 of them, and at `U_true` the
    model puts a median 0.82 (0.52–0.98 over block groups) of each block
    group's mass **off** the PUMA's records. Today's SBG-M (records only)
    therefore differs from the model's mean structure everywhere: by
    DGP-A's expected count, SBG-M's means are lower for small cells and
    higher for large (mean relative difference −0.59 below 0.1, −0.18 at
    3–10, +0.10 to +0.13 above 100; mean |relative| 0.12 above 1000 to 0.92
    below 0.1), much the same in both settings. Every SBG-M experiment of
    §25–28 had this misspecification of the mean structure. Whether it
    explains §27–28's misscaling is for the S0 stage (DGP-A) to show;
    which support is realistic for the real data is a separate question.
  - **C3's moments pass exactly** (variance ratio 1 to 4e-16, means equal):
    the model's Gaussian has the Dirichlet-multinomial's mean and
    covariance. **The shape** (reported only below 3 by the rule, but
    notable above): the draws inside the Gaussian's central 50% interval,
    nominal 0.50, are 0.67 (c 2) and 0.92 (c 0.25) at expected count 3–10,
    0.52 and 0.87 at 10–30, 0.51 and 0.57 at 30–100, about 0.50 above;
    skewness 2.7 and 6.3 at 3–10. So the Gaussian is a poor shape for the
    counts below about 10 (c 2) and 30 (c 0.25), which bears on §0's bins
    from 3 at c 0.25 (§28 item 4).
* **Stage S0 as built** (version 29; the user's "build it", 2026-12-08):
  ``latent/components.py`` adds ``gaussian_prior_draw`` (the model's own
  Gaussian prior per block group, ``n_b p_b`` and ``c_b(diag p_b − p_b p_b')``;
  checked on a small example over 100,000 draws: every draw sums to ``n_b``,
  mean error 0.007, covariance relative error 0.003).
  ``step6_components.py --stage s0 --task k`` runs one setting and replicate
  (``step6_components.sbatch``, a job array, 8 cores); without ``--task``, the
  report from the tasks' files. As section 1–2, with these choices:
  - DGP-A's `U` is SBG-M's (the same seed); `N_b` the problem's units;
    `N_A` given to the model is the truth's.
  - `Σ_L` and the model's `Σ` are ``sigma_blocks`` at the **true** rows with
    the variance model fitted to the real data (as `run_unit`); `Σ_L` with the
    composition inflation off (`kappa = 0`), the model's with it on. S0 draws
    the leaves only; aggregate rows are their sums.
  - Dataset **I** (the model's own assumptions): counts from
    ``gaussian_prior_draw`` at the truth's `p`, `n`, `c`; rows with noise from
    the model's `Σ` (inflation and the unobserved rows included); its
    households for C10, `N + N(0, Sx)`. Dataset **M**: DGP-A's counts with S0.
  - C4 pools `q/n` over `--redraws` (400) surveys; C10 uses 200 draws on the
    fitted cells, the totals and B23025, B25044, scored at both levels.
  - Pass rules as section 2; C6 is ruled in every bin (its truth is
    Gaussian), C7 and C10 from bin 3.
* **Stage S0's results** (`~/s6_s0.txt`, commit `afaab9c`; both settings, 10
  replicates): C4, C5, C6 (every bin), C8 and C10-I pass; **C7 fails first**
  (U and the shares at the truth, DGP-A's counts with S0's survey): small
  cells (3–30) over-covered at the centre with heavy tails, as C3's shape
  predicted; large cells (≥ 300) with the mean below the truth (mean e to
  −0.58 per block group, −0.83 per tract at c 0.25) and err2 to 2.4. C9 and
  C10-M fail downstream. C8's z mean is 0.050 in both settings (the bound).
  Derived here: at the true `U` and shares the conditional mean is linear in
  `Y` with a fixed sd, so `E e = 0` whatever `Σ` if the counts have the
  model's mean, and `E e² ≤ 1` if also its covariance and the model's `Σ` is
  at least the truth's; the large-cell result breaks both, unexplained.
* **C7's split as built** (the user's "build the 2x2 split", 2026-12-09):
  ``step6_components.py --stage s0x``: at `U_true` and the true shares,
  counts {the model's Gaussian (`gaussian_prior_draw`), DGP-A} × noise {the
  model's `Σ`, S0's `Σ_L`}, one noise draw of each kind shared by both count
  draws; the exact conditional on the reduced functionals (cells only).
  `gm` is C6's design, `dl` C7's. Also each count draw against the model's
  prior given `U` and the shares, `z = (truth − n E g)/√(c Var g)` (mean 0,
  mean square 1 if the moments match). Means and mean squares reported with
  standard errors clustered by replicate and tract. C6 and C7 no longer list
  the totals (fixed by the shares, sd about 0).

