# Plan, step 5c: a calibrated simulation with replicate-weight covariance

> **Status: fixed.** Step 5c of `PLAN_latent.md` (version 12), for model version 5 in its cut form (`MODEL_latent.qmd`
> version 5), with C3 as stage 3 (`PLAN_latent_step5.md`). Once approved,
> change it only when the plan itself changes, and record each change below.
>
> | version | date | change |
> |---|---|---|
> | 1 | 2026-12-02 | approved; every item of §7 as drafted |
> | 2 | 2026-12-02 | the build found version 1's replicate variance about 5–16× the sampling variance (PUMS factors shared by a record's sampled copies); replicate factors now generated for the sample by successive difference replication, on S-calR's own systematic 1-in-8 sample (§2); a Monte Carlo variance check added (§4); compute updated from the build's benchmark (§6) |
> | 3 | 2026-12-02 | checked against the ACS's documentation (ch. 12, 2022): the factor formula, order 80, 4/80 and the systematic design confirmed; the Hadamard matrix's first row (all ones) no longer used, rows paired as in the chapter's example (§2) |
> | 4 | 2026-12-02 | approved; §8: the results on replicate 0 (stage 2 and C3 fail on fitted and rare cells, too narrow and unbiased; C3 does not mix) and a test of the covariance's rank: stage 2 on S-calR with the replicate covariance shrunk toward its diagonal |
> | 5 | 2026-12-03 | §9: the §8 arms' results; reviewed (rule 2 of §8): `λ = 1` adopted as S-calR's covariance; C3 reruns on it (block backend); a diagnostic scores stage 2 against the survey's own estimates as well as the truth |
> | 6 | 2026-12-03 | §10: C3 at `λ = 1` on replicate 0: mixes, calibrated in every class but households by size (90% 0.830); §5's second rule applies, the model review resumes (the basis next); by size, the failure is households of 1 and 2 persons, unbiased and too narrow (hypothesis: the diagonal `Σ` double-counts household size and household type's living-alone cells); for review |
> | 7 | 2026-12-03 | reviewed: the double-counting hypothesis pinned for step 6; the basis not tested; the model review closed with the household-size lean recorded as a known limitation; step 6 next |
>
> "Derived here" marks derivations made for this project, not taken from
> the literature. "From memory" marks a literature claim not yet checked
> against its source.

## 1. Why

`PLAN_latent.md` version 11 makes a calibrated simulation a reference beside
S, because real ACS estimates come from calibrated weights, and step 5b's
model review (`PLAN_latent_step5b.md` §10) found the household-size lean
mostly gone under step 4c's S-cal (stage 2: sizes 1–6 unbiased, 7+
households 1.9% short, within the band).

Step 4c's S-cal estimates its covariance by linearization: a full-rank
matrix over cells × zones (about 700–1,000). Two problems follow:

* **It is not what real data give.** The ACS publishes variances from 80
  replicate weights (the variance replicate estimate tables), so a real
  table covariance has rank at most 80 plus a diagonal.
* **The C3 sampler cannot use it at reasonable cost.** Its low-rank backend
  costs about the rank per move.

This step defines **S-calR**: S-cal's calibrated sample with a covariance
from 80 replicate weights, as the ACS computes it. It has rank at most 80,
so the sampler's existing low-rank backend (`Σ = D + LL'`, gated in step 5's
phase 1) runs it with no new backend. Then it re-runs stage 2 and C3 on it.

## 2. Design

**The draw (S-calR).** Per (region, replicate), with S's seeds and S's
realized population:

1. **Sample:** a systematic 1-in-8 sample of S's realized population, with
   S's seeds: the population's units (households and group-quarters persons)
   sorted by zone, then at random within the zone, and every 8th unit taken
   from a random start. It is S-calR's own sample, not S's Bernoulli sample:
   successive difference replication "was designed to be used with
   systematic samples for which the sort order of the sample is
   informative" ([ACS and PRCS Design and Methodology, version 3.0, 2022,
   ch. 12](https://www2.census.gov/programs-surveys/acs/methodology/design_and_methodology/2022/acs_design_methodology_ch12_2022.pdf),
   §12.2, citing Wolter 1984, Fay & Train 1995 and Judkins 1990), and on a
   Bernoulli sample it misses the random number sampled per zone (on fake
   data, zone totals' standard deviation about 30 from the replicates
   against about 770 by Monte Carlo; version 2).
2. **Weights:** design weights raked to region-level controls from the
   realized population, as step 4c's S-cal: total households, group-quarters
   persons, persons by sex × broad age (`calibration_variables`, `rake`).
3. **Replicate weights:** successive difference replication generated for
   the sample, in its sort order: the sampled unit in position `k` gets, in
   replicate `r`, `f_kr = 1 + 2^(-1.5) a_{R1(k),r} − 2^(-1.5) a_{R2(k),r}`,
   the ACS's formula (ch. 12, §12.2), with `a` a Hadamard matrix of order
   80 (Paley's construction from the prime 79) whose first row (all ones)
   is not used, as in the ACS; `f_kr` is about 0.29, 1 or 1.71 (the
   chapter's "approximately 0.3, 1.0, 1.7"). Rows are paired consecutively,
   `R1(k) = 2 + (k mod 79)`, `R2(k) = 2 + ((k+1) mod 79)` (rows numbered
   from 1), as in the chapter's worked example (Table 12-1); the ACS's own
   repeating sequence of 780 row pairs (Navarro 2001a) is not reproduced.
   A record's replicate base weight is `(1/π) Σ` of its sampled units'
   factors; each replicate is raked to the same controls (the ACS reruns
   its weighting, population controls included, per replicate; ch. 12).
   With orthogonal rows, `(4/80) Σ_r (Σ_k (f_kr − 1) z_k)²` equals the
   successive difference estimator `Σ_k z_k² − Σ_k z_k z_{k+1}` (derived
   here; checked numerically); the pairs cycle every 79 units. Version 1 carried each record's PUMS factors
   onto its sampled copies, which share them, so the replicate variance was
   about 5× (mean weight 21) to 16× (mean weight 90) the sampling variance.
4. **Tables:** every cell from the calibrated full-sample weights (`Y`) and
   from each replicate (`Y_r`).
5. **Covariance:** the ACS's successive-difference formula,
   `Σ̂ = (4/80) Σ_r (Y_r − Y)(Y_r − Y)'`, the ACS's variance from its 80
   replicate weights, whose diagonal is the published formula (4/80 times
   the sum of squared differences between the replicate and full-sample
   estimates; 4/R with R = 80 for SDR, ch. 12 above; Census Bureau, [ACS PUMS handbook 2021, ch. 5](https://census.gov/content/dam/Census/library/publications/2021/acs/acs_pums_handbook_2021_ch05.pdf);
   [ACS variance replicate tables documentation, 2010–2014](https://august.csscr.washington.edu/~data/ACS/5-Year/2010-2014/2014ACS-VR/document/2010_2014%205-year%20%20ACS%20Variance%20Replicate%20Tables%20Documentation.pdf);
   the off-diagonal from the same replicates, derived here), held as the
   factor
   `L = √(4/80) [Y_1 − Y, …, Y_80 − Y]` (stacked cells × zones, rank at most
   80), plus `d` = the zero-cell floor (as S) and `ω²` (as every simulation).
   The fitted cells' `Σ̂` couples zones; the held-out cells' variances, as
   S's, are scored only.

**The totals module.** Direct zone totals from the calibrated unit-type
cells, their covariance from `Σ̂`'s unit-type rows. Calibration fixes the
region's households and group-quarters persons, so the direct totals sum to
`N_A` exactly, in every replicate too, and `1'Σ_x 1 ≈ 0`: conditioning on the
sum is then the identity. The module passes totals that already satisfy the
constraint unchanged (a guard where `1'Σ_x 1` is below a tolerance), and
otherwise conditions as now.

**Inference.** As steps 4e and 5, at S's chosen `(τ, c)` pair per region (as
step 4c's S-cal), fitted from scratch:

* **Stage 2 (FScut):** the cut posterior with stage 2's Gaussian, as step 4e,
  with `Σ̂` low-rank.
* **C3:** step 5's regional run (cut MAP `Û`; 50 parameter draws, 4 states
  each; §8c's moves), on the sampler's low-rank backend: one stream per
  chain, a chain's zones updated in turn. The regional driver's draw batches
  keep each draw's stream a function of the draw alone.

**Scope.** Replicate 0 of the 13 regions first (13 units per arm); all 10
replicates (130 units) if the first passes §5's checks and the decision
needs the power.

## 3. Code

* `calibration.py`: `draw_calibrated_replicates` (the draw above) and a
  `ReplicateSigma` holding `d` and `L` (the engine's form, as `FullSigma`).
* `step4c_joint.Replicate`: the simulation `Scal_r` (S's seeds and pair).
* `free_shares.cut_totals` (or the drivers' totals module): the guard above.
* `step4e_cut.py` and `step5_regional.py` / `step5_pilot.build_real_unit`:
  `--simulation S|Scal_r`; the low-rank covariance for `Scal_r`; per-chain
  streams in the draw batches.
* `collect_step5.py` / `diagnose_step5.py`: unchanged; S-calR's output roots
  are compared with S's on the same units (`--compare-c3`).

## 4. Checks (gate, before any regional run)

* **The draw:** the factor's rank (at most 80); the replicates' raked
  controls met; the direct totals sum to `N_A`; the diagonal of `Σ̂` against
  step 4c's linearized S-cal variances on one region (reported, not a pass
  condition; the linearization assumes S's Bernoulli design).
* **The replicate variance (version 2):** on fake data at two weight levels
  (mean weights about 21 and 90), the replicate variance averaged over 200
  draws over the Monte Carlo variance of S-calR's estimates over the same
  200 systematic samples of one population, every cell: median between 1.0
  and 1.3 (the successive difference estimator ignores the finite
  population correction, so about `1/(1 − π) ≈ 1.14` is expected; derived
  here).
* **The totals module:** the guard passes calibrated totals unchanged;
  otherwise identical to the current module (S unchanged).
* **The sampler:** step 5's low-rank gate rerun (enumeration on a toy with
  `D + LL'`); a synthetic dry run of the regional driver on the low-rank
  backend; identical outputs for two draw-batch sizes; step 5's outputs on S
  unchanged.

## 5. Decision rules (fixed before results; thresholds as step 4c)

On S-calR, replicate 0 of the 13 regions, step 4c's bands for every class,
households by size included, for stage 2 and for C3:

* **Both pass, households by size included:** S-calR becomes the reference
  simulation for step 6's validation (`PLAN_latent.md`, replacing step 4c's
  S-cal there); the household-size lean is recorded as specific to
  uncalibrated survey noise.
* **Households by size fail under S-calR too** (90% coverage below 0.85 for
  C3): the lean is not only a property of uncalibrated simulations; the
  model review resumes (the basis next).
* **Another class fails:** report and review before step 6.

Reported beside every result: S on the same regions and replicates (the same realized
populations; S-calR's sample is its own).

## 6. Compute

The draw adds 80 raked replicates per (region, replicate): seconds. Stage 2
as step 4e (about 20 minutes per unit, projected). C3 on the low-rank
backend: per move about the rank (80) beside the block backend's per-zone
work; the 4 cold chains update their zones in turn, so that phase uses 4 of
16 threads; the 50 draw chains run in parallel as now. Version 1 projected
40–70 minutes per unit. The build's benchmark (fake data at
nashville_core's size; version 2) measured the low-rank backend at about
2.3× the block backend's cost per unit of work, projecting (derived here,
not measured on ISAAC) 1.5–3 hours per unit, about 20–40 node-hours for the
13 units, one job per region in parallel.

## 7. Resolved at approval

All approved as drafted.


1. S-calR as defined in §2, with replicate factors carried from the PUMS
   (a simulation device).
2. The ACS variance formula (4/80), checked against the Census Bureau's
   documentation (§2), applied to covariances.
3. Scope: replicate 0 of the 13 regions first, stage 2 and C3.
4. The decision rules in §5, and S-calR replacing step 4c's S-cal as the
   reference in `PLAN_latent.md` if it passes.
5. The step's name (5c) and its entry in `PLAN_latent.md`.

Version 2 (approved 2026-12-02): replicate factors generated for the sample
by successive difference replication (option 1 of the build's report), on
S-calR's own systematic sample.

Version 3 (approved 2026-12-02): the Hadamard matrix's first row unused and
rows paired as in the ACS chapter's example, after checking §2 against it.

## 8. Replicate 0's results and the covariance's rank (version 4, draft)

**Results** (replicate 0 of the 13 regions; S's units matched):

* **The replicate variances are calibrated.** The direct estimates' 90%
  intervals cover the fitted cells' truth at 0.912 (S: 0.892).
* **Stage 2 (FScut_r) fails on fitted and rare cells:** 90% coverage 0.708
  and 0.769 (S's FScut: 0.874 and 0.887), PIT U-shaped (fitted: 0.191 and
  0.209 in the end deciles), mean z about 0.05 (no bias); intervals over
  the direct standard error 1.13 (S: 1.55). B1, B2, joint pass and match S.
  The zone totals pass (0.931; intervals about a tenth of S's: the
  systematic sample fixes each zone's number sampled).
* **C3 does not mix:** R-hat up to 2.85, bulk ESS about 0.004 per sweep, no
  unit passes; agreement with stage 2 0.128 (rule 0.9). Its calibration
  (households by size 0.683 at 90%) is not interpretable.
* Compute: stage 2 3.4 CPU-hours for 13 units; C3 median 1.7 hours per
  unit, nashville_core 3.3.

**Hypothesis** (derived here, not tested). `Σ = ω² I + floor + LL'`, with
`LL'` of rank at most 80, is full rank, but outside `L`'s span (most of the
roughly 700–1,000 stacked fitted cells × zones) its variance is only
`ω² = (N / (n s))²` (`s = 3`): with a mean weight about 21, `ω ≈ 7`, about a
tenth of the standard deviation of a cell of 1,000 units at 1 in 8
(`√(7 · 1000) ≈ 85`). The truth's survey error is full rank. In those
directions the posterior follows the noisy `Y` with about 1% of the
variance it should have: intervals too narrow, unbiased, PIT U-shaped, as
seen; and C3's target is nearly singular there, so its moves are rejected.
S and S-cal carry survey variance in nearly every direction. The real
ACS's replicate covariance has the same rank, so the answer matters for
step 6 (`PLAN_latent.md`, B2).

**Test** (stage 2 only; C3 after it, §8's rules):

1. **A direct check, no fit** (every arm, and reported): with the truth's
   survey error `e = Y − T'C` (stacked fitted cells, `C` the realized
   population), `e'Σ⁻¹e / dim` for each covariance below. About 1 if
   `Σ` describes the error (derived here; roughly, since `Σ̂` is itself
   estimated); far above 1 if the hypothesis holds for `λ = 0`.
2. **Two stage 2 arms on S-calR**, each `step4e_cut.py --simulation Scal_r`
   with `Σ_λ = (1 − λ) LL' + λ diag(v) + floor + ω² I`, `v = diag(LL')` the
   replicate variances (unchanged for every `λ`):
   * `FScut_r_s0.5`: `λ = 0.5` (off-diagonals halved; still `D + LL'`,
     the sampler's low-rank form);
   * `FScut_r_s1`: `λ = 1` (the replicate variances alone, no
     off-diagonals; block-diagonal).
   Shrinking an estimated covariance toward its diagonal is standard
   (Ledoit & Wolf 2004; Schäfer & Strimmer 2005; both from memory); a
   data-driven `λ` is left for later.
3. **The totals module unchanged:** the replicate covariance of the unit
   totals, as now (they pass; only the cells' `Σ` changes).

**Code:** `ReplicateSigma` takes `λ` (`d` gains `λ v`, `b = √(1 − λ) L`);
`step4e_cut.py --sigma-shrink λ` (S-calR only; arm `FScut_r_s<λ>`); the
check of item 1 in each unit's `done.json`; `collect_step4e.py --arm`
accepts the new arms. Checks: `λ = 0` byte-identical to `FScut_r`;
`diagonal()` unchanged for every `λ`.

**Decision rules (fixed before results; step 4c's bands):**

* **An arm passes every class** (fitted and rare included): the hypothesis
  holds. S-calR's covariance becomes the passing `Σ_λ` (`λ = 0.5` if it
  passes, keeping the replicates' correlations; else `λ = 1`); C3 reruns on
  it (13 units; the block backend if `λ = 1`); §5's rules then apply,
  households by size included. `PLAN_latent.md` records for step 6 that the
  real covariance needs the published variances on its diagonal, not only
  `ω²`.
* **Neither passes, but the direct check is far above 1 at `λ = 0` and
  near 1 for a shrunk `Σ`:** the rank is part of the problem, not all;
  review (`ω²`, the totals module) before C3.
* **The direct check is near 1 at `λ = 0`:** the hypothesis is wrong;
  review.

**Compute:** two stage 2 runs, about 3.4 CPU-hours each (one job each);
the direct check is seconds per unit.

**Resolved at approval** (version 4, 2026-12-02): all as drafted.

1. The hypothesis as the next question, ahead of households by size.
2. The two arms (`λ = 0.5`, `λ = 1`) and the direct check.
3. The totals module unchanged.
4. The decision rules above.

**Build check on fake data** (5 zones, 19 fitted cells, so `dim` = 95 and
the factor's rank 77; mean weight about 90): the direct check averaged
over 30 draws is 6.3 at `λ = 0`, 1.01 at `λ = 0.5`, 0.91 at `λ = 1` and 198
for `ω²` alone. Even with `dim` barely above the rank, the unshrunk
covariance understates the error's spread outside `L`'s span. `λ = 0`
reproduces `FScut_r`'s covariance exactly; every `λ` keeps the diagonal.

## 9. The shrinkage arms' results and the review (version 5)

**Results** (replicate 0 of the 13 regions; 90% / 50% coverage; bands
0.85–0.95 and 0.42–0.58; direct check: median over units of `e'Σ⁻¹e/dim`):

| class | `λ = 0` | `λ = 0.5` | `λ = 1` | S's FScut |
|---|---|---|---|---|
| fitted | 0.708 / 0.342 | 0.829 / 0.436 | 0.858 / 0.466 | 0.874 / 0.480 |
| rare | 0.769 / 0.484 | 0.860 / 0.552 | 0.889 / 0.582 | 0.887 / 0.564 |
| total (58) | 0.931 / 0.586 | same | same | 0.828 / 0.448 |
| B1, B2, joint | pass | pass | pass | pass |
| direct check | 509 | 1.59 | 0.94 | — |

The direct check confirms the hypothesis (`ω²` alone: 807). `λ = 1`'s
fitted cells pass (PIT end deciles 0.107 and 0.133); its two fails are 50%
coverage above the band, on the conservative side: rare cells 0.582 (870
cells; binomial standard error about 0.017, ignoring correlation) and the
zone totals 0.586 (58 totals; about 0.066), the latter from the totals
module, the same in every arm. `λ = 0.5` stays too narrow on fitted cells.

**Review** (§8's rule 2, "neither passes every class"; decided with the
user, 2026-12-03): the hypothesis holds; `λ = 1` is S-calR's covariance
from here on; its two misses are read as noise on the conservative side,
not rerun on more replicates.

**Next:**

1. **C3 on S-calR at `λ = 1`** (13 units, replicate 0): `Σ` is then
   block-diagonal, so C3 runs on the block backend (as S;
   `step5_regional.py --sigma-shrink 1`). §5's decision rules then apply,
   households by size included.
2. **A diagnostic** (`diagnose_survey_scoring.py`, files only): the three
   arms and S's FScut scored against the survey's own estimates as well as
   the truth, per class. The paper on the Bayesian PMEDM found the
   correlations improve held-out tables against *published* estimates
   (coverage 0.85 at α = 0.01 against 0.72 at α = 1, its §5.1 and §6.3) and
   raised that the gain may reflect "which households happened to be
   sampled, which the held-out estimates share"; its simulation against the
   truth used α = 0.01 only (§4.5). If that holds here (derived here, a
   prediction): against the survey's estimates `λ = 0` does better on B1
   and B2 than `λ = 1`; against the truth, as above, no difference.

**The diagnostic's result** (2026-12-03; replicate 0, 13 units per arm; 90%
coverage; `|z|90` the median over units of the 90th percentile of
`|y − mean| / se`, `y` the survey's estimate):

| arm | B1 vs truth | B1 vs survey | B1 `|z|90` | B2 vs truth | B2 vs survey | B2 `|z|90` | fitted `|z|90` |
|---|---|---|---|---|---|---|---|
| `λ = 0` | 0.888 | 0.885 | 5.66 | 0.822 | 0.822 | 6.79 | 0.86 |
| `λ = 0.5` | 0.890 | 0.888 | 5.73 | 0.826 | 0.823 | 6.84 | 0.64 |
| `λ = 1` | 0.891 | 0.887 | 5.74 | 0.827 | 0.824 | 6.82 | 0.46 |
| S's FScut | 0.892 | 0.888 | 5.81 | 0.826 | 0.828 | 7.22 | 0.59 |

* The prediction is not borne out: against the survey's own estimates too,
  the held-out tables are the same at every `λ` (`|z|90` 1–1.5% lower at
  `λ = 0`, coverage within 0.003).
* The held-out predictions are 5.7–6.8 survey standard errors off at the
  90th percentile, against 1.34–1.61 published standard errors in the
  paper's block groups. Here the zones are PUMAs (`region_area`), where
  survey errors are small beside the model's error; a shared-noise gain of
  order one standard error would be swamped (derived here, a reading, not
  tested). The question needs block-group zones (step 6).
* The survey's own error against the truth, `|y − truth| / se` at the 90th
  percentile: 1.53–1.59 for S-calR, about the `1.645/√1.14 ≈ 1.54` the
  build's fake-data check implies (the replicate variance about 1.14× the
  sampling variance); 1.61–1.69 for S.

## 10. C3 at `λ = 1` (version 6)

Replicate 0 of the 13 regions, `step5_regional.py --simulation Scal_r
--sigma-shrink 1` (block backend), step 5's phase 3 settings. Stored-state
checks passed in 13 of 13 units (totals exact, no negative count, traced
equal to stored); the MAP converged in all 13.

* **Mixing:** every unit passes the version 3 rule's `R̂` part in every
  class (`R̂` at most 1.047; at least 99.2% of functionals below 1.01 in
  every class); median bulk ESS per sweep 0.82–0.97 by class; re-burn at
  most 18 of 30 sweeps. At `λ = 0` (§8) C3 did not mix. Compute: median 28
  minutes per unit, nashville_core 46.
* **Calibration** (90% / 50%; bands 0.85–0.95 and 0.42–0.58; S's C3 on the
  same 13 units, and stage 2 at `λ = 1` from §9):

  | class | C3, S-calR `λ = 1` | stage 2, S-calR `λ = 1` | C3, S |
  |---|---|---|---|
  | households by size (464) | **0.830 / 0.414** | — | 0.845 / 0.500 |
  | fitted | 0.855 / 0.464 | 0.858 / 0.466 | 0.871 / 0.480 |
  | rare | 0.880 / 0.576 | 0.889 / 0.582 | 0.884 / 0.548 |
  | B1 | 0.873 / 0.531 | pass | 0.874 / 0.530 |
  | B2 | 0.816 / 0.446 | pass | 0.814 / 0.449 |
  | joint | 0.891 / 0.529 | pass | 0.893 / 0.531 |
  | total (58) | 0.948 / 0.466 | 0.931 / 0.586 | 0.828 / 0.448 |

  Every class passes but households by size, below the band at 90% and at
  50% (464 cells; binomial standard error about 0.017 at 90%, ignoring
  correlation). Its PIT is heavy in both end deciles (0.110 and 0.159; S's
  C3: 0.078 and 0.162), and its intervals are about 21% narrower than
  under S (median width 501 against 636), as the zone totals' are about a
  tenth of S's (145 against 1,630).
* **Agreement with stage 2** at the MAP parameters (step 5's phase 3 rule,
  at least 90%): 0.751, failing as on S (0.652 on the same 13 units, 0.666
  on all 130); means agree within 0.1 sd in 85% of cells, variances in 86%.
  Step 5 read the gap as the Gaussian's error, the sampler being exact.

**Decision (§5):** the second rule applies. Households by size fail under
S-calR too (C3's 90% coverage 0.830, below 0.85): the lean is not only a
property of uncalibrated simulations, and step 5b §10's reading ("calibrated
weights remove most of it", stage 2's evidence on S-cal) does not hold for
the exact sampler on S-calR. S-calR does not become the reference
simulation (§5's first rule needs both to pass). The model review resumes,
the basis next; its plan is to be drafted. A possible reading, not tested:
under S-calR the pinned zone totals narrow the household counts' intervals,
so a bias of the size seen under S now falls outside them more often.

**By household size** (`diagnose_step5.py`, the 13 units; 58 zones each;
90% / 50% coverage, mean z, median relative bias of the posterior mean;
S's C3 on the same units from `PLAN_latent_step5b.md` §9 where recorded):

| size | C3, S-calR `λ = 1` | C3, S |
|---|---|---|
| 1 | 0.638 / 0.276; z +0.00; +0.1% | 0.81; z −0.34; +0.8% |
| 2 | 0.724 / 0.328; z −0.10; 0.0% | 0.81; z −0.31; +0.7% |
| 3 | 0.828 / 0.414; z −0.02; −0.2% | — |
| 4 | 0.897 / 0.466; z +0.18; −0.3% | — |
| 5 | 0.914 / 0.414; z −0.02; +0.3% | — |
| 6 | 0.879 / 0.483; z +0.14; −0.4% | 0.90; z +0.46; −2.6% |
| 7+ | 0.897 / 0.466; z +0.32; −3.8% | 0.83; z +0.44; −3.4% |
| persons in 7+ | 0.862 / 0.466; z +0.36; −4.0% | — |

The class fails on households of 1 and 2 persons, which are unbiased (mean
z about 0, bias at most 0.1%) and covered far too narrowly, PIT heavy in both
tails (size 1: 0.259 above 0.9, 0.190 below 0.1). That is not the
large-household lean, which persists at about S's size (7+ households 3.8%
short, z +0.32) but is covered within the band. Sampler and stage 2 agree on
these functionals (mean difference about 0.01–0.06 stage 2 sd), so the
narrowness is the model's at `λ = 1`, not C3's. The zone totals: C3 0.948 /
0.466, the module itself 0.931 / 0.586 (expected from 50 draws 0.908 /
0.537).

**A hypothesis** (derived here, not tested): household size (sizes 1 to 7+)
and household type are both in set A, and household type's two "living
alone" cells (`HHT` 4 and 6) sum to the 1-person households, so in a
simulated sample the two estimates are the same weighted count. At `λ = 1`
`Σ` is diagonal and counts them as two independent measurements of one
quantity, so the posterior is too sure of it; size 2 and the rest follow
through the pinned zone total. S's `Σ̂` (the sample's own covariance within
a zone) carries that dependence exactly, and so did `λ = 0`, at the cost of
§8's rank problem. If so, the failure belongs to `λ = 1`'s diagonal, not to
the model's basis, and the real ACS covariance has the same issue (step 6).

**Review** (decided with the user, 2026-12-03): the hypothesis is pinned for
later (`PLAN_latent.md`, the step 6 items), not tested now; §5's second rule
stands, and the model review goes on to the basis.

**The model review closed** (decided with the user, 2026-12-03): the basis is
not tested. Step 5's diagnostics had already found that household-size
indicators in `g` move the cut MAP's prior further from the truth (7+
households 0.849 of the truth, against 0.893 for `kern30`), and that with
the prior near the truth (0.981, the fixed-covariance fit with the
indicators) C3's posterior was still 3.0% short (`PLAN_latent_step5b.md`
§9), below both the prior and the survey's estimate. The lean is recorded
as a known limitation (`PLAN_latent.md` version 15): 7+ households 3–4%
short on S, S-cal and S-calR, covered within the band under S-calR (0.897).
The work moves to step 6.
