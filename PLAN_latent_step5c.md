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
