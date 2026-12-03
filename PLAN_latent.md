# Plan: solving the latent-population PMEDM

> **Status: fixed.** This is the agreed work plan for the model in
> `MODEL_latent.qmd`. Change it only when the plan itself changes, and
> record each change below. Lower-level plans for individual steps live in
> their own files and refer to the step numbers here.
>
> | version | date | change |
> |---|---|---|
> | 1 | 2026-11-17 | initial plan |
> | 2 | 2026-11-20 | step 3 failed its decision rule; step 3b added as its review: the basis of the zone deviations (`PLAN_latent_step3b.md`), deciding whether they stay before step 4 |
> | 3 | 2026-11-22 | step 4b added (`PLAN_latent_step4b.md`): the Dirichlet-multinomial realized level of model version 4, with the PUMA total known and block totals random; run if step 4 finds the posterior over-confident |
> | 4 | 2026-11-23 | step 4b found K2 ($\kappa \approx n_A/4$) close to calibrated, with $\tau$ at its grid's edge; step 4c added (`PLAN_latent_step4c.md`): $(\tau, \kappa)$ chosen jointly, a wider band for never-used tables, and an optional post-stratified simulation |
> | 5 | 2026-11-24 | step 4c failed only on zone totals, traced (arm P0) to the survey's totals used both in the prior shares and in $Y$; step 4d added (`PLAN_latent_step4d.md`, draft): the free-shares realized level of the draft model version 5 (`MODEL_latent_v5_draft.md`), one arm on simulation S |
> | 6 | 2026-11-24 | step 4d (free shares) failed only on zone totals; its review found the model's composition pulling the totals and a totals module from the unit-type cells and $N_A$ alone calibrated; step 4e added (`PLAN_latent_step4e.md`, draft): the cut form of the draft model version 5 (`MODEL_latent_v5_draft.md` §7) |
> | 7 | 2026-11-24 | step 5 made unconditional and redefined (`PLAN_latent_step5.md`, draft): the target is draws of the realized populations, which stage 2's Gaussian (real-valued, can go below zero) does not give, whatever step 4 finds. Piece C3 becomes an exact sampler for $C$ given the parameters, with the parameters drawn as in stage 2 (a hybrid); C4, full parameter MCMC, is deferred. Versions 1–6 had made step 5 conditional on rare groups failing, which conflated the posterior's accuracy for linear functionals with delivering the target |
> | 8 | 2026-11-30 | step 5's regional run under-covered households by size (7+ households 6.6% low); its diagnostics traced the lean to the fit of $U$ through the Gaussian collapsed likelihood, whose scatter covariance depends on $p(U)$. Step 5b added (`PLAN_latent_step5b.md`): piece C4 narrowed to $U$, a joint MCMC of $(U, C)$ given the totals (HMC on $U \mid C$, step 5's sampler for $C \mid U, Y$), to tell an artifact of the collapse from a property of the model |
> | 9 | 2026-12-01 | open items for step 6 collected in one section ("Open items for step 6"), with the compute projection for block-group runs and its levers (batched U updates, a GPU path, restricted supports); no change to the steps |
> | 10 | 2026-12-01 | step 5b's regional run (`PLAN_latent_step5b.md` §9): the household-size lean is the model's, not the inference's; joint MCMC not adopted; the step 6 items updated (the lean, and the recommended stage 3) |
> | 11 | 2026-12-02 | S-cal (calibrated weights) made a reference simulation beside S from here on; the household-size lean recorded as a known, modest limitation (`PLAN_latent_step5b.md` §10); the step 6 items updated (running the C3 sampler on S-cal) |
> | 12 | 2026-12-02 | step 5c added (`PLAN_latent_step5c.md`): S-calR, the calibrated simulation with a covariance from 80 replicate weights (rank 80, as the ACS's), for stage 2 and C3 on the sampler's low-rank backend; it replaces step 4c's S-cal as the reference if it passes |
> | 13 | 2026-12-03 | step 5c's finding recorded in the step 6 items: the replicate covariance's rank (shrinkage toward its diagonal) |
> | 14 | 2026-12-03 | step 5c's C3 result recorded in the step 6 items (pinned, not tested): a diagonal covariance may double-count tables that measure the same households; step 5c's §5 rule sends the model review on to the basis |
> | 15 | 2026-12-03 | the model review closed (`PLAN_latent_step5c.md` §10): the basis not tested; the household-size lean recorded as a known limitation with step 5c's evidence (C3 on S-calR); S-calR not adopted as the reference; step 6 next |
> | 16 | 2026-12-03 | step 6 split: first one PUMA (4701502; `PLAN_latent_step6.md`), with a block-group simulation (SBG, truth from today's PMEDM's allocation) and the real data, stage 2 then C3; then the five test PUMAs; then statewide |
>
> "Derived here" marks derivations made for this project, not taken from
> the literature.

## Pieces

### A. Inputs

| piece | what | status |
|---|---|---|
| A1 atoms | statewide units (households and group-quarters persons) with $z_i$ (stage 1, $d = 16$), $x_i$, $w_i$ | exists (`stage1_v2` run) |
| A2 contributions $T$ | $t(x_i)$ for every block-group and tract cell, over statewide atoms | table definitions exist in `assemble/`; a statewide build is needed, by import only |
| A3 $Y$, $\Sigma$, $D_b$ | published block-group and tract tables, replicate covariance, nesting | exists (`build_puma`, `Sigma`) |
| A4 $N_b$ | units per block group (households plus group-quarters persons) | derivable from the tables; treated as known |
| A5 basis $h$ | decoder category probabilities, quadratic in $z$, kernel features on $z$ | decoder and quadratic exist; kernel is new |
| A6 $d(P,i)$, $\gamma$ | distances between PUMAs from adjacency | adjacency exists (`make_regions.py`) |

### B. Parameters

* **B1. $\theta_P$ from the PUMA's records.** A concave, $K$-dimensional
  Newton fit: tilted statewide atoms match the PUMA's weighted mean of $h$.
  No tables. Carries the reproduction check, so it is also the test bench
  for $h$ and $\gamma$.
* **B2. Collapsed-likelihood engine.** Builds $m(\theta)$ and $S(\theta)$
  and applies $S^{-1}$ and $\log\det S$. $S$ has one row per published
  block-group and tract cell (order $10^4$ per PUMA): diagonal plus survey
  low rank (80 replicates) plus one $J\times J$ term per area, with tract
  rows coupling block groups. The per-area term
  $N_b T'\mathrm{diag}(p_b)T$ costs about $\sum_i \mathrm{nnz}(t_i)^2$ per
  area. The hardest computational piece; the gradient of $\log\det S$ is
  the hardest part of it.
* **B3. MAP for $u_b$ and $\tau$.** About $B\times K$ parameters, L-BFGS
  using B2. The gradient of $m$ needs $\mathrm{Cov}_{p_b}(h,t)$ per area.

### C. Realized populations

* **C1. Conditional PMEDM MAP** per tract over statewide atoms, base $p_b$,
  weight $N_b$. About 15 million pairs per PUMA: GPU path.
* **C2. Stage 2 Gaussian conditioning.** Closed form with B2's solver;
  batched solves for many functionals.
* **C3. Samplers for $C$.** Exact MCMC for $C$ given a parameter draw:
  swap moves within a zone with mixture proposals (occupancy, the realized
  MAP, the superpopulation; tables-informed if needed), incremental residual
  updates, chains batched (CPU or GPU). The target's draws come from here
  (version 7).
* **C4. Samplers for the parameters.** Collapsed HMC, or Gibbs with C3.
  Deferred (version 7): the parameters are drawn as in stage 2. Version 8:
  Gibbs with C3 for $U$ (HMC on $U \mid C$), $\theta$, $\tau$, $\kappa$ fixed
  (step 5b).

### D. Validation

* **D1. Reproduction check**, inside B1.
* **D2. Regional run**, adapted: the region plays the PUMA, its zones
  (PUMAs) play the block groups.
* **D3. Block groups**: PUMA 4701502 against today's PMEDM on held-out
  tables.

## Order

Each step is chosen by what it decides. Steps 1 and 2 are cheap and can
stop the work before the expensive pieces are built.

| step | pieces | decides | uses tables |
|---|---|---|---|
| 1 | A1, A2, A5, A6, B1, D1 | whether $h$ can locate a PUMA in type space (rare groups especially); the cost and gain of statewide variety; $\gamma$ | no (tables only as checks) |
| 2 | B2 prototype, information diagnostic | whether $S$ is computable at PUMA scale; whether the tables identify $u_b$ | yes |
| 3 | B3, C1, D2 | MAP accuracy against today's PMEDM, with truth | yes |
| 3b | B3, C1, D2 with a separate deviation basis | whether the zone deviations stay, and on which basis; $\tau$ chosen by held-out tables | yes |
| 4 | C2, D2 coverage | whether the posterior is calibrated | yes, with $Y$ drawn with survey error |
| 4b | C2, D2 coverage under model version 4 | whether the overdispersed realized level is calibrated, and $\kappa$ | yes, as step 4 |
| 4c | as 4b, with $(\tau, \kappa)$ chosen jointly | whether the posterior is calibrated with both chosen together | yes, as step 4 |
| 4d | C2, D2 coverage under the draft model version 5 | whether free zone shares (the survey's totals used once) calibrate the zone totals without harming the other classes | yes, as step 4 |
| 4e | as 4d, the cut form | whether totals from the unit-type cells and $N_A$ alone, with the composition fitted given them, calibrate every class | yes, as step 4 |
| 5 | C3 | draws of the realized populations: an exact sampler for $C$ given the parameters, checked against stage 2 and calibrated on the regional run | yes |
| 5b | C4 (for $U$), C3 | whether the household-size lean is an artifact of the Gaussian collapse or the model's; if calibrated, the inference for step 6 | yes |
| 5c | C2, C3 on simulation S-calR | whether stage 2 and C3 are calibrated, households by size included, under calibrated weights with a replicate-weight covariance | yes |
| 6 | D3 | the real application, reporting draws of $C$ (step 5); first on 4701502 with a block-group simulation (`PLAN_latent_step6.md`), then the five test PUMAs, then statewide | yes |

## Adopted defaults

* **The information diagnostic comes before any MAP fitting** (step 2).
* **$h$ candidates for step 1:** decoder category probabilities (7 and 37
  attributes), quadratic in $z$, and a kernel basis with 100 to 200
  centres.
* **Leave-zone-out support is standard for the regional run's coverage
  test** (and available for MAP scoring): when fitting a zone, its own
  records are dropped from the support.
* **Simulations: S and S-cal** (version 11). Every validation from here on
  runs on S-cal (S's Bernoulli sample with weights raked to region-level
  controls: households, group-quarters persons and persons by sex × broad
  age; step 4c) beside S; step 5c defines its replicate-weight form,
  S-calR (a systematic sample with successive difference replicates). Real ACS estimates come from calibrated weights, so S-cal is
  the closer of the two to real data; S stays for comparison with steps 4–5.
  Results are reported for both, and a decision rule names which it is
  judged on.

## Analysis findings

1. **The tables may barely identify $u_b$.** The tables' information about
   a block's deviation is approximately (derived here)
   $$
   I_b \approx N_b^2\, \mathrm{Cov}_{p_b}(h, t)\, D_b' S^{-1} D_b\,
   \mathrm{Cov}_{p_b}(t, h).
   $$
   With large block-group survey variance it may be small next to the
   prior $1/\tau^2$. Then blocks collapse to $\theta_P$ and differ only
   through the realized level, which the weight $N_b$ holds tightly. Step 2
   computes it at $\hat\theta_P$ before B3 is built.
2. **The MAP of $\tau$ tends to collapse to zero** (joint MAP over a
   variance and its random effects is degenerate; recalled from the
   Bayesian literature, to verify). Fix $\tau$ on a grid for the first
   MAP, or estimate it from a Laplace-approximate marginal likelihood.
3. **The existing PMEDM solver serves as C1** (derived here). Over (unit,
   block) pairs, $\mathrm{KL}(r\Vert q) = \sum_b \pi_b \mathrm{KL}(r_b\Vert
   p_b) + \mathrm{KL}(\pi\Vert\pi^0)$, with $\pi$ the blocks' shares. With
   $q_{ib} = (N_b/N)\,p_{bi}$ and weight $N$, the existing solver solves the
   conditional PMEDM plus a term letting block totals move. Fix the shares
   when $N_b$ is known; the extra term models uncertain $N_b$. `solvers/`
   needs no change.
4. **The regional run is optimistic for support-based methods.** Each
   zone's true records are among the statewide atoms; real block groups'
   residents mostly are not in the PUMS. Comparisons with today's PMEDM
   stay fair (same advantage), but absolute accuracy and coverage are
   flattering. Hence the leave-zone-out default above.

## Open items for step 6

The real application at block-group scale, statewide. Collected from steps
4e, 5 and 5b; none is decided yet. "Projected" marks estimates derived here
from the step 5b pilot's timings (knoxville_core: 0.63 s per joint sweep, 4
chains on 16 threads), not measurements.

**Model and data**

* **Group-quarters by tract:** block-group unit totals when group quarters
  are published only by tract (the totals module, step 4e).
* **Small or empty block groups** in the Gaussian totals module (non-positive
  or very uncertain totals).
* **Tract rows couple block groups:** tables published by tract tie a
  tract's block groups together; the sampler's per-zone covariance backend
  gives way to the low-rank one, at a higher cost per move.
* **The household-size lean, a known modest limitation**
  (`PLAN_latent_step5b.md` §9–§10, `PLAN_latent_step5c.md` §10): large
  households come out short whatever the inference (joint MCMC included),
  `κ` or the support: 7+ households 3–5% low under uncalibrated survey noise
  (simulations S and G; z about +0.4 to +0.6, 90% coverage 0.83); under
  calibrated weights about 2% by stage 2 on S-cal, and 3.8% by C3 on S-calR
  (z +0.32, 90% coverage 0.897, within the band). Not traced to a cause; the
  basis was not tested (step 5's diagnostics found size indicators in `g`
  did not help). The model review is closed; re-check households by size in
  step 6's validation.
* **The C3 sampler on S-cal** (needed for the version 11 default): the
  totals module requires S's per-zone covariance blocks (under S-cal the
  calibrated households pin the zone totals nearly exactly), and S-cal's
  covariance runs across zones (`FullSigma`), which the sampler's per-zone
  backend does not take: the low-rank backend, as tract coupling needs
  anyway.
* **The replicate covariance's rank** (`PLAN_latent_step5c.md` §8–§9): with
  80 replicates against roughly 700–1,000 fitted cells, the replicate
  covariance plus `ω²` left most directions with about 1% of the survey
  variance; stage 2 then covered the fitted cells' truth at 0.708 (90%) and
  C3 did not mix. Shrunk to its diagonal (`λ = 1`; the earlier pipeline's
  `Sigma(α)` at `α = 1`) the fitted cells passed. Simulation G's `α = 0.01`
  hides this, since its data are drawn from that covariance. For step 6:
  `α` near 1 (or chosen from the data), not 0.01; whether the exact nesting
  of tract and block-group rows (zero in every replicate) should be kept
  while the rest is shrunk is open.
* **Overlapping tables under a diagonal covariance** (pinned;
  `PLAN_latent_step5c.md` §10; a hypothesis, not tested). On S-calR at
  `λ = 1`, C3 covered households of 1 and 2 persons at 0.64 and 0.72 (90%),
  unbiased and too narrow. Household size and household type's two
  living-alone cells, both fitted, are the same weighted count of the
  1-person households; a diagonal `Σ` takes them as two independent
  measurements. The same applies to real tables that overlap (and to the
  tract/block-group nesting above). The test, when taken up: stage 2 at
  `λ = 1` with the redundant cells merged or dropped; or keep the exact
  linear dependencies while shrinking the rest.
* **Stage 3** (recommended by step 5b, §9): C3 with each parameter draw's
  `U` drawn from the Laplace approximation around the fixed-covariance fit
  (its spread matches the exact joint posterior's; its centre is nearer than
  the cut MAP's).

**Sampler and compute**

* **Lumpiness:** a block group of about 600 households occupies at most
  about 600 of the 155,047 records; the counts' state should be sparse, and
  the moves' efficiency at that sparsity is unmeasured.
* **Memory:** the kernel proposal (e) keeps tables of about 74 MB per
  (zone, chain) slot: about 130 GB per PUMA at 70 block groups and a draw
  batch of 25. Drop proposal (e) (the third pilot found its kernel route of
  little value) or share its tables across a PUMA's block groups.
* **The `U` update dominates** (projected): each block group's HMC update
  touches every atom, about 0.125 thread-s per slot and sweep, against about
  0.5 thread-s for a whole PUMA's `C` moves per chain. At about 70 block
  groups per PUMA and phase 3's schedule (about 21,500 chain-sweeps), about
  3.5 node-hours per PUMA and about 200 node-hours for Tennessee (about 55
  PUMAs, to verify), before any loss of mixing.
  - **Batch the `U` update** as matrix products: for a PUMA's slots
    together, the logits `log base + G U'` and the feature means `G'p` are
    two dense products per leapfrog step (the slots share the atoms and
    `G`); a tuned BLAS runs these far faster than today's per-slot numba
    loop (about 1 Gflop/s per thread). Projected: about 20–30 times faster
    on CPU, `U` then cheaper than `C`; about 0.3–0.4 node-hours per PUMA.
    The step 5b gate checks it unchanged.
  - **A GPU path** for the batched `U` update, in double precision (single
    precision would shift the target): projected a further 1.5–2 times end
    to end, since the `C` moves stay on the CPU (sequential, branchy); the
    transfers per sweep (occupied records out, concentrations `κ s p` back,
    about 2 GB) are tenths of a second at most. Only if a block-group pilot
    shows `U` still dominating, and GPU nodes are available (the campus
    partition has none).
  - **Restricted supports:** keeping for each PUMA only the atoms of
    non-negligible base weight (with `γ = 0.5` per adjacency step) shrinks
    `M`, and the `U` update's cost with it, on either platform; the weight
    left out needs checking.
* **Mixing at block-group scale** is the main unknown: about 2,200 `U`
  coordinates per PUMA (against 128–192 in the regional run), much sparser
  `C`, tract coupling. A block-group pilot measures it before any schedule
  is set.
* **Set-up:** the realized MAP's dense Hessian (C1's GPU path) and the MAP
  of `U` with about 2,200 coordinates per PUMA.

## Smaller notes

* Group-quarters persons are atoms like households; $N_b$ counts both, and
  the reproduction check includes group-quarters type.
* $\gamma$ enters both the PUMA reference and the block superpopulation; it
  is chosen in step 1.

## Constraints

* No changes to `src/pmedm_vb/assemble/`, `src/pmedm_vb/solvers/`, existing
  `src/pmedm_vb/data/` modules or existing experiments. New code under
  `src/pmedm_vb/latent/` and `experiments/latent/`, importing the rest.
* Census API calls only on the ISAAC login node or dtn1/dtn2; batch jobs
  run offline.
