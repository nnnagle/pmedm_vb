# Plan, step 5b: joint MCMC for the deviations and the realized populations

> **Status: fixed.** Step 5b, a new step of `PLAN_latent.md`
> (piece C4, "full parameter MCMC", deferred in version 7; here for `U`
> only, with `θ`, `τ` and `κ` fixed), for model version 5 in its cut form
> (`MODEL_latent.qmd` version 5). It changes the inference, not the model.
> Once approved, change it only when the plan itself changes, and record
> each change below.
>
> | version | date | change |
> |---|---|---|
> | 1 | 2026-11-30 | approved; §7 resolved as recorded there |
> | 2 | 2026-12-01 | before any pilot result: §5's diagnosis judges the posterior's 7+ households (the hhsize functional of `C`), not the prior's under the joint posterior of `U`; the prior's is reported beside it. Why: on replicate 0 of the 13 regions, step 5 with `U` fitted with the scatter covariance fixed (and with household-size indicators) moved the prior's 7+ from 0.893 to 0.952 and 0.981 of the truth, while the posterior's 7+ bias moved only from −3.4% to −2.8% and −3.0% (`diagnose_step5.py --replicates 0`); a right prior does not make a right posterior, and the target is `C` |
> | 3 | 2026-12-01 | after the pilot (§8): the review of "between" sends step 5b to phase 3 with the HMC arm, settings in §8; the independence arm is dropped (no result within 12 hours); knoxville_core's narrow miss of the mixing rule is accepted at review, with longer burn-in and re-burn |
>
> "Derived here" marks derivations made for this project, not taken from
> the literature. "From memory" marks a literature claim not yet checked
> against its source.

## 1. Why

Step 5's regional run (C3: `U` from its Laplace approximation around the cut
MAP, `C` drawn exactly given `U`) passed every class of step 4c's but the
zone totals (the 50 parameter draws; `diagnose_step5.py`) and households by
size, which it under-covers by leaning toward small households: households
of 7 or more 6.6% low, 90% coverage 0.80. The household-size diagnostics
(`diagnose_step5_hhsize.py`, `diagnose_hhsize_tilts.py`,
`diagnose_fixed_covariance.py`) found:

* the prior at `U = 0` within 2% of the truth at every size; the fitted `Û`
  moves it (7+: 1.010 to 0.893 of the truth);
* not the sampler, not the basis's geometry; the shift is spread over the
  person-count tables;
* a mechanism (derived here): `U` is fitted with the Gaussian collapsed
  likelihood `Y ~ N(m(U), S(U))`, whose scatter covariance depends on `p(U)`;
  its `-½ log det S(U)` rewards moving mass off records that add much
  variance (small cells; households with many persons);
* with `S` held fixed while `U` is fitted (an estimating equation), about
  half of the shift goes; adding household-size indicators to `g` as well,
  7+ comes to 0.981 of the truth; the realized MAP's transfer to B1 is 1.1%
  worse.

The fixed-covariance fit departs from the model by construction. Sampling
`U` and `C` jointly targets the model's own posterior given the totals with
no Gaussian collapse, so it answers the question the diagnostics leave
open: **is the lean an artifact of the collapse, or a property of the
model?** If the joint posterior is calibrated, it is also the inference for
step 6.

## 2. What is sampled

The cut posterior of `MODEL_latent.qmd` version 5, unchanged: zone totals
`N` from the totals module; then, given `N`, the deviations `U` and the
realized populations `C` exactly:

$$
\pi(U, C \mid N, Y) \propto \prod_b \mathcal N(u_b; 0, \tau^2 I)\,
  \mathrm{DirMult}\big(C_b;\, N_b,\, \kappa s_b\, p_b(U)\big)\;
  \exp\!\big\{-\tfrac12\, e'\Sigma^{-1} e\big\},
\qquad e = Y - \textstyle\sum_b D_b T'C_b,
$$

with `s_b = N_b / N_A`. Fixed, as in step 5: `θ` (the records fit), `τ` and
`κ` (step 4c's pair for S), the basis `g` (`kern30`; §7 item 3 for the
augmented basis). Sampling `τ` or `κ` is left for later.

## 3. The sampler

A Gibbs scheme over two blocks, each updated exactly.

**(a) `C | U, Y`: step 5's sampler,** moves as §8c of `PLAN_latent_step5.md`
(single-unit mix with kernel `kern30`; one pile move per unit per sweep,
first record occupied, second from `r̂_b`). Only the target changes after a
`U` update: the concentrations `α_bi = κ s_b p_bi(U)` that its acceptance
ratios and the pile moves' exact conditional use. The proposal tables (the
kernel tables, `r̂_b`'s cumulative weights) stay built once, at `Û`:
Metropolis–Hastings corrects any proposal, so only efficiency depends on
them.

**(b) `U | C`: Hamiltonian Monte Carlo,** zone by zone (the zones are
independent given `C`). Y and `Σ` do not enter:

$$
\log \pi(u_b \mid C_b) = -\frac{\lVert u_b \rVert^2}{2\tau^2}
  + \sum_{i:\,C_{bi}>0} \big[\log\Gamma(C_{bi} + \alpha_{bi}) - \log\Gamma(\alpha_{bi})\big]
  + \text{const},
\qquad \alpha_{bi} = \kappa s_b\, p_{bi}(u_b),
$$

(the terms with `C_bi = 0` vanish), and, with
`w_bi = digamma(C_bi + α_bi) - digamma(α_bi)` (0 where `C_bi = 0`) and
`ḡ_b = Σ_i p_bi g_i` (derived here, from `∂p_bi/∂u_b = p_bi (g_i - ḡ_b)`):

$$
\nabla_{u_b} \log \pi = \kappa s_b \sum_i p_{bi}\, w_{bi}\, (g_i - \bar g_b) - u_b/\tau^2 .
$$

The sum over occupied records needs `p_bi` for those records only, but the
normalizer and `ḡ_b` run over all atoms: `O(M K)` per zone and gradient.
Mass matrix: the inverse of the negative Hessian of `log π(u_b | C_b)` at
the warm-up's end (`K × K` per zone). Step size by dual averaging in
warm-up (target acceptance 0.8; Hoffman & Gelman 2014, from memory), a
fixed number of leapfrog steps chosen in the pilot, randomly jittered.
HMC over MALA because `U` has about 200 coordinates per region and, from
memory, MALA's step must shrink faster with dimension (Roberts & Rosenthal
1998) than HMC's (Beskos et al. 2013).

**(b') The pilot's second arm:** an independence Metropolis–Hastings
proposal for `u_b` from the Laplace approximation of `π(u_b | C_b)`
(cheap if `U | C` is near Gaussian).

**(c) A sweep** = one sweep of (a), then one update (b) per zone, then the
`α` refresh. The pilot may set several (a) sweeps per (b) update.

**(d) The totals and the cut.** As step 5: `D` totals draws from the module,
one joint chain per draw, warm-started from a burned-in joint state (totals
adjusted as step 5's warm starts; `U` carried over), with a re-burn. Every
chain targets `(U, C) | N_d, Y`; the totals are never updated inside a
chain, which from memory (Plummer 2015) would not target the cut
distribution.

**(e) Code.** `U | C`'s gradient and the `α` refresh in numba, beside
`sampler_numba.py` (new code under `latent/`; `log Γ` from `math.lgamma`,
digamma by recurrence and its asymptotic series, checked against `scipy`);
the C sampler's target arrays made refreshable without rebuilding its
tables; CPU, the numba environment.

**Why the mixing may be acceptable** (derived here, an order of magnitude,
to be measured). Alternating `U | C` and `C | U, Y` is data augmentation,
whose rate, from memory (Liu, Wong & Kong 1994), is set by the fraction of
missing information. With `α_bi` near 0.005, `U | C` sees mainly which
records are occupied, about `κ s_b log(1 + N_b / κ s_b)` (≈ 3,000) per
zone; `Y`, through the scatter, informs `U` like about `κ s_b` (≈ 700)
observations. A missing fraction near 0.75 would give an effective sample
of 0.1–0.15 per sweep in `U`'s slowest direction, if `C` refreshed fully
within a sweep, which it does not.

## 4. Phases

1. **Exactness** (gate). A toy region (2 zones, 5 cells, 20 atoms, small
   `N`, `K = 1`) whose joint target is computed exactly: `U` on a fine grid,
   `C` enumerated. The joint chain's `U` marginal and `C` functionals
   against it (total variation and Kolmogorov–Smirnov distance, shrinking
   with run length), with both HMC and the independence arm; the gradient
   against finite differences; broken variants detected: `α` not refreshed
   after a `U` update, the HMC accept step skipped, the normalizer's term
   left out of the gradient.
2. **Pilot.** knoxville_core and nashville_core, replicate 0, the totals at
   the module's mean: 4 joint chains from dispersed starts (`U` at `Û`, at
   0, at the fixed-covariance fit, at `Û` plus Laplace noise), 5,000 sweeps
   after 1,000 burn-in. Reported: `U`'s mixing (ESS per sweep of every
   `u_bk` and of the prior's household-size shares under `p(U)`), `R̂`;
   `C`'s functionals by class as step 5; HMC acceptance, step size and
   steps; seconds per sweep; the warm starts' re-burn; the posterior mean
   of `U` against `Û` and the fixed-covariance fit; the prior's and the
   posterior's household sizes against the truth; projected effective
   draws per unit under the budget (§5).
3. **Regional run.** Replicate 0 of all 13 regions (13 units; §7 item 1),
   `D` = 50 totals draws, one joint chain each, 4 stored states (or as the
   pilot sets), scored exactly as steps 4c–4e, beside C3 (cut MAP) and the
   fixed-covariance C3 runs on the same units (`collect_step5.py
   --compare-c3`).

## 5. Decision rules (fixed before results; thresholds chosen here)

* **Gate:** total variation against the exact target within Monte Carlo
  error and shrinking with run length, for both `U` arms; gradient within
  `1e-6` relative of finite differences; every broken variant detected.
  Otherwise fix before the pilot.
* **Mixing (pilot):** within **60 minutes per regional unit** on one
  16-core node, projected effective draws at least 100 (bulk and tail) for
  the median `u_bk` and the median functional of every class, and `R̂` below
  1.01 for at least 95% and below 1.05 for all (`U` and functionals).
  Otherwise review: several `C` sweeps per `U` update, joint moves of `U`
  and `C` along the tilt directions, or partial collapse.
* **Diagnosis (pilot, reported, sets the direction; version 2):** the
  posterior's 7+ households, the hhsize functional of `C` summed over the
  two regions' zones, over the truth (the prior's 7+ share under the joint
  posterior of `U`, version 1's criterion, reported beside it):
  - 7+ within 2% of the truth: the lean is an artifact of the Gaussian
    collapse; go to the regional run;
  - 7+ still 5% or more short: the lean is the model's; review the model
    (basis, `κ`) rather than the inference, and do not run phase 3;
  - between: report and decide at review.
* **Calibration (regional run):** step 4c's bands for every class,
  households by size included, and no class's 90% coverage more than 0.02
  below C3's (cut MAP) on the same units. With it, joint MCMC becomes stage
  3 for step 6, `MODEL_latent.qmd`'s inference section is revised, and the
  full 130 units are run if wanted (§7 item 1).

## 6. Compute

* `U | C`: per zone and gradient about `M K` ≈ 5 million multiply-adds plus
  `log Γ` and digamma on the occupied records; with 10–20 leapfrog steps,
  tens of milliseconds per zone per update (projected).
* `C | U, Y`: as step 5, 0.35–0.73 s per sweep for 4 chains on 16 threads.
* The total is set by mixing: the re-burn per draw chain will be longer
  than step 5's 30 sweeps. The pilot measures it; the budget is §5's.

## 7. Resolved at approval

All approved as recommended; item 3 as `kern30` only (the augmented basis
changes the model, and would confound the question this step answers).


1. Phase 3 on replicate 0 of the 13 regions (13 units), the full 130 only
   after adoption.
2. `θ`, `τ`, `κ` fixed at step 5's values; sampling `τ` (and `κ`) later.
3. The basis: `kern30` only, or also the augmented basis (household-size
   indicators) as a second pilot arm.
4. Both `U` arms in the gate and the pilot (HMC, Laplace independence MH);
   the pilot keeps the cheaper that passes.
5. The budget (60 minutes per unit) and the thresholds in §5, including the
   diagnosis's 2% and 5%.
6. The step's name (5b) and its entry in `PLAN_latent.md` (piece C4,
   narrowed to `U`).

## 8. The pilot

knoxville_core and nashville_core, replicate 0, totals at the module's
mean, 4 joint chains (`U` from `Û`, 0, the fixed-covariance fit, `Û` plus a
Laplace draw), 1,000 adapting + 5,000 kept sweeps, numba on 16 threads.

* **HMC arm.** Acceptance 0.81 after warm-up (target 0.8), no divergent
  transitions after warm-up; 0.63 and 1.09 s per joint sweep (knoxville_core,
  nashville_core; `U`'s share 0.13 and 0.20 s). `U`'s median ESS 0.051 and
  0.064 per sweep (minimum 0.015, 0.018); every functional class 0.29–0.86.
  **Mixing rule (§5):** nashville_core passes; knoxville_core fails narrowly,
  on `U`'s `R̂` share (93.75% below 1.01 against 95%; maximum 1.015); its
  log target's `R̂` drifts to 1.04 after sweep 2,000, and one warm-started
  chain needed 123 sweeps of re-burn (start 4.3 sd below its median).
* **Independence arm.** No result: both jobs reached the 12-hour limit
  without finishing (the driver logs nothing during sampling, so its speed
  was not measured). Dropped (§7 item 4: the cheaper arm that passes).
* **`U`.** The joint posterior mean of `U` is close to the fixed-covariance
  fit (median gap 0.10 and 0.11 posterior sd, correlation 0.986 and 0.973)
  and further from the cut MAP `Û` (0.16 and 0.20 sd; 0.951 and 0.901): the
  collapse's log-determinant distorts `Û`, and the estimating equation lands
  near the exact posterior's centre. The prior's 7+ share follows: 0.999 →
  1.079 (knoxville_core) and 0.839 → 1.118 (nashville_core) of the truth.
* **Diagnosis (version 2):** the posterior's 7+ households over the truth,
  pooled over the two regions, 0.979: **between** (2.1% short). By region
  0.951 (z 0.87) and 0.994 (z 0.14); 5- and 6-person households 3.5% short
  pooled. The posterior barely follows the prior (nashville_core: prior 7+
  1.118, posterior 0.994), as in step 5's fixed-covariance runs.

**Review.** Two units cannot settle the diagnosis; phase 3 on replicate 0
of the 13 regions compares the joint posterior with the three C3 runs on
the same units (cut MAP, fixed covariance, fixed covariance with size
indicators). **Settings for phase 3:** HMC arm; cold burn-in 1,500 sweeps
(knoxville_core's drift); 50 totals draws per unit, one joint chain each,
warm-started, re-burn 150 sweeps (largest seen 123), 4 stored states
thinned 20 sweeps apart (`U`'s ESS about 0.05 per sweep); point scores of
the realized MAP at `Û`, as step 5; progress logged during sampling.

