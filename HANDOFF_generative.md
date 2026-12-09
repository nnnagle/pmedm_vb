# Handoff: a fully generative model (branch `generative-model`)

Written 2026-12-09 at the end of the step 6 chat (branch `stage1-embedding`,
commit `afaab9c`, from which this branch starts). For the new chat: read
this first, then `PLAN_latent_step6.md` §29 (the component ladder) and the
code named below. Nothing here has been built yet on this branch.

## 1. The goal (the user's words)

> "I want to start a new branch and new code chat to explore a fully
> generative model. … We will have to first create the generative pathway,
> then we will have test inference of each section."

The pathway the user described: **a latent distribution over atoms, which
generates a population, which is then sampled, and aggregated; the
available data are a selection of aggregates and a replicate variance
estimate.** The user's overarching aim (2026-12-08): "make sure that our
posterior matches the DGP."

Two phases, in order:

1. **Build the generative pathway** (a forward simulator, layer by layer),
   each layer checked against its own definition.
2. **Test inference of each section** against that pathway, one component at
   a time, upstream at the truth, stopping at the first failure (§29's rule,
   below).

## 2. Working rules (standing; from the user)

* **Clarify before generating code.** Draft a plan, get the user's approval,
  then build. Plans are `PLAN_*.md` files with a version table; this branch
  should start its own (e.g. `PLAN_generative.md`), drafted for approval.
* **No test scripts, example scripts or documentation unless asked.** Scratch
  checks stay in the session's scratchpad, uncommitted.
* **No speculation.** State only what is verified, in the literature
  (cite it) or derived (say "derived here"); otherwise say you are unsure or
  look it up.
* The user codes mainly in Python, is new to it, and is a very experienced R
  programmer.
* Commit and push only on this branch (`generative-model`); no pull
  requests. Commit messages end with the session's attribution lines; no
  model identifiers in commits or code.
* **Code locations:** don't modify `assemble/`, `solvers/`, existing `data/`
  modules or `embed/`. New code goes under `src/pmedm_vb/latent/` and
  `experiments/latent/` (ask the user before creating another package).
* **Census API key** lives in `~/.config/census/env` on ISAAC. Never write it
  to the repo, cache or logs; the user must not paste it. API calls only on
  the login node or dtn1/dtn2, never on compute nodes; batch jobs set
  `PMEDM_VB_OFFLINE=1`.
* **Conda:** don't install into the main env; the approved env is
  `/lustre/isaac24/proj/UTK0533/envs/pmedm_vb_numba`.
* **Don't execute downloaded third-party code.**

## 3. Where things run

The user runs jobs on ISAAC and pastes or uploads outputs; the chat's
container has the repo but no data.

| What | Where |
|---|---|
| Repo clone on ISAAC | `/lustre/isaac24/proj/UTK0533/pmedm_vb_embed` (checks out the branch in use) |
| Runs | `R=/lustre/isaac24/proj/UTK0533/pmedm_vb_runs` |
| Driver arguments | `A="--config experiments/embed/stage1_v2.json --run $R/embed/stage1_v2/d16_g0.5_r0.01 --step1 $R/latent/step1_sigma --step3b $R/latent/step3b --inputs $R/latent/step6/inputs --puma 4701502 --all-problem $R/latent/step6/sigma_check/4701502/problem_all --out $R/latent/step6/stage2"` |
| sbatch template | `experiments/latent/step6_components.sbatch` (account `isaac-utk0533`, partition/QOS `campus`, `--constraint=intel`, `PYTHONPATH=$REPO/src`, offline) |
| Generic runner (user's home, not in repo) | `sbatch ~/s6_py.sbatch SCRIPT args…` (1 h, 16G) |
| PUMA | 4701502; setup (`step6_stage2.setup`) takes about 4 minutes |

**ISAAC's numpy uses MKL 2022.1** (conda-forge). Its `np.linalg.lstsq`
raised "SVD did not converge" on a well-conditioned positive definite
matrix that OpenBLAS solves (fixed in `maxdet_weights`, commit `f4b476b`).
Prefer Cholesky or `eigh` over `lstsq` for symmetric systems.

## 4. The current model and why it is not generative

From the code (`latent/free_shares.py`, `latent/tract_shares.py`,
`latent/stage2_sigma.py`, `experiments/latent/step6_stage2.py::run_unit`):

* **Prior:** `U_b ~ N(0, τ²I)` per block group; `θ` fixed from step 1.
* **Atoms:** `p_b = softmax(log b + Hθ + G U_b)` over all 155,047 atoms
  (`γ > 0`, so every atom has mass).
* **Counts:** `x_b ≈ N(n_b p_b, c_b(diag p_b − p_b p_bᵀ))`, with
  `c_b = N_A(N_A+κ)s_b²/(1+κ s_b)` (`covariance_weights`), equal to the
  Dirichlet-multinomial's `N_b(N_b+α_b)/(1+α_b)` with `α_b = κ N_b/N_A`.
* **Tables:** `Y ~ N(D x, Σ)`, collapsed:
  `S = Σ + Σ_b c_b D_b E V_b Eᵀ D_bᵀ`.
* **Posterior draws** (`tract_cut_posterior_samples`): `U` from a Laplace
  approximation (Gauss–Newton information); the block-group totals from the
  totals module (`cut_totals`: published totals `x ~ N(N, Sx)`, flat prior,
  `Σ N = N_A`); per draw, the exact Gaussian conditional of the functionals.

Generative with `Σ` and the shares fixed: `U → x → Y` is a proper model
(`gaussian_prior_draw` samples it). **Not generative as a whole**:

1. **Σ is built from the data:** the variance model (a generalized variance
   function) is fitted to the survey's published variances, evaluated at
   targets that start at `Y` and iterate toward the fitted mean, and held
   constant in the likelihood (nothing differentiates through `Σ`).
2. **Σ is not the survey's error by design:** composition inflation
   (`KAPPA = 1e4` along each block group's total for B03002, B19001, B25003)
   and "unobserved" variances on non-leaf rows.
3. **The shares come through a cut** (not updated by the tables), and
   `N_A` is the published sum. A cut distribution is not in general the
   posterior of any joint model (Plummer 2015, "Cuts in Bayesian graphical
   models", *Statistics and Computing* 25:37–43).
4. **The published totals and `Y` are treated as independent**, though the
   household totals are sums of the same B25003 leaves in `Y` (derived here,
   not measured).
5. The replicate variance estimates are not given a likelihood; within-table
   covariance only (no cross-table), except §28's oracle arms.

## 5. What is known so far (step 6, `PLAN_latent_step6.md`)

* **§28 Step A (oracle Σ):** a `Σ` from the survey's own redraws around the
  truth did not fix calibration (ranking realized < ceiling ≤ oracle-block <
  oracle); the oracle moved the posterior centres.
* **§29 stage 1** (no survey; commit `80df9fa`, `~/s6_c123.txt`):
  * C1 (tables from counts through `T0`): exact.
  * C2 (mean structure, DGP-A vs engine): exact. **But the model's support is
    all atoms; today's SBG-M truth uses only the PUMA's 2,329 records.** At
    `U_true` the model puts a median 0.82 of each block group's mass off the
    PUMA's records, so every SBG-M experiment of §25–28 had a misspecified
    mean structure relative to the model.
  * C3 (Dirichlet-multinomial vs the model's Gaussian): moments exact; the
    shape is poor below expected count about 10 (c 2) and 30 (c 0.25):
    50% interval coverage 0.67 / 0.92 at counts 3–10, skewness 2.7 / 6.3.
* **§29 stage S0** (DGP-A with a Gaussian survey of known `Σ_L`, C4–C10;
  commit `afaab9c`) was **queued on ISAAC on 2026-12-09**; its results belong
  to the step 6 chat's branch. Read `$R/latent/step6/components/s0/` and
  `~/s6_s0.txt` once done; they say which of the current model's parts hold
  when `Σ` is known.

## 6. The generative pathway to build

Proposed in the step 6 chat (2026-12-09); **not yet approved as a plan**.
"(lit.)" marks standard survey sampling, "(derived here)" algebra that needs
checking.

1. **Latent over atoms:** `θ`, `U_b ~ N(0, τ²I)`,
   `p_b = softmax(log b + Hθ + G U_b)` (as now).
2. **Population:** `N_b` units per block group; atom counts
   `x_b ~ DirMult(N_b, κ_b p_b)` (DGP-A, `draw_truth_atoms`). Population
   tables exact: `t_b = T0ᵀ x_b` (`T0` maps each atom to its cells in every
   table at once).
3. **Sample:** inclusion probabilities `π_i` (base rate, CAPI subsample of
   nonrespondents, nonresponse). Under Poisson sampling
   `s_ba ~ Binomial(x_ba, π_ba)` (lit.). ACS uses systematic sampling with
   CAPI subsampling (`draw_survey_capi` simulates it).
4. **Estimation:** weights `1/π`, calibrated (raked) to controls; estimates
   `Ŷ = T0ᵀ(w ∘ s)` aggregated to published cells; 80 successive difference
   replicates, `v̂ = (4/80) Σ_r (Ŷ_r − Ŷ)²` (Census Bureau, *ACS Design and
   Methodology*; `SDR_FACTOR`, `sdr_factors` in `calibration.py`).
5. **Data:** `(Ŷ_j, v̂_j)` for a selection of cells (leaves and some
   aggregates).

**A generative likelihood** (one candidate; the exact one,
`Σ_x p(Ŷ, v̂ | x) p(x | θ, U)`, is intractable):

* `Ŷ | x ≈ N(K T0ᵀ x, Σ(x))`, with the design variance a function of the
  **population**, not the data. Horvitz–Thompson under Poisson sampling:
  `Var(Σ w_i z_i) = Σ (1−π_i)/π_i z_i z_iᵀ` (lit.: Särndal, Swensson &
  Wretman 1992, *Model Assisted Survey Sampling*); per atom
  `Σ(x) = K T0ᵀ diag(x ∘ (1−π)/π) T0 Kᵀ` (derived here); calibration
  replaces `z` by residuals on the calibration variables (GREG
  linearization, same reference). This `Σ` is full across tables.
* `v̂_j | x ≈ Σ_jj(x) χ²_ν / ν` (derived here, Gaussian replicates); the
  effective `ν` for 80 SDR replicates is **not known to us**: look it up or
  estimate it. Small counts break the approximation (a zero estimate has a
  zero replicate variance).
* Collapsing `x` with `Σ` at `E x = n p(θ, U)` makes `Σ` a function of the
  parameters; the likelihood then differentiates `log|S|` and the quadratic
  form through it. Unknown design quantities (`π`, weighting design effects)
  become parameters identified by `v̂` (the generative counterpart of a
  generalized variance function; lit.: Wolter 2007, *Introduction to Variance
  Estimation*).
* An aggregate's `Ŷ` equals the sum of its leaves (same weights) and adds
  nothing; its `v̂` is a further χ² observation of `1ᵀΣ1`.

Alternatives noted: data augmentation over the sample counts per atom
(large latent dimension, keeps zeros); simulation-based inference over the
whole chain.

## 7. Code to reuse

| Need | Existing code |
|---|---|
| Setup (atoms, `T0`, `H`, `G`, `θ`, log base, tables, functionals, row structure) | `experiments/latent/step6_stage2.py::setup` (`drv._S`) |
| Latent → `p_b` | `latent/components.py::atom_probabilities`; engine `probabilities` |
| Population over all atoms | `latent/components.py::draw_truth_atoms` (DGP-A; `U` drawn as SBG-M) |
| Dirichlet-multinomial moments; Gaussian prior draw | `components.py::dirmult_moments`, `gaussian_prior_draw` |
| Population over the PUMA's records only | `heldout_split.py::draw_truth_model` (SBG-M) |
| Survey with CAPI, raking, 80 SDR replicates | `latent/block_groups.py::draw_survey_capi` (over records: `AllocationTruth`, `X_B`, `X_T`, `Xcal`) |
| Raking, SDR factors, calibration variables | `latent/calibration.py::rake`, `sdr_factors`, `hadamard_paley`, `calibration_variables`, `PI = 1/8` |
| Tables from counts (layout) | engine `stack_weighted`; `step6_stage2.default_rows`, `stacked_rows` |
| Row structure (leaves, aggregates, `K`) | `latent/table_covariance.py::row_structure` |
| Collapsed likelihood, MAP, Laplace | `latent/free_shares.py`, `latent/tract_shares.py` |
| Exact Gaussian conditional of functionals | `tract_shares.py::tract_joint_moments` |
| Scoring and §0's bins | `calibration.py::interval_stats`; `experiments/latent/step6_s28_report.py::binned` |
| The component ladder and its pass rules | `experiments/latent/step6_components.py`; `PLAN_latent_step6.md` §29 |

**Gaps** (to plan): the survey simulator works on the PUMA's records, so a
population over all atoms needs the tables' `X` and the calibration
variables over the atoms (`T0` gives the tables; `calibration_variables`
needs the atoms' units); the design variance `Σ(x)` as a function; a
likelihood for `v̂`; an engine whose `Σ` depends on the parameters.

## 8. Testing (phase 2), carried over from §29

* **Rule:** one component at a time; everything upstream at the truth; stop
  at the first failure.
* **Two kinds of test:** (M) does the model match the DGP; (I) does inference
  match the model (data simulated from the model's own assumptions,
  SBC-style).
* **§0's pass items** (per expected-count bin, ruled from bin 3 unless the
  truth is Gaussian): mean squared standardized error 0.8–1.25; 90% coverage
  0.85–0.95 and 50% coverage 0.42–0.58; share beyond |3| ≤ 0.01. For `U`:
  z sd 0.9–1.1, share beyond 1.96 of 0.04–0.06, |mean| ≤ 0.05.
* **Tables:** fitted at block group B01001, B03002, B08301, B19001, B25003,
  C24010; tract only B17024, B23001, B26001. Held-out B1 (10) and B2 (19)
  as `latent/heldout_split.py`. A reduced set for speed: fitted cells, totals,
  B23025, B25044.

## 9. Decisions for the user before building

1. The population's support: all atoms (as the model) or the PUMA's records.
2. The sampling design to simulate first: Poisson (`Σ(x)` exact in closed
   form) or the ACS-like systematic CAPI design (`draw_survey_capi`), and
   whether calibration is in the first version.
3. Whether the design quantities (`π`, design effects, `ν`) are known in the
   first version or parameters.
4. The likelihood route: Gaussian with `Σ(θ, U)` and a χ² term for `v̂`, or
   another (data augmentation, simulation-based).
5. Where the totals `N_b` come from: parameters informed by every table, or
   the cut kept for a first version.
