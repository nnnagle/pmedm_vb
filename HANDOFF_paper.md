# Handoff: writing the paper's introduction and methods

Project: nnnagle/pmedm_vb -- Penalized Maximum Entropy Dasymetric Modeling
(PMEDM) as Variational Bayes. Research code for one paper: it presents VB for
PMEDM and compares it, as a tool for inference and for simulation, with the
original MAP/Laplace formulation and with raking. This task is **writing**, not
coding: a draft introduction and methods section. The results are still being
computed (`HANDOFF.md` is the running task that produces them).

## Working rules (the author's)

- The author is an experienced R programmer, newer to Python, and the paper's
  author. Clarify before drafting; propose an outline before prose.
- **Do not state anything unverified as fact.** Only claims verifiable in the
  published literature, or in this repository's code and records. If unsure,
  say so, or look it up first. This matters most for citations: the
  references listed below are the ones the code already cites; any other
  reference must be checked before it goes in, and none may be recalled from
  memory and cited as if checked.
- No test scripts, example scripts or documentation unless asked.
- Develop on the branch the session assigns; commit and push there; no PR
  unless asked.

## Ask the author first

- Where the draft lives and in what format (Markdown in the repo, LaTeX,
  Word, a shared document), and the target journal or audience, which sets
  length and how much derivation goes in the main text.
- The paper's framing in their words: the question it answers and the
  contribution it claims. The records below support a framing but do not fix
  one.
- Notation. `pmedm_derivation.md` and the code use `p, q, X, lambda, Sigma,
  n, N, W`; confirm the rest before building on it. **Settled by the author:
  the paper's weights sum to `N`.** They are sample weights in the survey
  sense -- a record's weight in a block group is the number of population
  units it represents there, so weighted sums of records are population
  counts. That is the code's `W = N p` and the `w` of Nagle et al. (2013).
  `pmedm_derivation.md` writes it `w'`, and uses lowercase `w = n p` (the
  expected *sample* count) only to build the multinomial likelihood; in the
  paper's notation that step becomes `n p = (n/N) W`, which is where the
  `n/N` on the entropy term comes from.

## Read first, in order

1. `README.md` -- specs, the study area, *Open research questions*.
2. `pmedm_derivation.md` -- the likelihood, the primal, the dual, gradient
   and Hessian. The methods section's model subsection comes from here.
3. `src/pmedm_vb/solvers/vb.py` module docstring -- the posterior reading of
   the dual, the VB families (Gaussian, skewed, sum-difference), the ELBO,
   parameterisation and stopping. The clearest statement of the method.
4. `src/pmedm_vb/assemble/sigma.py` docstring -- `Sigma(alpha)` from the
   replicate weights, and why `alpha` shrinks correlations but not variances.
5. `src/pmedm_vb/solvers/map_dual.py` docstring -- MAP by damped Newton on
   the dual, the saddlepoint evidence and why it cannot choose `alpha`.
6. `src/pmedm_vb/solvers/mcmc.py` docstring -- the HMC reference and its
   whitening.
7. `src/pmedm_vb/rake.py` docstring -- the two raking baselines.
8. `solvers_synopsis.md` -- findings 1-12: why VB alone is not a simulator
   and why VB + short HMC is the proposed method. Background for the
   introduction's motivation; the numbers there are from earlier runs and are
   being redone (see *Results*, below).
9. `census_data_sources.md` and `src/pmedm_vb/assemble/constraints.py` --
   data sources, variance formulas, and every constraint table's
   PUMS correspondence.
10. `HANDOFF.md` -- the task that produces the results; the evaluation
    design below is the version agreed with the author since it was written.

## Material for the methods section

Each item names where the authoritative statement is. Paraphrase from there;
check against the code rather than this summary where they could differ.

**Study area and data.** Knox County, Tennessee: exactly four whole PUMAs,
4701501-4701504, 121 tracts, 301 block groups (`README.md`). ACS 2020-2024
5-year summary tables from the Variance Replicate Estimate tables (estimate,
MOE and 80 replicates in one file), and the 2020-2024 PUMS
(`census_data_sources.md`). One PMEDM problem per PUMA; the unit is a
household or a group-quarters person, weighted by `WGTP` or `PWGTP`
(`assemble/households.py` docstring). Problem sizes run from 5,304 to 8,577
multipliers (runs 6277110, 6277100); 4701501 has 3,565 units and
N = 67,388 (runs 6276606, 6276611).

**Constraints** (`assemble/constraints.py`, `default_tables`): six tables at
both tract and block group -- B01001 sex by age, B03002 Hispanic origin by
race, B08301 means of transportation, B19001 household income, B25003 tenure,
C24010 sex by occupation -- and three at tract only: B26001 group quarters,
B17024 poverty by age, B23001 employment status. Categories are collapsed to
published boundaries; collapsing is exact because the replicates are summed
with the cells (module docstring). ACS estimates nest: a tract estimate, and
each of its replicates, is the sum of its block groups'; the MOEs do not add
because the block group errors are correlated. So each core tract row measures
a total its block group rows already determine, and the two are tied only
through the replicate covariance in `Sigma` (fully at alpha 0, not at all at
alpha 1). The `hierarchy` option measures each total once (`default_tables`
docstring, `assemble/hierarchy.py`).

**All-cell version (`paper_allcells`, in preparation; decided with the
author).** The collapsed categories above are replaced by every published cell
of every table, totals and subtotals included: 184 cells per block group and
489 per tract for the constraint tables (the `default_tables` set has 80 and
135), every subtotal checked to equal the sum of its children in every area
and replicate (`experiments/table_trees.py`). The held-out tables move to every
cell too. The redundancy the subtotals add is left to the null space
(`--hierarchy nullspace`) and, at small alpha, to the replicate covariance.
`Sigma` keeps the modelled zero-cell variance `w k` on published zeros and the
`zeta ~ N(0, 3^2)` prior; the zero-count variance floor is dropped
(`variance_floor = "none"`). The finer cells need PUMS fields the collapsed
version did not read, all from the 2020-2024 data dictionary: `RACNUM` and
`RACSOR` (B03002's two-or-more-races split), `JWRIP` (B08301's carpool sizes),
`SOCP` (C24010's finer occupation lines) and INDP code ranges (C24030, per the
2022 Census Industry Code List). In C24010, supervisors of transportation and
material moving workers (OCCP 9005) are a transportation occupation, as the
2018 Census Occupation Code List groups them. The code list does not give the
two healthcare lines' contents, so they were checked
(`experiments/check_occupation_lines.py`, Slurm job on commit ea8c477):
PUMS-weighted Tennessee totals of the civilian employed in each line against
the published C24010 lines summed over the state's tracts, under each
placement. **Dental hygienists (OCCP 3310, SOC 29-1292) are health
technologists and technicians**, with whom their Census code sits, not
practitioners as SOC has it: for women (4,289 weighted) PUMS minus published
is +3,001 practitioners / -3,555 technologists with them among the
practitioners, -1,288 / +734 with them among the technologists (SEs about
2,000 PUMS and 1,500 published per line); for men (88) the count is too small
to tell. The same check confirms OCCP 9005 under transportation (men, 5,443:
+1,037 / -1,169 against -4,406 / +4,274). Other healthcare practitioners and
technical (OCCP 3550, SOC 29-9000) are practitioners, as the line's title
says (rerun on commit f449633): for women (2,176) -1,288 / +734 with them
among the practitioners against -3,464 / +2,910 among the technologists; for
men (1,097) +662 / -162 against -435 / +935, closer overall as placed.

**Variances and `Sigma`.** Successive-differences replicate variance, `4/80`
times the sum of squared replicate deviations (Fay & Train 1995 is cited in
the code; check the citation). Published zeros take a modelled zero-cell
variance (`census_data_sources.md` section 3). `Sigma(alpha) = D^(1/2)
[(1 - alpha) R + alpha I] D^(1/2)`: published variances on the diagonal at
every alpha, replicate correlations shrunk toward zero; `alpha = 1` is
classic diagonal PMEDM; replicate covariance is kept only within a tract
("tract taper", the default). All runs floor each cell's variance at its
area's zero-count variance (`variance_floor = "zero"`,
`PMEDMInputs.floored_variances` docstring gives the reason).

**The model.** The penalised MaxEnt primal and its dual,
`f(lambda) = Y'lambda/N + log q'exp(-X lambda) + (n / 2N^2) lambda' Sigma lambda`
(`pmedm_derivation.md`). The posterior reading, `pi(lambda) ~ exp(-n f)`:
up to constants the log posterior of the MaxEnt family's natural parameter
under the prior `lambda ~ N(0, (N/n)^2 Sigma^-1)` (`vb.py` docstring). Its
mode is the MAP solution, so MAP, Laplace, VB and HMC all address one
posterior. Which Laplace approximation is the baseline -- over `p` or over
`lambda` -- is listed as open in `README.md`; the comparison uses the one over
`lambda`, `N(lambda*, (nH)^-1)`, which is the one VB starts from.

**Methods compared** (the grid is every method x PUMA x alpha in
{1, 0.1, 0.01}):

| Method | Draws of W | Where described |
|---|---|---|
| Raking, hard IPF to block group margins | one W | `rake.py` |
| Unbalanced Sinkhorn, KL-penalised margins, both levels | one W | `rake.py` |
| MAP + Laplace over lambda | 4,000 | `map_dual.py`, `StructuredGaussian.laplace` |
| VB, Gaussian / skewed / sum-difference | 4,000 each | `vb.py` |
| VB skewed + short HMC (200 warmup + 1,000) | thinned to 4,000 | `mcmc.py`, `run_mcmc.py` |
| HMC reference (2,000 + 10,000) | thinned to 4,000 | `mcmc.py` |

Settings: VB 64 draws per step; HMC 32 chains, trajectory 3.0, whitened by
the same cell's skewed VB fit, distinct seeds per run; raking has no `Sigma`
and so no alpha. Two raking points for the text: hard IPF fits block group
margins only and stalls in three of the four PUMAs, so it is run to a
tolerance and reported where it stalls -- the cause (tables with one universe
publishing different totals, or published zeros removing every carrier of a
nonzero cell) is being checked with `experiments/ipf_diagnosis.py` and is not
yet established;
Sinkhorn's penalty weights `c_k = Y_k / sigma_k^2` and its zero-target rule
(published SE / 1000) are this project's choices, not the literature's, and
should be written as such (`rake.py` docstring).

**Evaluation** (`experiments/compare_methods.py` docstring is authoritative):

- *Timing*: wall seconds per fit on stated hardware (CPU fits on 18 cores;
  HMC on one V100), split into MAP, fit and drawing; for samplers, seconds
  per 1,000 bulk ESS.
- *Inference*: for constrained cells and **held-out tables** -- published
  tables never in the fit -- each method's predicted counts against the
  published estimate and MOE: z, interval half-width over MOE, coverage, tail
  shares; and against the HMC reference: median difference, sd and interval
  width ratios. Held-out tables: B25044 tenure by vehicles, C17002
  income-to-poverty ratio, C24030 sex by industry, B12001 marital status,
  B15002 educational attainment ("related" to the constraints), and B25040
  heating fuel ("less related"). B25034 (year built) was dropped: its
  universe includes vacant units, which the model does not carry.
- *Simulation*: how often a draw puts implausible weight on one (block group,
  record) cell, by four rules (ratio to the prior `p/q`, share of the block
  group, above the reference's maximum, share of N), and joint diagnostics
  (PSIS k-hat, whitened coordinates, tract/block group pairs). Weights only:
  integer synthetic populations are not part of the comparison.
- Alpha is a factor in the comparison, not something it selects: the
  saddlepoint evidence rises without bound as alpha -> 0 (`map_dual.py`).

## Results -- not yet available

Do not write results, and do not quote numbers from `solvers_synopsis.md` as
the paper's: every result is being recomputed on one clean grid (`runs.csv`
lists the jobs). The earlier findings motivate the method and can frame the
introduction as what prompted the work, but the paper's numbers will come
from the new grid. The first finished cell (4701501, alpha 0.01, runs
6276605-6276611) behaves as findings 9-11 describe; treat that as
provisional.

## Discussion items (from the generative simulator, `PLAN_generative.md`)

The author decided (2026-12-12) that the simulator is accurate enough and
that these go to the paper's discussion. Each is a property of the
simulator's design, found by its checks; whether the real ACS shares it is
**not known** (no published source found) and must not be stated as fact.

1. **Block-group replicate variances are too large for housing units and
   common cells** (plan versions 19–21). Expected replicate variance over
   the true variance, at block group: housing units 2.2–2.3, household-only
   cells with 300–1,000 persons 1.10–1.12, 1,000+ 1.14–1.20; rare cells and
   tracts about 0.98–0.99. Cause, shown by diagnostics: the frame is sorted
   by tract and block group, and both systematic stages (1-in-8 selection,
   1-in-3 CAPI subsample) then fix each area's sample counts, which
   successive differences do not see. At tract level, the tract frame step
   (a ratio adjustment to the tract's housing units, rerun in each
   replicate) removes that count term from both the truth and the
   replicates; nothing does so for block groups. Evidence: without the rake,
   unchanged; without the frame step, tracts show it too (housing units
   ~178×, cells 1,000+ 1.7–1.8); with the sort by tract only, block groups
   come to 0.98–1.00. The ACS also sorts geographically within tract (D&M
   ch. 4); whether its block-group variances are overstated in the same way
   is a hypothesis, not checked.
2. **Tract housing units' replicate variance is 1.14–1.74× the truth**
   (versions 19–21). All their variance comes from the persons rake (without
   it they are fixed exactly by the frame step). Not explained.
3. **Small GQ cells are biased** (version 19): cells of 1–10 GQ persons are
   estimated at 50–90% of the truth on average, and the largest facilities'
   tracts 5–9% high. From the 1-in-8 selection of GQ persons singly, which
   often misses a small cell, and the tract-then-PUMA × type ratio step, with
   no GQ imputation (the ACS imputes into unsampled facilities; plan §2 rows
   5, 11, 13).
4. **The finite population correction** (versions 17–19): the ACS's
   two-tier correction (Starsinic & Navarro 2010, memorandum ACS09-V-3,
   read) is derived under a fixed-response model; the simulator's response
   is stochastic. A derivation made here puts the exact single correction
   for the simulator's protocol about 0.3% from the two-tier; tract cells
   come out at 0.98–0.99.

## References the code already cites (verify each before use)

Nagle et al. (2013) -- the PMEDM formulation, cited in `pmedm_derivation.md`;
Deming & Stephan (1940) -- IPF; Csiszar (1975, *Annals of Probability* 3) --
I-divergence projections; Chizat, Peyre, Schmitzer & Vialard (2018,
*Mathematics of Computation* 87) -- unbalanced scaling; Fay & Train (1995) --
successive-differences replicates; Jones & Pewsey (2009, *Biometrika* 96) --
sinh-arcsinh; Kucukelbir et al. (2017, *JMLR* 18) -- ADVI; Hoffman & Gelman
(2014, *JMLR* 15) -- dual averaging; Hoffman et al. (2019, arXiv:1903.03704)
-- NeuTra; Yao et al. (2018, ICML) -- PSIS diagnostic for VI; Vehtari et al.
(2021, *Bayesian Analysis* 16) -- rank-normalised R-hat and ESS; Schafer &
Strimmer (2005) -- shrinkage covariance, cited only as an untried option for
choosing alpha. Full bibliographic details are not recorded in the repository
and must be looked up.
