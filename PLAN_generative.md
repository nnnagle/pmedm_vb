# Plan: a fully generative model (branch `generative-model`)

> **Status: approved (version 9), amended through version 46.** Change it only when the plan itself
> changes, and record each change below.
>
> | version | date | change |
> |---|---|---|
> | 1 | 2026-12-09 | drafted: the generative pathway as decided with the user (§1), the simplifications (§2), the pinned items (§3), the simulator's build and checks (§4–6); the likelihood and the inference ladder outlined only (§7) |
> | 2 | 2026-12-09 | no deletes (the user): their number and rate are unknown and no published cell carries them, so the fixed frame quantity is the housing units (occupied plus vacant) per block group; one status atom (vacant) |
> | 3 | 2026-12-09 | no tract frame step (the user): the fixed frame goes through the sampling, and the totals are controlled at the PUMA only (the ACS's county and subcounty controls stood in for by the PUMA) |
> | 4 | 2026-12-09 | the tract frame step restored, for housing units only (the user; D&M §11.11 steps 1 and 5, Table 11-8): GREG to the tract's true housing units in tracts with at least 300, before the PUMA controls; the administrative-record counts left out |
> | 5 | 2026-12-09 | separate block-group tilts for households and GQ (the user): `u_b^H`, `u_b^G` independent, own variances; the vacancy effect `e_b` and the GQ totals `G_b` marked open (§8: `e_b` may not be separable from the Dirichlet; the working rule spreads GQ across block groups) |
> | 6 | 2026-12-09 | GQ (the user): tract totals `G_t` fixed at the published B26001 (near a frame quantity, D&M §11.5); the split across a tract's block groups drawn concentrated (form open); the GQ weighting constrained to the true `G_t` by tract × major type, with no post-stratification (the ACS's is at state × major type, ignored) |
> | 7 | 2026-12-09 | the GQ split within a tract by the Dirichlet-multinomial with small `β` (the user); the vacancy effect `e_b` dropped, with a reported check V1 against the real data; households and GQ to differ at every level (the user): the PUMA level (one `θ_P` from step 1) marked open |
> | 8 | 2026-12-09 | GQ (the user): no PUMA tilt and no block-group tilt (no pooling); a block group's GQ from the statewide GQ distribution with `γ^d`, varying only through the Dirichlet; households keep step 1's `θ_P` and `u^H_b` |
> | 9 | 2026-12-09 | approved (the user: "sounds good"), with `β` = 0.5 |
> | 10 | 2026-12-09 | G2 ruled from expected count 1 (the user, approved): below it, at small concentration, the Monte Carlo variance of the very skewed counts converges too slowly for a 3-s.e. rule (scratch: one block group's variance ratio in the bin below 0.1 still 0.65–0.77 at 10,000 draws, a false z of −3.1 at 1,000; every bin from 0.1 within about 1%); the lower bins reported |
> | 11 | 2026-12-10 | after the first G1/G2 run (the user approved the fixes): the Dirichlet's gammas drawn on the log scale (at `c` = 0.25 every gamma underflowed to 0); G2(b) leaves out each tract's last block group (a tract's differences sum to exactly 0, so its z was 0/0); G2 reports the concentration of `p^H_b` at `τ_H` = `m τ_ref`, `m` in {2, 1, 0.5, 0.25, 0.1} (the user: one distinct atom per 1,000 households is unrealistic, so `τ_H` = 2 `τ_ref` must be revisited) |
> | 12 | 2026-12-11 | after the second G1/G2 run (the user approved): `τ_H` ∈ {0.5, 0.125} × `τ_ref`, replacing 2× (at 2× the effective number of household atoms, `1/Σp²`, fell to 1.0 in some block groups, and at 1× in one of 58; from 0.5× down no block group collapsed; 0.125× is step 3b's B1- and truth-chosen multiple on `kern100`, the grid's lower edge); four settings, `c` ∈ {2, 0.25} × those two. G2's rule made family-wise: Bonferroni at 5% over the run's `k` ruled z values, `|z| ≤ Φ⁻¹(1 − 0.025/k)` (with 72 tests, |z| ≤ 3 fails a correct sampler in about 18% of runs); fixed before the next run, which uses a fresh seed (2), and only that run is judged |
> | 13 | 2026-12-11 | a reported diagnostic, not a rule (the user): household type diversity (`experiments/latent/type_diversity.py`). A type is a distinct row of the functional matrix. From the PUMA's PUMS records: distinct types, Chao1 and the Chao–Lin (2012) without-replacement lower bound, inverse Simpson; beside them the model's PUMA mix on the same types, and per block group the expected distinct types under the PUMA mix (the ceiling) and at `τ_H` multiples, multinomial and Dirichlet-multinomial at each `c` |
> | 14 | 2026-12-11 | the type diagnostic's first run: every one of the PUMA's 2,237 PUMS household records is a distinct type at the 723 functionals' resolution (no repeats; 1,926 distinct on the fitted functionals alone), so the PUMA's type count cannot be estimated. Added, reported only (the user): identical pairs in a PUMS-sized simple random sample of each setting's truths, against the PUMS's observed pairs, by resolution (all functionals, each class alone), with the even-spread floor and the PUMA mix beside them. Not run yet |
> | 15 | 2026-12-11 | L4 drafted (`frame_units`, `draw_sample`): GQ persons a separate frame (the user: "a completely separate frame from HUs"), its own systematic pass with its own start, sorted tract → block group → random, persons sampled singly at 1/8 for now. Pending the user's decision after D&M ch. 4 §§4.5–4.8: the rate (1/8, or Tennessee's 2022 rate 2.25% a year × 5 ≈ 11.25%, Table 4-5) and whether to leave out the ACS's clustering (small facilities whole, large ones in groups of 10). G3 and G4 not yet written |
> | 16 | 2026-12-11 | the user: GQ residents sampled individually at 1 in 8, a separate frame (§1 L4; §2 row 5). G3 and G4 judged as G2 (version 12): Bonferroni at family-wise 5% over each check's ruled z values, the exact counts exact; 400 redraws of replicate 0's truth per setting |
| 17 | 2026-12-11 | after D&M ch. 12 (read; the user: "I support your recommendations"): **(a)** a tract finite population correction on the housing units' replicate factors, `f* = 1 + (f − 1)√(1 − n_t/N_t)` (`n_t` the tract's selected housing units, `N_t` its true housing units); **(b)** GQ residents each their own replicate unit, their own row sequence in GQ sampling order, no correction; no GQ imputation and so no design factor (§2 row 11); **(c)** a zero estimate's variance `K·w` with `w` the larger of the PUMA's average final housing-unit and person weights (the state's stand-in), `K` = 4 for block groups (L6). Collapsing fixed from the full sample for every replicate (D&M ch. 12). GQ weighting (§11.5's order): the tract × major type ratio, then a PUMA × major type ratio, the county constraint's analogue, which spreads a tract × type cell without respondents over its type's respondents in the PUMA (proposed here; confirmed by the user, 2026-12-11: "keep your PUMA by type rule"); a type with no respondent in the PUMA spread over every GQ respondent. G5's controls and G6 defined for the L5 code |
| 18 | 2026-12-12 | after the G6 diagnostics (FPC on 0.92–0.94, off 1.05–1.09, full response with FPC 0.99–1.03 on household-only tract cells: the single correction is right for the 1-in-8 selection, too strong for the CAPI and nonresponse stages): the ACS's two-tier tract correction (Starsinic & Navarro 2010, memorandum ACS09-V-3, read; the user approved), self-responders `√(1 − F₁)`, `F₁ = n_self/(N R)` (= the selection fraction here, base weights equal), the CAPI subsample `√(1 − F₂)`, `F₂ = n_CAPI/(N(1 − R))`; `n_CAPI` counts identified vacant units, and every unit in the CAPI subsample takes the CAPI factor (both choices made here; the memorandum gives factors for respondents only). The single correction and none kept as diagnostics (`--fpc single`, `--fpc off`). The memorandum derives the two tiers under a fixed-response model; the simulator's response is stochastic (each selected household independently) |
| 19 | 2026-12-12 | G5/G6 with the two-tier correction (commit 05efd51, seed 2), reported: household-only tract cells `E v̂ / Var Ŷ` 0.974–1.024 by bin and setting (single correction 0.92–0.94, none 1.05–1.09). A derivation made here (selection as simple random sampling, response and CAPI as a second phase, `E u² = (p + (1−p)ck)/(p + (1−p)c)²` ≈ 2.02 per household) predicted 0.99–1.00 before the run, and that the two-tier correction removes 0.131 of `E u²` where 0.125 is needed; the exact single correction for this protocol differs from the two-tier by about 0.3%, so the two-tier stays. Not explained by the correction (reported): block-group cells from 300 at 1.10–1.20 and block-group housing units at 2.2–2.3 (also with full response, 1.01–1.03 and 1.6–2.8); vacant units 1.04–1.16 at tract; GQ cells biased (cells of 1–10 at 50–90% of the truth, the largest facilities' tracts 5–9% high), from the 1-in-8 selection missing small cells and the PUMA × type step (no GQ imputation, §2 row 11) |
| 20 | 2026-12-12 | two more G5/G6 diagnostics, for the block-group excess (the user asked whether the raking causes it): `--weighting no-rake` (L5 step 5 left out) and `--weighting base` (steps 3–5 left out: base weights and the noninterview adjustment); `--sort tract` (the frames sorted by tract, then at random, with no block-group sort). Reported only; the design unchanged |
| 21 | 2026-12-12 | the version-20 diagnostics (commit c7357fb, seed 2, four settings), reported: block-group G6 ratios, housing units / household-only cells 300–1000 / 1000+: design 2.2–2.3 / 1.10–1.12 / 1.14–1.20; no rake 2.28–2.40 / 1.10–1.12 / 1.14–1.22; base weights 4.2–4.4 / 1.28–1.33 / 1.52–1.66 (tract housing units ~178, tract cells 1000+ 1.7–1.8); sort by tract 0.98–1.00 in every block-group row. So the raking does not cause the block-group excess and calibration reduces it; the sort by block group causes it (the systematic 1-in-8 and 1-in-3 stages fix the block-group counts, which successive differences do not see; derived here, rough prediction ≈2.0 for housing units). The tract housing-unit excess (1.14–1.74) is not from unframed tracts (all 24 are framed): without the rake their variance is zero, so it comes from step 5; the sort by tract leaves it; not explained. Whether the ACS's SDR has the same block-group excess under its geographic sort: not known |
| 22 | 2026-12-12 | L6 built (the user chose "leaves plus totals"): the published cells are step 6's functionals with a published name (block-group tables at block group and tract, tract-only tables at tract), each fitted table's total as the sum of its leaves where its published root is additive (`TreeLine.additive`; the others get no total), and B25001 total, B25002 total, occupied and vacant; the totals and occupied units are functionals over the atoms, so their replicate variances are their own. Zero-count variance `w·k`: `w` the larger of the average final weight over the interviewed housing units (vacant included) and over the responding persons (household and GQ); `k` by the area's estimated total population (household persons plus GQ persons), the documentation's brackets read as `< 5,000` → 4, …, `≥ 50,000` → 22 (an estimate between 4,999 and 5,000 goes to 4; a choice made here). G7 as in the driver's notes |
| 23 | 2026-12-12 | the user: the simulator is accurate enough, move on; the sort by tract and block group stays the design; the block-group variance excess, the tract housing units' excess from the rake, the GQ bias and the FPC's model go to the new paper's discussion (§9) as known properties of the simulator |
| 24 | 2026-12-12 | G8 and V1 built (the user chose V1's statistic: the real against the simulated `φ`). Both on one set of draws per setting (200, each a new population and one sample under the design, weighted with its replicates). G8: by level, the medians over areas of housing units' replicate variance over their estimate, over occupied units', vacant over occupied, occupied's and vacant's over their estimates; the real values read from `vacancy.npz`. V1: `φ` as in §6, its simulated quantiles and the real value's rank among them; the Dirichlet-multinomial's own `φ` for the population alone, `Σ A(A + α)/(1 + α) / Σ A` (derived here: the vacant count's beta-binomial variance over the binomial's); per block group `z = (V_b − s A_b)/√(DM variance + v_b)`, its standard deviation and share beyond 2 |
| 25 | 2026-12-12 | G7 on the real setup (seed 2, four settings, 3 samples each): PASS, largest relative gap 1.8e-15, no cell breaking the zero rule. 364 cells published at block group and tract, 135 at tract only, 8 table totals (B23001 none: root not additive). Zero estimates: block groups 44–45% of cells at `c` 2, 58–60% at 0.25; tracts 27–28% and 39–41%. `w` 12.6–13.0 (the housing-unit average larger in every sample), against the real Tennessee average weight 17 (2019–2023) and 18 (2020–2024) (`census_data_sources.md` §4): the simulated zero-count variance is about 0.7 of the real. k = 4 for every block group; tracts 4 or 8. The user (2026-12-13): keep the simulated `w` (the PUMA's average, version 17) |
| 26 | 2026-12-13 | G8 and V1 (commit 06df2f6, seed 2, four settings, 200 draws each), reported. G8, medians over areas, real against the simulator's median over draws: block groups, housing units' variance over their estimate 11.9 against 5.5–5.6, occupied's 12.3 against 5.8–5.9 (about 0.47 of the real; step 6 §23 found 0.45), housing units over occupied 1.0 and 1.0, vacant's over their estimate 26.6 against 22.5–22.7 (0.85), vacant over occupied 0.07 against 0.10–0.20 (the occupied denominator); tracts, housing units 7.3 against 0.08–0.19 and occupied 8.5 against 1.1–1.2 (the frame step holds the simulator's tract housing units; the real are not held, §23's recorded gap), vacant over occupied 0.17 against 0.83–0.93 (the simulator's tract occupied variance is nearly all vacant's, as in §23), vacant's over their estimate 26.6 against 21.9–22.0. Why the real block-group occupied variance is about twice the simulator's is not established. V1: real `φ` 11.2 (vacancy 0.054, 58 block groups); at `c` 2 the simulated median 7.6–8.2 (q0.1–q0.9 about −0.3 to 17), the real at its 66th–70th percentile, the Dirichlet-multinomial's own 10.6, per-block-group `z` sd 1.23 real against 1.06; at `c` 0.25 the simulated median 64–66, the real below all 200 draws, the Dirichlet-multinomial's own 72. So the real spread needs no block-group vacancy effect at `c` 2 and is far below the model's at 0.25. Phase 1 complete |
| 27 | 2026-12-13 | §7 phase 2 drafted for approval (replacing the outline): the inference model against the simulator, stages A–C, likelihood candidates, decisions for the user; §9 item 5 (the block-group occupied variance gap) |
| 28 | 2026-12-13 | §7.3 rewritten (the user: "derive"): why not the Poisson variance; the route (Gaussian on cells chosen without the data, `v̂` left out at first); the design variance derived for this simulator, checked in scratch on the mock against the simulator's redraws (functionals 0.98–1.00; housing units' gaps from the systematic rounding and the rake's second-order term) |
| 29 | 2026-12-13 | §7.5: the likelihood written out (the user asked): the observation model with the design variance as a function of the population, the collapse over the population, the log-likelihood, the approximations listed; a draft for approval |
| 30 | 2026-12-13 | §7.6 G9 built (the user: "build g9"): how much of the sample the published estimates and their replicate covariance reveal; `estimate(..., replicates=True)` returns the block groups' replicate totals; mock-tested. Discussion behind it in §7.6; the V1 grid over `c` (0.5–4, `m` 0.5) queued to place the real vacancy spread |
| 31 | 2026-12-13 | G9 (commit fd0d9bb, seed 2, `c` 2, `m` 0.5 and 0.125, 20 samples each), reported; the two `m` alike. Nonzero published block-group cells by true contributors: 1 0.23, 2 0.15, 3 0.11, 4–6 0.20, 7–15 0.18, 16–50 0.10, 51+ 0.04. Households' weights within 0.94–1.06 of their tract-route mean (q0.1–q0.9). D1 (oracle route weights, nearest point): route counts exact 0.995–0.997 at 1 contributor, 0.94–0.95 at 2, 0.86–0.89 at 3, 0.69–0.73 at 4–6, 0.35 at 7–15; `Ŷ` alone 0.85, 0.72, then 0 (the lattice `a + 3b`). D2: `v̂` over its squares-only part, median 1.00 to 3 contributors (q0.1–q0.9 0.90–1.06), 0.97 at 4–6, 0.91, 0.71, 0.44 at 51+; the fixed-weight replicates' 1.000 to 3. O1: shared pairs (by the smaller cell) detected 0.72–0.78 below 16 contributors, unshared quiet 0.88–0.97; `Σ̂_jk` over its squares-only part median 0.84 at 1 falling to 0.45 at 7–15, q0.1 negative; the fixed-weight replicates' 1.00 at 1, 0.61 at 7–15. I1: 138,767 household atoms in 138,560 classes; 0.995 of responding households alone in their class. Why the off-diagonals fall short is not established (candidates: the successive differences' centring on pairs with a large cell, the per-replicate rake) |
| 32 | 2026-12-13 | §7.7 R1 built (the user: "build r1"): the real small block-group cells against the simulator's; G9's contributor construction moved to a helper (G9's mock output unchanged); mock-tested |
| 33 | 2026-12-13 | R1 (commit 0974c4a, seed 2, `c` 2, `m` 0.5, 20 samples), reported. Real side: the all problem's 184 block-group cells (13 with a published name, so all used; 67 household cells), 6,510 nonzero. R1a: every real estimate and replicate estimate a whole number. R1d: PUMS household weights over their median, q0.05–q0.95 0.50–3.86 (simulated 0.89–3.01, two clusters, self-response and CAPI). R1c: real apparent single contributors (`n_eff` ≤ 1.3) `Ŷ` 5–50 (median 15), over their tract's median 0.47–3.39, continuous, near the PUMS spread; simulated two clusters at about 9.9 and 29. R1b: the simulator's sharp `n_eff` peaks (1.0–1.2, 1.6–1.8, 2.2–2.3) smeared in the real; 16% of real household cells have `n_eff` < 1 (`v̂ > Ŷ²`), the simulator 0.05%: not explained. R1e: real pair correlations 81% within ±0.1, 3.9% in [0.9, 1] (simulated 5.0%, shared pairs 98.8% there), 2.3% near −0.5 (the successive differences' neighbours; simulated 3.0%), more mass between (0.1–0.2 and −0.2 to −0.1: 9.0% against 0.1%). So the route lattice of §7.6 is the simulator's (its weights nearly two-valued); the real off-diagonals still mark shared units |
| 34 | 2026-12-14 | Discussion (the user): real weights vary more partly because the ACS rakes to PEP totals, not the truth (no PEP-error model wanted); modelling weights from outside the data is not calibratable, and the published unweighted counts do not help (B00001/B00002 at block group end with 2014–2018 and are rounded to tens; B98001 is county and up only; PUMAs can split counties; the counts may carry noise). §7.8 R2 built (the user: "build R2"): whether the data reveal weights (lumpy) or their modes (multimodal); R1's real loading moved to `real_blocks` (R1's mock output unchanged); mock-tested |
| 35 | 2026-12-18 | R2 (commit b415a93, seed 2, `c` 2, `m` 0.5, 20 samples), reported. Real: 59 block groups, 67 household cells, 717 singles (`n_eff` ≤ 1.3). R2a/b, share of pairs of singles with equal estimates: one block group and one household (ρ ≥ 0.9) real 0.73 (140 pairs), simulated 0.96; one block group, two households real 0.065, one tract other block groups 0.047, other tracts 0.040 (simulated 0.41, 0.42, 0.28: its weights nearly two-valued). So real weights barely repeat exactly between households: not lumpy. Why 27% of real one-household pairs differ is not established. R2c, cells with `n_eff` 1.5–2.5 as the sum of two singles: real own 0.74 (with `v̂` 0.66) against null 0.53 (0.43); simulated 0.78 (0.78) against 0.64 (0.62); real signal present but the chance rate high. R2d/e: real singles over their tract's median spread 0.5–3.3 with a long tail, one broad mode at 0.8–1.2 and a flat shoulder 1.5–3.3, no CAPI mode; the PUMS weights over their median alike (0.5–1.6, tail past 4); simulated two spikes (0.8–1.1 and 2.5–3.0). So real weights look continuous and right-skewed, neither lumpy nor clearly multimodal, and the singles and the PUMS agree on the shape |
| 36 | 2026-12-18 | The inference model changed to the simulator's structure (the user: "change the model to the simulator's structure"; approved with totals and B25001/B25002 out of the fit and Laplace on `U`), §7.9. GQ addresses (the user: "Add GQ restriction"): the simulator's and the model's GQ split restricted to block groups with a GQ address in the Census Address Count Listing Files (2020 Census and December 2024 snapshots), `gq_address_inputs.py`; `Frame.gq_ok`. Every earlier check ran without it. `frame_model.py` built; gradient and Jacobian against finite differences, means and covariances against 40,000 simulator draws (toy, κ 50 and 3), all within Monte Carlo error |
| 37 | 2026-12-18 | GQ addresses for PUMA 4701502 (the user's run): 20 of 59 block groups have a GQ address in either snapshot (19 in 2020, 18 in 2024; 28 addresses each); MAF housing units 43,940 (2020) and 45,756 (2024) against B25001's 44,809, by block group MAF/B25001 q0.05–q0.95 0.79–1.34 (2020), 0.80–1.38 (2024), quartiles 0.90–1.11 (2020); `A_b` stays B25001. §7.10 C0/C1 approved (the user: "Approve the plan", with scores split into household-only and GQ cells) and built: `frame_conditional_moments` (toy: residual variance over conditional variance 0.99–1.03 in 20,000 draws), `--checks c`; mock-tested (C0 in bands; C1 not, a mock of 6 block groups) |
| 38 | 2026-12-18 | C0/C1 trial (commit 77afc83, 1 replicate, `c` 2, `m` 0.5; 1,098 s), reported: `U` z sd 1.000 (C0), 1.017 (C1); C0's counts in bands from expected 10 up, small expected counts overcovered (50% coverage 0.61–0.93; an integer truth against a continuous predictive) and household-only cells with expected < 1 msse 4.9; C1 too narrow (30+: 90% coverage 0.70–0.74, msse 2.6–4.3). The step 6 record (`PLAN_latent_step6.md` §§14–20): tract rows overstate the block-group leaves' information 1.61× (1.00 without them); the larger overstatement is the variances' dependence on their own estimates (§18, "not covariance"); zero leaves' floor mostly too large. Built (the user: "build it"): C1-indep (`v̂` from a second, independent sample of the same population), C1-noT (the tract rows of block-group cells left out, variance 10¹²), the scores also by C1's `Ŷ = 0`, coverage from a randomized PIT (Czado, Gneiting and Held 2009, with a continuity-corrected discretization of the Gaussian, ours); a relative floor (`v ≤ 10⁻⁹ max(Ŷ², 1)`) for cells the weighting controls exactly (the trial's first run failed a Cholesky on one); mock-tested |
| 39 | 2026-12-19 | Version 38's arms (commit fb719c2, 1 replicate, 1,719 s), reported: C1-indep and C1-noT leave C1 too narrow (30+: 90% coverage 0.71–0.77, msse 2.1–3.9; C1 0.70–0.73, 2.6–4.3); `U` z sd 1.00–1.02 in every arm; C0 as before. G6 (versions 19–21) had the block-group replicate variances above the true variance, not below. Hypothesis (derived here, not tested): a block-group cell rests on few sampled households, so `v̂` is noisy and `E[e²/v̂] > 1` even unbiased and independent (for `v̂ ∝ χ²_ν/ν`, `E[1/v̂] = ν/(ν−2)` times `1/E[v̂]`); the alternative, errors correlated across a block group's cells. Built (the user: "Build D1 and C1-avg"): C1-avg (`v̄`, raw replicate variances averaged over `--c-avg-samples` 20 further samples; rows never observed keep C1's published variance, counted) and D1 (per row, C1's error over `v̂`, `v̄` and `s²`, the estimates' variance over those samples: msse, pooled `Σe²/Σv`, mean `e/s`, by level, household-only or GQ cell, `Ŷ = 0`, truth bin); C1-indep and C1-noT dropped. Mock: msse with `v̂` 3–19, pooled 1.1–1.2, with `v̄` 1.0–1.5 |
| 40 | 2026-12-19 | Version 39's arms (commit b43fbf9, 1 replicate, 1,048 s), reported: D1's msse with `v̂` 1.6–2.4 while the pooled ratio is 0.91–1.04, with `v̄` 0.93–1.47, with `s²` 1.10–1.31; C1-avg at 30+: 90% coverage 0.78–0.81, msse 1.7–2.1 (C1 0.70–0.73, 2.6–4.3). The noise in `v̂` explains part; the rest not yet explained (candidates, untested: the tract rows that are sums of block-group cells, correlation between a tract's rows, heavy tails). Built (the user: "Build all four"): C1-avg-noT (`v̄`, those tract rows given variance `C_DROP` = 1e12, i.e. left out); C1-avg-cov-noT (as C1-avg-noT with, per tract, the replicate covariance `(4/80)Σ_r d_r d_r'` averaged over the further samples; rows never observed and the dropped rows diagonal; cross-tract covariance left out, its size not checked); D2 (no fitting: C1's errors summed per block group and table, per tract and table, and per block-group cell over a tract's block groups, `(Σe)²` over `Σv̄` and over `1'C̄1`); `--c-arms` (the arms fitted; D1 and D2 always). Each arm's Laplace draws from its own seed. Mock: runs with every arm and with a subset; the dense path with diagonal blocks gives C1-avg-noT's log likelihood and information exactly |
| 41 | 2026-12-19 | Version 40's run stopped in C1-avg-cov-noT: tract 0's block not positive definite at row 128 (B23001 female 25–55 not in labor force); the averaged survey covariance's minimum eigenvalue −7.7e-13 (diagonal about 2,700), the model's household part's −6.5e-5. Cause, from `assemble/constraints.py`: for every person in a household aged 25–54 (poverty status determined, ESR defined), B17024's 9 cells at 25–55 sum to B23001's 6 cells at 25–55, the same at 55–65 and 65+ (B17024 65–75 and 75+); the weighted estimates obey it where the tract has no GQ persons that B17024 leaves out. So both covariances are singular in that direction, and the diagonal arms count the same quantity twice. Pairs of block-group tables may do the same (not checked). Built (the user: "Build the row check"): `redundant_cells`: over the household atoms, block-group cells then tract cells, a cell whose `T0` column is a linear combination of the cells before it (relative residual below 1e-8) is flagged, and the run prints each with its coefficients; a tract cell with a block-group cell's column is flagged whatever it holds; other columns zero over household atoms (GQ-only) are kept. The -noT arms leave out every flagged cell's rows (tract rows; block-group rows in every block group). C1-avg unchanged. Mock: a planted block-group dependence is found and both -noT arms fit |
| 42 | 2026-12-19 | Version 41's run (commit 1ee5577, 1 replicate, 1,084 s), reported: redundant cells 93 tract (80 duplicates, 7 B17024 and 6 B23001, each a sum of B01001 cells less the rest of its group) and 2 block-group (B03002.hispanic: B01001 and B03002 both sum to persons; B25003.renter: B25003 and B19001 both sum to households); `cov_not_pd` 21 of 24 tracts. At 30+, 90% coverage and msse: C1-avg 0.78–0.81, 1.72–2.13; C1-avg-noT 0.82–0.85, 1.41–1.77; C1-avg-cov-noT 0.79–0.80, 1.69–2.21 (no better than C1-avg; why not known). `U` z sd 1.005–1.012. D1 with `v̄`: msse 0.93–1.47, pooled 0.88–1.00. D2: tract tables' sums msse 0.48 independent, 0.82 with the averaged covariance (B19001 0.10, B25003 0.19 independent); block-group tables 0.66 both; a cell over a tract's block groups about 1 both: no positive correlation that would narrow the intervals. Household cells with expected count below 1: msse 7.6–15 (a separate small-cell matter). Built (the user: "Build all three"): C0-avg-noT (true counts plus `N(0, v̄)`), C1-flip-noT (true counts plus C1's errors, a random sign per row), both with C1-avg-noT's `Σ`; per cell the posterior sd over `√v̄` (C1-avg's block-group row), 10/50/90% quantiles in each score line. Mock: runs |
| 43 | 2026-12-21 | Version 42's arms (commit 81d2f39, 1 replicate, 1,185 s), reported. At 30+, 90% coverage and msse (household-only; GQ cells may hold GQ; may not): C1-avg-noT 0.845, 1.41; 0.824, 1.53; 0.825, 1.77. C0-avg-noT 0.890, 1.03; 0.898, 1.05; 0.878, 1.27. C1-flip-noT 0.872, 1.08; 0.884, 1.10; 0.877, 1.26. `U` z sd 1.002–1.009. `sd/√v̄` median 0.63–0.64 in every arm. So the model side calibrates with Gaussian errors at 30+, and the actual errors' sizes with random signs nearly do: the cause is the errors' signs (correlation between rows, or with the truth), not their sizes or tails. Small cells fail in C0-avg-noT too (household <1 msse 9.1; GQ may hold 1–3 msse 3.5): a model-side matter. Built (the user: "Build D3 and sums"), no fitting: D3 (per block-group cell, C1's error `e` against `d = X − E[X | U]` at the true `U`: slope `Σed/Σd²`, its se were `e` independent of `d` with variance `v̄`, correlation; by group, `Ŷ`, bin); D2 across the PUMA (per cell, errors summed over every block group or tract, over `Σv̄` and over the within-tract averaged covariance summed over tracts); `--c-arms none`. Mock: runs |
| 44 | 2026-12-21 | Version 43's diagnostics (commit 3be634f, `--c-arms none`, 7 s), reported. D2 across the PUMA: msse 0.77–0.88 with `Σv̄` and with the within-tract covariance (B08301 1.4–1.7, 8 sums): no positive correlation across tracts. D3 at 30+: household-only slope +0.113 (se 0.068), GQ cells −0.249 (0.123) and −0.188 (0.088); the se assume independent errors, which D2 shows they are not. Neither hypothesis explains the household-only cells: a positive same-cell slope would make the posterior's error smaller, not larger, so what the flip removes there lies across cells. Built (the user: "Build D4"), no fitting: D4, at the true `U` and C1-avg-noT's `Σ`, each block-group cell's posterior-mean error split exactly into `a = m0 − X` (from the true counts) and `b = K e` (C1's errors passed through), real and sign-flipped: `a²`, `b²`, `2ab` over the conditional variance, by group, `Ŷ`, bin. Mock: runs |
| 45 | 2026-12-21 | The user asked whether the problem is the SDR method, the raking or both. From the runs so far: SDR's averaged diagonal matches the estimates' variance over samples (D1 `v̄` against `s²`), and the sign flip restores calibration, so what fails is the errors, which SDR only describes (its covariance not ruled out: C1-avg-cov-noT did not help, why not known); sampling against weighting not yet separated. Built (the user: "Connect weighting"): C follows `--fpc`, `--full-response`, `--weighting` (`no-rake`, `base`) and `--sort` in every sample it draws, as G5/G6 do, and prints them (a diagnostic when not the design). Mock: runs with each weighting |
| 46 | 2026-12-21 | Version 45's runs (commit aff5777; D4 with the design 11 s; `base` 969 s, `no-rake` 994 s), reported. C1-avg-noT at 30+ (90% coverage, msse; household-only, GQ may hold, may not): full 0.845, 1.41; 0.824, 1.53; 0.825, 1.77; base 0.857, 1.35; 0.828, 1.49; 0.832, 1.73; no-rake 0.845, 1.40; 0.828, 1.52; 0.821, 1.76; C0-avg-noT and C1-flip-noT unchanged too. For household-only cells `base` removes every calibration to the truth's totals, so their structure comes from the sample (GQ cells keep step 6 under `base`). D4 at 30+ (design): `a²` 0.54–0.66; `b²` real 0.60–0.71, flipped 0.41–0.50 (about 1.47 times); `2ab` real −0.11 to +0.04: the real errors pass to the cells more strongly than the same sizes with random signs, and their tie to the truth is small. msse at the true `U` for household-only 30+: real 1.15, flipped 1.10; after fitting `U`, 1.41 and 1.08: structured errors also pull the fit of `U`. Candidate, not tested: positive sampling covariance between tables in a block group that share persons, which D2's sums within a table cannot show. Built (the user: "Build D5"), no fitting: D5, `K e` at the true `U` over each of the further samples' errors: real, sign-flipped, Gaussian with `v̄`, Gaussian with the averaged within-tract replicate covariance (rows never observed keep the real error), `b²` over the conditional variance. Mock: runs |
>
> "Derived here" marks derivations made for this project, not taken from
> the literature. "From memory" marks a literature claim not yet checked
> against its source. *D&M* is *ACS and PRCS Design and Methodology*,
> version 4.0, 20 December 2024 (ch. 4 and ch. 11 read for this draft).

## 0. Goal

The user's words (`HANDOFF_generative.md` §1): "a latent distribution over
atoms, which generates a population, which is then sampled, and aggregated;
the available data are a selection of aggregates and a replicate variance
estimate", and "make sure that our posterior matches the DGP".

Two phases, in order: **(1)** build the generative pathway as a forward
simulator, layer by layer, each layer checked against its own definition;
**(2)** test inference of each part against it, one component at a time,
everything upstream at the truth, stopping at the first failure
(`PLAN_latent_step6.md` §29's rule). This plan fixes phase 1; phase 2 gets
its own section once phase 1's results are in.

One PUMA (4701502), as step 6.

## 1. The pathway (decided with the user, 2026-12-09)

### L0. Atoms (known)

The statewide PUMS records: household atoms and group-quarters (GQ) person
atoms, each with its design weight `q_i`, its stage 1 position `z_i` and its
contributions `t_i` to every table cell. One **status atom** is added for
the frame: **vacant**. It has no `z` and contributes only to the
housing-unit and occupancy cells (B25001, B25002). The ACS frame is of
addresses, some of which turn out to be deletes (D&M ch. 11 §11.9,
footnote 1); deletes are left out (§2, row 10).

### L1. PUMA

Household atoms: `q^P_i ∝ q_i γ^{d(P,i)} exp(θ_P'h(z_i))`, `h` = `kern100`,
`γ` = 0.5, `θ_P` fixed at step 1's value (the truth of the simulator; step 1
fitted it over all atoms). GQ atoms: no tilt (L2).

### L2. Block group

Households and GQ differ at every level (the user, 2026-12-09):

* **Households:** `p^H_bi ∝ q^P_i exp(u^H_b'g(z_i))` over household atoms,
  `u^H_b ~ N(0, τ_H²I)`, **`g` = `kern100`** (= `h`; model version 2's
  case), `q^P` L1's PUMA tilt.
* **GQ:** no PUMA tilt and no block-group tilt (the user: pooling of GQ is
  not important; little beyond age and sex is known about GQ residents):
  `p^G_bi ∝ q_i γ^{d(P,i)}` over GQ atoms, the same in every block group. A
  block group's GQ vary only through the Dirichlet (L3), whose small
  concentration draws them from few distinct records, each repeated, much
  as a facility's residents are alike (derived here).

 The share of GQ
persons among a block group's units does not come from these: housing units
and GQ persons have separate, fixed totals (L3). The PUMA and block-group levels on one basis
are identified as a common mean plus deviations, given many block groups.
Note for later: step 3b (`STEP3b_latent.qmd`) found `kern100` deviations
worse than `kern30` on held-out joint structure in the earlier, non-generative
model, with local optima and about 5× the compute.

### L3. Atom-level variation, and the population

**The frame:** `A_b` housing units (occupied plus vacant) per block group,
fixed (the ACS's frame is the Master Address File, held at block level, D&M
ch. 4 §4.3; here without deletes). Each housing unit is a household or
vacant. GQ persons are given per tract, `G_t` (the published B26001,
rounded: the ACS constrains GQ weights to the frame by tract × major type,
D&M §11.5, so a published tract GQ total is close to a frame quantity), and
split across the tract's `B_t` block groups by a concentrated draw (GQ sit
in facilities), proposal (derived here):
`(G_b)_{b ∈ t} ~ DirMult(G_t, (β/B_t) 1)`, small `β` (`β → 0`: all in one
block group). In the model, the split is informed only by the gap between
the block-group person tables (B01001's universe is the total population,
GQ included) and the household tables (B19001, B25003).

**Housing units** (proposal, derived here): one Dirichlet-multinomial over
the household atoms and the vacant atom,

`counts_b ~ DirMult(A_b, α_b π_b)`, `π_b = ((1 − s_b) p_b^hh, s_b)`,

with `p_b^hh` = L2's `p^H_b` and `s_b` the
block group's vacancy share. By the Dirichlet's aggregation property
(standard), the vacant count is then `DirMult(A_b, α_b (1 − s_b, s_b))`
(beta-binomial) and, given the number of households `H_b`, their
composition is `DirMult(H_b, α_b (1 − s_b) p_b^hh)`. `s_b` = the PUMA's
rate `s` in every block group (the user, 2026-12-09: no block-group vacancy
effect; checked by V1, §6), so vacancy varies across block groups through
the Dirichlet alone.

**GQ persons:** `DirMult(G_b, α^GQ_b p^G_b)`.

**Overdispersion:** `α_b = κ A_b / A_P`, `κ = c n_P` (as §29's DGP-A, with
housing units in place of units); the same rule for GQ with `G_b`.

Households and vacant units are therefore random (their sum fixed); in the
real data they are all estimates.

### L4. Sample (constant rates)

* Sort: tract, then block group, then at random (the user, 2026-12-09: the
  real sort is geographic, but that needs an unobserved geographic layer).
* **Systematic** 1-in-8 from a random start over the housing units (the
  code's `PI` = 1/8). GQ persons are a separate frame (the user,
  2026-12-11): their own systematic 1-in-8 sample from their own random
  start, sorted the same way, each resident sampled individually (version
  16).
* Households self-respond with probability 0.55; the rest, and every vacant
  unit, form the CAPI universe; a **systematic** 1-in-3 CAPI
  subsample of it in sampling order (factor 3, the others 0); a subsampled
  household completes with probability 0.63; a subsampled vacant unit is
  identified (D&M §11.9: "it is assumed that all vacant units and deletes
  are properly identified in the field"). GQ persons respond with
  probability 0.74. (The code's constants, `block_groups.py`.)

### L5. Estimation (controls known exactly at the PUMA)

In order, after D&M ch. 11 (`§` its sections), each weight one per unit:

1. Base weight `8 ×` the CAPI factor; GQ persons `8`.
2. Noninterview adjustment by tract (cells collapsed to at least 10
   responding households, as `noninterview_cells`; the cells fixed from the
   full sample); noninterviews get weight 0; vacant units keep their
   weight (§11.9).
3. **Tract frame step** (§11.11, 5-year; steps 1 and 5, Table 11-8): in
   tracts with at least 300 housing units, the weights of interviewed
   households and vacant units ratio-adjusted (GREG with one variable) to
   the tract's true housing units (the ACS: frame counts of addresses,
   deletes included). Housing units only: the step's administrative-record
   age/sex and race/ethnicity counts are left out.
4. **Housing units** (§11.10, HPF): occupied plus vacant units scaled to the
   PUMA's true housing units (the user: controls as if from the Population
   Estimates Program, taken as exact, at the PUMA only).
5. **Persons** (§11.10): interviewed households raked to the PUMA's true
   household persons by sex × broad age (the code's six bands; their sum is
   the household population, so it is no separate control), with the
   households' estimate held at step 4's estimate of occupied units; vacant
   units unchanged, so the housing units stay at the control.
6. **GQ** (§11.5): responding GQ persons' weights ratio-adjusted to the true
   `G_t` by tract × major type (the two the atoms carry: institutional,
   noninstitutional), then to the PUMA's true GQ persons by major type (the
   county constraint's analogue: it spreads a cell without respondents over
   its type's respondents; version 17). No post-stratification (the user:
   the ACS's is at state × major type, ignored).
7. **Replicates** (D&M ch. 12; version 17): 80 successive difference
   replicates (`sdr_factors`, `hadamard_paley`; rows (2,3), (3,4), … as
   Table 12-1), housing units in their sampling order with the ACS's two-tier
   tract finite population correction (version 18: self-responders and the
   CAPI subsample each their own); GQ persons in
   their own sampling order, their own sequence, no correction. Steps 1–6
   repeated per replicate with the full sample's collapsing.

### L6. Publication: the data

For a selection of cells at block group and tract: `Ŷ` (the full-sample
weighted totals) and `v̂ = (4/80) Σ_r (Ŷ_r − Ŷ)²`; a cell estimated as zero
gets the Census zero-count variance `w·k` (`census_data_sources.md` §3), `w`
the larger of the PUMA's average final housing-unit and person weights (the
state's stand-in, version 17), `k` by the area's population (4 for block
groups under 5,000). The cells: step 6's fitted tables (block group
B01001, B03002, B08301, B19001, B25003, C24010; tract only B17024, B23001,
B26001), **B25001 and B25002** (housing units, occupancy: now data like any
other table), and the held-out sets B1 and B2 (`heldout_split.py`).

## 2. Deliberate simplifications (known gaps from the real ACS)

| | ACS (D&M) | here |
|---|---|---|
| 1 | geographic sort within tract (tract, block, street, house number; ch. 4) | random within block group |
| 2 | 16 block sampling strata, 0.5–15% a year (Table 4-2) | one rate, 1/8 |
| 3 | CAPI rates by tract and mailability, 33.3–66.7% (Table 4-4) | one rate, 1/3; no mailability |
| 4 | response and completion vary | constant |
| 5 | GQ a separate state-level sample at a state rate (Tennessee 2022: 2.25% a year, Table 4-5); small facilities whole, large ones in groups of 10 (§§4.5–4.7) | GQ a separate frame, residents sampled singly by a systematic 1-in-8 sample (the user, 2026-12-11) |
| 6 | noninterview cells tract × building type | tract only |
| 7 | controls are PEP estimates by subcounty area and weighting area; race/Hispanic origin × sex × age (up to 156 cells) | the truth, at the PUMA only; sex × broad age |
| 8 | 5-year model-assisted step (§11.11): tract calibration to frame counts and, where the model passes, to administrative-record age/sex and race/ethnicity counts | frame counts (housing units) only (the user, 2026-12-09) |
| 9 | person weights can differ within a household; the housing unit's weight is the householder's | one weight per unit |
| 10 | the frame is of addresses; deletes (demolished, nonexistent, commercial addresses; §11.9) are identified in the field | no deletes: the frame is housing units. Deletes could return later as a fixed, assumed rate, for sensitivity only: no published cell carries them, so they cannot be estimated |
| 11 | GQ: persons imputed into not-in-sample facilities, and a GQ design factor in the replicate variance (ch. 11 §11.5, ch. 12) | no imputation and no design factor: every GQ resident is sampled singly and is its own replicate unit (version 17) |
| 12 | the replicate row pairs follow a fixed sequence of 780 pairs (Navarro 2001a, cited in ch. 12) | consecutive pairs (2,3), (3,4), … as Table 12-1's example |
| 13 | GQ weights constrained by tract, county and state × major type | tract, then PUMA × major type (version 17) |

## 3. Pinned (not in phase 1)

* **The PUMA's PUMS records.** The PUMA's distribution over atoms has two
  sources of information (the user, 2026-12-09): **(1)** the published
  tables, and **(2)** the PUMA's PUMS sample. In the pathway the PUMS records
  are a subsample of the same responses that make the tables, so the two
  sources are not independent. How the PUMS subsample is selected from the
  ACS sample, and its size, are not yet checked. Left out of phase 1;
  `θ_P` fixed at step 1.
* ~~D&M ch. 12~~: read; the finite population correction and the GQ
  replicate units decided (version 17).

## 4. Code

New module `src/pmedm_vb/latent/generative.py` (the simulator: L0–L6) and a
driver `experiments/latent/generative.py` with an sbatch wrapper. Reused
without change: `components.atom_probabilities`, `calibration.rake`,
`sdr_factors`, `hadamard_paley`, `calibration_variables`,
`block_groups.noninterview_cells`, `step6_stage2.setup` (atoms, `T0`, `h`,
`θ`, log base, table layout), `heldout_split`. The existing survey
(`_survey_with_units`) is the model for L4–L5 but is not edited: L5 differs
(the vacant atom, the tract frame step on housing units, PUMA housing-unit and household-population controls, GQ
post-stratification).

## 5. Settings (for approval)

1. `(c, τ_H)`: `c` ∈ {2, 0.25} (as §29); `τ_H` ∈ {0.5, 0.125} × `τ_ref`,
   `τ_ref` = `kern100`'s 0.2841 (`STEP3b_latent.qmd`); version 12 (2× gave
   block groups of essentially one atom).
2. `A_b`: the published housing units (B25001), rounded.
3. `s`: the PUMA's published vacancy rate (B25002).
4. `G_t`: the published B26001, rounded; the split's `β` = 0.5.
5. Replicates of the truth: 10 per setting (as §29); survey redraws per
   truth: 400 for the checks in §6.

## 6. The simulator's checks (phase 1; rules fixed before results)

Each layer is built and checked before the next. Monte Carlo checks pass
when every pooled statistic is within 3 Monte Carlo standard errors of its
target.

| | layer | check | pass |
|---|---|---|---|
| G1 | L0–L2 probabilities | household atoms' `p_b` against the engine's (`probabilities`) at the same `U` | max abs difference ≤ 1e-10 |
| G2 | L3 population | status and composition counts: mean and covariance by bin against the closed-form Dirichlet-multinomial (`dirmult_moments`), 1,000 draws; the covariance through random combinations of the functionals | every ruled |z| ≤ `z*`, Bonferroni at family-wise 5% over the run's `k` ruled z values (bins from expected count 1 and the combinations; lower bins reported; version 12); totals exact |
| G3 | L4 selection | each block group's selected housing units `⌊A_b/8⌋` or `⌈A_b/8⌉` (derived here: a run of `A_b` in a 1-in-8 systematic sample); each unit's selection rate over redraws | exact; the rest Bonferroni at family-wise 5% over the check's ruled z values (version 16) |
| G4 | L4 response, CAPI | interview rate per unit kind against `π(p_s + (1−p_s)c/3)` and its analogues | Bonferroni at family-wise 5% over the check's ruled z values; the CAPI subsample's size exact (version 16) |
| G5 | L5 weights | every control met in every redraw and replicate: the noninterview cells' totals, the framed tracts' housing units (after step 3), the PUMA's housing units (after steps 4 and 5), the persons by band and the households (step 5), the PUMA's GQ by major type, and the tract × major type GQ cells with respondents in a type with no empty cell (step 6); the estimates' mean over redraws against the truth, by level (block group, tract) and the truth's count bin | relative gap ≤ 1e-8; bias reported |
| G6 | L5 replicates | `E v̂` against the redraws' variance of `Ŷ`, by cell and bin; the distribution of `v̂ / Var(Ŷ)` (an empirical `ν`) | reported (a property of the design, not a bug test) |
| G7 | L6 publication | aggregate rows equal the sums of their leaves; zero estimates carry `w·k` | exact |
| V1 | L3 vacancy against the real data | on the real B25002 block groups, the spread of vacancy rates beyond their replicate variances, against the Dirichlet-multinomial's alone at `c` 2 and 0.25 (the user: `e_b` dropped, but checked); version 24: `φ = Σ_b [(V_b − s A_b)² − v_b] / Σ_b s(1−s) A_b` on the real data and on the simulator's published estimates over G8's draws, with the Dirichlet-multinomial's value for the population alone and per block group `z` | reported |
| G8 | L5–L6 against the real data | by tract and block group, the medians of housing units' replicate variance over their estimate (real: 7.3, 11.9), over occupied units' (0.98, 1.00), and vacant over occupied (0.17, 0.07) (`PLAN_latent_step6.md` §23) | reported |

## 7. Phase 2: inference against the simulator (draft for approval, version 27)

**Aim.** The posterior of the latent quantities given the published data
`(Ŷ, v̂)` matches the simulator's truth: calibrated intervals for `U_b`, the
block groups' counts and the functionals. Rule and pass items as
`PLAN_latent_step6.md` §29 §0: one component at a time, everything upstream
at the truth, stop at the first failure; (M) tests ask whether the model
matches the DGP, (I) tests whether the code's posterior matches the model
(data drawn from the model's own assumptions).

### 7.1 The inference model against the simulator (from the code)

| | simulator (L0–L6) | current inference model (`HANDOFF_generative.md` §4) |
|---|---|---|
| 1 | households: `p^H_b` over the household atoms, tilted by `U_b` | one `p_b` over every atom, households and GQ, tilted by `U_b` |
| 2 | GQ: untilted `p^G`, the tract's `G_t` split across block groups by `DirMult(β/B_t)` | GQ atoms in the same `p_b` |
| 3 | a vacant atom, rate `s`; `A_b` housing units fixed (the frame) | no vacant units; block-group totals `N_b` from the totals module (published totals, a cut) |
| 4 | counts `DirMult(A_b, α_b π_b)` | Gaussian with the Dirichlet-multinomial's moments (§29 C3: moments exact, shape poor below about 10–30) |
| 5 | `Ŷ` from the ACS-like design (systematic, CAPI, weighting, calibration) | `Y ~ N(Dx, Σ)` |
| 6 | `v̂` from 80 SDR replicates (G6: about 0.98–0.99 of the true variance at tract; at block group 2.2× for housing units, 1.1–1.2× for common cells; GQ cells biased) | `Σ` from a variance function fitted to `v̂`, held fixed; `v̂` given no likelihood |

Rows 1–3 are differences of structure, decided before any test: the model
can be changed to the simulator's structure, or the simulator to the
model's (§7.4 item 1).

### 7.2 Stages

* **Stage A, no survey (exact or closed form).** A1 the mean structure
  (done: G1, the engine's `p^H_b` against the simulator's, 1e-10).
  A2 the counts: the model's count moments against the simulator's
  Dirichlet-multinomial over households and vacant, and the GQ split (closed
  form, as §29 C3). A3 the tables from counts: the model's operator against
  the simulator's population tables (`estimate` with every unit at weight 1).
* **Stage B, the likelihood of `Ŷ` (M).** B1 the model's `Σ(x)` (§7.3)
  against the simulator's redraw variance of `Ŷ` at the truth, by level and
  bin (G6's redraws reused); B2 the distribution of `v̂` given the truth
  against the model's term for it (bias and `ν`, G6's numbers).
* **Stage C, inference (I, then M).** C1 the conditional allocation given
  `U` and the totals; C2 `U` (MAP and Laplace, or whatever §7.4 item 4
  picks); C3 the block-group totals; C4 the assembly. Each first on data
  drawn from the model's own likelihood (I), then on the simulator's
  publication (M). `θ`, `τ`, `c` at the truth in the first version.

### 7.3 The likelihood (version 28)

**Why not the Poisson variance** (the user asked, 2026-12-13, whether the
draft's likelihood was the one to build for this simulator; it was not):
(a) a Poisson-sampling variance has the count term that this design's
systematic sample within sorted block groups does not (phase 1, version 21);
(b) `v̂`'s expectation is not `Ŷ`'s variance (G6: 2.2× for housing units at
block group), so the two need separate functions; (c) 44–60% of published
block-group cells are zero (G7) and small cells are nearly discrete, which a
Gaussian does not describe.

**Route** (proposed): first version, `Ŷ | x ~ N(Ŷ's mean, Σ(x))` with
`Σ(x)` the design variance below, on cells chosen by a rule that does not
look at the data (open: a fixed collapse, or a threshold on the prior's
expected sample count); `v̂` left out (a posterior given part of the data
stays calibrated). Later: a term for `v̂` with the replicate estimator's
own expectation; a discrete or compound model for small cells;
simulation-based inference noted (its scaling not checked).

**The design variance** (derived here, first-order linearization; the
simulator's steps, `PI` = 1/8 = `π`, CAPI interval `k` = 3, self-response
`p`, completion `c`, GQ response `ρ`, `q = p + (1−p)c`). For one cell, `z_i`
each unit's contribution (a household's from its atom, a vacant unit's, a GQ
person's), already masked to the cell's area:

1. *Rake* (step 5): `z̃_i = z_i − x_i'B` for households, `x_i` the six bands,
   `B` the bands' part of the population regression of `z` on (1, bands)
   over the PUMA's households (the intercept's control is its own estimate,
   so its part is not subtracted); vacant units `z̃_i = z_i`. GREG
   linearization (Deville & Särndal 1992, *JASA* 87, not re-read for this
   plan); raking and GREG agree to first order.
2. *Noninterview and frame steps* (steps 2–3, cells = tracts; step 4 is the
   identity when every tract is framed, as in this PUMA): per tract `t` with
   `N` households and `M` vacant units, `A = N + M`,
   `ȳ_t = Σ_hh z̃/N`, `e_i = z̃_i − ȳ_t` (households),
   `d_t = ȳ_t − Σ_all z̃/A`; the selection variable `y*_i = e_i + d_t`
   (households), `z̃_i − Σ_all z̃/A` (vacant). `Σ_t y* = 0`: the frame step
   removes the tract's count term.
3. *Selection* (systematic 1-in-8 in sorted block groups, taken as
   stratified simple random sampling by block group):
   `V_sel = (1/π − 1) Σ_b A_b/(A_b − 1) Σ_{i∈b} (y*_i − ȳ*_b)²`.
4. *Self-response* (independent): `V_self = (1/π) p(1−p)(1−c)²/q² Σ_hh e_i²`.
5. *CAPI subsample* (systematic 1-in-`k` of the non-self-responders and
   vacant units, taken as stratified by block group):
   `V_CAPI = (1/π)(k − 1) Σ_b Σ_{i∈b} u_i (a_i − ā_b)²`, `u_i = 1 − p`
   (households), 1 (vacant), `a_i = c e_i/q + d_t` (households), `y*_i`
   (vacant), `ā_b` the `u`-weighted mean in `b`.
6. *Completion* (independent): `V_compl = (1/π) k (1−p) c(1−c)/q² Σ_hh e_i²`.
7. *GQ* (its own frame, stratified by block group; Bernoulli response;
   ratio by tract × major type, every cell assumed to have respondents):
   `r_i = z_i −` the cell's mean;
   `V_GQ = (1/π − 1) Σ_b SS_b(r) + (1/π)(1−ρ)/ρ Σ r_i²`.

`Var(Ŷ) ≈ V_sel + V_self + V_CAPI + V_compl + V_GQ`; a covariance is the same
sums with products of two cells' variables; independent across tracts
except through `B`. All sums are over units, and units of one atom in one
block group are alike, so `Σ` is a function of the population `x` (atom
counts per block group, vacant units, GQ persons).

**Checked in scratch** (the mock population of the G5/G6 tests, 1,500–2,000
redraws of the simulator's sample and weights, no replicates; not yet on the
real setup). Formula over Monte Carlo, summed over cells:

| | functionals, block group | functionals, tract | housing units, block group | housing units, tract | vacant |
|---|---|---|---|---|---|
| tracts about 700 housing units, no rake | 0.98–0.99 | 0.98–0.99 | 0.82–0.90 | 0 = 0 | 0.93–1.04 |
| tracts 1,350–2,400 (the PUMA's size), no rake | 0.99–1.00 | 0.99 | 0.91–0.98 | 0 = 0 | 0.94–1.07 |
| the same, full weighting | 0.98–0.99 | 0.98–0.99 | 0.82–0.90 | 0.19–0.72 | 0.94–1.07 |

What it misses (found by the checks): **(i)** the systematic sample's
rounding (each block group gets ⌊n/k⌋ or ⌈n/k⌉, neighbours dependent):
with every household self-responding the formula gives 0 for block-group
housing units and the Monte Carlo 70–110; it matters only where the
stratified term is near zero (housing units by block group). The selection
part is exact given the frame (enumerate the 8 starts); the CAPI part's
universe is random. **(ii)** The rake's second-order term: for tract
housing units the first-order term is near zero (the tract's share is
nearly unrelated to the bands), so the variance is second order; the same
gap with GREG in place of raking (0.19–0.72), so not raking's
nonlinearity. **(iii)** Smaller tracts lose more to the linearization
(0.96 against 0.99). Not covered: merged noninterview cells, unframed
tracts, GQ cells without respondents (the GQ bias, §9 item 3).

### 7.5 The likelihood, written out (version 29; draft, derived here)

**Notation.** Block groups `b`, tracts `t ∋ b`. Household atoms `a` (each
with its published-cell contributions `z_a` and its six band counts `x_a`),
GQ atoms `g` (contributions `z_g`, major type `τ(g)`), the vacant status
(contributions `z_v`: 1 in the housing-unit and vacant cells, else 0). The
frame is known: `A_b`, `G_t`, `s`. Design constants: `π` = 1/8, `k` = 3,
`p` = 0.55, `c` = 0.63, `ρ` = 0.74, `q = p + (1−p)c`.

**Cells.** `𝒥` is the set of published cells used, `(r, j)` with `r` a block
group or tract and `j` a column; chosen by a rule that does not look at the
data (open: §7.4 item 2). A unit in block group `b` contributes to cell
`(r, j)` the amount `z_j · 1{b ∈ r}`; write `z_{ba}`, `z_{bg}`, `z_{bv}` for
the vectors over `𝒥` of an atom placed in `b`. A total is dropped when all
its leaves are in `𝒥` (otherwise `Σ` is singular).

**Population** `x = (n, m, g)`: `n_{ba}` households of atom `a`, `m_b`
vacant units, `g_{bg}` GQ persons; `N_b = Σ_a n_{ba}`, `A_b = N_b + m_b`,
`G_b = Σ_g g_{bg}`. Its distribution given `U` is L2–L3 (§1). The true
cells: `Y(x) = Σ_b [Σ_a n_{ba} z_{ba} + m_b z_{bv} + Σ_g g_{bg} z_{bg}]`.

**Observation model.** `Ŷ_𝒥 | x ~ N(Y(x), Σ(x))`: the mean is the truth
(the estimator unbiased to first order; GQ cells are not, §9 item 3);
`Σ(x)` the design variance, built in four stages.

1. *Rake residual.* `B = (Σ_{b,a} n_{ba} x̄_a x̄_a')⁻¹ Σ_{b,a} n_{ba} x̄_a z_{ba}'`,
   `x̄_a = (1, x_a)`; `B_x` its rows for the bands. Then
   `z̃_{ba} = z_{ba} − B_x' x_a`, `z̃_{bv} = z_{bv}`.
2. *Tract residuals.* For each tract, `N_t = Σ_{b∈t} N_b`,
   `M_t = Σ_{b∈t} m_b`, `A_t = N_t + M_t`,
   `ȳ_t = N_t⁻¹ Σ_{b∈t} Σ_a n_{ba} z̃_{ba}`,
   `Z̃_t = Σ_{b∈t} (Σ_a n_{ba} z̃_{ba} + m_b z̃_{bv})`,
   `e_{ba} = z̃_{ba} − ȳ_t`, `d_t = ȳ_t − Z̃_t/A_t`;
   `y*_{ba} = e_{ba} + d_t`, `y*_{bv} = z̃_{bv} − Z̃_t/A_t`.
3. *GQ residuals.* `r_{bg} = z_{bg} − r̄_{t,τ(g)}`, `r̄_{tτ}` the mean of
   `z` over the tract's GQ persons of type `τ`.
4. *Phases* (each `Σ_b` over block groups; `⊗²` the outer product
   `v v'`; `ȳ*_b`, `ā_b`, `r̄_b` the block group's weighted means of the
   variable in that line):
   * `V_sel = (1/π − 1) Σ_b A_b/(A_b − 1) [Σ_a n_{ba} (y*_{ba} − ȳ*_b)^{⊗2} + m_b (y*_{bv} − ȳ*_b)^{⊗2}]`
   * `V_self = (1/π) p(1−p)(1−c)²/q² Σ_b Σ_a n_{ba} e_{ba}^{⊗2}`
   * `V_CAPI = (1/π)(k − 1) Σ_b [(1−p) Σ_a n_{ba} (a_{ba} − ā_b)^{⊗2} + m_b (a_{bv} − ā_b)^{⊗2}]`,
     `a_{ba} = (c/q) e_{ba} + d_t`, `a_{bv} = y*_{bv}`, `ā_b` weighted by `(1−p)` and 1
   * `V_compl = (1/π) k (1−p) c(1−c)/q² Σ_b Σ_a n_{ba} e_{ba}^{⊗2}`
   * `V_GQ = (1/π − 1) Σ_b G_b/(G_b − 1) Σ_g g_{bg} (r_{bg} − r̄_b)^{⊗2} + (1/π)(1−ρ)/ρ Σ_b Σ_g g_{bg} r_{bg}^{⊗2}`

   `Σ(x) = V_sel + V_self + V_CAPI + V_compl + V_GQ`.

**Collapsing the population.** `x` is latent and discrete (counts over
155,047 atoms per block group), so it is integrated out approximately:
given `U`, `x` has mean `μ(U)` and covariance `C(U)` in closed form for the
households and vacant units (the Dirichlet-multinomial's, §29 C3); for GQ,
the split and the counts nested (`α^G_b` depends on `G_b`; plugging in
`E G_b` is an approximation, not checked). `Y(x) = D x` is linear, so

`Ŷ_𝒥 | U ≈ N(D μ(U), S(U))`,   `S(U) = D C(U) D' + Σ(μ(U))`,

with `Σ` evaluated at the population's mean (`Σ` is not linear in `x`
through `ȳ_t`, `Z̃_t`, `B` and the block-group means, so
`E Σ(x) ≠ Σ(E x)`; the gap is not measured). The log-likelihood is

`ℓ(U) = −½ log|S(U)| − ½ (Ŷ_𝒥 − D μ(U))' S(U)⁻¹ (Ŷ_𝒥 − D μ(U))`,

and the posterior `p(U | Ŷ_𝒥) ∝ exp(ℓ(U)) Π_b N(U_b; 0, τ² I)`, with `θ`,
`τ`, `κ` known in the first version. Unlike today's engine, `S` depends on
`U` through `Σ(μ(U))`, so its gradient goes through `Σ`. The counts given
`U` and `Ŷ`, and so the functionals, follow from the joint Gaussian of
`(x, Ŷ)` as today's conditional allocation, with `Σ(μ(U))` in place of
today's fixed `Σ`.

**Approximations, in one list.** Systematic sampling taken as stratified by
block group (misses the rounding, §7.3 (i)); first-order linearization of
the ratio steps and the rake (misses the rake's second order, §7.3 (ii));
noninterview cells = tracts and every tract framed (true in this PUMA);
every GQ cell with respondents; the estimator's mean = the truth; Gaussian
`Ŷ` (why cells are chosen); the population collapsed by its first two
moments, `Σ` at the mean; `v̂` not used.

### 7.6 G9: the sample in the published data (version 30; reported, no rule)

**Why.** Most published block-group cells come from a few sampled units
(G5: about 54% of nonzero household-only cells have a true count under 30,
at most about 2–3 interviewed units), so `Ŷ` is a sum of a few weights and a
Gaussian is a poor shape for it. Derived here (not from the literature):
with the atoms drawn as a multinomial (the Dirichlet-multinomial as a
mixture of them) and a within-block-group simple random sample (the
design's sort and systematic draw), the interviewed units' atoms are
`Mult(r_b, π_b)` (`DirMult(r_b, α_b π_b)`), the population dropping out;
with a common weight per route `Ŷ = G'(w_s m_s + w_c m_c)`. The SDR
replicates' covariance, with fixed weights, is `Σ_i c_i² w_i² x_i x_i'`
plus terms between units adjacent in the sort (−) and 79 apart (+, the
80-replicate design's period); checked numerically on `sdr_factors`. So
`v̂_k` with `Ŷ_k` tells how many units contributed by route, and `Σ̂_jk`
which units two cells share. If `(Ŷ, Σ̂)` nearly fixes the sample, the
likelihood can be the multinomial over the recovered sample (the
augmentation route, all cells jointly); if not, per-cell discrete
likelihoods with a composite adjustment.

**What.** The driver's G9 (module notes): D1 the route counts from
`(Ŷ_k, v̂_k)` (oracle route weights: an upper bound in that, a crude
nearest-point solver in the other), D2 `v̂` against its squares-only part,
O1 shared units from the off-diagonals, I1 atoms alone in their class of
identical published cells (atoms in one class are one category to the
likelihood, so I1 bounds recovering atoms, not the likelihood). Settings:
`c` 2 (V1: 0.25 is outside the real vacancy spread); the V1 grid queued.

### 7.7 R1: the real small cells (version 32; reported, no rule)

**Why.** G9: in the simulator a small cell's `(Ŷ, v̂)` fixes its route
counts, because every weight is near one of two values (households' weights
within 0.94–1.06 of their tract-route mean). Real weights vary more (how
much, unmeasured here). R1 asks, from the published data alone, whether the
real small cells show the same structure: `n_eff = Ŷ²/v̂` bunched near the
simulator's values (about 1.1 for one contributor, 1.7 or 2.3 for two), the
apparent single contributors' estimates (their weights) as concentrated, and
the correlations of pairs of small cells split near 1 and 0 (shared or
not). If so, the route through the recovered sample (§7.6) may carry to the
real data; if not, it is the simulator's only.

**What.** The driver's R1 (module notes). The real side is the step 6 "all"
problem's block-group cells, the ones with Census replicates (the held-out
tables carry none); the thresholds `R1_SINGLE` 1.3 and `R1_PAIR` 1.5 picked
to catch one contributor in the simulator. The PUMS household weights are
a guide only (the PUMS is a subsample with its own weights; how closely its
weights follow the full sample's is not checked here). Block groups only.

### 7.8 R2: are the weights readable? (version 34; reported, no rule)

**Why.** Weights cannot be calibrated from outside the data, but the data
may reveal them (derived here): a cell whose only contributor is one
household has `Ŷ` its weight (rounded) and `n_eff ≈ 1/c²` whatever the
weight; a household is in one cell of every household table, so its weight
recurs, and the replicate correlation of two such cells is about 1 whatever
the weight. Real weights may be lumpy (households of a tract and sampling
stratum share a base weight and CAPI rate, D&M Tables 4-1, 4-4) or
multimodal (CAPI modes at 2–3 times the base; spread from the rake by the
householder's race × sex × age, pp. 11-18 and 11-22, and the 5-year
model-assisted step, pp. 11-24–25). Lumpy: weights read off single cells,
larger small cells decomposed as sums. Multimodal: a weight distribution with
a few parameters per tract estimated from the single cells. Neither: the
weight-free route (§7.5 discussion: Gaussian for large cells, zero/nonzero for
small, the off-diagonals for shared households, `r_b` a parameter).

**What.** The driver's R2 (module notes), household cells only (person
weights differ within a household, p. 11-21), simulated values rounded as
the real are.

### 7.9 The frame model (version 36)

The inference model with the simulator's structure, `src/pmedm_vb/latent/frame_model.py` (module notes give the derivations), for one PUMA given `θ`, `τ`, `κ`:

1. `u_b ~ N(0, τ²I)`; `p^H_b` the simulator's, over the household atoms.
2. Housing units `DirMult(A_b, α_b π_b)`, `π_b = ((1 − s)p^H_b, s)`, `A_b` and `s` known (the frame). The vacant atom has no table row, so `n_b = (1 − s)A_b`, `c_b = (1 − s)A_b(A_b + α_b)/(1 + α_b)`, `Cov = c_b(M2_b − (1 − s)μ_bμ_b')`.
3. GQ: `G_t` split over the tract's block groups with a GQ address (`gq_ok`; a tract with GQ persons and none: all its block groups), `p^G` untilted. Constant in `U`: its mean is taken off `Y`, its covariance (beta-binomial split moments) added to each tract's block.
4. `Y ~ N(m, Σ̂ + S_model)`, `Σ̂` diagonal, the publication's variances (zero cells `w·k`); no GVF, no composition inflation, no free shares and no cut totals.
5. Fitted cells: the step 6 default problem's cells (`T0`'s base cells), no table totals, no B25001/B25002 (their means are known given `A_b`, `s`).
6. Posterior: Laplace on `U` (`fit_cut_U`, `cut_information`, which ignore `ψ` here); block-group counts conditional on `U` and `Y` (to be built with the coverage test, with the `(1 − s)` and GQ terms).

**GQ addresses** (Census Address Count Listing Files, Geography Division): per census block, the Master Address File's housing-unit and GQ address counts (GQ addresses, not persons). In Knox County 107 of 301 block groups have a GQ address in the 2020 Census file, 110 in December 2024. The ACS frame is a filtered extract of the MAF (D&M 2022 §3.6), so MAF housing-unit counts are not `A_b`; `gq_addresses.json` compares them with B25001 before any change to `A_b`.

### 7.10 C0/C1: coverage at the true parameters (version 37)

**What it evaluates.** Whether the frame model's posterior is calibrated when everything but the data is known: θ, τ, `c` at the truth, the model fitted to a simulated publication, its intervals scored against the simulated population. C0 fits the true counts measured with exactly the model's Gaussian error (`Y0 = D x + N(0, Σ̂)`), so it tests the computation (the Gaussian collapse of the Dirichlet-multinomials, Laplace on `U`, the conditional Gaussian of the counts); C1 fits the simulated survey's estimates. If C0 passes and C1 fails, the failure is in the likelihood's description of the published data.

1. Per replicate (`--c-draws`, default 20; setting `c` 2, `m` 0.5): a new population, sample and weights; C1's data the estimates of the step 6 default problem's cells (tract and block-group rows) with L6's zero rule, `Σ̂` their diagonal (a nonzero estimate without replicate variance gets 1, counted).
2. Fit: `frame_engine` at the truth; the MAP of `U` (`fit_cut_U`, Gauss–Newton L-BFGS), its Laplace sd, `--c-udraws` (200) draws.
3. Counts: per block group and block-group cell (households and GQ persons), the mixture over the draws of the conditional Gaussian given `U` and `Y` (`frame_conditional_moments`); the truth's PIT (50% interval `|PIT − ½| ≤ ¼`, 90% `≤ 0.45`) and standardized error (mixture mean and variance); cells with no predictive variance left out (counted).
4. Scores by group (household-only cells: no GQ atom in the cell; GQ cells in block groups that may hold GQ; GQ cells in those that may not) and by the truth's expected count (`<1, 1–3, 3–10, 10–30, 30+`): 50% and 90% coverage, msse, share `|z| > 3` against handoff §8's bands; `U`'s z (block groups with housing units) sd against 0.9–1.1. Reported, no decision rule.

**Version 38 arms** (diagnostics of C1): C1-indep fits C1's `Ŷ` with the published variances of a second, independent sample of the same population (§18 of `PLAN_latent_step6.md`'s test: if it recovers, C1's narrowness is the variances' dependence on their own estimates); C1-noT leaves out the tract rows of cells also published at block group (the tract rows' double counting). Every arm's scores also split by whether C1's `Ŷ` is 0 (the zero rule's `w·k`). Coverage from the randomized PIT.

**Version 39 arms**: C1-avg (C1's `Ŷ` with `v̄`, the replicate variance averaged over 20 further samples of the population) and D1 (per published row, C1's error over `v̂`, `v̄` and `s²`, no fitting). If D1's msse is well above 1 with `v̂` and near 1 with `v̄` and `s²`, and C1-avg calibrates, C1's narrowness is the noise in `v̂`; if D1 is near 1 with `v̄` but C1-avg fails, the cause is correlation between rows.

**Version 40 arms**: C1-avg-noT (C1-avg without the tract rows that sum block-group cells) and C1-avg-cov-noT (C1-avg-noT with the averaged within-tract replicate covariance), and D2 (sums of C1's errors over their variance with and without that covariance). If C1-avg-noT calibrates, the remaining narrowness was the duplicated tract rows; if only C1-avg-cov-noT does, correlation between a tract's rows; D2 shows the correlation directly, without a fit. If neither calibrates and D2 is near 1 with `1'C̄1`, the cause lies elsewhere (heavy tails, or the model's own covariance).

**Version 41**: the -noT arms leave out every redundant cell (`redundant_cells`), not only the tract cells with a block-group cell's column. The printed list says which identities exist in the fitted tables; C1-avg, which keeps them, remains the comparison.

**Version 42 arms**: C0-avg-noT (a control: Gaussian errors with the same `Σ`) and C1-flip-noT (the actual errors' sizes, their structure removed). If C0-avg-noT fails, the cause is on the model's side; if it passes and C1-flip-noT calibrates, the cause is the errors' structure (correlation with each other or with the truth); if C1-flip-noT fails too, their distribution's shape against the Gaussian likelihood. `sd/√v̄` shows how much precision the model adds beyond the cell's own row.

**Version 43 diagnostics**: D3 (a clearly negative slope: the estimates already pulled toward the prior mean, so the model shrinks them twice) and D2 across the PUMA (well above 1 with the within-tract covariance: errors correlated across tracts, which C1-avg-cov-noT left out). One replicate gives 80 + 135 PUMA-wide sums, so that part is rough.

**Version 44 diagnostic**: D4. If `b²` is larger for the real errors than for the flipped, the errors are concentrated in the directions the model passes to the cells (structure across rows); if `2ab` is positive for the real errors and near 0 for the flipped, the errors are tied to the truth's deviation in other cells.

**Version 45 runs**: C1-avg-noT, C0-avg-noT and C1-flip-noT, with D1–D4, under `--weighting base` (no calibration to the truth's totals: steps 3–5 left out) and `no-rake` (step 5 left out). If C1-avg-noT calibrates under `base` and D4's real and flipped parts agree there, the structure comes from the weighting's calibration; under `no-rake` and not `base`, from the rake; under neither, from the sample.

**Version 46 diagnostic**: D5. Real `b²` near the covariance kind and above the independent: the SDR replicates carry the structure, and C1-avg-cov-noT's failure is a separate matter; real above both: the replicates miss it.

### 7.4 Decisions for the user before building

1. The structure (§7.1 rows 1–3): change the inference model to the
   simulator's (households tilted, GQ apart, a vacant atom, `A_b` known),
   or simplify the simulator to the model's.
2. The likelihood route (§7.3): the first version as proposed, and how its cells are chosen (a fixed collapse, or a threshold on the prior's expected sample count); what to do about (i) and (ii) for the housing-unit cells.
3. What is inferred in the first version: `U_b` and the counts with `θ`,
   `τ`, `c` known (proposed), and when `c` and `τ` join.
4. The posterior approximation: the current Laplace and Gaussian
   conditional, or another.
5. The step 6 chat's §29 stage S0 (queued 2026-12-09 on the other branch):
   its results, if run, say which parts of the current model hold when `Σ`
   is known, and may shorten stage C.

## 8. For approval

1. §1 L2–L3 for the vacant atom and GQ (`β` = 0.5, a setting: published
   block-group GQ counts are rare).
2. §1 L5's order and the controls.
3. §2's simplifications.
4. §4's code locations (a new module under `latent/`).
5. §5's settings.
6. §6's checks and rules.

## 9. For the paper: discussion items

For the new paper on the generative model (not the first Bayesian PMEDM
paper, `HANDOFF_paper.md`). The author decided (2026-12-12) that the
simulator is accurate enough and that these go to the paper's discussion. Each is a property of the
simulator's design, found by its checks; whether the real ACS shares it is
**not known** (no published source found) and must not be stated as fact.

1. **Block-group replicate variances are too large for housing units and
   common cells** (versions 19–21). Expected replicate variance over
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
5. **The simulator's block-group occupied variance is about half the real**
   (version 26). Median replicate variance per occupied unit: real 12.3,
   simulator 5.8–5.9 (housing units 11.9 against 5.5–5.6); vacant units
   about 0.85 of the real at both levels. Step 6's earlier simulator found
   the same (0.45, `PLAN_latent_step6.md` §23). The cause is not
   established; §2's simplifications (one sampling rate, one CAPI rate, no
   deletes, no householder factor) are candidates, none tested. And at
   tract the simulator's housing units are held by the frame step while the
   real are not (real 7.3 per unit, simulator 0.08–0.19), §23's recorded gap.
