# Registration: discussion-period experiments R1-R4 (2026-11-06)

Committed before any run or analysis that it covers. Code: `rebuttal_2026-11-06/experiments/`. Outputs: `rebuttal_2026-11-06/results/`. Each outcome is reported whether it supports, partially supports or fails its prediction. Amendments go in a dated addendum committed before the affected run.

## Hypothesis under test

H: at practical context sizes, tabular foundation models (TFMs) behave like adaptive, locally weighted learners that are still refining their function. H predicts:

- (a) Their across-support spread decays at rates like an adaptive learner's (random forest), not like fixed-capacity learners' (logistic regression, early-stopped boosting).
- (b) Their mean predictions keep drifting as n doubles.
- (c) Single-row influence is local unless preprocessing is refit on each support.

## Disclosure of what has already been seen (exploratory, 2026-11-06)

These analyses were run before this registration and are reported as post hoc:

- An exploratory pilot fitted RF (300 and 1000 trees) and HGB with early stopping on the first 8 disjoint higgs supports at 1024-16,384 rows with the first 2000 test rows as queries. Results: RF slope -0.20 after Monte-Carlo correction; HGB-es -0.32.
- Drift/spread on those 8-support, 2000-query matrices: TFMs 0.27-0.32, RF 0.27, fixed learners at most 0.11.
- Influence locality and label atypicality on the stored k = n matrices and on the common-query study.

R2 below overlaps that pilot: its 50 queries are the first 50 of the pilot's 2000, and its first 8 supports are the pilot's. R2 is therefore a replication with three to six times more supports, not an independent test. R1 (other draws and 13 other datasets), R3 and R4 have not been looked at in any form.

## Definitions used throughout

- **Spread** at n: the mean over queries of the across-support SD (ddof 1) of p(y = 1 | x). Slope: OLS of log spread on log n.
- **RF-MC**: `RandomForestClassifier(n_estimators=1000, max_features="sqrt", random_state=0)`. Per support and query, the between-tree variance v is stored. The corrected across-support variance per query is max(Var_s(f) - mean_s(v)/1000, 0), and spread is the query mean of its square root.
- **HGB-es**: `HistGradientBoostingClassifier(learning_rate=0.05, max_iter=3000, early_stopping=True, validation_fraction=0.15, n_iter_no_change=50, random_state=0)`.
- **Logreg**: the paper's default-penalty pipeline (`influence_decay_refit.build("logreg", seed)`). Stored refits are reused where they exist.
- **Drift/spread** (split-half): supports at each n are split into two halves of equal size. For each octave n to 2n,

  D^2 = mean over the 2000 or 50 queries of (mbar1_2n - mbar1_n)(mbar2_2n - mbar2_n),

  where mbar1 and mbar2 are the half means. D^2 is averaged over 200 random balanced splits, or over all splits when there are 35 or fewer. The ratio is sqrt(mean over octaves of max(D^2, 0)) / sqrt(mean over octaves of the mean query variance at n). Interval: 1000 bootstrap resamples of queries and, within each half, of supports.

## R1. Adaptive comparators on the paper's stored draws, 14 datasets

**Draws and queries.** These are identical to the stored spread runs (support indices read from the run files; queries are the first 50 test rows).

- higgs and magic use 64-1024 with the 48 draws of `ask4-v25-higgs-var` and `ask4-v25-magic-var`.
- The 12 additional datasets use 64-512 with the 24 draws of `sa-<dataset>`. These are the same draws as `sb-<dataset>` and `rs-*-<dataset>`, which is checked before fitting.

**TFM slopes.** v2.5 slopes come from `ask4-v25-*` and `sa-*`. TabICLv2 slopes come from `ask4-tabicl-higgs-var`, `c7-tabicl-magic-var` and `sb-*`. They are recomputed from the stored probabilities.

**Sanity gate.** Before fitting RF-MC or HGB-es, refit logreg on two stored draws of two datasets and require max |p - stored p| < 1e-6. Otherwise stop and amend.

**Predictions (probability scale).**

- P1a: separately for v2.5 and TabICLv2, on at least 10 of 14 datasets, |s_TFM - s_RF| < min(|s_TFM - s_logreg|, |s_TFM - s_HGB|). Supported if both TFMs reach at least 10; partial if both reach at least 8; failed otherwise.
- P1b: on at least 10 of 14 datasets, both TFM slopes are flatter (greater) than s_HGB.
- P1c: on at least 10 of 14 datasets, the drift/spread ratio of each TFM exceeds that of logreg. Drift uses the overlapping draws; halves are independent draws, so the split-half product is unbiased.

**Failure rule.** If P1a fails, the revision does not describe TFMs as random-forest-like. It keeps only the comparison with fixed-capacity learners that P1b supports.

## R2. Disjoint higgs, 24-48 supports, 50 queries, 1024-16,384

**Stored TFM and reference arms.** `dh-v25-higgs` (48), `rh-v3-dh-higgs` (24), `rh-tabicl-dh-higgs` (24), `rh-tabfm-dh-higgs` (24), `dh-logreg-higgs` (48), `ap-knnsqrt-dh-higgs` (48).

**New fits.** RF-MC and HGB-es on the first 24 supports of `dh-v25-higgs` at 1024, 2048, 4096, 8192 and 16,384. Support indices are checked equal across all arms at each shared position. Drift uses the first 24 supports of every arm.

**Predictions.**

- P2a: the drift/spread ratio is at least 0.20 for each of v2.5, v3, TabICLv2, TabFM and RF-MC, and at most 0.15 for logreg and HGB-es (point estimates; intervals reported).
- P2b: |s_TFM - s_RF| <= 0.10 for at least 3 of the 4 TFMs.
- P2c: s_HGB is steeper than each TFM slope, with paired support-bootstrap difference intervals excluding zero for at least 3 of 4.

## R3. Label-noise injection

**Design.**

- Datasets: magic, pol, wilt, higgs (the paper's loaders).
- Supports: rng 10_000 + r, r = 0..23, n rows without replacement from the training split. If a support has one class, it is redrawn with the paper's rule.
- Queries: the first 200 test rows, which keep their true labels.
- Noise: rho in {0, 0.1, 0.2}. The flip set is the first round(rho n) entries of rng(70_000 + r).permutation(n), so the flips are nested across rho. Only support labels are flipped.
- Spread arms: TabPFN v2.5 shipped, v2.5 with FINGERPRINT_FEATURE=False, TabICLv2 (n_estimators=1, random_state=0), RF-MC and logreg, at n in {128, 256, 512, 1024}. TabPFN uses MPS with fp32, one estimator and random_state 0, as in the paper's MPS arms.
- Influence arms: v2.5 shipped, v2.5 fingerprint off, TabICLv2 and logreg, on magic and pol, at n = 256, rho = 0.1, r = 0..5, with the first 50 test rows as queries.
  - Deleted rows: all 26 flipped rows, plus the 26 unflipped rows at positions 26..51 of the same permutation.
  - Response: |margin(S \ i) - margin(S)| on the log-odds scale. For TabPFN, the base call is position-clean, moving row i to the end, as in the paper's scheme B.
  - "Near" means within the query's nearest 10% of the full support, by Euclidean distance on train-standardized features.

**Predictions.**

- P3a (locality of noise influence): L = (mean response of flipped near rows) / (mean response of flipped not-near rows), pooled over queries and seeds. L >= 2 for v2.5 fingerprint off and TabICLv2 on both datasets. L <= 1.5 for logreg and v2.5 shipped on both datasets.
- P3b: (mean response of flipped rows) / (mean response of the unflipped deleted rows) >= 1.5 for v2.5 fingerprint off and TabICLv2 on both datasets.
- P3c: probability-scale spread at n = 512 is monotone non-decreasing over rho = 0, 0.1, 0.2 in at least 18 of the 20 model-dataset cases.
- Spread slopes under noise are reported two-sided, with no directional prediction.

## R4. Removing the most influential rows

**Design.**

- Source: stored k = n matrices at n = 512, seeds 0-5, higgs and magic, for v2.5 shipped (`rh_v25_exact_*_rms`), v2.5 fingerprint off (`rh_v25A_exact_*_rms`), TabICLv2 (`rms_tabicl_*`) and logreg (`rh_refit_kn_*_rms`).
- Ranking: rows are ranked by mean influence over the cell's 50 ranking queries, margin scale, using the position-clean responses where stored.
- Removal: the top m rows are removed, with m in {5, 26}. As controls, m random rows are removed, with 5 random sets from rng(90_000 + seed).
- Evaluation: each model is refit with its own configuration and evaluated on the first 2000 test rows not among that cell's ranking queries. Measures are accuracy, log-loss and Brier score.
- Reported: the seed-paired difference (top minus mean random) with t5 intervals. The label atypicality of removed rows is reported using 5-fold out-of-fold HGB on the training split.
- There is no directional prediction. This is a descriptive answer to whether influential rows help or hurt held-out performance.

## Multiplicity and reporting

The P-statistics are the registered decision rules; no further testing family is defined for them. Every number goes into the revision's appendix with the run identifier. Departures from this design are labelled in the text.
