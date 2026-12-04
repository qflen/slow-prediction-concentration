# Prospective common-query fingerprint follow-up: CUDA amendment

Recorded before any CUDA model call on 2026-09-21. The study remains a prospective follow-up informed by the historical results, not independent confirmation of an unseen hypothesis. The CUDA experiment replaces the earlier CPU execution plan. The frozen CPU protocol and its receipt remain preserved.

Before the change, six n=64 seed=0 CPU pilot cells completed (HIGGS 0/A; MAGIC 0/A/D/B) and HIGGS D was interrupted. Their actual predictions, timing and interruption records remain separate. No efficacy analysis or exponent fitting of these pilot outputs was performed before this amendment. No CPU cell enters the CUDA analysis: rerun every intended cell on the matched CUDA configuration.

## Inputs and immutable paired design

Use TabPFN v2.5 default classifier checkpoint SHA256 5d7170e2d3af01f9c501bb09ec3bd12e9944f8604de18002c647873c6ec04a12, TabPFN8.2.0, one estimator, constructor random_state=0, and float32 inference. The experiment uses the existing licensed checkpoint and OpenML23512 HIGGS / OpenML1120 MAGIC cache files. Both cache hashes and all eight rebuilt train/test array hashes match the supplied historical manifests. The input NPZ files contain complete features, labels, original source-row ordinals, cleaned-row indices and MAGIC's supplied ID field; provenance identifies exact column order and target encoding. No checkpoint is included in the public supplement.

HIGGS: drop missing rows, keep first50000, stratified80/20 random_state0. MAGIC: ten predictive features, ID excluded from features, same missing-value and split rules. Use the first50 held-out rows, selected before any model evaluation, without correctness filtering. Reuse exactly those queries and labels for every arm, support size and seed in each dataset.

Grid: n=64,128,256,512; support seeds0,1,2,3,4,5; k=32 uniformly sampled deletion positions. For each dataset/n/seed, default_rng(seed) samples n training indices, consumes the unused historical240-query candidate-pool draw, then samples32 deletion positions. This preserves the historical support/deletion schedule while changing the evaluated query population. No redraw of difficult or one-class supports is permitted. All48 intended designs passed preflight.

The position-clean reordered base moves the target row to the end; its paired deletion preserves retained-row order. Save both base and deletion predictions. The mean-pair endpoint compares deletion predictions with one another and does not thereby remove every ordering effect.

## Arms

0: shipped preprocessing. A: only FINGERPRINT_FEATURE=False. D: capture the fitted CPU PreprocessingPipeline and TorchSoftClipOutliersStep once on the original full support, then reuse those fitted stages for every reordered-base and deletion call. Require exact shipped/full-base prediction agreement, repeat agreement, retained-row fingerprint equality and query-transform equality. This explicitly defines the frozen stages; it does not claim every possible classifier state is frozen. The transform-only fingerprint path can differ for duplicate collisions; any failed identity/stability check is a retained failed control, not silently repaired or relabeled stable.

B: keep fingerprints but pin n_cells_ salt at its original full-support value for every fit in the cell. Verify constant salt; do not assume constant salt guarantees retained-row fingerprint stability. D differs from historical per-reordered-base recapture, and B differs from historical salt2**20. Both controls are exploratory.

## Matched CUDA execution

One secure RunPod with four NVIDIA H10080GBHBM3 GPUs. All paired arms and all four sizes for a given dataset/support-seed cohort stay on the same physical GPU. Worker0: HIGGS seeds0–2; worker1: HIGGS seeds3–5; worker2: MAGIC seeds0–2; worker3: MAGIC seeds3–5. Each process exposes only its assigned physical GPU through CUDA_VISIBLE_DEVICES and uses logical cuda:0. Workers write separate output roots. This sharding cannot select outcomes and does not combine heterogeneous GPU models.

Runtime: Python3.12.3, torch2.9.1+cu128, CUDA12.8, NVIDIA driver580.126.09, TabPFN8.2.0, numpy2.4.4, scipy1.17.1, scikit-learn1.8.0, pandas3.0.6. Record the complete installed dependency lock, CUDA/cuDNN/hardware information, actual constructor and fitted device for every call. No CPU inference fallback. CPU preprocessing remains part of the shipped implementation. Use one native CPU thread/preprocessing job per worker. Disable TF32 and mixed-precision inference, set float32 matmul precision highest, deterministic torch algorithms, deterministic cuDNN without benchmarking, and CUBLAS_WORKSPACE_CONFIG=:4096:8 before importing torch. Reset Python, NumPy and torch CPU/CUDA RNGs to0 before each fit/predict pair.

Save probabilities as returned, both class columns in explicit[0,1] order. Calculate log-odds in float64 using log(clip(p1))-log(clip(p0)), clipping each column to[1e-12,1-1e-12], with clipping counts. Use the identical rule for every arm and size.

## Outcomes and inference

Primary per-cell statistic: for each of the50 fixed queries, mean absolute difference over all496 distinct pairs of the32 deletion predictions; then average over queries. Probability and log-odds are separate endpoints. Within each support seed, fit minus the OLS log-statistic versus log-n slope across all four sizes. No pseudocounts, omitted unfavorable cells or selected windows.

Report every seed exponent, mean and sample SE, and ordinary t5 two-sided95% intervals. Primary comparisons are seed-paired A-minus-0 exponent contrasts: two datasets by two scales, four two-sided tests againstzero, one Holm family at0.05. Report raw and adjusted p-values, signed contrasts and unadjusted intervals; intervals are not simultaneous. Full primary inference requires all96 0/A cells with valid paired designs and all six full-window exponents. Missing or invalid cells remain missing and do not produce a partly complete primary test family.

D-minus-0 and B-minus-0 contrasts, per-size log influence ratios, base/delete means, sampled pair maxima, base accuracy, log loss and Brier scores are exploratory. Quality contrasts average four sizes within seed before paired seed inference. Keep every signed result regardless of direction. The k32 maximum is sampled, not all-deletion or a global replacement supremum. Fixed-query inference does not establish population-wide query coverage, asymptotic rates or accuracy equivalence. Historical comparisons remain descriptive because query populations and execution devices differ.

## Resources, evidence and failures

The four-GPU run has a two-hour wall-time limit from pod creation, enforced by a local watchdog. This replaces the CPU protocol's12CPU-hour rule.

First time n64 at the first assigned seed on each worker, retaining all pilot results in the grid. Before examining effects, project remaining wall time from those timings using the preserved historical size timing ratios with a factor-of-two allowance. If completing all controls exceeds the remaining rental window, prioritize the complete0/A grid and explicitly report incomplete D/B attribution. Never reduce seeds, sizes or change the statistical family based on observed effects. No claim that the historical timing profile guarantees GPU scaling.

Write new CUDA output roots and refuse incompatible resumes. Save every genuine returned base/reordered/deletion probability and margin, actual queries/supports/labels/identities/deletion indices, source snapshots, configurations, hashes, warnings, logs, diagnostics, timings and failure status. Record retained-fingerprint and query-transform arrays for n256seed0 diagnostic cells. Keep every attempt; implementation failures require an explicit amendment before dependent calls. Hashes and timestamps establish local content records, not externally witnessed preregistration. All efficacy analysis occurs after the planned primary grid completes or the fixed resource rule halts it.
