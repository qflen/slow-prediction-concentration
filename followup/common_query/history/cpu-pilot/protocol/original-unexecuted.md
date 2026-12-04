# Prospective common-query fingerprint follow-up (not executed)

Recorded 2026-09-21, before any new model call in this revision. This prospective follow-up is informed by the historical results and their query-selection problem. It is not independent confirmation of a previously unseen hypothesis. The local timestamp and SHA-256 document content, not tamper-evident preregistration. No model measurement was executed under this protocol.

## Inputs and scope

TabPFN v2.5 default classifier, checkpoint SHA-256 `5d7170e2d3af01f9c501bb09ec3bd12e9944f8604de18002c647873c6ec04a12`; CPU, fp32, one estimator, deterministic calls, recorded package version and constructor. Prefer historical package 8.2.0; any required version change is an explicit amendment before model calls and precludes claiming exact historical replication.

HIGGS OpenML 23512 and MAGIC OpenML 1120, as loaded by the supplied `ticp/data/loaders.py`: missing rows dropped, label encoding and ordered numeric columns retained, stratified 80/20 split with random_state=0. Required historical cache files are `org/openml/www/datasets/23512/dataset_23512.pq` (SHA-256 `945dcec513d93f9a51d4382cb151a09072c29c6367f7c9a68e751cf00400b7b0`) and `org/openml/www/datasets/1120/dataset_1120.pq` (`2f697b3e6b4ebd90db3c3f242da1cc434918686999e8e5a705138ecbd68ba5a7`). Alternatively, full split-array snapshots may be matched against the bundled classical data manifests. Cache roots and a licensed checkpoint location have not been supplied.

Freeze the first 50 held-out rows before evaluating any model; do not filter on correctness. Save original row identities and split-relative indices, labels, features, feature names, row order, dtypes, hashes, and full split hashes. Use precisely the same 50 queries for every arm, size, and seed within a dataset. These fixed finite queries define the inference target; do not claim population-wide query coverage.

Use n = 64,128,256,512 and seeds = 0,1,2,3,4,5. For each (dataset,n,seed), construct support indices by the historical RNG algorithm and archive the actual arrays before evaluation. Draw k=32 deletion indices uniformly without replacement and reuse identical supports, labels, retained-row ordering and deletion indices across arms. Run all arms on the same host, precision, thread counts, seeds and estimator settings.

## Arms and checks

0: shipped preprocessing. A: only FINGERPRINT_FEATURE=False. D: fit all preprocessing once on the full support and reuse it for each deletion, including the original retained-row fingerprint values and transformed query array; verify identity of the frozen and unfrozen full-support prediction. B: fix only the fingerprint salt to its base-support value while refitting the other preprocessing. Arm implementations must be checked against the actual installed package, with source snapshots and tests; changing a class name without verifying data flow is insufficient.

For the primary 0/A arms, record base and every deletion probability prediction, both class probabilities where available, and margins computed with a single documented clipping rule (1e-12 for log safety, with clipped-value counts). Record actual precision and predict_proba output dtype. Base-query accuracy and log loss use all 50 common queries. Check exact repeat consistency and retained-row fingerprint equality at n=256 seed=0 on each dataset. For D, retained-row fingerprint equality must be exact; for A, report absence of the feature. For B, distinguish constant salt from retained-row stability. Check base prediction identity for D and report failures rather than silently proceeding.

Do not add a support-independent hash arm in this revision. A content-only hash changes the duplicate-occurrence semantics; persistent external row IDs introduce another assumption, and deletion-dependent duplicate ordinals can break stability. Evaluating those changes and their feature distribution cleanly requires a separate design and has lower priority than the common-query contrast.

## Outcomes and inference

The primary statistic is query-mean pair influence: for each query, average absolute differences across all distinct pairs of the 32 deleted-support predictions, then average over the 50 queries. This is unbiased for the pair mean over all deletions at a fixed support; the slope estimate is not thereby unbiased. Analyze probability and log-odds separately. Fit minus the OLS log-statistic versus log-n slope within each seed over all four sizes.

Report all six per-seed exponents, the mean, sample SE, and two-sided t5 95% intervals. The primary intervention contrasts are A minus 0 per seed, separately for two datasets and two scales. These four two-sided tests against zero form one Holm family at 0.05. Report unadjusted and adjusted p values, signed paired contrasts, and unadjusted t intervals (not simultaneous intervals). No direction is presupposed. D minus 0 and B minus 0, per-size log influence ratios, base accuracy and log-loss contrasts are exploratory, with estimates and clearly labelled unadjusted uncertainty. Compare accuracy by seed after averaging the four sizes; queries remain fixed. No equivalence claim.

The k=32 pair maximum is secondary and explicitly sampled. No all-deletion maximum is claimed unless a separately documented extension evaluates all n deletions; such an extension must retain the primary analysis and report its full computational cost. Neither maximum is a global replacement supremum. A comparison with historical exponents is descriptive because query selection and potentially device settings differ.

## Resource rule, provenance and failures

Before full-grid execution, time one n=64 seed=0 cell on both datasets, retaining it in the final data. Project CPU cost from measured timings. If projected full four-arm cost exceeds 12 CPU-hours, complete the primary 0/A arms first and limit D/B to diagnostic cells, explicitly describing the reduced attribution scope. If even 0/A exceeds this bound, stop and report the timed cells as a limited feasibility result, without claiming the six-seed primary test. Do not choose seeds, sizes, datasets or windows by observed effect. Any revised resource limit must be recorded before dependent outcomes are examined.

Write a new directory; refuse overwrite. Save the frozen protocol and its hash before measurement, source snapshots, environment, constructor JSON, data/support/query/deletion indices and arrays, raw predictions, logs, warnings, timing, result status, hashes and a file inventory. A source/configuration change creates an amended protocol before subsequent calls. Preserve all partial cells and failures. Missing results remain missing; never fill from historical summaries. Report the result regardless of sign or significance.

## Current status

Not executed because model weights and HIGGS/MAGIC feature arrays were
unavailable. The classical NPZ files contain predictions, labels, and indices,
not feature arrays. This historical stage produced no common-query model
estimates; the later CUDA study is documented separately.
