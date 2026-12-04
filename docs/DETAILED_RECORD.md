# Detailed reproducibility record

This document supplements Appendix K with registration timing, numerical checks, and source exceptions. The paper states the current scientific interpretations. The complete outcome table is in [registration_outcomes.csv](registration_outcomes.csv). Run tags resolve through the two claim indices and the evidence bundle's `INDEX.json`.

## Registration timing and exclusions

For registrations anchored by preceding git commits, runner commits precede measurement and artifact timestamps agree with that order. Neither timestamps nor recorded hashes are tamper-evident. For K12, the registration was committed at 06:05 and results at 07:26, after the deciding deletion scheme probe and scheme-B reruns. The rerun decision rule is in a note whose first git visible trace precedes the reruns but follows the probe. Its rule before probe timing therefore rests on its internal record.

Full-scale variance, the 2026-08-04 controls and probability scale analyses, and the five registrations on each of 2026-08-11 and 2026-08-18 have preceding scorer commits. Earlier file only registrations cover the six-dataset TabICLv2 sweep, replication, noise diagnosis, readout, prior match, and variance pilots. Amendments changed file metadata, preventing independent verification of initial dates. Neither pilot supports a main finding. DS, RH, AP, and the synthetic only comparison use dated registration notes but have scorers committed before the measurements they score. The magic influence predictions in the main influence table have no independently established prior timing.

The 64 registrations with scored units contain 443 units: 323 hits, 104 misses, 15 unevaluable, and one restricted to its evaluable model subset. A further registration, AP3, contains descriptive analyses only. Twenty-three registrations record scores in separate results notes, including eleven RH and five AP registrations of September 2026 and the September 10 synthetic only comparison.

Four predictions were scored retrospectively from complete artifacts: K6b arm 3 on August 15, K3d prediction 4 on August 18, and K8 predictions 2 and 3 on August 23. Five proposed units were never scored and support no claim: K3d prediction 3, replication prediction 3, prior match pilot P3 and P4, and controls A3. The K12 deciding probe is the loose file `tabpfn_delscheme_probe.json`, without a run directory. Appendix E distinguishes registered and full fit windows.

## Corrections to interpretation

The current manuscript retains the following corrections. Historical registration wording and scores remain unchanged.

1. Weak label flip response and chance accuracy prevent separating learned and architectural contributions by comparing trained and randomized checkpoints. The same limitation prevents attributing TabFM's influence decay to its column stages.
2. The aggregation bound requires a representation change remainder. Omitting it does not justify classifying a model's aggregation structure from its influence exponent. The proposition now states the strict weight condition needed for its denominators and includes a proof.
3. The earlier total sensitivity growth estimate `n^0.66`, inferred from an influence fit, is replaced by measured endpoint ratios in Appendix J.
4. The earlier provenance count “30 of 40” conflated working tree hash matches with source recoverability. The corrected count is 406 of 419 directories, with the exceptions below.
5. Nagler's Figure 1 has a linear axis reaching approximately 4,000, not 10,000.
6. The finite pool calculation at kappa = 1 is a sample mean sensitivity reference. Neither the earlier unrestricted interpretation nor the subsequent universal ceiling interpretation establishes the correction for these nonlinear, sometimes order sensitive predictors on the realized pools. The registered prediction keeps its original score.
7. Spread is affected by preprocessing even though it uses no deletions. The fingerprint effect is assessed only over the ranges actually compared, rather than excluded by construction.
8. Mitra's apparent mean influence slope of +0.58 under the stochastic inference stack is excluded as an inference noise artifact.
9. The lead figure's accuracy intervals now use a t interval across eight support level accuracies, conditional on the 2,000 fixed queries. The former Wilson interval on their average was inappropriate. Accuracy means and the appendix's original t intervals are unchanged.

## Numerical environments

The Linux measurements used NVIDIA A100 80 GB accelerators, driver 550.127.05, fp32, TF32 disabled, and deterministic algorithms unless another precision is specified. The environment manifests record the package versions. The first measurement group used two instances on one host. The second used five instances. Repeated checks split the second group into P1 and P2. Three instances reproduce the first group's values exactly. Two give 0.09940882 instead of 0.09908924, a relative difference of `3.2e-3` (`z=0.073`). Their order floors differ by `8.3e-2` relative. Three instances repeated both reference cells twice. Two ran one reference cell once. Repeats within each environment are identical. Three hosts sharing driver 550.127.05 fall on both sides of this split.

P1 produced TabICLv2 vendor default spread, disjoint, and deletion measurements (V1, V2, V5, V10a, V10b); TabFM vendor default deletion (V10c, V10d); Mitra accuracy comparisons (V7, V8); AP2 v2.5, TabICLv2, and Mitra; and AP5. P2 produced TabFM vendor default spread and disjoint measurements (V3, V4, V6), seeded Mitra-stack spread (V9), AP2 v3 and TabFM, and both L4 copies. ARM64 macOS produced AP2 refits, the L3 completion, and AP3 descriptive analyses. P2 spread to floor ratios are at least 129, 76, 66, and 5.3 for V3, V4, V6, and V9, respectively. All exceed three.

Each fitted series uses one environment. Paired or derived statistics also use one environment except the checkpoint versus refit spread differences and specified AP1 vendor default comparisons. Their reference cell differences of `8.5e-4` to `3.2e-3` relative correspond to slope changes near 0.001, against paired interval widths of 0.05–0.08.

The second measurement group reused two v2.5 higgs reference cells: A at 1,024 rows with 48 draws, and disjoint B at 8,192 with 48 draws. The first Linux comparison differs from macOS by `z=0.019` and `0.005` on these cells (`8.5e-4` and `3.2e-4` relative), and by `1.8e-6` with fingerprints off. Cell A fails the registered `z<=0.01` threshold. Both order floor comparisons fail (`z=2.2` and `0.19`). Measurements were retained under the registered exception requiring a stop, disclosure, and an explicit decision, because these differences were much smaller than the reported intervals.

TabICLv2 reproduces within `1e-6` below 1,024 and `2.5e-3`–`2.9e-3` on three of four cells from 1,024 to 8,192, with slope changes below 0.0004. TabFM reproduces within `2e-5`; Mitra's deterministic harness within `3e-5` across CPUs.

## Fingerprint dependent numerical differences

The fingerprint-off v3-magic rerun reproduces its two registered influence exponents at `z=0.0006` and `0.0005`. Shipped preprocessing gives `z=0.073` and `0.006`, missing E10a's 0.01 threshold on the first. Its cells change by up to 0.25 relative. Identical raw arrays produce different fingerprints for 21 of 256 rows (8.2%) in one stored support.

Among the two registered influence statistics, the largest exponent shift is 0.29 SE. V2.5's higgs sampled maximum changes from 0.381 (SE 0.112) to 0.331 (0.128), with cell changes up to 0.40 relative (magic: 0.078). V3-magic's sampled pair maximum shifts from 0.354 (0.065) to 0.348 (0.048). Although the point changes only by 0.006 (0.073 pooled SE), the smaller SE changes its full window classification. The paper retains the original estimate.

V3-magic's post hoc base to deletion maximum changes by 0.70 SE, from 0.349 (0.054) to 0.296 (0.052), changing its full window classification from `t=-2.8` to `-3.9`. Its mean influence changes by 0.28 SE, from 0.279 (0.058) to 0.256 (0.054).

## Source and log completeness

Of 419 run directories, 406 record a git revision with tracked, unmodified producing source. Ten early diagnostic directories lack recoverable run time source, including transfer depth, depth truncation, and full scope TabFM measurements. Their results and logs survive, but the original manifest schema does not flag the source gap. No main influence table row depends on them. The full scope TabFM control comparison does.

The remaining three exceptions are an imported pilot with an import manifest, a September 1 diagnostic using a disclosed copy of a tracked script, and the September 6 AP3 addendum whose untracked source entered git unchanged in the next commit. Fifteen diagnostic directories lack individual execution logs: four weight mixture label flip diagnostics, four order probes, TabICLv2 and TabFM control validity diagnostics, three transfer depth series, the full scope label flip measurement, and the fingerprint diagnosis. Their summaries can be recomputed from stored metrics.

The shuffled TabICLv2 trunk and full copies and the Mitra copy predate `make_shuffled_checkpoints.py`, but reconstruct exactly at its default seed: all 391, 391, and 392 tensors match, respectively. Mitra's checkpoint file is byte-identical. The TabICLv2 files differ only in serialization. Original hashes are retained in the bundle. Checkpoint access and the unresolved v1 weights licence are documented in [MEASUREMENT.md](MEASUREMENT.md).
