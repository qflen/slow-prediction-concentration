# Interpretation of the prospective common-query follow-up

The complete CUDA grid contains 192 cells: two datasets, four sizes
(64, 128, 256, 512), six support seeds and four arms. The 96 primary shipped
(0)/fingerprint-off (A) cells use identical archived support arrays, labels,
deletion positions and 50 unfiltered held-out queries. All raw predictions,
including both probability columns, are retained. The full grid passed the
analysis integrity gates; no CPU pilot cell was used. Every per-seed exponent
and signed contrast is in the CSVs.

Turning off only the fingerprint feature increases the mean-pair decay
exponent over this finite window, on both datasets and both scales. The
ordinary paired t5 intervals below are unadjusted; only the four p values
receive the specified Holm correction.

| Dataset / scale | Shipped exponent (SE) | Off exponent (SE) | Off-minus-shipped [95% interval] | Holm p |
|---|---:|---:|---:|---:|
| HIGGS / probability | 0.382594 (0.095948) | 0.610884 (0.110368) | 0.228290 [0.152152, 0.304428] | 0.00105139 |
| HIGGS / margin | 0.368804 (0.124282) | 0.607871 (0.141286) | 0.239067 [0.161186, 0.316948] | 0.00105139 |
| MAGIC / probability | 0.574014 (0.023201) | 1.127754 (0.051140) | 0.553740 [0.412367, 0.695114] | 0.000617827 |
| MAGIC / margin | 0.272414 (0.048922) | 0.822225 (0.045998) | 0.549811 [0.411434, 0.688189] | 0.000617827 |

This experiment resolves the selected-query mismatch for its own prospective
comparison. It does not retroactively make historical shipped/off summaries
common-query results. The study was informed by those historical outcomes,
and is not independent confirmation of a previously unseen hypothesis.
Historical exponents remain descriptive comparisons because their selected
queries and execution environments differ.

The exploratory frozen-preprocessing arm D has margin exponents 0.635106
(HIGGS) and 0.805289 (MAGIC). D freezes the CPU PreprocessingPipeline and
TorchSoftClipOutliersStep fitted once on the original full support; it does
not freeze every possible classifier state or isolate fingerprints alone.
The exploratory fixed-base-salt arm B has margin exponents 0.429435 and
0.244992. Its changes from shipped are unresolved: +0.060631
[-0.049487, 0.170748] and -0.027421 [-0.094822, 0.039979], respectively.
These are unadjusted exploratory intervals, not evidence of equivalence.

Direct checks of the retained diagnostic arrays at n=256, seed=0 found that
every retained-row fingerprint changed after each of the 32 sampled
deletions in both the shipped and fixed-base-salt arms, on both datasets.
D preserved every retained fingerprint and the query CPU transform exactly;
A has no fingerprint feature. Thus fixing the salt alone did not stabilize
the feature in these diagnostic cells. This observation does not prove a
universal property for all contexts or duplicates. The new D/B constructions
differ from their historical controls and are labeled accordingly.

Exploratory fingerprint-off minus shipped base accuracy, averaged over the
four sizes within each seed, is -0.006667 [-0.025634, 0.012301] on HIGGS and
+0.002500 [-0.011870, 0.016870] on MAGIC. Log-loss changes are +0.002005
[-0.005108, 0.009117] and +0.005120 [-0.000663, 0.010904], respectively.
The MAGIC log-loss point estimate worsens. The intervals do not establish
accuracy or loss equivalence. D and B full-support base predictions equal
shipped exactly by construction; their zero-variance quality differences do
not admit an ordinary t statistic, and no artificial significance is reported.

All results concern 50 fixed queries per dataset, six support seeds, this
checkpoint, and this execution configuration. Exponents are finite-range
fits, not asymptotic guarantees. The primary mean-pair statistic averages
all 496 pairs of 32 sampled deletion predictions; the secondary maximum is
still a sampled maximum, not an all-deletion maximum or replacement
supremum. Faster influence decay does not by itself make a better predictor.

The frozen protocol, receipt, and execution source are preserved.
Validation-only GPU runtime and cohort gates did not change statistical
endpoints or formulas. Physical GPU assignment is documented by the frozen
shard plan and launcher, supported by one visible GPU and logical cuda:0 in
every call; per-call physical UUID telemetry was not recorded. All 12,672
per-call archives independently match the assembled prediction matrices and
their hashes.
