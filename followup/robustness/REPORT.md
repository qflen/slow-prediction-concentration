# Results and scope

All six 2,000-query point slopes reproduce from the stored predictions. The
principal four checkpoint models remain
well above -0.5 in the finite range spread slope, while logistic regression
is near -0.5. Both bootstrap conventions preserve this contrast. Exact tree
XGBoost lies between the principal checkpoints and logistic regression.
These are post hoc sensitivities, not prospective confirmations, calibrated
hypothesis tests, or asymptotic results.

The table gives the point slope and joint query and support 95% percentile
interval with independent support resampling at every size. All fits use
1,024, 2,048, 4,096, 8,192, and 16,384. All intervals use 10,000 replicates.

| Model | Main 50-query slope [interval] | Accuracy run 2,000-query slope [interval] |
|---|---|---|
| TabPFN v2.5 | -0.082 [-0.127, -0.049] | -0.109 [-0.163, -0.055] |
| TabPFN v3 | -0.141 [-0.178, -0.105] | -0.158 [-0.214, -0.104] |
| TabICLv2 | -0.100 [-0.140, -0.063] | -0.139 [-0.193, -0.083] |
| TabFM | -0.122 [-0.163, -0.084] | -0.137 [-0.192, -0.079] |
| logistic regression | -0.506 [-0.534, -0.478] | -0.509 [-0.580, -0.444] |
| exact tree XGBoost | -0.369 [-0.406, -0.342] | -0.366 [-0.417, -0.317] |

Exact 2,000-query slopes in the same order are -0.10882302227523943,
-0.1584845758136859, -0.13907168237427714, -0.13657356988141844,
-0.5093374695388709, and -0.36595158212354284.

## Counts and measured quantity

The statistic is the mean over queries of their sample SD across supports
(`ddof=1`), followed by an OLS fit of log spread on log context size. It is
probability spread, not variation in accuracy. For the 50-query instrument,
v2.5 and exact XGBoost have support counts 48,48,48,48,24; v3, TabICLv2,
and TabFM each have 24 at all five sizes; logistic regression has 48.
All 2,000-query matrices have eight supports at every size. More queries do
not compensate for fewer independent support measurements.

All stored support indices have the right sizes and no repeated row within
each context size. The first eight accuracy run supports equal the main
spread supports exactly for every model and size (30 checks). Main support
arrays also equal logistic regression's arrays for every compared draw and
size (30 checks). The main cells all pass their originally recorded
spread/order-floor criterion. No 2,000-query order floor experiment was
available or inferred from the 50-query measurements.

## Bootstrap design

The historical scorer pairs a support index resample across sizes when R is
equal and otherwise resamples independently at every size. Its rationale was
the repeated `10000+r` RNG seed structure. We reproduced this convention
without altering historical results, then added the same independent size
rule for all six arms. The existing support only intervals reproduce within
floating-point rounding. The new joint sensitivities add a shared query
resample. CSVs include both support only and joint intervals under both main
instrument conventions.

Equal R is not a scientific reason for changing the covariance assumption.
Disjointness is verified **within** each size. It does not imply independence
**between** sizes or independent observations drawn with replacement. In the
48-draw logistic reference, same index support overlaps at adjacent sizes
average 1.77, 2.73, 10.29, and 38.73 rows: only 0.17%, 0.13%, 0.25%, and
0.47% of the smaller supports. None of the 192 adjacent support pairs is
nested. Across all draws, the neighboring size pools also share rows. Reusing
seeds can induce additional dependence not captured by row overlap. Thus,
independent size resampling is a consistent **sensitivity convention**, not
proof of independence or a demonstrated design exact bootstrap. Empirical
coverage has not been calibrated for this finite pool design.

Query pairing follows the supplied runners: `k10b_tabpfn.py`,
`variance_vs_n.py`, `disjoint_accuracy.py`, and `xgb_exact_run.py` take the
first Q reset-index held-out rows without correctness filtering. Registrations
and logs agree. The same query bootstrap index vector is used at every size.
Historical matrices lack per-run query feature identity hashes, so this is
confirmation of the recorded design, not a fresh verification of physical
query identities from raw features. Exact-XGBoost's supplied `queries.json`
adds its recorded query metadata. Resampling these rows further assumes the
observed queries are exchangeable. No claim of representativeness for future
deployments follows.

All bootstrap runs use NumPy `default_rng`, support seed 0 and an independent
query stream with seed 1001. Frequency weighted central moments compute the
same sample SD as explicitly copying rows, with tests against direct
resampling. Batches of 128 bound working memory without reducing the 2,000
query count. This made 10,000 accepted replicates feasible for every analysis.
Zero-spread replicates are redrawn and counted. Percentile endpoints still
have Monte Carlo error. There is no simultaneous coverage claim. The recorded
fraction of slopes below -0.5 is a bootstrap diagnostic, not a p-value.

## What the larger query matrix does and does not isolate

The stored 2,000-query runs use the first eight supports of the main grid, but
some predictions on the same initial 50 query positions differ. The maximum
absolute discrepancies are 0.030856 for v2.5, 0.003764 for TabICLv2,
0.00001175 for v3, and 0.00000334 for TabFM. Logistic regression agrees to
floating-point precision and exact XGBoost agrees exactly. The recorded v2.5
executions differ in platform (MPS/CUDA). Query batch and execution details
can differ elsewhere. This analysis does not isolate the cause of these
small prediction changes and does not call this a pure query-count effect.

`query_support_decomposition.csv` shows the relevant comparisons. In
particular, TabICLv2 changes from -0.100474 with all main supports to
-0.145102 with their first eight, then -0.145239 using the accuracy run's
first 50 queries, and -0.139072 using all 2,000 queries. The shift from
-0.100 to -0.139 therefore should not be attributed solely to query selection.
For v2.5 those four slopes are -0.082065, -0.087498, -0.085381, -0.108823.

No original evidence or expected output was edited. Input SHA-256 hashes,
full counts, raw matrix paths, bootstrap methods and arrays, source provenance,
and independently computed outputs accompany this report. Five numerical
and design tests passed. The scientific conclusion is finite range robustness
of the measured spread contrast. Faster concentration alone does not imply
higher predictive quality.
