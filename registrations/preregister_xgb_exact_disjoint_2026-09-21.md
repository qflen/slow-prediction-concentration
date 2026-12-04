# Registration: XGBoost exact-tree on disjoint HIGGS supports

Filed UTC: 2026-09-20T23:20:05.600209+00:00. No new experiment cells have run at filing.
This is a separate robustness configuration, not a replacement or relabeling
of the historical histogram XGBoost arm. Row-order stability is a hypothesis
checked by the registered floor measurement, not assumed as an outcome.

## Fixed estimator and execution

XGBoost 3.2.0, local laptop CPU, with exactly:

```python
XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1,
              random_state=0, verbosity=0, n_jobs=1, tree_method="exact")
```

No GPU, tuning, added sizes, or tree-method changes. The old `--classical xgb`
constructor remains unchanged. The new explicit arm is `--classical xgb-exact`.
Record complete package versions, CPU/OS/Python, source hashes, registration
hash, UTC start/end times, command arguments, and raw predictions. Paths in
anonymous evidence must be relative. Any later deviation is labeled explicitly.

## Data and fixed draws

Use the existing `data/higgs_full` cache, verified before measurement against
its manifest: extra-pool SHA-256
`6aa2091bd2b4066abc8c2899ec3aa2a568136f5f9bb151c5a7947b66bd550614`;
UCI ZIP SHA-256
`eca8d41530af41bef24854c4eb0e3e315d41b2c837aaff67d1fde908a29dee0f`.
The frozen OpenML 23512 split supplies 40,000 original training rows and 10,000
held-out rows; append the existing 3,400,379 extra rows, excluding all OpenML
row keys, for exactly 3,440,379 support-pool rows. Preserve feature order and
all held-out queries. Use first 50 held-out rows for spread and first 2,000
for accuracy, with labels and array hashes stored for verification.

At each size, use `scripts.exp._draws.draw_disjoint_supports`: draw r uses
`default_rng(10000+r)` to choose n rows without replacement from rows unused
by previous draws at that size; one single-class redraw using the same RNG.
The grid and draw schedule are fixed:

| n | R |
|---:|---:|
| 1024 | 48 |
| 2048 | 48 |
| 4096 | 48 |
| 8192 | 48 |
| 16384 | 24 |
| 32768 | 16 |

Assert exact index-array equality against the historical `ap-xgb-dh-higgs`
and `dh-v25-higgs` records at every size BEFORE fitting. Assert prefix equality
against each checkpoint used for paired comparisons, and the historical
`ap-acc-dh-xgb` first-eight supports. Halt on any mismatch; do not substitute
or redraw different supports. Retain all support indices and probability
matrices. Eight floor permutations of draw 0 at every size use
`default_rng(77000+j).permutation(n)`, j=0,...,7; retain all floor matrices.

## Statistics fixed before measurement

V = mean across the 50 fixed queries of sample SD (ddof=1) across R supports
of predicted class-1 probabilities. F is the same mean sample SD across the
eight permutations of draw 0. Inclusion is V >= 3F. Report every cell, its
floor, ratio, and inclusion status; F=0 means an infinite mathematical ratio
(the legacy finite sentinel V/max(F,1e-12) may also be stored, clearly labeled).
Never revise this threshold in response to outcomes.

Fit OLS log(V) on log(n), with an intercept, on 1024--8192,
1024--16384, and 1024--32768 when the entire requested window is floor-eligible.
If any cell fails, do not present a slope as spanning that cell. Retain the
failure as a hollow point and explicitly state the valid retained window.
Use 10,000 support-bootstrap resamples, `default_rng(0)`, percentile 95%
intervals, exactly the existing `dh_score.score_window` convention: one shared
draw-index resample across sizes only if all retained R are equal; if any R
differs, sample each size independently with its own R. Redraw zero-spread
replicates. Queries stay fixed; intervals are support-only, not simultaneous.

Paired checkpoint-minus-exact-tree slope comparisons use the historical AP6
convention. For each of Mitra, TabICLv2, TabPFN v2.5, v3, v1, and TabFM, use
shared floor-eligible sizes on 1024--16384 (Mitra through 8192), plus descriptive
1024--32768 comparisons where that checkpoint has the complete grid. Never
claim a longer full-window comparison if either arm has an excluded cell.
At each size use first min(R_exact,R_checkpoint) draws, asserting index equality;
resample the SAME indices for both models within each cell, independently
across cells, B=10,000 and seed=0. Difference is checkpoint minus exact-tree;
positive means flatter. Report point and percentile interval with hardware
provenance; no asymptotic or simultaneous-coverage claim.

For each eligible exact-tree window, report leave-one-context-size-out OLS
slopes and support-only intervals with the same unequal-R convention and
floor exclusions; flag fewer than three retained sizes as inconclusive.
This is finite-range sensitivity, not an asymptotic-rate test.

Accuracy at all six sizes uses first eight corresponding supports and first
2,000 fixed held-out queries. Store class-1 probabilities and labels; compute
prediction as p>0.5 (the existing convention), each support's accuracy, mean,
sample SD, and 95% t interval (7 df). Retain existing log-loss/Brier descriptives
if produced by the shared runner. No checkpoint-versus-XGBoost accuracy
significance test is registered or will be claimed.

## Outcome-independent reporting and limits

Retain and report every cell, including failed/excluded cells and errors. If
all exact-tree cells clear the floor, add the precisely labeled configuration
to the main comparison if legible and report the longer-window slopes,
intervals, paired slopes, sensitivity, and every accuracy. Keep histogram
XGBoost in the appendix including its hollow 16384 and 32768 points. If a
larger exact-tree cell fails, show it excluded, omit a slope across it, and
state that both configurations encounter a numerical/order floor. No negative
result is removed. No exhaustive all-deletion XGBoost experiment is authorized
by this registration; the influence-table dashes remain unmeasured quantities.
No finite-range slope establishes an asymptotic rate. Preserve historical
results, registrations, and logs byte-for-byte. Any additional analysis,
parameter changes, or sizes must be labeled exploratory before execution.
