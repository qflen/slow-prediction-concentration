# Registered completion of classical all-deletion influence cells

Protocol fixed on 21 September 2026 before new model measurements. A separate
receipt records the SHA-256 and local UTC filing time. The local clock is not an
independent timestamp authority. This is a registered descriptive completion,
not a retrospective addition to the historical prediction-outcome ledger.

This protocol completes the previously unmeasured all-deletion XGBoost and MLP
cells. It supersedes the earlier exclusion of exhaustive XGBoost deletion work;
the preceding exact-tree spread experiment remains separate and unchanged.

## Models and execution

Use the historical `influence_decay_refit.build(name, seed)` constructors:

- XGBoost 3.2.0: `XGBClassifier(n_estimators=100, max_depth=4,
  learning_rate=0.1, random_state=seed, verbosity=0, n_jobs=1)`.
  Retain the default CPU histogram method. Do not switch this arm to exact-tree.
- scikit-learn 1.8.0: `make_pipeline(StandardScaler(),
  MLPClassifier(hidden_layer_sizes=(64,), max_iter=600, random_state=seed))`.
  All remaining defaults are retained and recorded through `get_params`.
- Python 3.12, NumPy 2.4.4, SciPy 1.17.1, pandas 3.0.2; CPU execution.
  Independent cells may run in up to four processes, with native thread pools
  limited to one per process. Record the execution platform. No GPU
  implementation or hyperparameter tuning is permitted.

## Fixed data and cells

Use the existing cached OpenML datasets through the unchanged historical
loaders: HIGGS 23512, first 50,000 rows after filtering, and MAGIC 1120.
Retain the stratified 80/20 train/test split with random_state=0 and the existing
label encoding and feature types. This is the small-context influence protocol,
not the 3,440,379-row disjoint pool used by the separate spread experiment.
Hash cache files, exact split arrays, feature names and label encoding.

For each of two models and two datasets, measure n = 64, 128, 256, 512 and
seeds 0, 1, 2, 3, 4, 5: 96 cells and 23,040 deletion refits plus 96 base fits.
No sizes or seeds will be selected after inspecting results.

Reproduce the historical cell construction exactly:

1. `rng = np.random.default_rng(seed)`; sample n distinct training indices.
2. Sample `min(4*50+40, len(X_test))` test indices using the same RNG.
3. Fit the full support with the model seed equal to the support seed. Select
   the first 50 correctly classified queries from this pool, exactly as in
   the original runner; retain fewer if fewer are correctly classified.
4. Record the historical sampled-deletion indices from `rng.choice(n,32,
   replace=False)`. For the new exhaustive run, delete every index 0..n-1
   once, preserving the order of the other rows. Refit from scratch with the
   same model seed for every deletion.
5. Save full base/deletion probabilities and log-odds margins, actual support,
   candidate-query and selected-query indices, deletion indices, labels,
   all constructor parameters, run-time source hashes, warnings and timings.

Margins use the historical clipping convention: independently clip both class
probabilities to [1e-12,1], then log(p1)-log(p0). Record the original probability
dtype so recomputation can reproduce float32 logarithms when applicable.
Single-class supports, no correctly classified queries, fit exceptions or
nonfinite output are failures to report; do not replace the seed or silently
drop a cell. MLP convergence warnings are recorded; max_iter stays at 600.

## Statistics and verification

For each query, calculate the maximum absolute difference between predictions
from two deletions; average these query-wise maxima. For scalar predictions
this equals the mean over queries of `max(deletions)-min(deletions)`. It is the
exact maximum over observed deletion pairs, not over possible replacements.
Also retain mean absolute pair differences and all historical pair statistics,
on both margin and probability scales, for descriptive comparison.

Before using new cells to fill the manuscript, derive the k=32 statistics from
the saved full matrices using the historical sampled-deletion indices and
compare against the stored K13 refit records. Report maximum absolute/relative
differences and all corresponding fitted exponents. An exponent that does not
round to the existing three-decimal mean and SE requires an explicit platform/
reproduction discrepancy disclosure; never silently overwrite a historical
number. Support and candidate-query indices must match a separate reconstruction
using the unchanged runner. The historical records do not store those indices,
so state that distinction accurately rather than claiming direct index checks.

For every model/dataset and each of the four statistics (pair mean/maximum,
margin/probability), fit OLS log(statistic) versus log(n) separately for each of
six seeds over all four sizes. Define alpha as the negative slope. Report the
mean alpha and sample SD/sqrt(6); give a 95% t interval with 5 degrees of freedom.
Compute t=(mean alpha-0.5)/SE from unrounded values. Zero or nonfinite statistics
make the relevant fit unavailable and must be disclosed; do not add an epsilon
or change the window. Do not infer an asymptotic rate from these finite windows.

The four margin-scale all-deletion maximum comparisons (two models by two
datasets) form the primary family. Report two-sided Student-t p-values (df=5)
and Holm-adjusted p-values across exactly these four tests, at alpha=0.05.
This new family is distinct from the historical mapped family; preserve all
historical corrections and do not give new tests its `h` superscript. Existing
table boldface still denotes |t|>=3, a separate descriptive convention. Other
new statistics are descriptive, with no new multiplicity-adjusted claim.

Independently recompute every published statistic from saved prediction matrices,
including a direct pair enumeration cross-check on representative cells. Test
the efficient scalar maximum/mean formulas against explicit enumeration, the
historical deletion-subset reconstruction, six-seed fits and the Holm procedure.
Do not invoke any new spread or accuracy significance test.

## Outcome-independent reporting

Retain every cell, warning, failed fit and sampled-control discrepancy. Fill
the four previously unmeasured table entries only with the resulting matched
all-deletion measurements, with an explicit new-run reference and configuration
note. Preserve existing numerical results, registrations, logs, equations,
citations, negative findings, and the separate exact-tree spread/accuracy
results. Add raw evidence through a new additive index file without modifying
any of the 1,853 preceding evidence files.
