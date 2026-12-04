# Independent scientific validation

This additional audit recalculates selected central results from archived
predictions. It supplements the package's documented evidence verifiers and
reproduction workflow. It does not replace their manifest, protocol, runtime,
registration, source, or configuration checks. It performs no model inference,
dataset download, or network access.

After extracting the historical evidence and installing `requirements-analysis.txt`,
run from `tabular_influence_audit`:

```sh
.venv-analysis/bin/python followup/independent_validation/independent_scientific_audit.py
```

The defaults locate the enclosing supplementary package and write a new report to
`reproduced/independent_validation/independent-scientific-audit.json`. Existing reports
are not overwritten. To select different paths:

```sh
.venv-analysis/bin/python followup/independent_validation/independent_scientific_audit.py \
  --root .. --out reproduced-independent/independent-scientific-audit.json
```

The included `independent-scientific-audit.json` records the actual Python,
NumPy, SciPy, script hash, and package relative input hashes from its execution.
Numerical comparisons use relative tolerance `2e-10` and absolute tolerance
`2e-12`. References are read only after the corresponding estimates have been
computed. The audit imports no production analysis functions.

The audit checks:

- All 192 CUDA cells; matching supports, unfiltered fixed queries, and sampled
  deletion positions across arms; all 12,672 unique call archives and their
  ledger hashes; and the inventory of cell and design arrays.
- All 1,152 cell statistics and 288 per-seed exponents. Mean pair influence is
  calculated by explicitly enumerating all 496 pairs of 32 sampled deletions.
  Fitted exponents use a least-squares design matrix with an intercept. Seed
  intervals use SciPy's one-sample t procedure, with a separate implementation
  of the four-test Holm adjustment.
- Primary and exploratory exponent contrasts, per-cell prediction quality,
  and quality contrasts after averaging the four sizes within each seed.
- Stored preprocessing traces at `n=256`, seed 0: fingerprint absence under A,
  retained/query fingerprint equality, and retained CPU transformation equality.
- All 24 principal spread table slopes from archived probability matrices.
  All 36 spread sensitivity interval rows are checked with 10,000 bootstrap
  replicates per configuration. This implementation explicitly resamples rows
  and computes sample standard deviations, independently of the production
  frequency weighted moment calculation. Joint resampling uses one query
  resample shared across sizes.

The common query inference conditions on the same 50 queries per dataset and
uses six support seeds. Its ordinary t intervals are not simultaneous, and its
four primary contrasts alone receive the Holm correction. The spread percentile
intervals are sensitivity analyses, without a proven population-coverage or
simultaneous coverage guarantee. The TabICLv2 RMS matrices are supplied and
checked separately; this common-query audit does not analyze them. Other
historical foundation model matrices are outside the submission ZIP.
No result establishes asymptotic decay, accuracy equivalence, or improved
predictive performance from a faster influence exponent.
