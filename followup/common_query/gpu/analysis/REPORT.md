# Common-query follow-up analysis

complete_requested_gpu_grid

This analysis reads archived predictions only. It fits the fixed four-size window
without pseudocounts or selected omissions. All signed seed contrasts are retained.

Validated cells: 192; required primary cells: 96.
Requested fresh GPU cells: 192; missing requested GPU cells: 0.
Missing primary cells: 0.
Integrity issues: 0.

## Primary A-minus-0 mean-pair exponent contrasts

| Dataset | Scale | Seeds | Mean | SE | t5 95% interval | Raw p | Holm p |
|---|---|---:|---:|---:|---|---:|---:|
| higgs | probability | 6 | 0.22829 | 0.0296191 | [0.152152, 0.304428] | 0.000586714 | 0.00105139 |
| higgs | margin | 6 | 0.239067 | 0.030297 | [0.161186, 0.316948] | 0.000525693 | 0.00105139 |
| magic | probability | 6 | 0.55374 | 0.0549968 | [0.412367, 0.695114] | 0.000165432 | 0.000617827 |
| magic | margin | 6 | 0.549811 | 0.0538313 | [0.411434, 0.688189] | 0.000154457 | 0.000617827 |

Intervals are unadjusted, not simultaneous. Queries are fixed and unfiltered.
A positive exponent difference means a steeper decline (or slower increase) with n
in this finite window, not a guarantee or necessarily a better predictor. D/B are
exploratory. D freezes the CPU PreprocessingPipeline and fitted TorchSoftClip state,
not all possible classifier state; this broad intervention does not isolate fingerprints.
B pins the original full-support fingerprint salt. Sampled maxima are not exact maxima.
An incomplete grid is feasibility evidence only; primary-family inference is withheld.
Consult analysis.json and CSVs for every seed, cell, quality measure, pairing check,
missing cell and integrity failure. No missing prediction is imputed.
