# Post hoc disjoint-HIGGS spread sensitivities

This directory contains a post hoc analysis of stored probability matrices, not
new model fits. It leaves the historical `expected_results` and scorer
unchanged. The analysis covers the documented context window and six models.

From the extracted `tabular_influence_audit` directory, using the documented
analysis environment (NumPy is the only requirement for these scripts):

```sh
python followup/robustness/analyze.py --bundle ../runref_bundle --out reproduced/robustness
python -m unittest discover -s followup/robustness -p 'test_analyze.py' -v
```

The script works from any directory with absolute `--bundle` and `--source`
paths. Add `--out /path/to/new-results` to keep the delivered analysis outputs
untouched. Full defaults are 10,000 bootstrap replicates for both query counts.
For a smoke run only, use `--b-main 100 --b-accuracy 100 --out /tmp/spread-smoke`.
These shortened run intervals should not be used in the paper.

`analyze.py` reads stored probability and support index matrices directly,
checks shapes, finite probabilities, per-size disjointness, all recorded seeds,
stored SD summaries, the main instrument's recorded floor ratios, equality of
support arrays across models, and equality of the accuracy run's first eight
supports with the main instrument. It recomputes all slopes without importing
the historical scorer or reading expected outputs. Hashes of every evidence
file used by this analysis, the source files establishing the draw/query
design, and the analysis script are in `input_hashes.json`.

`REPORT.md` gives the findings, design rationale, and limitations. `table.tex`
and `snippet.tex` can be included in the manuscript. `spread_sensitivity.csv`
contains all historical convention and independent size sensitivity intervals.
`cell_spreads.csv` contains their underlying spreads and counts. The JSON has
full method metadata. `bootstrap_slopes.npz` stores the bootstrap slopes, keyed
by the CSV's `draws_npz_key`. These are new analysis outputs, not reconstructed
prediction matrices. The other CSVs document support identity, cross-size
overlap, and the change attributable to using eight supports and the first
50 versus all 2,000 queries.

The joint bootstrap resamples the recorded fixed, unfiltered query positions
jointly across sizes. Source code, registrations, and run logs establish this
design. Historical foundation model matrices do not include independent
query feature identity hashes. No model checkpoint, dataset download, GPU,
credential, or network call is used.
