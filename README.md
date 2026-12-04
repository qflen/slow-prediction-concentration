# Slow Prediction Concentration in Tabular Foundation Models

Kimon Navridis. Submitted to ICLR 2027.

Paper: [PDF](https://kimon.space/papers/slow-prediction-concentration.pdf)

How quickly do tabular foundation model predictions stabilise as their labelled context grows? This repository has the code, tests, registrations, stored results and manuscript source behind the paper: prediction spread across support draws and single-row deletion influence for TabICLv2, TabPFN v2.5, v3 and v1, Mitra and TabFM, with classical refits (logistic regression, k-NN, random forest, MLP, XGBoost) as references. Model weights are not included.

## Full evidence

Raw predictions (13,820 NPZ files under `followup/`) and the historical run bundle (422 run directories, about 1.2 GB extracted) are too large for git. Download `supplementary-material.zip` from the [latest release](../../releases/latest), then:

    unzip supplementary-material.zip -d supplement
    cd supplement && python3 unpack_evidence.py

This restores `tabular_influence_audit/` (this tree plus the NPZ files) and `runref_bundle/` beside it, and verifies every file hash. The commands below assume that layout. The supplement was prepared for anonymous review, so some files still say "anonymous".

`revision_additions/` holds the code, specification and scored outputs of the analyses added during the review discussion.

## Repository map

- reproduce.py reproduces the historical stored result analyses.
- reproduce_offline.py runs the complete offline workflow and verification.
- verify_results.py compares regenerated results with the distributed reference
  outputs and validates their live provenance.
- expected_results/ contains numerical reference outputs.
- docs/ contains the evidence guide, reproduction details, measurement
  instructions, evidence index, and registration ledger.
- registrations/ contains anonymous prediction and measurement records.
- followup/ contains the completed common query experiment, historical evidence
  audit, spread sensitivities, independent validation, and manuscript assets.
- writeup/paper/ contains the complete LaTeX manuscript source.
- scripts/ and ticp/ contain measurement, scoring, data, and model helpers.

The extracted ../runref_bundle contains 422 measurement directories: 419 in the
base index plus three additive runs. Its records include failed, missed,
unevaluable, interrupted, and superseded work where those outcomes are part of
the scientific record.

## Historical stored result reproduction

After running ../unpack_evidence.py and installing requirements-analysis.txt:

    python reproduce.py smoke
    python reproduce.py verify --bundle ../runref_bundle
    python reproduce.py all \
      --bundle ../runref_bundle --out reproduced --bootstrap 10000
    python -m unittest discover -s tests -p test_reproduction.py -v
    python -m unittest discover -s tests -p test_spread_sensitivity.py -v

The output includes spread and accuracy summaries, fingerprint influence
refits, leave-one-size-out sensitivities, classical all-deletion results,
exact tree results, paper tables and figures, and a provenance report. A short
bootstrap count is suitable only for execution checks, not for reproducing the
reported intervals.

## Measurements and interpretation

Prediction spread is the query averaged sample standard deviation of class-1
probability across support draws. Deletion influence is measured on probability
and log-odds scales. Base to deletion and deletion pair statistics are distinct.
Sampled maxima are not all-deletion maxima or global replacement suprema.
Reported exponents are finite range log-log fits, not asymptotic guarantees.

Historical shipped/off fingerprint comparisons condition on
configuration specific correctly classified query sets. The later common query
study uses fixed unfiltered queries and paired supports/deletions for its own
prospective comparison. It was informed by the historical findings and is not
independent confirmation of an unseen hypothesis. Faster concentration does not
imply better predictive quality, and intervals spanning zero do not establish
equivalence.

See [MEASUREMENT.md](docs/MEASUREMENT.md) for optional new model measurements.
Archived launch scripts preserve their original environments and usually
require adaptation. Stored result reproduction makes no checkpoint calls.

## Evidence and licensing

[EVIDENCE_INDEX.csv](docs/EVIDENCE_INDEX.csv) maps current tables and figures to
supporting records. [registration_outcomes.csv](docs/registration_outcomes.csv)
retains all 64 historical registrations and all scored, missed, restricted, and
unevaluable units. [DETAILED_RECORD.md](docs/DETAILED_RECORD.md) records timing,
source, execution log, and interpretation details.

The project code is Apache-2.0 except for separately licensed material. Built
with PriorLabs-TabPFN. See
[source notice](followup/common_query/licenses/NOTICE.md) and
[data/output notice](followup/common_query/DATA_SOURCES.md). Dataset inputs,
vendor source, and model generated predictions retain their separate terms.
