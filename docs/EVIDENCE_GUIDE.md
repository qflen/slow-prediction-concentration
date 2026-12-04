# Evidence guide

This guide explains what can be recomputed from the distributed material, where
the supporting records live, and which limitations remain. Integrity hashes
establish byte identity only. They do not independently establish scientific
validity or preregistration timing.

## Evidence levels

1. **Prediction level evidence.** Historical spread analyses use stored
   probability matrices. The classical all-deletion additions include 96 NPZ
   files with base/deletion probabilities and margins, labels, and
   support/query/deletion indices. The 48 original TabICLv2 RMS matrices provide
   deletion predictions and indices for all its cells. The common query CUDA
   study includes 192 cells, 12,672 call archives, prepared input arrays, and
   raw predictions.
2. **Stored summary refitting.** Historical foundation model fingerprint and
   other RMS influence results provide cell summaries that support per-seed
   exponent refitting. Their raw deletion matrices are outside this ZIP, so
   reviewers cannot independently rescore those arms from predictions here.
3. **Design and provenance records.** Configurations, registrations, logs,
   source hashes, and selected source snapshots document recorded designs and
   environments. A hash or local timestamp is not an external timestamp
   authority and does not replace missing source or predictions.
4. **Post hoc analyses.** followup/evidence_audit and followup/robustness
   contain independent inventories, refits, and sensitivity analyses of stored
   evidence. followup/independent_validation implements a separate direct
   calculation audit. Bootstrap draw arrays are analysis outputs, not model
   predictions.

## Evidence map

- docs/EVIDENCE_INDEX.csv links current tables and figures to evidence paths.
- runref_index.csv and appendix_run_index.csv retain the historical manuscript
  mappings.
- docs/registration_outcomes.csv contains 64 historical registration rows:
  443 units comprising 323 hits, 104 misses, 15 unevaluable units, and one unit
  restricted to its evaluable model subset.
- docs/DETAILED_RECORD.md records timing qualifications, environment
  assignments, corrected interpretations, and source/log exceptions.
- registrations/ contains navigable anonymous prediction and measurement
  records.
- ../runref_bundle contains self-contained measurement records and its own
  indexes. INDEX.json covers 419 historical directories.
  INDEX_ADDITIONS.json and INDEX_ADDITIONS_ALL_DELETION.json add one exact tree
  and two classical runs, for 422 total.
- followup/common_query/gpu/evidence contains the completed CUDA predictions,
  frozen execution source, protocol receipts, prepared inputs, and execution
  records. followup/common_query/history keeps the excluded CPU pilots and
  interrupted attempt separate.
- expected_results contains reference numerical and LaTeX outputs.

Two generated tables intentionally differ in wording from their historical
reference copies: the fingerprint caption states the conditional query
estimand, and the exact tree paired table says unresolved when its interval
spans zero. Their numerical entries are unchanged. Verify_results.py checks
the permitted wording differences exactly.

The run bundle retains failed, missed, unevaluable, interrupted, and superseded
records where they are scientifically informative. RUN_INDEX.md and
miss_ledger.md are historical base records. The additive indexes and current
registration ledger provide the complete release wide view.

## Prospective and post hoc status

Timing strength varies across the historical registrations: some have preceding
commits and others only dated local files. The v3 rerun selection rule's timing
before its deciding probe is not independently established.

The common query CUDA protocol was recorded before CUDA inference but after CPU
pilots and after the historical findings that motivated it. It is prospective
for its CUDA calls, not independent confirmation of an unseen hypothesis. The
exact tree and classical additions have local premeasurement receipts rather
than an external timestamp authority. The evidence-audit, robustness, and
independent-validation directories are post hoc audits or sensitivities unless
a contained record states otherwise.

Historical records may retain contemporary wording and interpretations that the
paper no longer adopts. Current interpretation is given by the manuscript and
docs/DETAILED_RECORD.md. Field names such as ceiling and corrected_ceiling are
kept for compatibility and refer to the recorded kappa=1 calculation, not a
universal upper bound.

The current ticp helpers support the distributed runners. Their source and
release hashes are recorded in docs/restored_package_files.json. They do not
recover missing historical run time source.

## Coverage and limitations

- All 48 original TabICLv2 RMS matrices are included in
  `scripts/exp/rms_tabicl_{higgs,magic}_mats/`. Their per-cell statistics and
  fitted exponents reproduce `scripts/exp/rms_score.json` directly. Other
  historical foundation model matrices are outside this ZIP. The principal
  August fingerprint ladder never requested raw-matrix storage.
- Ten early diagnostic runs lack recoverable run time source. Fifteen standard
  diagnostic directories lack individual execution logs. One imported pilot
  uses its disclosed import provenance instead of the usual schema.
- The RMS matrices retain support and deletion indices and query positions in a
  reproducible test-pool draw. Most other historical query feature identity
  hashes remain unavailable. Equal label/margin signs alone cannot establish
  equal query identities.
- Classical NPZs retain predictions, labels, and indices but not feature arrays.
- Checkpoint weights and original caches are not included.
- Historical shipped/off comparisons condition on each configuration's
  correctly classified queries. The later common query predictions do not
  retroactively change that estimand.
- Finite range slopes are not asymptotic guarantees. Probability spread is not
  accuracy variability. Sampled maxima, all-deletion maxima, and replacement
  suprema are distinct. Faster concentration does not imply better prediction.
- Ordinary six-seed intervals are not simultaneous, and intervals spanning zero
  do not establish equivalence or population wide claims.

## Integrity and transparent text redactions

SHA256SUMS identifies the distributed code tree. The outer SHA256SUMS covers the
complete ZIP contents, and EVIDENCE_SHA256SUMS covers the extracted historical
bundle. Extraction verifies every nested member.

Some public record copies had non-scientific delivery, account operation, or
conversation wording removed while preserving their design, registered
predictions, resource bounds, stopping rules, outcomes, timestamps, and
original receipt digests. docs/TEXT_REDACTIONS.json records the affected paths
and original/distributed hashes. Receipts bind the pre-redaction text. Release
manifests bind the distributed copies. This distinction must not be interpreted
as a new or externally witnessed registration.

## Licensing

Built with PriorLabs-TabPFN. Project code, archived vendor source, dataset
inputs, and model generated predictions have separate terms. See LICENSE,
followup/common_query/licenses/NOTICE.md, and
followup/common_query/DATA_SOURCES.md. No model checkpoint is included.
