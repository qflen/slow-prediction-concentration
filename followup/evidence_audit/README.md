# Independent evidence and fingerprint audit

This historical evidence audit uses only the artifacts distributed when it was run. The completed common query CUDA study is documented separately in `../common_query/`. Its raw predictions and prepared input arrays do not reconstruct the earlier deletion runs. The 48 original TabICLv2 RMS matrices recovered later are documented in `../../docs/RECOVERED_RMS.md`. The independent arithmetic is implemented by `audit.py`. Input hashes and machine-readable results accompany it. The scripts write to a separate output directory.

## Fingerprint selection defect and corroboration

The packaged `scripts/exp/influence_decay_tabpfn.py:run_cell` selects a seeded candidate query pool, evaluates the configured classifier, then chooses its first 50 correct predictions. All principal ladder cells have `fixed_queries=false`. Arms 0/A/B/D use the same support and deletion RNG sequence. This makes their support/deletion design paired, but does not make the selected queries common. The archived support seed and 32 deletion indices agree in every compared cell.

Over four sizes (64, 128, 256, 512) and six seeds, the margin sign sequences differ between shipped 0 and off A in 23/24 HIGGS and 20/24 MAGIC cells. Because each selected query is correctly classified, its margin sign equals its label. Different sign sequences rule out equal ordered query lists. Equal signs do not establish equal query identities, so these counts are lower bounds on the number of cells with differing query selections. The fixed salt B comparison also differs in 19/24 HIGGS and 12/24 MAGIC cells.

Arm D is different: every one of its 48 archived base margin arrays and base probability arrays exactly equals arm 0's corresponding array. The source makes D a passthrough during the initial query selection call and freezes preprocessing only for the later paired deletion operations. These two pieces of evidence corroborate identical selected queries for 0/D. Actual selected query IDs were not saved, so identity cannot be checked directly against IDs. D still selects shipped-correct queries separately by size and seed. It is not the requested single, unfiltered held-out set.

The portable audit independently computes negated log-log slopes by the centered least-squares formula rather than calling the package's fitting helper. Means and SEs across six seeds are:

| Dataset | Arm | Margin mean pair exponent (SE) | Probability mean pair exponent (SE) |
|---|---|---:|---:|
| HIGGS | Shipped 0 | 0.373763 (0.122843) | 0.406431 (0.099965) |
| HIGGS | Off A | 0.562621 (0.134599) | 0.588865 (0.107972) |
| HIGGS | Fixed salt B | 0.337988 (0.128487) | 0.366929 (0.103117) |
| HIGGS | Frozen D | 0.518275 (0.105939) | 0.544750 (0.084908) |
| MAGIC | Shipped 0 | 0.284666 (0.045598) | 0.533566 (0.053362) |
| MAGIC | Off A | 0.829856 (0.052633) | 1.116247 (0.090521) |
| MAGIC | Fixed salt B | 0.289783 (0.047035) | 0.518701 (0.054533) |
| MAGIC | Frozen D | 0.803868 (0.032054) | 1.048465 (0.086500) |

The MAGIC D−0 margin contrast is +0.519202 (SE 0.050935; ordinary paired seed t95% interval [0.388268, 0.650135]); the probability contrast is +0.514899 (SE 0.055743; [0.371607, 0.658192]). The HIGGS D−0 contrasts are +0.144512 (SE 0.029595; margin) and +0.138319 (SE 0.032948; probability).

These are post hoc analyses of historical cell summaries, not new model measurements. The additional file of 12 arm/dataset/scale contrasts gives ordinary paired t intervals and exploratory two-sided t p-values with one Holm adjustment over all 12. The intervals are not simultaneous. Only six seed replicates are available. No comparison against 1/2 is added to the historical confirmatory families.

Scientific interpretation: freezing all fitted preprocessing gives same selected query corroboration of a broad preprocessing contribution to deletion sensitivity. It does not isolate the fingerprint feature itself, because D freezes multiple stages. In `_t9_arms.py`, D captures CPU pipelines and the torch soft clipping fit and reuses them transform only. Moreover, the position-clean runner captures a reordered base separately for each deletion. Pair statistics still compare the resulting deletion calls and can retain order effects. The off vs shipped comparison remains a contrast between arm specific correct query populations, even when paired arithmetic is numerically valid. Fixed salt's small movement is consistent with the stored support dependent input mechanism, but its population selection also differs and it is not a proof of equivalence.

The stored `t9-p2-diagnosis` summary reports retained fingerprint agreement 0 under both shipped and fixed salt deletion, and 0.9375 for a fixed salt permutation, on one HIGGS n=256 case. No captured preprocessing arrays are included for this historical diagnostic, so it remains a recorded result. The separate common query CUDA study does include new preprocessing traces. They do not reconstruct this historical case.

## Evidence coverage and missing files

There are exactly 102 NPZ files in the supplied historical run bundle: 96 classical all-deletion prediction files and six prior match synthetic data files. The 48 recovered TabICLv2 RMS NPZ files are included separately in the code tree. No `.npy`, `.ckpt`, `.pt`, `.pq`, `.parquet`, or pickle file is included in the historical run bundle. The 96 classical NPZ include genuine base/deletion probabilities and margins, support indices, candidate and selected query indices/labels, and deletion indices. They do not include any support or query feature arrays. Their full split manifests contain shapes, dtypes and hashes only. Hashes are not data and cannot recreate feature values.

The principal fingerprint 0/A/B/D run directories and the two TabICLv2 RMS run directories in the historical bundle each contain only `config.json`, `metrics.json`, `provenance.json`, and `log.txt`. The RMS matrices were recovered from the original local output directories and are now included under `scripts/exp/`; no principal fingerprint matrices were stored. These run directories have no run time source snapshot. Source references/hashes in provenance do not make the original source available. Current packaged measurement code remains useful but is not silently promoted to a recovered historical snapshot. Local registrations and timestamps cannot provide an external tamper-evident preregistration guarantee.

This missing deletion matrix statement must not be generalized to spread/accuracy data: many `metrics.json` files include genuine `probs`, `floor_probs`, and support index arrays. The large context spread and accuracy checks can use those. The JSON coverage CSV records which run metrics contain probability arrays versus influence summaries.

The original audit listed these TabICLv2 RMS paths as missing. All 48 are now included:

- `scripts/exp/rms_tabicl_higgs_mats/n{n}_s{seed}.npz`
- `scripts/exp/rms_tabicl_magic_mats/n{n}_s{seed}.npz`

Here n is 64, 128, 256, 512 and seed is 0–5, for 48 files. They hold D, DP, base, basep, ki, si, sel. The RMS cell statistics and fits can now be recomputed from these predictions. The principal August fingerprint invocation did not request `--store-matrix`. There is no affirmative evidence that matrices for those fingerprint runs ever existed. The later runner's potential output names `scripts/exp/t9l_arm{0,A,B,D}_inf_{higgs,magic}_mats/n{n}_s{seed}.npz` are only hypothetical recovery targets, not asserted original files. No raw predictions were inferred from summaries.

## Common query inference requirements and completed evidence

The completed common query CUDA experiment is separate from the historical comparisons above. Prepared HIGGS/MAGIC feature and label arrays, original row identities and source/license documentation are included under `../common_query/gpu/evidence/inputs/` and `../common_query/DATA_SOURCES.md`. Its 192 cells, raw prediction calls and n=256 diagnostic arrays can be reanalyzed offline. Checkpoint weights and original dataset caches are not distributed. New checkpoint inference still requires authorized access to `tabpfn-v2.5-classifier-v2.5_default.ckpt`, the recorded TabPFN/torch environment and suitable hardware. Consult `../common_query/gpu/` and the model/data notices.

The original missing input inventory below documents the pre-execution historical audit. It does not mean the prepared inputs or new predictions are absent from this completed release. The TabICLv2 RMS matrices have since been recovered; other historical matrices remain outside this ZIP. The common query runner fixes absolute unfiltered query IDs, supports and deletion indices across configurations, and saves the arrays needed to check that pairing. The historical `--fixed-queries` flag alone would not provide this design because each configuration selects its own correctly classified n=64/seed=0 queries. The follow-up was informed by those historical findings. It is not independent confirmation of an unseen hypothesis or independently witnessed preregistration. No support independent fingerprint method is introduced.

## MLP correction

Direct aggregation of the 48 classical MLP cell records gives 11,568 fits, 11,568 saved n_iter values, 10,250 fits with n_iter==600, and 10,221 recorded ConvergenceWarning events. Thus “reached the 600-iteration limit in 10,221 fits” is inaccurate. Safe wording is: “The MLP recorded 10,221 convergence warnings; 10,250 of 11,568 fits had n_iter=600. All warnings and the fixed iteration limit are retained.” A fit may reach iteration 600 without emitting the specific warning, so the counts need not agree.

## Portable inventory and regeneration

`run_evidence_inventory.json` and its compact CSV cover all 422 included measurement directories. For each run they identify configuration, log, provenance, registration, local receipt and source snapshot files; record actual hashes for included source snapshots; and enumerate binary arrays and JSON prediction fields. `json_prediction_coverage.csv` distinguishes genuine probability matrices from influence summaries. Its `metrics.json` coverage includes 152 files with 855 `probs` cells and 3,359 influence summary cells, while additional prediction arrays can reside in separately named JSON files such as the new exact tree `accuracy.json`. Three run directories contain source snapshots (the exact tree run and two classical deletion runs). Older provenance only hashes are not source snapshots. The inventory records local receipt assertions without elevating their evidentiary status.

`missing_evidence_and_inputs.json` retains the pre-recovery inventory. It lists the 48 RMS filenames then absent; all are now distributed under `scripts/exp/`, as its updated scope note explains. The file also records that original principal fingerprint matrix names/existence are not established, the historical pre-execution checkpoint/data requirements, and alternative full split array hashes.

From a fresh supplement extraction with its evidence unpacked, these independent analyses require only the documented analysis environment:

```sh
cd tabular_influence_audit
python followup/evidence_audit/audit.py --bundle ../runref_bundle --out reproduced/evidence_audit
python followup/evidence_audit/inventory.py --bundle ../runref_bundle --out reproduced/evidence_audit
python followup/evidence_audit/headline.py --bundle ../runref_bundle --out reproduced/evidence_audit
```

The scripts read the supplied evidence rather than the stored audit outputs. The headline check independently recomputes 58 accuracy/log-loss cells and accuracy t intervals, plus six principal spread slopes, from genuine probability matrices. It uses the included exact tree labels and the recorded common held-out row order. For the historical runs covered by this audit, query feature identities cannot be freshly verified without their feature arrays; the separate RMS verifier checks the recovered RMS query indices. The missing file list and this narrative describe the audit at the time, not the current RMS packaging status or generated numerical results. No saved historical reference output is overwritten by these commands.
