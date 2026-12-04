# Annotated copy of registrations/currency_850_2026-09-01.md (canonical name,
# referenced by the three stamp run directories' notes), duplicated under the
# preregister_* name so the runref bundle's registration glob ships it. Body below
# this header is verbatim.

# Currency stamp under tabpfn 8.5.0 — prediction note (written before any cell ran)

Date: 2026-09-01. Tier: file-dated, post-registration confirmation. This note is written and saved
BEFORE the environment for these cells exists; no 8.5.0 cell has run at the time of writing. It
scores no registered unit and moves no paper number: every number in the paper remains pinned at
tabpfn 8.2.0. Scoring happens once, after all three cells complete — never mid-run.

## Environment

Fresh, additive venv `.venv-tabpfn-850` (uv, Python 3.12), `tabpfn==8.5.0` (released 2026-08-27)
plus `openml` for the loaders. `.venv-tabpfn` (8.2.0) and every pinned file untouched. Source-level
context, verified 2026-09-01 by PyPI wheel diff: 8.5.0's
`preprocessing/steps/add_fingerprint_features_step.py` is byte-identical to 8.2.0's and
`FINGERPRINT_FEATURE` defaults to True; 13+ other preprocessing files changed (including a
memory-layout pin on the SVD solver's input), so a differing measured result is a live possibility
and would be reported as measured.

## Cells (all CPU, protocol identical to the 8.2.0 originals)

1. `t9-p2-diagnosis-850`: `scripts/exp/t9_p2_diagnosis_850.py` — a copy of the tracked
   `t9_p2_diagnosis.py` whose only changes are the output filename
   (`t9_p2_diagnosis_850.json`, so the 8.2.0 artifact is not overwritten) and the docstring's
   package version. higgs, n=256, 4 queries, shipped arm 0 + salt-pinned arm B.
2. `t9l850-arm0-inf-magic`: `influence_decay_tabpfn.py --dataset magic --ns 64 128 256 512
   --k 32 --n-query 50 --seeds 0 1 2 3 4 5 --position-clean --device cpu --t9-arm 0`
   (the ladder's flags, production window only).
3. `t9l850-armA-inf-magic`: same with `--t9-arm A` (FINGERPRINT_FEATURE=False).

Manifested via `make_run_manifest.py` under the three tags above.

## Predictions (scored against these, once, at the end)

- P1 (diagnostic reproduces): `repeat_identical` = 1.000; `arm0_delete_vs_full` = 0.000;
  `arm0_pair_i_vs_j` = 0.000; `armB_delete_vs_full` = 0.000; `armB_pair_i_vs_j` = 0.000;
  `armB_same_n_permutation` < 1.000. (8.2.0 record: 1.0 / 0.0 / 0.0 / 0.0 / 0.0 / 0.9375.)
- P2 (channel share persists, exponent): arm A − arm 0 paired delta of the mean-type production
  window exponent alpha(Q_mean) on magic is positive at >= 3 SE (delta and SE from the same
  per-seed pairing the T9 scorer used; 8.2.0 record: 0.36 -> 0.87).
- P3 (channel share persists, level): the geometric mean over the window of paired per-cell
  Q_mean level ratios, arm A / arm 0, is < 1 (8.2.0 record: 0.21x).

A miss on any of these is reported as a miss, with the measured value, in the disclosure. The
one-sentence ledger disclosure drafted for supplement S9 lives in
`the determinism addendum` (with "committed before the runs" to be read as
"written before the runs" — this note's tier is file-dated, like the study's other note-based
registrations; the working directory is not tracked in git).

---

## SCORE (2026-09-01, after all three cells completed; scored once)

(Disclosure: appending this section rewrote the file in place, which resets file metadata — the
study's standing class-level limitation for note-based, file-dated registrations; the
before-the-runs claim above rests on this note's own record, as that class always does.)

**3/3 HIT.** Scorer: `scripts/exp/t9_850_score.py` (mirrors `t9_score.py`'s registered
statistics — per-seed `-polyfit(log n, log stat)` over PROD, mean +- SE over 6 seeds, paired
per-seed deltas, cell-paired log level ratios; cell-count and arm-tag gates enforced, 24/24 both
arms).

- P1 HIT: repeat 1.000; arm0 delete-vs-full 0.000, pair 0.000; armB (salt pinned) delete 0.000,
  pair 0.000, same-n permutation 0.9023 (< 1.000). The avalanche record reproduces under 8.5.0.
  Detail shift vs 8.2.0: permutation redraw 9.77% vs 6.25% on higgs — consistent with 8.5.0's
  layout-pinned arpack SVD path changing higgs's near-degenerate basis at float level; the
  deletion/pair record (the claim carrier) is unchanged.
- P2 HIT: alpha(Q_mean), magic PROD: arm0 0.361 +- 0.094, armA 0.868 +- 0.061, paired delta
  +0.507 +- 0.104 (4.9 SE, > 3 SE gate). 8.2.0 record: 0.36 -> 0.87.
- P3 HIT: geometric-mean paired Q_mean level ratio armA/arm0 = 0.210 (per-n 0.34/0.25/0.20/0.11,
  share growing with n). 8.2.0 record: 0.21x.
- Unscored context: alpha(Q_max) arm0 0.339 +- 0.042, armA 0.683 +- 0.044.

**Stronger than predicted:** all 48 Q_mean cells (24 per arm) are **bit-identical** to the 8.2.0
ladder's PROD cells (max relative diff 0.0) — on magic the 8.2.0 -> 8.5.0 package change (and
numpy 2.5.1 -> 2.5.2; torch 2.13.0 and scikit-learn 1.9.0 identical across the two venvs) does not
alter this configuration's outputs at all, so the currency stamp on magic is exact reproduction,
not merely statistical agreement. The higgs-side float shift appears only in the diagnostic's
permutation detail above.

Artifacts: `runs/2026-09-01T1631_t9-p2-diagnosis-850`, `runs/2026-09-01T1638_t9l850-arm0-inf-magic`,
`runs/2026-09-01T1641_t9l850-armA-inf-magic` (all cells=24 or 1, git SHA 7860dc9d; runner copy and
result JSONs untracked at that SHA, disclosed — file-dated tier). Wall-clock: diagnostic ~5 min,
arm 0 5:43, arm A 3:45, all CPU.
