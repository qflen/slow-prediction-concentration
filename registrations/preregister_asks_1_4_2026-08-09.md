# Pre-registration: the authors' asks 1-4 (v1 arm, exact-max, Mitra-magic variance, support-resampled spread CIs)

Date 2026-08-09. Status: registered before any cell of any ask runs.
Author: the authors. Basis: the asks are items 1-4 of
the 2026-08-04 progress note ("Open items, with costs"), with the MPS device reserved for them,
flagged unstarted in that note and taken up as the only remaining unblocked work. The critique closed on 2026-08-09; by the standing rule already on record in
the critique record, integrating anything from these asks reopens it.

Execution rules, binding: runs strictly serial in the authors' priority
order (ask 1 -> 2 -> 3 -> 4) via one committed queue script; runners
committed before launch; each ask scored same-day only after its
registered cell counts complete; no mid-run scoring; every arm gets a
runs/ manifest (make_run_manifest.py); deviations logged in the deviations log
and disclosed at scoring. All prediction units below enter the
cumulative registered ledger; no multiplicity correction, denominators
stated, per the paper's standing convention.

## Environment and artifact construction (facts, not measurements)

- .venv-tabpfn-v1: python 3.12.13, torch 2.5.1, numpy 1.26.4,
  scikit-learn 1.3.2, pandas 2.1.4, tabpfn 0.1.8 (PyPI-yanked for "no
  max python version" only; installed with pinned deps). The 0.1.8
  auto-download URL now serves a 302 KB non-checkpoint; the genuine
  103,350,223-byte checkpoint was fetched from the PriorLabs/TabPFN
  v1.0.0 tag (tabpfn/models_diff/prior_diff_real_checkpoint_n_0_epoch_42
  .cpkt) and installed under the package's expected local name; sha256
  3c9aadaeddbf51462af8c0ee4b3ca3c697890f77e92318abbb0821b75261c392.
- Environment verification probes ran on RANDOM DATA ONLY (numpy
  standard-normal blobs, no project dataset touched): repeat determinism
  exactly 0.0; support-permutation response 1.67e-6 (float level,
  consistent with v1's row-permutation-invariant architecture);
  fit+predict 0.06-0.43 s at n = 256, 0.22 s at n = 1024, CPU.
- Production splits exported verbatim for the v1 venv
  (export_v1_data.py): v1_data_higgs.npz sha256 f62ca289783f7cdd9e43f0e0
  4fad37c2c244a6a8d92f428b9f8562dfc99b3464 (train 40000x28, test
  10000x28); v1_data_magic.npz sha256 2608d7f0f8c7e85691263f24d8bb79db64
  d54df35ddb9bb63202c466ce52dc16 (train 15216x10, test 3804x10).
- Structural fact used in outcome wording: tabpfn 0.1.8 has no
  AddFingerprintFeaturesStep; every v1 cell is free of the fingerprint
  channel by construction (this is a property of the package, not a
  finding).

## Ask 1: TabPFN v1 arm (runner scripts/exp/tabpfn_v1_arms.py)

Protocol. Model: TabPFNClassifier(device="cpu",
N_ensemble_configurations=1, seed=0); margin = logit of clip(p1, 1e-7,
1-1e-7) (no raw-logit API in 0.1.8; clip bar registered). Determinism
gate before any cell: two identical fits must agree exactly, else halt.

- Influence (scheme-B position-clean unconditionally; valid under order
  invariance and comparable to the v2.5 cells): run_cell mirrored from
  influence_decay_tabpfn.py (same rng draw order: support, query pool,
  first-50 correctly-classified queries, deletion subset), k = 32,
  seeds 0-5, ns {64, 128, 256, 512, 1024}, n_query 50. Datasets: higgs,
  magic, synthetic. Statistics: pair_stats verbatim (shared
  _pairstat.py) on margin and probability scales; position-clean
  Q_mean/Q_max; per-seed OLS of log stat on log n, alpha = negated
  slope, SE = std(ddof=1)/sqrt(seeds); primary fit = full 5-cell grid,
  secondary = n >= 256 window.
- Spread (K10 protocol verbatim: supports rng 10_000+r, one
  class-balance redraw, floors rng 77_000+j on rep-0's support, V >=
  3F confounding rule): higgs and magic with R = 48, order-reps 8,
  n_query 50; synthetic with R = 500 (Nagler's Fig-1 design), order-reps
  8, all 100 queries. Probabilities always stored (ask-A convention).
- Synthetic model, generated in-runner: X ~ N(0, I_5), p0(1|x) = 1/2 +
  sin(1^T x)/2, Y ~ Bernoulli(p0); train pool 20_000 rows
  (default_rng(4242)); 100 fixed queries with labels and true p0
  (default_rng(4243)). Nagler's own statistics (mean over queries of
  across-draw variance and of squared bias vs p0) computed and stored
  alongside ours; his exact n grid is not stated in the paper, so OUR
  grid is used and the difference is disclosed wherever the comparison
  is drawn.

Registered cell counts before scoring: influence 3 datasets x 5 ns x 6
seeds = 90 rows (minus any registered single-class skips, logged);
spread 3 x 5 = 15 rows.

Predictions (priors honest, decided now):

- P1.1: v1-higgs spread slope over unconfounded cells > -0.5
  (non-attainment). Prior 70 percent.
- P1.2: v1-magic spread slope > -0.5. Prior 60 percent.
- P1.3a: v1-synthetic spread slope <= -0.35 (material decay on his own
  model, our instrument). Prior 80 percent. P1.3b: <= -0.5 (attains).
  Prior 55 percent.
- P1.4: v1-higgs alpha(Q_pair_max), margin scale, full-grid fit:
  three-way (below 1/2 at >= 3 SE / above at >= 3 SE / unclassified),
  priors 55 / 10 / 35 percent.
- P1.5: v1-magic alpha(Q_pair_max), same three-way, priors 30 / 30 / 40
  percent (the shipped-v2.5 magic 0.30 is fingerprint-carried and
  defingerprints to 0.73; v1 lacks the channel entirely, so above is a
  live branch; v1 is nonetheless a different model, hence near-even).
- P1.6: v1-synthetic alpha(Q_pair_max) point estimate above 1/2. Prior
  50 percent.
- P1.7: determinism gate passes on all three datasets. Prior 90 percent
  (halt otherwise).
- P1.8 (descriptive): v1 order floors on the real datasets at float
  level (floor_mean < 1e-5 every cell). Prior 85 percent.

KILL CONDITION, decided now: if P1.3a MISSES (synthetic slope > -0.35),
the "closes the circle with Nagler's Fig 1" framing is dropped; no v1
real-data cell enters the draft until a same-day diagnosis note explains
the discrepancy (instrument vs his design), and any eventual v1 use
carries that note. Outcome mapping: P1.3 HIT + P1.1/P1.2 as predicted ->
the draft's lineage story gains its cleanest sentence (his own model
version, his own simulated design, decays as he reported; the same
instrument on real data does not attain), integrated at sec:exp-spread
with the fingerprint-free structural note; P1.5 "above" branch ->
reported as consistent with the defingerprinted-magic direction, worded
at arm level, no mechanism claim.

## Ask 2: k = n exact-max arms, TabPFN v2.5 + TabICLv2, n <= 512

Motivation (the authors' text): converts above-boundary claims from
sampled-max (k = 32 / k = 128) to true sup; the one methodological
attack every earlier critique shared.

Protocol. ns {64, 128, 256, 512}, k = 512 (runner clamps kk = min(k, n)
= n), seeds 0-5, n_query 50.

- v2.5 shipped, higgs and magic: influence_decay_tabpfn.py,
  --position-clean (scheme B, binding decision rule), fp32,
  n_estimators=1, device mps.
- v2.5 arm A (defingerprinted), magic only: RIDER beyond the 08-04 ask
  text, motivation stated now: the v2.5 above-boundary claim in the
  draft (alpha(Q_pair_max) 0.73) lives in arm A on magic, so the ask's
  purpose ("converts above-boundary claims to true sup") requires this
  arm; same protocol, --t9-arm A.
- TabICLv2, higgs and magic: influence_decay.py (production runner,
  plain scheme as production), wrapper default device (production
  convention; G8 P2/P3 showed CPU reproduces MPS exactly for this
  wrapper).
- Device-consistency gate cell, run FIRST: v2.5 shipped higgs, n = 64,
  seed 0, k = n, on cpu AND mps; halt ask 2 if Q_pair_max relative
  difference > 1e-3 (T9 arm-0-vs-production precedent: 5.4e-6).

Registered cell counts: 5 arms x 4 ns x 6 seeds = 120 rows + 2
consistency cells.

Predictions:

- P2.1: every production below-classification at the matched (model,
  dataset, statistic, registered-window) cell stays below 1/2 at >= 3
  SE under k = n. Prior 80 percent.
- P2.2: |alpha_exact - alpha_sampled| < 0.10 for the v2.5 shipped
  Q_pair_max fits (higgs and magic). Prior 60 percent.
- P2.3 (descriptive, mechanical direction): alpha(Q_max) under k = n is
  <= its sampled-k value + 2 SE in every arm (a max over more rows
  cannot decay faster in expectation). Prior 75 percent.
- P2.4 (the rider's point): arm-A v2.5-magic alpha(Q_pair_max) stays
  ABOVE 1/2 at >= 3 SE under exact sup. Prior 55 percent (genuinely
  uncertain; the extra tail mass pulls alpha down, which is exactly why
  the arm must run before the 0.73 is called sup-robust).
- P2.5: device-consistency gate passes (<= 1e-3). Prior 85 percent.

Outcome mapping: P2.1 HIT -> every "sampled max only" caveat in the
draft (abstract, sec:exp-main, tab:strip notes) upgrades to "and the
exact support supremum at n <= 512"; P2.4 HIT -> the defingerprinted
above-classification is stated sup-robust; P2.4 MISS -> the 0.73 above
claim is REWORDED to sampled-max scope everywhere it appears, named as
a scored miss. P2.1 MISS on any cell -> that cell's classification
reverts to sampled-max scope with the miss named; no below-claim is
pooled away.

## Ask 3: Mitra-magic variance arm

Protocol: variance_vs_n.py --model mitra --dataset magic --reps 24
--order-reps 8 --n-query 50 --store-probs, CPU (deterministic Mitra
harness mandatory), ns {64, 128, 256, 512, 1024}. K10 statistic
verbatim; V >= 3F rule; 5 registered cells.

Predictions:

- P3.1: slope over unconfounded cells > -0.5 (non-attainment where the
  exponent is HIGH: Mitra-magic alpha 0.73). Prior 70 percent.
- P3.2: all 5 cells unconfounded. Prior 70 percent.
- P3.3 (descriptive): |slope_magic - slope_higgs(-0.056)| < 0.25.
  Prior 55 percent.

Outcome mapping, decided now: P3.1 HIT -> the exponent-spread
decoupling SHARPENS (its cleanest cell: high exponent, still no rate)
and enters sec:exp-spread's Mitra passage with both instruments named;
P3.1 MISS (attains) -> the decoupling story BREAKS on this dataset and
the draft's decoupling sentence is scoped or withdrawn, miss named; the
Mitra-magic above-classification is NOT reinterpreted either way (arm
level only).

## Ask 4: support-resampled spread CIs + ask-A probability artifact

Protocol: rerun the spread arms with --store-probs, devices and R
matched to production; then spread_support_ci.py (statistic registered
in its docstring, verbatim: paired-by-rep-index resampling across n
cells, B = 10_000, default_rng(0), percentile 95 percent CI, fixed
unconfounded cell set, 1e-9 consistency gate, degenerate-replicate
redraw rule).

Arms (R, order-reps, device): v25-higgs (48, 8, mps); v25-magic (48, 8,
mps); v3-higgs (24, 6, mps, ckpt tabpfn-v3-classifier-v3_default.ckpt,
exploratory); mitra-higgs (24, 8, cpu); tabicl-higgs trained (24, 8,
cpu); g8-full shuffled TabICLv2 (24, 8, cpu, ckpt
tabicl_v2_shuffled_full.ckpt) as a RIDER motivated now: the draft
prints the -0.502's query-CI straddle, and the support-resampled CI is
the matching hardening for the razor-thin attainment. Ask 3's
mitra-magic file already stores probabilities and is scored with the
same tool. 30 rerun cells + ask-3's 5.

Predictions:

- P4.1: every rerun cell reproduces its production sd_mean within 1e-3
  relative (expected ~1e-5 cross-run; CPU arms expected exact). Prior
  75 percent. HALT the affected arm on failure, diagnosis before
  scoring.
- P4.2: v25-magic paired support-CI lies entirely above -0.5 (the critiques at-risk below-rate reading SURVIVES support resampling).
  Prior 70 percent.
- P4.3: v25-higgs, mitra-higgs, tabicl-higgs paired support-CIs each
  entirely above -0.5. Prior 90 percent each (3 units).
- P4.4: v3-higgs CI entirely above -0.5 (exploratory). Prior 80
  percent.
- P4.5: g8-full support-CI CONTAINS -0.5 (the straddle persists under
  the honest resampling axis). Prior 60 percent.
- P4.6 (procedural, ask A honored as filed): raw per-support, per-query
  probabilities stored for every rerun cell with support seeds and
  indices per draw, >= 24 draws in every flagship cell (Mitra higgs 24,
  v2.5 higgs 48, v2.5 magic 48), pointer file dropped into
  theory-checkout-items/ same day.

Outcome mapping: P4.2/P4.3 HIT -> every spread slope in the draft
gains its support-resampled CI beside the query CI, and the
disclosed "CIs resample queries, not support draws" limitation is
RETIRED; any CI that reaches -0.5 -> the affected below-rate sentence
is scoped to "not resolved by support resampling" and the miss named;
P4.5 either way -> the G8 sentence states the support-CI next to the
query-CI.

## Cost estimates

Ask 1 ~20-40 min CPU; ask 2 ~4-8 h (v2.5 scheme-B exact-max is 2n+1
calls per cell: ~34.6k v2.5 calls at 0.4-0.7 s MPS, ~11.6k TabICLv2
calls); ask 3 ~40 min CPU; ask 4 ~1.5-2 h. Serial total ~7-11 h.

## Deviation policy

Deviations logged in the deviations log and disclosed at scoring; no scoring
before registered cell counts complete; same-day scoring and literature-notes update per ask; the queue script echoes this file's sha256 at launch.

---

## ASK 1 RESULTS, scored 2026-08-09 (registered counts met: 90 influence
## rows, grids complete, no skips; 15 spread cells; all six determinism
## gates exactly 0.0)

| unit | registered | measured | outcome |
| --- | --- | --- | --- |
| P1.1 | higgs spread > -0.5 | -0.068 (5 cells, min V/F 93936) | HIT |
| P1.2 | magic spread > -0.5 | -0.268 (5 cells, min V/F 138705) | HIT |
| P1.3a | synthetic spread <= -0.35 | -0.299 | MISS, kill fired |
| P1.3b | synthetic spread <= -0.5 | -0.299 | MISS |
| P1.4 | higgs Q_pair_max 3-way (55/10/35) | 0.423 +/- 0.076, t=-1.0 | UNCLASSIFIED branch (modal miss) |
| P1.5 | magic Q_pair_max 3-way (30/30/40) | 0.591 +/- 0.043, t=+2.1 | UNCLASSIFIED branch (modal hit) |
| P1.6 | synthetic Q_pair_max point > 1/2 | 0.560 +/- 0.102 | HIT |
| P1.7 | determinism gates pass | all 0.0 | HIT |
| P1.8 | real-data floors < 1e-5 | max 1.06e-6 | HIT |

Ledger: 6 HIT + 3 MISS (modal-branch convention for the three-ways).

In-protocol readouts with NO registered prediction attached (both-scales
statistics per protocol, reported verbatim): magic alpha(Q_pair_max_p)
full-grid 0.882 +/- 0.043 (8.9 SE above 1/2); synthetic n>=256 window
alpha(Q_pair_max) 1.087 +/- 0.087 and alpha(Q_pair_max_p) 1.056 +/-
0.093 (6-7 SE above); higgs probability scale 0.448 +/- 0.058
(unclassified). Windowed spread slopes: higgs 64-256 -0.148 vs 256-1024
-0.018 (flat late); magic -0.293 vs -0.227; synthetic -0.136 vs -0.427
(STEEPENING late); synthetic Nagler-variance statistic full-grid -0.480,
256-1024 window -0.738; bias^2 falls 0.0622 -> 0.0017 (36x) over the
grid, mirroring his "bias decreases until n ~ 1000".

KILL EXECUTION: P1.3a missed, so the "closes the circle with Fig 1"
framing is dead as registered and NO v1 cell enters the draft except
under the diagnosis note ask1_v1_synthetic_diagnosis_2026-08-09.md
(filed same day, summarized: his "rate 1/n" sentence reads the regime
past the bias bend at n ~ 1000, at and beyond v1's pretraining cap of
1023, with the figure axis appearing to reach n ~ 10^4 [figure-read;
the text states no explicit range]; our registered threshold sat on a
64-1024 window inside the bend; the instrument sees the approach,
-0.74 late-window variance slope, and the miss is threshold
calibration, not instrument failure).

## ASK 1 AMENDMENT, registered 2026-08-09 BEFORE its cells run

Extension cells reaching Nagler's asymptotic regime (his rate sentence
reads the curve beyond the bias bend at n ~ 1000, at and beyond v1's
pretraining cap of 1023; the figure axis appears to reach n ~ 10^4,
endpoint figure-read, text states no range; we extend to 8192, cap
excess disclosed wherever used; 64-1024 cells remain the primary
shipped-regime cells). Runner unchanged (tabpfn_v1_arms.py --mode
spread), ns {64,...,8192} rerun in full so every arm is one
self-contained artifact; R = 200 synthetic / 48 real; order-reps 8.
RUN SLOT: after ASKS_1_4_QUEUE_DONE (seriality preserved; CPU only).
Registered cells: 3 arms x 8 ns = 24 rows.

- A1: synthetic Nagler-variance slope over n in {1024,2048,4096,8192}
  <= -0.85 (attains his asymptotic rate in his window). Prior 60.
- A2: higgs spread slope over the same extended window > -0.5
  (non-attainment persists into his regime). Prior 70.
- A3: magic spread slope over the same window > -0.5. Prior 65.
- A4: every extension cell unconfounded (V >= 3F). Prior 80.

Outcome mapping: A1 HIT + A2 HIT -> the circle-closing sentence RETURNS in
amended form ("on his simulated design our instrument recovers his 1/n
variance rate in his window; on real data the same model in the same
window does not attain"), always carrying the diagnosis note and the
cap-excess disclosure; A1 MISS -> no Nagler-replication claim of any
form; v1 real-data cells may still be reported, quarantine note
attached, as same-instrument measurements with no cross-paper anchor.

## PROCEDURAL ADDENDUM, registered 2026-08-09 before the resume runs

The queue was PAUSED mid-ask-2 at our request (laptop poweroff);
ask 1 was complete, scored, and manifested, and the ask-2
device-consistency gate had passed (rel 8.94e-07, P2.5 HIT). The
interrupted v2.5-higgs exact-max arm produced a partial JSON, which was
DELETED before the resume; every arm reruns from scratch (all runners
are deterministic with fixed seeds, so a rerun reproduces exactly).

Added check, registered now, tightening only: before any registered cell
of the resume, the stored CPU gate cell is recomputed
(ask2_repro_cpu.json) and every one of Q_mean, Q_max, Q_pair,
Q_pair_max must reproduce the pre-pause values at relative difference
<= 1e-9, else the resume HALTS pending diagnosis. This validates the
restored environment (reboot, MPS re-init, package state) against a cell
measured before the pause. Not a prediction unit; a halt gate.

Resume queue: scripts/exp/run_asks_2_4_resume.sh (committed before
launch), which runs ask 2 -> ask 3 -> ask 4 -> the ask-1 amendment arms
in that order, preserving the registered seriality and the amendment's
"after the main queue" slot.

## CLARIFICATION, 2026-08-09, filed mid-ask-2 with no exact-max arm complete

P2.1's phrase "at the matched (model, dataset, statistic,
registered-window) cell" is operative as defined by the committed scorer
ask2_score.py (commit d2dc2f1, committed before any exact-max cell
existed): BOTH fits, exact and sampled, use exactly the exact arms'
window {64, 128, 256, 512}, recomputed from the artifacts, so the only
difference between the compared fits is k. "Below-classification" in
P2.1 therefore means below at >= 3 SE on that matched window, not on
the paper's n >= 256 registered window. The scorer is the registered
statistic; this note removes a wording ambiguity and changes nothing
else. Also fixed pre-data, disclosed: the amendment's and diagnosis
note's description of Nagler's figure endpoint ("n = 10,000") was
figure-read, not text-stated; the wording now marks it as such (his
text states the bias bend at n ~ 1000 and the pretraining cap 1023; no
explicit figure range).

## PROCEDURAL ADDENDUM 2, 2026-08-10: interpreter bug in the queue scripts

The resume2 chain's non-TabPFN arms all failed at IMPORT (queue scripts
ran every arm under .venv-tabpfn, but the project uses one venv per
model family: .venv = tabicl, .venv-mitra, .venv-tabfm, .venv-tabpfn,
.venv-tabpfn-v1, with PYTHONPATH=.:scripts/exp per the historical
run_k10.sh convention). NO cell was produced by any failed arm (imports
died before file creation), so no result is affected; the TabPFN arms
ran in the correct venv throughout. Two stale artifacts were removed:
the pause-time manifest of the partial v25A-magic json
(runs/2026-08-09T1850..., superseded by the complete
runs/2026-08-10T0155...) and the kill-interrupted ask4 v25 partials.
run_asks_resume3.sh (committed before launch) reruns the failed arms
under the correct interpreters; nothing else changes.

---

## ASK 2 RESULTS, scored 2026-08-10 (registered counts met: 5 arms x 4 ns
## x 6 seeds = 120 rows, k = n verified on every row, 0 failures; scored
## by the pre-committed ask2_score.py, matched 64-512 window per the
## clarification; full numbers in scripts/exp/ask2_score.json)

| unit | registered | measured | outcome |
| --- | --- | --- | --- |
| P2.1 | every production below-classification survives at k=n | 3/3 (all v25-magic: Q_pair_max 0.301 -> 0.034, Q_max 0.339 -> 0.097, Q_pair 0.285 -> 0.272; t moves to -21/-20/-5.5) | HIT |
| P2.2 | v2.5 shipped Q_pair_max deltas < 0.10 | -0.320 (higgs), -0.266 (magic) | MISS |
| P2.3 | exact <= sampled + 2 SE (Q_max, every arm) | deltas -0.24 to -0.49, all negative | HIT |
| P2.4 | arm-A magic Q_pair_max stays above at exact sup | 0.726 (+5.2) -> 0.216 (-5.0, BELOW) | MISS |
| P2.5 | device gate rel <= 1e-3 | 8.94e-07 | HIT |

Ledger: 3 HIT + 2 MISS. Both misses are the informative branch.

THE STRUCTURED FINDING (recorded for integration, wording per the
outcome mapping): the sampled-max/exact-sup distinction separates the
statistics into two classes.
1. MEAN-TYPE statistics (Q_mean, Q_pair, both scales) are k-invariant:
   paired deltas <= 0.05 in every arm. Every mean-type classification
   in the draft is exact-sup-robust as it stands, including arm A
   magic's above-classifications (Q_pair 0.830 -> 0.800, t +4.7; Q_mean
   0.868 -> 0.840, t +4.9) and TabICLv2's (~1.0-1.2, t +8 to +17).
2. MAX-TYPE statistics drop by 0.22-0.52 in alpha under k = n
   (the true sup over n rows grows with n against a fixed-k sample).
   Consequences: (a) EVERY sampled-max above-classification collapses:
   arm-A magic 0.726 above -> 0.216 BELOW; tabicl-magic 0.827 above ->
   0.331 BELOW; tabicl-higgs 0.952 above -> 0.552 unclassified; all
   probability-scale max cells -> unclassified. (b) below-claims only
   strengthen: v25-magic deepens (above), and v25-higgs max statistics
   newly CLASSIFY BELOW at exact sup (Q_pair_max 0.061 t -4.4, Q_max
   0.075 t -4.4, prob scale -6.1/-6.2) where the sampled versions were
   unclassified on this window. (c) On magic the exact-sup max exponent
   is below 1/2 for every model tested (v2.5 shipped 0.034/0.097, arm A
   0.216/0.197, TabICLv2 0.331/0.300): the single most influential
   row's deletion influence does not vanish at the guaranteed rate
   anywhere we can see.

Outcome-mapping execution, decided at registration and applied at
integration: the "sampled max only" caveats upgrade to measured
exact-sup statements (P2.1 direction); the defingerprinted magic 0.73
above-claim is REWORDED everywhere to sampled-max scope with the miss
named, and the sup-robust part of the arm-A above story is restated on
the mean-type statistics (0.80-0.84 above at exact sup); TabICLv2
max-statistic above-classifications get the same rewording; mean-type
spectrum claims stand unchanged (verified k-invariant).

---

## ASK 3 RESULTS, scored 2026-08-10 (registered counts met: 5 cells,
## reps 24, order-reps 8; scored by the pre-committed ask34_score.py run
## with --force-report, whose only halts were the not-yet-run ask-4
## artifacts, disclosed here)

| unit | registered | measured | outcome |
| --- | --- | --- | --- |
| P3.1 | slope > -0.5 (non-attainment) | -0.301 (5 cells) | HIT |
| P3.2 | all 5 cells unconfounded | 5/5, V/F 2.4e5 to 3.4e5 | HIT |
| P3.3 | \|slope_magic - slope_higgs\| < 0.25 | \|-0.301 - (-0.056)\| = 0.245 | HIT, by 0.005 (stated) |

Ledger: 3 HIT + 0 MISS. V(n) = 0.119, 0.107, 0.091, 0.066, 0.053;
sd_median slope -0.403 (also short of -0.5). Outcome mapping fires: the
exponent-spread decoupling SHARPENS in its cleanest cell (Mitra-magic
pair-exponent 0.73 above the boundary on both scales, spread decay
-0.301, short of the guaranteed -0.5), and enters sec:exp-spread's
Mitra passage with both instruments named. Honesty notes: (1) magic's
spread is NOT flat (unlike Mitra-higgs -0.056); the decoupling wording
must say "short of the rate", never "flat", for this cell. (2) P3.3
landed 0.005 inside its band; stated wherever cited.

## PROCEDURAL ADDENDUM 3, 2026-08-10: v1 cap gate at the amendment's n > 1024 cells

The amendment arms failed at their first n = 2048 cell: tabpfn 0.1.8's
fit() RAISES for training sizes above 1024 unless overwrite_warning=True
is passed (the package's own beyond-cap acknowledgement, which any
beyond-cap run of v1, including the regime Nagler's figure reads, must
set). One-line runner fix (clf.fit(..., overwrite_warning=True) in both
call sites, no-op at n <= 1024), committed before the rerun; the partial
5-cell higgs artifact and its manifest, the failed magic/synthetic
partials, and a race-started N6-tabpfn stub were all deleted; every
amendment arm reruns in full (deterministic, 64-1024 cells reproduce
identically). No registered statistic or threshold changes. The
resume3 chain's ASKS_RESUME_QUEUE_DONE stands for asks 2-4 (all cells
complete and scored); resume4 runs amendment -> N6 serially.

---

## ASK 4 RESULTS, scored 2026-08-10 (registered counts met: 30 rerun
## cells + ask-3's 5; scored by the pre-committed ask34_score.py +
## spread_support_ci.py; full numbers in scripts/exp/ask34_score.json
## and the seven *_supportci.json files)

| unit | registered | measured | outcome |
| --- | --- | --- | --- |
| P4.1 | rerun reproduces production sd_mean, rel <= 1e-3 | 0.00e+00 on five arms; 1.18e-06 on tabicl-higgs | HIT |
| P4.2 | v25-magic support CI entirely above -0.5 | [-0.371, -0.305], P(attain) 0.000 | HIT |
| P4.3a | v25-higgs CI above -0.5 | [-0.161, -0.072] | HIT |
| P4.3b | mitra-higgs CI above -0.5 | [-0.115, +0.016] | HIT |
| P4.3c | tabicl-higgs CI above -0.5 | [-0.315, -0.240] | HIT |
| P4.4 | v3-higgs CI above -0.5 (exploratory) | [-0.146, -0.044] | HIT |
| P4.5 | g8-full CI contains -0.5 | [-0.596, -0.407], P(attain) 0.512 | HIT |
| P4.6 | ask-A contract (probs + seeds + indices, >= 24 flagship draws) | 48/48/24 | HIT |

Ledger: 8 HIT + 0 MISS (asks 3+4 combined scorer prints 11/0 including
P3.1-P3.3). Ask-3's mitra-magic support CI, same tool: [-0.345, -0.258],
P(attain) 0.000. Outcome-mapping execution: every spread slope in the
draft gains its support-resampled CI beside the query CI; the disclosed
"CIs resample queries, not support draws" limitation is RETIRED; the G8
sentence states the support-CI straddle (P(attain) = 0.512, a coin flip)
next to the query CI; no below-rate sentence needs rescoping (none
reached -0.5).

---

## ASK 1 AMENDMENT RESULTS, scored 2026-08-10 (registered counts met:
## 3 arms x 8 cells, all unconfounded, min V/F 2.0e4; runner cap-gate
## fix per addendum 3; numbers in scripts/exp/amd1_score.json)

| unit | registered | measured | outcome |
| --- | --- | --- | --- |
| A1 | synthetic Nagler-var slope over 1024-8192 <= -0.85 | -1.164 | HIT |
| A2 | higgs ext-window sd slope > -0.5 | -0.419 | HIT |
| A3 | magic ext-window sd slope > -0.5 | -0.640 | MISS |
| A4 | every extension cell unconfounded | 24/24 | HIT |

Ledger: 3 HIT + 1 MISS. Ask-1 cumulative with the base cells: 9 HIT +
4 MISS.

OUTCOME-MAPPING EXECUTION (A1 + A2 branch fires): the circle with Nagler's Fig 1 CLOSES IN AMENDED FORM. On his own simulated design, his
own model version and checkpoint, our instrument in his asymptotic
window (n = 1024-8192, at and beyond the 1023-row pretraining cap, cap
excess disclosed) measures BOTH his curves: across-draw variance
falling at n^{-1.16} (his stated rate 1/n) and squared bias
plateauing at ~0.0019-0.0022 after n ~ 1024 (his "decreases until
n ~ 1000, but does not vanish"). Every sentence drawing this
comparison carries the diagnosis note
(ask1_v1_synthetic_diagnosis_2026-08-09.md) and the figure-read-endpoint
caveat.

A3 MISS, named and informative: v1-magic's spread ATTAINS the
guaranteed rate on the beyond-cap window (-0.640), the first real-data
attainment cell in the project's record, while remaining short of the
rate inside the shipped regime (64-1024: -0.268). v1-higgs does NOT
attain even at n = 8192 (-0.419). Integration wording rules, decided
now: (1) the draft's spread lead concerns shipped models in their
operating range and is UNCHANGED by A3 (all in-regime reruns confirm
non-attainment with support CIs); (2) any citation of the v1-magic
beyond-cap attainment must state the cap excess, the window, and that
the shipped-regime cells do not attain; (3) no generalization from
magic to "real data attains asymptotically" (higgs, same window,
does not).
