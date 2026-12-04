# Pre-registration: RH4, TabFM on the disjoint arm, TabFM's probability-scale statistics and exact supremum on higgs, and Mitra's exact supremum on higgs (the 2026-09-05 registrations, priority 4)

Date 2026-09-05. Status: registered before any cell runs; the cells run on
the cloud platform instance (NVIDIA A100 80 GB PCIe for TabFM on cuda; the instance's CPU for
Mitra under the deterministic harness, which is CPU by construction)
after the platform gate of the 2026-09-05 registrations section 3 has been
recorded. Author: the authors,
executing priority 4 of the 2026-09-05 schedule. Governing
protocols, unchanged in their draws and statistics:
preregister_c6_tabfm_spread_2026-08-18.md (TabFM spread, R = 24, fp32
single view), preregister_c9_disjoint_higgs_2026-08-22.md (arm DH),
preregister_k7_lengthmatched_2026-08-03.md and preregister_k11_magic_2026-08-03.md
(the TabFM k = 32 arms), preregister_c7_closures_2026-08-18.md arm D (the
TabFM exact supremum), preregister_k13_pscale_2026-08-04.md P-e (the Mitra
higgs k = 32 arm) and preregister_c5_mitra_exact_2026-08-11.md (the Mitra
exact supremum with its two-stage cost rule).

Runner changes, committed before any cell (commit of 2026-09-05 about 09:00,
"the 2026-09-05 registrations runner extensions"): influence_decay_tabfm.py now records the
probability of class 1 at every call and computes the probability-scale
twins (_p) of every statistic through the same pair_stats the other three
deletion runners use, so TabFM's "deferred on cost" probability-scale
column can exist; the margin-scale statistics are computed from the same
D and base as before and are unchanged. influence_decay_tabfm.py and
influence_decay_mitra.py gained --store-matrix on influence_decay.py's
pattern (an artifact flag; no statistic changes).

## Protocol (fixed now)

| arm | tag | runner and flags | device | grid |
|---|---|---|---|---|
| F1 | rh-tabfm-dh-higgs | variance_vs_n.py --model tabfm --dataset higgs_full --disjoint --n-query 50 --order-reps 8 | cuda | DH grid, one n per invocation: 64 to 8192 and 16,384 at R = 24; conditional 32,768 at R = 16 with 4 permutations if the 16,384 cell completed in under 2 h; 2 h per-cell gate; an out-of-memory failure ends the arm at the last completed n |
| F2 | rh-tabfm-inf-higgs | influence_decay_tabfm.py --dataset higgs --ns 64 128 256 512 --k 32 --n-query 50 --seeds 0 1 2 3 4 5 | cuda | the K7 protocol; the platform twin of k7-higgs-tabfm |
| F3 | rh-tabfm-inf-magic | the same with --dataset magic | cuda | the K11 protocol; the platform twin of k11-magic-tabfm |
| F4 | rh-tabfm-exact-higgs | influence_decay_tabfm.py --dataset higgs --ns 64 128 256 512 --k 512 --n-query 50 --seeds 0 1 2 3 4 5 --store-matrix | cuda | the arm-D protocol with the dataset changed; k = 512 clamps to k = n |
| F5 | rh-mitra-inf-higgs | influence_decay_mitra.py --dataset higgs --ns 64 128 256 512 --k 32 --n-query 50 --seeds 0 1 2 3 4 5 --deterministic | CPU | the K13 P-e protocol; the platform twin of k13-mitra-higgs-merged |
| F6 | rh-mitra-exact-higgs | influence_decay_mitra.py --dataset higgs --ns 64 128 256 --k 512 --n-query 50 --seeds 0 1 2 3 4 5 --deterministic --store-matrix, then --ns 512 as stage 2 | CPU | the mex1 protocol: stage 2 launches only if stage 1 completed in at most 2.5 h AND 6 x 514 x 2.0 x s_256 <= 4.0 h, s_256 the mean sec_per_call at n = 256; otherwise the window is 64-256, disclosed |

TabFM runs fp32 single view (dtype=None) as every TabFM arm; the runner's
repeat-determinism gate halts on failure. Mitra's CPU arms run with
OMP_NUM_THREADS=8 so the GPU arms' preprocessing keeps the other cores;
the thread count is recorded in the queue log (the deterministic harness
does not depend on it). One process per arm (F1: per cell). Outputs
scripts/exp/rh_<arm>.json with logs, matrices under rh_<arm>_mats/,
manifested as runs/<stamp>_<tag>. Queue: scripts/queues/run_rh4.sh (two
queues, gpu and cpu, that may run concurrently; echoes this file's sha256
and the code tarball's SHA). Scorers: rh_spread_score.py (F1) and
rh_inf_score.py batch rh4 (F2 to F6), entries committed before any cell.

## Statistics (fixed now)

F1: the DH statistics (the 2026-09-05 record section 2; the K10 slope over
unconfounded cells, the support-resampled interval with independent
per-cell resampling where R differs, P(attain), local slopes). F2 to F6:
the ask-2 conventions (negated per-seed OLS slope of log stat on log n
over the arm's window, mean and SE over six seeds, t against 1/2, |t| >=
3 classifies; both scales; the two-point 256-512 fits where both cells
exist; paired exact-minus-sampled deltas against the same-machine k = 32
arm; Q_pair_rms from the stored matrices with the JSON-reproduction halt;
the platform z of t9_score.py against the MPS or laptop-CPU arm).

## Predictions (honest priors, decided now; 15 units)

- F1a: TabFM short over 1024-16,384 (prior 0.70; its shipped higgs slope
  is -0.12, the flattest of the trained higgs arms after Mitra's).
- F1b: short over 1024-8192 (0.70).
- F1c: the disjoint shipped-window slope within 0.05 of the MPS -0.12
  (0.60).
- F1d: every cell unconfounded (0.95; TabFM's floors read zero).
- F1e: the 32,768 cell, if run: short over 1024-32,768 (0.65;
  unevaluable if not run).
- F2a: TabFM higgs alpha_p(Q_pair), probability scale, three-way at 3 SE:
  above 0.45, unclassified 0.45 (modal tie broken toward unclassified in
  the record), below 0.10 (the margin value is 0.645 at +1.7; the
  probability scale sits higher on nine of twelve strip rows).
- F3a: TabFM magic alpha_p(Q_pair) three-way: above 0.65 (modal),
  unclassified 0.30, below 0.05 (margin 0.764 at +3.2).
- F2b, F3b: platform z <= 0.01 on alpha(Q_pair_max) and alpha(Q_pair),
  margin, F2 against k7-higgs-tabfm and F3 against k11-magic-tabfm (0.35
  each; a miss is the measured platform effect, printed).
- F4a: TabFM higgs alpha(Q_pair_max) at k = n below 1/2 at >= 3 SE (0.70;
  the magic rerun read 0.31 at -3.4).
- F4b: k-invariance on Q_pair, F4 against F2, |delta| <= 0.05 (0.75).
- F4c: TabFM higgs alpha(Q_pair) at k = n three-way: above 0.35,
  unclassified 0.55 (modal), below 0.10.
- F5a: platform z <= 0.01 for Mitra higgs, instance CPU against the laptop's
  CPU (0.30).
- F6a: Mitra higgs alpha(Q_pair_max) at k = n on its window below 1/2 at
  >= 3 SE (0.55; the magic rerun read 0.13 at -4.5, but Mitra's higgs
  curve is not a power law and its k = 32 higgs sampled maximum is
  0.29-0.34).
- F6b: k-invariance on Q_pair, F6 against F5 on the exact arm's window
  (0.60; the magic pair moved 0.79 to 0.75).
- F7: every arm complete and gated (six rows per n of its window; k = n
  on every exact row; the matrices reproduce the JSON statistics at
  1e-6) (0.90). Halt on failure: the failing arm's cells stay a dash.

Descriptives: F2 and F3's probability-scale fits on the full and
registered windows (Table 2's TabFM probability cells; Table 10's TabFM
rows on both scales); F4's and F6's Q_pair_rms (Table 11's RMS column);
stage 2 of F6 if it runs (the window becomes 64-512, stated).

## Outcome mapping, binding wording (decided now)

Cells, either branch: Table 1's TabFM disjoint cells (the 1024-16,384
window, dagger if the arm ends earlier); Table 2's TabFM probability
cells from F2 and F3 and its caption's "TabFM's probability-scale arm is
deferred on cost" deleted; Table 2's exact-supremum cells for TabFM on
higgs (F4) and Mitra on higgs (F6, with the 64-256 window marked as the
Mitra magic cell is); Table 5's TabFM rows; Table 8's TabFM disjoint
row; Table 10's TabFM rows on both scales and windows, and the notes'
"TabFM's probability-scale arm is deferred on cost and disclosed"
rewritten; Table 11 gains "TabFM & higgs" (k = 32 from F2, k = n from F4,
RMS from the matrices) and "Mitra & higgs" (k = 32 from F5, k = n from
F6, RMS), one machine per row; S10 rows gain the six tags; S11 the record
paragraph; the ledger totals recomputed. Every instance cell carries the
platform line of the gate's tier; the Mitra rows carry a CPU platform
line (x86 Linux against the laptop's CPU) with F5a's z.

The machine question for Table 2's TabFM row (its margin cells are the
MPS K7 and K11 values the paper's sentences cite; its probability cells
would be the instance's) is the same as RH3's for v3 and is decided by us
with the z printed; the same for Table 10's TabFM rows.

Sentences whose truth changes on the modal branches, drafted in the paper's voice: Table 2's caption and Table 10's notes as above; Section
4.1, "every trained fit stays short to 16,384 rows (8192 for TabICLv2 and
Mitra)" and "v2.5 reads -0.08, TabICLv2 -0.10 and Mitra -0.43" gain TabFM
on F1a HIT; Section 4.4's second reading, "on the exact supremum every
[rerun] model on magic sits below 1/2 ... and only TabICLv2 on higgs sits
at it", gains the higgs reruns of TabFM and Mitra: on F4a and F6a HIT the
clause "only TabICLv2 on higgs sits at it" stays true and the higgs
denominator grows; on a MISS with the value at or above 1/2 the clause is
FALSE and goes to the top of the open-items list the moment it is scored, with the
value and its t. F1a MISS (TabFM attains on disjoint higgs over the long
window): the DH registration's branch B governs and goes to the open-items list the
moment it is scored. The Holm family: mult_score.py's EXACT gains the two
new exact-supremum arms (F4, F6) and the TabFM probability-scale cuts of
F2 and F3 enter as the TabFM rows' table1p source (the margin cuts stay
the K7 and K11 files'); the 106 and 22 are recomputed, never edited.

## Cost cap and deviation policy

Priced from the artifacts: TabFM spread cells took 8 to 59 s on the MPS
from 64 to 1024 at R = 24; F1 about 1 h with the 16,384 cell, memory
permitting. F2 and F3 about 25 min each (the K7 arm ran 1.6 s per call
at n = 512); F4 about 1 h (the magic arm ran 1.2 s per call at n =
512, 632 s per cell). F5 about 40 min of CPU; F6 stage 1 about 3.5 h of
CPU (mex1's 4.7 s per call at n = 256 on the laptop), stage 2 by the
rule. Caps: F1 per the DH gates; 90 min per k = 32 arm; 3 h for F4; F6
by the mex1 rule with a 6 h arm cap. A capped arm is scored on its
completed cells with the window stated, disclosed. No scoring before an
arm's registered cells exist or its cap fires.
