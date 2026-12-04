# Pre-registration: RH2, TabPFN v3 on the disjoint higgs arm, and the TabICLv2 disjoint grid completed to 16,384 (the 2026-09-05 registrations, priority 2)

Date 2026-09-05. Status: registered before any cell runs; the cells run on
the cloud platform NVIDIA A100 after the platform gate of the 2026-09-05 registrations
section 3 has been run and recorded (PASS or FAIL; a FAIL attaches the
platform line to every cell below and changes no protocol). Author: the authors, executing priority 2 of the 2026-09-05 schedule. Governing protocol:
preregister_c9_disjoint_higgs_2026-08-22.md (arm DH), sections 2 to 4,
unchanged; this file names the two arms DH did not run to completion.

## Protocol (fixed now)

Pool, draws, queries, order floors, statistics and vocabulary exactly as
the DH registration (disjoint supports seeded 10_000 + r over the
3,440,379-row higgs_full pool, class-balance redraw, queries the first 50
held-out rows, order floor on draw 0's support, the V >= 3F rule, the K10
slope, the support-resampled interval with independent per-cell
resampling where R differs across cells, P(attain), per-octave local
slopes). One n per invocation as run_dh.sh, so the registered per-cell
gates apply; a re-run cell is bit-identical (seeded draws). Device cuda,
fp32, the numerics pins of the 2026-09-05 record section 3 (TF32 off, deterministic
algorithms), one process per cell.

Arm A, TabPFN v3 (runner k10b_tabpfn.py --disjoint --dataset higgs_full
--ckpt tabpfn-v3-classifier-v3_default.ckpt --device cuda, single
estimator, shipped preprocessing, no t9 arm): R = 24 at every n from 64 to
16,384 (v3's production R; TabICLv2's and Mitra's DH arms ran at R = 24),
order-reps 8 (the DH convention); the conditional 32,768 cell at R = 16
with 4 order permutations runs only if the 16,384 cell completes in under
2 h. Gate: any cell over 2 h wall-clock or an out-of-memory failure ends
the arm at the last completed n, disclosed. The arm is self-contained
(its own disjoint 64-1024 window), so no cell of it mixes with the MPS
v3 higgs spread arm; Table 1's v3 disjoint cells and Table 5's v3 rows
come from this arm alone.

Arm B, TabICLv2 (runner variance_vs_n.py --model tabicl --disjoint
--dataset higgs_full --device cuda, single estimator): the FULL grid is
rerun on the instance, 64 to 8192 and 16,384 at R = 24, order-reps 8, then the
conditional 32,768 at R = 16 with 4 permutations under the same 2 h rule;
same gates. The full grid rather than the missing cell alone, because the schedule forbids mixing cells of one arm across machines: the long window
1024-16,384 must be one machine's. The MPS cells 64-8192 stay on record;
the instance's 64-8192 cells are compared to them cell by cell (this is the
second platform measurement, on TabICLv2), and which record Table 5
prints for the 1024-8192 window is ours to call with both numbers in
the report.

Outputs scripts/exp/rh_v3_dh_higgs.json and scripts/exp/rh_tabicl_dh_higgs.json
(per-n cell files merged as run_dh.sh does), manifested as
runs/<stamp>_rh-v3-dh-higgs and runs/<stamp>_rh-tabicl-dh-higgs.
Scorer: rh_spread_score.py (entries added before the cells) with the DH
windows: shipped 64-1024, extension 1024-8192, long 1024-16,384, ext32
1024-32,768 where the cell exists, full.

## Predictions (honest priors, decided now)

- V1: v3 short over 1024-16,384 (point estimate above -1/2). Prior 0.75
  (v2.5's disjoint long window read -0.082; v3's shipped higgs -0.10).
- V2: v3 short over 1024-8192. Prior 0.75.
- V3: v3's disjoint shipped-window slope (64-1024) within 0.05 of the
  stored MPS shipped-window slope, -0.100 (draw independence and
  platform together; v2.5's DH6a hit at 0.02). Prior 0.60.
- V4: the 32,768 cell, if run: v3 short over 1024-32,768. Prior 0.70;
  unevaluable if the cell is not run.
- V5: every v3 cell unconfounded (V >= 3F). Prior 0.75 (the v3 higgs arm
  ran at 3.6 at n = 64; the shipped-window floors of v3 are the largest
  of any trained arm).
- T1: TabICLv2 short over 1024-16,384. Prior 0.70 (its MPS extension
  1024-8192 read -0.102 with local slopes -0.21, 0.00, -0.13).
- T2: TabICLv2's instance extension slope over 1024-8192 within 0.05 of the MPS
  -0.102. Prior 0.75.
- T3: TabICLv2's instance cells reproduce the MPS cells' sd_mean at 64-8192
  within 1e-3 relative on every cell (the platform question for TabICLv2;
  the v2.5 gate answers it for TabPFN). Prior 0.30. A miss is the measured
  platform effect and is printed as a number, not explained away.
- T4: the 32,768 cell, if run: TabICLv2 short over 1024-32,768. Prior
  0.65; unevaluable if not run.

## Outcome mapping, binding wording (decided now)

Either branch: Table 1's v3 "higgs, disjoint" cells fill with the long-
window slope and interval (dagger if the arm ends at 8192); Table 5 gains
the v3 rows (shipped, extension, long, ext32 if run) and TabICLv2's
1024-16,384 row (and 1024-32,768 if run), R per row; Table 8 gains
"TabPFN v3 (disjoint)" and, for the new window, "TabICLv2 (disjoint)"
rows; S10's disjoint-arm rows gain the two tags; S11 gains the record
paragraph; every cell carries the platform line if the gate failed.

Branch F (V1 and T1 hit): Section 4.1's "every trained fit stays short to
16,384 rows (8192 for TabICLv2 and Mitra)" becomes "(8192 for Mitra)";
"v2.5 reads -0.08, TabICLv2 -0.10 and Mitra -0.43" gains v3's value; the
Table 1 caption's clause "TabICLv2's 16,384 cell exceeded the
accelerator's memory" is replaced by the platform note or deleted; the
Table 5 notes' same sentence likewise; the abstract's and introduction's
disjoint clauses stand.

Branch B (V1 or T1 miss with a point estimate at or below -1/2 over the
long window): the DH registration's branch-B wording governs (the title
claim's evidential basis and the abstract's first finding are affected);
the number goes to the top of the open-items list the moment it is scored, with
the sentences quoted; the wording is ours.

At the bar (interval contains -1/2, point estimate above): the DH
registration's F-at-the-bar wording, "at the bar" stated for that arm at
every site.

V3 or T2 miss: reported as a disjoint draw or a platform moving a stored
slope by more than 0.05, in Table 5's notes and Appendix D; no
classification word changes. T3 miss: the per-cell platform distance is
printed in the reproducibility statement's platform paragraph and S9.

## Cost cap and deviation policy

Priced from the DH artifacts: v2.5's ten disjoint cells took 71 min on
the MPS at R = 48; v3 is about five times the parameters at half the R;
about 1 h on the NVIDIA A100 for arm A. Arm B: the MPS grid to 8192 took 7.4
min; the 16,384 cell needs about 26 GB of accelerator memory (the reason
the laptop failed); about 20 min in all, 32,768 included. Arm cap: 4 h
each, then the arm ends at the last completed cell, disclosed. No scoring
before an arm's registered cells exist or its gate fires.

## Pre-cell addendum, 2026-09-05 about 08:50 (no cell has run)

Cross-reference, per the 2026-09-05 decision record section 1: the DH
registration's units DH2 (TabICLv2 short over 1024-16,384) and DH7b (the
TabICLv2 32,768 cell) scored UNEVALUABLE under the memory gate on
2026-08-22 and stay unevaluable in the ledger. T1 to T4 above are new
units of this registration, scored on the instance's own complete TabICLv2
disjoint grid; nothing here rescores a unit that already scored. The
ledger gains one registration and its units; the eight unevaluable units
of 2026-09-04 remain eight (plus any this program adds under its own
gates).
