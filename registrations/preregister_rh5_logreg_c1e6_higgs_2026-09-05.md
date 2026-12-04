# Pre-registration: RH5, the unregularized logistic-regression anchor on higgs, shipped draws and disjoint draws (the 2026-09-05 registrations, priority 5)

Date 2026-09-05. Status: registered before any cell runs. Author: the authors, executing priority 5 of the 2026-09-05 schedule: Table 1's two "---" pairs in the row
"logreg (refit, C = 10^6)", the higgs shipped-window cells and the higgs
disjoint cells. Governing protocols, unchanged: preregister_c10_magic_anchor_2026-08-23.md
(arm MA: variance_vs_n.py --model classical --classical logreg --logreg-c
1e6, max_iter 5000, on the stored draws), preregister_c8_classical_spread_2026-08-22.md
(arm CA: the classical anchors on the production higgs draws, ns 64 to
8192, R = 48) and preregister_c9_disjoint_higgs_2026-08-22.md (arm DH: the
disjoint grid, logreg to 65,536).

Machine: the laptop's CPU. These are order-invariant scikit-learn refits
that take minutes, and every other logistic-regression row of Tables 1, 4
and 5 was computed on this machine, so the new cells carry no platform
line and mix no machines within their rows.

## Protocol (fixed now)

Arm A, shipped draws (tag rh-logreg-c1e6-higgs): variance_vs_n.py
--model classical --classical logreg --logreg-c 1e6 --dataset higgs --ns
64 128 256 512 1024 2048 4096 8192 --reps 48 --n-query 50 --store-probs,
the CA grid; draws seeded 10_000 + r over the 40,000-row higgs training
pool, so the support indices EQUAL ca_logreg_higgs.json's per cell (the
scorer halts on inequality, the MA rule).

Arm B, disjoint draws (tag rh-logreg-c1e6-dh-higgs): the same
configuration with --dataset higgs_full --disjoint, one n per invocation
as run_dh.sh: ns 64 to 32,768 at R = 48 and 65,536 at R = 24, order-reps
8 (order-invariant; the floors read zero); support indices EQUAL
dh_logreg_higgs.json's per cell (halt on inequality).

Outputs scripts/exp/rh_logreg_c1e6_higgs.json and
scripts/exp/rh_logreg_c1e6_dh_higgs.json, manifested. Queue:
scripts/exp/run_rh5.sh (echoes this file's sha256 and the git HEAD).
Scorer: rh_spread_score.py, entries added before the cells.

## Statistics (fixed now)

The K10 slope over the unconfounded cells of each window (every cell is
unconfounded for a refit: the floors are zero), the paired
support-resampled 95 percent interval (independent per-cell resampling
where R differs, the DH convention), P(attain), local slopes. Windows:
shipped 64-1024; extension 1024-8192 (arm A: descriptive, the overlapping
extension whose finite-pool correction Table 4 prints for the default
penalty); disjoint 64-1024, 1024-8192, 1024-16,384 and 1024-65,536 (arm
B). Vocabulary as Appendix S.

## Predictions (honest priors, decided now; 4 units)

- L1: arm A attains at the point on the shipped window (slope <= -1/2).
  Prior 0.85 (the default penalty reads -0.52 there; on magic removing
  the penalty moved -0.45 to -0.57).
- L2: arm A is resolved on the shipped window (interval entirely at or
  below -1/2). Prior 0.50 (the default's interval [-0.54, -0.50] touches
  the bar).
- L3: arm B attains at the point over 1024-16,384. Prior 0.85 (the
  default reads -0.506 there).
- L4: arm B is resolved over 1024-65,536. Prior 0.80 (the default reads
  -0.518 [-0.53, -0.51], resolved).

Descriptives: both arms' other windows; the per-window difference from
the default penalty's slope (from ca_logreg_higgs.json and
dh_logreg_higgs.json, refit here by the same code, not quoted).

## Outcome mapping, binding wording (decided now)

Either branch: Table 1's row "logreg (refit, C = 10^6)" fills its higgs
cells (shipped: the 64-1024 slope and interval; disjoint: the
1024-16,384 slope and interval, the row's convention for the disjoint
columns); Table 4 gains "logreg (refit, C = 10^6) & higgs" rows for the
shipped and extension windows; Table 5 gains the disjoint rows at the
default row's windows; S10's Table 1 and Section 4.1 rows gain the two
tags; S11 the record paragraph; the ledger totals are recomputed.

L1 and L3 HIT: Section 4.1's anchor sentence, "logistic regression, the
parametric reference, reaches the rate on higgs in-window with its
interval containing -1/2 (-0.52 ...)", gains the unregularized reading
in our voice ("and at C = 10^6 reads <value>"); "Logistic
regression on the same draws reads -0.51 there and -0.52, its interval
below -1/2, over 1024-65,536" likewise. Nothing else moves: the anchor
attains under the default penalty already, so the cells add a second
configuration, not a new classification.

L1 MISS (the unregularized refit short at the point on higgs): reported
as measured in Table 1 and the 4.1 sentence ("unregularized, -X, short"),
a fact about the penalty's direction on higgs; the default's attainment
stands as the anchor. L2 or L4 MISS: "at the bar" stated for that
window, as the default's shipped-window reading already is. Any miss
goes into the Table 4 notes beside the magic anchor's readings.

## Cost cap and deviation policy

The CA logreg higgs arm ran in minutes; the DH logreg arm in 25 s of CPU
for eleven cells. Cap: 30 minutes per arm; a cell past 600 s ends the
arm at the last completed n, disclosed. No scoring before both arms'
registered cells exist or the cap fires.
