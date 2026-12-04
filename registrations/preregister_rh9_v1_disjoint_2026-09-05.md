# Pre-registration: RH9, TabPFN v1 on the disjoint higgs arm, past its pretraining cap (the 2026-09-05 registrations, priority 9)

Date 2026-09-05. Status: registered before any cell runs; the cells run on
the cloud platform instance's CPU (v1's package, tabpfn 0.1.8 with torch 2.5.1, runs on
CPU as every v1 arm did) after the platform gate of the 2026-09-05 registrations
section 3 has been recorded. Author: the authors, executing priority 9 of the 2026-09-05 schedule:
Table 1's "--" cells for TabPFN v1 on the disjoint higgs columns.
Governing protocols, unchanged in their draws and statistics:
preregister_c9_disjoint_higgs_2026-08-22.md (arm DH) and the v1 arm's
registrations, preregister_asks_1_4_2026-08-09.md ask 1 and its amendment
(the spread mode of tabpfn_v1_arms.py, R = 48, order-reps 8, the cells past
1024 disclosed as beyond v1's 1023-row pretraining cap).

Runner change committed before any cell (2026-09-05): tabpfn_v1_arms.py's
spread mode gains --disjoint, which draws the R supports at each n
pairwise disjoint over the exported DH pool with the same
draw_disjoint_supports of scripts/exp/_draws.py that the other three
disjoint runners import (seeds 10_000 + r; draw 0 coincides with the
overlapping convention's draw 0) and uses draw 0's support for the order
floor; export_v1_data.py --higgs-full exports the pool (ticp/data/higgs_full.py,
3,440,379 rows, the unchanged 10,000-row test split) as float64 so the v1
venv, which cannot read the parquet cache, draws over exactly the rows the
other arms drew over (the export's sha256 is printed and recorded).

## Protocol (fixed now)

Arm rh-v1-dh-higgs: tabpfn_v1_arms.py --mode spread --dataset higgs
--disjoint --n-query 50 --order-reps 8, one n per invocation as run_dh.sh:
64 to 8192 at R = 48 and 16,384 at R = 24 (v2.5's DH grid, since v1's
production R is 48); the conditional 32,768 cell at R = 16 with 4
permutations if the 16,384 cell completed in under 2 h. Gates: 2 h per
cell, an out-of-memory failure ends the arm at the last completed n. CPU,
device="cpu", N_ensemble_configurations=1, seed 0, overwrite_warning=True
above the cap (the amendment's convention). Output
scripts/exp/rh_v1_dh_higgs.json (merged per n), manifested as
runs/<stamp>_rh-v1-dh-higgs. Queue: scripts/queues/run_rh9.sh. Scorer:
rh_spread_score.py, entry committed before any cell.

Disclosure, fixed now: every cell above 1024 rows runs past v1's
pretraining cap (1023 rows), as the amendment arms to 8192 did and as
Table 4's v1 (ext.) rows disclose; the Section 4.1 reading of Nagler's
testbed (v1 on his simulated design) does not rest on these cells.

## Statistics (fixed now)

The DH statistics: the K10 slope over unconfounded cells, the
support-resampled interval (independent per-cell resampling where R
differs), P(attain), local slopes; windows shipped 64-1024, extension
1024-8192, long 1024-16,384, ext32 1024-32,768 where the cell exists.

## Predictions (honest priors, decided now; 5 units)

- U1: v1 short over 1024-16,384. Prior 0.55 (its overlapping extension to
  8192 reads -0.42 as measured and -0.36 corrected, the steepest trained
  higgs extension; the disjoint draws removed a further 0.065 from
  v2.5's).
- U2: v1 short over 1024-8192. Prior 0.60.
- U3: v1's disjoint shipped-window slope within 0.05 of the stored -0.07.
  Prior 0.60.
- U4: the 32,768 cell, if run: v1 short over 1024-32,768. Prior 0.50;
  unevaluable if not run.
- U5: every cell unconfounded (V >= 3F). Prior 0.95 (v1's floors read
  zero at float level).

## Outcome mapping, binding wording (decided now)

Either branch: Table 1's v1 disjoint cells fill (the 1024-16,384 window)
with a dagger and a caption clause for the cap, Table 5 gains the v1 rows
(R per row), Table 8 gains a v1 (disjoint) row, S10's disjoint-arm rows
gain the tag, S11 the record paragraph with the cap disclosure, the ledger
totals recomputed; the platform line of the gate's tier applies, with the
CPU noted (x86 Linux against the laptop's CPU).

U1 HIT: Section 4.1's "every trained fit stays short to 16,384 rows (8192
for TabICLv2 and Mitra)" gains v1 in its denominator and the sentence
stays true. U1 MISS with a point estimate at or below -1/2: the DH
registration's branch B governs for v1, with the cap disclosure beside
it (a beyond-spec checkpoint attaining is a different fact from a shipped
one attaining, and the wording is ours); to the top
of the open-items list the moment it is scored. At the bar: the F-at-the-bar
wording. U3 miss: reported in Table 5's notes.

## Cost cap and deviation policy

Priced from the amendment arm: v1 on the laptop's CPU took 358 s for the
8192 cell at R = 48 (about 7 s per fit); attention is quadratic in n, so
16,384 is about 30 s per fit (about 15 min at R = 24) and 32,768 about
2 min per fit (about 40 min at R = 16); about 1.5 to 2 h in all on the
instance's CPU (OMP_NUM_THREADS=8). Caps: the DH gates; 4 h for the arm. A
capped arm is scored on its completed cells, disclosed.
