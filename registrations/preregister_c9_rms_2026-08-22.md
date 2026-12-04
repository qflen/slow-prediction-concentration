# Pre-registration: the root-mean-square replace-one exponent for TabICLv2 (priority 6, arm RMS; fenced), 2026-08-22

Filed 2026-08-22, first written 17:30 local (file mtime is the record),
BEFORE any cell. Governing: priority 6 of the schedule
(fenced: runs only if priorities 1-5 are done with schedule to spare);
the 2026-08-22 parent registration section 4 (GO gate: priorities
1-5 done and the closing critique projected no later than 2026-09-05).
The GO decision is recorded in the run log below before the first cell.

## 1. What is asked

Section 3 and Appendix C state the Efron-Stein route: for i.i.d.
support rows and a fixed query, Var f(S) <= (n/2) E[Delta^2] with Delta
the replace-one difference, which is exactly the pair difference
f(S minus i) minus f(S minus j) on n-1 rows; an RMS replace-one
exponent above 1/2 suffices for vanishing support-draw variance. The
stored artifacts (per-query means and maxima of the deletion
statistics) do not determine that exponent, so the paper brackets it
between the mean-type and sup-type statistics and bounds it from
above by 1/2 - s from the measured spread slope s (0.78 on higgs, 0.87
on magic for TabICLv2). This arm records the deletion matrices
themselves and computes the RMS exponent directly for the one model
whose exact-supremum rerun is cheap (TabICLv2, about 1.2 h on the MPS
for both datasets in the ask-2 record: 0.69 h higgs, 0.52 h magic).

## 2. Protocol (the ask-2 exact-supremum protocol, unchanged, plus storage)

- Runner: scripts/exp/influence_decay.py --dataset {higgs, magic} --ns
  64 128 256 512 --k 512 --n-query 50 --seeds 0 1 2 3 4 5 --store-matrix
  (commit be38432: the raw per-deletion margin and probability matrices,
  the base margins, the deleted-row and support indices per cell, as
  <out>_mats/n<n>_s<seed>.npz). k = 512 caps at k = n, so every cell is
  the exact supremum over all n deletions, exactly as ask-2's
  ask2_exact_tabicl_{higgs,magic} cells; TabICLv2 default checkpoint,
  single estimator, MPS (the ask-2 device-consistency gate passed at
  1e-3 on 2026-08-09; the scorer's reproduction gate below re-checks
  the statistics cell by cell).
- Reproduction gate (halt, not a unit): every cell's Q_pair and
  Q_pair_max on both scales must match the stored ask-2 artifact
  (scripts/exp/ask2_exact_tabicl_{higgs,magic}.json, same seeds and
  protocol) to a relative 1e-6; a mismatch halts scoring and is
  diagnosed before any number is printed.
- Statistics (scorer scripts/exp/rms_score.py, committed before the
  first cell), per cell from the stored matrices: Q_pair_rms = the
  query mean of sqrt(mean over pairs i < j of (m_i - m_j)^2) on the
  margin scale and, from the probability matrices, Q_pair_rms_p; also
  the global RMS (the square root of the mean over pairs and queries)
  as a secondary. Exponents alpha_rms and alpha_rms_p: the negated
  per-seed OLS slope of log Q on log n over 64-512, mean and SE over
  six seeds, t against 1/2 from unrounded fits; the production
  convention of Table 1. For comparison the same fits of Q_pair and
  Q_pair_max (k = n) on both scales are recomputed from the matrices.
- Cost: about 1.2-1.5 h MPS. Gate: a cell exceeding 30 min ends the arm
  at the last completed cell (disclosed); the arm stopped at 3 h.

## 3. Units (priors before any cell)

- R1 (ordering): on each dataset and each scale, alpha_rms lies between
  the mean-type alpha(Q_pair) and the sup-type alpha(Q_pair_max) at
  k = n (four orderings; one unit; prior 75%).
- R2 (magic, theorem scale): alpha_rms_p on magic is above 1/2 at 3 SE
  (prior 60%; the mean-type k = n value is 0.98, the sup-type 0.33).
- R3 (higgs, theorem scale): alpha_rms_p on higgs is above 1/2 at 3 SE
  (prior 55%; mean-type 1.01, sup-type 0.55).
- R4 (the bound read backwards): alpha_rms_p does not exceed the cap the
  measured spread slope allows, 0.78 on higgs and 0.87 on magic (the
  paper's Appendix D sentence), on both datasets (prior 70%).
- R5 (margin-to-probability transfer): alpha_rms_p >= alpha_rms - 0.10
  on both datasets (the sigmoid's Lipschitz transfer runs from margin to
  probability; the link term of Section 3 moves exponents by up to 0.17
  on this model's other statistics; prior 65%).

## 4. Outcome mapping (pre-worded; the registered wording binds)

Every branch: Table tab:exactsup gains an RMS column (both scales) for
the two TabICLv2 rows; Appendix C's Efron-Stein paragraph gains the
measured values; the claims table gains the RMS row; the ledger in
words and digits at both sites; every miss reported in place.

- R2 and R3 hit: Section 3 gains one sentence: "For TabICLv2 the
  root-mean-square replace-one exponent, computed from the full
  deletion matrices at k = n, reads <alpha_rms_p higgs> and <magic> on
  the probability scale, above 1/2 at <t> SE, so the Efron-Stein
  sufficient condition for vanishing support-draw variance is met on
  the measured window for that model"; Section 4.3's Efron-Stein
  sentence is updated from "which the stored statistics do not
  determine" to "which the stored matrices determine for TabICLv2
  (<values>), with the other models' RMS exponents unrecorded"; the
  4.1 bound sentence keeps the cap and adds that the measured RMS
  exponent sits under it (if R4 hits).
- R2 or R3 misses (an RMS exponent at or below 1/2, or unclassified):
  Section 3's sentence reads "...reads <values>, <classification>, so
  the sufficient condition is not established on the measured window
  even for the model whose mean-type exponent is near 1"; the paper's
  bracket sentence stays, stated as measured.
- R1 miss: the ordering sentence ("the RMS exponent lies between the
  mean-type and sup-type statistics") is withdrawn at every site and
  replaced by the measured ordering.
- R4 miss: Appendix D's cap sentence gains "the measured RMS exponent
  exceeds the cap on <dataset>, so the finite-window reading of the
  bound fails there" and Section 4.1's bound sentence is scoped to the
  dataset where it holds.
- R5 miss: reported in Appendix C beside the link-term analysis.

## 5. GO gate and queue

Runs on the MPS after arm VE's v2.5 cells (run_sa_ve.sh ve_v25) complete,
i.e. strictly after priorities 2 and 4's MPS work; scored the same day
the arm completes; manifests per dataset; scripts/exp/run_rms.sh
committed before the first cell.

## Run log (clock times from `date` and file mtimes)
- 17:31:51 rms_score.py and run_rms.sh committed (52a2251) before any
  cell; 17:32 GO decision: priorities 1-5 are done or running with
  schedule to spare (the closing critique is projected for 2026-08-23,
  thirteen days before the 2026-09-05 limit), so the arm is queued
  behind VE's v2.5 cells on the MPS (run_c9_chain.sh mps).

## RESULTS (queue 19:13:06-20:30:20 local: higgs 2740 s, magic 1894 s, MPS; scored 20:31 by rms_score.py 52a2251; scripts/exp/rms_score.json; reproduction gate PASSED at 1e-6 on Q_pair and Q_pair_max, both scales, all 48 cells against the ask-2 artifacts; two run directories manifested)

Exponents over 64-512 (negated per-seed OLS, six seeds, t against 1/2):
- higgs: alpha_rms 0.962 (0.056, t +8.2) margin, 0.978 (0.044, t +11.0)
  probability; mean-type 1.009 / 1.025; sup-type at k = n 0.552 / 0.563;
  global-RMS secondary 0.968 / 0.976.
- magic: alpha_rms 0.829 (0.045, t +7.4) margin, 1.045 (0.037, t +14.7)
  probability; mean-type 0.981 / 1.185; sup-type 0.331 / 0.541;
  global-RMS 0.823 / 0.962.

Units: R1 HIT (the RMS exponent lies between the mean-type and sup-type
on both datasets and both scales); R2 HIT (magic +14.7 SE above 1/2);
R3 HIT (higgs +11.0 SE); R4 MISS (the measured alpha_rms_p, 0.978 and
1.045, EXCEEDS the backwards caps 1/2 - s = 0.78 and 0.87 on BOTH
datasets: the finite-window "read backwards" inference from the spread
slope to a cap on the RMS exponent fails everywhere it was stated);
R5 HIT (the probability-scale exponent is not below the margin one by
more than 0.10; it is higher on both datasets). 4 HIT / 1 MISS.

POST-HOC DESCRIPTIVE (disclosed; explains the R4 miss, decides no
registered word): the Efron-Stein LEVEL check, never run before this work (a singleton objection), computed from the stored matrices
and the stored spread levels: sqrt((n-1)/2) x Delta_rms_p against the
measured per-support probability SD at the same n. The inequality
holds at every cell with slack 2.1x -> 1.6x (higgs, 64 -> 512) and
1.6x -> 1.2x (magic; 1.00x at n = 256, parity within the two
instruments' different query sets: the spread uses the first 50
held-out rows unfiltered, the deletion arm 50 clean-correct queries).
The slack SHRINKS with n because the bound's rate (n^{1/2 - alpha_rms},
about n^{-0.5}) is steeper than the measured spread's (-0.28, -0.37):
over this window the bound is loose in level, so its fitted-rate
"backwards cap" was never binding, which is why R4's prediction (a
registered formalization of the paper's own App D sentence) failed.
Consequence per the registered mapping: the cap sentences are
withdrawn at every site (they hold on neither dataset) and replaced by
the measured statement; the sufficient-condition sentence (R2/R3 hit
branch) enters Section 3; Table tab:exactsup gains the RMS columns;
App C/D carry the exponents and the level check; the claims table
gains the row; ledger 195 + 5 units, 59 + 1 misses.
