# Pre-registration: RH7, the exact-supremum arms rerun with stored deletion matrices, so Table 11's root-mean-square column fills (the 2026-09-05 registrations, priority 7)

Date 2026-09-05. Status: registered before any cell runs. Author: the authors, executing priority 7 of the 2026-09-05 schedule: "rerun the exact-supremum arms with
--store-matrix so the deletion matrices exist and the column fills".
Governing protocols, unchanged: preregister_c9_rms_2026-08-22.md (arm
RMS: the statistic Q_pair_rms, its scorer conventions and its
reproduction gate), preregister_asks_1_4_2026-08-09.md ask 2 (the exact
supremum, position-clean scheme B), preregister_a4c_v25A_exact_higgs_2026-09-04.md,
preregister_c7_closures_2026-08-18.md arm D, preregister_c5_mitra_exact_2026-08-11.md
(the 64-256 window) and preregister_a4a_kn_refit_2026-09-04.md.

Runner changes committed before any cell (2026-09-05, commits 7fdf4b4
and e0c395b): --store-matrix in influence_decay_tabpfn.py,
influence_decay_tabfm.py, influence_decay_mitra.py and
influence_decay_refit.py, each writing D, DP, base, basep, ki, si, sel
(and, for the position-clean TabPFN scheme, Dclean and DPclean) per cell
as influence_decay.py's arm RMS does; no statistic changes when the flag
is off, and none when it is on.

## Protocol (fixed now)

Every arm is the stored arm's protocol with --store-matrix added:

| arm | tag | stored arm reproduced | runner and flags | machine |
|---|---|---|---|---|
| R1 | rh-v25-exact-higgs-rms | ask2-exact-v25-higgs | influence_decay_tabpfn.py --dataset higgs --ns 64 128 256 512 --k 512 --n-query 50 --seeds 0 1 2 3 4 5 --position-clean --device cuda | instance NVIDIA A100 |
| R2 | rh-v25-exact-magic-rms | ask2-exact-v25-magic | the same, --dataset magic | instance |
| R3 | rh-v25A-exact-magic-rms | ask2-exact-v25A-magic | the same, --dataset magic --t9-arm A | instance |
| R4 | rh-v25A-exact-higgs-rms | a4c-exact-v25A-higgs | the same, --dataset higgs --t9-arm A | instance |
| R5 | rh-tabfm-exact-magic-rms | c7-exact-tabfm-magic | influence_decay_tabfm.py --dataset magic --ns 64 128 256 512 --k 512 --n-query 50 --seeds 0 1 2 3 4 5 --device cuda | instance |
| R6 | rh-mitra-exact-magic-rms | mex1-mitra-magic | influence_decay_mitra.py --dataset magic --ns 64 128 256 --k 512 --n-query 50 --seeds 0 1 2 3 4 5 --deterministic | instance CPU, OMP_NUM_THREADS=8 |
| R7 | rh-refit-kn-higgs-rms | kn-refit-higgs | influence_decay_refit.py --models logreg knn --dataset higgs --ns 64 128 256 512 --k 512 --n-query 50 --seeds 0 1 2 3 4 5 | laptop CPU (the A4(a) machine) |
| R8 | rh-refit-kn-magic-rms | kn-refit-magic | the same, --dataset magic | laptop CPU |

The TabICLv2 rows already carry their RMS from rms-tabicl-* and are not
rerun. The v3 exact-supremum arms of RH3 store their matrices under that
registration. Outputs scripts/exp/rh_<arm>.json with logs and matrices
under rh_<arm>_mats/, manifested. Queues: scripts/queues/run_rh7.sh (gpu and
cpu queues) and scripts/exp/run_rh7_refit.sh (laptop). Scorer:
rh_inf_score.py batch rh7, entries committed before any cell.

## Statistics (fixed now)

Per arm: the ask-2 fits (negated per-seed OLS slope of log stat on log n
over the arm's window, mean and SE over six seeds, t against 1/2, |t| >=
3 classifies) for Q_pair_max, Q_pair, Q_max, Q_mean on both scales, and
Q_pair_rms on both scales from the stored matrices by rms_score.py's
cell_stats verbatim (the query mean of the per-query root mean square
over pairs of deleted-row margins), with the matrices' Q_pair and
Q_pair_max refit as the check that the matrices belong to the JSON
statistics (relative 1e-6, halt).

Reproduction of the stored arm (the RMS registration's gate, applied per
arm): every cell's Q_pair, Q_pair_max and their probability twins
compared to the stored arm's JSON at relative 1e-6. A same-machine arm
(R7, R8) must pass or the scorer halts. An instance arm that fails is a
platform difference, not a protocol error: the report prints the fitted
alphas of the rerun beside the stored arm's with t9_score.py's z and the
per-cell relative distances, and the RMS value is still the rerun's
measurement.

## Predictions (honest priors, decided now; 16 units)

The root-mean-square exponent lies between the pair-mean and pair-max
exponents in the one measured case (TabICLv2: 0.96 and 0.83 between 1.01
and 0.55, 0.98 and 0.33). Three-way at 3 SE, margin scale, on the arm's
window, from the stored k = n values of the two neighbours:

- G1 (R1, v2.5 shipped higgs; neighbours 0.06 at -4.4 and 0.37 at -1.0):
  below 0.55, unclassified 0.40, above 0.05.
- G2 (R2, v2.5 shipped magic; 0.03 at -21.2 and 0.27 at -5.5): below
  0.90, unclassified 0.09, above 0.01.
- G3 (R3, v2.5 supported magic; 0.22 at -5.0 and 0.80 at +4.7):
  unclassified 0.55, above 0.30, below 0.15.
- G4 (R4, v2.5 supported higgs; 0.22 at -2.0 and 0.56 at +0.4):
  unclassified 0.70, below 0.20, above 0.10.
- G5 (R5, TabFM magic; 0.31 at -3.4 and 0.75 at +3.2): unclassified 0.55,
  above 0.30, below 0.15.
- G6 (R6, Mitra magic, 64-256; 0.13 at -4.5 and 0.75 at +7.3):
  unclassified 0.50, above 0.30, below 0.20.
- G7 (R7, logistic regression higgs; 1.09 at +27 and 1.23 at +43): above
  0.95, unclassified 0.05.
- G8 (R8, logistic regression magic; 0.65 at +1.9 and 0.95 at +16): above
  0.65, unclassified 0.35.
- G9 (R7, 5-NN higgs; -0.17 at -10.5 and 0.86 at +2.5): unclassified
  0.50, below 0.35, above 0.15.
- G10 (R8, 5-NN magic; 0.15 at -3.6 and 1.21 at +8.0): unclassified 0.45,
  above 0.35, below 0.20.
- G11 to G16: reproduction of the stored arm at relative 1e-6 on every
  cell's Q_pair and Q_pair_max, both scales: R7 and R8 prior 0.95 each
  (same machine, deterministic refits); R1 to R6 prior 0.25 each (the
  platform question; a miss is printed as the z and the per-cell
  distances, never explained away).

Descriptives: Q_pair_rms on the probability scale for every arm; the
global root mean square (over pairs and queries) beside the per-query
mean, as rms_score.py prints it.

## Outcome mapping, binding wording (decided now)

Table 11's Q_pair_rms column: for an arm that reproduces its stored row
at 1e-6 (R7, R8 expected; any instance arm that does), the cell fills in the
existing row with its t. For an instance arm that does not reproduce, the
report prints the rerun's full row (Q_pair_max and Q_pair at k = n, and
Q_pair_rms, all from the instance) beside the stored MPS row with the z, and
we decide between a footnoted RMS cell in the stored row and a
separate instance row, the schedule's rule that no arm mixes machines within a
row deciding the default (separate row, platform-lined). The caption's
"the other arms' matrices are unrecorded" becomes "matrices stored by
the 2026-09 reruns (supplement S11)" or, if the instance rows print
separately, names them. The v3 rows of RH3 fill their RMS cells from
their own matrices.

Section 3's clause "the root-mean-square exponent between the two
statistics certifies vanishing variance where it exceeds the boundary
(Section 3; TabICLv2 in Table 11)" and Section 4.4's echo: on G7 HIT
(logistic regression higgs above at 3 SE) the parenthetical names the
refit anchor beside TabICLv2, in our voice; on any other arm
classifying above, that arm joins; on a below-classification for a
shipped TabPFN arm (G1, G2 modal), the Efron-Stein condition is stated as
not met for that arm, a new sentence for us, since the paper
prints the RMS as a certificate and nowhere says which arms fail it. The
supplement's claims table (S12) gains the RMS rows. The Holm family:
Q_pair_rms is a new statistic; its cuts with a printed signed t enter
mult_score.py as an "rms" group (the two TabICLv2 cuts already printed
join it), and the 106 and 22 are recomputed, never edited.

## Cost cap and deviation policy

Priced from the artifacts: the v2.5 exact arms took 42 and 45 min on the
MPS; about 30 min each on the NVIDIA A100 (four arms); TabFM magic 632 s per
cell at n = 512 on the MPS, about 1 h on the instance; Mitra magic 64-256
about 3.5 h of CPU (mex1); the refit arms about a minute each on the
laptop. Caps: 3 h per instance GPU arm, 6 h for the Mitra arm, 30 min per
refit arm. A capped arm is scored on its completed cells with the
window stated. No scoring before an arm's cells exist or its cap fires.
