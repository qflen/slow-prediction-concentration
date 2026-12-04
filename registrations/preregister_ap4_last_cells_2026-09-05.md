# Pre-registration AP4: the last unrun cells now that credits allow (the 2026-09-06 registrations, arm 4)

Date 2026-09-05 (filing stamp at the end of this file, from `date`; the file's
stat gives the second). Status: registered before any cell runs. Author:
the authors, executing item 2 of the 2026-09-06 schedule. These are the 2026-09-05 registrations extras 12 to
14, left unrun at the 2026-09-05 registrations close against the calendar: Mitra's 16,384
disjoint cell and its copy's, Mitra on magic at the exact supremum at n = 512,
and TabICLv2's full-scope control deletion cells. After them, daggers and
"conf." stay only where the variance floor, not cost, decides.

Governing protocols, unchanged: preregister_c9_disjoint_higgs_2026-08-22.md
arm DH (the disjoint draw and its statistics; the Mitra grid ran to 8192 on
the laptop with two floor permutations from 2048 up, runs/2026-08-22T2129_dh-mitra-higgs);
preregister_rh10_controls_disjoint_2026-09-05.md (the Mitra-shuffled copy on
the disjoint draw to 8192 on the platform, rh-mitra-shuf-dh-higgs);
preregister_c5_mitra_exact_2026-08-11.md (the Mitra exact supremum, mex1: six
seeds, 50 clean-correct queries, k = n, deterministic harness, laptop CPU;
its stage-2 rule descoped n = 512 on cost); preregister_k6_fullshuffle_2026-08-02.md
and preregister_g8_tabicl_shuffle_2026-08-05.md (the full-scope TabICLv2 copy,
scripts/exp/tabicl_v2_shuffled_full.ckpt, whose spread arms ran and whose
deletion cell Appendix G names as unrun); preregister_k11_magic_2026-08-03.md
and preregister_k7_lengthmatched_2026-08-03.md (the k = 32 deletion protocol).

## Protocol (fixed now)

| arm | tag | runner and flags | machine | cells |
|---|---|---|---|---|
| L1 | ap-mitra-dh-higgs (the DH Mitra arm extended) | variance_vs_n.py --model mitra --dataset higgs_full --disjoint --ns 16384 --reps 24 --order-reps 2 --n-query 50 --out scripts/exp/ap_mitra_dh_higgs_n16384.json; the new cell merged with the stored arm's rows (scripts/exp/dh_mitra_higgs.json, byte-identical rows) into scripts/exp/ap_mitra_dh_higgs.json | laptop CPU, OMP_NUM_THREADS=5 (the machine of every other cell of this arm; two Mitra arms share the laptop, L1 and L3, five threads each, stated) | one cell, R = 24, two permutations (the arm's convention from 2048 up) |
| L2 | ap-mitra-shuf-dh-higgs (the copy's arm extended) | variance_vs_n.py --model mitra --state-dict scripts/exp/mitra_shuffled_trunk.safetensors --dataset higgs_full --disjoint --ns 16384 --reps 24 --order-reps 2 --n-query 50; merged with scripts/exp/rh_mitra_shuf_dh_higgs.json's rows into scripts/exp/ap_mitra_shuf_dh_higgs.json | instance CPU (a gated NVIDIA A100 host, the platform the copy's arm ran on; OMP_NUM_THREADS=8) | one cell, R = 24, two permutations |
| L3 | ap-mitra-exact-magic (mex1 extended to 512) | influence_decay_mitra.py --dataset magic --ns 512 --k 512 --n-query 50 --seeds 0 1 2 3 4 5 --deterministic --store-matrix --out scripts/exp/ap_mitra_exact_magic_n512.json; the six new rows merged with mex1's eighteen (runs/2026-08-11T2046_mex1-mitra-magic/metrics.json, byte-identical) into scripts/exp/ap_mitra_exact_magic.json | laptop CPU, OMP_NUM_THREADS=5 (mex1's machine) | n = 512, six seeds, k = 512 clamps to k = n |
| L4a | ap-tabicl-fullshuf-inf-higgs | influence_decay.py --model-path scripts/exp/tabicl_v2_shuffled_full.ckpt --dataset higgs --k 32 --ns 64 128 256 512 --seeds 0 1 2 3 4 5 --n-query 50 | instance GPU (gated) | the K7 protocol on the copy |
| L4b | ap-tabicl-fullshuf-inf-magic | the same, --dataset magic | instance GPU | the K11 protocol on the copy |

Queues: scripts/exp/run_ap_laptop.sh (L1, L3; echoes this file's sha256 and
GIT_HEAD before the first cell) and scripts/queues/run_ap4.sh (L2, L4; echoes the
sha256 and the code SHA). Scorers, committed before any cell: rh_spread_score.py
entries ap-mitra-dh-higgs and ap-mitra-shuf-dh-higgs (the merged arms, the DH
windows); rh_inf_score.py batch ap4 (L3 against the laptop's k13-mitra-magic
arm; L4 on the copy). Manifests: runs/<stamp>_<tag> from the merged JSONs
(the earlier cells' own directories stay the record of those cells).

Machine rule: L1 extends a laptop arm on the laptop and L3 extends a laptop
arm on the laptop, so both stay whole and unmarked; L2 extends a platform arm
on the platform (the host counts as the platform once the registered gate has
run on it and its tier is recorded, the instance-2 precedent) and stays marked p;
L4 is new and marked p. The k-invariance pairing of L3 is against the
laptop's own k13-mitra-magic arm on the same window (one machine); the RMS
column's Mitra magic exponent keeps its 64 to 256 window from the platform's
stored matrices (rh-mitra-exact-magic-rms, marked p), because a
root-mean-square exponent over 64 to 512 would pair laptop matrices at 512
with platform matrices below it; the 512 cell's own RMS prints in the notes
as a laptop descriptive.

## Statistics (fixed now)

L1, L2: the DH statistics on the merged arm (the K10 slope over the
unconfounded cells of each window, independent per-cell support resampling
where R differs, B = 10^4, default_rng(0), P(attain), local slopes); the
windows shipped 64 to 1024, extension 1024 to 8192, long 1024 to 16,384. L3:
the ask-2 conventions over 64 to 512 (negated per-seed OLS slope of log stat
on log n, mean and SE over six seeds, t against 1/2, |t| >= 3 classifies,
both scales), the paired k-invariance delta against k13-mitra-magic on 64 to
512, the registered two-point 256 to 512 fits, the 512 cell's Q_pair_rms from
its matrices with the JSON-reproduction halt at 1e-6. L4: the same
conventions on the copy, and the disagreement check that the copy's base
margins differ from the trained model's on the first cell (the runner logs
the checkpoint path; the scorer compares the copy's n = 64, seed 0 base
margins to the trained arm's k7-higgs-tabicl and k11-magic-tabicl cells and
halts if identical).

## Predictions (honest priors, decided now; 12 units)

- L1a: Mitra short over 1024 to 16,384 (slope > -1/2) (0.55; the stored
  1024 to 8192 window reads -0.43 [-0.48, -0.34] and the 4096 to 8192 octave
  -0.50, so the next octave decides).
- L1b: the support-resampled interval over 1024 to 16,384 three-way against
  -1/2: above 0.30, contains 0.55 (modal), below 0.15.
- L1c: the 16,384 cell unconfounded (V >= 3F) (0.90).
- L2a: the Mitra-shuffled copy attains at the point over 1024 to 16,384 (0.85;
  1024 to 8192 reads -0.595 [-0.81, -0.38]).
- L2b: its interval three-way: below 0.45, contains 0.45, above 0.10 (no
  modal branch; either of the first two is the record).
- L2c: the 16,384 cell unconfounded (0.90).
- L3a: Mitra magic alpha(Q_pair_max) at k = n over 64 to 512 below 1/2 at >= 3
  SE (0.70; 64 to 256 reads 0.126 (0.082), t -4.5).
- L3b: k-invariance |alpha_exact(Q_pair) - alpha_k32(Q_pair)| <= 0.05 over 64
  to 512 against k13-mitra-magic (0.65; over 64 to 256 the delta is 0.04:
  0.750 against 0.789; k13's 64 to 512 value is 0.777 (0.061)).
- L3c: the 512 cell complete: six rows, k = 512, matrices reproducing the
  JSON statistics at 1e-6 (0.80).
- L4a: the full-shuffled TabICLv2 copy's alpha(Q_mean) above 1/2 at >= 3 SE on
  both datasets (0.75; the trunk-shuffled copy reads 0.978 (0.045) on higgs
  and 1.033 (0.051) on magic, Table 18, signed -0.978 and -1.033).
- L4b: alpha(Q_pair) above 1/2 at >= 3 SE on both datasets (0.70).
- L4c: both L4 arms complete (24 rows each, the disagreement check passed)
  (0.90).

Descriptives: L1's and L2's levels at 16,384 beside the trained and copy
levels at 8192 (the copy's spread at 16,384 in absolute terms, for the
label-blind reading); L3's probability-scale twins and its RMS at 512; L4's
probability-scale fits and both-window values; the label-blind check on L4
(the copy's clean-correct selection rate and base-margin magnitude per cell).

## Outcome mapping, binding wording (decided now)

L1 either branch: Table 1's Mitra disjoint cells lose the dagger and print the
1024 to 16,384 slope and interval (unmarked, laptop); Table 5's Mitra row
gains the long window; Table 1's caption drops "the Mitra ... grids ending
there" for the trained Mitra; Section 4.1's "every trained fit stays short to
16,384 rows (8192 for Mitra)" becomes true without the parenthesis on L1a HIT,
and on L1a MISS (Mitra attaining at the point over the long window) the
sentence and the abstract's "no trained checkpoint reaches the rate" are
FALSE for Mitra on that window and go to the top of the open-items list the moment
scored, with the value and interval (a MISS with the interval containing
-1/2 is "at the bar", stated so). L2 either branch: Table 1's Mitra-copy
disjoint cells lose the dagger (marked p); the notes to Table 5 state the
window. L3 either branch: Table 2's Mitra magic exact-supremum cell and Table
11's Mitra magic row print the 64 to 512 window (the k = 32 column recomputed
on the matched window), both captions lose the magic cost-descope clause;
L3a MISS goes to the open-items list with the value and t (Section 4.4's "every model on
magic sits below 1/2 at the exact supremum" would be FALSE for Mitra). L4
either branch: Table 18's two "not run" cells fill (marked p), Appendix G's
"its deletion cell is unrun" clause is deleted and the exponent printed; a
copy whose deletion exponent sits below 1/2 (L4a MISS with a below
classification) is stated as measured beside its label-blind reading. S10
rows, S11 paragraphs, the ledger recomputed; the Holm family unchanged (A3,
A9), the new cuts disclosed in the unmapped list.

## Cost cap and deviation policy

L1: the 8192 cell took 7283 s on the laptop (R = 24, two permutations), and
the arm's cost triples per doubling, so about 22,000 s; cap 10 h (36,000 s).
L2: the copy's 8192 cell took 13,012 s on the platform; about 39,000 s; cap
14 h (50,400 s). L3: mex1's rule projects 6 x 514 x 2.0 x s_256 with s_256 =
7.08 s per call, 43,700 s; cap 14 h (50,400 s); a cap fires the arm's
registered branch: the 512 cell's complete seeds are dropped (a cell needs all
six), the window stays 64 to 256 and the descope clause stays, disclosed. L4:
minutes; cap 1 h per arm. Two Mitra arms (L1, L3) share the laptop at five
threads each; the deterministic harness does not depend on the thread count
(RH4, RH4b). No scoring before an arm's registered cells exist or its cap
fires (the scorers' finished-arm guard).

## Filing stamp

Filed 2026-09-06T00:07:19 local time (this line appended by `date` at filing; the file's stat carries the same second). No cell of this registration has run at this time.
