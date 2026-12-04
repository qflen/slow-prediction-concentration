# Pre-registration: A4(c), the supported configuration (fingerprint off) at the exact supremum on higgs

Date 2026-09-04. Status: registered before any cell runs; launched only
after A4(a) and A4(b) complete. Author: the authors, executing the optional item of
the 2026-09-04 run record: the one empty primary cell of the recomposed Table 2
(the 2026-09-04 Table 2 recomposition), TabPFN v2.5 with FINGERPRINT_FEATURE=False
at k = n on higgs. Wall-clock stated before launch: 45 to 60 minutes MPS
(the shipped higgs rerun took 42 minutes, the supported magic rerun 45).

## Protocol (fixed now)

Identical to ask2-exact-v25A-magic (preregister_asks_1_4_2026-08-09.md,
ask 2, rider arm) with the dataset changed: runner
scripts/exp/influence_decay_tabpfn.py, UNCHANGED, --dataset higgs --ns 64
128 256 512 --k 512 --n-query 50 --seeds 0 1 2 3 4 5 --position-clean
--device mps --t9-arm A, default v2.5 checkpoint, n_estimators 1, package
8.2.0. k = 512 clamps to k = n at every cell: the exact maximum over all n
single-row deletions under the position-clean scheme B (two calls per
row). The arm-A gates (exact repeat determinism; nonzero effect against
the unmodified configuration) halt the run on failure. Output
scripts/exp/a4c_exact_v25A_higgs.json (with log), manifested as
runs/<stamp>_a4c-exact-v25A-higgs. Reference (k = 32) arm, existing:
runs/2026-08-05T0523_t9l-armA-inf-higgs (matched-window fits over 64-512:
alpha(Q_pair_max) 0.535 +/- 0.140, alpha(Q_pair) 0.563 +/- 0.135;
probability scale 0.553 +/- 0.107 and 0.589 +/- 0.108). Scorer:
scripts/exp/a4c_score.py, committed with this file before any cell.
Queue: scripts/exp/run_a4c.sh, which echoes this file's sha256 at launch.

## Statistics (fixed now)

As ask2_score.py: per-seed OLS over the four cells, mean, SE, t against
1/2, classification at |t| >= 3, on Q_pair_max, Q_pair, Q_max, Q_mean and
their probability-scale twins; the paired exact-minus-sampled delta per
statistic against the matched k = 32 arm (same seeds, supports and
queries by construction of the rng stream).

## Predictions (honest priors, decided now; 4 units)

- C1: alpha(Q_pair_max) at k = n on higgs classifies BELOW 1/2 at >= 3 SE
  (the shipped higgs rerun read 0.06 at t = -4.4; every magic rerun of
  every family collapsed below; the supported magic rerun read 0.22).
  Prior 0.60.
- C2: mean-type k-invariance: |alpha_exact(Q_pair) - alpha_sampled(Q_pair)|
  <= 0.05. Prior 0.75.
- C3: alpha(Q_pair) at k = n on higgs has its point estimate at or above
  1/2 (it is 0.56 at k = 32). Prior 0.55.
- C4: both arm-A gates pass (exact repeat determinism; nonzero effect).
  Prior 0.90.

## Outcome mapping, binding wording (decided now; either branch lands)

The cell fills Table 2's empty primary cell whichever way, with its t
value, and the caption's "the supported configuration was not rerun at
k = n on higgs" clause is deleted. C1 HIT: Section 4.4's second reading
extends from "every rerun model on magic sits below 1/2" to "and the
supported v2.5 on higgs (X)", so the supremum-type collapse is stated for
both datasets. C1 MISS with the value at or above the boundary: the higgs
exception joins TabICLv2-higgs (0.55) in that sentence, "only TabICLv2
and the supported v2.5 on higgs sit at the boundary". C2 and C3: reported
in Table 10's caption and the k-invariance sentence; a C2 miss names the
delta. C4 MISS: the arm halts and the cell stays empty, disclosed.

## Cost cap and deviation policy

Cap: 90 minutes wall-clock. If exceeded before the n = 512 cells
complete, the arm is scored on its completed cells over 64-256 with the
window stated (the Mitra descope precedent). Deviations logged in the deviations log and disclosed at scoring; no scoring before the 24 cells
exist or the cap fires.
