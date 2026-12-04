# Pre-registration RH11: TabPFN v3 at the exact supremum on higgs, both configurations

Written 2026-09-05, before any cell ran (the 2026-09-05 registrations; the schedule's
first unranked extra, taken because both instance GPUs went idle at 14:05 with budget left
of 80). Scorer entries (rh_inf_score.py batch rh11) committed before the first cell.

## Arms (the 2026-09 platform; the D5/D6 protocol on higgs)

- V1: rh-v3-exact-higgs, shipped v3 (default checkpoint, fingerprint on), higgs, k = n,
  scheme B position-clean, n in {64, 128, 256, 512}, seeds 0 to 5, 50 queries, stored
  matrices; instance 1's GPU.
- V2: rh-v3A-exact-higgs, supported v3 (FINGERPRINT_FEATURE off, --t9-arm A), same grid and
  seeds, stored matrices; instance 2's GPU.
Timeout 10800 s per arm; a capped arm is scored on its completed cells with the window stated.

## Units (scored by the committed scorer; three-way priors sum to one)

- E12: shipped v3 higgs alpha(Q_pair_max) at k = n, full window, three-way at 3 SE: below .60,
  unclassified .35, above .05 (the shipped v2.5 reads 0.06 below on higgs; the shipped v3 k = 32
  sampled maximum reads 0.337, t -2.1).
- E13: supported v3 higgs alpha(Q_pair) at k = n three-way: unclassified .55, above .35,
  below .10 (its k = 32 twin reads 0.536, t +0.3).
- E14a, E14b: k-invariance of alpha(Q_pair), |alpha_exact - alpha_k32| <= 0.05, against D1
  (shipped) and D2 (supported), both on the platform; prior .85 each.
- E15: shipped v3 higgs alpha(Q_pair_max) at k = n on the registered two-point window below at
  3 SE (prior .55).
- E16: both arms complete (24 rows, k = n on every row, matrices reproduce the JSON at 1e-6).
Descriptive, not units: Q_pair_rms on both arms (Table 11's RMS column), the paired
exact-minus-sampled deltas, the two-point fits.

## Where the cells print

Table 2's v3 rows, exact-supremum higgs cells (marked p); Table 11 two v3 higgs rows (k = 32
cells the platform's D1/D2 values, marked, since no laptop production arm exists for v3 on
higgs at k = 32; k = n and RMS cells the platform's); S10, S11; the c18 sentence "only TabICLv2
on higgs sits at it" gains whatever these arms read; the recompute's gate 5 counts move by four
fits and the Holm family by the arms' cuts.
