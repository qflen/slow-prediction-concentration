# Pre-registration: RH1, the TabPFN v3 support-draw spread on magic (the 2026-09-05 registrations, priority 1)

Date 2026-09-05. Status: registered before any cell runs. Author: the authors, executing priority 1 of the 2026-09-05 schedule on our decision of 2026-09-05 to
fill every run hole unrun for cost or scheduling. The classification the
arm answers is the 2026-09-05 registrations section 1: Table 1's only empty
cell under the sentence "In the shipped window, no trained model reaches
the rate on higgs or magic" is TabPFN v3 on magic. Wall-clock stated
before launch: about two minutes on the laptop's MPS (the v3 higgs arm's
five cells took 13 to 16 s each).

Machine: the laptop's MPS, not the instance, because (a) it is the fastest
machine to a result and the schedule says to run this arm on whatever is
fastest, and (b) every other Table 1 arm ran on this laptop (MPS or CPU),
so the headline cell carries no platform line and mixes no machines
within the table's v3 row (the v3 higgs cell is MPS).

## Protocol (fixed now)

Identical to ask4-v3-higgs-var (preregister_asks_1_4_2026-08-09.md, ask 4,
the exploratory v3 arm) with the dataset changed: runner
scripts/exp/k10b_tabpfn.py, UNCHANGED (git HEAD at launch echoed by the
queue script), --dataset magic --ns 64 128 256 512 1024 --reps 24
--order-reps 6 --n-query 50 --device mps --store-probs
--ckpt tabpfn-v3-classifier-v3_default.ckpt; single estimator, fp32,
shipped preprocessing (no t9 arm), package tabpfn 8.2.0 in .venv-tabpfn.
Draws: supports seeded 10_000 + r as every spread arm (the same 24 draws
the magic arms of Mitra, TabICLv2 and TabFM used at R = 24); order-floor
permutations 77_000 + j on draw 0's support; queries the first 50 held-out
rows. Output scripts/exp/rh_v3_magic_var.json (with log), manifested as
runs/<stamp>_rh-v3-magic-var. Queue: scripts/exp/run_rh1.sh, which echoes
this file's sha256 and the git HEAD at launch.

## Statistics (fixed now)

The K10 slope: OLS of log sd_mean on log n over the unconfounded cells
(V >= 3F, the pre-registered 3x order-floor bar) of 64-1024; the
support-resampled 95 percent interval by the spread_support_ci.py
convention (paired draw-index resampling, B = 10^4, default_rng(0),
degenerate-replicate redraw, consistency gate at 1e-9 relative on the
stored matrix); P(attain) = P(slope <= -1/2); the query-resampling
interval (10^4 query-index replicates) as the descriptive Table 4 prints
beside it; absolute levels at n = 64 and 1024 and the per-n floor ratios.
Vocabulary as Appendix S: "short" = point estimate above -1/2; "resolved"
= interval on one side of -1/2; "at the bar" = interval contains -1/2.
Scorer: scripts/exp/rh_spread_score.py, committed before any cell, entry
rh-v3-magic-var.

## Predictions (honest priors, decided now; 4 units)

- H1: the slope over the unconfounded 64-1024 cells is above -1/2 (short).
  Prior 0.85 (the TabPFN lineage on magic reads -0.34 for v2.5 and -0.27
  for v1; v3 on higgs reads -0.10 against v2.5's -0.12).
- H2: the support-resampled interval lies entirely above -1/2 (resolved
  short). Prior 0.80.
- H3: all five cells are unconfounded (V >= 3F). Prior 0.80 (the v3 higgs
  arm's n = 64 ratio was 3.6, the closest any trained arm came to the bar).
- H4: |slope(v3, magic) - slope(v2.5, magic)| < 0.15, against Table 1's
  v2.5 magic value -0.34. Prior 0.60.

## Outcome mapping, binding wording (decided now; either branch lands)

The cell fills Table 1's v3 magic slope and support-CI cells whichever
way, with R = 24; Table 4 gains the row "TabPFN v3 & magic"; Table 8 gains
a v3 magic row (implied beta = d s / (1 - 2 s) at d = 10, the table's own
formula); S10's Table 1 and Section 4.1 rows gain the tag.

H1 and H2 HIT: Section 4.1's lead sentence stands; "eleven combinations,
four families" becomes "twelve combinations, four families" and the
range clause is re-checked against the new value (from Mitra's flat -0.06
on higgs to TabFM's -0.43 on magic; a v3 magic value steeper than -0.43
would move the range's end); the abstract's and introduction's shipped-
window claims stand as worded.

H1 MISS (point estimate at or below -1/2) or H2 MISS with the whole
interval below -1/2: the sentence "In the shipped window, no trained model
reaches the rate on higgs or magic" is false for one arm, and so is every
sentence built on it (abstract, introduction finding (1), Section 4.1's
lead and its "every trained fit's support interval there lies above
-1/2", the conclusion). The number goes to the top of the open-items list the
moment it is scored, with the sentences quoted; the wording is ours (the DH registration's branch-B machinery is the
precedent for how such a sentence is retired).

H2 MISS with the interval containing -1/2 (at the bar) while H1 holds:
"every trained fit's support interval there lies above -1/2" is false and
the lead sentence needs an "at the bar" qualifier for v3 on magic; same
the open-items list handling, the drafts in the paper's voice.

H3 MISS: the confounded cells are excluded from the fit under the K10
rule, the slope is stated over the remaining cells with the window named,
and the exclusion is disclosed in Table 4's notes; if fewer than three
cells survive, the arm is inconclusive per the K10 registration and the
cell stays a dash with that reason.

H4: descriptive; a miss is reported in the Table 4 notes as the v3-to-v2.5
distance on magic.

## Cost cap and deviation policy

Cap: 20 minutes wall-clock on the MPS. If the arm exceeds it, or the
laptop's memory pressure ends the process, the completed cells stay on
disk and the arm is re-run on the instance under the platform gate, disclosed.
Deviations logged here as a dated addendum and disclosed at scoring; no
scoring before the five cells exist.
