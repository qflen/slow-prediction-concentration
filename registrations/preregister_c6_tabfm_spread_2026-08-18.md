# Pre-registration: priority 2, TabFM support-draw spread arm (the fourth family's theorem-relevant hole)

Date 2026-08-18. Status: registered before any cell runs. Author: the authors, executing priority 2 of the schedule. Target: five consecutive critiques naming TabFM's absent spread
arm ("the theorem-relevant instrument was never run on the fourth
family and no sentence says why"; "the lead claim's denominator
silently excludes the 1.64B-parameter model"; the critique's q8 "what would
one TabFM spread arm cost?"). The critique is CLOSED (2026-08-16);
integrating this arm reopens it.

Execution rules, binding: registration before run; runner edit
and scorer committed before any cell; serial queue in priority order
(this arm runs strictly AFTER the priority-1 stage-b queue completes;
the MPS is owned by one arm at a time); same-day scoring after
registered cell counts complete; no mid-run scoring; a runs/ manifest
per arm; deviations to the deviations log same day; all units enter the
cumulative ledger; no multiplicity correction; denominators stated.

## Why it never ran, stated for the record

No cost, licence, or instrument obstacle: the K10 registration
(2026-08-03) named Mitra and TabICLv2 (the models with influence
exponents on either side of 1/2) and TabPFN followed as the reference
implementation (K10b/K10c); TabFM entered the study a day earlier
through its influence arm (K4) and was never queued for the spread
instrument. The omission was noticed by the critique, not by us. The
arm costs minutes (below).

## Protocol (the K10 row verbatim; fixed now)

Runner: scripts/exp/variance_vs_n.py with a NEW --model tabfm branch
(the ONLY code change: TabFM loaded exactly as in influence_decay_tabfm.py
and accuracy_vs_n.py: tabfm.tabfm_v1_0_0_pytorch.load(model_type=
"classification", device=mps, dtype=None); build_clf(): TabFMClassifier(
n_estimators=1, norm_methods="none", feat_shuffle_method="none",
class_shift=False, use_amp=False, random_state=0), the K4 single-view
fp32 configuration used for every TabFM number in the paper; predictive
probability of class 1 on the fixed queries). Everything else unchanged:
per-query SD across R independent supports (rng 10_000+r, single
class-balance redraw), 50 fixed queries (first 50 test rows), per-n
order floor from 8 seeded permutations of rep-0's support (rng
77_000+j), V >= 3F confounding rule, --store-probs (ask-A convention:
raw per-support probability matrix, support seeds and indices, floor
matrix). Grid n in {64, 128, 256, 512, 1024} (the shipped-window grid of
every production spread arm). Determinism pre-gate (halt, not a
prediction): before any cell, two identical fit+predict calls at n = 64
must agree exactly (max|dp| = 0.0; TabFM was verified exactly
repeat-deterministic in K4); on failure the arm halts and the noise
floor is measured first under a dated addendum.

Arms:
1. tfs-tabfm-higgs (PRIMARY): higgs, R = 24 (the R of the Mitra and
   TabICLv2 production arms it joins in Table 2), order-reps 8.
2. tfs-tabfm-magic (TIER, optional): magic, same protocol; runs after
   the higgs arm in the same serial slot unless the higgs arm's measured
   wall-clock exceeds 30 min (contention), in which case the tier is
   descoped and disclosed (registered NOT-RUN, no ledger entry for its
   units).

R and grid rules (registered per the schedule): R = 24 target, R = 12
floor; drop n = 1024 before dropping R below 12; a projected wall-clock
above 2.0 h for the higgs arm is a NO-GO recorded here, not an
improvisation. PRICING from the K4 logs (per-call fit+predict on 50
queries, MPS, single view): 0.4-0.5 s (n = 64), 0.6 (128), 0.9-1.1
(256), 1.6 (512), 3.1-3.3 (1024). Per n the arm makes R + 8 calls;
at R = 24: 32 x (0.45 + 0.6 + 1.0 + 1.6 + 3.2) s ~ 220 s per dataset
(~4 min); at R = 48 ~ 6.5 min. DECISION under the registered rule:
R = 24, full grid, both datasets, no descope needed (projected ~4 + 4
min plus model load; the 2.0 h gate is two orders of magnitude away).

## Statistics (fixed now; the Table 2 conventions verbatim)

- Slope: OLS of log sd_mean on log n over the UNCONFOUNDED (V >= 3F)
  cells of the 64-1024 grid.
- Query CI: 10^4 query-index bootstrap replicates (resample the 50
  per-query SDs with replacement, default_rng(0), refit), percentile
  95% (the R3 convention).
- Support CI: paired draw-index resampling of the stored probability
  matrix, spread_support_ci.py verbatim (B = 10^4, default_rng(0),
  degenerate-redraw rule), and P(attain) = resampled fraction of slopes
  <= -1/2.
- Consistency gate (halt): sd_mean recomputed from the stored matrix
  matches the runner's to 1e-9 relative per cell.
- Descriptive: absolute spread level sd_mean at n = 64 and 1024
  (the critique's q2 asked for absolute levels), the per-n floor ratio, and
  the two-window (64-512 vs 64-1024) slopes.
- Scorer: scripts/exp/tfs_score.py, committed before any cell.

## Predictions (honest priors, decided now; 5 units, T4/T5 tier)

- T1: tfs-tabfm-higgs slope > -0.5 (non-attainment in the shipped
  window). Prior 80. (Nagler's Theorem 5.2 turns TabFM's mean-type
  influence exponent 0.745 into a spread UPPER bound of order n^-0.12;
  the models on either side of it in per-row influence sit at -0.06
  (Mitra) and -0.28 (TabICLv2); nothing measured points to attainment.)
- T2: tfs-tabfm-higgs support CI entirely above -0.5. Prior 75.
- T3: every higgs cell unconfounded (V >= 3F). Prior 95 (TabFM passes
  C1 at float level, order floor 2.7e-6).
- T4 (tier): tfs-tabfm-magic slope > -0.5. Prior 75 (every model's
  magic spread is steeper than its higgs spread by 0.2-0.3; TabFM's
  would have to steepen by more than that from a higgs value near -0.2).
- T5 (tier): tfs-tabfm-magic support CI entirely above -0.5. Prior 70.

## Outcome mapping, binding wording (decided now; both branches are
## wins; the adverse branch is HEADLINE-GRADE and is worded here at
## full seriousness)

Common to every branch: Table 2 gains the TabFM row(s) (slope, query
CI, support CI, R = 24) with runref tags; Figure 1's production-arm
plot gains TabFM's higgs curve if the page-9 fit allows (else the
appendix figure); the scope card and both repro statements gain the
arm; the limitations sentence and Section 4.1 name TabFM among the
spread-measured models; the "why never run" fact above is stated in
one clause in App D; the ledger updates in words and digits.

NULL BRANCH (T1 HIT, non-attainment; with T2 HIT, "resolved"; with T2
MISS, "at the bar, unresolved"): the abstract's "eight
checkpoint-dataset arms, three families; none from the fourth"
disclosure RETIRES: "nine checkpoint-dataset arms, four families" (with
the magic tier run and non-attaining: "ten checkpoint-dataset arms,
four families"), -4 rendered words, the freed words held as slack
under the 250 cap (the priority-1 mapping's trims remain available).
Intro finding (1): "(Mitra, all three TabPFN checkpoints, TabICLv2)"
-> "(Mitra, all three TabPFN checkpoints, TabICLv2, TabFM)"; the
denominator sentence in 4.1 becomes whole ("every trained checkpoint
of all four families with a spread arm"); the conclusion's "No shipped
trained model we measured attains" stands with the enlarged
denominator; the critiques' question is retired by measurement.
If T2 MISSES with T1 HIT (point above -0.5, CI straddling): TabFM-higgs
is worded "short at the point estimate, at the bar under support
resampling" and joins the at-the-bar vocabulary of the registered S1
mapping; the abstract's count sentence still retires "none from the
fourth" (the arm exists) but the lead sentence's "attains" is
qualified for TabFM exactly as the witness copies are.

ADVERSE BRANCH (T1 MISS: TabFM-higgs slope <= -0.5): the lead claim "no
trained model we measured attains the guaranteed rate in its shipped
window" DIES in its current form and is REPLACED at every site:
- Abstract lead sentence (74 rendered words now) -> "Trained models of
  three families miss the guaranteed rate in their shipped window
  ($n \le 1024$; eight checkpoint-dataset arms); TabFM attains it on
  higgs, resolved [or: at the bar, unresolved, if T2 HITS with a
  straddling CI]; extended to $8192$: [the priority-1 clause];
  weight-randomized copies of two architectures at matched per-tensor
  norms reach it on higgs (both at the bar, unresolved under support
  resampling): the rate is a property of the weights, not the
  architecture." (71 rendered words at the current priority-1 clause:
  -3; fits under the cap.)
- Intro finding (1): "No trained checkpoint with a spread arm (...)
  attains" -> "Of the four families, three (Mitra, all three TabPFN
  checkpoints, TabICLv2) miss the guaranteed n^-1/2 support-draw rate
  in their shipped window (...); TabFM attains it on higgs (slope X,
  support CI [..]) [tier: and on magic (...) / but not on magic (...)];
  weight-randomized copies of two architectures ... reach it: the rate
  is a property of the weights, not the architecture."
- Section 4.1: the trained-arms sentence and Table 2 gain TabFM's row
  with the attainment stated first; the "at shipped depth, then, the
  guaranteed rate is attained by the randomized weights and violated by
  the trained ones" sentence is RE-SCOPED to the two architectures with
  randomized copies (Mitra, TabICLv2), and a new sentence states that
  a trained model of the fourth family attains it, so attainment is
  model-specific rather than absent among trained checkpoints.
- Conclusion: "No shipped trained model we measured attains the
  guaranteed rate on real data in its shipped window" -> "Of four
  shipped families, three miss the guaranteed rate on real data in
  their shipped window and one (TabFM) attains it on higgs; the
  attaining randomized copies ..."; the title's slogan ("the rate is
  in the weights") SURVIVES (it is a weights-not-architecture claim,
  strengthened by a trained attainer alongside trained non-attainers).
- Every abstract-adjacent site (scope card, repro statement, Table 1
  caption's cross-reference) follows; the abstract is re-counted.
- If T1 MISSES on the magic tier only (T4 MISS, T1 HIT): TabFM is
  reported like the late magic crossings ("attains on magic in the
  shipped window, X [..]; short on higgs"), the lead sentence keeps
  its form with the TabFM-magic exception scoped in the parenthetical
  ("TabFM-magic attains in-window, resolved/at the bar; higgs short"),
  and the abstract's count clause reads "ten checkpoint-dataset arms,
  four families; one in-window attainment (TabFM-magic)".
- T3 MISS: confounded cells excluded per the standing rule and named;
  fewer than 3 unconfounded cells -> the arm is INCONCLUSIVE per
  registration, stated, and the "none from the fourth" disclosure is
  replaced by "TabFM's arm is inconclusive at its floor" (no headline
  change either way).

## Deviation policy

Deviations logged in the deviations log and disclosed at scoring; no scoring
before registered cell counts complete; the queue script
scripts/exp/run_c6_p2.sh echoes this file's sha256 at launch.

## RESULTS, scored 2026-08-18 same-day (registered counts met: higgs 5
## cells R = 24 + 8 floors, magic tier 5 cells; determinism gates exact
## 0.0 on both; higgs wall 185 s, magic ~100 s; queue 01:30-01:38;
## scorer tfs_score.py at commit 7891f19, unchanged)

| unit | registered | measured | outcome |
| --- | --- | --- | --- |
| T1 | tabfm-higgs slope > -0.5 | -0.121 (64-1024, all 5 cells unconfounded) | HIT |
| T2 | tabfm-higgs support CI above -0.5 | [-0.157, -0.082], P(attain) 0.000 (query CI [-0.154, -0.090]) | HIT |
| T3 | every higgs cell unconfounded | ratios 1.9e5-3.1e5 (order floors 3.4e-7 to 7.0e-7, float level; the runner log's 5-decimal print shows 0.00000; corrected 2026-08-18 after the artifact check) | HIT |
| T4 | tabfm-magic slope > -0.5 (tier) | -0.434 | HIT |
| T5 | tabfm-magic support CI above -0.5 (tier) | [-0.469, -0.399], P(attain) 0.000 (query CI [-0.537, -0.352] reaches past the bar; the support interval is the registered arbiter) | HIT |

Ledger: 5 HIT (5 units). Descriptives: absolute levels sd_mean 0.131
(n = 64) -> 0.099 (1024) on higgs, 0.142 -> 0.043 on magic; 64-512
slopes -0.101 / -0.401; the arm cost 3 + 2 min of MPS.

OUTCOME-MAPPING EXECUTION: the NULL branch fires (T1/T2 HIT, resolved
short on higgs; T4/T5 HIT, resolved short on magic): the abstract's
"eight checkpoint-dataset arms, three families; none from the fourth"
becomes "ten checkpoint-dataset arms, four families"; intro finding
(1) names TabFM among the non-attaining; Table 2 gains the two TabFM
rows; the 4.1 denominator sentence becomes whole; the critique's question retires by measurement; the "why never run" clause enters
App D.
