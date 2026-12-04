# Pre-registration: the denominator arms (priority 4): the spread instrument on the twelve strip datasets (arm SA) and the vendor-default ensemble spread (arm VE), 2026-08-22

Filed 2026-08-22, first written 16:05 local (file mtime is the record),
BEFORE any cell. Governing: priority 4 of the schedule;
the 2026-08-22 parent registration section 4 (GO gates: SA after the
priority-2 MPS cells complete or are descoped by their gates; VE after
SA). Both branches of each arm are pre-worded here; the registered
wording binds. Integration only after the midpoint critique M1.

## 1. Why

The lead result (no shipped trained model reaches the one-layer spread
rate in its shipped window) rests on two datasets, higgs (d = 28) and
magic (d = 10); the twelve-dataset strip covers only the deletion
exponent of the reference model (TabPFN v2.5). Every trained arm is
flatter on higgs than on magic, and arm DS showed on Nagler's design
that dimension delays the rate. Arm SA measures the spread instrument
itself on the strip's twelve datasets for v2.5, so the lead result
either gains a fourteen-dataset denominator or is scoped by the
datasets on which the reference model does reach the rate in-window,
which would be a real finding and would strengthen the dimension
reading. Arm VE measures the spread instrument in vendor-default
inference configurations (v2.5's eight-estimator ensemble; Mitra's
augmentation stack, seeded) on both primary datasets, so the headline
is either extended to the configuration users run or scoped to the
single-estimator configuration in the abstract.

## 2. Arm SA: protocol

- Runner: k10b_tabpfn.py (the K10b/K10c convention: shipped-default
  preprocessing, single estimator, fp32, MPS), --dataset <strip name>
  --ns 64 128 256 512 --reps 24 --order-reps 8 --n-query 50
  --store-probs; the strip's own pools (scripts/exp/_loaders.py STRIP
  names: electricity, jm1, phoneme, numerai, churn, wilt, credit_gmsc,
  covertype_b, pol, house_16h, miniboone, eye_movements), the production
  draws (rng 10_000 + r over each pool's training split; overlapping
  draws as in every shipped-window arm; the smallest pool, wilt, has
  3,871 training rows, so draws of 512 share 13 percent of it at most,
  and the ceiling correction of App. D is printed beside the measured
  slope for any dataset whose 512-row draws share more than 5 percent
  of its pool). Queries: the first 50 held-out rows, unfiltered. The
  window is 64-512, the strip's own protocol window (n = 1024 would
  exceed the smallest pools' 25 percent overlap and the strip's
  registered grid).
- Statistic per dataset: the K10 slope of log sd_mean on log n over the
  unconfounded cells (V >= 3F), the paired support-resampled 95 percent
  interval (B = 10^4, default_rng(0)), P(attain); the ceiling-corrected
  slope where the overlap rule above applies; the absolute query-mean
  spread at n = 64 and n = 512. Scorer scripts/exp/sa_score.py,
  committed before the first cell. Vocabulary as App. S.
- Cost: 12 datasets x 4 cells x 32 fits, about 0.5-1 s per fit on MPS:
  about 20-30 min. Gate: a dataset whose 512 cell exceeds 20 min is
  dropped at that n (disclosed); the arm is stopped at 2 h.

Units (priors before any cell):
- SA1: at least nine of the twelve datasets read short over 64-512 at
  the point estimate (prior 80%).
- SA2: no dataset reaches the rate resolved (support interval entirely
  at or below -1/2) over 64-512 (prior 65%).
- SA3: no dataset reaches the rate at the point estimate over 64-512
  (prior 50%).
- SA4: across the twelve datasets the 64-512 slope is flatter at higher
  dimension: Spearman rank correlation between the slope and the
  feature count d is positive (flatter = less negative = larger slope;
  rho > 0) (prior 60%).
- SA5: the query-mean spread at n = 512 lies in [0.03, 0.20] on every
  one of the twelve datasets (prior 70%).

Outcome mapping (pre-worded):
- SA2 hit (no resolved attainment): the lead result's denominator for
  the reference model becomes fourteen datasets. Abstract: the clause
  "(n <= 1024; eleven checkpoint-dataset arms, two datasets)" becomes
  "(n <= 1024; eleven checkpoint-dataset arms on two datasets, and the
  reference model on twelve more)" with words given back from
  elsewhere in the same sentence, the abstract staying at or under 250
  words; intro (1) gains "and on the twelve strip datasets for the
  reference model (slopes <min> to <max>, none resolved at the rate)";
  Section 4.1's shipped-window paragraph gains the same sentence with
  the range and the count of point-estimate attainments if any (SA3
  miss: "k of twelve at the point estimate, unresolved, named");
  Section 4.5 gains a spread row per dataset in its strip table (App. L
  carries the full table); the conclusion's "two datasets" scope
  sentence is updated; the claims table gains the SA row.
- SA2 miss (a dataset reaches the rate resolved in-window): the claim
  "no shipped trained model reaches the rate" is SCOPED at every site
  to the measured datasets: abstract: "...on higgs and magic and on
  <12-k> of twelve further datasets for the reference model; on <k>
  (<names>) it reaches the rate inside the window" (words given back
  from the same sentence); intro (1), 4.1, the conclusion and the
  claims table carry the same scope; if SA4 hits, the sentence "where
  the rate is reached in-window, the datasets are low-dimensional
  (d = <list>)" is added to 4.1 and the dimension reading of arm DS is
  cited beside it; if SA4 misses, "with no dimension pattern across the
  twelve" is printed instead. The title is unaffected (the title rule
  of the parent registration, section 5).
- SA4 either way: one sentence in 4.1's testbed paragraph ("across the
  twelve strip datasets the in-window slope <does / does not> track
  dimension, Spearman rho = <value>").
- SA5 either way: the practice paragraph's expected-spread sentence is
  stated with the fourteen-dataset range at n = 512 (hit) or with the
  exceptions named (miss).

## 3. Arm VE: protocol

- v2.5 vendor-default ensemble: k10b_tabpfn.py with a new
  --n-estimators flag (8, the TabPFN default; the same seeded ensemble,
  random_state = 0, as the ensemble exponent arm; default
  preprocessing; fp32; MPS), --dataset higgs and magic, --ns 64 128 256
  512 1024 2048 4096, --reps 24 --order-reps 8 --store-probs; the
  production draws. Determinism pre-gate (halt, not a unit): two
  identical fit+predict calls at n = 256 agree at max|dp| < 1e-6 (the   gate verbatim). Cost: about 8x the single-estimator cell times at
  R = 24: about 35-45 min per dataset. Gate: a cell exceeding 45 min
  ends the arm at the last completed n (disclosed); the two-dataset arm
  is stopped at 2.5 h.
- Mitra vendor inference stack, seeded: variance_vs_n.py --model mitra
  with a new --vendor-stack flag: the AutoGluon inference path as
  shipped (random_mirror_x augmentation on, the per-predict support
  permutation on, bfloat16 autocast on) with the global RNGs (random,
  numpy, torch) seeded to 10_000 + r before each fit+predict so the
  cell is reproducible; fine_tune = False (the vendor default also
  fine-tunes for 50 steps at every fit; that is a training step and
  the schedule forbids training arms, so this arm measures the vendor
  INFERENCE stack, stated at every site); n_estimators = 1 (the vendor
  default); CPU; --dataset higgs and magic, --ns 64 128 256 512 1024,
  --reps 24 --order-reps 8 --store-probs. The order-reps floor here
  measures the seeded stack's own call-to-call variability under
  permutation (a genuine part of the deployed predictor); the V >= 3F
  rule decides which cells are unconfounded, as registered for every
  spread arm. Cost: about 25-40 min per dataset (ext1 Mitra 64-1024
  took 23 min at R = 24 under load). Gate: the 1024 cell stopped at 45
  min; the arm at 2 h.
- Statistic: as arm SA (64-1024 for the Mitra stack; 64-1024 and the
  64-4096 extension for the v2.5 ensemble, overlap-corrected at the
  ceiling for magic beyond 1024 as in App. D). Scorer
  scripts/exp/ve_score.py, committed before the first cell.

Units:
- VE1: v2.5 ensemble, higgs, 64-1024: short at the point estimate (80%).
- VE2: v2.5 ensemble, magic, 64-1024: short (75%).
- VE3: the ensemble's 64-1024 slopes are within 0.10 of the single-
  estimator slopes (-0.12 higgs, -0.34 magic) on both datasets (65%).
- VE4: Mitra vendor stack (seeded), higgs, 64-1024: short (75%).
- VE5: Mitra vendor stack (seeded), magic, 64-1024: short (70%).
- VE6: the Mitra vendor stack's per-n floor stays below the spread at
  the 3x bar on every 64-1024 cell (60%); a miss confounds VE4/VE5 on
  the failing cells, which are then reported as confounded, not
  classified (the registered K10 rule).
- VE7: the v2.5 ensemble's higgs extension 64-4096 short (70%).

Outcome mapping (pre-worded):
- All of VE1, VE2, VE4, VE5 hit: Section 4.1's shipped-window paragraph
  gains "In the vendor-default inference configurations (v2.5's
  eight-estimator ensemble, <slopes>; Mitra's seeded augmentation
  stack, <slopes>) the arms are short as well"; the abstract's
  "(n <= 1024; eleven checkpoint-dataset arms, two datasets)" gains
  "single-estimator and vendor-default" only if the words can be given
  back inside the same sentence, otherwise intro (1) carries the
  clause; Section 4.4's first consequence ("measurements of the shipped
  default preprocessing at the single-estimator configuration") is
  extended by one clause; the claims table gains the VE row; App. D
  gains the rows.
- Any of VE1, VE2, VE4, VE5 misses (an ensemble or the seeded stack
  reaches the rate at the point estimate in-window): the headline is
  SCOPED to the single-estimator configuration in the abstract ("in the
  single-estimator configuration" inserted in the first-finding
  sentence, words given back from the same sentence), in intro (1), 4.1
  and the conclusion, with the sentence "<configuration> reaches the
  rate on <dataset> (<slope> [interval])" printed in 4.1 and the claims
  table; the Mitra-stack case additionally states that the vendor
  stack's own permutation noise is part of what the support draw
  measures there.
- VE6 miss: the confounded cells are printed as confounded and the
  Mitra vendor-stack row is scoped to its unconfounded cells; the
  hazard section (4.4) gains one sentence stating the seeded stack's
  floor as measured.

## 4. Queue and scoring

SA runs first (MPS), VE after it (v2.5 ensemble on the MPS; the Mitra
stack on CPU, which may run beside the MPS arm). Scoring the same day
an arm's registered cells complete; no cell scored before its arm
completes; manifests per arm; the ledger in words and digits at both
sites.

## Run log (clock times from `date` and file mtimes)
- 17:26 code for the arms committed before any cell (k10b --n-estimators
  with the determinism pre-gate; variance_vs_n --vendor-stack; the
  queue run_sa_ve.sh). Code-path smoke runs in the work scratch directory
  (magic, n = 64, two or three draws, ten queries; not cells, unused):
  the ensemble gate reads max|dp| = 0 at n = 256 on CPU; the seeded
  vendor stack reproduces its probabilities and floors bit-for-bit
  across two invocations (the stack's per-predict support permutation
  is a RandomState(0) created at fit; the augmentation's sign flips draw
  from the global numpy RNG, seeded per draw by the runner; autocast
  as shipped). Scorers sa_score.py (98c5656) and ve_score.py (534455a)
  committed 16:06.
- 17:32 the chained launcher (run_c9_chain.sh, commit in git log) armed:
  SA starts when the DH MPS queue prints DH_MPS_QUEUE_DONE (the GO
  gate), VE's v2.5 cells after SA, the fenced RMS arm after VE's v2.5
  cells; VE's Mitra cells start when the DH Mitra arm prints
  DH_MITRA_DONE. Clock times of each GO are in scripts/exp/c9_chain_*.log.

## RESULTS, arm SA (queue 18:38:17-18:45:33 local, twelve datasets x four cells at R = 24 + 8 order permutations, 7.3 minutes MPS; scored 18:46 by sa_score.py 98c5656; scripts/exp/sa_score.json; twelve run directories manifested)

Slopes of log sd_mean on log n over 64-512 (support-resampled 95
percent intervals; P(attain); ceiling correction printed where the
512-row draws share more than 5 percent of the pool):
- Short, resolved, ten datasets: phoneme -0.195 [-0.24, -0.15] (d = 5;
  corrected -0.169), eye_movements -0.220 (d = 20; -0.202),
  electricity -0.224 (d = 8), covertype_b -0.253 (d = 10),
  churn -0.293 (d = 20; -0.265), house_16h -0.321 (d = 16),
  credit_gmsc -0.322 (d = 10), jm1 -0.361 (d = 21; -0.349),
  numerai28.6 -0.367 (d = 21; near-chance by construction, disclosed),
  miniboone -0.371 (d = 50).
- ATTAINS, RESOLVED, one dataset: pol -0.714 [-0.83, -0.60],
  P(attain) 1.00 (d = 26); ceiling-corrected -0.700, still attaining.
  (pol is also the strip's probability-scale ABOVE-classification on
  the deletion exponent, 1.005 +/- 0.119: the two instruments agree
  that v2.5 behaves parametrically on pol.)
- Attains at the point, at the bar: wilt -0.515 [-0.63, -0.40],
  P(attain) 0.56 (d = 5); ceiling-corrected -0.485 (its 512-row draws
  share 13 percent of the 3,871-row pool, the largest overlap on the
  strip).
- Absolute query-mean spread at n = 512: 0.012 (wilt) to 0.099
  (phoneme); at n = 64: 0.036 (wilt) to 0.166 (house_16h).

Units: SA1 HIT (ten of twelve short at the point); SA2 MISS (pol's
resolved attainment); SA3 MISS (pol and wilt at the point); SA4 MISS,
falsified in the REVERSE direction (Spearman rho between the slope and
d is -0.54: slopes are steeper, not flatter, at higher dimension; the
two steepest datasets are pol at d = 26 and wilt at d = 5, so neither
direction is monotone); SA5 MISS (wilt's 512-row level 0.0118 sits
below the registered [0.03, 0.20] band). 1 HIT / 4 MISS.

BRANCH: the SA2-miss mapping governs. One wording deviation, logged in
the deviations log the same day: the registered miss-branch phrase for SA4
("with no dimension pattern across the twelve") would misdescribe a
measured REVERSED correlation, so the registered testbed-paragraph
template is instantiated with the measured value and direction ("the
in-window slope does not track dimension in the delayed direction;
Spearman rho = -0.54, steeper at higher d") and the abstract's scope
clause carries no dimension words (the registered low-dimensional
clause was conditional on SA4 hitting). Integration after M1 per the
parent registration (M1 ran 17:23; integration proceeds with arm DH's).

AMENDMENT 22:31 (dated; the record above stands as written): the blind audit found that sa_score.py's Spearman used argsort
ranks, which break the four ties in d (21, 20, 10, 5 each twice) by
file order, so the printed digit depended on alphabetical order (-0.44
to -0.56 over tie orders; -0.54 under the order that ran). The
registration's wording, "Spearman rank correlation", binds to the
standard average-rank definition, which reads rho = -0.50. The scorer
was corrected (a6daee7, average ranks via scipy.stats.rankdata) and
re-run 22:23: every arm value, interval, level, ceiling correction and
unit outcome is byte-identical to the 18:46 score (checked against the
saved pre-correction file); only spearman_slope_vs_d changed, -0.5385
-> -0.5035. SA4 stays a MISS in the reverse direction under every tie
order. The manuscript prints -0.50 at both sites (4.1 testbed
paragraph; claims row) from this amendment on.

## RESULTS, arm VE (v2.5 ensemble cells 19:02 and 19:13 on 2026-08-22, MPS, R = 24, 64-4096; Mitra seeded vendor-stack cells on the CPU: higgs 21:29-23:29 GATED at 2 h with cells 64/128/256 complete (the 512 cell unfinished; the harness was shared with the MPS jobs and other jobs), magic 23:29-00:39 complete to 1024 (4207 s); scored 00:41 on 2026-08-23 by ve_score.py 31604d3; scripts/exp/ve_score.json; four run directories manifested)

v2.5 eight-estimator ensemble (vendor default, random_state 0): higgs
-0.145 [-0.19, -0.09] over 64-1024 (single-estimator -0.12), -0.157
[-0.19, -0.13] over 64-4096; magic -0.334 [-0.38, -0.30] over 64-1024
(single -0.34), -0.337 [-0.36, -0.31] over 64-4096, ceiling-corrected
-0.305; every cell clears the 3x floor (V/F 55 to 10^6); levels 64 ->
1024: higgs 0.120 -> 0.087, magic 0.118 -> 0.051.
Mitra seeded vendor inference stack (augmentation, per-predict
permutation, bf16 on; fine-tuning OFF): magic -0.310 [-0.35, -0.27]
over 64-1024, short resolved, floors 8.8/6.3/5.2/3.8/3.2x (every cell
clears 3x; the 1024 cell nearest the bar), levels 0.122 -> 0.054;
higgs +0.161 [+0.01, +0.34] over the three completed cells 64-256
(spread RISING with n on that window), short resolved, floors
9.3/6.3/10.4x, levels 0.093 -> 0.116; the 512 and 1024 higgs cells did
not complete inside the registered gate and are disclosed as missing
(the scorer fits the unconfounded cells inside 64-1024, three or more,
as registered).

Units: VE1 HIT, VE2 HIT, VE3 HIT (deltas +0.02 higgs, -0.00 magic), VE4
HIT (on the gated 64-256 window, stated as such), VE5 HIT, VE6
UNEVALUABLE (the unit needs every 64-1024 Mitra-stack cell; the
measured cells all clear 3x), VE7 HIT. 6 HIT / 0 MISS / 1 unevaluable.

BRANCH: the all-hit mapping governs: Section 4.1's shipped-window
paragraph gains the vendor-default sentence (v2.5 ensemble -0.15 and
-0.33; Mitra stack -0.31 on magic over 64-1024 and +0.16 on higgs over
64-256, the higgs window gated); the abstract gains
"single-estimator and vendor-default" only inside the first-finding
sentence with a same-count give-back (the abstract stands at the
250-word ceiling), else intro (1) carries the clause; Section 4.4's
first consequence extended by one clause; the claims table gains the
VE row; App D gains the rows and a VE paragraph (gate disclosure, the
rising higgs window, the VE6 status); the ledger 226 -> 233 units, 68
misses, 7 -> 8 unevaluable; run directories 291 -> 295 manifested,
280 -> 284 recoverable; scope block four ve-* lines; tag index; App P
sentence. The registration count stays 41 (VE shares this file with
SA).
Correction 01:11 (2026-08-23; the artifact check): the VE3 deltas read ensemble minus single-estimator -0.025 (higgs) and +0.006 (magic); the RESULTS line's '+0.02, -0.00' reversed the signs and truncated; VE3 (within 0.10) unaffected; the paper prints 'within 0.03'.
