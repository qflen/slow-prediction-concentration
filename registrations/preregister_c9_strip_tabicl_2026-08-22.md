# Pre-registration: arm SB, the spread instrument for TabICLv2 on the twelve strip datasets (2026-08-22)

Filed 22:45 local (`date`), before any cell. Parent: the standing registration (the 2026-08-22 parent registration) and the denominator
registration's arm SA (preregister_c9_denominator_2026-08-22.md), whose
protocol this arm copies for a second family. Trigger: the two critiques both rank "run the spread instrument on the
twelve-dataset strip for the other families" as the item that would most
change the score (the lead result rests on two datasets for five of six
checkpoints; arm SA widened it to fourteen for the reference model only).
The MPS is idle tonight (arm DH's conditional cell ended under its gate at
22:37); Mitra and TabFM on the strip are NOT run (the CPU carries arm VE
until about 01:30; Mitra's deterministic harness would need about 8 h for
twelve datasets), and are recorded as rebuttal follow-ups.

## 1. Protocol (arm SA's, with the model swapped)

- Runner: scripts/exp/variance_vs_n.py --model tabicl (the shipped
  TabICLv2 checkpoint, single estimator, the K10 configuration; MPS),
  --dataset <each of the twelve strip datasets in the SA order:
  electricity jm1 phoneme numerai churn wilt credit_gmsc covertype_b pol
  house_16h miniboone eye_movements>, --ns 64 128 256 512, --reps 24,
  --order-reps 8, --n-query 50, --store-probs. Queries: the first 50
  held-out rows, unfiltered (the SA convention). Supports: seeds
  10_000 + r as in every spread arm, so the draws are the SAME rows as
  arm SA's v2.5 draws on each dataset (support_indices are stored by both
  runners; the scorer checks equality and prints the result either way).
- Statistic: arm SA's (the per-query SD of p(y=1|x) across the 24 draws,
  averaged over the 50 queries, probability scale; OLS slope of log
  sd_mean on log n over the unconfounded cells 64-512, V >= 3F; paired
  draw-index resampling B = 10^4, default_rng(0); attains = slope <= -1/2;
  resolved/at the bar by the support interval; ceiling correction printed
  where the 512-row draws share more than 5% of the pool, exactly as SA).
- Scorer: scripts/exp/sb_score.py (committed before the first cell; it
  reuses sa_score.py's window scorer and Spearman with average ranks).
- Gates: per-dataset invocation timeout 1200 s (a dataset exceeding it is
  dropped from the arm and disclosed); the arm stopped at 1.5 h from the
  first cell (datasets not started are dropped and disclosed); a dataset
  whose shipped checkpoint fails to run (a runner error) is disclosed as
  unevaluable for that dataset. Units below are evaluated on the
  datasets that complete; SB1-SB3 need all twelve, else unevaluable.
- Queue: scripts/exp/run_sb.sh (committed before the first cell; logs to
  scripts/exp/sb_queue.log; manifests per dataset, tag sb-<dataset>).
- Cost: about 3-5 min per dataset on the MPS (the DH TabICLv2 64-1024
  cells took 5 min at R = 24); about 40-60 min for the arm.

## 2. Units (priors fixed here)

- SB1: at least nine of twelve datasets short at the point estimate over
  64-512 (prior 85%).
- SB2: no dataset reaches the rate resolved over 64-512 (70%).
- SB3: no dataset reaches the rate at the point estimate over 64-512 (55%).
- SB4: cross-model consistency: Spearman rank correlation (average ranks)
  between TabICLv2's and v2.5's twelve point slopes is above +0.3 (60%).
- SB5: pol is a dataset property, not a reference-model property:
  TabICLv2 reaches the rate on pol at the point estimate (50%).
- SB6: query-mean spread at n = 512 in [0.03, 0.20] on at least eleven of
  twelve datasets (60%).

## 3. Outcome mapping (pre-worded)

- SB1 hit and SB2 hit: Section 4.1's strip sentence gains "and TabICLv2 is
  short on <k> of twelve (<min> to <max>; <named exceptions at the point,
  if any>)"; Section 4.5's spread paragraph gains one sentence with the
  same content and the cross-model reading (SB4's sentence below); Table
  12 (App L) gains two columns (TabICLv2 slope, support CI) or, if the
  table cannot carry them, App L gains a compact twelve-row table; the
  claims table gains the SB row; App P gains the SB sentence; the ledger
  gains one registration with scored units (40 -> 41), six units, and
  the misses as scored; twelve sb-* run directories (scope block, scope
  card, tag index). The intro's finding (1) gains "and TabICLv2 on <k>
  of twelve" after the reference-model clause; the abstract's strip
  clause gains "two models" only if the words are given back inside the
  same sentence (the abstract stands at the 250-word ceiling), else the
  intro carries it.
- SB2 miss (a resolved TabICLv2 attainment on some dataset): the dataset is
  named at every site where pol is named ("pol (reference model) and
  <dataset> (TabICLv2)"), in the abstract if the words can be given back
  inside the same sentence, else in the intro and 4.1; the conclusion's
  strip clause names it; the claims row states it.
- SB3 miss (an attainment at the point, unresolved): named in 4.1 and
  4.5 as "at the bar" or "at the point", as SA names wilt.
- SB4 hit: 4.5 gains "the two models order the twelve datasets alike
  (Spearman rho = <value>)"; miss: "the two models do not order the
  twelve datasets alike (rho = <value>)", printed as a point estimate
  on twelve datasets in both cases, not as a classification.
- SB5 hit: the pol sentence in 4.5 gains "TabICLv2 reaches the rate
  there too (<slope> [<interval>]): the attainment is the dataset's";
  miss: "TabICLv2 reads <slope> [<interval>] on pol: the attainment is
  the reference model's there, not the dataset's".
- SB6 hit: the practice paragraph's level range is re-derived over the
  fourteen datasets and two models ("two models on the strip"); miss:
  the datasets outside the band are named in App L and the range widened
  accordingly.
- Arm gated or runner failures on some datasets: the completed datasets
  are reported with the count; SB1-SB3 unevaluable if fewer than twelve
  complete; SB4-SB6 evaluated on the completed datasets with the count
  stated.

## 4. Discipline

Registered before the first cell; the runner is unchanged (variance_vs_n.py
as committed at 8e4f198 and later); the scorer and queue script are
committed before the cells; no cell is scored before the arm completes or
its gate fires; results the same day; integration after the critique closes; misses
stay misses.

## Run log (clock times from `date` and file mtimes)
Run-log entry 22:46: scorer sb_score.py and queue run_sb.sh committed (7e1cba0); queue launched on the MPS (nohup bash scripts/exp/run_sb.sh; log scripts/exp/sb_queue.log).

Run-log entry 23:01: twelve datasets complete (22:46:38-23:01:15, 69-80 s
each, MPS; no gate fired; twelve sb-* run directories manifested).

## RESULTS, arm SB (scored 23:30 by sb_score.py 7e1cba0; scripts/exp/sb_score.json)

Same draws as arm SA on every cell of every dataset (support_indices
equal: True x 12). Every cell clears the 3x order floor (minimum V/F
31,014; TabICLv2 is order-invariant to float precision, so the floor is
tiny). Slopes over 64-512 with support-resampled 95% intervals
(ceiling-corrected values where the 512-row draws share more than 5% of
the pool), levels at n = 64 and 512:

- pol (d 26): -0.86 [-0.94, -0.78], ceiling -0.85, P(attain) 1.00:
  ATTAINS, RESOLVED; levels 0.147 -> 0.025. (v2.5: -0.71 resolved.)
- wilt (d 5): -0.66 [-0.73, -0.58], ceiling -0.63, P 1.00: ATTAINS,
  RESOLVED; levels 0.057 -> 0.014. (v2.5: -0.52 at the bar.)
- jm1 (21): -0.44 [-0.50, -0.37], ceiling -0.43, P 0.03: short at the
  point, at the bar; 0.153 -> 0.062. (v2.5 -0.36.)
- credit_gmsc (10): -0.42 [-0.47, -0.36] short resolved; 0.167 -> 0.067.
- house_16h (16): -0.41 [-0.46, -0.36] short resolved; 0.179 -> 0.074.
- electricity (8): -0.36 [-0.41, -0.31] short resolved; 0.189 -> 0.091.
- churn (20): -0.36 [-0.42, -0.28], ceiling -0.33, short resolved;
  0.137 -> 0.064.
- eye_movements (20): -0.36 [-0.41, -0.31], ceiling -0.34, short
  resolved; 0.212 -> 0.099.
- covertype_b (10): -0.35 [-0.41, -0.28] short resolved; 0.193 -> 0.097.
- miniboone (50): -0.33 [-0.39, -0.26] short resolved; 0.143 -> 0.071.
- numerai (21): -0.28 [-0.37, -0.19] short resolved; 0.164 -> 0.090.
- phoneme (5): -0.20 [-0.25, -0.16], ceiling -0.17, short resolved;
  0.155 -> 0.103.

Spearman (average ranks) between TabICLv2's and v2.5's twelve slopes:
+0.52. Levels at 512 outside [0.03, 0.20]: pol 0.025 and wilt 0.014
(ten of twelve inside).

Units: SB1 HIT (ten of twelve short at the point); SB2 MISS (pol AND
wilt reach the rate resolved); SB3 MISS (the same two at the point);
SB4 HIT (rho +0.52 > +0.3: the two models order the twelve alike); SB5
HIT (TabICLv2 reaches the rate on pol: the attainment is the dataset's);
SB6 MISS (ten of twelve in the band; pol and wilt below it). 3 HIT /
3 MISS / 0 unevaluable.

BRANCH: the SB2-miss mapping governs: pol and wilt are named at every
site where pol is named, as attainments of BOTH families (reference
model: pol resolved, wilt at the bar; TabICLv2: both resolved); the
abstract's strip clause becomes "two models on ten of twelve more, pol
and wilt excepted" (one word given back inside the sentence); intro
(1), 4.1, 4.5, the conclusion, the claims table (SB row), App L (a
compact twelve-row table: the two models' slopes, intervals, ceilings
and 512-row levels on the same draws), App P, the ledger (41
registrations with scored units; 226 units; 68 misses; 7 unevaluable),
the scope block and card, the tag index, twelve sb-* run directories
(291 manifested / 280 recoverable at the next build, VE's pending).
SB4 hit: "the two models order the twelve datasets alike (rho = 0.52)",
a point estimate. SB5 hit: "the attainment is the dataset's, not the
reference model's". SB6 miss: pol and wilt named below the band; the
practice range re-derived over fourteen datasets and two models on the
strip (64: 0.04-0.21; 512-1024: 0.01-0.10). Reading for the title
question (the authors' decision, recorded in the progress note): the rate is
reached by two trained families on two real datasets inside the
shipped window, so the shortfall is a property of the weights AND the
data; the registered A/B title B ("No Shipped Model Attains the
One-Layer Rate") is now contradicted by the paper's own record, which
the parent registration's closing-critique amendment addresses before
the critique runs.

Correction 00:20 (2026-08-23; the artifact check): the RESULTS block's practice
range "512-1024: 0.01-0.10" should read 0.01-0.11 (four higgs arms read
0.106-0.111 at n = 512; the manuscript prints 0.01-0.11). No unit changes.
