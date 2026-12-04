# Pre-registration: priority 1, overlap-robust extension crossings (stage a: analysis-only overlap estimation from stored artifacts; stage b: disjoint-partition confirmation arm)

Date 2026-08-18. Status: registered BEFORE any statistic is computed from
the stored probability matrices and BEFORE any stage-b cell runs. Author: the authors,
executing priority 1 of the schedule. Target: the critiques' item 1 (finite-pool support overlap biases the
two late magic extension crossings toward attainment; the "resolved"
label rests on resampling, which cannot see it; the paper's own
linear-correlation extreme (0.17 of slope on magic) would undo both
crossings; the disjoint-partition check is named as unrun). The critique is CLOSED (2026-08-16, the critiques); by the standing rule, integrating anything from this registration reopens it.

Execution rules, binding: registration before any
computation; scorer and runner committed before any cell or estimate;
strictly serial queue in priority order (this is priority 1; nothing
else runs on the MPS while its stage-b arm runs); same-day scoring only
after registered cell counts complete; no mid-run scoring; a runs/
manifest per arm; deviations to the deviations log same day; every prediction
unit enters the cumulative registered ledger; no multiplicity
correction; denominators stated. Stage a's correction rule below is
FIXED here, before any stage-b cell and before any estimate exists.

## Facts on record (from the paper and the stored artifacts; no new
## computation)

- The two magic extension crossings: TabPFN v1 (amd1-v1-var-magic)
  extension-window (1024-8192) slope -0.640, support CI [-0.669,
  -0.601], P(attain) 1.00 ("resolved" under paired draw-index
  resampling); TabPFN v2.5 (ext1-v25-magic) -0.508, [-0.545, -0.470],
  P(attain) 0.66 ("at the bar, unresolved"). Higgs twins persist
  (-0.419 / -0.123). All four extension cells unconfounded (E5).
- Pools: magic training split 15,216 rows; higgs 40,000 (capped).
  Draws: uniform without replacement, rng 10_000+r, R = 48, single
  class-balance redraw; every stored draw's support_indices and every
  per-draw, per-query probability matrix (48 x 50 per n) are on disk in
  amd1_v1_var_{magic,higgs}.json and ext1_v25_{magic,higgs}.json.
- Mean pairwise shared fraction (already measured and printed, App D):
  magic 0.47/0.88/1.74/3.40/6.78% at n = 64-1024, 13.49/26.93/53.84% at
  2048/4096/8192; higgs 2.56% (1024) to 20.48% (8192). These equal
  n/pool to within hypergeometric noise, as they must.
- Linear-correlation extreme (App D): measured variance deflated by
  1 - f(n); the printed endpoint bound is ~0.17 (magic) / ~0.05 (higgs)
  of slope over the extension window.
- Disjoint supports exist on magic at n <= 4096 only (floor(15216/n) = 3
  at 4096, 7 at 2048, 14 at 1024, 29 at 512; 8192 admits no disjoint
  pair). On higgs disjoint supports exist through 8192 (4 at 8192, 9 at
  4096, 19 at 2048).

## The estimand (fixed now)

Let V_meas(n) be the measured across-draw variance of the predictive
probability (per query, averaged over the 50 fixed queries; the paper's
sd_mean is the query-mean of its square root) and V_iid(n) the same
quantity under supports drawn i.i.d. from the population (the theorem's
object). Finite-pool sampling without replacement attenuates the
FIRST-ORDER (Hajek / linear) component of the predictor's variance by
exactly the finite-population factor (N-n)/(N-1) ~ 1 - f(n), f = n/N.
Define the attenuation exponent kappa by

    V_meas(n) / V_iid(n) = (1 - f(n))^kappa,

kappa = 1 the linear extreme (predictor asymptotically linear in its
support rows, the paper's printed worst case), kappa = 0 no attenuation.
(Higher-order Hoeffding components attenuate faster, (1-f)^2 for a
degenerate second-order term, so kappa is not bounded by 1 in
principle; the branches below cover kappa > 1.) The correction adds
back what the finite pool removed:

    log SD_corr(n) = log SD_meas(n) - (kappa/2) log(1 - f_bar(n)),

f_bar(n) the mean pairwise shared fraction measured from the stored
support indices at that n. Over the extension window the linear-extreme
(kappa = 1) correction changes the OLS slope by Delta_lin = the OLS
slope of -(1/2) log(1 - f_bar(n)) on log n over the four extension
cells (recomputed exactly by the scorer; endpoint arithmetic gives 0.169
on magic, the printed ~0.17, and the four-point OLS gives ~0.164). The
corrected slope is therefore

    slope_corr = slope_meas + kappa_hat * Delta_lin

with kappa_hat estimated below, per model and dataset. Production-window
(64-1024) slopes move by <= 0.012 kappa toward flatness (the conservative
direction stated in the paper) and are NOT re-registered.

## Stage a: analysis-only estimator from the stored matrices (rho(f)
## model, estimator, pooling, extrapolation; fixed now)

Within-n identification. At fixed n the R = 48 stored draws form C(48,2)
= 1128 pairs (r, s); each pair has a known shared count k_rs = |S_r cap
S_s| and shared fraction f_rs = k_rs / n, hypergeometric around n/N. For
the first-order component, conditional on the pool, the pairwise
covariance of two draws' predictions is proportional to (f_rs - f_bar):
zero at the expected overlap, positive above, negative below (draws
that share more rows co-move). The rho(f) model, registered:

    E[c_rs | f_rs] = a_n + beta_n (f_rs - f_bar_n),

where c_rs = (1/50) sum_q (p_r(q) - pbar(q)) (p_s(q) - pbar(q)) is the
query-averaged product of draw-centred predictions (pbar(q) = mean over
the 48 draws) and beta_n = B(n) is the population-scale first-order
variance (per query, averaged). Under the pure-linear model B(n)(1 -
f_bar) = V_meas(n) exactly; in general V_meas = B(1 - f_bar) +
V_higher(1 - f_bar)^2 + ....

Estimator, per n and per arm (four artifacts: amd1-v1-var-magic,
ext1-v25-magic, amd1-v1-var-higgs, ext1-v25-higgs): OLS of c_rs on f_rs
across the 1128 pairs -> beta_hat(n) (slope), lambda_hat(n) = beta_hat /
V_meas(n) with V_meas the query-mean ddof=1 variance across the 48
draws; first-order-corrected variance V_corr = V_meas + beta_hat f_bar;

    kappa_hat_a(n) = log(1 + lambda_hat(n) f_bar(n)) / (-log(1 - f_bar(n)))

(equal to 1 in the linear extreme; negative if lambda_hat < 0, reported
as such; undefined and reported as such if 1 + lambda_hat f_bar <= 0).
Uncertainty: delete-one-draw jackknife over the 48 draws (48
pseudo-values) for beta_hat and kappa_hat_a. Pooled kappa_hat_a per arm:
inverse-jackknife-variance-weighted mean over the extension cells n in
{1024, 2048, 4096, 8192} (v2.5 and v1 have all four), with its SE. Also
reported: kappa_hat_a at every n of the grid (descriptive), and the
n = 8192 cell alone (the only direct estimate at the extrapolation
target). Power, stated honestly in advance: the hypergeometric spread of
f_rs is narrow (SD ~0.004-0.008 at every n), so per-n kappa_hat_a
carries an SE of order 1 and the pooled estimate an SE of order 0.5;
stage a is the registered cross-check and the registered FALLBACK
correction (below), not the primary.

Consistency gate on the artifacts (halt, not a prediction): the
recomputed sd_mean per cell must match the stored sd_mean to 1e-9
relative (the spread_support_ci.py gate); the recomputed f_bar(n) must
match the App D printed values to 0.05 pp.

## Stage b: disjoint-partition arm (protocol fixed now)

Runner: scripts/exp/ovl_disjoint.py (new; committed before any cell),
--model v25 (tabpfn 8.2.0, ckpt tabpfn-v2.5-classifier-v2.5_default.ckpt,
n_estimators=1, random_state=0, inference_precision float32,
ignore_pretraining_limits=True, device mps: k10b_tabpfn.py's classifier
verbatim) and --model v1 (tabpfn 0.1.8 in .venv-tabpfn-v1,
N_ensemble_configurations=1, seed=0, cpu, overwrite_warning=True, probs
clipped to [1e-7, 1-1e-7]: tabpfn_v1_arms.py's spread branch verbatim,
same v1_data_{dataset}.npz splits). Queries: the first 50 test rows
(the stored arms' queries). Predictive probability of class 1.

Partition design. For each n and partition p = 0..P(n)-1: perm =
default_rng(20_000 + p).permutation(N); block j = perm[j n : (j+1) n],
j = 0..m(n)-1, m(n) = floor(N/n) (all blocks disjoint within a
partition; blocks from different partitions are independent uniform
n-subsets, exactly the stored arms' draw distribution). A single-class
block (impossible at these n on these datasets; recorded if it occurs)
is skipped and reported. No order-noise floor is re-measured (the same
model, dataset, and n already carry measured floors in the stored
arms; every extension cell is unconfounded at >= 36x, E5).

Cells and partition counts (registered):
- PRIMARY, magic, both models: n = 512 (m 29, P 4: 116 fits), 1024
  (m 14, P 7: 98), 2048 (m 7, P 14: 98), 4096 (m 3, P 32: 96). n = 512
  is a near-null anchor (linear-extreme SD ratio 1.017) that enters
  the pooled estimate at its (tiny) inverse-variance weight.
- SECONDARY, higgs, both models: n = 2048 (m 19, P 6: 114), 4096 (m 9,
  P 11: 99), 8192 (m 4, P 12: 48). Purpose: an extrapolation check of
  the constant-kappa model on the one dataset where a disjoint cell
  exists at 8192 (unit O8).

Reproduction gate (halt, not a prediction), per model and dataset,
before any partition cell: refit the stored arm's rep-0 support at each
disjoint n from its stored support_indices and compare the 50
probabilities to the stored probs[0] row: max|dp| <= 1e-5 (ext1's E6
measured 0.0 exactly on MPS; v1 is exactly repeat-deterministic on CPU).
On failure the arm HALTS pending diagnosis; nothing is scored. The
measured max|dp| is recorded per cell.

Statistics (fixed now). Per n, per model, per dataset:
- V_ovl(n): the STORED arm's query-mean ddof=1 variance across its 48
  draws (the measurement being corrected).
- V_disj(n): query-mean over the P partitions of the ddof=1 sample
  variance across the m disjoint blocks (per partition, per query).
  Under the linear model the disjoint-block sample variance is
  unbiased for V_iid (blocks of a random partition are negatively
  correlated by exactly the finite-population amount), so
  V_disj/V_ovl estimates (1 - f_bar)^(-kappa).
- Registered per-n statistic: the SD-scale ratio rho_n = sqrt(V_disj /
  V_ovl) against the linear-extreme prediction (1 - f_bar(n))^(-1/2)
  (with f_bar = n/N: magic 1.017 / 1.035 / 1.075 / 1.170 at
  512/1024/2048/4096; higgs 1.027 / 1.055 / 1.122 at 2048/4096/8192; the
  scorer prints the exact values from the stored indices' measured
  f_bar), and
    kappa_hat_b(n) = log(V_disj / V_ovl) / (-log(1 - f_bar(n))).
- Intervals: 10^4 replicates, default_rng(0); each replicate resamples
  the 48 stored draw indices with replacement (V_ovl replicate) and the
  P partition indices with replacement (V_disj replicate),
  independently; percentile 95%; the query set is fixed (paired). Zero-
  variance replicates are redrawn and counted (spread_support_ci.py's
  rule).
- Pooled kappa_hat_b per model on magic: the weighted least-squares
  slope through the origin of log(V_disj/V_ovl)(n) on -log(1 - f_bar(n))
  over the four primary cells, weights = inverse replicate variance of
  the per-n log ratio; interval from the same replicate streams (each
  replicate refits the pooled slope). SENSITIVITY, reported alongside:
  the n = 4096 cell alone (nearest the 8192 target).
- Secondary within-arm estimator (reported, not governing): V_all(n) =
  query-mean ddof=1 variance across all P m blocks pooled, divided by
  the exact linear-model factor 1 + (m-1)/(P m - 1) * n/(N-n) (the
  within-partition negative-covariance bias, <= 1.6% everywhere), in
  place of V_ovl; and the agreement V_all/V_ovl (expected ~1; a
  reproduction check beyond the rep-0 gate).

CORRECTION RULE (fixed now, before any cell and before any estimate):
kappa_hat := kappa_hat_b,pool (magic, per model) governs the correction
of that model's magic extension slope. Extrapolation to n = 8192 (no
disjoint pair) is under the constant-kappa model over the extension
window; the higgs secondary arm tests that model directly (O8) and the
stage-a n = 8192 cell is the only direct (weak) estimate at the target.
If the stage-b arm for a model halts or descopes below three magic
cells, kappa_hat_a,pool for that model is the registered FALLBACK
(disclosed). Corrected extension slope: OLS of [log sd_mean(n) -
(kappa_hat/2) log(1 - f_bar(n))] on log n over the four extension cells
(all unconfounded, E5) = slope_meas + kappa_hat Delta_lin. Interval:
replicate streams slope_meas^(b) (the paired draw-index resampling of
the stored arm, spread_support_ci.py verbatim, B = 10^4) and
kappa_hat^(b) (the pooled stage-b replicates), combined as
slope_meas^(b) + kappa_hat^(b) Delta_lin; percentile 95%; P(attain) =
fraction <= -1/2. CLASSIFICATION, registered vocabulary: RESOLVED-ATTAIN
if the 95% interval lies entirely at or below -1/2; AT-THE-BAR if it
straddles -1/2; SHORT if entirely above. The same correction is
computed and printed for the higgs extension rows (with the higgs
kappa_hat_b,pool over its three secondary cells; the correction can
only move higgs further from the bar) and, descriptively, at kappa = 1
(the printed extreme) and kappa = 0.

## Cost (priced now from the stored logs' per-call times) and gates

Per-call times measured in the stored arms (wall per cell / 56 calls):
v2.5 magic mps 0.43/0.61/1.11/2.30 s at 512/1024/2048/4096; v1 magic cpu
0.09/0.21/0.59/1.84 s; v2.5 higgs mps 1.93/4.16/15.6 s at 2048/4096/
8192; v1 higgs cpu 0.61/1.86/6.4 s. Projected: magic primary v2.5 ~7.5
min, v1 ~4.5 min; higgs secondary v2.5 ~23 min, v1 ~9.5 min; total
~45 min plus gate refits. Registered gate: the magic primary arms run
in full regardless (they are the correction's source and cost minutes);
the higgs secondary runs after both magic arms in the same serial slot
unless the elapsed wall-clock at that point exceeds 3.0 h (machine
contention), in which case it is descoped to the n = 8192 cells only
(disclosed; O8 then UNEVALUABLE). No other descope. Queue script
scripts/exp/run_c6_p1.sh echoes this file's sha256 at launch.

## Predictions (honest priors, decided now; 9 units)

- O1: v2.5-magic pooled kappa_hat_b 95% interval excludes 0
  (attenuation detected). Prior 80.
- O2: v1-magic pooled kappa_hat_b interval excludes 0. Prior 80.
- O3: v2.5-magic pooled kappa_hat_b point estimate >= 0.5. Prior 65.
  (Asymptotic linearity of a smooth learner puts kappa near 1; a
  transformer predictor with a heavy per-row max-type response may
  carry a larger higher-order share; kappa in [0.8, 1.2] 55%, below
  0.8 30%, above 1.2 15% is the honest prior.)
- O4: v1-magic pooled kappa_hat_b >= 0.5. Prior 65.
- O5: v1-magic overlap-corrected extension classification, three-way:
  predicted AT-THE-BAR. Priors RESOLVED-ATTAIN 15 / AT-THE-BAR 75 /
  SHORT 10 (RESOLVED needs kappa_hat <~ 0.13 given the combined
  interval half-width ~0.12; SHORT needs kappa_hat >~ 1.6).
- O6: v2.5-magic overlap-corrected classification, three-way: predicted
  SHORT. Priors RESOLVED 3 / AT-THE-BAR 42 / SHORT 55 (SHORT iff
  kappa_hat >~ 0.8).
- O7: every reproduction gate passes at max|dp| <= 1e-5 (both models,
  both datasets, every disjoint n). Prior 90 (halt semantics; scored
  as a unit as in E6).
- O8: higgs extrapolation check, per model: |kappa_hat_b(8192) -
  kappa_hat_b,pool(2048, 4096)| <= 2 pooled SE for BOTH models. Prior
  75 (weakly powered; both models must pass).
- O9: stage-a agreement, per model on magic: |kappa_hat_a,pool -
  kappa_hat_b,pool| <= 2 pooled SE for BOTH models. Prior 70 (stage a
  is weak; disagreement is reported as an estimator finding, not
  set aside).

## Outcome mapping, binding wording (decided now; every branch improves
## the paper; none is adverse to report)

The mapping is keyed to the REGISTERED CLASSIFICATIONS of the two
corrected magic slopes (O5, O6), not to kappa thresholds. Every site
that currently carries the crossing language changes together:
abstract; intro finding (1) parenthetical; Section 4.1 (the v1
crossing sentence, the "record's only resolved real-data attainment
cell" clause, the ext1 sentence, the caveat clause); Appendix D (the
v1 record paragraph and the "Finite-pool support overlap, quantified"
paragraph, which is REWRITTEN to report the measured kappa_hat per
model, the per-n disjoint ratios, the corrected slopes with intervals,
and the retirement of the "further check we have not run" clause);
Table 2 (two new rows, "TabPFN v2.5 (ext., overlap-corrected)" and
"TabPFN v1 (ext., overlap-corrected)", magic, slope and 95% combined
interval, R 48; the caption names the correction and its source); the
conclusion parenthetical; the scope card; the limitations sentence on
finite-pool overlap if any. A new App D table (per-n disjoint-vs-
overlapping SD ratios, linear-extreme predictions, kappa_hat_b(n),
pooled kappa_hat_b, kappa_hat_a) is added with runref tags for the four
new run directories (ovl-v25-magic, ovl-v1-magic, ovl-v25-higgs,
ovl-v1-higgs). The linear-extreme "0.17/0.05" language is replaced by
the measured correction wherever it appears (kept once, as the
kappa = 1 reference row).

Branch table for the two crossings (v1 first, v2.5 second):

(R, S) v1 RESOLVED-ATTAIN, v2.5 SHORT [prior ~8]:
  4.1: "past the cap on real data, v1-magic crosses to attainment and
  the crossing survives overlap correction (-0.64 measured, X [lo, hi]
  corrected, resolved), the record's only resolved real-data
  attainment cell by a trained model, beyond-cap and dataset-dependent;
  v2.5-magic's in-range crossing does not survive it (Y [lo, hi],
  short)". Abstract clause: "extended to $8192$: v1-magic crosses,
  resolved after overlap correction; v2.5-magic falls short of it;
  higgs persists" (16 words vs 15 now: +1; compensating trim, decided
  now: "the shortfall is no artifact" -> "no instrument artifact", -2).
  Intro (1): "the late magic crossings, v1 beyond-cap resolved after
  overlap correction and v2.5 in-range short after it, are scoped
  where measured". Conclusion parenthetical unchanged in form ("the
  late magic crossings, v1 and v2.5, are scoped where measured" -> "the
  late magic crossing, v1's, survives overlap correction and is scoped
  where measured; v2.5's does not").
(R, A) v1 RESOLVED, v2.5 AT-THE-BAR [prior ~6]: as (R, S) with v2.5
  "at the bar after overlap correction, unresolved" at every site;
  abstract "extended to $8192$: v1-magic crosses, resolved after overlap
  correction; v2.5-magic at the bar, unresolved; higgs persists" (17
  words, +2; the same -2 trim).
(A, S) v1 AT-THE-BAR, v2.5 SHORT [prior ~42, the modal branch]: the
  "resolved" label is WITHDRAWN. 4.1: "past the cap on real data,
  v1-magic's measured crossing (-0.64 [-0.67, -0.60] under resampling)
  sits AT THE BAR after overlap correction (X [lo, hi], P(attain) p),
  unresolved, and v2.5's in-range crossing falls short of it (Y [lo,
  hi]): after correction the record holds NO resolved real-data
  attainment cell by a trained model". Abstract clause: "extended to
  $8192$: after overlap correction v1-magic sits at the bar,
  unresolved, v2.5-magic falls short; higgs persists" (16 words, +1;
  the -2 trim). Intro (1): "the late magic crossings do not survive
  overlap correction as attainment (v1 at the bar, v2.5 short; scoped
  where measured)". Conclusion: "(n <= 1024; after overlap correction
  no late crossing is resolved: v1-magic at the bar, v2.5-magic
  short)". Table 2 rows print the corrected values.
(A, A) both AT-THE-BAR [prior ~30]: as (A, S) with v2.5 "at the bar
  after overlap correction, unresolved (Y [lo, hi], P(attain) p)";
  abstract "extended to $8192$: after overlap correction both magic
  crossings sit at the bar, unresolved; higgs persists" (14 words,
  -1; no trim needed).
(S, S) v1 SHORT [prior ~8]: "no crossing survives overlap correction";
  4.1: "past the cap on real data v1-magic's measured crossing does not
  survive overlap correction (X [lo, hi], short), nor does v2.5's (Y
  [lo, hi]): the record holds no real-data attainment cell by a
  trained model at any measured n"; abstract "extended to $8192$: no
  magic crossing survives overlap correction; higgs persists" (11
  words, -4); intro (1): "the late magic crossings do not survive
  overlap correction (scoped where measured)".
(S, A) and (R, R)/(A, R)/(S, R) [priors ~2 each or less]: worded by
  composing the per-crossing phrases above; the same trim rule.
Every branch: the caveat clause "a finite-pool caveat resampling
cannot see" is RETIRED at 4.1 in favor of the measured correction; App
D's "a further check we have not run" is RETIRED; the scope card names
the four ovl arms; the higgs extension rows gain their (further-from-
the-bar) corrected values in the App D table; the abstract stays <= 250
rendered words (currently 248) under the stated trims; O5/O6 misses are
reported in place like every other registered miss.

O7 MISS (gate failure): the affected model's stage-b arm halts, the
fallback kappa_hat_a governs for that model, and the halt is disclosed
wherever the correction is cited. O8 MISS: the extrapolation
assumption is disclosed as tested-and-failed on higgs at the correction
site, with the direction of the failure (kappa rising or falling with
n) stated; the magic correction still uses kappa_hat_b,pool (the
registered rule) with the sensitivity (n = 4096 alone) printed beside
it. O9 MISS: the two estimators' disagreement is printed in the App D
table with both SEs; stage b governs.

## Deviation policy

Deviations logged in the deviations log and disclosed at scoring; no scoring
before registered cell counts complete; the scorer scripts/exp/
ovl_score.py and the runner scripts/exp/ovl_disjoint.py are committed
before any cell runs and before any stage-a number is computed; the
queue script echoes this file's sha256 at launch.

## RESULTS, scored 2026-08-18 same-day (registered counts met: four
## stage-b arms, 4 + 4 + 3 + 3 cells, every partition count as
## registered, zero skipped blocks; every reproduction gate exact 0.0;
## queue 01:03-01:27, 24 min wall; scorer ovl_score.py at commit
## 6afed71, unchanged; stage a computed by the same scorer AFTER the
## stage-b queue completed)

Stage a (analysis-only, from the stored matrices; consistency gates
passed: sd_mean to 1e-9, f_bar within 0.05 pp of the printed values):
pooled kappa_a over 1024-8192: v2.5-magic 1.33 +/- 0.65, v1-magic 1.11
+/- 0.59 (v2.5-higgs 1.49 +/- 0.67, v1-higgs 2.15 +/- 0.70); per-n
jackknife SEs 0.9-1.9, as forecast (weak).

Stage b (disjoint arms; per-n SD ratio disjoint/stored, linear-extreme
prediction in parentheses):
- v2.5-magic: 512 1.093 (1.017); 1024 1.009 (1.036); 2048 1.118
  (1.075); 4096 1.228 (1.170). kappa_b(4096) 1.31 [0.68, 2.07];
  POOLED kappa_b 1.40 [0.87, 2.14].
- v1-magic: 512 1.059; 1024 1.016; 2048 1.105; 4096 1.217 (same
  linear-extreme values). kappa_b(4096) 1.25 [0.88, 1.77]; POOLED 1.28
  [0.99, 1.80].
- v2.5-higgs (secondary): 2048 1.063 (1.027); 4096 1.075 (1.055); 8192
  1.103 (1.121). POOLED 0.99 [0.72, 1.51]; kappa(8192) 0.85 [0.54,
  1.36] vs pooled(2048, 4096) 1.54 +/- 0.44: diff -0.68 +/- 0.45.
- v1-higgs (secondary): 2048 1.020; 4096 1.052; 8192 1.168. POOLED
  1.21 [0.87, 1.83]; kappa(8192) 1.35 [0.92, 1.98] vs 0.90 +/- 0.44:
  diff +0.45 +/- 0.48.
- Within-arm secondary estimator (V_disj / V_all, fac-corrected; the
  registered "reported, not governing" check): v2.5-magic 0.73 / 0.79 /
  0.77 / 0.79 at 512-4096; v1-magic 0.74 / 0.82 / 0.84 / 0.87;
  v2.5-higgs 0.77 / 0.79 / 0.80; v1-higgs 0.91 / 0.93 / 0.97 (2048 /
  4096 / 8192). Agreement check V_all / V_ovl(stored): 0.96-1.18 on
  magic (1.12 / 1.18 for v2.5 and 1.08 / 1.13 for v1 at 2048 / 4096;
  the two models share the same stored draws and the same partitions),
  0.99-1.09 on higgs. [Corrected 2026-08-18 after the artifact check:
  this parenthetical first read "1.12-1.18 ... for both models".]

Corrections (Delta_lin recomputed exactly: 0.1643 magic, 0.0480 higgs;
kappa_hat = pooled kappa_b per the registered rule):
- v2.5-magic: measured -0.508 [-0.545, -0.470] -> corrected -0.279
  [-0.375, -0.142], P(attain) 0.000: SHORT (kappa = 1 reference:
  -0.344).
- v1-magic: measured -0.640 [-0.669, -0.601] -> corrected -0.429
  [-0.486, -0.326], P(attain) 0.011: SHORT (kappa = 1: -0.475).
- v2.5-higgs: -0.123 -> -0.076 [-0.096, -0.044]; v1-higgs: -0.419 ->
  -0.361 [-0.385, -0.322] (further from the bar, as registered).

| unit | registered | measured | outcome |
| --- | --- | --- | --- |
| O1 | v2.5-magic pooled kappa_b CI excludes 0 | [0.87, 2.14] | HIT |
| O2 | v1-magic pooled kappa_b CI excludes 0 | [0.99, 1.80] | HIT |
| O3 | v2.5-magic pooled kappa_b >= 0.5 | 1.40 | HIT |
| O4 | v1-magic pooled kappa_b >= 0.5 | 1.28 | HIT |
| O5 | v1-magic corrected: AT-THE-BAR (priors R 15 / A 75 / S 10) | SHORT (-0.429 [-0.486, -0.326]) | MISS (the 10-percent branch) |
| O6 | v2.5-magic corrected: SHORT (priors 3 / 42 / 55) | SHORT (-0.279 [-0.375, -0.142]) | HIT |
| O7 | every reproduction gate <= 1e-5 | 0.0 exactly, all 14 cells | HIT |
| O8 | higgs kappa(8192) within 2 SE of pooled(2048, 4096), both models | -0.68 +/- 0.45; +0.45 +/- 0.48 | HIT |
| O9 | stage-a pooled within 2 SE of stage-b pooled, both models | -0.06 +/- 0.73; -0.17 +/- 0.63 | HIT |

Ledger: 8 HIT + 1 MISS (9 units).

OUTCOME-MAPPING EXECUTION (registered branch (S, S), v1 SHORT / v2.5
SHORT under the governing estimator): the "resolved" label is
WITHDRAWN; the abstract clause becomes the (S, S) form; 4.1, intro (1),
App D, Table 2, the conclusion and the scope card follow the mapping
verbatim; the App D overlap paragraph is rewritten around the measured
kappa and the corrected slopes; the "further check we have not run"
clause and the 4.1 caveat clause RETIRE.

POST-HOC DESCRIPTIVE SENSITIVITY, disclosed (not registered, not
governing; scripts/exp/ovl_sensitivity.py, written after scoring): the
registered secondary (within-arm) estimator turned out an order of
magnitude MORE PRECISE than the registered primary. A synthetic
coverage check under the linear model (kappa = 1 by construction; N,
n, m, P, R, Q as the magic 4096 cell; 120 replications, 400-replicate
bootstraps): primary estimator SD 0.57, 95% percentile-bootstrap
coverage 0.93, mean interval width 2.1; within-arm estimator SD 0.059,
coverage 0.87 (percentile and basic alike; the partition bootstrap
under-disperses by ~15%), mean width 0.20. Both are unbiased. On the
data, the primary's excess over the within-arm estimate on magic
(1.3-1.4 vs 0.8) is carried by the disjoint arm's own overlapping-block
variance sitting 8-18% ABOVE the stored 48-draw set's at 2048/4096
(V_all/V_ovl 1.08-1.18; a ~1 SE fluctuation of one draw set, shared by
both models). [Corrected 2026-08-18 after the artifact check: first
written as "12-18% below".] The coverage-check numbers above are
produced by scripts/exp/ovl_coverage_sim.py (committed dd156fb;
output ovl_coverage_sim.json; 120 replications, B = 400, seeds 1000+rep),
added after the artifact check noted they had no producing artifact.
A further post-hoc descriptive, added after the critique's review asked
what the extension reads without the 8192 extrapolation
(ovl_sensitivity.py, commit c3bf4b2): the DIRECT disjoint-arm slope
over the disjoint window (magic 1024/2048/4096; higgs 2048/4096/8192),
needing no correction: v1-magic -0.450 [-0.486, -0.412] (stored
overlapping arm over the same cells -0.565), v2.5-magic -0.308
[-0.348, -0.269] (-0.433), v2.5-higgs -0.084, v1-higgs -0.392; both
magic slopes short. Pooled within-arm kappa: v2.5-magic 0.775, v1-magic
0.837, v2.5-higgs 0.789, v1-higgs 0.935. Corrected slopes under it:
v2.5-magic -0.381 [-0.414, -0.338] SHORT; v1-magic -0.502 [-0.528,
-0.460], P(attain) 0.395, AT-THE-BAR; higgs -0.086 / -0.374 SHORT.
Consequence for the wording: the registered branch (S, S) governs the
classification word ("does not survive overlap correction"; v1-magic
SHORT), and the paper prints the within-arm reading beside it
("short, at most at the bar"). Under EVERY estimator on record (the
registered primary, the within-arm secondary, the linear extreme, and
stage a) neither magic crossing is a resolved attainment after
correction and v2.5-magic is short; the abstract's summary ("no magic
crossing survives overlap correction") holds under all of them. Had
the within-arm estimator been registered as primary, O5 would have
scored HIT (AT-THE-BAR) and the v1-magic classification word would be
"at the bar" rather than "short"; that difference is printed, not
decided. Lesson logged in the deviations log: when two estimators of one
estimand are registered, register the precision argument with them.

## PREMISE CORRECTION, 2026-08-18 (after the critique; disclosed)

This registration stated: "Higher-order Hoeffding components attenuate
faster, (1-f)^2 for a degenerate second-order term, so kappa is not
bounded by 1 in principle." That statement is WRONG. For an
exchangeable statistic of an n-subset drawn without replacement from a
pool of i.i.d. rows, the correlation between two independent draws
sharing a fraction f of their rows is at most f: the order-k Hoeffding
component correlates at ~f^k <= f, and the second-order term's
pool-conditional variance is (1 - f^2) times its i.i.d. value, not
(1 - f)^2 (the earlier derivation dropped the cross term between the
pool mean and the within-pool sum). Hence the finite-pool deflation is
at least (1 - f) and kappa <= 1: the linear extreme is the CEILING for
every exchangeable statistic, not merely "the worst case for a mean-like
statistic". Consequences, applied openly:
- The governing estimator's point estimates on magic (1.28 [0.99, 1.80]
  v1; 1.40 [0.87, 2.14] v2.5) sit above the ceiling; that is a noise
  excursion of the registered (noisy) estimator, whose intervals reach
  0.99 and 0.87, and it explains why the precise within-arm estimator
  (0.84 / 0.78, admissible) disagrees with it. The registered
  classification word for v1-magic (SHORT under the uncapped
  estimator) rests on an inadmissible point.
- Unit O5 stays scored as registered (MISS on the uncapped statistic;
  no re-scoring; the ledger is unchanged), and this correction is
  disclosed here, in the deviations log, and in the manuscript.
- The manuscript's adopted reading is the admissible one, and it is the
  same under every admissible estimator on record: v1-magic AT THE BAR
  after correction (kappa = 1 ceiling: -0.475 [-0.504, -0.437],
  P(attain) 0.04, the interval straddling the bar; within-arm 0.84:
  -0.502 [-0.528, -0.460], P(attain) 0.40), short only on the disjoint
  arm's own 1024-4096 window (-0.45 [-0.49, -0.41], no extrapolation);
  v2.5-magic SHORT under every admissible kappa (kappa = 1: -0.34; 0.78:
  -0.38; disjoint window -0.31). This is branch (A, S) of the registered
  outcome mapping, whose pre-worded text is applied verbatim
  ("v1-magic sits at the bar, unresolved; v2.5-magic falls short; the
  record holds no resolved real-data attainment cell by a trained
  model").
- Lesson (second of the day on this arm): a registered estimator needs
  its admissible range registered with it; a point outside the range is
  a diagnostic, not a result.

## FINAL WORDING RECORD, 2026-08-18 (after the critiques)

The manuscript's final wording is branch (A, S) under the ceiling
premise correction above, with the registered estimator's reading
printed and labelled (not adopted): abstract "on magic no late crossing
survives overlap correction (v1-magic short to at the bar, v2.5
short)"; 4.1 and App D print the ceiling reading (-0.475 [-0.504,
-0.437], P(attain) 0.04), the post-hoc within-arm reading (-0.50
[-0.53, -0.46], P 0.39), the correction-free direct disjoint-window
slope (-0.45 [-0.49, -0.41]), and the uncapped registered value (-0.43,
labelled); Table 2's corrected rows carry the within-arm reading with
the ceiling and direct values in the caption; Table 4 carries an
"admissible readings" block. Ledger: this registration's 9 units stand
as scored (8 HIT + 1 MISS).
