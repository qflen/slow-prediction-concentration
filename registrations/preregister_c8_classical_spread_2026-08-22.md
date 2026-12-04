# Pre-registration: classical refit anchors for the spread instrument (arm CA) and a dimension grid on Nagler's design (arm DS), 2026-08-22

Filed 2026-08-22 05:05-05:12 local time (file mtime), before any registered cell. Runner
extension committed 0f30293 (variance_vs_n.py --model classical);
scorer ca_score.py committed fb1b228 and the queue script run_ca.sh
0f37ec5 before the first cell. Governing: the schedule ("re-examine
every inherited 'X is post-submission' and ask whether the reason still
holds today"); the post-submission list item 1; the critique's category
(iii) item 2, "the experiment that would most change the score".

## 1. What is being asked, and why it was never run

Table 1 (the deletion exponent) carries classical refit anchors; Table 2
and Figure 1 (the spread instrument, the lead result) carry none. The critique's hypothesis: every trained model is flatter on higgs
(d = 28) than on magic (d = 10), and v1 reaches the rate on Nagler's
five-dimensional design past n = 1000, which is the signature of a
nonparametric learner whose variance rate slows with dimension (the
"price of locality" the paper names but never tests on the spread
instrument). If classical learners also sit at -0.1 to -0.3 on higgs,
the shortfall is a property of the learning problem; if a parametric
learner attains -0.5 on the same draws, the paper's reading strengthens.
The arm was never run for scheduling reasons only (ran out of time); its cost is CPU minutes; it does not touch the MPS.

PILOT DISCLOSURE: to verify the code path, a four-support, three-cell
pilot (n = 64, 256, 1024; magic; logreg, knn-sqrt, xgb) was run into the
a scratch check before this file was written. Its slopes (-0.43, -0.22,
-0.26 on sd_mean) were seen before the priors below were written; they are
pilot numbers (labelled so, unused for any claim) and the priors are
pilot-informed. No higgs pilot was run.

## 2. Arm CA: protocol (the K10 instrument, unchanged)

- Runner: variance_vs_n.py --model classical --classical <name>
  --dataset {higgs, magic} --ns 64 128 256 512 1024 2048 4096 8192
  --reps 48 --order-reps 8 --n-query 50 --store-probs, in the project
  venv (.venv), CPU, serial, one learner at a time. Supports are the
  production draws (rng 10_000 + r, single class-balance redraw), so the
  first 48 draws coincide with every production arm's first 48 draws on
  the same dataset; queries are the first 50 held-out rows, unfiltered.
- Learners (refit from scratch on every support): logreg, xgb, mlp (the
  Table 1 configurations, through influence_decay_refit.build with seed
  0), knn (k = 5, the R1b local learner), knnsqrt (k = round(sqrt n), a
  consistent local rule whose spread law is n^{-1/4} by construction),
  rf (100 trees). Twelve arms (6 learners x 2 datasets).
- Statistic per arm: the OLS slope of log sd_mean on log n over the
  unconfounded cells (V >= 3F; order-invariant learners have F = 0
  exactly) of three windows: shipped (64-1024), extension (1024-8192),
  full (64-8192); the registered support-resampled 95 percent interval
  (paired draw-index resampling, B = 10^4, default_rng(0), the
  spread_support_ci convention) and P(attain) = P(slope <= -1/2). Magic
  extension slopes are additionally printed overlap-corrected at the
  ceiling (kappa = 1) and at the within-arm kappa = 0.8 of the   disjoint arm, slope_corr = slope_meas + kappa Delta_lin with Delta_lin
  from the stored support indices exactly as ovl_score.py computes it;
  the ceiling value governs the magic extension units below.
- Vocabulary (App S): "attains" = point estimate <= -1/2; "resolved" =
  the support interval lies entirely on one side of -1/2; "short" = point
  estimate > -1/2; "at the bar" = interval contains -1/2.

## 3. Prediction units (priors pilot-informed, stated before any cell)

- CA1 logreg-higgs, extension window 1024-8192: attains (prior 80%).
- CA2 logreg-magic, extension window, ceiling-corrected: attains (65%).
- CA3a logreg-higgs, shipped window 64-1024: SHORT (70%).
- CA3b logreg-magic, shipped window: SHORT (60%; pilot -0.43).
- CA4 knnsqrt: full-window slope within [-0.35, -0.15] on both datasets
  (its n^{-1/4} law) (80%).
- CA5 knn (k = 5): full-window slope > -0.15 on both datasets
  (non-vanishing spread by construction) (80%).
- CA6 xgb: short on both datasets over both the shipped and the
  extension window (80%).
- CA7 rf: short on both datasets over the full window (65%).
- CA8 (the dimension-ordering test): for every learner except knn (whose
  spread does not vanish), the higgs shipped-window slope is flatter
  (less negative) than the magic one (60%).
- mlp: descriptive only (non-convex optimisation noise; no unit).

## 4. Outcome mapping (pre-worded; the registered wording binds)

Table 2 gains a "classical (refit)" block: six rows, shipped-window slope
with support interval and extension slope per dataset, with the magic
extension rows carrying the ceiling correction like the trained rows.
Figure 1 gains the refit logistic regression as a grey reference curve
on both panels (shipped window), labelled "logreg (refit)"; the other
learners stay in Table 2 only. The claims table and App S vocabulary
are updated to name the classical anchors.

Branch X (CA1 and CA2 hit; CA3a or CA3b hits, i.e. logreg short in at
least one shipped window): Section 4.1 "Instrument" gains: "Refit
classical learners on the same draws calibrate the instrument:
logistic regression, the parametric reference, reads <slope> on higgs
and <slope> on magic over the shipped window, short like every trained
model, and attains the rate over the extensions (<slopes>, resolved),
where the trained models stay short; a sqrt(n)-nearest-neighbour rule
sits at <slope>, its n^{-1/4} law; XGBoost at <slope> (Table 2)." The
"Nagler's testbed" paragraph's discriminating sentence gains "and on
the same higgs draws a refit logistic regression attains the rate past
n = 1024 while every trained arm stays short". Intro finding (1) gains
the parenthetical "(a refit logistic regression on the same draws
attains it past n = 1024)". The conclusion gains one clause: "a refit
parametric learner attains the rate on the same draws over the same
extension, so the shortfall is the models', not the data's". The
abstract's last sentence becomes "on the higgs extensions it does not
(two arms steepen, all short) while refit logistic regression does: the
shortfall is no instrument artifact", and the words are given back from
the third finding's parentheticals ("one protocol", "window
aggregate"), never from a count or a scope qualifier; the abstract
stays at or under 250 rendered words.

Branch Y (CA3a and CA3b both miss, i.e. logreg attains inside the
shipped window on both datasets, and CA1/CA2 hit): the same sites with
"inside the shipped window and over the extensions" in place of the
extension-only scope, which is the stronger reading.

Branch Z (CA1 misses: logreg short over the higgs extension): the
abstract's clause "the shortfall is no instrument artifact" is WITHDRAWN
at every site in favour of "on higgs the extensions leave every learner
short, a refit logistic regression included, so the higgs record cannot
separate the weights from the window; magic and Nagler's design carry
the contrast"; intro finding (1), Section 4.1, and the conclusion carry
the same re-scope; the title claim keeps its support from the witness
contrast (randomized copies reach the bar where the trained weights do
not, on the same draws) and loses the instrument-validation clause on
higgs; the abstract's compensating words come from the same
parentheticals. This branch is reported in full wherever the
instrument's validity is claimed.

Branch W (CA1 hits, CA2 misses): Branch X with the logreg clause scoped
to higgs and the magic extension sentence reading "on magic logistic
regression reads <slope> corrected, at the bar / short", stated beside
the trained crossings.

CA8: if it hits, Section 4.1 (or App D, if page 9 cannot carry it)
gains: "the higgs-flatter ordering holds for the refit classical
learners as well (d = 28 against 10), so part of the cross-dataset
ordering is the data's; the within-dataset attainment contrast with
logistic regression is what survives it". If it misses: "the
higgs-flatter ordering of the trained models is not shared by the refit
learners, so it is the models', not the data's".

Every miss is reported in place (the Table 2 caption scores the units)
and enters the ledger; counts in words and digits at both sites.

## 5. Arm DS: dimension grid on Nagler's design (TabPFN v1, pinned 0.1.8)

Question: does v1's attainment on Nagler's five-dimensional design past
n = 1000 survive added dimensions, i.e. is the higgs shortfall the
dimension's? Design that isolates dimension from function complexity:
Nagler's exact target p0(1 | x) = 1/2 + sin(x_1 + ... + x_5)/2 on the
first five coordinates, with d - 5 pure-noise coordinates appended
(X ~ N(0, I_d)), d in {10, 28} (magic's and higgs's dimensions), one
arm each, the amd1 spread protocol (tabpfn_v1_arms.py spread, ns
64-8192, reps 48, order-reps 8, 100 fixed queries, .venv-tabpfn-v1,
CPU). Runner extension: a --dims argument to the synthetic generator
(committed before any cell).
- DS1: at d = 10, the registered spread statistic over 1024-4096 attains
  (prior 65%). DS2: at d = 28, it does not attain over 1024-4096 (prior
  55%). DS3: the 64-1024 slope is flatter at d = 28 than at d = 5
  (-0.30 on record) (prior 70%).
- Mapping: DS lands in Section 4.1's "Nagler's testbed" paragraph as one
  sentence per branch. DS1 hit + DS2 hit: "with noise dimensions added
  to his design the same checkpoint attains past the bend at d = 10 and
  not at d = 28, so dimension alone delays the rate for the untrained
  part of the problem; the higgs extension record is read against that".
  DS2 miss (attains at d = 28): "the checkpoint attains past the bend at
  d = 28 on his design, so dimension does not explain the higgs
  shortfall". DS1 miss: "attainment on his design is specific to d = 5;
  the testbed contrast is scoped to it". The abstract does not change
  for DS; intro (1) does not change.
- GO gate: runs after CA is scored, if and only if the Sep 12 hard stop
  leaves a same-day scoring and integration window; priced at about 20
  minutes per dimension from the amd1 log (R = 200 took 32 minutes for
  all eight cells; R = 48 scales to about 8-10 minutes plus fixed
  costs). Descope rule: if the d = 28 arm's n = 8192 cell projects past
  60 minutes, the grid stops at 4096 (DS1-DS3 unaffected).

## 6. GO gate for CA, costs, and queue

GO condition: the objection is on the record (the critique, category (iii)
item 2) and the cost is CPU minutes that displace nothing; the critique's
objection table (the 2026-08-22 presentation registration section 6(f)) decides
only the queue position. Priced: 12 arms x 8 cells x 56 fits; logreg and
knn seconds per cell, xgb/rf/mlp up to a few seconds per fit at 8192;
about 30-60 minutes total, serial, CPU. Halt rule: any learner whose
single cell exceeds 20 minutes is dropped at that n (disclosed). Scoring
the same day, all twelve arms together, no cell scored before its arm
completes. Run dirs manifested per arm; scope block updated.

## Run log

- 05:14:07 local (from the queue log): queue launched (run_ca.sh, CPU, serial: higgs then magic,
  logreg, knnsqrt, knn, xgb, rf, mlp), log scripts/exp/ca_queue.log.


## RESULTS, arm CA (queue 05:14-05:32 local; scored 05:36 local; ca_score.py fb1b228 with the one-line unit-helper fix 5b5f073, see the deviations log; scripts/exp/ca_score.json, ca_score.log)

Twelve arms, 96 cells, 18 minutes CPU. Slopes of log sd_mean on log n
(support-resampled 95 percent intervals, P(attain)):

- logreg-higgs: shipped -0.517 [-0.54, -0.50], P 0.96 (attains at the
  point, at the bar); extension -0.530 [-0.56, -0.50], P 0.96 (attains
  at the point, at the bar); full -0.524 [-0.54, -0.51], P 1.00
  (attains, resolved).
- logreg-magic: shipped -0.453 [-0.48, -0.42] (short, resolved);
  extension -0.624 [-0.66, -0.59] as measured; at the within-arm kappa
  0.8: -0.493 (at the bar); at the ceiling kappa = 1: -0.460 [-0.50,
  -0.42] (short at the point, the interval touching the bar); full
  -0.525 measured, -0.462 at the ceiling.
- knnsqrt: higgs -0.273 / -0.303 / -0.272 (shipped / extension / full);
  magic -0.294 / -0.450 (-0.285 at the ceiling) / -0.350 (-0.287).
- knn (k = 5): higgs -0.020 / -0.040 / -0.022; magic -0.090 / -0.228
  (-0.064 corrected) / -0.138 (-0.075). Non-vanishing, as constructed.
- xgb: higgs -0.241 / -0.408 / -0.319; magic -0.288 / -0.441 (-0.276
  at the ceiling) / -0.350 (-0.287). Short everywhere.
- mlp: higgs -0.047 over the shipped window (its optimisation floor
  confounds the extension, V < 3F from 2048); magic -0.359 / -0.256
  (-0.168) / -0.329.
- rf: its fixed-seed bootstrap noise is a flat floor of 0.045 (higgs)
  and 0.03 (magic) that the support-draw spread does not clear at 3x on
  any higgs cell and only on magic's three smallest cells (shipped
  -0.241 [-0.29, -0.19]); reported as confounded under the registered
  rule.

Units: CA1 HIT; CA2 MISS (the ceiling correction takes logreg's magic
extension from -0.62 to -0.46); CA3a MISS (logistic regression attains
INSIDE the shipped window on higgs, the stronger branch for higgs);
CA3b HIT; CA4 MISS by 0.0003 (knnsqrt-magic full -0.3503 against the
registered [-0.35, -0.15] band; scored as registered); CA5 HIT; CA6 HIT;
CA7 UNEVALUABLE (rf-higgs has no unconfounded cell); CA8 MISS: the
scorer's all-or-none helper returns unevaluable because rf is, but the
registered universal statement ("every learner except knn is flatter on
higgs") is falsified by logistic regression (higgs -0.517 is steeper
than magic -0.453), and a falsified universal is a miss whatever the
unevaluable member reads; XGBoost, MLP, and knnsqrt are flatter on
higgs. 4 HIT / 4 MISS / 1 unevaluable; ledger 36 -> 37 registrations,
183 -> 192 units, 54 -> 58 misses, 3 -> 4 unevaluable.

Branch: W with the higgs reading strengthened by CA3a's miss. The
parametric reference attains the one-layer rate on higgs inside the
shipped window and over the extension, on the same draws and queries
where every trained model is short; on magic it is short inside the
window and attains over the extension as measured (at the bar after
the within-arm correction, short at the ceiling). The dimension-
ordering test splits: the nonparametric refit learners share the
trained models' higgs-flatter ordering, the parametric one does not.

Post-hoc descriptive (not a registered unit, disclosed as such): a
learner whose asymptotic spread rate is n^{-1/2} by theory (logistic
regression, n/d >= 100 on magic's extension) calibrates the overlap
attenuation independently: the kappa at which its magic extension
reads exactly -0.5 is 0.76 [0.52, 1.00], which agrees with the within-arm estimate (0.78-0.84) and sits below the ceiling; printed in
Appendix D beside the other readings.

Integration per section 4, Branch W (+ CA3a): Table 2 classical block;
Figure 1 logreg (refit) reference curve; Section 4.1 Instrument
sentence; the Nagler's-testbed discriminating sentence; intro finding
(1) parenthetical scoped to higgs; conclusion clause; abstract clause
"while refit logistic regression attains it on the same higgs draws";
CA8's split sentence in 4.1 or App D.
- 05:36:18 local: arm DS queue launched (run_ds.sh; d = 10 then d = 28; log scripts/exp/ds_queue.log).

## RESULTS, arm DS (queue 05:35-05:47 local, 6 minutes per dimension; scored 09:35 local; ds_score.py; scripts/exp/ds_score.json)

Registered spread statistic, support-resampled intervals, P(attain):
- d = 5 (the amd1 reference, reproduced by the scorer): shipped -0.304
  [-0.32, -0.29]; bend 1024-4096 -0.537 [-0.55, -0.52] (attains,
  resolved); extension 1024-8192 -0.599 [-0.61, -0.59].
- d = 10: shipped -0.074 [-0.12, -0.03] (short, resolved); bend -0.528
  [-0.55, -0.50], P 0.97 (attains at the point, at the bar); extension
  -0.586 [-0.60, -0.57] (attains, resolved).
- d = 28: shipped +0.162 [+0.11, +0.22] (the spread RISES through the
  shipped window); bend -0.593 [-0.64, -0.53] (attains, resolved);
  extension -0.598 [-0.63, -0.56] (attains, resolved).
Units: DS1 HIT; DS2 MISS (the checkpoint attains past the bend at
d = 28); DS3 HIT. Ledger: units 192 -> 195, misses 58 -> 59 (the CA/DS
registration counts as one).
Mapping (DS2 miss + DS3 hit): Section 4.1's testbed paragraph states
that with noise dimensions added to his design the same checkpoint
still attains past the bend (-0.53 at d = 10, -0.59 at d = 28 over
1024-4096) while the bend moves later (the 64-1024 window reads -0.07
and +0.16 against -0.30 at d = 5): dimension delays the rate on his
design, it does not remove it, so the higgs shortfall over 1024-8192
is not the dimension's. The abstract and intro (1) do not change.
