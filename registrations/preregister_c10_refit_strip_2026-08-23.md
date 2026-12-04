# Pre-registration: arm RS, the classical refit spectrum on the strip (priority 4(a)), 2026-08-23

Filed 2026-08-23 (mtime is the record), BEFORE any cell. Governing:
the 2026-08-23 parent registration section 6(a); the schedule's arm
4(a). Scorer: scripts/exp/rs_score.py, committed before the first
cell (the commit is named in the run log). Runner: the committed
scripts/exp/variance_vs_n.py --model classical (unchanged; the CA
code path of preregister_c8_classical_spread_2026-08-22.md), which
reproduces the arm-SA support draws by construction (draw r seeded
default_rng(10_000 + r) over each strip pool; single class-balance
redraw), verified per cell by support_indices EQUALITY against the
stored scripts/exp/sa_<dataset>.json (the sb_score.py check); any
inequality HALTS the arm (a runner bug, not a result).

## 1. Cells and prices

Three learners x twelve strip datasets x ns {64, 128, 256, 512},
R = 24, 50 queries (each dataset's first 50 held-out rows,
unfiltered), --store-probs:
- logreg: the CA Table 1 configuration (sklearn default L2, the
  influence_decay_refit build);
- knnsqrt: StandardScaler + KNeighborsClassifier(k = round(sqrt(n)));
- xgb: the CA Table 1 configuration (100 trees).
CPU only (no MPS use); queue scripts/exp/run_rs.sh, one learner grid
at a time, per-dataset timeout 300 s, per-learner gate 40 min, arm
gate 2 h wall-clock; a gated dataset is disclosed and its units score
on the completed cells if at least nine datasets complete, else the
affected units are unevaluable. Machine-idle rule per the standing registration (printed in the queue log at launch). Priced from arm
CA (18 min for 12 higgs/magic arms at R = 48 to 8192): minutes per
learner here; the gates are generous.

## 2. Statistic

Per (learner, dataset): the K10 slope, OLS of log(query-mean SD of
the predicted probability across the R draws) on log n over 64-512,
with the paired draw-index support-resampling 95 percent interval
(B = 2000, default_rng(0)) and P(attain), exactly sa_score.py's
window scorer; the kappa = 1 ceiling correction printed where the
512-row draws share more than 5 percent of the pool (the SA
convention); the order floor does not apply (classical refits are
deterministic given the support; the sa draws' stored floors govern
the trained arms only). Spearman correlations use average ranks
(scipy.stats.rankdata), the a6daee7 convention.

## 3. Units and priors (fixed before any cell)

- RS1a: Spearman(average ranks) between the reference model's (v2.5)
  fourteen slopes and the sqrt(n)-NN refit's fourteen slopes is at
  least +0.5. The fourteen: the twelve strip datasets on 64-512 (sa-*
  for v2.5; this arm for knnsqrt) plus higgs and magic on 64-1024
  (the stored K10/K10b and ca-knnsqrt values: v2.5 -0.12, -0.34;
  knnsqrt -0.27, -0.29). Prior 0.6.
- RS1b: the same for TabICLv2's fourteen slopes (sb-* strip; K10
  higgs -0.28, magic -0.37). Prior 0.6.
- RS2: on both pol and wilt the sqrt(n)-NN refit's 64-512 slope is at
  or below -1/2 at the point estimate. Prior 0.6. (XGBoost's pol and
  wilt values are printed beside it, descriptive.)
- RS3: logistic regression reaches the rate (point estimate at or
  below -1/2) on at least nine of the twelve strip datasets. Prior
  0.7.
- RS4: XGBoost is short (point estimate above -1/2) on at least nine
  of twelve. Prior 0.7.
Ledger: +1 registration with scored units, +5 units.

## 4. Outcome mapping (pre-worded; the registered wording binds)

BRANCH S (RS1a AND RS1b hit; the tracking holds): the thesis keeps
"like consistent local learners" with the strip as its evidence.
Integration is ONE SENTENCE in the strip subsection and ONE ROW in
the claims table, plus a compact App L table (twelve rows: logreg,
knnsqrt, xgb slopes with intervals and ceilings) as the carrier:
- The sentence (values filled from the scorer): "Refit on the same
  draws, logistic regression reaches the rate on <a> of twelve,
  XGBoost stays short on <b>, and the sqrt(n)-NN rule orders the
  datasets with the two trained families (Spearman <r1> and <r2>
  over fourteen datasets): across the strip too, the trained models
  sit with the local refits, not the parametric anchor."
- Claims row: arm RS, the five units, hits and misses in words and
  digits.
- RS2 hit adds to the pol/wilt clause where the saturation caveat
  lives: "the local refits reach it there too". RS2 miss: "the local
  refits do not reach it there (sqrt(n)-NN <pol>, <wilt>)", and the
  saturation caveat stands unchanged.
- RS3 or RS4 miss: the sentence's count states the measured count,
  and the miss is named in the claims row (a miss stays a miss).
BRANCH U (RS1a or RS1b below +0.5; the tracking fails): the thesis is
scoped to higgs and magic at its statement sites: the intro's thesis
sentence and the spread section's reading say "on the two production
datasets the models sit with the local refits; on the strip the
ordering is not shared (Spearman <r1>, <r2>)"; the title rule's
consequence fires (the runner-up T2 is disqualified as a universal;
T3 becomes the runner-up; the adopted title is unchanged); the same
App L table and claims row are integrated (the record is the record);
RS2-RS4 map as above.
Either branch: integration only after M1 (parent registration
section 6); same-day scoring; the ledger and App P in words and
digits; the strip subsection's tally line gains the arm.

## 5. GO gate

The scorer committed; the queue log prints the machine-idle check and
the registration's sha256; the same-draws check passes on the first
completed dataset (else HALT). No MPS process may be displaced (CPU
arm).

## Run log (clock times from `date` and file mtimes)
- 05:51 scorer rs_score.py committed at 6790240 (a feature branch, reviewed and merged as bc1d365) BEFORE any cell; queue
  script run_rs.sh at 7f646bf; the runner's classical path unchanged
  (the --logreg-c option added for arm MA leaves the default path
  byte-identical; factory-level tests in tests/test_exp_tooling.py,
  15/15 green here after the merge).
- 05:51:41 GO: arm RS queue launched (run_rs.sh, background;
  idle check at launch: memory free 57 percent, no python process on
  the MPS, load 5.6; the queue log carries its own idle print,
  registration sha256 and git HEAD bc1d365).

## RESULTS, arm RS (queue 05:51:36-05:52:19 local, 36 cells, 43 s CPU; scored 05:52 by rs_score.py 6790240; scripts/exp/rs_score.json; same-draws check PASSED on all 36 cells (support_indices equal to arm SA's); v2.5 and TabICLv2 window slopes reproduced from the stored artifacts within 1e-9 on 12/12 each; twelve of twelve datasets complete for every learner; 36 run directories manifested)

Slopes of log sd_mean on log n over 64-512 (support-resampled 95
percent intervals; ceiling corrections printed where they apply):
- logreg: churn -0.60 [-0.66, -0.52] ATTAINS RESOLVED; pol -0.52
  [-0.57, -0.47] attains at the point, at the bar; phoneme -0.47,
  covertype_b -0.47, eye_movements -0.46, electricity -0.46,
  house_16h -0.45 (all at the bar); jm1 -0.40, numerai -0.40,
  miniboone -0.36, wilt -0.33, credit_gmsc -0.23 (short, resolved).
  TWO of twelve attain at the point.
- knnsqrt: every dataset short, resolved (-0.41 pol to -0.14
  credit_gmsc); pol -0.41, wilt -0.34.
- xgb: short resolved on eleven (-0.38 miniboone to -0.19 numerai);
  pol -0.64 [-0.73, -0.54] ATTAINS RESOLVED.
- Spearman (average ranks) across the fourteen datasets: v2.5 vs
  knnsqrt +0.354; TabICLv2 vs knnsqrt +0.341.

Units: RS1a MISS (+0.354 < +0.5); RS1b MISS (+0.341 < +0.5); RS2
MISS (knnsqrt pol -0.406, wilt -0.337, neither at or below -1/2);
RS3 MISS (logreg attains at the point on two of twelve, churn
resolved and pol at the bar, against the registered nine); RS4 HIT
(xgb short on eleven of twelve; the exception is pol, -0.64,
resolved). 1 HIT / 4 MISS / 0 unevaluable. Ledger: 41 -> 42
registrations with scored units, 235 -> 240 units, 69 -> 73 misses.

BRANCH U (RS1a or RS1b below +0.5): the registered mapping governs.
(1) The thesis is scoped to higgs and magic at its statement sites:
the intro's thesis sentence and the spread section's reading say the
models sit with the local refits ON THE TWO PRODUCTION DATASETS,
and on the strip the ordering is not shared (Spearman +0.35, +0.34).
(2) The title rule's consequence fires: the registered runner-up T2
(the local-learner reading as a title) is DISQUALIFIED as a
universal; T3 ("Support Sensitivity of Shipped Tabular Foundation
Models Against the One-Layer Rate") becomes the runner-up for the
closing A/B; the adopted title is unchanged; the standing registration carries the dated amendment and the TITLE_B constant
is committed before any review that uses it.
(3) RS2-miss wording at the pol/wilt saturation-caveat site: the
local refits do not reach the rate there (sqrt(n)-NN pol -0.41,
wilt -0.34); the saturation caveat stands. Descriptive beside it:
XGBoost attains on pol (-0.64, resolved), the strip's one classical
attainment, and both trained families attain there too.
(4) RS3-miss statement where the strip evidence is weighed: on the
strip's 64-512 window the parametric refit attains at the point on
two of twelve only (churn resolved; pol at the bar), so the strip
window itself is largely pre-asymptotic for the parametric anchor,
and the strip's in-window shortfalls are reported with that scope
beside them.
(5) The App L compact table (twelve rows x three learners), the
claims row (five units, one hit, four misses in words and digits),
App P and the ledger integrate AFTER M1 per the standing registration.
