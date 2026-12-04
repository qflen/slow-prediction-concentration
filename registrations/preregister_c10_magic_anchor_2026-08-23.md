# Pre-registration: arm MA, the magic anchor (priority 4(b)), 2026-08-23

Filed 2026-08-23 (mtime is the record), BEFORE any cell. Governing:
the 2026-08-23 parent registration section 6(b); the schedule's arm
4(b). Scorer: scripts/exp/ma_score.py, committed before the first
cell. Runner: scripts/exp/variance_vs_n.py --model classical with the
penalty options (--classical logreg plus --logreg-c {1e6, n}; the
code change is committed before any cell and touches only the
classical build call), reproducing the stored magic draws by
construction (draw r seeded default_rng(10_000 + r) over the
15,216-row magic training pool), verified by support_indices EQUALITY
against scripts/exp/ca_logreg_magic.json per cell; inequality HALTS.

## 1. Cells and prices

Two configurations x ns {64, 128, 256, 512, 1024, 2048, 4096},
R = 48, 50 queries, magic, --store-probs:
- MA-c1e6: sklearn LogisticRegression(C = 1e6, max_iter 5000), i.e.
  effectively unregularized;
- MA-cn: C = n per cell (the penalty scaled so the regularizer's
  share of the objective falls as 1/n), max_iter 5000.
CPU; queue scripts/exp/run_ma.sh; per-cell timeout 600 s; arm gate 45
min. Machine-idle rule printed at launch.

## 2. Statistic

The K10 slope with paired support-resampling 95 percent intervals and
P(attain) (sa_score.py's window scorer): the in-window fit 64-1024;
descriptive: the extension fit 1024-4096 as measured and at the
kappa = 1 ceiling and the within-arm kappa convention of App D (the
4096-row draws share about 27 percent of the pool), and the full
64-4096 fit. The registered unit reads the IN-WINDOW fit (draws
sharing at most about 7 percent; ceiling printed).

## 3. Unit and prior

- MA1: at least one of the two configurations reaches the rate on
  magic in-window (64-1024), RESOLVED (support interval entirely at
  or below -1/2). Prior 0.6.
Ledger: +1 registration with scored units, +1 unit. Descriptives
(disclosed, deciding no registered word): both configurations' three
fits and corrections; the default-C in-window value (-0.453) printed
beside them for the reader.

## 4. Outcome mapping (pre-worded; the registered wording binds)

FAVOURABLE (MA1 hit): the magic half of the lead result gains an
attaining anchor. ONE CLAUSE in the spread section's refit-anchor
sentence: "an unregularized refit (<config>, <value>) reaches it on
magic in-window, so the missing magic anchor is the default penalty's,
not the window's"; ONE ROW in Table 2 (the compact main-text table)
for the attaining configuration; App I gains the two configurations'
readings; the claims table the MA row; the "no attaining anchor on
magic" sentences at every site (intro, 4.1, App D, response notes) are
REPLACED by the measured statement with the default-penalty reading
kept beside it (the L2 default's -0.45 stays printed: the record
never changes, the sentence around it does).
ADVERSE (MA1 miss): the paper states that no parametric refit reaches
the rate on magic in-window under any tested penalty (default,
unregularized, n-scaled), a statement about magic's window, not about
the models; ONE CLAUSE at the 4.1 site ("nor does an unregularized or
n-scaled-penalty refit: <values>"), the App I readings, the claims
row; the limitation stands.
Either branch: integration after M1; same-day scoring; ledger and App
P in words and digits.

## 5. GO gate

Scorer and the runner's penalty option committed; the same-draws
check passes on the first cell (else HALT); arm RS's queue has
completed or gated (serial order (a) then (b)).

## Run log (clock times from `date` and file mtimes)
- 05:51 scorer ma_score.py committed at ee11d4c (a feature branch, reviewed and merged as bc1d365) BEFORE any cell; the
  --logreg-c runner option at 8043005 (same pipeline shape as the CA
  logreg, C overridden, max_iter 5000; per-cell logreg_c recorded);
  queue script run_ma.sh at 7f646bf.
- 05:54:40 GO: arm RS complete and scored (serial order);
  arm MA queue launched (run_ma.sh, background; idle check at launch:
  memory free 59 percent, no python on the MPS; the queue log carries
  its own idle print, registration sha256 and git HEAD fbec0b3).

## RESULTS, arm MA (queue 05:54:40-05:54:43 local, two configurations x seven cells at R = 48, 3 s CPU; scored 05:54 by ma_score.py ee11d4c; scripts/exp/ma_score.json; same-draws check PASSED per cell against ca_logreg_magic.json (support_indices equal); two run directories manifested: ma-c1e6-magic, ma-cn-magic)

In-window (64-1024) slopes, support-resampled 95 percent intervals:
- C = 1e6 (unregularized): -0.568 [-0.60, -0.53], P(attain) 1.00,
  ATTAINS RESOLVED; kappa = 1 ceiling -0.557 [-0.59, -0.52], still
  resolved (delta_lin +0.011).
- C = n: -0.556 [-0.59, -0.52], P 1.00, ATTAINS RESOLVED; ceiling
  -0.545 [-0.58, -0.51], still resolved.
Descriptive extension 1024-4096 (draws share up to about 27 percent):
both -0.663 [-0.72, -0.61] measured; ceiling -0.575 [-0.63, -0.52];
within-arm kappa +0.81 (pooled from the stored v1/v2.5 magic arms,
ovl_sensitivity estimator): -0.592 [-0.65, -0.54]. Full 64-4096:
-0.589 / -0.582 measured; ceiling -0.557 / -0.550. The default-C
in-window reading (-0.453 [-0.48, -0.42], arm CA) stands beside them.

Unit: MA1 HIT (both configurations resolved in-window). 1 HIT / 0
MISS. Ledger: 42 -> 43 registrations with scored units, 240 -> 241
units, 73 misses, 8 unevaluable + 1 scoped.

BRANCH: the FAVOURABLE mapping governs. The magic half of the lead
result gains an attaining anchor: the shortfall of the default
anchor was the sklearn default L2 penalty's, not the window's. Per
the registered mapping: one clause in the spread section's
refit-anchor sentence ("an unregularized refit, C = 1e6 at -0.57,
reaches it on magic in-window, so the missing magic anchor was the
default penalty's, not the window's"); one row in the compact
main-text table (the attaining configuration, C = 1e6, in-window
-0.57 [-0.60, -0.53]); App I gains both configurations' readings
with the corrections; the claims table the MA row; every "no
attaining anchor on magic" sentence is REPLACED by the measured
statement with the default-penalty reading kept beside it (the L2
default's -0.45 stays printed). Integration AFTER M1 per the
parent registration.
