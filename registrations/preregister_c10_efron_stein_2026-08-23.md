# Pre-registration: arm ES, the Efron-Stein check on matched queries (priority 4(c)), 2026-08-23

Filed 2026-08-23 05:59 (mtime is the record), BEFORE any cell.
Governing: the 2026-08-23 parent registration section 6(c); the schedule's arm 4(c). Scorer scripts/exp/es_score.py and queue
scripts/exp/run_es.sh committed at 90e7eb1 BEFORE any cell; the
runner is the committed influence_decay.py with the --query-mode
flag (merged bc1d365; the default path byte-identical).

## 1. What is asked

The closing objection this answers: the Efron-Stein level check
stopped at n = 512 and used the deletion arm's clean-correct queries
while the spread uses the first 50 held-out rows unfiltered, so the
two instruments never met on one query population. This arm measures
the deletion object ON THE SPREAD'S QUERIES (--query-mode unfiltered)
at n in {512, 1024, 2048} and closes the mismatch at 512 before
going past it.

## 2. Cells, dataset, prices, gates

TabICLv2 (the family whose RMS exponent and spread coexist most
sharply: alpha_rms about 1 at 64-512 against a spread of -0.10 over
1024-8192 on the disjoint draws), HIGGS (the dataset where that
extension record lives; magic's 64-512 parity cell stays a statement). Cells: GATE first, then n in {512, 1024, 2048}, k = 512
deletions, seeds 0-5, 50 queries, matrices stored:
- GATE CELL: influence_decay.py in clean-correct mode, n = 512, seed
  0, k = 512 (the RMS-arm protocol): its Q_pair and Q_pair_max on
  both scales, recomputed from the stored matrices, must match the
  stored cell rms_tabicl_higgs_mats/n512_s0.npz to relative 1e-6
  (same support draw by construction: default_rng(seed); the scorer
  HALTS otherwise). Proves the runner and environment unchanged;
  only the query mode differs in the arm proper.
- THE ARM: --query-mode unfiltered, one invocation per n (RESUME per
  n), seeds 0-5.
MPS; machine-idle rule printed at queue start. Gates: 6 h whole-arm
wall clock; per-invocation timeouts 1 h (gate) and 2.5 h (each n);
the OOM watchdog kills at memory free below 15 percent or no CPU
progress for 10 min; a killed or missing cell is UNEVALUABLE and
disclosed; never rerun into a thrashing machine. Cap n = 2048 (no
4096 cell is registered). Priced from the RMS arm (2740 s for
higgs 64-512 at k = n) and the strip timings: roughly 0.3/0.6/1.3 s
per forward call at 512/1024/2048, about 15/30/70 min per n across
six seeds; total under 2.5 h plus the gate.

## 3. Statistics (the committed scorer's, fixed here)

Per cell (rms_score.py conventions, imported): Q_pair, Q_pair_max,
Q_pair_rms (query mean of per-query RMS over pairs), global RMS,
margin and probability scales. Exponents: negated per-seed OLS of
log Q on log n over 512-2048 (three points per seed, six seeds),
mean, SE, t against 1/2. LEVEL CHECK per n: ratio(n) =
sqrt((n-1)/2) x mean-over-seeds Q_pair_rms_p(n) / sd_mean(n) of the
stored TabICLv2-higgs spread, GOVERNING reference the disjoint arm
dh_tabicl_higgs.json (sd 0.1075 / 0.1017 / 0.0877 at 512/1024/2048),
the overlapping stored arms printed beside it (ask4 512/1024:
0.1016 / 0.0976; ext1 2048: 0.0902), all on the same 50 queries now.

## 4. Units and priors (fixed before any cell)

- ES1: the bound holds, ratio(n) >= 1, at every measured matched
  cell (governing reference). Prior 0.8.
- ES2: the fitted alpha over Q_pair_rms_p (512-2048, matched
  queries) is at or below 0.75 at the point estimate. Prior 0.5.
  (Unevaluable with fewer than three measured ns.)
Ledger: +1 registration with scored units, +2 units.

## 5. Outcome mapping (pre-worded; the registered wording binds)

FAVOURABLE (ES1 hit): Section 3's interface sentence extends:
"checked to 2048 on the spread's own queries (slack <r512> to
<r2048>)"; App C gains the rows (the three cells, both scales, the
level table); the claims table the ES row. If ES2 also hits, the App
C sentence adds: "on the matched queries the RMS exponent reads
<alpha> over 512-2048, at or below 0.75: the flattening the bound
requires if the spread's shallow decay continues is measured, not
conjectured." If ES2 misses (alpha above 0.75), the sentence reads:
"the RMS exponent over 512-2048 stays at <alpha>; the bound holds at
every measured cell with the slack narrowing, and past 2048 the two
trends have not met within the measured range."
ADVERSE (ES1 miss: a measured ratio below 1): the paper states the
slack and the exponent as measured ("at n = <n> the measured bound
sits at <ratio> of the measured spread; both are estimates, and the
two instruments have not met consistently within the measured
range") in App C, with Section 3's sentence saying "checked to 2048
on the spread's queries; the level comparison is within estimation
error of parity at the largest cells" if any ratio is in [0.9, 1)
or the adverse sentence verbatim otherwise; the claims row carries
the miss in words and digits.
UNEVALUABLE cells: disclosed wherever the check is cited ("to
<largest measured n>"); if nothing past 512 completes, the paper
keeps "to 512" with the matched-query improvement stated, and the response notes gains section H (the schedule's Sep-10 rule).
Either branch: integration after M1; same-day scoring; ledger and
App P in words and digits; one sentence and one claims row.

## Run log (clock times from `date` and file mtimes)
- 06:00:19 GO: machine idle (memory free 60 percent, no
  python on the MPS; no local compute was in use); serial order satisfied (arms RS and MA complete and
  scored); queue launched (run_es.sh, background; its log carries
  the idle print, the registration sha256 and git HEAD).

## RESULTS, arm ES (queue 06:00:19-07:22:53 local: gate cell 180 s, matched cells 961/1381/2431 s MPS, no gate fired; scored 09:51 by es_score.py 90e7eb1, same day; the 07:23-09:51 gap is an idle gap, no cell ran in it; scripts/exp/es_score.json; two run directories manifested: es-gate-higgs, es-tabicl-higgs)

GATE PASSED: the clean-correct n = 512 seed-0 cell reproduces the
stored RMS cell to relative 1e-6 on Q_pair and Q_pair_max, both
scales: the runner and environment are unchanged; only the query
mode differs in the arm proper.

Matched-query cells (TabICLv2, higgs, the spread instrument's 50
held-out rows unfiltered, k = 512, seeds 0-5, 18 cells):
- Exponents over 512-2048 (negated per-seed OLS, six seeds):
  alpha_rms_p 0.738 (0.061); alpha_rms margin 0.701 (0.057);
  mean-type 0.796/0.759; sup-type 0.591/0.561; global RMS
  0.724/0.695. Against the clean-correct 64-512 record (0.98
  probability, 0.96 margin): the RMS exponent FLATTENS on the
  matched queries past 512, the direction the Efron-Stein bound
  requires if the spread's shallow extension decay continues.
- Level check, sqrt((n-1)/2) x Delta_rms_p against the same-n
  spread sd (SAME queries now): vs the disjoint dh arm (governing)
  1.51x (512), 1.35x (1024), 1.31x (2048); vs the stored overlapping
  arms 1.60x / 1.41x / 1.27x. The bound holds at every matched cell
  with the slack narrowing.

Units: ES1 HIT (ratio >= 1 at every measured cell, governing
reference); ES2 HIT (0.738 at or below 0.75). 2 HIT / 0 MISS.
Ledger: 43 -> 44 registrations with scored units, 241 -> 243 units,
73 misses, 8 unevaluable + 1 scoped.

BRANCH: the FAVOURABLE mapping governs, ES2-hit wording. Section 3's
interface sentence extends: "checked to 2048 on the spread's own
queries (slack 1.5x to 1.3x)"; App C gains the rows and the level
table; the App C sentence adds: "on the matched queries the RMS
exponent reads 0.74 over 512-2048, at or below 0.75: the flattening
the bound requires if the spread's shallow decay continues is
measured, not conjectured." Claims table gains the ES row.
Integration AFTER M1 per the parent registration.
