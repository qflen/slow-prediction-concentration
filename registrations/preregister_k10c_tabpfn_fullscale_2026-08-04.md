# Pre-registration: K10c, full-scale Thm 6.2 quantity for the TabPFN lineage

Date 2026-08-04 about 10:20. Status: registered before any K10c cell runs.

## 1. Why

K10b (preregister_k10b_tabpfn_2026-08-04.md, pilot grade) measured TabPFN
v2.5's support-draw predictive spread on higgs at d log V / d log n = -0.141
over n = 64..1024, order-noise floor 9.2x to 63x below signal, both registered
predictions HIT. Its registered outcome mapping conditions any draft addition
on "a full-scale registered run", and the quality gates forbid pilot numbers
from headlining. K10c is that full-scale run. It is the authors'
only new compute for the integration queue; the candidate survey's recommendation names
it as the first addition ("higgs + magic, more reps, per-n order-noise floor,
optionally v3", est. 2-4 h, kill condition quoted in section 5).

This measurement uses independent supports and no deletion, so it is immune
to the C1 order-sensitivity problem, and the per-n order-noise floor is
measured rather than assumed (K10b amendment inherited verbatim).

## 2. Protocol

K10/K10b protocol verbatim: for each n in {64, 128, 256, 512, 1024}, draw R
independent supports of size n from the train pool (rng seeds 10_000+r,
identical to K10b, so K10b's 24 supports are a strict subset of the R=48
arms), predict a fixed set of 50 queries (first 50 test rows), record the
per-query SD over supports of p(y=1|x); V(n) = mean over queries of SD;
slope = OLS of log V on log n over unconfounded cells. Order floor F(n):
one fixed support per n (rng 10_000), permuted with seeded generators
(77_000+j); a cell is confounded and excluded from the slope if V < 3F
(K10b rule); if fewer than 3 cells survive on an arm, that arm is
inconclusive and says so. fp32, n_estimators=1, MPS after a clean pgrep
check. Runner: scripts/exp/k10b_tabpfn.py copied from the theory checkout with one additive change: per-query SD and floor arrays are saved
alongside the aggregates so a bootstrap CI over queries can be reported
(the K10 registration promised that CI; K10b's artifact could not support
it). No other change; all existing fields identical.

Arms:

| arm | model | data | R | order reps | role |
| --- | --- | --- | --- | --- | --- |
| C1 | TabPFN v2.5 | higgs | 48 | 8 | primary; confirms/supersedes K10b |
| C2 | TabPFN v2.5 | magic | 48 | 8 | dataset robustness |
| C3 | TabPFN v3 | higgs | 24 | 6 | exploratory lineage arm |

Estimator note, stated in advance: SD carries a small-sample bias factor
(c4) that depends on R but not on n, so R=48 vs the K10 arms' R=24 changes
levels by under 0.6 percent and slopes not at all; cross-arm slope
comparisons remain valid.

## 3. Predictions, registered now

1. P1 (primary): C1 slope over unconfounded cells shallower than -0.35,
   i.e. the near-flat regime survives full scale. Prior 80 percent (K10b
   measured -0.141 on the same dataset with a subset of the same supports).
2. P2: C2 slope shallower than -0.5 (short of the guaranteed rate on the
   second dataset). Prior 70 percent.
3. P3: every v2.5 cell unconfounded (F < V/3 at every n, both datasets).
   Prior 75 percent (higgs pilot min ratio 9.2; magic unmeasured).
4. P4 (exploratory, no draft claim hangs on it): C3 slope shallower than
   -0.5. Prior 60 percent. Reported descriptively either way.
5. No falsification language regardless of outcome: the theorem's constant
   is free and n <= 1024 cannot fix an asymptote (K10 caution inherited).

## 4. Outcome mapping, decided in advance

- P1 hit and P3 hit: the draft's K10 passage and the abstract's variance
  sentence gain TabPFN v2.5 at the K10c value; K10b is cited as the
  registered pilot; wording is "decays far short of the guaranteed rate
  over the measured range", never "falsifies".
- C1 slope in [-0.5, -0.35]: wording downgrades to "partial decay, short
  of the guaranteed rate"; the candidate survey's kill condition has fired and is
  reported ("the pilot number is superseded either way").
- C1 slope at or steeper than -0.5: v2.5 attains the guaranteed rate by a
  route sensitivity does not exclude; the draft reports
  sensitivity-below-threshold WITH variance-rate-met (K10b mapping
  executed), the abstract sentence is rewritten accordingly, and the
  pilot-vs-full-scale discrepancy is disclosed.
- P2 miss while P1 hits: the variance claim carries an explicit higgs
  qualifier everywhere it appears.
- P3 failing at any cell: that cell is excluded from the slope and the
  exclusion stated; fewer than 3 surviving cells makes that arm
  inconclusive.
- C3 any outcome: one sentence in the draft, descriptive, labelled
  exploratory.

## 5. Cost estimate (from measured warm wall times on disk)

v2.5 on MPS measured 0.4-0.7 s/fit at n <= 512 and ~1-2 s at n = 1024
(scripts/exp/tabpfn_B.log, today); (48+8) fits x 5 n x 2 datasets = 560
fits, ~10-20 min. v3 ~0.7-1.0 s/fit (k12.log): (24+6) x 5 = 150 fits,
~5 min. Total well under 45 min wall on MPS, sequential arms.

Hunt kill condition, quoted for scoring: "slope steeper than -0.35 at full
scale (then v2.5 partially attains the rate and the draft reports that; the
pilot number is superseded either way)".

Scoring rule (adopted 2026-08-04 after the priormatch interim-scoring
error): no arm is scored before its cell count matches this registration.

---

## RESULTS, scored 2026-08-04 about 10:50. All arms complete at registered cell counts.

Recomputed from scripts/exp/k10c_v25_higgs.json, k10c_v25_magic.json,
k10c_v3_higgs.json (OLS of log V on log n; bootstrap CI = 10k resamples of
the 50 queries, seed 0):

| arm | V(n), n=64..1024 | slope | 95% CI | min V/F |
| --- | --- | --- | --- | --- |
| C1 v2.5 higgs R=48 | 0.134, 0.133, 0.122, 0.107, 0.099 | -0.119 | [-0.147, -0.092] | 9.6 |
| C2 v2.5 magic R=48 | 0.135, 0.122, 0.087, 0.065, 0.057 | -0.338 | [-0.428, -0.262] | 208 |
| C3 v3 higgs R=24 | 0.126, 0.151, 0.140, 0.111, 0.104 | -0.100 | [-0.135, -0.069] | 3.6 |

P1 (C1 shallower than -0.35, prior 80): HIT at -0.119; CI excludes -0.35.
P2 (C2 shallower than -0.5, prior 70): HIT at -0.338; CI excludes -0.5.
P3 (every v2.5 cell unconfounded, prior 75): HIT (10 of 10 cells; min
ratio 9.6). Unregistered observation recorded, not interpreted: the magic
order floors sit at float noise (4 of 5 cells below 1e-5), so v2.5's order
sensitivity is dataset-dependent (higgs yes, magic no); logged to
the model-API notes.
P4 (C3 shallower than -0.5, exploratory, prior 60): HIT at -0.100; the
n=64 cell's ratio is 3.6, above the 3.0 bar but close; stated. v3's higgs
order floors are larger than v2.5's at every n (0.035 vs 0.004 at n=64).
Prediction 5 honoured: no falsification language; free constant; n <= 1024.

Outcome mapping row 1 executes: the draft's variance passage and the
abstract's variance sentence gain TabPFN v2.5 at -0.119 (higgs) and -0.338
(magic), K10b cited as the registered pilot it supersedes (pilot -0.141 is
inside the C1 CI), v3 reported in one descriptive sentence. Wording bar
respected: "short of the guaranteed rate over the measured range".

Pilot-vs-full-scale note: C1 uses K10b's 24 supports as a strict subset
(seeds 10_000+r); the slope moved -0.141 -> -0.119 with doubled R, within
the pilot's sampling noise. The candidate survey kill condition ("steeper than -0.35")
did not fire on higgs; magic (-0.338) sits at that boundary and is reported
with its own number, not pooled.
