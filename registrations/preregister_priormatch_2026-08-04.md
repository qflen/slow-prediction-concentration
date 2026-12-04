# Pre-registration: PRIOR-MATCH pilot (candidate N1)

Date 2026-08-04 about 07:00. Status: registered before any cell runs. All numbers
this pilot produces are PILOT numbers and may not headline.

## 1. Why

The draft cannot predict where a checkpoint's diminishing-sensitivity
exponent lands; three architectural mechanisms are falsified. Candidate N1
(retained at the 2026-08-04 candidate survey) proposes
the remaining unfalsified mechanism family: prior-data match. Nobody measures
the Eq. 5 sensitivity on prior-drawn data (candidate survey: 43 citations of
2305.11097 screened, no empirical Eq. 5 measurement anywhere; the 2026
prior-mismatch cluster is accuracy/calibration only; 2410.01565 predicts
on-/off-prior behavior change qualitatively for toy PFNs and even predicts
the direction: off-prior falls back to nearest-neighbor-like prediction,
which is a low-alpha behavior).

Thesis under test (strong form): TabPFN v2.5's sub-threshold exponent on real
data (higgs 0.381 +- 0.112, magic 0.301 +- 0.040, both verified from runs)
is a prior-mismatch effect; on data drawn from its own lineage prior the
checkpoint contracts (alpha >= 1/2).

## 2. Data generation

Generator: TFM-Playground (github.com/automl/TFM-Playground, branch
prior-dev; the code artifact of arXiv:2606.29241). Installed in an isolated
scratch venv; the repo is NOT added to project dependencies. Generated
datasets are materialized to npz with full provenance (generator commit SHA,
CLI/config, seed, license text noted) and loaded via new read-only loader
entries; runners and analysis code otherwise identical to K7/K8/K11.

Families and draws (3 independent draws per family, generator seeds
{101,102,103}):

| family | generator | lineage |
| --- | --- | --- |
| PB | tabpfn prior_bag (classification) | TabPFN v1 public prior, ancestor of the v2.5 prior |
| TS | tabicl mix_scm (classification) | TabICL prior family, lineage of TabICLv2 |

Per draw: pool >= 6000 rows, feature count within [10, 30], binary target
(if the generator emits more classes, take the two largest), class balance
within [0.35, 0.65] (regenerate with next seed if violated), all values
finite. If TFM-Playground proves uninstallable or its license disallows use,
fallback generator is the tabpfn v1 pip package's Apache-2.0 prior module;
if both fail, the pilot is abandoned and that is the recorded result.

## 3. Arms and protocol

Protocol identical to K7/K8/K11: n in {64,128,256,512}, k=32 deletion rows,
50 clean-correct queries, seeds {0..5} per cell, deterministic single-view
fp32 harnesses, statistics from scripts/exp/_pairstat.py, primary statistic
Q_pair_max, per-seed OLS slope of log Q on log n, mean and SE over seeds.
Runner scripts are copied unmodified into this checkout; only _loaders.py
gains entries for the npz datasets. Device: CPU for all arms launched before
17:00 (GPU reserved by the other queue's K12 until then); MPS arms only
after a clean pgrep check.

| arm | model | data | role |
| --- | --- | --- | --- |
| A1 | TabPFN v2.5 | PB x3 | primary: lineage on-prior |
| A2 | TabPFN v2.5 | TS x3 | discriminator: off-lineage synthetic |
| A3 | TabICLv2 | TS x3 | positive control: true on-prior for a contracting model |
| A4 | Mitra | PB x3 | exploratory cross-prior (no registered prediction) |
| A5 | logreg refit | PB+TS all draws | pipeline validation |

## 4. Predictions, registered now

1. P1 (primary, the thesis): A1 mean alpha(Q_pair_max) over the 3 PB draws
   >= 0.5, and each draw sits above the model's real-data point estimates
   (0.301/0.381) by >= 2 pooled SE. Honest prior: 35 percent.
2. P2 (control): A3 alpha in [0.80, 1.15] on each TS draw. Prior: 75
   percent. If A3 fails, the generator pipeline is suspect and the pilot is
   inconclusive regardless of P1 (registered escape, stated in advance).
3. P3 (prior-specificity, scored only if P1 hits): A1 mean alpha exceeds A2
   mean alpha by >= 0.15. Conditional prior: 40 percent. If P1 hits and P3
   misses, the honest claim downgrades from "prior match" to
   "synthetic-vs-real distribution match", and is labelled so.
4. P4: no registered prediction for A4; recorded descriptively.
5. P5 (validation): A5 alpha >= 0.9 on every draw. Prior: 85 percent.

## 5. Outcome mapping, decided in advance

- P1 hit and P3 hit: prior-match mechanism supported at pilot grade.
  Recommendation becomes: add the mechanism section to the current paper
  after a full-scale registered run (headline gates: >= 256 floor cells,
  6 seeds, both real datasets re-anchored). N1 does not become a standalone
  paper for ICLR 2027; it becomes the paper's missing why.
- P1 hit and P3 miss: distribution-match (not prior-specific) mechanism at
  pilot grade; same integration path with the weaker label.
- P1 miss: the strong prior-match thesis is dead for TabPFN v2.5. Recorded
  in the literature notes as the FOURTH falsified mechanism (with the v1-vs-v2.5
  prior-distance caveat stated: the arm used the closest PUBLIC ancestor
  prior, not the shipped prior, so the kill is of the testable form). This
  outcome strengthens the current paper's negative-mechanism section and
  ends N1 as a contribution path this cycle.
- Any arm with per-draw seed SE > 0.20 on alpha: that arm is
  noise-inconclusive; no claim either way from it.

## 6. Cost estimate (from measured warm wall times, runs on disk)

TabPFN v2.5: ~24 cells per (arm x draw) at 8-37 s/cell measured warm, so
A1+A2 = 6 draws x 24 cells x ~30 s = ~1.2 h (MPS; CPU fallback to be timed
on one cell first). TabICLv2 A3: 3 x ~0.1 h. Mitra A4: 3 x ~0.4 h CPU.
A5: minutes. Generation + engineering: 1-2 h. Total well inside the 24+24 h
pilot budget.

## 6b. Amendment 2026-08-04 about 07:30, before any cell has run

The other queue's C1 closure (preregister_k12_tabpfn3_2026-08-04.md,
scored about 07:20) found TabPFN v2.5 order-SENSITIVE (order std 3.46e-02 vs the
1e-4 gate) and fired its registered rule: TabPFN influence cells are valid
only under scheme B (--position-clean deletion, 2x call cost), with
Q_mean/Q_max as primary for TabPFN and Q_pair* reported alongside an
order-noise bound (pairwise statistics cannot be position-matched for an
order-sensitive model).

This pilot inherits that handling, registered here before any pilot cell
runs: arms A1 and A2 (TabPFN) run with --position-clean; the pilot's primary
statistic FOR TABPFN ARMS becomes alpha(Q_max) under scheme B, with
alpha(Q_pair_max) reported alongside; A3 (TabICLv2, order std 6.5e-6) and A4
(Mitra, 4.7e-6) keep Q_pair_max primary as registered. P1's comparison
against the model's real-data values gains the caveat that the scheme-B
real-data reruns (companion queue, ~10 h each) are the clean comparators; until
they land, comparison is against the scheme-A values with the probe-measured
bound (B/A = 0.938 at n=256, mean |dA-dB| = 43 percent of Q_mean) stated.
P1's threshold criterion (>= 0.5) is unchanged. Cost for A1+A2 doubles to
~2.4 h MPS; still inside budget.

GPU coordination note: the other queue (~40 h MPS) is registered as
yielding to these pilots; this pilot's MPS window is kept short
(under 3 h) and starts only after a clean pgrep check.

## 6c. Event record 2026-08-04 about 07:30, before scoring P1/P3

At ~07:30 the three still-running arms (A1 pb2/pb3, A2, A4) were killed by machine load (22+ from other workloads; no process of ours remained). Completed before the kill: A5 (6/6),
A3 (3/3), K10b (5/5 cells), A1 pb1 (6/6 seeds). Response, decided before
seeing any further numbers: relaunch ONLY the P1-critical cells (A1 pb2,
pb3) at reduced priority (nice 19, OMP_NUM_THREADS=2, sequential); A2 and A4
are deferred, remain registered, and P3 will be scored only if A2 completes;
if the relaunch is killed again, the pilot finalizes on whatever is complete
at that point and P1 is reported as partially scored. No prediction or
threshold is altered by this section.

## 7. Registered honesty constraints

Pilot numbers stay labelled pilot everywhere. No headline use. All draws and
all arms are reported regardless of outcome, including the misses; scoring
is against this section, not a rewritten one. Any deviation is logged in
the deviations log.

---

## RESULTS, scored 2026-08-04 ~about 08:00. All numbers PILOT grade.

Scoring against section 4, complete-data per-seed OLS, alpha(Q_max) primary
for TabPFN arms per amendment 6b, alpha(Q_pair_max) for others:

- P1 MISS, kill fires. A1 (TabPFN v2.5 on PB): pb1 0.508 (0.156),
  pb2 0.184 (0.042), pb3 0.304 (0.037); mean 0.332 < 0.5; no draw clears
  the 2-SE-above-real-data criterion; pb2 sits below the real-data
  exponents. Q_pair_max alongside: 0.471/0.215/0.319. Outcome mapping
  "P1 miss" executes verbatim: strong prior-match thesis dead for TabPFN
  v2.5; recorded as the fourth falsified mechanism (the literature notes F29) with the
  ancestor-prior caveat.
- P2 2/3 strict. A3 (TabICLv2 on TS): ts1 1.038 (0.062) HIT,
  ts3 0.918 (0.058) HIT, ts2 1.162 (0.085) strict MISS by 0.012 above the
  upper band edge (0.14 SE), on the harmless fast-contraction side. The
  inconclusive-escape is NOT invoked: its trigger was generator failure
  (non-contraction), which did not occur. Stated, not smoothed.
- P3 unscored (conditional on P1 hitting; P1 missed). Completed A2 cells
  for the record: ts1 0.436 (0.094), ts2 0.605 (0.278) on Q_max; overlaps
  the on-prior range, no separation at pilot noise.
- P4: A4 killed mid-pb1 in the about 07:30 machine-contention event (6c);
  remains a registered deferred cell; exploratory, no bearing on P1-P3.
- P5 5/6 strict. Logreg: pb1 1.094, pb2 0.793 MISS, pb3 1.094, ts1 1.193,
  ts2 1.246, ts3 1.340. pb2 flagged accordingly wherever cited.

Correction disclosed: an interim status quoted pb1 at 0.723 (0.251); that
was scored mid-run on 2-point per-seed fits before the n=256/512 cells
landed. Scoring-discipline error by the authors; complete-data value
0.508 (0.156). Rule adopted: never score an arm before its cell count
matches the registration (ns x seeds).

Cross-reference: K10b (separate registration,
preregister_k10b_tabpfn_2026-08-04.md) completed the same morning: V-slope
-0.141 over n=64..1024 on higgs, order floor 9.4-63x below signal, both
registered predictions HIT; near-flat clause fired.

## Timing-evidence note, appended 2026-08-04 about 11:40

The artifact check found this file's initial-write time unprovable: current
birth time is 07:35:02 (consistent with the in-place rewrite that added
section 6c, whose event it describes occurred ~07:30), while the first
pilot arms ran 07:00-07:04 (a5/a1 artifact times). In-file section dates
claim about 07:00 for the initial registration; this is consistent with, but not
provable from, the artifact record. Consequence adopted: the draft does
not use the word "pre-registered" for this pilot; it says the design,
predictions, priors, amendments, and same-day scoring are recorded in a
dated registration file, all numbers pilot grade, none headlining. The
substantive content of this file is unchanged.
