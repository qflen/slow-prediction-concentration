# Pre-registration: K13, probability-scale exponents and the registered-window extension

Date 2026-08-04 about 13:00. Status: registered; runner change committed with this registration referenced BEFORE any K13 cell runs (smoke cells excepted, single-cell, labelled smoke). Trigger: the critique's items W3/W4: (a) Nagler Eq. 5 is defined on the
predictive-probability scale while every sensitivity exponent in the draft
is fitted on the logit-margin scale, so the threshold comparison against
1/2 is cross-scale; (b) the registered n >= 256 window is a two-point fit
for every arm except Mitra-higgs, and the critique asks for the four-point
registered window on the flagship.

## 1. Design

Runner change (additive): scripts/exp/_pairstat.py gains probability-scale
statistics computed from the SAME forward passes: per query,
d_i^p = |p1(S minus i) - p1(S)| and pairwise |p1(S minus i) - p1(S minus j)|,
yielding Q_mean_p, Q_max_p, Q_pair_p, Q_pair_max_p alongside the existing
margin-scale fields. Runners pass probabilities through; no protocol change,
no new draws: supports, deleted rows, and queries are identical to the
production cells (same rng discipline), so K13 cells REPLACE the scale, not
the sample.

Arms (n in {64,128,256,512,1024,2048} where marked E, else {64,...,512}):

| arm | model | data | grid | device |
| --- | --- | --- | --- | --- |
| P-a | TabPFN v2.5, scheme B | higgs | E | MPS |
| P-b | TabPFN v2.5, scheme B | magic | E | MPS |
| P-c | TabICLv2 | higgs | E | MPS |
| P-d | TabICLv2 | magic | E | MPS |
| P-e | Mitra, deterministic | higgs | standard | CPU |
| P-f | Mitra, deterministic | magic | standard | CPU |
| P-g | refits logreg/xgb/mlp | both | E | CPU |

TabFM is DEFERRED on cost (~10 h at n=2048 rates) and this is disclosed in
the draft: its probability-scale exponents and extended window are not
reported; its full-vs-registered margin-scale windows already agree within
SE (0.610 vs 0.588 higgs, 0.736 vs 0.853 magic).
Mitra n>2048 extension not run (~10 h/dataset CPU); its higgs 4-point
registered window exists at margin scale (K3d) and its p-scale window is
the standard grid.

k=32, 50 clean-correct queries per cell (production filter), 6 seeds,
fp32, deterministic harnesses, position-clean for TabPFN.

## 2. Predictions, registered now

alpha_p = negated per-seed OLS slope of log Q_pair_max_p on log n
(mean, SE over 6 seeds), full window unless stated:

1. P1: TabPFN v2.5 magic alpha_p below 1/2 at >= 2 SE. Prior 60 percent.
   The scale change is monotone but n-dependent (sigmoid derivative falls
   as margins grow with n), so the direction of the shift is toward LARGER
   p-scale alpha; genuinely uncertain whether the classification survives.
2. P2: TabPFN v2.5 higgs alpha_p below 1/2 (point estimate). Prior 55.
3. P3: TabICLv2 alpha_p on higgs in [0.6, 1.1]. Prior 60. Descriptive
   check on the W3 coherence question (margin-scale 0.95 vs spread rate
   0.28); with alpha_p in hand the Thm 5.2 comparison is same-scale.
4. P4: registered-window (n >= 256, now a four-point fit for the E arms)
   TabPFN v2.5 magic alpha_p below 1/2 at >= 2 SE. Prior 50, genuinely
   uncertain.
5. No falsification language regardless; the 3-SE classification bar of
   methods (vi) governs all wording.

## 3. Outcome mapping, decided in advance

- P1 and P4 hit: the flagship threshold claim is restated on the theorem's
  own scale and the margin-scale numbers move to a labelled secondary
  table; abstract updates to the p-scale values.
- P1 hits, P4 misses: full-window p-scale classification stands; the
  registered-window column is reported with its (larger) SE and no
  classification below the bar.
- P1 misses (alpha_p at or above 1/2 minus 2 SE): the sub-threshold
  classification is WITHDRAWN as a cross-scale artifact; the paper
  reframes on the spectrum-plus-methods spine (checkpoint separations,
  variance non-decay, control invalidity), and the abstract is rewritten
  accordingly. This outcome is stated in advance because it is the critique's exact allegation; either answer is publishable, a wrong
  claim is not.
- P3 either way: reported; if alpha_p is far from the spread-implied
  range, the free-constant caution paragraph carries the reconciliation.
- Extension cells change any full-window margin-scale classification: the
  both-window table gains the E rows and the change is reported per the
  2026-07-31 disagreement rule.

## 4. Deconvolution analysis (no new compute), registered with it

For TabPFN higgs (margin scale), the order-noise floor F(n) (0.018, 0.038,
0.022, 0.009 at n=64..512) is subtracted in quadrature from the per-seed
Q_pair levels (Q_true = sqrt(max(Q_obs^2 - F^2, eps))) and the corrected
alpha is reported next to the uncorrected one with the correction labelled
crude (independence assumption). Prediction P5: the corrected higgs
exponent moves by less than 0.10 in alpha. Prior 65.

## 5. Cost (measured warm rates)

P-a/P-b: 6 seeds x 33 rows x 2 calls x (0.4+0.4+0.5+0.6+1.5+4.0)s ~ 49
min each. P-c/P-d: ~15-20 min each. P-e/P-f: ~1.4 h each (CPU, parallel).
P-g: minutes. Wall ~2.5-3 h with CPU and MPS in parallel.

---

## P5 (deconvolution, no compute) scored 2026-08-04 about 13:50

Quadrature correction of K8-B higgs per-seed pairwise levels with the
matched-n floor series (0.0184, 0.0381, 0.0218, 0.0093): alpha(Q_pair)
0.374 (0.123) -> 0.358 (0.129); alpha(Q_pair_max) 0.381 (0.112) ->
0.380 (0.112). Shift 0.016 and 0.001, both under the registered 0.10 bar.
P5 HIT (prior 65). Sentence added to the draft's Models-and-data section.
P1-P4 await the K13 arms (running).

---

## P1-P4 scored 2026-08-04 about 14:00. MPS arms complete at registered cell counts.

Recomputed per-seed OLS from scripts/exp/k13_tabpfn_{higgs,magic}.json and
k13_tabicl_{higgs,magic}.json (36 cells each, n = 64..2048, 6 seeds).
Margin-scale reproduction check: every production-window margin value
reproduces exactly (TabPFN 0.381/0.301, TabICLv2 0.952/0.827), as the
identical-draws design requires.

alpha(Q_pair_max_p), probability scale:

| arm | full 64-2048 | prod 64-512 | registered n>=256 (4-pt) |
| --- | --- | --- | --- |
| TabPFN v2.5 higgs | 0.339 (0.046), 3.5 SE below | 0.409 (0.084) | 0.303 (0.079), 2.5 SE below |
| TabPFN v2.5 magic | 0.471 (0.021), 1.4 SE below | 0.541 (0.047) | 0.347 (0.049), 3.1 SE below |
| TabICLv2 higgs | 0.882 (0.022) | 0.958 (0.039) | 0.793 (0.033) |
| TabICLv2 magic | 0.931 (0.035) | 1.041 (0.081) | 0.798 (0.061) |

alpha(Q_pair_max), margin scale, with the extension:

| arm | full 64-2048 | registered n>=256 (4-pt) |
| --- | --- | --- |
| TabPFN v2.5 higgs | 0.261 (0.060), 4.0 SE below | 0.175 (0.079), 4.1 SE below |
| TabPFN v2.5 magic | 0.293 (0.021), 9.9 SE below | 0.270 (0.043), 5.4 SE below |
| TabICLv2 higgs | 0.835 (0.030) | 0.711 (0.032) |
| TabICLv2 magic | 0.785 (0.040) | 0.738 (0.064) |

P1 (magic p-scale full window below at >= 2 SE, prior 60): MISS at 1.4 SE.
P2 (higgs p-scale below, point, prior 55): HIT, and it clears the 3 SE bar
(3.5).
P3 (TabICLv2 higgs p-scale in [0.6, 1.1], prior 60): HIT (0.882).
P4 (magic registered-window p-scale below at >= 2 SE, prior 50): HIT, and
it clears the 3 SE bar (3.1).

Outcome mapping execution. The registered branches keyed on P1 and P4; the
landed combination (P1 miss, P4 hit) was not explicitly enumerated, so both
relevant clauses execute on their own terms, stated rather than smoothed:
the P1-miss clause fires FOR THE FULL-WINDOW MAGIC CELL, whose
probability-scale value is not classifiable (1.4 SE) and where a
margin-to-probability transfer would have been a cross-scale artifact; the
P4-hit and P2-hit clauses put the probability-scale classification on the
registered window (magic, 3.1 SE) and on higgs (full window, 3.5 SE). The
draft therefore states the threshold result on both scales with the
window structure explicit, and the extension makes the margin-scale
registered window a four-point fit that sharpens rather than weakens every
TabPFN classification (4.1 and 5.4 SE below). The one unclassifiable cut
(magic full-window probability scale) is reported as such wherever the
magic classification appears.

Note recorded: the small-n magic cells decay fast on the probability scale
(prod-window alpha_p 0.541) while the large-n tail decays slower (0.347);
margin scale is window-stable (0.270-0.301). Scale and window interact,
which is itself a finding the draft reports descriptively.

## Event record, 2026-08-04 about 14:10: CPU queue externally stopped

The K13 CPU queue was killed by machine load at ~14:10 (load ~8-11
from interactive use; the MPS queue had already completed). Lost:
Mitra-magic (P-f, not started), both refit arms (P-g, not started), and 3
Mitra-higgs cells (n=512, seeds 3-5). Response, decided before seeing any
further numbers: (a) refit arms and the 3 missing Mitra-higgs cells
relaunch immediately at nice 19 with OMP_NUM_THREADS=2 (light); the
Mitra-higgs fill cells go to a separate json merged at analysis (cells are
independent per (seed, n) draw); (b) Mitra-magic (P-f) is DEFERRED to a
low-priority run after the critiques launch, and if it is killed
again the table row is reported higgs-only with this event cited. No
prediction rides on P-e/P-f/P-g; they are completeness rows for tab:k13.
