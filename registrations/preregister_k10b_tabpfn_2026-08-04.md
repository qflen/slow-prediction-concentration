# Pre-registration: K10b, the Thm 6.2 quantity for TabPFN v2.5 (pilot)

Date 2026-08-04 about 07:50. Status: registered before any cell runs. Pilot grade.
Extends K10
(preregister_k10_variance_2026-08-03.md) to the fourth model with one
amendment forced by today's C1 finding.

## 1. Why

The draft's flagship threshold claim concerns TabPFN v2.5 (below 1/2 on both
datasets, 5.0 SE on magic), but the direct measurement of the guaranteed
quantity (support-draw predictive spread) exists only for Mitra and TabICLv2.
Nagler's own Fig 1 measured TabPFN v1 decaying at rate 1/n on synthetic
data (verified 2026-08-04); nobody has the v2.5 cell on real data.
Either outcome is honest: variance may decay by a route Thm 5.2's one-sided
bound does not exclude, or it may not.

## 2. Protocol

K10 protocol verbatim: higgs, n in {64,128,256,512,1024}, R=24 independent
supports per n drawn from the train pool, fixed 50 queries, record per-query
SD over supports of p(y=1|x), statistic V(n) = mean over queries of SD,
slope = OLS of log V on log n. Trained arm only (randomized controls are
withdrawn as inferential tools). fp32, n_estimators=1, CPU or MPS after
pgrep check.

Amendment for order sensitivity (C1, 2026-08-04): TabPFN's prediction
depends on support order, so V(n) includes an order-noise component. At each
n, additionally fit the SAME support 6 times under 6 seeded permutations and
record the per-query SD over permutations as the order-noise floor F(n).
Report V(n) and F(n) together; the support-draw reading of V(n) stands only
where V(n) >= 3 F(n). If F(n) is within 3x of V(n) at any n, that cell is
flagged confounded and excluded from the slope, with the exclusion stated.

## 3. Predictions, registered now

1. V(n) slope shallower than -0.5 (variance failing the guaranteed rate),
   consistent with the sensitivity exponent sitting below 1/2.
   Honest prior: 50 percent. Genuinely uncertain: sensitivity bounds
   variance from above only, and Nagler measured v1 at 1/n.
2. F(n) < V(n)/3 at every n (order noise does not confound the spread).
   Prior: 70 percent (margin-scale order std 0.035 maps to roughly 0.009 on
   the probability scale against expected spreads of 0.05-0.2).
3. No falsification language regardless of outcome: one checkpoint, one
   dataset, n <= 1024, pilot grade.

## 4. Outcome mapping

- Slope <= -0.5 with prediction 2 holding: v2.5 attains the guaranteed rate
  by another route; the draft reports sensitivity-below-threshold WITH
  variance-rate-met, which is the honest full picture and removes a reviewer
  attack surface.
- Slope in (-0.5, -0.15]: partial decay; reported descriptively.
- Slope > -0.15 (near flat) with prediction 2 holding: v2.5 joins Mitra as a
  direct counterexample to the conjectured multi-layer extension of Thm 6.2
  on real data, now on the canonical checkpoint; this becomes a strong
  addition candidate for the draft after a full-scale registered run.
- Prediction 2 failing at any n: that cell is confounded; only the
  unconfounded cells enter the slope; if fewer than 3 cells survive, K10b is
  inconclusive and says so.

## 5. Cost

(24 + 6) fits x 5 n = 150 fit+predict calls, measured ~1.4-10 s/call on CPU
depending on n: 10-25 minutes. Pilot budget impact negligible.

---

## RESULTS, scored 2026-08-04 (run landed ~about 08:00, scored same day)

All cells complete (5 of 5 n values, 24+6 fits each). Recomputed by the
scoring pass from
runs/2026-08-04T0740_priormatch-pilot/k10b_tabpfn_higgs.json (copied into runs/ with provenance):

- V(n) = 0.1308, 0.1397, 0.1290, 0.0994, 0.0950 at n = 64..1024.
- d log V / d log n = -0.141 (median-based -0.137). All 5 cells unconfounded.
- F(n) = 0.0039, 0.0152, 0.0056, 0.0019, 0.0015; V/F = 33.2, 9.2, 23.2,
  53.7, 62.7.

Prediction 1 (slope shallower than -0.5, prior 50): HIT at -0.141.
Prediction 2 (F < V/3 at every n, prior 70): HIT; min ratio 9.2 at n=128.
Prediction 3 (no falsification language): honoured; descriptive only.

Outcome mapping: the "slope > -0.15 (near flat)" clause fires. Per that
clause the draft addition is conditional on a full-scale registered run:
that run is K10c (preregister_k10c_tabpfn_fullscale_2026-08-04.md),
registered and launched 2026-08-04 by the authors.

Transcription correction recorded here so it does not propagate: the candidate survey
REPORT and the model-API notes quote the minimum V/F as 9.4 and
F(128) as 0.0149; the artifact's own stored fields give 9.189 (min ratio,
n=128) and floor_mean(128) = 0.0152. The correct range is 9.2x to 63x.
Both notes corrected today.

## Timing-evidence note, appended 2026-08-04 about 11:40

The artifact check found this file's creation time unprovable (in-place
scoring edits reset file metadata; current birth time is the 10:16 scoring
append) and its header date (about 07:50) inconsistent with the run artifact
(k10b_tabpfn_higgs.json first written 07:08:59). The header date is
presumed a mislabel at authoring; it cannot be verified. Per
the audit standard, K10b is therefore treated as a PILOT WITHOUT provable
prior registration; the draft cites it as "pilot" only. The load-bearing
registration for the TabPFN variance claim is K10c
(preregister_k10c_tabpfn_fullscale_2026-08-04.md), which is git-anchored:
runner and registration committed at 10:14:28 (c8d13d5), first result
written 10:14:54, scored same day.
