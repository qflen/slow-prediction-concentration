# Pre-registration: K4, transfer depth as the predictive variable, and TabFM out-of-sample

Date 2026-08-02 about 12:10. Status: registered before ANY TabFM influence cell runs.
This file must be timestamped before `k4_*` results exist, or the prediction
is worthless.

## 1. Why the original K4 design is not good enough

The design was: classify TabFM's readout by Bilos's surrogate protocol, predict
its exponent, measure. Our own results broke the premise. Mitra has
NEAR-UNIFORM attention at every layer and still escapes contraction
(`results_mitra_readout_2026-08-01.md`), so "vote versus prototype" does not
predict the exponent. Predicting TabFM from a taxonomy we have already
falsified on our own checkpoint would be dishonest.

We therefore need a mechanistic variable that (a) is measured WITHOUT the
influence grid, (b) separates the two models we have already measured, and
(c) can be measured on TabFM before its grid.

## 2. The hypothesis: transfer depth

Observation from the readout verification: Mitra's support-to-query transfer
is EARLY. Forcing the query-to-support attention uniform at L1 collapses
accuracy to chance (0.530 vs base rate 0.531) while the same intervention at
L6 or L12 is free (0.645 = baseline).

Proposed mechanism. Where a model imports context determines how many
nonlinear layers act on the query representation AFTER it has been entangled
with individual support rows.

- LATE transfer: the query representation is built independently of the
  support, and context enters through one aggregation step near the readout.
  That final step is exactly the object of Proposition 1, so single-row
  influence contracts as `1/n`.
- EARLY transfer: the query is entangled with individual rows, and then many
  blocks of nonlinear processing act on the entangled state. Proposition 1
  does not apply to the composition, since the per-row values feeding later
  aggregations are themselves functions of all rows. Single-row perturbations
  can then survive, or be amplified, instead of averaging out.

This predicts a monotone relationship: the earlier (and more distributed) the
transfer, the shallower `alpha(Q_mean)`.

## 3. Instrument: the transfer-depth profile

For each block `l`, force the query-to-support cross-row attention uniform at
`l` only, and record accuracy on 200 held-out queries. Report the accuracy
drop per layer, normalized as a fraction of the unablated-minus-chance gap.
Define **transfer centroid** `L*` = the accuracy-drop-weighted mean layer
index, divided by depth, so `L*` in [0,1] is comparable across architectures
of different depth (TabICL 12, Mitra 12, TabFM 24).

Higgs, `n=256`, seed-0 support, deterministic single-view configs already
fixed for each model. Same intervention (all channels, uniform over support
keys) everywhere.

Existing datapoint, already measured: Mitra `L*` ~ 0.08 (all the drop is at
L1), `alpha(Q_mean) = -0.344`.

## 4. Step order, binding

1. **K4a**: measure the transfer-depth profile for TabICLv2. This is the
   missing calibration point. Registered expectation before running:
   TabICLv2's transfer is LATE, `L* > 0.5`, given its `alpha(Q_mean) = -1.06`.
   If TabICLv2's transfer also turns out to be early, the hypothesis is
   FALSIFIED, this file says so, and K4 reverts to measuring TabFM with no
   prediction (reported as such, no retrofit).
2. **K4b**: measure the transfer-depth profile for TabFM. Record `L*`.
3. **K4c**: WRITE the exponent prediction into this file, with the timestamp,
   BEFORE running the influence grid. The prediction rule is fixed now, in
   section 5, so that step 3 is arithmetic, not judgement.
4. **K4d**: run the identical influence grid on TabFM (higgs, magic; trained
   and shuffled-trunk; `n` 64 to 2048; `k=32`; 6 seeds), then compare.

## 5. The prediction rule, fixed in advance

Given the two calibration points (Mitra `L*_M`, `alpha_M = -0.344`; TabICLv2
`L*_T`, `alpha_T = -1.057`), predict TabFM by linear interpolation in `L*`:

```
alpha_pred(L*) = alpha_M + (alpha_T - alpha_M) * (L* - L*_M) / (L*_T - L*_M)
```

clipped to `[-1.1, 0]`. Registered tolerance: the prediction SUCCEEDS if the
measured TabFM `alpha(Q_mean)` (all-`n` window, 6 seeds) falls within
`+/- 0.25` of `alpha_pred`. That band is wider than either calibration SE and
narrower than the TabICL-to-Mitra span (0.71), so it is a real test: a rule
that predicted nothing would pass only by luck about 35 percent of the time
under a uniform prior over that span.

Two-point interpolation from two calibration points is the weakest possible
model, and is stated as such in the paper. Its virtue is that it is fixed
before the measurement and cannot be tuned afterwards.

## 6. Registered secondary predictions

1. TabFM's shuffled-trunk control lands in `[-1.1, -0.9]` on both datasets,
   like every other shuffled arm measured so far.
2. TabFM's `n_eff` slope is in `[+0.90, +1.00]`, since `n_eff` has failed to
   separate anything across 12 arms.
3. TabFM's induced-point column stage (256 learned vectors pooling over train
   rows, verified in source at `model.py:234-249`) is a normalized
   aggregation over rows and therefore Proposition-1-constrained. If TabFM
   turns out to contract at `-1` despite an early ICL transfer, the induced
   bottleneck is the natural explanation and is the first thing to test next.

## 7. Cost

K4a and K4b: ablation profiles, 24 or 12 layers x 200 queries, minutes each on
MPS. K4d: measured 4-5 s/call on MPS at fp32 single view, 33 calls per
seed-cell, 6 seeds, 6 `n` values, 2 datasets, 2 arms: roughly 8 to 10 hours,
runs on MPS while the Mitra CPU arms are idle.

Config fixed (verified 2026-08-02, exactly deterministic across repeat calls,
and NOT weaker than the default 32-view ensemble: 0.645 vs 0.635 at `n=256`,
0.710 vs 0.705 at `n=512`):
`n_estimators=1, norm_methods="none", feat_shuffle_method="none",
class_shift=False, use_amp=False, dtype=None (fp32), device="mps"`.

---

## K4a/K4b RESULTS and K4c PREDICTION, written 2026-08-02 ~about 13:50 BEFORE any TabFM influence cell

Shared instrument, higgs, n=256, seed 0, 1000 queries, deterministic single-view
configs, identical uniform-forcing intervention (`scripts/exp/transfer_depth.py`):

| model | depth | baseline acc | max single-layer drop | at | criticality | sig layers | L* |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Mitra | 12 | 0.652 | 0.134 (to 0.518, chance 0.521) | L1 | 1.023 | 2 | 0.114 |
| TabICLv2 | 12 | 0.669 | 0.031 | L6 | 0.209 | 1 | 0.458 |
| TabFM | 24 | 0.653 | 0.027 | L14 | 0.205 | 0 | undefined |

Two instrument bugs found and fixed before these numbers were trusted, both
recorded because either would have produced a confident false result:
(a) at 200 queries the binomial noise (SE 0.035) faked a TabICL "L8 collapse"
that vanished at 1000 queries; the profile now carries a 2-SE significance
threshold. (b) TabFM's column stage uses exactly 256 induced points, which
collided with a 256-row support when matching ICL calls by key length, so the
first TabFM run ablated the column stage (head dim 64) rather than the ICL
trunk (head dim 256, 24 calls, key-side mask). Predicate is now per-model and
verified against the architecture (the model-API notes).

### The registered L* rule is INAPPLICABLE, and that is reported, not patched

Section 5 registered linear interpolation in `L*`. TabFM has NO layer whose
ablation exceeds noise, so its `L*` is undefined and the registered rule
cannot be evaluated. Per section 4 step 1's fallback this would mean "measure
TabFM with no prediction". The depth hypothesis is not falsified (TabICL 0.458
is later than Mitra 0.114, as expected) but it is not decidable on TabFM.

### Replacement statistic, declared post-hoc, applied prospectively

The profiles suggest the discriminating variable is not depth but
**criticality**: whether ANY single layer's cross-row attention is load
bearing. Mitra collapses to chance when one layer is uniformised
(criticality 1.02); TabICLv2 and TabFM never lose more than 0.03
(criticality 0.21, 0.21). Read mechanistically: Mitra funnels context through
one bottleneck, so a single row's contribution survives the funnel intact,
while distributed-transfer models average context across many layers and
contract.

**This statistic was chosen after seeing the two calibration profiles and is
NOT pre-registered.** It is stated here, with its interpolation, before the
TabFM influence grid runs, so the TabFM exponent is a genuine out-of-sample
test of a two-point rule. The paper must describe it exactly that way.

```
alpha_pred = alpha_TabICL + (alpha_Mitra - alpha_TabICL)
                          * (C_TabFM - C_TabICL) / (C_Mitra - C_TabICL)
           = -1.057 + 0.713 * (0.205 - 0.209) / (1.023 - 0.209)
           = -1.060
```

**REGISTERED PREDICTION: TabFM `alpha(Q_mean)` = -1.06, tolerance +/- 0.25,
i.e. the interval [-1.31, -0.81]. TabFM should dilute at the posterior rate,
like TabICLv2 and unlike Mitra.**

Secondary, unchanged from section 6: TabFM shuffled trunk in [-1.1, -0.9];
`n_eff` slope in [+0.90, +1.00].

Falsification is meaningful: the alternative hypothesis available before this
measurement was that TabFM, having twice TabICLv2's ICL trunk depth and thus
more cross-row coupling capacity, would escape the contraction class like
Mitra. Criticality predicts the opposite. If TabFM comes in above -0.8, this
rule is wrong and the paper reports it as a failed prediction.

---

## K4d RESULT, 2026-08-02 ~about 13:30: THE REGISTERED PREDICTION FAILED

TabFM trained, higgs, n 64-2048, k=32, 6 seeds
(`runs/2026-08-02T13xx_k4-higgs-tabfm`):

| statistic | all n | n >= 256 |
| --- | --- | --- |
| alpha(Q_mean) | **-0.745 (0.038)** | **-0.786 (0.049)** |
| alpha(Q_max) | -0.644 (0.039) | -0.665 (0.048) |
| alpha(n_eff) | +0.962 (0.008) | +0.960 (0.016) |

**Primary prediction MISS.** Registered interval was [-1.31, -0.81] (point
-1.06). Measured -0.745, which is 0.315 from the point prediction and 0.065
outside the interval; the n>=256 window (-0.786) misses too, by 0.024. The
criticality rule said TabFM would behave like TabICLv2. It does not.

**Secondary prediction 2 HIT**: n_eff slope +0.962, inside the registered
[+0.90, +1.00]. n_eff has now failed to separate anything across 14 arms.
Secondary prediction 1 (shuffled trunk in [-1.1, -0.9]) is still running.

### What this falsifies, stated without rescue

Criticality does not predict the dilution exponent. TabFM has no load-bearing
single layer (criticality 0.21, identical to TabICLv2's 0.21) and yet dilutes
at -0.745, a third of the way from TabICLv2 to Mitra rather than at
TabICLv2's rate. A single-layer-bottleneck story is therefore not the
mechanism, or not the whole mechanism. Both mechanistic hypotheses this
project has advanced (readout family, then transfer criticality) are now
falsified against measurement. The paper reports both failures.

### What survives, and is strengthened

The three trained models span a WIDE and well-resolved range on the same
protocol: TabICLv2 -1.057 (0.064), TabFM -0.745 (0.038), Mitra -0.344 (0.141)
on higgs. That is a continuum, not a binary, and the middle point is measured
with the tightest SE of the three. The empirical law and its
trained-versus-untrained attribution do not depend on any mechanistic story.

Registered consequence for the writeup, binding: the paper leads with the
measured law plus its controls, presents criticality as a hypothesis that the
out-of-sample test REJECTED, and makes no mechanistic claim it has not
tested. "We could not predict the exponent from architecture" is the honest
finding and it is stated in the abstract, not buried.

Open and explicitly not answered here: what does set the exponent. Candidates
not tested (recorded so nobody claims we tested them): pretraining prior and
data mixture, trunk width versus depth, and the induced-point bottleneck
unique to TabFM, which is the obvious suspect for why TabFM sits between the
other two and is the first thing a follow-up should ablate.

## K4 secondary prediction 1 ALSO FAILED, and it is the more interesting failure

TabFM shuffled trunk, higgs (partial at time of writing, 6 seeds at n<=1024,
4 at n=2048; 511 trunk tensors permuted, disagreement gate max|dm| = 4.77):

`alpha(Q_mean) = -0.804 (0.031)`.

Registered interval for the shuffled arm was [-1.1, -0.9]. MISS.

Consequence, if it survives the sanity check below: TabFM's trained arm
(-0.745, 0.038) and its own untrained control (-0.804, 0.031) differ by 0.059
against a pooled SE of 0.049, about 1.2 SE. NOT SIGNIFICANT. So TabFM's
sub-posterior dilution is ARCHITECTURAL, not learned, in direct contrast to
Mitra (gap 0.654, 4.6 SE).

This gives three qualitatively different models on one protocol:

| model | trained | shuffled | gap | reading |
| --- | --- | --- | --- | --- |
| TabICLv2 | -1.057 (.064) | -0.978 (.045) | 0.079, 1.0 SE | contracts; architecture contracts too |
| TabFM | -0.745 (.038) | -0.804 (.031) | 0.059, 1.2 SE | sub-posterior, and the ARCHITECTURE already is |
| Mitra | -0.344 (.141) | -0.998 (.009) | 0.654, 4.6 SE | sub-posterior, and it is LEARNED |

Two distinct routes to sub-posterior dilution, separable only because every
arm carries its own untrained control. This is a better result than the registered prediction would have been, and it is not the one predicted.

**It also falsifies a claim currently in the draft**: "Both architectures,
with learned structure destroyed, are normalized aggregators that dilute at
the posterior rate." True for TabICLv2 and Mitra, FALSE for TabFM. The draft
sentence must be narrowed to the two models it was measured on. Logged here
so the correction is traceable rather than silent.

REQUIRED BEFORE INTERPRETING (quality gates, saturation clause): the shuffled
TabFM's Q_mean at n=64 is 1.435, far above any trained arm, so its margin
scale must be checked for logit saturation and its accuracy for degeneracy.
If margins are pinned or the model is at chance with extreme logits, the
exponent is an artifact of scale, not an architectural property, and this
whole section is withdrawn. Check running
(`tabfm_shuf_sanity.py`); result appended below before any of
these numbers enters the paper.

### Saturation check: PASSED, the shuffled-TabFM exponent is interpretable

Higgs, 240-query pool, seed 0 (`tabfm_shuf_sanity.py`):

| arm | n | acc | median abs margin | p95 | max | frac pinned | frac abs>25 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| trained | 64 | 0.521 | 0.332 | 0.844 | 1.488 | 0.000 | 0.000 |
| trained | 512 | 0.667 | 0.723 | 2.084 | 3.267 | 0.000 | 0.000 |
| trained | 2048 | 0.771 | 0.768 | 2.995 | 4.690 | 0.000 | 0.000 |
| shuffled | 64 | 0.512 | 1.163 | 3.538 | 5.411 | 0.000 | 0.000 |
| shuffled | 512 | 0.492 | 2.512 | 4.870 | 6.809 | 0.000 | 0.000 |
| shuffled | 2048 | 0.533 | 1.540 | 3.355 | 5.603 | 0.000 | 0.000 |

No probability within 1e-6 of a bound at any cell, no margin beyond 25, max
6.8. The shuffled model is at chance (0.49 to 0.53 against base rate ~0.52),
which is what a randomized network should be and is true of every shuffled
control in this paper; it is NOT saturated or degenerate. The exponent is a
property of the architecture's sensitivity scaling, which is what the control
is for. The section above therefore stands.

Residual caveat, recorded honestly and applying to EVERY arm, not just this
one: `Q_mean` is an absolute margin change, and margin scale varies with `n`
(shuffled TabFM median 1.163, 2.512, 1.540 at n = 64, 512, 2048, i.e.
non-monotone by a factor ~2). Over a 32x span in `n` a 1.3x scale drift
contributes about 0.08 to a fitted slope, which is smaller than the effects
claimed (0.65 for Mitra) but comparable to the TabFM trained-vs-shuffled gap
(0.059) and therefore an additional reason NOT to claim that gap as real. A
scale-normalized statistic is the obvious robustness check and is registered
as future work rather than run now, since it would change the primary
statistic mid-paper.

Net: TabFM trained and its own untrained control are indistinguishable
(0.059, 1.2 SE, and within the scale-drift budget). Report as "no detectable
learned component on TabFM", not as "TabFM's deviation is architectural",
since the latter overstates what a null result licenses.

### K4 magic replication: prediction misses again, and TabFM is dataset-STABLE

TabFM trained, magic (`runs/2026-08-02T15xx_k4-magic-tabfm`):
alpha(Q_mean) = -0.760 (0.075) all-n, -0.737 (0.155) n>=256; n_eff +0.907.
The registered [-1.31, -0.81] interval misses on this dataset too.

Trained alpha(Q_mean) by dataset, all three models, same protocol:

| dataset | TabICLv2 | TabFM | Mitra |
| --- | --- | --- | --- |
| higgs | -1.057 (.064) | -0.745 (.038) | -0.344 (.141) |
| magic | -1.017 (.043) | -0.760 (.075) | -0.749 (.049) |

Two observations that were not predicted and are recorded as observations, not
claims:

1. **TabFM's exponent is dataset-stable** (-0.745, -0.760; difference 0.015,
   well inside SE) while **Mitra's is dataset-variable** (-0.344, -0.749;
   difference 0.405, about 2.7 pooled SE). Whatever sets Mitra's position on
   the continuum is data-dependent in a way TabFM's is not.
2. **On magic, TabFM and Mitra are indistinguishable** (-0.760 vs -0.749).
   The Mitra-versus-TabFM separation exists on higgs only. Any claim ordering
   these two models must therefore be made per dataset, and the paper must not
   present a single global ordering of the three.

What holds on both datasets: TabICLv2 contracts at the posterior rate and the
other two do not. That two-way split is the replicated finding; the
three-way ordering is not.

### K4 COMPLETE: TabFM's non-contraction replicates and is not detectably learned, on both datasets

| dataset | trained | own shuffled control | gap | SE ratio |
| --- | --- | --- | --- | --- |
| higgs | -0.745 (.038) | -0.825 (.042) | 0.080 | 1.4 SE |
| magic | -0.760 (.075) | -0.849 (.059) | 0.090 | 0.9 SE |

Both registered TabFM predictions failed (exponent -1.06 +/- 0.25; control in
[-1.1,-0.9]), and both failures replicate across two datasets. The finding is
that TabFM's architecture does not contract at the posterior rate even with
learned structure destroyed, and that pretraining adds no detectable further
departure (gaps 1.4 and 0.9 SE, both within the margin-scale drift budget).

Contrast with Mitra, whose control DOES contract (-0.998, -1.030) and whose
trained-minus-control gap is 4.6 and 5.5 SE. The two models reach similar
trained exponents on magic (-0.760 vs -0.749) by completely different routes,
which no measurement of trained models alone could distinguish. This is now
the strongest argument in the paper for per-model untrained controls.
