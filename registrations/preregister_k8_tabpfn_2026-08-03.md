# Pre-registration: K8, TabPFN as the fourth model family

Date 2026-08-03 about 10:40. Status: registered before any K8 influence cell runs.

## 1. Why this model, and which checkpoint

TabPFN is the canonical prior-data fitted network: the model whose entire
stated semantics is amortized approximate Bayesian posterior prediction over a
synthetic prior. Every other model we measure is a descendant of that idea.
That makes it the sharpest possible test of the paper's frame, because if any
tabular in-context learner should contract at the posterior rate, it is this
one.

Checkpoint availability, verified 2026-08-03 (license status per the
PriorLabs account):

| checkpoint | params | licence | usable |
| --- | --- | --- | --- |
| TabPFN-v2-clf (12-block, the one Bilos audited) | 7.2M | priorlabs-1-1 | **NO, not accepted** |
| tabpfn-v2.5-classifier-v2.5_default | 10.7M | tabpfn-2.5-license-v1.1 | yes |
| tabpfn-v2.6 | not probed | tabpfn-2.6-license-v1.0 | yes |
| tabpfn-v3-classifier-v3_default | 53.2M | tabpfn-3-license-v1.0 | yes |

We CANNOT run the exact checkpoint Bilos et al. audited, so K8 cannot test his
readout-family label directly. That limitation is stated in the paper rather
than blurred: v2.5 and v3 are successors he explicitly did not audit.

K8a runs **v2.5** first (fastest at 23.9 s/call on MPS, and the direct
successor to the audited v2). K8b runs **v3** if K8a is informative; v3 is
independently interesting because its parameter tree contains a named
`column_aggregator` alongside separable `icl_blocks`, structurally analogous
to the induced-point stage where TabFM's learned escape was localized (K6b).

## 2. Protocol

Identical to every other arm: higgs, `n` in {64,128,256,512}, `k=32`, 50
clean-correct queries, 6 seeds, fp32, single view (`n_estimators=1`), both
`Q_mean` and the length-matched `Q_pair`. Verified exactly deterministic
across repeat fit+predict (max |dp| = 0.0) at fp32 on both CPU and MPS.

Two arms: trained, and **full-scope shuffle** (every float parameter permuted
within-tensor). Full scope, not trunk scope, because K6 established that a
trunk-scoped control can miss the carrier entirely and report a learned effect
as architectural. Gated on a disagreement check against the trained model.

## 3. Predictions, registered now

1. **Primary, sharp**: TabPFN v2.5 trained `alpha(Q_pair)` lands in
   `[-1.15, -0.85]`, i.e. it DOES contract at the posterior rate. Rationale:
   it is the model most explicitly trained to approximate a Bayesian
   posterior, and the one other PFN-lineage model we measured (TabICLv2)
   is the closest to `-1` of any foundation model in the study.
   Honest prior: 55 percent.
   **If it fails, that is the stronger result**: the canonical
   posterior-approximating tabular model does not contract like a posterior,
   which is a failure against its own stated semantics and would become the
   paper's opening example.
2. Full-shuffle control lands in `[-1.15, -0.85]`, as every control measured
   so far has (TabICL -0.978, Mitra -0.998, TabFM full -1.064, and now the
   classical LR reference at -1.214 for comparison).
3. `Q_pair` agrees with `Q_mean` within 0.10, as on all six K7 arms.
4. No prediction is registered for `n_eff`; that statistic has separated
   nothing across 16 arms and is reported without interpretation.

## 4. Cost, checked before launching

Measured warm-loop cost on MPS at n=256: 23.9 s/call (CPU 41.7 s/call). Per
arm: 33 calls x 6 seeds x 4 n-values = 792 calls, about 5.3 h. Both arms
about 10.5 h, one overnight run on MPS while the CPU stays free.

v3 measured at roughly 45 s/call, so K8b would be about 20 h. Not launched
until K8a returns, per budget discipline: a second checkpoint of the same
family is only worth 20 h if the first one shows something.

Cheaper designs considered and rejected: fewer seeds (seed variance is the
binding noise, established in the k3b design revision); `k=16` (halves cost
and is legitimate for `Q_mean`/`Q_pair`, which are unbiased at any `k`, but
would break `Q_max` comparability with every other arm in the paper).

## 5. What each outcome means

- Contracts (prediction 1 holds): TabPFN joins TabICLv2 on the contracting
  side. The paper's split becomes two PFN-lineage models contracting and two
  others not, and the "which models escape" question gets a sharper shape.
- Does not contract: the canonical posterior-approximating model fails its own
  semantics. This becomes the paper's lead example and materially strengthens
  the framing, since a reviewer cannot dismiss TabPFN as a niche checkpoint.
- Either way the trained-versus-full-shuffle contrast tests whether
  "pretraining creates the escape" generalizes to a fourth architecture.

---

## K8a RESULT, 2026-08-03 about 11:50: PRIMARY PREDICTION FAILED. The canonical PFN does not contract.

TabPFN v2.5 trained, higgs, n 64-512, k=32, 6 seeds
(`scripts/exp/k8_higgs_tabpfn25.json`):

| statistic | alpha |
| --- | --- |
| Q_pair_max (Nagler Eq. 5) | **-0.381 (0.112)** |
| Q_pair | -0.374 (0.123) |
| Q_mean | -0.299 (0.113) |
| n_eff | +1.022 (0.027) |

Registered prediction 1 was `alpha(Q_pair)` in `[-1.15, -0.85]`, prior 55
percent. Measured -0.374, more than 4 SE outside the interval. **MISS**, and
it is the outcome this registration named in advance as the stronger one.

TabPFN is the canonical prior-data fitted network: the model whose entire
stated semantics is amortized approximate Bayesian posterior prediction. Its
diminishing-sensitivity exponent sits at 0.38, **below the 1/2 consistency
threshold of Nagler's own Theorem 5.2**, the foundational theory OF this model
class. So does Mitra (0.29). TabICLv2 (0.95) and, so far, TabFM (0.61) do not.

Nagler's statistic across four trained models on one protocol, higgs:

| model | alpha(Q_pair_max) | below 1/2? |
| --- | --- | --- |
| TabICLv2 | -0.952 (0.052) | no |
| TabFM | -0.610 (0.084) | no |
| **TabPFN v2.5** | **-0.381 (0.112)** | **yes** |
| Mitra | -0.292 (0.140) | **yes** |

This is now the paper's opening example, exactly as registered. It cannot be
dismissed as a niche checkpoint: it is the reference model of the field.

Caveats binding on the writeup: one dataset; `n <= 512`; and the trained-vs-own
-control contrast, which is the paper's actual inferential instrument, awaits
the shuffled arm (relaunched, see below). The trained number alone establishes
the exponent, not its attribution.

### Instrument defect found and fixed before the control arm ran

The first shuffled-arm launch aborted on its own disagreement gate
(`max|dm| = 0.0000`). Diagnosis: TabPFN's `fit()` constructs a NEW model object
and reloads clean weights from the checkpoint, so a shuffle applied once is
wiped by the next fit. Verified directly: shuffle effect 0.766 without refit,
0.000 after refit. The influence loop calls `fit()` per deletion, so every
shuffled cell would have silently measured the TRAINED model.

This is the third wrapper trap in this project (Mitra `USE_HF` ignoring
`state_dict`; Mitra's stochastic inference stack; now TabPFN's refit reload),
and the second one caught only because a disagreement gate was mandatory. Fix:
re-apply the identical permutation (fixed generator seed) after every fit, so
the arm measures one fixed randomized function. A second gate now also asserts
refit determinism. Both pass: disagreement 1.077, refit determinism 0.00e+00.

## Late scoring of predictions 2 and 3, 2026-08-23 02:10 (surfaced by the closing artifact check)

Predictions 2 and 3 of section 3 were never scored in this file. From
the stored artifacts, re-derived per seed (6 seeds, 64-512):
- Prediction 2 (full-shuffle control alpha in [0.85, 1.15], signed
  slope in [-1.15, -0.85]): runs/2026-08-03T1124_k8-higgs-tabpfn25-shuf
  reads alpha(Q_mean) 0.219 +/- 0.057 and alpha(Q_pair) 0.235 +/-
  0.062, 10-11 SE outside the band on either statistic: MISS. The
  value has been printed as a measurement since the first draft (the
  TabPFN full-scope control, Table tab:controls; App N); the miss
  reverses the expectation that every randomized control contracts
  near 1.
- Prediction 3 (Q_pair within 0.10 of Q_mean for the trained model):
  |0.374 - 0.305| = 0.068 on the position-clean arm (0.074 on the
  scheme-A arm): HIT.
Ledger effect: +2 units, +1 miss (233 -> 235 units, 68 -> 69 misses);
disclosed in App P as a late scoring, the k6b and K3d precedents.
