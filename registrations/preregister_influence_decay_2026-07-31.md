# Pre-registration: single-row influence decay versus context size

Date: 2026-07-31. Author: the authors. Status: registered, not yet run.
Per the quality gates section 3, this file is written before the run.
Cells are empty and are filled from run logs. Restructuring rows or columns after
the fact requires a written note in this file explaining why.

Serves both tracks. For the ICLR track (the proposal) this is the carrying
measurement. For the companion study (the proposal) it is gap G8, the bounded-difference
constant the McDiarmid argument needs, and it feeds C6.

## 1. Question

How does the influence of a single context row on the query logit scale with context
size `n`, and does the exponent differ between readout families?

Define, for query `x*` and support `S` of size `n`:

```
z_0      = f(x*; S)
z_i      = f(x*; S \ {i})
d_i      = |z_i - z_0|
```

Fit `Q(n) ~ n^(-alpha)` where `Q` is the concentration statistic in section 3.

## 2. The statistic, and why not the mean

**The mean cannot answer the question.** For an attention-weighted vote the weights
sum to 1, so mean `d_i` is `1/n` by construction. For a class-mean prototype over
`n/C` rows it is `C/n`. Both give `alpha = 1` regardless of readout. Reporting the
mean and concluding "no separation" would be an artifact of the normalisation.

The separating quantity is **concentration**: whether influence is spread over all `n`
rows or held by a few. Registered statistics, all computed on the same draws:

| Symbol | Definition | Role |
| --- | --- | --- |
| `Q_max` | `max_i d_i` over a fixed-size sample of `k` rows | primary |
| `Q_99` | 99th percentile of `d_i` over the same `k` | primary, robust to one outlier |
| `Q_mean` | mean `d_i` over the same `k` | control, expected slope `-1` for every model |
| `H` | entropy of the normalised `d_i` distribution | secondary, concentration in nats |

`Q_mean` is registered as a **control that must come out near `-1`**. If it does not,
the pipeline is wrong, not the model.

## 3. The `k` trap, and the fix

Full leave-one-out is `n` forward passes per query. At `n = 2048`, 50 queries and 3
seeds is 307,200 passes, roughly 116 hours for a single cell at the measured 1.36 s.
Infeasible.

Sampling `k` rows and taking the max is biased downward, and the bias grows with `k`.
**If `k` scales with `n`, that bias is confounded with the exponent being measured and
the result is meaningless.** Therefore:

**`k = 128` rows sampled uniformly without replacement, fixed at every `n`.** Max-of-128
is then the same estimator at every context size and is comparable across the grid.
At `n = 64` and `n = 128`, `k = n` (full LOO), which is noted in the table rather than
silently different.

The row sample is drawn once per (dataset, seed, `n`) cell and shared across all
learners and all queries in that cell, so comparisons are paired.

## 4. Fixed parameters

| Parameter | Value | Rationale |
| --- | --- | --- |
| Model | TabICLv2, `tabicl-classifier-v2-20260212` | the installed checkpoint, verified in the model-API notes |
| `n_sup` | 64, 128, 256, 512, 1024, 2048 | six points over 1.5 decades; needs range below the 256 gate, see section 7 |
| `k` | 128 | section 3 |
| Queries | 50 clean-correct per cell | quality gate |
| Seeds | 3 | quality gate; mean and SE reported, never a point estimate |
| Datasets | Adult, Bank Marketing, Credit-g | 3 for the headline; Adult alone for the pilot |
| Logit | `predict_logits`, binary margin | existing wrapper |
| Order | fixed across clean and ablated arms | G6; TabICL is not proven order-invariant |

## 5. Tables to fill

### Table 1, primary. Fitted exponent by statistic, per dataset

| Dataset | `alpha(Q_max)` | `alpha(Q_99)` | `alpha(Q_mean)` | `alpha(H)` |
| --- | --- | --- | --- | --- |
| Adult | | | | |
| Bank Marketing | | | | |
| Credit-g | | | | |

Mean and SE over 3 seeds. Fit by OLS on `log Q` against `log n`, with a 95 percent CI
on the slope from the seed-level fits, not from within-seed residuals.

### Table 2. Raw statistic by context size, Adult

| `n` | `k` used | `Q_max` | `Q_99` | `Q_mean` | `H` |
| --- | --- | --- | --- | --- | --- |
| 64 | 64 (full) | | | | |
| 128 | 128 (full) | | | | |
| 256 | 128 | | | | |
| 512 | 128 | | | | |
| 1024 | 128 | | | | |
| 2048 | 128 | | | | |

### Table 3. Control arm, untrained weights

Same grid with the checkpoint's ICL trunk re-initialised, shuffled within-layer.
Registered because the SSMax measurement on 2026-07-31 produced a length-dependent
trend that a random-init control showed was an artifact of the functional form
(the lab log, Mann-Whitney `p = 0.84`). Any exponent we report must be shown to be
the trained model's and not the architecture's.

| Arm | `alpha(Q_max)` | `alpha(Q_mean)` |
| --- | --- | --- |
| trained | | |
| re-initialised trunk | | |

## 6. Predictions, registered before the run

Biloš et al. 2605.21288 classify TabICLv2 as a **nearest-prototype** reader with no
sharp attention at any layer. The derivation in the proposal section 2 therefore
predicts, for this model:

1. `alpha(Q_mean) = 1.00 +/- 0.05`. Pipeline control.
2. **`alpha(Q_max)` close to 1**, because a prototype spreads influence over the whole
   class. Registered point prediction `0.8 <= alpha(Q_max) <= 1.1`.
3. `alpha(Q_max)` significantly **below 0.5** on this model would contradict Biloš's
   prototype classification and is the registered surprise outcome.

**This experiment cannot confirm the ICLR thesis and is not designed to.** The thesis
is a claim about a separation between families, and TabICLv2 supplies only the
prototype arm. Outcome 2 validates the derivation and the pipeline; the thesis is
decided only when Mitra (attention-vote, `autogluon/mitra-classifier`) is measured
against the identical protocol. Recording this here so that a confirming result is not
later written up as though it settled anything.

## 7. Gate exceptions, declared in advance

`n_sup` of 64 and 128 are below the quality-gate floor of 256. They are included
because the object of study is the scaling itself and a two-point fit above 256 would
be worthless. Handling, binding on the writeup:

- The headline `alpha` is fitted over `n >= 256` only.
- The full-range fit including 64 and 128 is reported alongside, labelled as such.
- If the two fits disagree beyond their CIs, that disagreement is the result and gets
  reported, not smoothed over.
- Cells at `n < 256` carry the label "below gate" in every table caption.

## 8. Cost, estimated before the schedule was fixed

Per query: `k = 128` LOO passes plus 1 baseline. Per cell: `129 x 50 x 3 = 19,350`
passes. Using measured 0.35 s at small `n` and 0.53 s at `n = 1024`, 1.36 s at 2048:

| `n` | s/pass | hours/cell |
| --- | --- | --- |
| 256 | 0.35 | 1.9 |
| 512 | 0.42 | 2.3 |
| 1024 | 0.53 | 2.8 |
| 2048 | 1.36 | 7.3 |

Adult, six `n` values: roughly 17 hours. Three datasets: roughly 50 hours. Plus the
re-initialised control arm on Adult only, roughly 17 hours.

**Pilot first**: Adult, 20 queries, 1 seed, `k = 64`, all six `n`. Roughly 1.5 hours.
Labelled pilot, barred from any headline claim, run purely to see the slope and to
check that `Q_mean` lands on `-1` before spending 50 hours.

Batching multiple LOO variants into one forward call, if the wrapper supports it,
would cut these substantially and should be checked before the full run.

## 9. What would invalidate the run

- `Q_mean` slope not within `-1 +/- 0.1`. Pipeline bug, not a finding.
- Trained and re-initialised arms indistinguishable. The exponent is the
  architecture's, not the model's, exactly as in the SSMax case.
- Seed-level slope CIs overlapping zero width, meaning too few queries to fit.
- Order sensitivity (G6) larger than the effect being measured. Check G6 first, it is
  five minutes.

---

## Design revision, 2026-08-01, after the K3 v1 partial run

Restructuring recorded here per section 3 of the quality gates. The v1 Mitra partial
data is preserved in `scripts/exp/k3_v1_abandoned/`, not deleted.

**What v1 showed.** Mitra's `Q_mean` slope came out `+0.579 (0.169)` over
`n` in {64, 128, 256}, which section 9 registers as an invalidation condition
("`Q_mean` slope not within `-1 +/- 0.1`. Pipeline bug, not a finding.").

**Diagnosis: not a bug.** Probability saturation was checked and ruled out; Mitra's
margins on higgs are small and well conditioned (median `|margin|` 0.44 at `n=64` and
0.50 at `n=256`, max 2.06, zero fraction beyond `|margin| > 25`, zero probabilities
within `1e-6` of the bounds). The same code gives `-0.943` on TabICLv2 with identical
data. The registered expectation was itself wrong: it assumed every readout is a
normalised weighted average over context labels, so that mean influence must fall as
`1/n`. Mitra violates that premise. **The control failure is the result, not an
artifact**, and it is a stronger claim than the concentration story the thesis was
built on: at `n = 256`, deleting one row of 256 moves Mitra's margin by about 0.13
against a typical margin of 0.5, and that does not shrink relative to `n = 64`.

**Consequent design changes**, all made before the v2 run and binding on it:

| Change | v1 | v2 | Reason |
| --- | --- | --- | --- |
| Primary statistic | `Q_max` | **`Q_mean`** | It now carries the separation (TabICL `-0.94` vs Mitra `+0.58`, gap 1.6) and it answers the thesis question, does single-row influence dilute, directly. |
| `k` | 128 | **32** | `Q_mean` is an unbiased estimate of the mean at any `k`; only `Q_max` needs `k` fixed for comparability. Cuts cost 4x. `Q_max` is retained as secondary and remains comparable because `k` is still fixed across all `n` and both models. |
| Seeds | 3 | **6** | Mitra's seed-to-seed spread is large (`Q_mean` 0.040 to 0.201 at fixed `n`), so the binding noise is the support draw, not `n`-resolution. v1 spent its budget on the wrong axis. |
| `n` range | 64 to 1024 | **64 to 512** | Per-call cost scales as `n^0.99` on CPU, so `n=1024` alone was 12.2 h per arm. |
| Budget | 44 h | **~12 h** | With better statistics on the axis that matters. |

**Prediction for v2, registered now.** TabICLv2 `alpha(Q_mean)` near `-0.95`,
replicating the four datasets already measured. Mitra `alpha(Q_mean)` **materially
above `-0.5`**, i.e. influence that does not dilute with context size. The separation
is real only if it also exceeds the trained-versus-shuffled gap within each model,
which is why both control arms are in the same script.

---

## Design revision 2, 2026-08-01 18:44, k3b Mitra arms stopped mid-run

Restructuring recorded per section 3 of the quality gates. Trigger and evidence:
`preregister_mitra_noisefloor_2026-08-01.md` and
`scripts/exp/mitra_noisefloor_diag.{json,log}`.

**What happened.** While building the readout-verification instrument, repeated
`predict_proba` calls on identical inputs were found to disagree. Source
inspection of the installed autogluon 1.5.0 Mitra found three stochastic or
precision stages between caller arrays and the transformer, all active at
inference with `n_estimators=1`:

1. `RANDOM_MIRROR_X = True` default: `Preprocessor.fit` draws random per-feature
   sign mirrors from the UNSEEDED global `random` module on every `fit()` call
   (their `set_seed` was removed in v1.4). Test-time augmentation intended for
   the 8-member ensemble, still on for a single estimator.
2. `DatasetFinetune.__getitem__` permutes the full support per predict call
   (`rng.choice(n, n, replace=False)`); trainer rng reseeds per fit, so the
   permutation differs between fits of different-length supports (S vs S minus
   one row), exactly the pair the LOO statistic compares.
3. All compute under `torch.autocast(cpu, bfloat16)`, eps 3.9e-3.

**Measured (diagnostic, n=64, higgs, registered before running).** D1: identical
arrays, repeat fit+predict, max |d margin| = 0.188. D2 (bf16, refit per repeat):
mean pairwise |d margin| = 0.0497. D3 (fp32, same): 0.0403, so the mirror
augmentation dominates and bf16 adds ~0.01. The k3b-measured Mitra Q_mean at
n=64 is 0.082: the call-noise floor is ~60 percent of the signal, far inside the
registered factor-3 stop band, and the mechanism is n-independent by
construction (a global input transform), so it flattens any decaying influence
curve and can manufacture the non-dilution slope.

**Decision, per the registered rule.** The k3b Mitra trained arm (pid 39069,
worker 69975) was stopped at about 18:40 during n=256 seed 0; the shuffled arm never
started. All Mitra cells collected under the stochastic wrapper (v1 k=128 run
AND k3b k=32 run) are quarantined: `scripts/exp/k3_v1_abandoned/`,
`scripts/exp/k3b_quarantine/`. They appear in no table except as the
quarantine record. The TabICLv2 arms of k3b are unaffected (own thin wrapper,
fp32, MPS, K0 order noise 6.5e-6) and stand.

**Interpretation correction.** The 2026-08-01 revision above ("the control
failure is the result") attributed Mitra's non-1/n Q_mean to the model. That
attribution is WITHDRAWN as unproven: the measured call-noise floor is of the
same order as the signal it was based on. Whether Mitra dilutes influence is,
as of this note, an open question that K3c answers.

**K3c, the replacement design**, registered in
`preregister_k3c_2026-08-01.md` before launch: identical protocol under a
deterministic harness (augmentation flags off, caller-controlled support order,
fp32 compute; `influence_decay_mitra.py --deterministic`), gated by a Mitra
order-sensitivity test (K0 analogue) that must show noise well below signal
before the arms run. fp32 on this CPU measured ~9x FASTER than the bf16 path
(D3 vs D2 wall time), so K3c costs less than the run it replaces.
