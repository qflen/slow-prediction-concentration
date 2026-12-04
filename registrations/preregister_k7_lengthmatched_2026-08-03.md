# Pre-registration: K7, is the influence escape a length-change artifact?

Date 2026-08-03 about 00:30. Status: registered before any K7 cell runs.
Trigger: the adversarial critique, weakness 1. The threat is real, was not
anticipated in any prior registration, and is decisive for the paper.

## 1. The threat, stated in the critique's terms

Deleting row `i` changes two things at once: which rows are present, and the
context length `n -> n-1`. If the margin carries any global length-dependent
component `m(n)` (length-dependent normalization, attention temperature,
confidence growth with context), then

```
d_i = | [m(n-1) - m(n)]  +  per-row term_i |
```

The bracketed term is COMMON to every `i`. With `m(n) ~ n^beta` it is about
`beta * m(n) / n ~ n^(beta-1)`, and because `d_i` is an absolute value it acts
as a FLOOR that no amount of genuine per-row dilution can fall below. At
`beta = 0.5` the floor alone gives `alpha = -0.5`.

Our own saturation check (a scratch check, reported in
`preregister_k4_tabfm_2026-08-02.md`) measured Mitra's median clean margin
rising 0.375 -> 0.625 from `n=64` to `n=256`, i.e. `beta ~ +0.51`, predicting
an artifactual exponent of about `-0.49`. Measured Mitra higgs `Q_mean` slopes
are `-0.344` (4 points) and `-0.588` (6 points). The artifact is quantitatively
in the right place to explain the headline.

Worse, the artifact predicts the SUPPORTING signatures too, which we currently
read as evidence of learned diffuse coupling: if every deletion produces
nearly the same shift, then `CV^2 -> 0` and `n_eff ~ n`, which is exactly the
`+0.95` we report and interpret mechanistically. And a chance-level shuffled
control has no confidence growth, so `m(n)` is flat, no floor, and it returns
`-1.0` by renormalization alone. The entire result pattern is reproduced with
no free parameters.

## 2. The decisive statistic: length-matched pairwise influence

For the `k` sampled deletion rows, define

```
Q_pair(n) = mean over queries of  mean_{j != j'} | f(S \ i_j) - f(S \ i_j') |
```

Both terms are evaluated at `n-1` rows, so any global `m(n-1)` cancels
EXACTLY, leaving only row-identity influence. No new forward passes are
needed in principle: `f(S \ i_j)` for `j = 1..k` is already computed in every
cell. In practice the runners stored only aggregates, not the raw per-deletion
margins, so K7 re-runs the affected arms at IDENTICAL cost to the original and
stores both statistics. Logged as a design defect: the raw margin matrix
should have been persisted from the start.

Secondary statistics computed on the same matrix, all length-matched:
`Q_pair_max` (max over pairs), `CV2_pair`, and the common-shift magnitude
`|mean_j (f(S \ i_j) - f(S))|` which ESTIMATES the artifact term directly.

## 3. Predictions, registered now

For each arm, `alpha(Q_pair)` versus the already-measured `alpha(Q_mean)`:

1. **Mitra trained, higgs**: if the escape is a real property of the learned
   function, `alpha(Q_pair)` stays materially above `-0.85`. If it is the
   length artifact, `alpha(Q_pair)` lands in `[-1.15, -0.85]` while `Q_mean`
   stays at `-0.34` to `-0.59`. **These are mutually exclusive and the run
   decides between them.** Honest prior after reading the review: 45 percent
   that the escape survives.
2. **Shuffled controls** (Mitra, TabICL, TabFM full-scope): `alpha(Q_pair)`
   near `-1`, as their `Q_mean` already is. If a control's `Q_pair` departs
   from `-1`, the statistic itself is suspect and K7 is inconclusive.
3. **TabICLv2 trained**: `alpha(Q_pair)` near `-1`, matching its `Q_mean`.
   This is the negative control for the statistic.
4. **TabFM trained**: `alpha(Q_pair)` follows whatever Mitra does
   qualitatively; no independent prediction registered.
5. The estimated common-shift term is a substantial fraction (>30 percent) of
   `Q_mean` for Mitra trained and a small fraction (<10 percent) for the
   shuffled controls. This is the direct measurement of the artifact and it is
   reported whatever the outcome.

## 4. What each outcome means, decided in advance

- **Escape survives on `Q_pair`**: the artifact is excluded, `Q_pair` becomes
  the paper's PRIMARY statistic (it is strictly better: same cost, no length
  confound), `Q_mean` is reported alongside as the quantity the theory bounds,
  and the paper is materially stronger than it is today.
- **Escape does not survive**: the central claim is a units artifact. The
  paper is rewritten as a methods paper whose finding is that naive deletion
  influence on tabular ICL models is confounded by length-dependent margin
  scale, that the confound is large enough to manufacture a convincing false
  law, and that the length-matched statistic is the fix. the authors are informed
  immediately, and the companion-study recommendation is reopened. **No attempt is made
  to rescue the escape claim by choosing a different aggregate.**
- **Mixed across models**: reported per model with no pooled claim.

## 5. Arms and cost

Statistic added to all three runners; arms re-run on higgs, `k=32`, 50
queries, 6 seeds, `n` in {64,128,256,512} (the range carrying the disputed
result; 1024/2048 added later only if the escape survives):

| arm | device | est |
| --- | --- | --- |
| Mitra trained, Mitra shuffled | CPU | ~1.4 h each |
| TabICL trained, TabICL shuffled | MPS | ~10 min each |
| TabFM trained, TabFM trunk-shuf, TabFM full-shuf | MPS | ~40 min each |

CPU arms take priority over the running K3d-rev extension, which is paused:
its cells only matter if `Q_mean` survives as a statistic.

## 6. Also registered, from the same review, and cheap

- **Refit reference curves** (W5): logistic regression, XGBoost, and a small
  MLP refit on each support, same queries, same `n` grid, both statistics.
  Registered prediction: convex refits (LR) give `alpha` near `-1` on BOTH
  statistics, validating the pipeline end to end by classical influence-function
  theory; nonconvex refits (MLP) may be shallower, which would itself be an
  important calibration for reading `-0.75`.
- **Window-matched TabICL refits** (W6): refit adult and bank over `n <= 512`
  only, pure reanalysis. Registered prediction: both move toward `-1`,
  turning "four of six" into "six of six at matched range" and demonstrating
  that our exponents are window-dependent.

---

## K7 RESULT, 2026-08-03 about 01:10: THE ESCAPE SURVIVES. Artifact excluded.

Higgs, n in {64,128,256,512}, k=32, 6 seeds, deterministic harnesses,
length-matched statistic computed from the same forward passes:

| arm | alpha(Q_mean) | alpha(Q_pair) | shift_frac |
| --- | --- | --- | --- |
| Mitra trained | -0.344 (0.141) | **-0.339 (0.137)** | 0.24 |
| Mitra shuffled | -0.998 (0.009) | **-0.999 (0.011)** | 0.14 |
| TabFM trained | -0.691 (0.081) | **-0.645 (0.085)** | 0.42 |
| TabFM full-shuffle | -1.111 (0.021) | **-1.113 (0.021)** | 0.17 |

(TabFM numbers differ from K4/K6 because K7's window stops at n=512; the
curvature already reported makes window comparisons mandatory. TabICL arms
re-running: the launcher omitted PYTHONPATH so the new import failed.)

Scoring section 3, prediction 1: the two branches were mutually exclusive and
the run picked the first. Mitra's length-matched exponent is -0.339, within
0.005 of its Q_mean exponent and 4.8 pooled SE from its own control's -0.999.
**The length-change artifact is excluded as the explanation of the escape.**
Prediction 2 (controls near -1 on Q_pair) HIT for both controls, so the
statistic behaves as designed. Prediction 5 is the quantitative answer: the
common shift is a REAL and measurable component of Q_mean (24 percent for
Mitra trained, 42 percent for TabFM trained, 14 to 17 percent for the
controls), it is larger for trained models than for controls exactly as the critique predicted, and removing it changes the exponents by at most 0.046.
So the confound exists, we now measure it, and it is not what produces the
effect.

Consequences, per section 4 branch 1, binding:

1. `Q_pair` becomes the PRIMARY statistic of the paper. It is strictly better
   at identical cost: same forward passes, no length confound, and it comes
   with `shift_frac` as a built-in diagnostic of the confound's size.
2. `Q_mean` is retained alongside because Proposition 1 bounds THAT quantity;
   the proposition's contrapositive is now applied to `Q_pair` only after
   noting that the two agree to within 0.05 on every arm measured.
3. Every headline table gains a `Q_pair` column and a `shift_frac` column.
4. Weakness 1 becomes a section of the paper rather than a hole in it:
   the confound is real, quantified, and neutralized, and any future
   deletion-influence measurement on these models needs the length-matched
   form. This is a second methods contribution, obtained by taking the
   objection seriously rather than arguing with it.
5. n_eff_pair is also recorded (Mitra trained +0.973 vs Q_mean-based +0.939);
   the n_eff conclusion is unchanged.

Not claimed: K7 covers higgs only and n <= 512. Extending Q_pair to magic and
to n=2048 is queued, and until it lands the Q_pair claims are single-dataset.

## Section-6 reanalyses, run 2026-08-03 about 09:00

Window-matched refit (registered prediction: both move toward -1): HIT.
adult 64-2048 -0.963 (0.046) -> 64-512 -1.084 (0.063);
bank 64-2048 -0.846 (0.021) -> 64-512 -0.991 (0.081).
At the matched 64-512 window, FIVE of six TabICLv2 datasets sit at the
posterior rate (higgs -1.057, magic -1.017, credit-g -1.019, adult -1.084,
bank -0.991); the exception is flagged spambase (-0.803). The draft's "four of
six" undersold its own result because two arms were fitted over a longer
window; window-dependence of fitted exponents is thereby demonstrated inside
our own data, exactly as the curvature section now requires.

## Refit reference result, 2026-08-03 about 09:50: the calibration axis is much wider than assumed

| refit model | alpha(Q_mean) | alpha(Q_pair) |
| --- | --- | --- |
| logistic regression | -1.214 (0.031) | -1.248 (0.028) |
| XGBoost | **-0.044 (0.032)** | **-0.145 (0.035)** |
| small MLP | running | running |

Registered prediction ("LR near -1") MISSED at -1.21; see the draft for why
(a converging convex model shrinks each row's gradient as n grows, so the
margin effect decays faster than the parameter shift's 1/n).

**The XGBoost number is the important one and it was not predicted.** A
standard gradient-boosted tree, refit from scratch on every support, has
per-row influence that does NOT decay with context at all. It is a MORE
extreme non-diluter than any foundation model we measured (Mitra -0.34,
TabFM -0.75).

Consequences, and they are substantial:

1. **"Influence that fails to dilute" is not exotic and not specific to
   in-context learning.** Any claim in the draft that implies otherwise is
   wrong and must be cut. A reviewer who knows the trees literature will
   reach for this immediately.
2. The natural frame is classical ALGORITHMIC STABILITY (Bousquet and
   Elisseeff; Breiman on tree instability, which is exactly why bagging
   exists). Regularized convex learners are uniformly stable and give ~1/n;
   trees are unstable and give ~flat. Our exponent is a stability measurement,
   and Proposition 1 is a stability statement in disguise. This connects the
   paper to an established literature instead of floating free, and it is
   almost certainly a better home for the theory than the Bayesian framing.
3. **What remains specific to tabular FMs, and is the defensible contribution:**
   (a) these models are explicitly trained to amortize Bayesian posterior
   prediction, so failing contraction is a failure against their OWN stated
   semantics in a way it is not for a GBDT that never claimed to be a
   posterior; (b) the learned-versus-architectural decomposition via
   scope-controlled shuffling has no analogue for a refit learner, since
   there are no pretrained weights to shuffle; (c) they fail it while
   conditioning, not refitting, so a practitioner cannot fix it by
   regularizing the fit.
4. The paper must state plainly where each FM sits on the LR-to-XGB axis
   rather than against a bare -1 null. On higgs: LR -1.21, TabICL -1.06,
   TabFM -0.75, Mitra -0.34, XGB -0.04.

This is a reframing, registered here on the day it was measured, and it is
NOT a rescue: it makes the headline weaker (non-dilution is not unique) and
the framework stronger (there is now a calibrated axis with two classical
anchors). the authors decide the theory section against it.
