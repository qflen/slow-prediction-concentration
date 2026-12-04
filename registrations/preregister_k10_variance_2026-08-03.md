# Pre-registration: K10, measure the quantity Nagler's Theorem 6.2 actually bounds

Date 2026-08-03 about 11:50. Status: registered before any K10 cell runs.

## 1. Why

Nagler (arXiv:2305.11097) Theorem 6.2, verified verbatim from the PDF:

> For X = {x : ||x|| <= K} and ||W_q||, ||W_v||, ||W_r,1||, ||W_r,2||,
> ||W_o|| < infinity, it holds
> q_theta(y|x,D_n) - E[q_theta(y|x,D_n)] <~ n^(-1/2), with high probability.
> The variance vanishes **irrespective of the parameter theta**. This is
> because the attention mechanism necessarily gives diminishing weight to
> individual samples.

Our influence measurements bear on this only INDIRECTLY, through his Theorem
5.2 (sensitivity `alpha` gives variance `<~ n^(1/2-alpha)`), which is an UPPER
bound and therefore cannot contradict a variance bound proved another way. A
theory review proposed claiming we falsify Thm 6.2; that is an
overclaim on the evidence we have, and this experiment is what would make it a
claim rather than an inference.

K10 measures the theorem's own quantity directly: the spread of the predictive
probability across independently drawn support sets of size `n`.

## 2. Design

For each `n`, draw `R = 24` INDEPENDENT support sets of size `n` from the
training pool, predict on a FIXED set of 50 queries, and record per-query
`Var_r[ q(y|x, D_n^(r)) ]` on the PROBABILITY scale (`q = p(y=1|x)`), which is
what Nagler bounds; the logit margin is recorded alongside for continuity with
our other arms.

Statistic: `V(n) = mean over queries of SD_r[q]`. Fit `d log V / d log n`.
Theorem 6.2 predicts a slope of `-1/2` or steeper, for ANY theta.

Arms, higgs, `n` in {64, 128, 256, 512, 1024}:

| arm | why |
| --- | --- |
| Mitra trained | the model with `alpha = 0.29`, below the 1/2 threshold |
| Mitra shuffled trunk | same architecture, untrained: theorem says same rate |
| TabICLv2 trained | contracting model, positive control |

No leave-one-out loop, so this is far cheaper than an influence arm: `R` fits
per `n` rather than `k+1` per seed-cell.

## 3. Predictions, registered now

1. **Mitra shuffled**: slope at or steeper than `-0.5`, satisfying Thm 6.2.
   Prior 85 percent. This is the theorem's easy case and a check that our
   estimator can see the predicted rate at all.
2. **TabICLv2 trained**: slope at or steeper than `-0.5`. Prior 75 percent.
3. **Mitra trained**: **slope shallower than `-0.5`**, i.e. variance decaying
   more slowly than the theorem permits. Prior 55 percent. This is the
   registered falsification condition.
4. If prediction 3 holds AND predictions 1-2 hold, we have a direct
   counterexample to Theorem 6.2's "irrespective of theta" clause, on a
   shipped checkpoint, with the same architecture on both sides. That becomes
   the paper's headline and the theory section writes itself.
5. If prediction 3 fails (Mitra's variance decays at `-0.5` or steeper), the
   theorem stands, we make NO falsification claim, and we report our
   sensitivity result as "alpha below the consistency threshold, though the
   variance bound is met by another route", which is a weaker but honest
   statement. Registered now so it cannot be improvised later.

## 4. Threats and how they are handled

- **Weight-norm premise.** Thm 6.2 assumes bounded weight norms. A shuffled
  checkpoint preserves every tensor's exact multiset of values, so its norms
  are IDENTICAL to the trained model's. The premise therefore holds equally
  for both arms, which is precisely what makes the paired contrast valid and
  is worth stating in the paper.
- **Probability scale.** Measured on `q`, not the logit, matching the theorem.
- **Estimator noise.** `R = 24` gives an SD estimate with about 15 percent
  relative error; the fitted slope is over 5 `n` values, and we report the
  bootstrap CI over queries.
- **`n` range.** Stops at 1024: `n = 2048` on Mitra costs 166 s/call and would
  add ~1.1 h for one point, and the CPU is committed to k9 until it finishes.

## 5. Cost

Mitra: `24 x (1.3 + 3 + 6 + 13 + 26) s` ~ 20 min per arm, two arms ~40 min.
TabICLv2 on MPS: minutes. Total under an hour, queued behind k9 on CPU.

---

## K10 partial, 2026-08-03 about 13:50: TabICLv2 trained. Prediction 2 MISSED, and a caution.

TabICLv2 trained, higgs, 24 independent supports per n, n = 64..1024,
probability scale (`scripts/exp/k10_tabicl_trained.json`):

`d log SD(q) / d log n = -0.276` (median-based: -0.258).

Registered prediction 2 was "at or steeper than -0.5", prior 75 percent.
**MISS.** The support-induced spread of TabICLv2's predictions decays at
roughly `n^-0.28` over our range, well short of the `n^-1/2` that Theorem 6.2
establishes.

**CAUTION, written before the remaining arms land, because this is the same
trap already fallen into once with Proposition 1.** Theorem 6.2 states
`q - E[q] <~ n^(-1/2)` with an UNSPECIFIED CONSTANT and asymptotically. A
slope measured over a bounded window does NOT falsify a level bound with a
free constant: at n=1024 our SD is 0.098 against `n^(-1/2) = 0.031`, which
merely requires `C >= 3.1`, and since `q` is a probability in [0,1] the bound
holds trivially for `C = 1` at every n we measure. Either the curve steepens
beyond our range, or the theorem's premises fail; **we cannot distinguish
these within n <= 1024 and we will not claim a falsification.**

What we can say descriptively, and will: over the range accessible on this
hardware, the spread decays at about half the rate the asymptotic theory
indicates. Whether that is pre-asymptotic behaviour is an open question we
state as open.

The INFORMATIVE comparison remains the paired one, which does not depend on
the constant: trained versus its own randomized copy, and Mitra versus
TabICLv2. Those are running. Note also that the same label-blindness caveat
from `control_validity_2026-08-03.md` applies to any randomized arm here, so
the trained-vs-randomized variance contrast inherits that limitation and will
be reported with it.

### TabICLv2 randomized arm: -0.336 (median -0.347)

Trained -0.276, randomized -0.336. Both short of -1/2, and only 0.06 apart.

A nuance worth stating precisely, because it cuts both ways for the theorem.
Thm 6.2's distinctive claim is that the rate holds **irrespective of theta**.
On TabICLv2 that invariance part is CONSISTENT with our data: changing theta
drastically (a full within-tensor permutation) moves the variance slope by
only 0.06. What is short is the RATE itself, roughly -0.3 rather than -0.5,
for both parameter settings. So our TabICL data supports the theorem's
invariance claim while sitting below its rate over the measured range, and per
the caution above the rate discrepancy is not a falsification because the
constant is free.

This makes the Mitra arms the informative ones: Mitra is the model whose
SENSITIVITY exponent (0.29) sits far from TabICLv2's (0.95). If its variance
slope also lands near -0.3, then variance decay is roughly common across
models while sensitivity is not, and the two quantities are decoupled in
practice, which is itself worth reporting. If instead Mitra's variance slope
is markedly shallower, the two track each other.
