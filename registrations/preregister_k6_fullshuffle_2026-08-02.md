# Pre-registration: K6, does TabFM's non-contraction survive a FULL shuffle?

Date 2026-08-02 about 19:40. Status: registered before any K6 cell runs.

## 1. The flaw this experiment closes

Every "shuffled trunk" TabFM arm shuffled `icl_predictor.*` only (tf_icl 24
blocks + decoder + y_encoder + ln, 511 tensors, 1.62B params) and kept TRAINED:
`col_embedder`, `col_embedder_2`, `row_interactor(_2)`, `cell_embedder`,
`cls_tokens` (~19.5M params). The column stages are induced-point set
transformers in which 256 learned vectors attend over TRAIN ROWS ONLY and all
rows then read from them (model.py:234-249, :473-474): a cross-row
support-to-query channel that sits BEFORE the trunk, was never shuffled, and
was never ablated by the criticality instrument (which intercepted only
trunk-shaped SDPA calls).

The K4 conclusion currently in the draft, "TabFM's architecture does not
contract even with learned structure destroyed", therefore overreaches: not
all learned structure was destroyed. The construction was scope-consistent
with the TabICL and Mitra controls (each shuffled its ICL trunk and kept its
embedding stack), so the CROSS-MODEL comparison was fair; but TabICL's and
Mitra's shuffled arms contract to -1 while TabFM's does not, and TabFM is
also the only model whose retained stack contains a cross-row pooling channel.

## 2. Evidence pointing at the column stage, accumulated before this file

1. K5 L=3 (trained column stage + only 3 random trunk blocks): alpha(Q_mean)
   = -0.627 (0.058), the SHALLOWEST of the whole depth series. The fewer
   random blocks between the trained column stage and the readout, the less
   contraction. The series is non-monotone with a minimum at L=6
   (-0.859) and a plateau ~-0.82 at 12/18/24, consistent with random trunk
   depth attenuating a non-contracting signal injected upstream.
2. TabFM's trunk criticality is 0.21 (no load-bearing trunk layer), the
   natural reading being that support information reaches queries through the
   never-ablated column bypass.
3. TabICLv2 also retains a trained embedding stack in its control and DOES
   contract (-0.978), so "retained trained embeddings" alone does not produce
   the effect; TabFM's induced-point pooling is the differentiating feature.

## 3. Design

One new arm plus the existing comparison arm:

| arm | shuffle scope | status |
| --- | --- | --- |
| trunk-shuffle | icl_predictor.* only | measured: -0.825 (0.042) higgs |
| FULL shuffle | every float parameter in model.named_parameters() | K6, new |

Higgs, n in {64,...,2048}, k=32, 50 clean-correct queries, 6 seeds, single-view
fp32 MPS, identical protocol. Disagreement gate against the trunk-shuffled
model (not the trained one), since the question is whether the extra shuffling
changes anything.

## 4. Predictions, registered now

1. **Primary**: full-shuffle alpha(Q_mean) lands in [-1.1, -0.9]. The
   non-contraction requires trained weights outside the trunk; combined with
   trunk-shuffle at -0.825, this localizes it to the embedding/column stack,
   and the K4 "no learned component" conclusion is REVERSED into: TabFM's
   departure is learned, and it lives where trunk-shuffling cannot see it.
   Honest prior: ~60 percent.
2. Alternative: full-shuffle stays within 0.08 of trunk-shuffle (-0.825).
   Then the non-contraction is genuinely architectural, the K4 conclusion
   stands strengthened, and the L=3 anomaly needs another explanation
   (reported as unexplained).
3. Either way the K5 depth series is reinterpreted per the outcome and its
   registered depth-causality claim stays falsified (L=12 missed the sharp
   test by 0.15).

Decision rule: outcome 1 if the full-shuffle exponent is below -0.90 and at
least 2 pooled SE from the trunk-shuffle exponent; outcome 2 if within 0.08 of
trunk-shuffle; anything between is reported as intermediate with both
readings, no forced call.

Consequences for the draft, either way, registered as binding: the two-routes
table caption and the abstract sentence must state the shuffle SCOPE
explicitly ("ICL-trunk shuffled" not "untrained"), and the same scope caveat
is added for TabICL and Mitra with the note that their controls contract
anyway.

## 5. Cost

One arm, ~1.5 h on MPS (measured full-depth TabFM arm cost), queued behind
K5's last depth. Cheapest decisive design: no trained-column-only arm (its
trunk/column interface mismatch makes interpretation murky); the
trunk-vs-full pair plus the existing L=3 point already separates the
hypotheses.

---

## K6 RESULT, 2026-08-02 about 21:20: outcome 1, decisively. First registered prediction to land.

Full shuffle, higgs, 6 seeds (runs/2026-08-02T21xx_k6-higgs-fullshuf):
alpha(Q_mean) = -1.064 (0.013) all-n, -1.025 (0.035) n>=256; Q_max -1.053;
n_eff +0.997. Both fit windows at the posterior rate. Distance from
trunk-shuffle (-0.825 (0.042)): 0.239 at 5.4 pooled SE. The registered
decision rule (below -0.90 and 2+ SE from trunk-shuffle) fires with room.

**The K4 conclusion is reversed, per the rule registered before this run.**
TabFM's sub-posterior dilution is LEARNED. It is carried by trained weights
OUTSIDE the ICL trunk (19.5M params; the induced-point column stages are the
only cross-row members and K6b arm 1 tests them specifically). Trunk-scope
shuffling could not detect it, which is why K4 reported "no learned
component": the control was blind to where the component lives.

Consolidated picture, all on higgs, matched protocol:

| model | trained | trunk-shuffled | fully shuffled | reading |
| --- | --- | --- | --- | --- |
| TabICLv2 | -1.057 | -0.978 | (not needed: trained already contracts) | pretraining creates no escape |
| Mitra | -0.344 | -0.998 (near-full scope) | - | escape learned, in the transformer |
| TabFM | -0.745 | -0.825 | **-1.064** | escape learned, OUTSIDE the trunk |

Every fully-randomized architecture measured contracts at the posterior rate.
Architecture does not set the exponent anywhere; PRETRAINING does, and it can
deposit the escape in different subsystems. This also explains the K4
prediction failure at the root: we predicted from an architectural statistic,
and the effect is not architectural.

Scope caveats, binding: TabICLv2 never had a full shuffle (not needed for the
direction of inference used); Fourier-frequency BUFFERS are not parameters
and stay fixed in every shuffle; K6 is higgs-only until K6b arm 2 lands;
fine localization to the column stages awaits K6b arm 1.
