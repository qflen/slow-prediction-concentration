# Pre-registration: K6b, localize TabFM's learned non-contraction, and replicate K6 on magic

Date 2026-08-02 about 20:50. Status: registered before any K6b cell runs, after the
K6 higgs partial (-1.051 (0.023), all six n represented, 2 cells outstanding)
but before K6 is scored final.

## 1. What K6 establishes and what it leaves open

K6 (full shuffle, 909 tensors) contracts at the posterior rate; trunk-shuffle
(511 tensors) does not (-0.825). By elimination, the learned non-contraction
lives in the complement: col_embedder + col_embedder_2 (264 tensors, 13.2M,
the induced-point cross-row stages), row_interactor(_2) (128 tensors, 6.3M,
within-row only), cell_embedder (5 tensors, 36K), cls_tokens (1 tensor). The
induced-point stages are the only cross-row processing in that complement and
therefore the only mechanistically plausible carrier, but "plausible" is not
"measured".

## 2. Arms

| # | arm | shuffle scope | question |
| --- | --- | --- | --- |
| 1 | column-localized | icl_predictor.* PLUS col_embedder.* PLUS col_embedder_2.* (trained row_interactors and cell_embedder retained) | if this contracts, the carrier is the column stages specifically |
| 2 | magic full-shuffle | all 909 tensors, magic | replicates K6 off higgs |

Higgs (arm 1) and magic (arm 2), n in {64,...,2048}, k=32, 50 queries, 6
seeds, single-view fp32 MPS, disagreement-gated as in K6.

## 3. Predictions, registered now

1. Arm 1 contracts: alpha(Q_mean) in [-1.1, -0.9], within 0.1 of the K6 full
   shuffle. Prior ~75 percent (the row interactors have no cross-row path, so
   the only way arm 1 stays shallow is a non-obvious interaction between
   trained cell embeddings and the random trunk).
2. Arm 2 lands in [-1.1, -0.9] on magic (replication of K6).
3. If arm 1 stays shallow (above -0.9), the carrier includes the within-row
   stack, which would be genuinely surprising and is reported as such with no
   further same-day hypothesis chasing; localization then needs a finer
   series, registered separately if pursued.

## 4. Cost

Two arms x ~1.5 h MPS, sequential, tonight. No CPU contention with K3d-rev.

---

## K6b arm 1 RESULT, 2026-08-02 about 22:10: localized to the column stages. Prediction 1 HIT.

Trunk+columns shuffle (775 tensors; row_interactors and cell_embedder kept
TRAINED), higgs (runs/2026-08-02T22xx_k6b-higgs-colshuf):
alpha(Q_mean) = -1.075 (0.029) all-n, -1.051 (0.048) n>=256. Q_max -1.076.
Registered prediction 1 ([-1.1,-0.9], within 0.1 of the K6 full shuffle) HIT.

Ladder on higgs, scope only varying:
trained -0.745 -> trunk-shuffled -0.825 -> trunk+columns -1.075 ~= full -1.064.
The 13.2M-parameter induced-point column stages carry TabFM's learned escape;
nothing detectable in the remaining trained stack (within-row interactors,
cell embedder). Second consecutive registered prediction to land.
Arm 2 (magic full-shuffle replication) running.

## Addendum, 2026-08-02 about 23:50: arm 3, magic column-localization replication

Registered before the arm runs. Arm 2 replicated only the full-shuffle
ENDPOINT on magic; the paper's localization claim (carrier = induced-point
column stages) rests on higgs alone. Arm 3 = trunk+columns shuffle on magic,
identical protocol, idle MPS tonight. Registered prediction: alpha(Q_mean) in
[-1.1, -0.9], matching arm 2's full shuffle (-1.036 (0.019)) within 0.1. If it
stays above -0.9 the localization is dataset-dependent and the claim is scoped
to higgs.

## Arm 3 RESULTS, scored 2026-08-15 (LATE; disclosed)

The arm completed 2026-08-03 01:31 (36 cells, n 64-2048, 6 seeds,
scripts/exp/k6b_magic_colshuf.json, disagreement-gated, runner log
k6b_arm3.log) but was never scored, never manifested, and never
entered the ledger: the 2026-08-04 draft briefly printed its value,
a review fix then removed the rung on a mistaken
no-such-cell premise, and the omission survived until the blind audit (2026-08-15) surfaced the artifact. Scored today against
the registered criterion verbatim, 12 days late; the late scoring is
logged in the deviations log and the unit joins the ledger at both
manuscript sites (145/48 -> 146/49).

MEASURED: alpha(Q_mean) = -1.1447 +/- 0.0287 (all n, per-seed OLS,
independently recomputed by the audit to the same digits).
REGISTERED PREDICTION: alpha(Q_mean) in [-1.1, -0.9], matching arm
2's full shuffle (-1.036 (0.019)) within 0.1. OUTCOME: MISS, on the
STEEP side (band edge exceeded by 0.045; full-shuffle match missed by
0.009; 3.2 pooled SE beyond the full shuffle, corrected same day from
a printed-value 3.1 by the artifact check's unrounded recompute,
3.16). The registration's
stated contingency addressed only the shallow side ("if it stays
above -0.9 the localization is dataset-dependent"); the steep-side
miss reads: trunk-plus-columns contracts AT LEAST as much as the full
shuffle on both datasets (higgs -1.075 vs -1.064; magic -1.145 vs
-1.036), so the ladder ordering replicates on all four magic rungs
and the (withdrawn) localization reading is unharmed directionally;
what missed is the registered equality band. The rung is restored to
the draft's ladder passage with the miss and the late scoring
disclosed in place, and the directory is manifested as
runs/2026-08-03T0131_k6b-magic-colshuf.
