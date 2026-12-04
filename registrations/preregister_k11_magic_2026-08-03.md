# Pre-registration: K11, magic replication of the four-model table

Date 2026-08-03 about 15:00. Status: registered before any K11 cell runs.

## 1. Why

The paper's main table (four foundation models plus three classical refits on
Nagler's statistic) is higgs-only. Everything else in the paper that was
tested off-higgs moved (Mitra's exponent by 0.4; spambase flagged), so a
single-dataset headline is the draft's weakest load-bearing point. K11 re-runs
the TRAINED arms only on magic with the pair statistics. Controls are not
re-run: they are withdrawn as inferential tools (control_validity_2026-08-03),
and spending compute on a withdrawn instrument fails the budget rule.

## 2. Protocol

magic (OpenML 1120), n in {64,128,256,512}, k=32, 50 clean-correct queries,
6 seeds, deterministic single-view fp32 harnesses, Q_pair/Q_pair_max primary.
Arms: TabICLv2 (MPS ~10 min), TabFM (MPS ~1.5 h), TabPFN v2.5 (MPS ~5.3 h),
Mitra (CPU ~1.4 h, after the K10 variance arms), logreg/xgb/mlp refits
(CPU minutes).

## 3. Predictions, registered now

alpha = -d log Q_pair_max / d log n, matched window:

1. TabICLv2 in [0.85, 1.15]. Prior 80 percent.
2. TabFM in [0.45, 0.75] (its exponent has been dataset-stable). Prior 70.
3. Mitra in [0.60, 0.90], i.e. ABOVE the 1/2 threshold on magic. Prior 65.
   Mitra's sub-threshold status is expected to be dataset-DEPENDENT (its magic
   Q_mean was 0.749); the paper already says no global ordering.
4. **TabPFN v2.5: the registered question. Below 1/2 on magic too: prior 50
   percent, genuinely uncertain.** If below on both datasets, the abstract
   claim "the reference implementation fails its own consistency criterion"
   is dataset-robust. If above, the claim carries a permanent
   dataset qualifier and the paper says the threshold status of every model
   except TabICLv2 is data-dependent.
5. Refits: logreg above 1.0; xgb and mlp below 0.35. Prior 80.

Whatever lands is reported; the table gains a magic column either way.

---

## K11 RESULT, 2026-08-04 about 05:40: all arms landed. Predictions scored.

alpha(Q_pair_max), magic, n 64-512, 6 seeds:

| model | magic | (higgs) | t vs 1/2 on magic |
| --- | --- | --- | --- |
| logreg | 0.983 (0.079) | 1.335 | above |
| TabICLv2 | 0.827 (0.037) | 0.952 | +9.0 |
| TabFM | 0.736 (0.057) | 0.610 | +4.2 |
| **TabPFN v2.5** | **0.301 (0.040)** | **0.381** | **-5.0** |
| Mitra | 0.703 (0.048) | 0.292 | +4.2 |
| xgb | 0.189 (0.029) | 0.193 | below |
| mlp | 0.561 (0.068) | 0.130 | above |

Scoring: pred 1 (TabICL [0.85,1.15]) MISS by 0.6 SE, marginal. Pred 2 (TabFM
[0.45,0.75]) HIT. Pred 3 (Mitra [0.60,0.90], above 1/2 on magic) HIT:
dataset-dependence confirmed. **Pred 4 (TabPFN below 1/2 on magic, prior 50)
HIT, and decisively: 5.0 SE below.** Pred 5 (logreg > 1.0) marginal MISS at
0.983; (xgb < 0.35) HIT; (mlp < 0.35) MISS at 0.561.

The headline consequence: the critique's blocker (sub-threshold status never
statistically supported) is now answered on the second dataset for TabPFN
specifically: the reference implementation of the model class sits 5 SE below
the sufficient-condition boundary on magic and 1.1 SE below on higgs, while
every other foundation model is above the boundary on magic at 4+ SE. Mitra's
sub-threshold appearance on higgs did not replicate; TabPFN's did. XGBoost's
cross-dataset stability (0.189/0.193) makes it a solid low anchor; the MLP is
itself dataset-dependent, which is consistent with optimization-path noise as
its mechanism.
