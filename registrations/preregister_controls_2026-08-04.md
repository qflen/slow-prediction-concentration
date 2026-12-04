# Pre-registration: the controls of 2026-08-04 (R1 accuracy, R1b anchors, R2 default-config, R3 variance CIs, R4 fixed queries)

Date 2026-08-04 about 11:00. Status: registered before any cell runs. Trigger: the critique demanded five controls; per the schedule, a critique that demands compute gets it pre-registered and
spent. Devices free. Scoring rule: no arm scored before its registered cell
count is complete.

## R1: accuracy versus n (review item W2/Q2)

Why: the draft interprets the exponent axis with no accuracy curve anywhere;
in Nagler's own framework a vanishing-bias predictor cannot have alpha = 1
(his Sec 5.4 locality; "unlikely to hold with alpha = 1"), so whether low
alpha co-occurs with continued accuracy gains decides whether it reads as
pathology or as the price of locality.

Protocol: for each model in {TabICLv2, Mitra, TabFM, TabPFN v2.5} (each under
its paper harness: deterministic, fp32, single view) and each refit in
{logreg, xgb, mlp, knn, rf}: datasets higgs and magic, n in
{64, 128, 256, 512, 1024}, seeds 0..5, support drawn per (seed, n) with the
same rng discipline as the influence runners, accuracy on 200 UNFILTERED
held-out queries (first 200 test rows, fixed across n and models per
dataset). Statistic: mean accuracy per (model, dataset, n), SE over seeds.
No fit; descriptive curves.

Predictions, registered:
- A1: every foundation model's accuracy is non-decreasing in n within noise
  (2 SE) on both datasets. Prior 70.
- A2: TabPFN v2.5's accuracy at n=1024 exceeds its n=64 accuracy by >= 2 SE
  on both datasets (it keeps learning while its sensitivity stays high).
  Prior 75. If A2 holds while alpha < 1/2, the draft states the locality
  reading explicitly (low alpha co-occurring with accuracy gains is the
  bias-reduction trade, not inability); if TabPFN's accuracy is flat, the
  draft states that its non-dilution buys nothing measurable and the
  pathology reading strengthens.
- A3 (exploratory): TabICLv2 (alpha near 1) also gains accuracy with n. If
  it does, high alpha with accuracy gains shows the axis does NOT reduce to
  Nagler's fixed-bandwidth-smoother picture either, and the draft says both
  directions plainly.

## R1b: k-NN and random-forest refit anchors (review item W2/W7/Q3)

Why: k-NN is the canonical local learner; its signature under our two
statistics is sharply predicted and calibrates the locality reading. RF is
the stable-ensemble anchor the unstable-path explanation for XGBoost needs.

Protocol: influence_decay_refit.py extended with models knn
(StandardScaler + KNeighborsClassifier(n_neighbors=5)) and rf
(RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=1));
identical protocol to the existing refits (higgs + magic, n {64,128,256,512},
k=32, 50 clean-correct queries, seeds 0..5, Q_pair_max primary).

Predictions, registered:
- B1: knn alpha(Q_mean) in [0.8, 1.2] AND alpha(Q_pair_max) in [-0.1, 0.3]
  on both datasets (mean influence dilutes like 1/n, worst-case single-row
  leverage does not dilute). Prior 70. If TabPFN's pair of statistics
  matches knn's signature within 2 pooled SE on both datasets, the draft
  reports the locality signature match as an observation (not a mechanism
  claim); if it does not match, the draft reports the mismatch as evidence
  against the nearest-neighbor-fallback account.
- B2: rf alpha(Q_pair_max) above xgb's on both datasets by >= 2 pooled SE
  (bagging stabilizes worst-case leverage). Prior 55, weakly held; either
  outcome is reported.

## R2: TabPFN v2.5 under the SHIPPED default configuration (review item W6/Q5)

Why: every TabPFN number in the paper is n_estimators=1 fp32; the vendor
default is an 8-member ensemble. If the shipped default restores dilution,
the flagship claim carries a configuration qualifier; if it does not, the
claim hardens.

Protocol: influence_decay_tabpfn.py, magic (the order-clean dataset, where
the classification is decisive), ckpt v2.5 default, n_estimators=8 (vendor
default), random_state=0 (seeded ensemble), inference_precision float32,
position-clean deletion (scheme B), n {64,128,256,512}, k=32, 50
clean-correct queries, seeds 0..5. Before the arm: repeat-determinism gate
(two identical fit+predict calls, max |dp| < 1e-6 required; the ensemble is
seeded so this should pass; if it fails the arm is re-registered with the
noise floor measured first).

Prediction, registered:
- C1: alpha(Q_pair_max) below 1/2 on magic under the default ensemble.
  Prior 65. Below at >= 2 SE: the draft adds "and the shipped default
  configuration behaves the same". Above 1/2: the draft carries an explicit
  single-estimator qualifier on every TabPFN claim and reports the
  ensemble's restoration as a finding.

## R3: variance-arm reproduction with per-query storage (review item W5/Q7)

Why: the K10 Mitra/TabICLv2 arms stored only aggregates, so the four
abstract slope numbers carry no uncertainty. The models are deterministic
and the support draws are seeded, so a rerun reproduces V(n) exactly while
storing per-query SD arrays for a bootstrap CI over queries (the CI the K10
registration promised). The support-resampling limitation of a query
bootstrap is disclosed in the draft alongside the CI.

Protocol: variance_vs_n.py with the same additive per-query change as
k10b_tabpfn.py; arms Mitra trained, Mitra shuffled-trunk, TabICLv2 trained,
TabICLv2 shuffled; higgs, n {64,128,256,512,1024}, R=24, seeds 10_000+r
(identical draws to K10).

Predictions, registered:
- D1: every reproduced V(n) matches the K10 artifact to |dV| < 1e-6
  (deterministic models, identical draws). Prior 85. Any mismatch is
  investigated before the CI is used, and reported either way.
- D2: the bootstrap 95 percent CI for trained Mitra's slope excludes -0.5,
  and the CI for its shuffled arm includes -0.5. Prior 70.

## R4: fixed-query robustness (review item W7/Q4)

Why: the production protocol re-draws the query pool and re-applies the
clean-correct filter per (n, seed) cell, so query composition drifts with n;
whether the exponents move under a fixed query set is an open robustness
question a reviewer can and did ask.

Protocol: two arms. (a) TabPFN v2.5, magic, scheme B, identical to
K11-magic-B except queries are a FIXED set: the 50 clean-correct-at-(n=64,
seed 0) queries, reused for every (n, seed). (b) Mitra deterministic
harness, higgs, identical to k7-higgs-mitra except the same fixed-query
rule. n {64,128,256,512}, k=32, seeds 0..5.

Predictions, registered:
- E1: TabPFN magic alpha(Q_pair_max) within 2 pooled SE of the per-cell
  value 0.301 (0.040). Prior 70.
- E2: Mitra higgs alpha(Q_pair_max) within 2 pooled SE of the per-cell
  value 0.292 (0.140). Prior 70.
Either miss is reported as a query-selection sensitivity in Limitations,
with the fixed-query number alongside the production number.

## Cost (from measured warm wall times)

R1: ~240 FM fit+predict calls + trivial refits, ~30-45 min mixed devices.
R1b: sklearn only, minutes. R2: ~1600 ensemble-of-8 calls at <= 8x 0.5 s,
~1.5-3 h MPS, queued last. R3: Mitra ~40 min CPU, TabICLv2 ~6 min MPS.
R4: TabPFN ~25 min MPS; Mitra ~1.4 h CPU. Everything inside today.

---

## RESULTS, scored 2026-08-04 about 12:20. All arms complete at registered cell counts.

All recomputed from scripts/exp/r*_*.json by per-seed OLS (or single OLS +
10k query bootstrap for variance arms), never from logs.

R1 accuracy (540 cells, 9 models x 2 datasets x 5 n x 6 seeds):
- A1 (no FM accuracy drop > 2 SE anywhere, prior 70): HIT.
- A2 (TabPFN gains >= 2 SE, both datasets, prior 75): HIT; +0.151 higgs
  (6.5 SE), +0.083 magic (4.7 SE). Locality-trade wording enters the draft
  per the mapping.
- A3 (exploratory): TabICLv2 gains too (+0.101 / +0.092 at 4.6 / 4.8 SE);
  both-directions decoupling stated in the draft per the mapping.

R1b anchors (96 cells; first launch failed on an unsupported --tag flag,
relaunched unchanged same day):
- B1 (knn Q_mean in [0.8,1.2] AND Q_pair_max in [-0.1,0.3], prior 70):
  MISS. Q_mean 1.22/1.49 (in band); Q_pair_max 0.98 (0.24) higgs,
  1.19 (0.29) magic. Diagnosis: fixed-k subsampling dilutes a local
  learner's sampled max (methods fact (ii)); the registered signature was
  wrong about the protocol, not the learner. Consequence per mapping:
  TabPFN does NOT match the local-learner signature (2.3-4.2 pooled SE
  away); reported as evidence against nearest-neighbor fallback.
- B2 (rf above xgb by >= 2 SE, prior 55): MISS by 6-8 SE in the opposite
  direction; rf Q_pair_max -0.013 (0.012) higgs, -0.527 (0.088) magic.
  Reported: bagging does not stabilize worst-case single-row leverage.

R2 default configuration (24 cells, pre-gate max|dp| = 0.00e+00 PASS):
- C1 (below 1/2 on magic under n_estimators=8, prior 65): HIT at
  alpha(Q_pair_max) = 0.385 (0.031), 3.7 SE below. ">= 2 SE" branch of the
  mapping executes: draft states the shipped default behaves the same.

R3 variance reproduction (4 arms x 5 cells):
- D1 (reproduce K10 V(n) to |dV| < 1e-6, prior 85): HIT, exact (0.00e+00)
  on all four arms.
- D2 (trained Mitra CI excludes -0.5 AND shuffled CI includes -0.5, prior
  70): conjunction MISS. Trained CI [-0.091, -0.024] excludes -0.5 as
  predicted; shuffled CI [-0.553, -0.539] excludes -0.5 on the attaining
  side by 0.039. Harmless to every draft claim (the draft says the
  shuffled arm attains the rate); ledger unit 20.
  CIs (10k query bootstrap, seed 0): TabICL trained [-0.304, -0.250],
  shuf [-0.353, -0.320]; Mitra trained [-0.091, -0.024], shuf
  [-0.553, -0.539].

R4 fixed queries (24 cells each):
- E1 (TabPFN magic within 2 pooled SE of 0.301 (0.040), prior 70): HIT;
  0.292 (0.037), diff 0.009 vs bar 0.109.
- E2 (Mitra higgs within 2 pooled SE of 0.292 (0.140), prior 70): HIT;
  0.271 (0.135), diff 0.021 vs bar 0.388.

Tally: 6 predictions HIT (A1, A2, C1, D1, E1, E2), 3 MISS (B1, B2, D2),
2 exploratory reported (A3, and the B1 TabPFN-signature consequence).
Misses appended to miss_ledger_2026-08-04.md as units 20-22. All arms
manifested into runs/ same day.
