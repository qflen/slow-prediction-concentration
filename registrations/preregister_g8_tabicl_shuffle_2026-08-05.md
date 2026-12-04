# Pre-registration: G8, full-scope shuffled TabICLv2 variance arm

Date 2026-08-05. Status: registered before any G8 cell runs. Runs strictly
after the T9 ladder completes (serial-experiments rule); CPU only.

Basis: priority 3 of the schedule ("registered prediction:
attains-or-not; either way it scopes the theta-property sentence BEFORE the
restructure leads with it"). Sources: the report, arm 3 and section 7;
the framing draft risk 3; the draft Arm G8.

## 1. Why, and what the existing cells already say

The restructure's lead sentence rests on: no trained model attains the
guaranteed variance rate while a weight-randomized copy attains it (-0.55,
Mitra). On disk today (recomputed from run artifacts before this
registration): trained TabICLv2 higgs slope -0.276
(runs/2026-08-03T1353_k10-tabicl); TRUNK-scoped shuffled TabICLv2 -0.336
(runs/2026-08-03T1354_k10-tabicl-shuf). The trunk-scoped control permutes
only icl_predictor.tf_icl.blocks.* (240 tensors) and leaves the column/row
embedding transformers TRAINED. By the K6 scope lesson (a trunk-scoped
control can miss the carrier; TabFM), the trunk-shuffle's non-attainment
cannot scope the theta-property sentence: the trained embedders could carry
it. G8 closes that hole with a FULL-scope shuffle: every floating tensor
permuted within-tensor (391 tensors, embedders and decoder included),
matched tensor (Frobenius) norms preserved by construction.

Checkpoint built today (artifact construction, not a measurement):
scripts/exp/tabicl_v2_shuffled_full.ckpt, seed 0, sha256
f607f1c19d3fbf4484862b1da3d5bc5653489b4c70b42d0cdd1005a1edc24c68,
built by make_shuffled_checkpoints.py --model tabicl --scope full.

Reading discipline (the report, section 8, binding): the shuffled control
admits exactly two readings, the class-membership witness and the spectral
description, always with the label-flip caveat. G8 is the witness reading:
does SOME parameter setting of this architecture attain the rate? No
learned-vs-architectural decomposition language under any outcome. ICL
functionality is NOT required for the witness reading; the label-flip
response of the full-scope model is reported as descriptive context.

## 2. Protocol

Instrument: variance_vs_n.py (K10 protocol verbatim: R independent
supports, rng 10_000+r, fixed first-50 test queries, per-query SD over
supports, V(n) = mean over queries) extended with the K10b/K10c per-n
order-noise floor (8 permutations of the rep-0 support, rng 77_000+j).
Confounding rule: a cell with V < 3F is excluded from the slope; fewer
than 3 surviving cells makes the arm inconclusive. fp32 wrapper defaults,
n_estimators=1, dataset higgs (the draft's TabICLv2 variance row), ns
{64,128,256,512,1024}, R=24 (matching the existing TabICLv2 arms it is
compared against), device cpu.

Arms:

| arm | weights | role |
| --- | --- | --- |
| G8-full | tabicl_v2_shuffled_full.ckpt | PRIMARY: attains-or-not |
| G8-trunk-cpu | tabicl_v2_shuffled_trunk.ckpt | consistency: CPU reproduction of the MPS -0.336 |
| G8-trained-cpu | pretrained | consistency: CPU reproduction of the MPS -0.276 |

Plus one descriptive label-flip line (control_validity.py --model tabicl
--model-path tabicl_v2_shuffled_full.ckpt --device cpu, n {64,256,512},
200 queries): reported, not gated (witness reading does not require a
functioning ICL).

Registered cell counts before scoring: 5 rows per variance arm; 6 rows
label-flip (3 n x trained/shuffled).

## 3. Predictions, registered now

- P1 (PRIMARY, attains-or-not): the full-scope shuffled TabICLv2 attains
  the guaranteed rate: OLS slope of log V(n) on log n over unconfounded
  cells <= -0.5. Prior 55 percent (shuffled Mitra attained -0.546; the
  trunk-shuffle's -0.336 shows family variation; genuinely uncertain,
  which is why the arm runs).
- P2 (consistency): G8-trunk-cpu slope within 0.06 of the MPS -0.336.
  Prior 75 percent. Failure beyond 0.10 halts scoring pending a device
  dependence diagnosis.
- P3 (consistency): G8-trained-cpu slope within 0.06 of the MPS -0.276.
  Prior 75 percent. Same halt rule.
- P4 (descriptive, no gate): full-scope label-flip response ratio
  trained/shuffled exceeds 10x (context-blindness expected at full
  shuffle, consistent with the draft's control-invalidity result).

## 4. Outcome mapping, decided in advance

1. P1 HIT: the theta-property sentence upgrades to two architectures with
   scope stated ("weight-randomized copies at matched tensor norms attain
   the rate for both architectures tested; for TabICLv2 the full-scope
   shuffle attains while the trunk-scoped one, embedders left trained,
   does not"), and the trunk-vs-full contrast becomes a controls-section
   sentence localizing the non-attainment to the trained embedders.
2. P1 MISS: the lead sentence scopes explicitly to Mitra BEFORE the
   restructure leads with it ("a matched-tensor-norm randomized copy of
   one architecture attains"); both TabICLv2 randomized settings reported
   non-attaining; no architecture-generality claim anywhere.
3. Inconclusive (floors confound 3+ cells): sentence stays Mitra-scoped;
   the confounding is reported.
4. In every branch the wording absorbs the spectral-audit fix: matched
   TENSOR (Frobenius) norms, spectrally random (never bare "matched
   norms").

## 5. Cost estimate

TabICL variance blocks ran 9-15 s per n on MPS; CPU expected within 10x.
3 arms x 5 blocks + label-flip: 20-40 min CPU total, launched only after
T9_LADDER_ALL_DONE appears in the ladder queue log.

## 6. Deviation policy

Deviations logged in the deviations log and disclosed at scoring; no scoring
before registered cell counts complete; same-day scoring and literature-notes update.

---

## RESULTS, scored 2026-08-05 (runs/ g8-full-higgs, g8-trunk-cpu-higgs,
## g8-trained-cpu-higgs, g8-labelflip-full; registered counts 5+5+5+6 met)

| arm | slope (unconfounded cells) | min V/F | P |
| --- | --- | --- | --- |
| G8-full | -0.502 (5 cells; sd_median slope -0.502; V(n) 0.0012 to 0.0003) | 2845 | P1: HIT, at the bar by 0.002 |
| G8-trunk-cpu | -0.336 (exact CPU reproduction of MPS -0.336) | 70894 | P2: HIT (delta 0.000) |
| G8-trained-cpu | -0.276 (exact CPU reproduction of MPS -0.276) | 114710 | P3: HIT (delta 0.000) |

Label-flip (descriptive, P4): trained response 1.07-1.46 vs full-shuffle
0.004-0.010; ratio 252x / 244x / 136x at n 64/256/512 (136.5 unrounded; an earlier line here printed 137x by round-up, corrected same day by the artifact check); full-shuffle
accuracy 0.49 (chance) at every n. As expected: the full-scope shuffle is
context-blind, so the attainment reads ONLY as the class-membership
witness (some parameter setting of this architecture attains the rate),
never as a learned-vs-architectural decomposition; the label-flip caveat
travels with the sentence everywhere.

Honesty notes: (1) the attainment margin is razor-thin (-0.502 vs -0.5);
the draft states the point value, never "comfortably attains"; the
Mitra-shuffled comparison value is -0.546. (2) The full-shuffle's spread
LEVELS are two orders below trained (0.001 vs 0.1-0.2): it is a
near-constant function whose small spread decays at the guaranteed rate;
stated alongside the witness reading. (3) Ledger: 3 HIT + 1 descriptive.

Outcome-mapping execution: row 1 fires. The theta-property sentence
upgrades to two architectures with scope stated: weight-randomized
copies at matched tensor (Frobenius) norms attain the guaranteed rate
for both architectures tested (Mitra -0.546; TabICLv2 full-scope
-0.502), while every trained model misses it; for TabICLv2 the
trunk-scoped shuffle (embedders left trained) does NOT attain (-0.336),
so within this architecture the non-attainment of the partial control
localizes to the trained embedding stack, and the K6 lesson (trunk-scoped
controls can miss the carrier) is confirmed in a second family. The
controls section gains the trunk-vs-full contrast sentence; wording
absorbs the matched-Frobenius/spectrally-random fix throughout.
