# Pre-registration: priority 4, accuracy under the defingerprinted flag (paired base-fit arm, twelve strip datasets)

Date 2026-08-18. Status: registered before any cell runs. Author: the authors, executing priority 4 of the schedule. Target: the critiques' q6 (does disabling the fingerprint feature cost accuracy? the
hazards passage claims a channel carrying up to 79 percent of per-row
influence without saying whether it buys anything). The critique is closed
(2026-08-16); integrating this arm reopens it.

## Offline recovery check (done first, as the schedule requires; no new
## compute)

The strip and twin influence cells (strip_*_inf.json, dstrip_*_inf.json)
store base_margins and base_p ONLY for the 50 clean-correct queries
selected per cell (run_cell: pool of 240 test rows drawn per seed,
predictions on the pool, ok = correctly classified, sel = ok[:50]); the
pool's correct count is not stored, and every cell has n_query = 50
(len(ok) >= 50 everywhere), so the pool accuracy is not recoverable
even as a bound. The R1 accuracy arm (accuracy_vs_n.py, 2026-08-04)
covers higgs and magic only, shipped configuration only. Offline closure
is therefore NOT possible; a small paired arm is registered instead.

## Protocol (fixed now)

Runner: scripts/exp/accuracy_vs_n.py with a NEW --t9-arm A option for
the tabpfn branch (the ONLY code change: the T9 ladder's constructor-
level arm A, inference_config FINGERPRINT_FEATURE=False, applied exactly
as k10b_tabpfn.py / influence_decay_tabpfn.py apply it, plus the k10b
gates: exact repeat determinism of the arm and a nonzero effect against
the unmodified configuration on the first 64 training rows and the
fixed queries; halt on failure). Everything else is the R1 protocol
verbatim: support si = default_rng(seed).choice(len(Xtr), n,
replace=False) (the SAME first draw as the strip/twin influence cells,
so supports are the strip's supports), single-class supports skipped
(paired: identical skips in both configurations), fit, predict the
FIRST 200 test rows (fixed, unfiltered), accuracy = mean(pred == y).
TabPFN v2.5 default ckpt, n_estimators=1, random_state=0, fp32,
ignore_pretraining_limits, device CPU (the strip's and twin's device).
Grid: the twelve strip datasets (electricity, jm1, phoneme, churn, wilt,
credit_gmsc, covertype_b, pol, eye_movements, house_16h, miniboone,
numerai), n in {64, 128, 256, 512} (the strip grid), seeds 0-5, two
configurations (shipped: no arm; defingerprinted: arm A) = 12 x 4 x 6 x
2 = 576 fit+predict calls, run as 24 runner invocations (dataset x
configuration), each manifested.

Cost: TabPFN v2.5 CPU fit+predict at n <= 512 on 200 queries: ~0.3-1.5
s per call (the twin's 288 rows x 65 calls ran in ~56 min, ~0.18 s per
call at 50 queries); projected 5-15 min total. Gate: none needed
beyond the k10b gates (a wall-clock above 2 h drops n = 512 for the
remaining datasets, disclosed).

## Statistics (fixed now)

Paired delta per (dataset, n, seed): d = acc_defp - acc_shipped
(positive = defingerprinted more accurate). Per dataset: mean d over
its cells with SE over cells (~24). Per n: mean over datasets of the
per-dataset per-n means, SE over datasets. POOLED (primary): the mean
of the twelve per-dataset means, SE over datasets (11 df), 95% CI by
t; also the all-cells mean with SE over cells (~288), descriptive.
Also reported: mean shipped accuracy per dataset per n (context for
the twin). Scorer: scripts/exp/defp_acc_score.py, committed before any
cell.

## Predictions (honest priors, decided now; 4 units)

- F1: pooled paired delta (dataset-level) >= -0.010 AND its 95% CI
  contains 0 ("no measured cost"). Prior 70. (The fingerprint feature
  is a duplicate-row disambiguator by design; nothing in the strip
  suggests it carries signal.)
- F2: no dataset with a paired drop worse than -0.020 at >= 3 SE
  (over its cells). Prior 75.
- F3: at n = 512 (the strip's largest cell), the dataset-level pooled
  delta >= -0.010. Prior 75.
- F4: both k10b gates pass on all twelve datasets (exact determinism;
  nonzero effect). Prior 90 (halt semantics; the twin passed both on
  all twelve).

## Outcome mapping, binding wording (decided now; either branch lands)

NO MEASURED COST (F1 AND F2 HIT): the hazards passage (Section 4.4)
gains the sharpened sentence, scoped: "a channel carrying up to 79
percent (window aggregate) of per-row influence on magic, at no
measured accuracy benefit on this twelve-dataset slate (paired
defingerprinted-minus-shipped accuracy X +/- Y over the strip's grid,
first 200 test rows; per-dataset range [lo, hi])"; the twin's summary
sentence (Section 4.5 / Appendix L) adds "at no measured accuracy
cost"; a new Appendix L table (per-dataset paired delta with SE, and
the shipped accuracy at n = 512) with runref tags for the 24 run
directories; the scope card and repro statement gain the arm; F3
reported in place. If the delta is significantly POSITIVE (CI above 0
and >= +0.010): the sentence instead reads "at a small measured
accuracy COST of the shipped default (X +/- Y)", a configuration
finding, and the same table carries it.

REAL COST (F1 or F2 MISS on the negative side): the supported-
configuration framing gains the trade-off disclosure at every twin
site: "disabling the flag costs Z pp on [named datasets] (paired, >= 3
SE) [and X pp pooled]; the supported configuration's above-boundary
majority comes with that measured accuracy trade-off", the hazards
passage states "at a measured accuracy cost of X on this slate", and
the twin's reading is TEMPERED ("the below-boundary majority is the
fingerprint channel's, and the channel buys X of accuracy here"); the
same table carries the numbers. F4 MISS: the failing dataset is
reported unmeasured with the gate value; the pooled statistics run over
the passing datasets with the denominator stated.

## Deviation policy

Deviations logged in the deviations log and disclosed at scoring; no scoring
before the registered 24 invocations complete; the queue script
scripts/exp/run_c6_p4.sh echoes this file's sha256 at launch.

## RESULTS, scored 2026-08-18 same-day (registered counts met: 24
## invocations, 12 datasets x {shipped, arm A}, 24 cells each = 576
## calls, zero skipped supports; every arm-A gate exact 0.00e+00 with a
## nonzero effect (0.03-0.45); ~2.5 min CPU total; scorer
## defp_acc_score.py at commit 005c88b, unchanged)

Per-dataset paired delta (defp - shipped; mean over 24 cells, SE):
electricity +0.0035 (0.0025), jm1 +0.0021 (0.0020), phoneme +0.0035
(0.0038), churn -0.0006 (0.0025), wilt -0.0002 (0.0006), credit_gmsc
+0.0040 (0.0032), covertype_b -0.0044 (0.0042), pol +0.0025 (0.0020),
eye_movements +0.0023 (0.0044), house_16h -0.0010 (0.0036), miniboone
-0.0029 (0.0025), numerai +0.0102 (0.0058); |t| <= 1.75 everywhere.
POOLED (dataset-level) +0.0016 +/- 0.0011, 95% CI [-0.0008, +0.0040];
per n: 64 -0.0029 (0.0026), 128 +0.0017 (0.0015), 256 +0.0044
(0.0030), 512 +0.0031 (0.0012). Shipped accuracy at n = 512: 0.50
(numerai) to 0.98 (pol).

| unit | registered | measured | outcome |
| --- | --- | --- | --- |
| F1 | pooled delta >= -0.010 and CI contains 0 | +0.0016 [-0.0008, +0.0040] | HIT |
| F2 | no dataset drop worse than -0.020 at >= 3 SE | worst -0.0044 (1.0 SE) | HIT |
| F3 | n = 512 pooled delta >= -0.010 | +0.0031 (0.0012) | HIT |
| F4 | gates on all twelve | 12/12 exact determinism, nonzero effect | HIT |

Ledger: 4 HIT (4 units).

OUTCOME-MAPPING EXECUTION: the NO-MEASURED-COST branch fires (the
"significantly positive" sub-branch does not: the CI reaches 0 and the
point sits below +0.010): the hazards passage gains the sharpened
sentence, the twin's summary gains "at no measured accuracy cost", the
App L table and the scope card gain the arm.
