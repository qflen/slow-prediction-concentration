# Pre-registration: priority 3, vendor-default ensemble confirmation on higgs

Date 2026-08-18. Status: registered before any cell runs. Author: the authors, executing priority 3 of the schedule. Target: the critique's q5
("does the vendor-default 8-member ensemble reproduce the
single-estimator result on higgs, as it does on magic at 0.385? As
printed, the headline higgs row has no as-shipped-configuration
confirmation") and the critique item 1 (the "shipped default configuration"
vocabulary; the vendor-default arm exists for magic only). The critique is closed (2026-08-16); integrating this arm reopens it.

Execution rules, binding: registration before run; runner
UNCHANGED (influence_decay_tabpfn.py, already committed; the R2 magic
arm's queue is the template); scorer committed before any cell; serial
queue (this arm runs strictly after the priority-2 queue; MPS owned by
one arm at a time); same-day scoring after registered counts complete;
no mid-run scoring; a runs/ manifest; deviations to the deviations log same
day; all units enter the ledger; no multiplicity correction.

## Protocol (the R2 magic row transposed to higgs; fixed now)

influence_decay_tabpfn.py --dataset higgs --ns 64 128 256 512 --k 32
--seeds 0 1 2 3 4 5 --n-query 50 --position-clean --n-estimators 8
--device mps; ckpt tabpfn-v2.5-classifier-v2.5_default.ckpt,
random_state=0 (seeded ensemble), inference_precision float32,
ignore_pretraining_limits=True. Scheme B (position-clean deletion) is
the registered scheme for TabPFN on higgs (C1 fails there: order
sensitivity up to 6.8e-2), exactly the single-estimator k8-tabpfn25-B /
k13-tabpfn-higgs configuration except n_estimators. Both scales
(margin and probability) are stored by the runner (K13 fields).
Determinism pre-gate (halt, not a prediction), before any cell: two
identical fit+predict calls of the 8-member seeded ensemble at n = 256
on higgs (rng 0 support, first 50 test rows) must agree at max|dp| <
1e-6 (the R2 pre-gate verbatim; magic measured 0.00e+00). On failure
the arm halts and is re-registered with the noise floor measured
first.

Comparators (single-estimator, same seeds/supports/scheme/device,
already on disk; k13-tabpfn-higgs's 64-512 cells are bit-identical to
k8-tabpfn25-B): alpha(Q_pair_max) 0.381 (0.112), alpha(Q_pair) 0.374
(0.123) on the margin scale; alpha(Q_pair_max_p) 0.409 (0.084),
alpha(Q_pair_p) 0.406 (0.100) on the probability scale (per-seed OLS
over 64-512, six seeds; recomputed 2026-08-18 from
runs/2026-08-04T1329_k13-tabpfn-higgs/metrics.json). Pooled SE =
sqrt(SE_ens^2 + SE_single^2).

Cost (priced from the R2 magic log: 24 cells at 51-96 s each, ~26 min
total on mps; higgs calls run ~1.3-2.3x magic's at matched n): ~35-60
min. Gate: none needed (a single arm; if wall-clock exceeds 3 h the
n = 512 cells are dropped and the fit reported over 64-256, disclosed).

## Statistics (fixed now)

Per-seed OLS of log stat on log n over 64-512 (six seeds; mean and SE),
the production convention, for Q_pair_max, Q_pair, Q_mean, Q_max on
both scales; t = (alpha - 1/2)/SE from unrounded fits; the paired
comparison to the single-estimator value: delta = alpha_ens -
alpha_single with pooled SE. Scorer: scripts/exp/ens_score.py, committed
before any cell.

## Predictions (honest priors, decided now; 6 units)

- N1: alpha(Q_pair_max), margin, ensemble higgs within 2 pooled SE of
  0.381. Prior 75. (Weak test: pooled SE ~0.15 given the single-
  estimator SE 0.112; stated as such.)
- N2: alpha(Q_pair), margin, within 2 pooled SE of 0.374. Prior 75.
- N3: alpha(Q_pair_max_p), probability, within 2 pooled SE of 0.409.
  Prior 75.
- N4: alpha(Q_pair_p), probability, within 2 pooled SE of 0.406. Prior
  75.
- N5: ensemble higgs alpha(Q_pair_max), margin, below 1/2 at the point
  estimate. Prior 70 (magic ensemble 0.385 vs single 0.301: the
  ensemble sat 0.08 higher on magic; higgs single 0.381 + 0.08 = 0.46
  would still be below).
- N6: ensemble higgs alpha(Q_pair_max), margin, NOT classified above
  1/2 at 3 SE. Prior 90.
- Determinism pre-gate: recorded (halt semantics), not a unit.

## Outcome mapping, binding wording (decided now)

Agreement (N1-N4 all HIT): the "no as-shipped-configuration
confirmation on higgs" question RETIRES by measurement. App G's
registration paragraph gains the higgs twin sentence ("on higgs the
vendor-default seeded 8-member ensemble gives alpha(Q_pair_max) X +/-
Y, within Z pooled SE of the single-estimator 0.381 (both scales agree
within [..] SE), exactly repeat-deterministic; gate record in the launch
log \runref{ens-tabpfn-default-higgs}"); the two hazards-passage sites
that point to "the vendor-default-ensemble magic reproduction" point to
both datasets; Table 1's caption note ("single-estimator configuration")
adds "reproduced under the vendor-default ensemble on both datasets";
the scope card gains the arm; the higgs row of the shipped-default
lineage claim carries the same confirmation the magic row already
does. N5/N6 report as measured either way (the higgs point estimate is
UNCLASSIFIED at 3 SE in the single-estimator configuration and the
ensemble is expected to be likewise; a below-at-3-SE classification
would be a NEW higgs classification, worded exactly as magic's is;
an above-at-3-SE classification would be reported as the ensemble
restoring dilution on higgs, a configuration finding, and every higgs
lineage sentence would carry the single-estimator qualifier
explicitly).

Disagreement (any of N1-N4 MISS): reported as a configuration finding,
not set aside: "under the vendor-default ensemble the higgs
[statistic] exponent moves from 0.38 to X (Z pooled SE), a
configuration dependence not seen on magic (0.30 -> 0.385)"; the
hazards passages keep "single-estimator measurement configuration"
and ADD the sentence that on higgs the ensemble differs by the measured
amount and in which direction; Table 1's caption names the higgs
ensemble value; no lineage-wide sentence generalizes across
configurations on higgs. If the disagreement is on the sampled-max
statistics only (N1/N3 MISS, N2/N4 HIT), the mean-type agreement is
stated with the max-type discrepancy (sampled-max marks as always).

## Deviation policy

Deviations logged in the deviations log and disclosed at scoring; no scoring
before registered cell counts complete; the queue script
scripts/exp/run_c6_p3.sh echoes this file's sha256 at launch.

## RESULTS, scored 2026-08-18 same-day (registered counts met: 24 cells,
## 6 seeds x 4 n, scheme B, n_estimators = 8; pre-gate exact 0.00e+00
## PASS; wall 1127 s; scorer ens_score.py at commit c7e71e7, unchanged)

Per-seed OLS over 64-512 (mean, SE); single-estimator comparator in
parentheses; delta in pooled SE:
- margin: Q_pair_max 0.553 (0.113) [single 0.381 (0.112); +0.17 =
  +1.1 SE], Q_pair 0.566 (0.098) [0.374; +1.2 SE], Q_mean 0.346 (0.158)
  [0.305; +0.2 SE], Q_max 0.476 (0.132) [0.343; +0.8 SE];
- probability: Q_pair_max_p 0.574 (0.082) [0.409; +1.4 SE], Q_pair_p
  0.595 (0.076) [0.406; +1.5 SE], Q_mean_p 0.377 (0.138) [0.336; +0.2
  SE], Q_max_p 0.491 (0.102) [0.367; +0.9 SE].
- t from 1/2 (ensemble): Q_pair_max +0.47, Q_pair +0.68, Q_pair_max_p
  +0.90, Q_pair_p +1.25: every ensemble higgs exponent UNCLASSIFIED,
  as the single-estimator ones are (-1.1 to -1.0).

| unit | registered | measured | outcome |
| --- | --- | --- | --- |
| N1 | Q_pair_max within 2 pooled SE of 0.381 | 0.553, +1.1 SE | HIT |
| N2 | Q_pair within 2 pooled SE of 0.374 | 0.566, +1.2 SE | HIT |
| N3 | Q_pair_max_p within 2 pooled SE of 0.409 | 0.574, +1.4 SE | HIT |
| N4 | Q_pair_p within 2 pooled SE of 0.406 | 0.595, +1.5 SE | HIT |
| N5 | ensemble alpha(Q_pair_max) < 0.5 at the point estimate | 0.553 | MISS |
| N6 | not above 1/2 at 3 SE | t = +0.47 | HIT |

Ledger: 5 HIT + 1 MISS (6 units).

OUTCOME-MAPPING EXECUTION: the AGREEMENT branch fires (N1-N4 HIT):
the question retires by measurement, worded with the N5 miss in place:
"on higgs the vendor-default seeded ensemble gives alpha(Q_pair_max)
0.55 +/- 0.11, within 1.1 pooled SE of the single-estimator 0.38 (all
four pair statistics within 1.5 SE), and, like the single-estimator
value, unclassified at 3 SE (t = +0.5; the point estimate sits above
1/2 where the single-estimator sits below; the ensemble moves every
higgs pair exponent up by about 0.17, magic's moved by 0.08); the
higgs row is unclassified in both configurations". Both hazards-
passage pointers and Table 1's caption cite both datasets with that
scope; App G gains the sentence; the scope card gains the arm.
