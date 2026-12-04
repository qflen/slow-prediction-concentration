# Pre-registration: dataset-strip COST PILOT (electricity, OpenML 151)

Date 2026-08-05. Status: registered before any pilot cell runs. Runs
after G8 completes (serial-experiments rule); CPU only.

Basis: priority 2 of the schedule. Purpose (precedent analysis):
the threshold sentence currently carries more than two datasets can
support; the highest-leverage upgrade is widening TabPFN v2.5's real-data
denominator with a per-dataset alpha strip against the 1/2 line. The
pilot prices the strip and is its first dataset.

## 1. Selection rule (mechanical, pre-registered for pilot AND strip)

Pool: OpenML-CC18 (suite 99) union tabular-benchmark classif-numeric
(suite 337), deduplicated by dataset id. Filters, applied in order, every
exclusion documented in registrations/strip_pool_2026-08-05.json
(71 exclusions, one line each):

1. binary target (2 classes);
2. not already used in the paper/repo and not a same-source twin of a
   used or lower-id pool dataset (excluded on this rule: Higgs 44129,
   MagicTelescope 44125, bank-marketing 1461/44126, adult 1590,
   spambase 44 (also excluded by the schedule by name), credit-g 31,
   diabetes 37, electricity 44120 as twin of 151, Bioresponse 45019 as
   twin of 4134);
3. rows after NA-drop >= 3000;
4. numeric-dominant: numeric feature fraction >= 0.8;
5. feature count <= 100 (cost cap).

Ordering: ascending OpenML dataset id. QUALIFIERS (17): 151 electricity,
1053 jm1, 1489 phoneme, 23517 numerai28.6, 40701 churn, 40983 wilt,
44089 credit (GMSC), 44121 covertype (binary), 44122 pol, 44123
house_16H, 44128 MiniBooNE, 44130 eye_movements, 45020
default-of-credit-card-clients, 45021 jannis, 45022 Diabetes130US,
45026 heloc, 45028 california.

PILOT = first qualifier: electricity (151). STRIP = first 12 qualifiers
(electricity counts as #1); qualifiers 13-17 are documented as capped
out by the pre-stated 12-dataset cap, not by inspection of results.

Known dataset properties disclosed in advance: electricity is a temporal
stream (rows autocorrelated; random train/test split mixes periods), and
numerai28.6 (strip #4) is a near-chance financial dataset; both stay in
by the rule; per-dataset reporting carries any oddity. Categorical
columns are float-cast by value or category code at load (scripts/exp/
_loaders.py _floatcast; the split shares one category mapping).

## 2. Pilot protocol (v2.5 only, CPU, fp32, n_estimators=1)

1. Order probe first (t9_order_probe.py protocol, no arm: 20 perms, 10
   queries, n {256, 1024}). SCHEME RULE (K12 C1 gate convention): scheme
   B (position-clean) if margin-scale order_std_max > 1e-4 at any probed
   n, else scheme A. The probe result is the dataset's floor row.
2. Influence cells: influence_decay_tabpfn.py, registered production
   window n {64,128,256,512}, seeds 0-5, k=32, n_query=50, both scales,
   scheme per rule 1.
3. Wall-clock measured per stage and total (the pilot's reason to exist).

Registered cell counts before scoring: probe 2 rows; influence 24 rows.

## 3. Statistics (per-dataset row, the strip's one protocol row)

Primary: alpha(Q_pair_max), margin scale, production window, per-seed
OLS, SE = std(ddof=1)/sqrt(6). Secondary, same cells: alpha(Q_pair_max_p),
alpha(Q_mean), alpha(Q_mean_p). Classification vs the 1/2 line by the
draft's 3-SE convention: below/above if |alpha - 1/2| >= 3 SE, else
point estimate (no classification). Per-dataset reporting; crossings are
results; no pooling before the strip's own registered aggregate.

## 4. Predictions, registered now

- P-pilot-1: electricity sits below-or-point-below the 1/2 line on
  alpha(Q_pair_max) (every real-data v2.5 cut measured so far is below).
  Prior 65 percent. A crossing is a RESULT, not a failure.
- P-pilot-2 (cost): pilot wall-clock <= 60 min. Prior 70 percent.

## 5. Strip decision rule (registered now, executed after the pilot)

- Pilot <= 60 min: STRIP RUNS on qualifiers 1-12 (11 further datasets),
  same protocol per dataset, order probe + floors first, one further
  registration (preregister_strip_2026-08-XX.md) filed BEFORE the strip
  launches with the per-dataset prediction and the aggregate claim shape
  (x of 12 below the line at 3 SE; crossings named).
- 60-90 min: strip descopes to qualifiers 1-8; same procedure.
- > 90 min: strip pauses; the authors decide (M5 budget line).

## 6. Deviation policy

Deviations logged in the deviations log, disclosed at scoring; no scoring
before registered counts; same-day scoring and literature-notes update.

---

## RESULTS, scored 2026-08-05 (runs/ pilot-electricity-probe and
## pilot-electricity-inf; registered counts 2 + 24 met)

| stage | wall-clock |
| --- | --- |
| order probe | 13 s |
| influence cells | 203 s |
| total | 216 s |

| quantity | value |
| --- | --- |
| order_std_max margin n=256 / n=1024 | 4.08e-03 / 1.06e-02 |
| scheme decided | B (gate: > 1e-4; auto-decided by the queue) |
| alpha(Q_pair_max) (SE) | +0.300 (0.061) |
| alpha(Q_pair_max_p) (SE) | +0.419 (0.047) |
| alpha(Q_mean) (SE) | +0.214 (0.064) |
| alpha(Q_mean_p) (SE) | +0.321 (0.043) |
| classification vs 1/2 (3-SE rule) | BELOW at 3.3 SE (primary); p-scale point estimate (+1.7 SE) |
| P-pilot-1 | HIT (below) |
| P-pilot-2 | HIT (216 s vs 60 min bar) |

Decision per section 5: pilot <= 60 min, so the STRIP RUNS on qualifiers
1-12 (11 further datasets). Estimated strip total: 1-2 h CPU (per-dataset
cost scales with feature count; electricity has 7 features, MiniBooNE 50).
Scope note carried from the T9 ladder (same day): pilot and strip cells
are SHIPPED-DEFAULT configuration measurements (fingerprint on); the
threshold sentence they widen is scoped accordingly. A defingerprinted
twin strip is a natural follow-up, not registered here.
