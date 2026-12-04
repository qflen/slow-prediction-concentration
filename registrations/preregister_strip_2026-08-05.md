# Pre-registration: TabPFN v2.5 real-data alpha strip (12 datasets)

Date 2026-08-05. Status: PREDICTIONS REGISTERED NOW, before any strip
cell runs; the cost line and the go/no-go box are filled from the pilot
(preregister_strip_pilot_2026-08-05.md) when it scores; the strip
launches only after both are in and only if the pilot's decision rule
says go. Runner: the already-committed pilot toolchain (9654017 and
prior); no code changes between pilot and strip.

## 1. Slate (fixed by the mechanical rule; no result-dependent edits)

The first 12 qualifiers, ascending OpenML id (pool and every exclusion in
strip_pool_2026-08-05.json): electricity (151, the pilot, counts as #1),
jm1 (1053), phoneme (1489), numerai28.6 (23517), churn (40701), wilt
(40983), credit/GMSC (44089), covertype-binary (44121), pol (44122),
house_16H (44123), MiniBooNE (44128), eye_movements (44130).

Disclosed in advance: numerai28.6 is near-chance by construction (its row
stays in and is reported; a noisy exponent there is expected and does not
enter any aggregate silently); electricity is temporally autocorrelated;
covertype is a binarized multiclass source. The slate is the rule's
output, not a curation.

## 2. Protocol per dataset (identical to the pilot; one protocol row)

Order probe (20 perms, 10 queries, n {256, 1024}, margin scale) decides
scheme by the K12 C1 gate (max order std > 1e-4 -> scheme B); then the
production-window influence grid (n {64,128,256,512}, seeds 0-5, k=32,
n_query 50, both scales, CPU, fp32, n_estimators=1). Registered counts
per dataset: probe 2 rows, influence 24 rows. Per-dataset floors = the
probe stds, reported next to the exponent row.

## 3. Registered statistics and claim shape

Per dataset: alpha(Q_pair_max) margin scale (primary), alpha(Q_pair_max_p),
alpha(Q_mean), alpha(Q_mean_p); per-seed OLS, SE = std(ddof=1)/sqrt(6);
classification vs the 1/2 line by the draft's 3-SE convention.
Aggregate claim shape, fixed now: "y of 12 real datasets sit below the
1/2 line at 3 SE, z of 12 point-below; crossings: <named>". Every row
enters the paper's strip table; nothing is dropped; the aggregate never
absorbs a crossing silently.

## 4. Predictions, registered now

- P-strip-1: at least 9 of 12 point-below (alpha(Q_pair_max) < 1/2 point
  estimate). Prior 60 percent.
- P-strip-2: at least 4 of 12 clear the 3-SE below bar. Prior 55 percent.
- P-strip-3: zero datasets classify ABOVE the line at 3 SE. Prior 60
  percent.
- Misses are results; a genuine above-crossing would be the single most
  informative row in the table and is reported by name in the main text.

## 5. Outcome mapping, decided in advance

The draft's threshold sentence widens its denominator from 2 to 12 real
datasets: strip table in the appendix (per-dataset alpha, SE, scheme,
floor, classification), one summary sentence where the abstract/intro
states the real-data evidence, using the aggregate claim shape above
verbatim. Sub-bar rows stay labelled point estimates. If P-strip-3
misses, the crossing dataset is named wherever the summary appears, and
the spectrum discussion gains its row. TabPFN-only: no cross-model
claims from the strip (other models are out of its scope and the
existing two-dataset rows stand unchanged).

## 6. Cost and go/no-go (filled from the pilot, 2026-08-05)

- Pilot wall-clock: 216 s (probe 13 s + influence 203 s), scheme B.
- Decision under the pilot's registered rule (12 / descope to 8 / pause):
  FULL 12-DATASET STRIP (pilot far under the 60-minute bar).
- Estimated strip total at 11 further datasets: 1-2 h CPU (feature-count
  scaling; MiniBooNE 50 features is the heaviest).
- Scope addendum (from the same-day T9 ladder outcome, recorded before
  the strip launches): every strip cell is a SHIPPED-DEFAULT
  configuration measurement (fingerprint on). The aggregate claim shape
  in section 3 is scoped "shipped default configuration" wherever it
  enters the draft. Predictions P-strip-1/2/3 are unchanged.

## 7. Deviation policy

As always: deviations to the deviations log, disclosed at scoring; no scoring
before per-dataset registered counts; per-dataset same-day scoring notes;
literature-notes updated when the strip completes.

---

## RESULTS, scored 2026-08-05 (runs/ strip-*-probe, strip-*-inf, 22 dirs +
## the pilot pair; every dataset at registered counts 2 + 24; zero queue
## failures; scorer strip_score.py committed 7960f2b before scoring)

All 12 datasets decided scheme B by their own probes: the gate reads the
larger of the two probed sizes, and every dataset's maximum exceeds 1e-4
(range 6.4e-4 to 1.5e-1). Two datasets sit at float level at n=256 alone
(wilt 8.7e-6, covertype-b 3.0e-6) and fail only at n=1024; an earlier
wording of this paragraph quoted those n=256 values as if they were the
gate statistic, which was self-contradictory and is corrected here (the
scheme decisions themselves are unchanged: the runner always evaluated
the max over both probed n). v2.5's order sensitivity is universal across
the strip, consistent with the fingerprint-avalanche carrier measured in
the T9 ladder. Margin-scale
alpha(Q_pair_max), production window, shipped default configuration:

| dataset | scheme | floor n=256 | alpha(Q_pair_max) (SE) | p-scale (SE) | t vs 1/2 | class |
| --- | --- | --- | --- | --- | --- | --- |
| electricity | B | 4.1e-03 | +0.300 (0.061) | +0.419 (0.047) | +3.3 | BELOW |
| jm1 | B | 2.0e-02 | +0.530 (0.052) | +0.663 (0.055) | -0.6 | point |
| phoneme | B | 3.2e-02 | +0.185 (0.062) | +0.379 (0.043) | +5.1 | BELOW |
| numerai28.6 | B | 4.6e-02 | +0.530 (0.132) | +0.499 (0.128) | -0.2 | point |
| churn | B | 2.2e-02 | +0.247 (0.102) | +0.426 (0.045) | +2.5 | point |
| wilt | B | 8.7e-06 | +0.216 (0.035) | +0.645 (0.085) | +8.2 | BELOW |
| credit/GMSC | B | 8.6e-03 | +0.439 (0.111) | +0.424 (0.109) | +0.6 | point |
| covertype-b | B | 3.0e-06 | +0.501 (0.036) | +0.567 (0.025) | -0.0 | point |
| pol | B | 4.9e-02 | +0.367 (0.055) | +1.005 (0.119) | +2.4 | point |
| house_16H | B | 1.0e-02 | +0.374 (0.032) | +0.529 (0.062) | +3.9 | BELOW |
| MiniBooNE | B | 1.5e-01 | +0.379 (0.058) | +0.655 (0.058) | +2.1 | point |
| eye_movements | B | 7.3e-03 | +0.406 (0.111) | +0.392 (0.108) | +0.8 | point |

Aggregate (registered claim shape, verbatim): 4 of 12 real datasets sit
below the 1/2 line at 3 SE, 9 of 12 point-below; crossings: jm1 (0.530),
numerai28.6 (0.530), covertype-binary (0.501), all point estimates, none
classifying above at any bar. Q_mean columns and per-dataset floors in
strip_results.json.

Ledger: P-strip-1 (>=9/12 point-below): HIT (9). P-strip-2 (>=4/12 below
at 3 SE): HIT (4). P-strip-3 (0 above at 3 SE): HIT (0). 3 units, 3 HIT.

Outcome-mapping execution: the threshold sentence's real-data denominator
widens from 2 to 12 with the scope qualifier (shipped default
configuration, margin scale, production window); strip table into the
draft with per-dataset reporting; the three crossings named in the text
(multiplicity honesty: crossings are results); numerai's near-chance
character disclosed as registered (its wide SE reflects it); no
cross-model claims. Per-dataset wall-clocks 179-710 s; strip total
approximately 61 min against the 1-2 h estimate.
