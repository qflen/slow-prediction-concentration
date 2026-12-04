# Pre-registration: priority 1, extended-window spread (v2.5 to n = 8192; optional tier TabICLv2/Mitra to 4096)

Date 2026-08-11. Status: registered before any cell runs. Author: the authors, executing priority 1 of the schedule. Target: the critique's question 1 ("shipped window (n <= 1024) overclaims coverage
... will you extend spread arms to 4096-8192 for v2.5/TabICLv2 as you
did for v1?") and the critique's window objection. The critique is
CLOSED (2026-08-11); by the standing rule, integrating
anything from this arm reopens it.

Execution rules, binding: registration before run;
scorer committed before any cell; strictly serial queue in priority
order; same-day scoring only after registered cell counts complete; no
mid-run scoring; a runs/ manifest per arm; deviations to the deviations log
same day. All prediction units enter the cumulative registered ledger;
no multiplicity correction; denominators stated.

## Shipped-operating-range facts (documented now, from the installed packages)

- TabPFN v2.5 (tabpfn 8.2.0, ckpt tabpfn-v2.5-classifier-v2.5_default
  .ckpt): the v2.5 inference config declares MAX_NUMBER_OF_SAMPLES =
  10_000 ("the number of samples that the pretraining was intended
  for", inference_config.py); n = 8192 <= 10_000, so every extension
  cell is INSIDE the model's own declared intended range. (MAX_CPU_
  SAMPLES = 1000 concerns CPU-device inference only; these arms run
  MPS, the production device for the v2.5 spread arms.)
- TabICLv2 (tabicl-classifier-v2-20260212.ckpt): advertised and
  marketed for large-data ICL well past 10^4 rows; n = 4096 is inside
  its shipped range on any reading, and the critique's own question
  names TabICLv2 as a large-data model.
- Mitra (autogluon.tabular mitra, sklearn_interface defaults):
  max_samples_support = 8192 in the shipped default hyperparameters;
  n = 4096 <= 8192 is inside the shipped support range. The
  deterministic harness requires n_support <= max_samples_support and
  is unmodified.
- Dataset pools cover the grid: higgs train 40000 x 28, magic train
  15216 x 10; both >= 8192.
- Purpose, stated: this arm REMOVES the shipped-regime asterisk for
  the extended models (measured window -> shipped range); it adds no
  new asterisk. All cells remain inside each model's shipped operating
  range as documented above.

## Protocol

Runners UNCHANGED and already committed (no code edits for this
priority): scripts/exp/k10b_tabpfn.py (v2.5), scripts/exp/
variance_vs_n.py (TabICLv2, Mitra). K10 statistic verbatim (per-query
SD over independent support draws, seeds 10_000+r; per-n order floors
rng 77_000+j; V >= 3F confounding rule). Probabilities stored
(--store-probs) in every cell, ask-A convention. n_query 50.

Arms, full self-contained artifacts (the ask-1 amendment pattern:
every arm reruns its complete grid in one file so base cells and
extension cells share one artifact):

1. ext1-v25-higgs: k10b_tabpfn.py, ns {64, 128, 256, 512, 1024, 2048,
   4096, 8192}, device mps, order-reps 8, R per the pricing rule below.
2. ext1-v25-magic: same, dataset magic.
3. TIER (optional, CPU): ext1-tabicl-higgs: variance_vs_n.py --model
   tabicl --device cpu, ns {64 ... 4096}, R = 24, order-reps 8.
4. TIER (optional, CPU): ext1-mitra-higgs: variance_vs_n.py --model
   mitra (cpu, deterministic Mitra harness as always), ns {64 ...
   4096}, R = 24, order-reps 8.

PRICING RULE for the v2.5 arms, decided now, executed before launch:
scripts/exp/c5_price_probe.py (committed; RANDOM standard-normal blobs
only, no project data, the environment-probe convention of the asks
registration) times one fit+predict at n in {1024, 2048, 4096, 8192}
for 28 and 10 features on mps and projects arm costs. Decision rule:
R = 48 everywhere (matching production R for the v2.5 arms) if the
projected TOTAL for both v2.5 arms at R = 48 is <= 4.0 wall-clock
hours; otherwise R = 24 across the ENTIRE artifact (one R per file;
mixed-R files are forbidden because the support-CI scorer resamples
rep indices paired across cells), and the R = 24 choice plus the probe
numbers are disclosed wherever the arm is cited. If the probe cannot
complete n = 8192 on mps (OOM/failure), the grid descopes to n <= 4096
for both v2.5 arms, disclosed, and the extended window below reads
{1024, 2048, 4096}. The probe result is recorded in a pre-data
addendum to this file before any cell runs.

TIER GATE, decided now: the tier arms run AFTER the v2.5 arms in the
same serial slot. Projected costs from the production/ask-4 logs with
per-doubling extrapolation: tabicl-higgs ~5 min, mitra-higgs ~60-70
min. The tier runs unless the v2.5 arms' measured wall-clock has
already exceeded 5 h when they complete (then the tier is DESCOPED,
disclosed). Within the mitra tier arm: if its n = 2048 cell exceeds 40
min wall-clock, the n = 4096 cell is dropped (descope to n <= 2048,
disclosed; the K3d/N6 same-day-descope precedent).

## Windows and statistics (fixed now)

- EXTENDED WINDOW: n in {1024, 2048, 4096, 8192} (v2.5) / {1024, 2048,
  4096} (tier), matching the ask-1 amendment's window convention.
- Primary statistic per arm: OLS slope of log sd_mean on log n over
  the UNCONFOUNDED (V >= 3F) cells of the extended window.
- Support-resampled 95 percent CI for the same slope: paired-by-rep-
  index resampling exactly as spread_support_ci.py (B = 10_000,
  default_rng(0), 1e-9 consistency gate, degenerate-redraw rule),
  restricted to the extended-window unconfounded cells.
- Full-grid slope and CI over all unconfounded cells: reported as
  descriptive context (the shipped-regime 64-1024 slope remains the
  paper's primary in-regime number and is NOT re-registered here).
- REPRODUCTION GATE (halt, not a prediction): the base cells n <= 1024
  must reproduce the ask-4 artifacts' sd_mean per cell at relative
  difference <= 1e-3 (same seeds, same device; ask-4 measured 0.0
  exactly for the v2.5/mitra arms and 1.18e-6 for tabicl). On failure
  the affected arm HALTS pending diagnosis before any scoring.
- Scorer: scripts/exp/ext1_score.py, committed before any cell.

## Predictions (honest priors, decided now; 8 units)

- E1: ext1-v25-higgs extended-window slope > -0.5 (non-attainment
  PERSISTS into the extended range). Prior 75 percent. (v1-higgs at
  the same window: -0.419, non-attaining; v25-higgs late-window
  doubling slope 512->1024 is -0.107, flattening.)
- E2: ext1-v25-magic extended-window slope > -0.5. Prior 55 percent
  (genuinely uncertain: v1-magic ATTAINED beyond its cap at -0.640;
  v25-magic's late-window doubling slope -0.194 flattens, and its
  full-window support CI [-0.371, -0.305] sits well above the bar;
  either branch integrates per the mapping below).
- E3: ext1-v25-higgs extended-window support CI entirely above -0.5.
  Prior 70 percent.
- E4: ext1-v25-magic extended-window support CI entirely above -0.5.
  Prior 50 percent.
- E5: every extension cell (n >= 2048) of the v2.5 arms unconfounded
  (V >= 3F). Prior 80 percent.
- E6: both v2.5 reproduction gates pass at <= 1e-3 relative. Prior 85
  percent (halt semantics above; scored as a unit as in ask 4's P4.1).
- E7 (tier; scored only if the tier runs, else recorded NOT-RUN, no
  ledger entry): ext1-tabicl-higgs extended-window slope > -0.5. Prior
  80 percent.
- E8 (tier; same convention): ext1-mitra-higgs extended-window slope
  > -0.5. Prior 85 percent (Mitra-higgs is the flattest trained arm,
  -0.056 full-window).

## Outcome mapping, binding wording (decided now)

- E1/E2 BOTH HIT (persistence): the lead deepens. The draft's
  shipped-regime window sentence is EXTENDED for v2.5: "extending the
  grid to n = 8192 (inside the model's declared 10^4-sample intended
  range), the trained v2.5 checkpoint still does not attain on either
  dataset (slopes X/Y, support CIs [..]/[..])". The critique "measured
  window vs shipped window" objection is retired for v2.5 BY
  MEASUREMENT, not by rewording; tab:spread gains the extended rows;
  the limitations sentence scoping crossings-past-the-window cites
  v1-magic as the only known crossing.
- E2 MISS (v25-magic attains late): reported EXACTLY as v1-magic was:
  "v2.5-magic attains past the shipped-regime window (extended-window
  slope X <= -0.5) while remaining short of the rate inside n <= 1024
  (-0.34, support CI [-0.371, -0.305])"; window scopes stated at every
  citation; the in-regime lead claim is UNCHANGED (it is a
  shipped-regime claim); the abstract's coverage sentence gains the
  late-attainment qualifier for v2.5-magic. No generalization to
  higgs; no asymptotic claim either way.
- E1 MISS (v25-higgs attains late): same treatment, mutatis mutandis;
  additionally the "higgs does not attain even at n = 8192" v1
  sentence may not be generalized to v2.5 and is re-scoped to v1.
- E3/E4: the CI accompanies every printed extended slope; a CI
  containing -0.5 is worded "not resolved by support resampling" (the
  G8 convention); a CI entirely below -0.5 upgrades the corresponding
  MISS branch to "attains, resolved".
- E5 MISS: confounded cells are excluded from the fit per the standing
  V >= 3F rule and named; if fewer than 3 unconfounded extended cells
  remain, the extended fit is INCONCLUSIVE per registration and the
  window objection stays open (stated).
- E7/E8 (tier): HIT -> the critique's TabICLv2 question is answered
  with the same removal of the asterisk; MISS -> same late-attainment
  wording pattern as E2's. If the tier is descoped, the draft's answer
  to the TabICLv2 half of the question states the v2.5 result and
  discloses the descope.
- Either way: all new rows carry runref tags; ledger and scope card
  updated; the critique reopens for at least one further review.

## Cost estimate (pre-probe, from production logs)

v2.5 base cells (n <= 1024, R = 48): ~1.3 + 1.4 min (measured ask-4).
Extension cells at R = 48, if per-call scales ~2x per doubling from
0.54 s at n = 1024: n = 2048 ~1.0 min, 4096 ~2.0 min, 8192 ~8-16 min
per arm; projected total both v2.5 arms ~25-45 min. The probe replaces
this estimate with measurements before launch. Tier: ~5 + ~65 min.

## Deviation policy

Deviations logged in the deviations log and disclosed at scoring; no scoring
before registered cell counts complete; the queue script echoes this
file's sha256 at launch.

## RESULTS, scored 2026-08-11 same-day (registered counts met: v2.5
## 2 x 8 cells; tier tabicl 7 cells; tier mitra 6 cells under the
## registered mid-arm descope; scorer ext1_score.py, one post-data
## print-guard commit disclosed, statistics untouched)

| unit | registered | measured | outcome |
| --- | --- | --- | --- |
| E1 | v25-higgs ext-window slope > -0.5 | -0.123 ({1024..8192}) | HIT |
| E2 | v25-magic ext-window slope > -0.5 | -0.508 | MISS (attains at the point estimate) |
| E3 | v25-higgs ext CI above -0.5 | [-0.150, -0.099] | HIT |
| E4 | v25-magic ext CI above -0.5 | [-0.545, -0.470], P(attain) 0.658 | MISS (straddle; G8 wording applies) |
| E5 | every v2.5 extension cell unconfounded | 6/6 (min ratio 36.8, higgs n=4096; CORRECTED 2026-08-11 late correction: this row first printed "min V/F 10, higgs n=8192", conflating the arm-wide minimum 9.6, an n=128 base cell, with the extension minimum; outcome unaffected) | HIT |
| E6 | both v2.5 reproduction gates | rel 0.0 exactly, all base cells | HIT |
| E7 | tabicl-higgs ext slope > -0.5 | -0.125, CI [-0.184, -0.066] ({1024,2048,4096}) | HIT |
| E8 | mitra-higgs ext slope > -0.5 | UNEVALUABLE: registered 40-min gate dropped n=4096 (n=2048 cell 5962 s under shared-machine load); 2 extended cells < 3 | unevaluable (descope disclosed) |

Ledger: 5 HIT + 2 MISS + 1 unevaluable. Descriptives (no registered
prediction): v25-magic full-grid slope -0.384 CI [-0.400, -0.367];
v25-higgs full -0.126; mitra-higgs full-grid (64-2048) -0.120 CI
[-0.163, -0.065]; V(8192): higgs 0.0576, magic 0.0242.

OUTCOME-MAPPING EXECUTION (decided at registration, applied at
integration): E1/E3/E7 fire the persistence branch for v2.5-higgs and
TabICLv2-higgs (asterisk removed by measurement; extended rows into
tab:spread). E2/E4 fire the late-attainment branch for v2.5-magic,
worded EXACTLY as v1-magic's precedent with the additional fact
stated plainly: the crossing sits INSIDE v2.5's declared
10^4-sample intended range (unlike v1's beyond-cap crossing), at the
bar under support resampling (P(attain) 0.658, not resolved); the
in-regime lead claim (shipped-regime window n <= 1024) is UNCHANGED;
no generalization to higgs (same window, does not attain, E1). E8's
descope is disclosed wherever the tier is cited; the mitra extended
question stays open (the post-submission slot inherits it).

c5_price_probe.py ran on mps (commit 6c982ed; random standard-normal
blobs only). Measured s/call and projected extension totals: f=28
(higgs shape): 0.88/1.54/4.16/13.78 s at n = 1024/2048/4096/8192,
extension cells at R = 48 total 18.2 min; f=10 (magic shape):
0.89/1.15/2.30/6.85 s, extension total 9.6 min. Projected both-arm
total at R = 48 (base + extension) ~35-40 min, far under the 4.0 h
bound. DECISION per the registered rule: R = 48 at every cell of both
v2.5 arms; no grid descope (n = 8192 completes on mps without error).
The tier arms' projections are unchanged. Queue script:
scripts/exp/run_c5_p1.sh, committed before launch.
