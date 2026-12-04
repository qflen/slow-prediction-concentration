# Pre-registration: T9 preprocessing-channel ladder, TabPFN v2.5

Date 2026-08-05. Status: registered before any ladder cell runs. Runner
committed before launch: 81e8692 "exp: T9 preprocessing-channel ladder
runners, pre-registered" (the commit message summarizes this registration
per the two-tier standard; this file is the full text, file-only tier).

Basis: the null-hypothesis carve-out (the null-hypothesis record), the ONLY candidate arm it covers. Hard dates: runner committed by Aug 12
(met today), scored by Aug 20, CPU-only, never displacing asks 1-4 on MPS.
Predictions and kill conditions from the candidate record (Experiment assessment)
and the draft (shipped-checkpoint arms), verbatim where quoted.

## 1. Why

the candidate record New finding 1 (source-verified, empirically confirmed):
tabpfn 8.2.0 stores n_cells_ = n*d as a deterministic hash salt for the
fingerprint feature, so deleting one support row re-randomizes the entire
fingerprint column (0.000 fingerprints unchanged after one deletion at
n=256 vs 1.000 under same-n permutation). New finding 2: the measured
single-view v2.5 (n_estimators=1) uses preprocessor config[0]
squashing_scaler_default with global_transformer_name="svd_quarter_components",
so a support-fit TruncatedSVD block refits on every deletion.
Consequences for the draft: the scheme-B Q_mean cells and the K10b/K10c
v2.5 variance rows are called clean but carry the salt channel, and the
measured order-noise floors do not bound it. This ladder either measures
the channel share (mechanism note plus cleaner cells) or measures it inert
(caveats close with evidence, fifth registered negative). DUAL ROLE: the
outcome resolves the salt caveat BEFORE the restructured abstract leads
with the spread result (the framing draft risk 2).

## 2. Baselines recomputed today from run artifacts (per-seed OLS, alpha negated, SE = std(ddof=1)/sqrt(seeds))

- runs/2026-08-04T0650_k8-tabpfn25-B (higgs, scheme B, n 64-512):
  alpha(Q_mean) 0.305 (0.127), alpha(Q_max) 0.343 (0.104),
  alpha(Q_pair_max) 0.381 (0.112).
- runs/2026-08-04T0656_k11-magic-tabpfn25-B (magic, scheme B):
  alpha(Q_mean) 0.361 (0.094), alpha(Q_max) 0.339 (0.042),
  alpha(Q_pair_max) 0.301 (0.040).
- runs/2026-08-04T1329_k13-tabpfn-higgs (n 64-2048): alpha(Q_mean) 0.176
  (0.077), alpha(Q_mean_p) 0.259 (0.063), alpha(Q_pair_max) 0.261 (0.060),
  alpha(Q_pair_max_p) 0.339 (0.046).
- runs/2026-08-04T1344_k13-tabpfn-magic: alpha(Q_mean) 0.293 (0.034),
  alpha(Q_mean_p) 0.480 (0.054), alpha(Q_pair_max) 0.293 (0.021),
  alpha(Q_pair_max_p) 0.471 (0.021).
- runs/2026-08-04T1016_k10c-v25-higgs: V slope -0.119 over 5 unconfounded
  cells, min V/F 9.6. runs/2026-08-04T1017_k10c-v25-magic: -0.338, min
  V/F 208.
- runs/2026-08-04T0635_k0-order-tabpfn (higgs, margin scale): order std
  0.007-0.038 across n 64-1024, gate FAIL (order-sensitive); magic floors
  sit at float noise (K10c, 4 of 5 cells below 1e-5).

All production cells above are MPS. The ladder is CPU, so Arm 0 re-runs
the unmodified config on CPU and every arm contrast is scored against
Arm 0, paired by seed. Arm 0 vs the MPS numbers is reported as a
consistency line (agreement within 2 SE expected); disagreement beyond
2 SE halts scoring pending diagnosis (device dependence would be its own
finding and must not be silently absorbed).

## 3. Arms (scripts/exp/_t9_arms.py; one arm per process)

| arm | intervention | mechanism isolated |
| --- | --- | --- |
| 0 | none (same device, same grids) | paired baseline |
| A | FINGERPRINT_FEATURE=False (supported config flag) | fingerprint channel, total |
| B | fingerprint kept, salt pinned to a constant across fits | re-salt under deletion vs feature existence |
| C | global_transformer_name=None on config[0] | support-fit SVD block (order-keyed carrier candidate) |
| D | freeze-all: CPU pipelines + torch soft-clip captured on the base call, reused transform-only | all fit()-time preprocessing statistics jointly |

Arm D detail: capture = fitted pipeline deepcopy on the scheme-B base call
(and rep-0 draw in the variance grid); frozen = deleted/permuted/later
calls transform with the captured state. The soft-clip outlier step (the
only torch-side support-fit statistic in the legacy path) is captured the
same way. Per-cell identity control d_ident (frozen path on the SAME
support vs capture) is recorded; smoke value 0.0 exactly; gate: any cell
with d_ident > 1e-6 is flagged confounded and excluded, with the flag
reported.

## 4. Grids (all: fp32, CPU, n_estimators=1, deterministic; both datasets higgs and magic)

- Influence (scheme B position-clean, k=32, n_query=50, seeds 0-5):
  arms 0 and A on n {64,128,256,512,1024,2048} (the K13-extended grid of
  the caveated cells); arms B, C, D on n {64,128,256,512} (production
  window, mechanism attribution). Statistics: the full pair_stats set,
  margin and probability scales, from the same forward passes.
- Variance (K10c protocol verbatim: R=48 supports, rng 10_000+r; per-n
  order floor from 8 permutations of the rep-0 support, rng 77_000+j;
  n_query=50 first test rows): all arms on n {64,128,256,512,1024}.
  R=48 matches the registered K10c grid, so these cells are full-scale
  grade, not pilot.
- Order probe (k0/C1 protocol: one fixed support rng 0, 20 permutations
  rng 42, 10 queries, margin std per query): all arms at n {256, 1024}.
  Arm D probe is capture-on-base, frozen-on-permutations, so its floor is
  the forward-pass-only component and Arm0 minus ArmD is the fit()-code
  contribution.

Per-file registered cell counts (scoring blocked until complete): influence
arm 0/A 36 rows per dataset, arms B/C/D 24; variance 5 rows per (arm,
dataset); probe 2 rows per (arm, dataset).

## 5. Statistics and scoring rules

- Exponents: per-seed OLS of log stat on log n, alpha = -slope, SE =
  std(ddof=1)/sqrt(6). Paired deltas: per-seed alpha_X - alpha_0 on the
  SAME window; SE_paired = std(ddof=1 over 6 deltas)/sqrt(6). Cross-arm
  comparisons use the production window; the arm-A draft-cell statement
  additionally uses the extended window.
- Levels: per (n, seed) delta of log Q; mean and paired SE over cells.
- Variance slopes: OLS of log V on log n over unconfounded cells (V >=
  3F, K10c rule). Arm-vs-arm0 slope delta CI: paired bootstrap over the
  50 queries (10k resamples, seed 0, same resample indices both arms,
  V(n) recomputed from per-query SDs each resample).
- Floors and probe: ratios arm/arm0 per n, both scales; no pooling across
  datasets; per-dataset reporting throughout (multiplicity honesty).
- Gates per arm before any grid cell: exact repeat determinism (0.0
  required); arm effect vs unmodified reference (>0 required for A/B/C,
  =0 required for 0/D passthrough). Smoke values today: A effect 0.38,
  det 0.0 everywhere, D identity 0.0.

## 6. Predictions, registered now (verbatim sources marked)

- P1 (candidate survey/design, Arm A influence, both datasets): "alpha(Q_mean)
  rises and Q_mean/Q_max levels drop on both datasets". Score: P1a
  delta alpha(Q_mean) > 0 with |delta| > 1 SE_paired, each dataset; P1b
  mean log-level delta < 0 with |mean| > 1 paired SE, each dataset.
  Prior 60 percent.
- P2 (candidate survey, built-in consistency check, Arm A): "Q_pair_max moves less
  than 1 SE (same-salt argument)". Score: |delta alpha(Q_pair_max)| < 1
  SE_paired, both datasets. Movement beyond flags a RUNNER BUG, not a
  mechanism: halt, diagnose, do not score the mechanism predictions.
  Prior 90 percent.
- P3 (candidate survey, Arm A variance): "the variance slope steepens if the
  fingerprint carries part of the flat component". Score: higgs slope
  delta < 0 with paired-bootstrap 95 percent CI excluding 0. Directional;
  either outcome reported. Prior 55 percent.
- P4 (candidate survey, Arm C order floors): "the higgs order floor collapses
  toward magic's float level if SVD/arpack is the order-keyed carrier".
  Score: probe margin-scale order_std_mean ratio C/0 <= 0.1 at n=256 and
  n=1024 on higgs; variance-grid floors reported as secondary. Prior 50
  percent.
- P5 (Arm B): (a) if P1a hits on a dataset, arm B reproduces at least
  half of arm A's delta alpha(Q_mean) there (the deletion re-salt, not
  feature existence, is the carrier); prior 55 percent. (b) arm B
  variance slope is unchanged vs arm 0 (same-n draws share the salt
  whether or not it is pinned): |slope_B - slope_0| CI covers 0; prior
  75 percent. P5b failing while P5a hits would indicate a second
  fingerprint channel (value-content variance), reported as such.
- P6 (Arm D, descriptive): freeze-all moves alpha(Q_mean) on higgs at
  least as much as the largest single-channel arm (|delta_D| >=
  max|delta_{A,B,C}|, production window). Prior 55 percent; channels may
  cancel; reported either way.

## 7. Kill conditions (verbatim, decided in advance)

- K-track (the candidate record): "on v2.5 higgs, Arm A and Arm D leave
  alpha(Q_mean) and the variance slope unchanged within paired-seed CIs.
  Then no measurable share rides the preprocessing and the track dies
  even rescoped." CI = mean paired delta within 2 SE_paired of 0 for the
  exponent AND slope-delta bootstrap CI covering 0.
- K-plan (the registered arm schema): "alpha(Q_mean) and levels
  unchanged (< 1 SE) under Arm A on both datasets AND order floors
  unchanged under Arm C" scores the same death.
- Either kill firing is itself the fifth registered negative for the
  preprocessing channel on the measured stack, and the draft's clean
  labels are restored with evidence (outcome mapping row 3).

## 8. Outcome mapping, decided in advance

1. P1 hits on both datasets: the scheme-B Q_mean caveat resolves into a
   mechanism note plus a decomposition sentence (share = paired level
   delta); the K10b/K10c v2.5 variance rows gain the measured salt share
   (P3's delta); the draft labels change only via a same-day integration
   edit reporting arm 0 AND arm A values side by side; the K10c MPS
   numbers stay as the registered cells. If arm A pushes a v2.5 variance
   slope past -0.2, the restructure's lead result gains the decomposition
   sentence and the Mitra row becomes the sole flagship of the shortfall
   (the report, section 7 wording).
2. P1 hits on one dataset only: per-dataset reporting, no pooling, the
   caveat resolves per dataset; the cross-dataset difference is a result.
3. P1 misses both datasets AND kill fires: caveats close as "channel
   measured inert" with the ladder as evidence; fifth registered negative;
   clean labels restored.
4. P4 hits: the higgs order floors gain the SVD/arpack diagnosis; the
   scheme-B methods passage gains the carrier sentence; T6's dataset leg
   gains its carrier (SVD is dataset-keyed: 28 features to 7 quarter
   components on higgs vs 10 to 2 on magic). P4 misses: the order-keyed
   carrier remains unidentified and the draft says so.
5. P2 failing anywhere: no mechanism scoring; runner bug search; ladder
   re-run after fix; this registration stays binding.
6. Scope honesty (candidate survey, verbatim): "the ladder can at most explain
   TabPFN-lineage Q_mean/Q_max levels, variance-slope flatness shares,
   and order floors. The headline Q_pair_max exponents are salt-clean by
   construction, and Mitra's flat variance is out of reach, so the track
   cannot claim the cross-stack ordering's top end under any outcome."
   v3 is out of the ladder's scope; the v3 variance row keeps its written
   caveat regardless of outcome (a one-arm v3 A-rerun is a possible
   follow-up, not registered here).

## 9. Cost estimate (from today's CPU probe: warm s/call 0.11 at n=64, 0.41 at 512, 1.0 at 1024, 2.7 at 2048; higgs; magic is narrower and faster)

Influence cell = 66 calls. Arms 0/A: about 30 min per dataset (extended
grid); arms B/C/D: about 6 min per dataset. Variance: 56 calls per n,
about 2 min per dataset per arm. Probe: under 1 min per arm. Ladder
total: 3.0-4.5 h CPU, serial, nice-defaults, yields the machine to
anything the authors start. Runner: run_t9_ladder.sh (arms in order 0, A, B,
C, D; influence, then variance, then probe per arm; manifests
materialized at the end).

## 10. Amendments

- 2026-08-05, 8 min after first launch, before any cell was scored: queue
  stopped and restarted from scratch to add additive artifact fields to
  position-clean cells (row_indices, row_influence, row_influence_p,
  base_margins, base_p; commit 606e150) so the T6-0 diagnostics run as
  pure analysis over arm-0 artifacts. No grid, statistic, or prediction
  changed.
- 2026-08-05, during arm-0 magic (arms A-D not yet run, no contrast
  unblinded): the code review of the runner/scorer commits
  returned NOT SAFE TO SCORE against t9_score.py with three findings,
  all fixed in the scorer only (runners untouched, verdict explicitly
  "ladder sound, keep running"): (1) both kill conditions now use
  two-sided "unchanged within 1 SE" nulls rather than one-sided
  prediction MISSes; (2) an unevaluable variance leg (fewer than 3
  unconfounded cells) renders K-track INCONCLUSIVE, never fired; (3)
  P5a is scored per dataset wherever P1a hits. Declared now, before any
  arm-C or arm-A cell exists: P4 is ONE conjunctive unit (ratio <= 0.1
  at BOTH probed n; per-n detail reported alongside), and K-plan's
  "order floors unchanged" reads as ratio C/0 within [0.5, 2.0] at both
  probed n on higgs, margin scale. Registered halts are now hard stops
  in the tool (arm-0-vs-MPS beyond 2 SE; P2 runner-bug flag), with a
  --force-report diagnosis mode that is never a scoring mode. Arm-D
  confounded cells (d_ident > 1e-6) are excluded and reported, per
  section 3. Scope note from review: arm D's frozen path transforms
  deleted supports with is_test=True semantics, which differs from fit
  only in fingerprint collision handling for duplicate rows; no-op on
  higgs/magic (continuous, no duplicates; identity smoke 0.0), revisit
  before any reuse on duplicate-carrying data.
- Consistency pre-check recorded (registered halt-check, not scoring):
  arm-0 higgs influence completed at 36/36 cells; CPU-vs-MPS z = 0.00
  on alpha(Q_mean), alpha(Q_max), alpha(Q_pair_max) (exact device
  reproduction). No halt.

## 11. Deviation policy

Any deviation from this file is logged in the deviations log
with date, what, why, remediation, and is disclosed at scoring. No cell
is scored before its registered count completes. Same-day scoring and
same-day literature-notes update on completion.

---

## AMENDMENT: P2 halt and its resolution (2026-08-05, same day, before any
## mechanism scoring was read)

The scoring tool halted on P2 as registered: alpha(Q_pair_max) moved
+0.154 (5.1 paired SE, higgs) and +0.425 (6.3 paired SE, magic) under
arm A. The registered interpretation (runner bug) was DIAGNOSED and is
WRONG; the registered premise itself is falsified by direct measurement
on the shipped pipeline (runs/2026-08-05T0626_t9-p2-diagnosis, committed
runner scripts/exp/t9_p2_diagnosis.py):

- Pair arms (delete i vs delete j, same salt (n-1)*d) share 0.000 of
  retained-row fingerprints: the hash input is the PREPROCESSED row
  bytes, which change under any deletion through the refit statistics,
  so the SHA-256 avalanche redraws every fingerprint regardless of the
  salt. "Salt-clean by construction" covered the salt arithmetic only.
- With the salt PINNED (arm-B patch), deletion still redraws 100 percent
  of fingerprints (0.000 unchanged): the channel is the value avalanche,
  not the salt. This also explains P5a's miss mechanically (pinning the
  salt blocks nothing) and why arm D (frozen statistics, hence frozen
  bytes, hence frozen fingerprints) reproduces arm A.
- Same-n permutation with pinned salt redraws 6.2 percent of
  fingerprints (0.938 unchanged): order-keyed float differences in the
  SVD/scaler outputs exceed the hash's 1e-12 rounding on higgs, so the
  order-noise carrier is the COMPOSITION fingerprint(SVD/scaler), which
  is why arm A (no fingerprint) and arm C (no SVD) each collapse the
  higgs order floor while arm B retains it.
- No runner bug: d_ident gates 0.0 everywhere; arm B tracks arm 0 within
  noise on every statistic (mechanical near-identity); every arm-0
  consistency line reproduces the MPS production cells at z = 0.00-0.01;
  the variance instrument agrees across arms to 0.98-1.04x at every n.

RESOLUTION: P2 is scored MISS (informative: it falsified the registered
cleanliness argument, which is itself a draft-facing finding, since the
draft and the candidate survey report call the headline Q_pair_max cells clean of
the fingerprint channel; they are clean of the SALT subchannel only).
Mechanism scoring proceeds under this amendment; the halt, diagnosis,
and resolution are disclosed wherever the ladder is cited. Logged in
the deviations log same-day.

## RESULTS, scored 2026-08-05 (all 30 files at registered counts; gates
## d_ident 0.0 everywhere; arm-0-vs-MPS z <= 0.01 on all six alphas and
## both variance slopes; runs/ manifests t9l-*; scorer c53d1d5 + amendment)

### Influence, production window (alpha (SE); paired delta vs arm 0)

| arm | higgs a(Q_mean) | d vs 0 | magic a(Q_mean) | d vs 0 | higgs a(Q_pair_max) d | magic a(Q_pair_max) d |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | +0.305 (0.127) | | +0.361 (0.094) | | | |
| A | +0.581 (0.141) | +0.275 (0.036) | +0.868 (0.061) | +0.507 (0.104) | +0.154 (0.030) | +0.425 (0.067) |
| B | +0.370 (0.182) | +0.065 (0.072) | +0.210 (0.053) | -0.151 (0.104) | -0.060 (0.041) | +0.015 (0.043) |
| C | +0.076 (0.090) | -0.229 (0.077) | +0.039 (0.070) | -0.322 (0.124) | -0.129 (0.048) | -0.142 (0.058) |
| D | +0.616 (0.115) | +0.311 (0.030) | +0.841 (0.034) | +0.480 (0.077) | +0.101 (0.028) | +0.436 (0.061) |

Arm-0 alpha(Q_pair_max): higgs +0.381 (0.112), magic +0.301 (0.040)
(the draft's headline pair). Arm A: higgs +0.535 (0.140), magic +0.726
(0.043). Arm D: higgs +0.482 (0.112), magic +0.737 (0.032).

### Influence, extended window, arms 0/A (draft-cell facing)

| arm | higgs Q_mean | Q_mean_p | Q_pair_max | Q_pair_max_p | magic Q_mean | Q_mean_p | Q_pair_max | Q_pair_max_p |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | +0.176 (0.077) | +0.259 (0.063) | +0.261 (0.060) | +0.339 (0.046) | +0.293 (0.034) | +0.480 (0.054) | +0.293 (0.021) | +0.471 (0.021) |
| A | +0.590 (0.071) | +0.664 (0.058) | +0.531 (0.077) | +0.600 (0.060) | +0.770 (0.029) | +0.925 (0.032) | +0.668 (0.044) | +0.825 (0.015) |

Arm-A level deltas (log, production window): higgs Q_mean -0.483 (0.071)
(x0.62), Q_max -0.404 (0.060); magic Q_mean -1.559 (0.103) (x0.21, i.e.
79 percent of the mean per-row deletion effect on magic was the
fingerprint channel), Q_max -0.864 (0.076).

### Variance (slope over unconfounded cells; paired 10k query bootstrap)

| arm | higgs slope | delta CI vs 0 | magic slope | delta CI vs 0 |
| --- | --- | --- | --- | --- |
| 0 | -0.119 (min V/F 9.6) | | -0.338 (208) | |
| A | -0.123 | [-0.011, +0.004] | -0.343 | [-0.024, +0.017] |
| B | -0.116 | [-0.001, +0.006] | -0.343 | [-0.014, +0.004] |
| C | -0.113 | [-0.005, +0.017] | -0.313 | [+0.008, +0.042] |
| D | -0.113 | [-0.001, +0.013] | -0.348 | [-0.022, +0.002] |

V-level ratios A/0: higgs 0.98-1.04, magic 0.99-1.02 at every n. The
support-draw spread is clean of the fingerprint channel in LEVEL and
SLOPE (independent supports share no rows, so the channel never enters);
the only resolvable arm delta is C-magic +0.025 (config change, small).

### Order probe, margin scale (order_std_mean; ratio vs arm 0)

| arm | higgs n=256 | n=1024 | magic n=256 | n=1024 |
| --- | --- | --- | --- | --- |
| 0 | 2.18e-02 | 7.4e-03 (grid values) | 4.5e-06 | 6.0e-04 |
| A | 1.21e-06 (0.000) | 1.35e-06 (0.000) | 4.60e-06 (1.015) | 3.58e-06 (0.006) |
| B | 2.62e-02 (1.198) | 2.09e-02 (2.810) | 4.60e-06 (1.016) | 4.67e-04 (0.828) |
| C | 2.18e-06 (0.000) | 1.69e-06 (0.000) | 4.77e-06 (1.052) | 3.56e-06 (0.006) |
| D | 2.73e-06 (0.000) | 1.65e-06 (0.000) | 4.53e-06 (1.000) | 3.79e-06 (0.007) |

Variance-grid floors (secondary): A/C/D higgs 0.000 of arm 0 at every n;
B retains 0.6-1.6; magic's one non-float floor cell (n=512) collapses to
0.001 under A/C/D. The higgs order floors and the magic n=512 bump are
the fingerprint-avalanche composition, requiring BOTH the fingerprint
and the order-keyed SVD/scaler float differences; removing either kills
the noise; pinning the salt does not.

### Prediction ledger (11 units: 7 HIT, 4 MISS; kills not fired)

| unit | outcome |
| --- | --- |
| P1a higgs | HIT (+0.275, 7.6 paired SE) |
| P1a magic | HIT (+0.507, 4.9 paired SE) |
| P1b higgs | HIT (levels x0.62 / x0.67) |
| P1b magic | HIT (levels x0.21 / x0.42) |
| P2 both | MISS, informative (premise falsified; amendment above) |
| P3 higgs | MISS (variance slope unchanged; CI [-0.011, +0.004]) |
| P4 higgs | HIT (C ratio 0.000 at both n; composition caveat: A and D also collapse it, so the carrier is fingerprint(SVD), not SVD alone) |
| P5a higgs | MISS (avalanche: salt pinning blocks nothing) |
| P5a magic | MISS (same) |
| P5b | HIT (arm-B variance unchanged) |
| P6 | HIT (arm D >= max single-channel move on higgs Q_mean) |
| K-track | not fired |
| K-plan | not fired |

### Outcome-mapping execution (rows 1 and 4 fire, with the amendment)

The scheme-B Q_mean caveat resolves into a measured mechanism: a
majority share of v2.5's per-row deletion influence in the SHIPPED
DEFAULT configuration rides the fingerprint feature's deletion-avalanche
(an O(1), n-independent perturbation), and removing the feature (a
supported config flag) or freezing the fitted preprocessing restores
substantially faster contraction. Draft cells gain side-by-side
shipped-default vs defingerprinted values. BEYOND the registered
mapping (via the P2 amendment): the headline Q_pair_max cells carry the
same channel; defingerprinted, v2.5-magic contracts at 0.726 (0.043)
production / 0.668 (0.044) extended / 0.825 (0.015) p-scale extended,
i.e. ABOVE the 1/2 line, and higgs moves to the boundary (0.535 (0.140)
/ 0.531 (0.077)). The draft's below-boundary classifications for v2.5
are therefore measurements of the shipped default configuration and
must be scoped as such wherever they appear; the defingerprinted twin
column discloses the channel share. The variance rows are unaffected at
level and slope (P3 miss is the GOOD branch: the restructure's lead
result is measured clean of the channel). The higgs-vs-magic order-floor
asymmetry gains its diagnosis (7 near-degenerate SVD components vs 2;
avalanche above vs below the 1e-12 hash rounding). Scope honesty stands:
all of this is TabPFN-lineage; Mitra and the cross-stack ordering are
untouched; v3 keeps its written caveat (its stack shares the fingerprint
step; a one-flag v3-A rerun is the natural follow-up, not registered
here).
