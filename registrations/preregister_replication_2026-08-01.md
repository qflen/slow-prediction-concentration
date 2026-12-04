# Pre-registration: replication of the influence-decay separation on two further all-numeric datasets

Date: 2026-08-01, evening. Status: registered before any cell of this grid has run.
Per the quality gates section 3. Cells are filled from run logs;
restructuring rows or columns afterwards requires a written note here.

## 1. Question

Do the k3b higgs exponents replicate on two additional all-numeric datasets, for
both models? Specifically: does TabICLv2's single-row influence dilute near `1/n`
while Mitra's does not, on datasets neither result has touched?

## 2. Datasets, facts verified before registration

Checked 2026-08-01 with `load_openml_binary` and a TabICLv2 accuracy probe
(a scratch script, `check_repl_datasets.py`, not an influence measurement):

| name | OpenML id | train | test | features | categorical | base rate | TabICL acc n=256 / n=512 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| magic_telescope | 1120 | 15216 | 3804 | 10 | none | 0.352 | 0.850 / 0.887 |
| spambase | 44 | 3680 | 921 | 57 | none | 0.394 | 0.954 / 0.946 |

Selection rationale: both are all-numeric (Mitra rejects categoricals; identical
bytes reach both models, no encoding decision), both have enough rows for
`n = 512` plus a 240-row query pool, and their feature counts (10, 57) bracket
higgs (28). Clean-correct yield at 50 queries is comfortable (204+ of 240).

Fallback, registered now: if Mitra's preprocessing rejects either dataset at fit
time despite zero categorical columns, phoneme (OpenML 1489) replaces it and the
substitution is logged in the deviations log. No other substitution is authorized.

## 3. Protocol

Byte-identical to k3b (`run_k3b.sh`), which this replicates:

| Parameter | Value |
| --- | --- |
| `n_sup` | 64, 128, 256, 512 |
| `k` | 32, fixed across all `n` and both models |
| Queries | 50 clean-correct per cell (per-model filter, as in k3b) |
| Seeds | 0-5 (6 seeds), mean and SE of per-seed OLS log-log slopes |
| Statistic | `Q_mean` primary (unbiased at any `k`), `Q_max` secondary (fixed-`k` comparable), `CV2`, `n_eff` |
| Margin | binary logit margin; Mitra via `log p1 - log p0` clipped at 1e-12, as in k3b |
| Runners | `scripts/exp/influence_decay.py`, `scripts/exp/influence_decay_mitra.py`, LOADERS extended with `magic`, `spambase` (only change) |

Arms and schedule:

| Arm | Device | When |
| --- | --- | --- |
| TabICLv2 trained, magic + spambase | MPS | now (k3b's TabICL arms are done; MPS idle) |
| TabICLv2 shuffled-trunk, magic + spambase | MPS | now, same script |
| Mitra trained, magic + spambase | CPU | queued after k3b exits |
| Mitra shuffled-trunk, magic + spambase | CPU | queued after the trained arms |

Output files: `scripts/exp/repl_{magic,spambase}_{tabicl,tabicl_shuf,mitra,mitra_shuf}.json`.

## 4. Cost, estimated before running

TabICL (MPS, from k3b wall times 4-10 s per seed-cell): ~5 min per arm, 4 arms,
under 25 minutes total. Runs concurrently with k3b's Mitra arm; TabICL is
MPS-bound and the contention only affects wall clock, never a measured value.

Mitra (CPU, from k3b: 253 s at n=64, ~490 s at n=128 per seed-cell, cost ~ n^0.99):
~3740 s per seed over the four `n`, x 6 seeds = 6.2 h per arm. Four arms = 25 h,
run overnight in sequence after k3b. Cheapest-design check: `Q_mean` at `k=32`
and 4 `n` values is already the post-revision design that cut 44 h to 12 h; no
further saving found that keeps the arms paired to k3b.

## 5. Predictions, registered before the run

1. TabICLv2 trained: `alpha(Q_mean)` in `[-1.15, -0.85]` on both datasets
   (replication of dilution; pipeline control in one).
2. Mitra trained: `alpha(Q_mean)` above `-0.5` on both datasets (replication of
   non-dilution). This is the claim that matters; if it fails on either dataset,
   the higgs separation is dataset-specific and the paper's scope shrinks to say
   so explicitly.
3. TabICLv2 trained `n_eff` slope below its own shuffled-trunk arm's, as on higgs
   (+0.932 vs +0.988): training concentrates influence relative to architecture.
4. No numeric prediction is registered for the Mitra shuffled arms; the higgs
   Mitra shuffled arm has not finished and we will not retrofit one. Their role
   is the trained-vs-shuffled gap within each dataset.

## 6. Gate exceptions, declared in advance

- `n` of 64 and 128 sit below the 256 floor; included because the object is the
  scaling. Headline fits are reported both over all four `n` and over
  `n >= 256` only (two points, slope only, no CI), labelled. Same handling as
  the 2026-07-31 registration, section 7.
- Provenance remains JSON-plus-log under `scripts/exp/` as for k3b; migration to
  a `runs/<timestamp>/` layout with git SHA is tracked separately and happens
  before any of these numbers enters `writeup/`.

## 7. What would invalidate a cell

- TabICL `alpha(Q_mean)` outside `[-1.15, -0.85]`: pipeline check fails on that
  dataset; diagnose before interpreting (the Mitra deviation on higgs was
  diagnosed and is the finding; a TabICL deviation would be a bug until shown
  otherwise).
- Fewer than 50 clean-correct queries in a cell: cell reported with its actual
  count and flagged; excluded from headline fit if under 50 per the gates.
- Seed-level slope SE above 0.15 on `Q_mean`: too noisy to compare against the
  higgs gap; report as such rather than pooling silently.

## Addendum, 2026-08-01 18:55: registered diagnosis for the spambase flag

Trigger: spambase trained alpha(Q_mean) = -0.803 (0.051), outside the
registered [-1.15,-0.85] band; shuffled arm also shallow (-0.840).

Hypothesis H1 (margin saturation): TabICL's spambase accuracy is ~0.95 with
large margins; if query margins grow toward a logit ceiling as n grows,
per-deletion margin changes are compressed at large n, flattening the fitted
slope for BOTH arms (as observed).

Probe (MPS, ~2 min, not a grid): for n in {64,128,256,512}, seeds 0-2, draw
supports exactly as the runner does, record median/p95/max |margin| over the 50
selected queries and the fraction of class probabilities within 1e-6 of {0,1},
for spambase and (contrast) magic.

Decision rule: H1 supported if spambase max|margin| approaches a ceiling
(growth stalling while median grows) or probabilities pin at {0,1} at large n,
AND magic shows neither. Then the spambase cells stay in the tables with the
saturation caveat and are excluded from the headline exponent pool (which is
already how the flag works). If H1 unsupported: deviation reported as
unexplained; no further redesign this cycle.
