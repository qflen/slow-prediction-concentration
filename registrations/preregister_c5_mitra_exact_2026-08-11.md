# Pre-registration: priority 3, Mitra-magic exact supremum (k = n)

Date 2026-08-11. Status: registered before any cell runs. Author: the authors, executing priority 3 of the schedule.
Target: the critique's question 1 ("run Mitra-magic at the exact
supremum; given every rerun magic max-type exponent crossed below 1/2,
what remains of the contingent case and the non-TabPFN contrast if it
does too") and the critique's q3 request to rerun the remaining Table-1
above-rows at k = n. Mitra-magic is the decoupling cell (pair-exponent
0.703 above at +4.2 SE on the sampled max; spread -0.301 short of the
rate) and the ONLY remaining foundation-model magic above-row never
rerun at the exact supremum. Post-closure rule: integration reopens
the critique.

## Protocol

Runner UNCHANGED and committed: scripts/exp/influence_decay_mitra.py.
Deterministic Mitra harness MANDATORY as always (--deterministic; the
K3 decision of 2026-08-01 stands). Scheme A (the runner's native
deletion scheme, row removed, no position filler): VALID for Mitra
because Mitra's support-order response sits at float level
(k0-order-mitra probe, runs/2026-08-01T1913; the paper's order-probe
row 4.7e-6), so position-clean scheme B is unnecessary; this mirrors
the ask-2 protocol note and is stated wherever the arm is cited.
Dataset magic; device cpu (Mitra SIGABRTs on MPS); n_query 50; seeds
{0..5}; --k 512 (the runner clamps kk = min(k, n) = n, giving the
exact supremum per cell); grid n in {64, 128, 256} (stage 1,
mandatory) + {512} (stage 2, behind the registered cost gate below).
Sampled comparator: scripts/exp/k11_magic_mitra.json (k = 32, 6 seeds,
deterministic, the paper's production Mitra-magic arm), refit on the
MATCHED window = exactly the ns the exact arm completed, per the ask-2
clarification precedent (the committed scorer is the registered
statistic; both fits differ only in k). The exact-vs-sampled contrast
is PAIRED by seed (identical rng stream for support, query pool, and
query selection before the deletion subset; the k11 chain used the
same run_cell).

DETERMINISM GATE (halt, not a unit... scored as M4): before stage 1,
the (n = 64, seed 0, k = n) cell runs TWICE to throwaway files; every
statistic of the pair must agree exactly (relative difference 0.0) or
the arm HALTS pending diagnosis (deterministic harness contract).

COST-DESCOPE RULE (K3d/N6 precedent, decided now): stage 2 (the
n = 512 shell, 6 seeds x 514 calls) launches only if (a) stage 1
completed in <= 2.5 wall-clock hours AND (b) the projection 6 x 514 x
2.0 x s_256 <= 4.0 hours, where s_256 = the mean sec_per_call over
stage 1's n = 256 rows and 2.0 is the per-doubling per-call factor
(measured 1.7-1.8 on the ask-3/k11 chains, taken conservative). If
stage 2 is descoped, the arm's window is {64, 128, 256}, the
comparator refits on that window, the descope is disclosed wherever
the arm is cited, and the outcome mapping applies unchanged.
Projection from production timings: stage 1 ~70 min, stage 2 ~3.2 h.

Registered counts before scoring: stage 1 = 3 ns x 6 seeds = 18 rows
(+ 2 gate cells); stage 2 (if it runs) = 6 rows. Artifacts:
scripts/exp/mex1_mitra_magic_part{1,2}.json merged to
scripts/exp/mex1_mitra_magic.json (per-cell rng is independent across
cells; the merged file is identical to a single-invocation run).
Scorer: scripts/exp/mex1_score.py, committed before any cell.

## Statistics (fixed now; conventions verbatim from the standing set)

alpha = negated per-seed OLS slope of log stat on log n over the
matched window; SE = std(ddof=1)/sqrt(6); t = (alpha - 1/2)/SE;
classification at |t| >= 3. Stats: Q_pair_max, Q_max, Q_pair, Q_mean,
margin scale primary; probability scale (_p) reported verbatim
in-protocol. Paired deltas (exact - sampled) with SE over seeds.

## Predictions (honest priors, decided now; 5 units)

- M1: exact-sup alpha(Q_pair_max), margin, matched window, three-way
  at >= 3 SE: above / below / unclassified. Priors 20 / 35 / 45
  (modal branch: unclassified). Reasoning stated: every previously
  rerun magic max-type arm crossed downward by 0.22-0.52 and none
  survived above; Mitra differs structurally (order-invariant, no
  fingerprint channel, the decoupling cell), so above is live but
  not favored.
- M2: mean-type k-invariance: |paired delta| <= 0.05 for BOTH Q_mean
  and Q_pair (margin). Prior 75 percent.
- M3: max-type direction: paired delta <= +2 SE(delta) for BOTH
  Q_max and Q_pair_max (margin; a true sup cannot decay faster in
  expectation). Prior 85 percent.
- M4: determinism gate exact (0.0 on every statistic). Prior 90.
- M5: alpha(Q_pair), margin, exact sup: remains ABOVE 1/2 at >= 3 SE
  (the sup-robust half of the contingent case; v2.5-armA's mean-type
  above survived at 0.80/0.84, t ~ +5). Prior 70 percent.

## Outcome mapping, binding wording (decided now)

- M1 "above" branch: the Mitra-magic above-classification GAINS
  SUPREMUM STATUS on max statistics: Table 1's Mitra-magic row and the
  exact-supremum paragraph state "survives k = n"; the contingent-case
  passage strengthens; the "every rerun magic max-type crossed below"
  sentence gains its exception NAMED.
- M1 "below"/"unclassified" branch: the Mitra-magic max-type
  above-classification is RE-SCOPED exactly as v2.5's was (sampled-max
  scope named at every appearance: Table 1 note, sec:exp-main third
  reading, the spectrum paragraph, tab:strip notes if implicated);
  the exact-supremum paragraph extends to "every magic arm rerun,
  Mitra included"; the critique's q1 sentence is answered with the
  measured collapse; the sup-side value is printed with its
  classification.
- M2/M5 either way: MEAN-TYPE statements never change (they are the
  sup-robust half by k-invariance); if M5 unexpectedly fails, the
  contingent-case wording is rebuilt on whatever classification the
  mean-type statistics carry at both k, disclosed as a scored miss.
- M3 MISS: reported as an instrument anomaly with the cells printed;
  no wording change rides on M3 alone.
- Either way: ledger, scope card, and the repro statements update;
  the critique reopens for at least one further review.

## RESULTS, scored 2026-08-11 same-day (registered stage-1 count met:
## 18 rows, k = n verified on every row; window {64, 128, 256} under
## the registered stage-2 descope; scorer mex1_score.py, committed
## before any cell)

| unit | registered | measured | outcome |
| --- | --- | --- | --- |
| M1 | exact alpha(Q_pair_max) margin three-way (20 above / 35 below / 45 unclassified) | 0.126 +/- 0.082, t -4.5: BELOW | MISS (non-modal branch) |
| M2 | \|paired delta\| <= 0.05 for Q_mean and Q_pair | -0.029, -0.039 | HIT |
| M3 | max-type delta <= +2 SE | both negative | HIT |
| M4 | determinism gate exact | max rel 0.0 | HIT |
| M5 | alpha(Q_pair) margin above at >= 3 SE at the exact sup | 0.750 +/- 0.034, t +7.3 | HIT |

Ledger: 4 HIT + 1 MISS. Sampled comparator on the matched window:
Q_pair_max 0.704 (t +2.6, unclassified), Q_max 0.692 (+2.8), Q_pair
0.789 (+5.8, above), Q_mean 0.783 (+6.4, above).

THE FINDING: Mitra-magic's max-type exponents COLLAPSE at the exact
supremum exactly as every other rerun magic arm did (paired deltas
-0.577 / -0.569, the largest in the project's record), classifying
BELOW 1/2 at t = -4.5 where the sampled max sat above the boundary
point-wise. The exact-supremum rule now has NO exception among the
arms rerun: on magic, every model's single most influential row keeps
non-vanishing deletion influence. Mean-type statistics are again
k-invariant (deltas <= 0.04) and Mitra-magic's mean-type
above-classification is sup-robust (0.750, t +7.3), so the
decoupling's load-bearing half survives on the k-invariant statistics.

OUTCOME-MAPPING EXECUTION (the M1 below/unclassified branch): the
Mitra-magic max-type above-classification is RE-SCOPED exactly as
v2.5's was, sampled-max scope named at every appearance; the
exact-supremum paragraph extends to "every magic arm rerun, Mitra
included"; the contingent-case and non-TabPFN-contrast passages are
rebuilt on the mean-type statistics (M5), which is what the
registration reserved for them. The critique's q1 is answered by
measurement, including its "what remains if it does too" clause.

## PROCEDURAL ADDENDUM, 2026-08-11, registered BEFORE the resume cells run

FAULT (infrastructure, not measurement): stage 1 died at n = 256,
seed 3, call 64/256 with requests.exceptions.SSLError
(UNEXPECTED_EOF_WHILE_READING) from huggingface.co. AutoGluon's Mitra
loader issues an HTTP HEAD to the hub on every from_pretrained call,
so a transient network failure aborts the runner regardless of the
measurement. Nothing about the model, the harness, or the statistics
is implicated; 15 of the registered 18 rows were already complete and
written (n = 64 all six seeds, n = 128 all six, n = 256 seeds 0-2).

RESUME, registered now: the three missing cells (n = 256, seeds 3, 4,
5) rerun to scripts/exp/mex1_mitra_magic_part1b.json and merge into
the stage-1 artifact. The merge is exact, by the same argument this
registration already makes for its part1/part2 staging: run_cell draws
a fresh default_rng(seed) per cell, so per-cell rng is independent of
execution order and a resumed cell is bit-identical to the cell the
uninterrupted run would have produced. No registered statistic,
window, threshold, or count changes; the registered stage-1 count
remains 18 rows and scoring waits for all 18.

HARDENING for the resume: HF_HUB_OFFLINE=1 forces the loader to
resolve the already-cached checkpoint blob without any network call
(verified: the cached snapshot resolves offline). This removes the
fault mode; it cannot change the weights, since it resolves the same
local file.

REPRODUCTION GATE for the resume (halt, registered now): before the
three cells run, the (n = 64, seed 0) cell reruns offline to a
throwaway file and must reproduce the stored row EXACTLY (relative
difference 0.0 on Q_mean, Q_pair, Q_max, Q_pair_max and their
probability twins). This proves the resumed environment is the
environment that produced the first 15 rows. On failure the arm
HALTS and the whole grid reruns from scratch.

STAGE-2 GATE, restated for the interrupted timeline: the registered
rule reads "stage 1 completed in <= 2.5 wall-clock hours". Stage 1
began 16:24 and cannot now finish inside that bound, so n = 512 is
DROPPED under the rule as written; the arm's window is
{64, 128, 256}, the comparator refits on that window, and the descope
is disclosed wherever the arm is cited. The elapsed-time clock is not
restarted by the fault: reading it any other way would let an
infrastructure failure buy compute the registration declined.

## Deviation policy

Standard: deviations to the deviations log same day; no scoring before the
registered counts complete (per stage); manifests per arm; the queue
echoes this file's sha256 at launch.
