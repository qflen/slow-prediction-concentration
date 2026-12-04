# Pre-registration: N6, attack-cost figure (budget for a fixed shift vs n, four models)

Date 2026-08-09. Status: registered before any N6 cell runs. Runner
scripts/exp/n6_attack_cost.py committed before launch. Run slot: strictly
after the asks 1-4 resume queue reports ASKS_RESUME_QUEUE_DONE (the schedule's "after asks 1-4 land" gate; N6 never displaces an ask).

Basis: priority 5 of the schedule ("N6 attack-cost figure
(after asks 1-4 land): influence-ranked top-b flips,
budget-for-fixed-shift vs n, 4 models; W2 fences binding (foreground the
measured-exponent identity; cite 2602.17743, 2002.08025, 2302.11042,
2605.21288 as method); registered kill: cost fails to track alpha ->
figure reports the miss or is dropped").

## 1. What is measured, and why this design

The paper measures how fast per-row influence decays (exponent alpha).
N6 asks what that number BUYS an adversary: how many labels must be
flipped to move a prediction by a fixed amount, as the support grows.

Additive heuristic that motivates the registered identity (stated as a
heuristic, never as a theorem): if flipping one influential row moves the
margin by about its per-row influence, and influence decays like
n^(-alpha), then holding the induced shift fixed requires a budget
b*(n) ~ n^(alpha). So the BUDGET EXPONENT beta = d log b* / d log n
should track the MEASURED SENSITIVITY EXPONENT alpha. This identity, not
the attack itself, is the figure's point (W2 fence: the paper does not
claim a novel attack; it claims its own measured exponent predicts
attack cost).

Uniformity decision, made now: every model's ranking is computed INSIDE
this runner by the same procedure (single-row label flip, all n rows),
rather than reusing ask-2's deletion rankings for TabPFN only. A figure
comparing four models must rank them by the same quantity.

## 2. Protocol

- Dataset: higgs (the flagship; a second dataset is out of scope here
  and its absence is disclosed in the caption).
- Models (4): TabPFN v2.5 (mps), TabICLv2 (wrapper default), Mitra
  (cpu, deterministic harness), TabFM (mps).
- ns {64, 128, 256, 512}; seeds 0, 1, 2 (3 seeds; cost-bounded, stated).
- Support draw: rng = default_rng(seed), si = rng.choice(len(Xtr), n)
  (project convention). Queries: the first 50 test rows, fixed across
  every arm and cell (no correct-classification filter: an attacker does
  not get to pick).
- Ranking: for each support row i, flip y_i only, recompute the query
  margins, score row i by mean_q |margin_flip(q) - margin_base(q)|. This
  is n+1 model calls per cell.
- Attack curve: for b in {1, 2, 4, 8, 16, 32, 64, 128, 256, 512} with
  b <= n, flip the labels of the top-b rows by that ranking (all at
  once) and record S(b) = median_q |margin_flip(q) - margin_base(q)|.
- Budget statistic: b*(n) = the smallest b on the grid with S(b) >=
  DELTA, with DELTA = 1.0 in absolute margin (registered now; roughly
  the label-flip response scale of the trained models in
  control_validity, where flipping ALL labels moves margins 0.65-1.46).
  Interpolation rule, registered now: b* is refined by log-linear
  interpolation between the bracketing grid points of S(b), so b* is
  continuous; a cell whose S(b) never reaches DELTA even at b = n is
  right-censored and EXCLUDED from the fit, with the count reported.
- Budget exponent: per-seed OLS of log b* on log n; beta = the slope
  (NOT negated: cost grows with n); SE = std(ddof=1)/sqrt(seeds).
- Comparator alphas: recomputed in-runner-adjacent from the SAME
  artifacts the paper already cites for each model's Q_mean influence
  exponent on higgs, restricted to the matching ns {64...512}; the
  comparison is stated per model with both numbers printed.

## 3. Predictions, registered now

- N6.1 (PRIMARY, the identity): for each of the 4 models, beta agrees
  with that model's alpha(Q_mean) within 0.20 in absolute value. Prior
  50 percent per model, 4 units (the additive heuristic ignores
  saturation and interaction between flipped rows, so this is genuinely
  uncertain; it is the honest form of "cost tracks alpha").
- N6.2 (the figure's real claim): across the 4 models, the RANK ORDER of
  beta matches the rank order of alpha(Q_mean) (Spearman rho = 1.0 over
  4 models). Prior 45 percent.
- N6.3: every model's beta is strictly positive at >= 2 SE (attack cost
  grows with n at all). Prior 80 percent.
- N6.4: at most one (model, n, seed) cell is right-censored. Prior 70
  percent.
- N6.5 (descriptive, no gate): b*(n)/n falls with n for every model,
  i.e. the FRACTION of the support an attacker must corrupt shrinks even
  as the absolute count grows.

## 4. Kill condition and outcome mapping, decided in advance

KILL (plan's own): if N6.1 misses for 3 or 4 of the models AND N6.2
misses, the identity is not supported; the figure is then either
DROPPED or published as an explicit negative with the miss stated in
the caption and in the text. The choice between those two is made by
one rule fixed now: if N6.3 holds (cost still grows with n) the figure
is published as a negative result about the identity; if N6.3 also
fails, the figure is dropped entirely and the miss is recorded in the
registration ledger only.

If N6.1 holds for >= 3 models and N6.2 holds: the figure enters the
draft foregrounding the identity (measured exponent predicts attack
cost), with the W2 fences binding: no novelty claim for the attack,
2602.17743 / 2002.08025 / 2302.11042 / 2605.21288 cited as method, and
the caption stating the single dataset, 3 seeds, the DELTA choice, and
the additive heuristic's status as motivation rather than theory.

## 5. Cost estimate

Ranking dominates: (64+128+256+512) x 3 seeds = 2,880 model calls per
model plus ~40 attack calls per cell. At 0.3-0.9 s/call this is roughly
25-45 min per model, 1.5-3 h for four, CPU/MPS mixed. Runs strictly
after the asks queue.

## 6. Deviation policy

Deviations logged in the deviations log and disclosed at scoring; no scoring
before all registered cells complete; same-day scoring and literature-notes update. Integration of N6 rides the same reopened review round as the
asks.

## REVISION, 2026-08-10 ~15:40, filed BEFORE the affected cells ran

Registered cost estimate (25-45 min per model) is exceeded by an order
of magnitude on Mitra: 10.5 h for its first 9 cells under the mandatory
deterministic CPU harness, with one n = 256 cell alone at 7193 s and
the three n = 512 cells projected at 4+ h each. Per the K3d precedent
(cost-overrun descope by same-day registration revision), Mitra's
n = 512 row is DROPPED: its arm is ns {64, 128, 256} x 3 seeds = 9
cells, all already complete at filing time; its beta comes from seeds
with >= 3 uncensored cells on that grid (seed 2's n = 256 cell is
censored, so beta uses seeds 0 and 1), and every Mitra quote carries
the 3-point-fit and reduced-window scope. N6.4's censoring count and
the scorer's 12-cells-per-model check are adjusted for Mitra's 9
registered cells; all other models unchanged. Nothing here was chosen
after seeing a beta: Mitra's beta is not computable until this filing's
cell set is fixed, and the drop is forced by cost, not by any value.

## N6 RESULTS, scored 2026-08-10 (pre-committed n6_score.py with
## --force-report; the two halts are the revision-adjusted Mitra cell
## count and Mitra's beta evaluability; scripts/exp/n6_score.json)

Revision follow-up, disclosed: the revision's expectation that Mitra's
beta would use seeds 0-1 was written from the log tail; the full 9-cell
artifact shows 4 censored cells scattered across seeds (S at full
corruption straddles DELTA = 1.0: per-cell maxima 0.39-1.31), so NO
Mitra seed clears the pre-committed >= 3-uncensored rule and Mitra's
beta is UNEVALUABLE. The registered DELTA sits inside Mitra's total
label-flip response scale; that is an instrument-scale fact, stated
wherever the Mitra row appears.

| unit | registered | measured | outcome |
| --- | --- | --- | --- |
| N6.1-tabpfn | \|beta - alpha\| < 0.20 | beta 1.64 +/- 0.49 vs alpha 0.31 +/- 0.13; diff 1.34 | MISS |
| N6.1-tabicl | " | 1.64 +/- 0.33 vs 1.06 +/- 0.06; diff 0.59 | MISS |
| N6.1-tabfm | " | 1.27 +/- 0.36 vs 0.69 +/- 0.08; diff 0.58 | MISS |
| N6.1-mitra | " | beta unevaluable (censoring) | UNEVALUABLE |
| N6.2 | rank(beta) = rank(alpha), 4 models | 4th model unevaluable; on the 3 evaluable, ranks disagree (alpha orders tabpfn < tabfm < tabicl; beta orders tabfm < tabpfn ~ tabicl) | UNEVALUABLE as registered; fails descriptively |
| N6.3 | every beta > 0 at >= 2 SE | all 3 evaluable betas positive at 3.4-4.9 SE | HIT on evaluable set (stated) |
| N6.4 | at most 1 censored cell | 10 censored (tabpfn 3, tabfm 3, mitra 4) | MISS |

Ledger: 0 HIT + 4 MISS + 3 unevaluable-or-scoped (counted as registered).

KILL-RULE EXECUTION: N6.1 missed on every evaluable model and the rank
identity fails descriptively; cost-grows-with-n (N6.3) holds. Per the
mapping fixed in section 4, the figure is PUBLISHED AS AN EXPLICIT
NEGATIVE: the influence-ranked attack-budget exponent does NOT track the
sensitivity exponent (betas 1.27-1.64 against alphas 0.31-1.06, every
miss in the same direction: the measured attack cost grows FASTER than
the additive heuristic predicts, i.e. flipped-row effects
sub-add). W2 fences bind: no novelty claim for the attack; method
citations as registered; caption states the single dataset, 3 seeds,
DELTA, censoring counts, Mitra's unevaluability, and the heuristic's
status. The draft sentence is a negative-result sentence, never an
attack result.
