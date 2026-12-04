# Pre-registration: T6-0 free diagnostics (link-function audit + extremity Spearman)

Date 2026-08-05. Status: registered before the analysis runs. Pure
analysis over stored artifacts; ZERO model calls. Inputs: the T9 ladder's
arm-0 cells (preregister_t9_ladder_2026-08-05.md), which store per-query
base margins/probabilities and per-deleted-row influence with deletion
indices (commit 606e150). The analysis runs only after arm-0's registered
cell counts complete on both datasets. Sources: the draft Arm
T6-0; the candidate record (W5 fences); the report, arm 3.

## 1. T6-0a: link-function audit of clue e

Clue e is the scale-and-window interaction: probability-scale exponents
exceed margin-scale exponents (arm-0 will re-measure; the MPS K13 values
recomputed today: higgs full-window alpha(Q_mean) 0.176 vs alpha(Q_mean_p)
0.259; magic 0.293 vs 0.480). Since p = sigmoid(m), first order gives
|dp| = sigma'(m)|dm| with sigma'(m) = p(1-p), so the p-vs-margin exponent
gap could be pure accounting: if the base margins grow with n, E[p(1-p)]
falls with n, and alpha_p = alpha_m + gamma with
gamma = -d log E_q[p_q(1-p_q)] / d log n.

Procedure (per dataset, arm-0, extended window, both from the same cells):
1. Per cell, J = mean over the 50 stored base_p of p(1-p).
2. Per seed, gamma = -OLS slope of log J on log n (6 seeds, SE as usual).
3. Per seed, delta = alpha(Q_mean_p) - alpha(Q_mean) from the same cells.
4. Identity statistic: r = delta - gamma per seed; mean and SE over seeds.
5. Secondary (descriptive): per-cell OLS of log(Q_mean_p/Q_mean) on log J;
   slope 1 is the first-order identity's per-cell form.

Registered outcomes (kill verbatim from the draft: "the
p-minus-margin slope gap is an accounting identity"):
- IDENTITY (clue e exits the explanandum): |mean r| < 2 SE(r) on BOTH
  datasets. Draft consequence: the scale-and-window passage gains one
  sentence stating the gap is the link-function identity, and clue e is
  struck from the open-mechanism list in the negative section.
- SHARPENED (clue e survives): mean r > 2 SE on either dataset. Draft
  consequence: the residual (delta minus gamma) is the real scale
  phenomenon, quoted with its SE.
- Prior: identity 55 percent.

## 2. T6-0b: per-row influence vs marginal extremity

Data per arm-0 cell: row_influence (mean over queries of the scheme-B
per-row deletion effect, margin scale; _p twin), row_indices (indices into
the cell's support), and the support itself reconstructed exactly from
the stored rng chain (si = default_rng(seed).choice(len(Xtr), n, False);
verified against stored base stats before use).

Procedure (per cell): extremity_i = max over features of |z_if|, z-scored
per feature on the cell's own support (mean/std, ddof=1). Spearman rho
between extremity_i and row_influence_i over the k=32 deleted rows.
Aggregate: mean rho over the 36 cells per dataset (margin scale primary,
p-scale secondary), SE = std(ddof=1)/sqrt(cells).

Registered predictions (directional, verbatim from the draft
"positive, strongest for v2.5-higgs"):
- P-b1: mean rho > 0 with mean > 2 SE, higgs. Prior 60 percent.
- P-b2: mean rho higgs > mean rho magic. Prior 55 percent.
- Kill (verbatim: "no positive extremity correlation"): P-b1 fails ->
  the extreme-tail/worst-feature leg of W5/T6 loses its per-row support
  on v2.5; recorded in the literature notes against W5; the third-dataset fork's
  motivation weakens and says so.

Draft consequence if P-b1 hits: one sentence in the order/floors
discussion tying per-row influence to marginal extremity (with the W5
fence: two datasets, no predictor claim; Herre FDR bar cited).

## 3. Multiplicity honesty

Two datasets x two scales are reported in full; the margin scale is
primary (the instrument's primary throughout the draft); no pooling
across datasets; misses enter the ledger like hits.

## 4. Cost

Minutes of numpy on stored artifacts; no model calls; runs on the side
while later ladder arms compute (does not contend for the model queue).

---

## RESULTS, scored 2026-08-05 (runs/2026-08-05T0452_t6-0-diagnostics; inputs
arm-0 ladder cells at registered counts 36+36; rng-chain verification passed
on every cell; analysis tool committed c53d1d5 before scoring)

| unit | value | outcome |
| --- | --- | --- |
| 0a higgs: mean r (SE) | +0.012 (0.002) | above 2 SE |
| 0a magic: mean r (SE) | +0.021 (0.011) | within 2 SE |
| 0a verdict (identity / sharpened) | SHARPENED (higgs residual resolvable) | clue e survives, 7-9x smaller |
| 0b higgs: mean rho (SE) margin | +0.009 (0.033) | P-b1: MISS (KILL FIRED) |
| 0b magic: mean rho (SE) margin | -0.025 (0.030) | noise-level |
| 0b higgs > magic | +0.009 > -0.025 | P-b2: HIT (vacuous; both noise) |

Detail (registered decomposition): higgs gamma = +0.071 vs delta = +0.083
(link term accounts for 86 percent of the p-minus-margin exponent gap);
magic gamma = +0.166 vs delta = +0.187 (89 percent); per-cell slope of
log(Q_mean_p/Q_mean) on log J: +1.07 higgs, +1.02 magic (first-order
identity form almost exact). p-scale extremity Spearman twins: +0.019
(0.033) higgs, -0.024 (0.032) magic (same conclusion).

Outcome execution:
- 0a SHARPENED branch: the draft's scale-interaction passage gains the
  decomposition sentence; the residual scale phenomenon is +0.012 (0.002)
  on higgs and +0.021 (0.011) on magic, quoted with SEs; the bulk of the
  gap is the sigmoid link term (E_q[p(1-p)] falls with n as margins grow).
- 0b KILL executed: no positive extremity correlation on v2.5, either
  dataset, either scale. The extreme-tail/worst-feature leg of W5/T6
  loses its per-row support on v2.5; recorded against W5 in the literature notes
  same-day; the third-dataset fork's motivation weakens accordingly.
  P-b2's hit is reported as vacuous (both correlations at noise level).
- Ledger: 0a sharpened (informative either way per registration); P-b1
  MISS; P-b2 HIT (vacuous). One registered kill fired.
