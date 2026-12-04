# Pre-registration: A4(a), the exact-supremum (k = n) classical calibration, logistic regression and 5-NN on higgs and magic

Date 2026-09-04. Status: registered before any cell runs. Author: the authors, executing
the 2026-09-04 decision record item A4(a) (the critique's weakness 3:
the k = n collapse of the foundation models' supremum-type exponent has no
classical calibration) and the gamma anchors of the 2026-09-04 comparator record
section (c). Wall-clock stated in the 2026-09-04 run record before launch: under
five minutes CPU. The critique is reopened in any case; this arm's
integration is part of that round.

## Protocol (fixed now)

Runner: scripts/exp/influence_decay_refit.py, UNCHANGED. Models: logreg
(sklearn LogisticRegression, lbfgs, max_iter 2000, StandardScaler; the
convex reference) and knn (5-NN on StandardScaler; the fixed-k local
anchor of the R1b registration). Datasets: higgs (the production loader,
50,000-row cap, 40,000 training rows) and magic. Grid: n in {64, 128, 256,
512}, seeds 0-5, 50 clean-correct queries per cell (the runner's own
selection, as in every deletion arm), k = 512 on the command line, which
the runner clamps to kk = min(k, n) = n at every cell: the exact supremum
over all n single-row deletions, one refit per deletion. Both scales are
stored (the runner records the probability-scale twins with the _p
suffix). Refits are order-invariant, so no position-clean scheme applies.
Seeds, supports and query pools follow the runner's rng stream exactly as
the k = 32 reference arms did (support draw, then pool, then the deletion
subset), so seed s sees identical supports and queries in both arms and
the exact-versus-sampled contrast is paired, as in ask2_score.py.

Reference (k = 32) arms, existing: runs/2026-08-03T1030_k7-refit-reference
(logreg, higgs), runs/2026-08-03T1459_k11-magic-refit (logreg, magic),
runs/2026-08-04T1144_r1b-refit-knn-rf (knn, both datasets).

Outputs: scripts/exp/kn_refit_higgs.json and kn_refit_magic.json (with
logs), manifested as runs/<stamp>_kn-refit-higgs and kn-refit-magic.
Scorer: scripts/exp/kn_refit_score.py, committed with this file before
any cell. Queue: scripts/exp/run_a4.sh, which echoes this file's sha256 at
launch.

## Statistics (fixed now; the project's standing conventions)

alpha = negated per-seed OLS slope of log(stat) on log(n) over the four
cells; mean and SE (std, ddof 1, over sqrt 6) over seeds; t = (alpha -
1/2)/SE; a cut classifies at |t| >= 3. Statistics: Q_pair_max
(supremum-type, the pair maximum), Q_pair (mean-type), Q_max, Q_mean, on
both scales. Paired contrast per statistic: delta_s = alpha_exact_s -
alpha_sampled_s over seeds, mean and SE.

## Predictions (honest priors, decided now; 4 units)

- A1: logistic regression's alpha(Q_pair_max) at k = n lies in [0.85,
  1.35] on both datasets (its k = 32 values are 1.335 on higgs and 0.983
  on magic; a global parametric learner's single-row influence is O(1/n)
  for every row, so its supremum over n rows should decay near 1, with a
  maximum over more rows pulling the slope down somewhat). Prior 0.60.
- A2: 5-NN's alpha(Q_pair_max) at k = n classifies BELOW 1/2 at >= 3 SE on
  both datasets (a fixed-k local learner's worst single row moves a
  prediction by O(1) at every n; the R1b registration's signature was
  "alpha(Q_pair_max) near 0"). Prior 0.80.
- A3: mean-type k-invariance: |alpha_exact(Q_pair) - alpha_sampled(Q_pair)|
  <= 0.05 on all four model-dataset cells (the foundation-model reruns
  gave paired deltas at most 0.03). Prior 0.70.
- A4: 5-NN's alpha(Q_pair) at k = n lies in [0.80, 1.20] on both datasets
  (the mean single-row influence of a fixed-k local averager is O(1/n)
  exactly: k/n rows carry 1/k each). Prior 0.60.

## Outcome mapping, binding wording (decided now; either branch lands)

The k = n values enter the recomposed Table 2's exact-supremum column for
the logistic-regression row, and Appendix F gains one sentence with the
5-NN values (Table 2 carries no 5-NN row). COMPARATOR (c)'s signature test
gains its gamma calibration from A1 and A2.

- A1 HIT: Section 4.4's exact-supremum reading gains "refit logistic
  regression reads X and Y there, so the collapse of the foundation
  models' supremum-type exponents on magic is a property of the models,
  not of the statistic". A1 MISS on the low side (< 0.85): the same
  sentence reads "as does refit logistic regression, at X and Y: the
  collapse is partly the statistic's, a maximum over n rows of a
  heavy-tailed influence distribution", and the signature test of
  COMPARATOR (c) is reported as uncalibrated on the supremum side. A1 MISS
  on the high side (> 1.35): reported as measured; the sentence names the
  value.
- A2 HIT: the 5-NN anchor confirms gamma near 0 for a fixed-k local
  learner on this statistic; COMPARATOR (c) keeps its 5-NN calibration.
  A2 MISS: the fixed-k anchor's supremum decays on this statistic; the
  calibration is dropped and the miss reported where the signature is
  discussed.
- A3 HIT or MISS: reported in Table 10's caption sentence on
  k-invariance (which currently rests on the foundation-model reruns
  only); a miss names the cell and its delta.
- A4: reported in the Appendix F sentence.

## Cost cap and deviation policy

Cap: 15 minutes wall-clock for the four arms together (projected under
five). If the cap is exceeded, the completed cells are scored with the
denominator stated. Deviations are logged in the deviations log and disclosed
at scoring; no scoring before all 48 cells (2 models x 2 datasets x 4 n x
6 seeds) exist.
