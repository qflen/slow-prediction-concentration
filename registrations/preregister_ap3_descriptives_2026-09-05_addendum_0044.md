# AP3 addendum 1: further post hoc descriptives for the revision edits, registered before they are computed

Written 2026-09-06 (filing stamp at the end, from `date`). the 2026-09-06 decision record section 2
(AP3) and the 2026-09-06 decision record (M26, M41, M46, M49/M55, M50, M58 and section 4.3) require
numbers that exist in artifacts but in no table cell to be recomputed with the paper's own
conventions by a committed script, registered here as post hoc descriptives before they print, and
printed as the tool prints them. None is a unit; none enters the Holm family unless it prints a
signed t against 1/2 (the twins of (f) are checked against the family's list, not added by hand).
The two descriptives of the registration, (a) and (b), ran at 00:23 (runs/2026-09-06T0023_ap3-descriptives)
and are unchanged.

## The descriptives, with inputs and conventions

(c) The paired fingerprint deltas for Table 2's two delta rows (the decision record section 4.3):
    per block (mean-type alpha(Q_pair) on the margin scale; the exact supremum alpha(Q_pair_max) at
    k = n; mean-type alpha_p(Q_pair) on the probability scale), per dataset, the per-seed alpha
    difference, supported (fp off) minus shipped, mean and SE over the six seeds, on one machine from
    arms sharing draws and seeds: v2.5 mean type from t9l-arm0-inf-* against t9l-armA-inf-* (laptop);
    v2.5 supremum from ask2-exact-v25-higgs against a4c-exact-v25A-higgs and ask2-exact-v25-magic
    against ask2-exact-v25A-magic (laptop); v3 higgs mean type from rh-v3-inf-higgs against
    rh-v3A-inf-higgs (platform); v3 magic mean type from k12-magic-tabpfn3-B against
    v3defp-armA-inf-magic (laptop); v3 supremum from rh-v3-exact-* against rh-v3A-exact-* (platform).
    Where a pair's arms sit on different machines the cell is a dash. The convention: the negated
    per-seed OLS slope of log stat on log n over 64 to 512 (ns_full of each arm), per seed, then the
    paired difference. Reading: the direction (positive on every statistic) and whether the crossing
    of 1/2 holds on the mean type only; the t is against zero; not in the Holm family.
(d) The Mitra matched-window harness slope for the notes to Table 4 (M46): the deterministic
    harness arm ask4-mitra-higgs-var (or the arm the Table 4 Mitra higgs row cites, read from S10)
    fitted over its 64, 128 and 256 cells by the K10 slope (OLS of log sd_mean on log n over the
    unconfounded cells), with the three levels, beside the vendor stack's 64 to 256 levels
    (ve-mitravs-higgs) and the harness arm's full 64 to 1024 slope.
(e) The duplicate-feature-row share per strip dataset (M49/M55): from the pipeline's own loaded
    frames (scripts/exp/_loaders.py, the Appendix B.3 rule: OpenML id, missing-value rows dropped,
    higgs under its cap), the share of rows whose feature vector equals another row's, and the share
    of those in groups with conflicting labels, per dataset, by a committed script; jm1's share is
    the X of M49/M55's replacement sentence.
(f) The four probability-scale twin t values of the notes to Table 11 (M26): from
    ask2-exact-v25-higgs and ask2-exact-v25-magic (k = 32 to k = n on Q_pair_max_p and Q_pair_p), the
    per-seed OLS over 64 to 512, mean and SE over six seeds, t against 1/2; and whether
    mult_score.py's family carries the four cuts.
(g) The 5-NN mean-type SEs and the eight pair gaps of Appendix F (M41): from the kn-refit
    artifacts (kn_refit_higgs.json, kn_refit_magic.json) the per-seed alpha(Q_pair) of the 5-NN at
    k = n with its SE; the gaps between Table 11's v2.5 k = n cells and the 5-NN cells in pooled SE
    (the root of the summed squared SEs).
(h) The pins of Appendix B.3 (M50): torch's version in each laptop venv (pip show torch), and
    the v3 checkpoint's parameter count by state-dict count, labelled as such.
(i) The absolute levels of the notes to Table 5 (M58): sd_mean at 1024, 8192, 16,384 and
    32,768 rows from the disjoint artifacts of v2.5 (runs/2026-08-22T1837_dh-v25-higgs) and refit
    logistic regression (runs/2026-08-22T1648_dh-logreg-higgs), three decimals.

Output: scripts/exp/ap3_descriptives_addendum.json and .log (a second manifest,
runs/<stamp>_ap3-descriptives-addendum), by scripts/exp/ap3_addendum.py, committed before it runs;
every value printed in the results record before it enters a edit.

## Filing stamp

Filed 2026-09-06T00:44:22 local time (appended by `date` at filing; the file's stat carries the same second).
