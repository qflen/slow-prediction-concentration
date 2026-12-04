# Addendum 1 to preregister_rebuttal_2026-11-06.md (2026-11-06, before any R1 or R2 fit)

Found during the runner smoke test on wilt at n = 64. The smoke test only checked the logreg sanity gate, which passed with max |dp| = 1.2e-15. No RF-MC or HGB-es result was produced or inspected.

HGB-es cannot fit when a support's minority class has fewer than 2 rows, because its internal validation split is stratified. For such a support only, HGB is fitted with early_stopping=False and max_iter=100, and the support is flagged.

The R1 output records the number of flagged supports per dataset and size. P1a and P1b are evaluated as registered and, as a sensitivity check, again excluding every dataset with any flagged support. Both versions are reported.
