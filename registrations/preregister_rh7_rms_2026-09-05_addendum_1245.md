
## Pre-cell addendum, 2026-09-05 (addendum 2, A10): the platform's k = 32 twins of the two shipped v2.5 rows

Written before any cell of the two arms below ran. Rule (d) printed the
shipped v2.5 higgs and magic reruns (R1, R2) as their own Table 11 rows
because their k = n exponents do not round to the stored rows' digits;
those rows need k = 32 cells from the same platform rather than a dash.

Arms (both on the platform, instance 2's GPU; the protocol of t9l-arm0-inf-higgs
and t9l-arm0-inf-magic: shipped v2.5 default checkpoint, k = 32, scheme B
position-clean, n in {64, 128, 256, 512}, seeds 0 to 5, 50 queries, fp32,
TF32 off, deterministic algorithms; tags rh-v25-inf-higgs, rh-v25-inf-magic;
scorer rh_inf_score.py batch rh7, committed before the first cell).

Units, one per arm:
- G17: on the platform, the paired delta alpha_exact(Q_pair_max) minus
  alpha_k32(Q_pair_max) for shipped v2.5 on higgs (R1 against
  rh-v25-inf-higgs, full window 64 to 512) has the stored row's sign
  (negative: the stored row reads 0.38 at k = 32 and 0.06 at k = n).
  Prior 0.90 HIT.
- G18: the same for shipped v2.5 on magic (R2 against rh-v25-inf-magic;
  stored 0.30 at k = 32, 0.03 at k = n; negative). Prior 0.95 HIT.
Descriptive, not units: the platform z of each twin against its laptop
production arm (t9l-arm0-inf-*), printed for the platform paragraph.
Cells print in Table 11's rerun rows' k = 32 columns, marked p. If an arm
cannot run before the close, the cell prints the dash and Table 11's
caption defines the dash as "not run on the platform".
