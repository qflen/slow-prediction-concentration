# Pre-registration RH4b: Mitra on higgs at the exact supremum, the whole 64 to 256 window on the laptop's CPU (conditional)

Moved into its own file 2026-09-05 from the addendum appended to preregister_rh4_tabfm_mitra_2026-09-05.md at 16:45, so that RH4's file keeps the hash the instances echoed before its arms ran (1258effd...); the text below is that addendum unchanged. It references RH4's units F6a, F6b and F7 and their priors.

## Conditional addendum, 2026-09-05 (addendum 3, A18): completing F6 on the laptop's CPU

Written before any cell of this arm ran; it runs only if we decide to run it. The instance arm
rh-mitra-exact-higgs was stopped at 4 h by the queue script's timeout (14400 s against this
file's 6 h arm cap) with 64 and 128 complete and four of six seeds at 256; it stays in S11 as
the first attempt, scored on its complete cells (F6a, F6b, F7 missed).

Arm: rh-mitra-exact-higgs-laptop, Mitra on higgs at k = n with stored matrices, the whole grid
n in {64, 128, 256}, seeds 0 to 5, 50 queries, deterministic harness, on the laptop's CPU (mex1's
machine, the machine of every other Mitra cell in Table 11; about 3.5 h), timeout 21600 s (the
registered 6 h arm cap). Runner: scripts/exp/run_rh4_mitra_laptop.sh. Scorer: rh_inf_score.py batch
rh4b, committed with this addendum.

Units, the same predictions as F6a, F6b and F7, over the whole window 64 to 256:
- F6a-L: alpha(Q_pair_max) at k = n below 1/2 at 3 SE (prior .45 HIT).
- F6b-L: k-invariance, |alpha_exact(Q_pair) - alpha_k32(Q_pair)| <= 0.05 against the laptop's own
  k13-mitra-higgs-merged arm on the same window (prior .70 HIT).
- F7-L: the arm complete (18 rows, k = n on every row, matrices reproduce the JSON at 1e-6; prior .85).
If it runs, Table 2's Mitra exact-supremum higgs cell and Table 11's Mitra higgs row become laptop
cells over 64 to 256, unmarked, both k = 32 columns recomputed on that window, and the cap clause
leaves both captions.
