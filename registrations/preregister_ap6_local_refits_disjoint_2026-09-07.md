# Pre-registration AP6: the local refits on the disjoint higgs draws (sqrt(n)-NN, XGBoost and 5-NN), 1024 to 32,768 rows, the spread instrument's protocol (the 2026-09-06 registrations, arm 6; the 2026-09-07 revision, item 1)

Date 2026-09-07 (filing stamp at the end of this file, from `date`; the file's
stat gives the second). Status: registered before any cell runs. Author:
the authors, executing item 1 of the 2026-09-07 schedule. Critique item answered: the 2026-09-05 review
R1 finding 2, verified ("No local refit exists on the disjoint draw the
abstract quotes"; fix demanded: "if a refit comparison on the disjoint draw
is wanted, run sqrt(n)-NN and XGBoost on it"). The gap: the paper's headline
comparison of the checkpoints against the local refits exists only on the
shipped window (Tables 1 and 4, 64 to 1024 rows); on the disjoint higgs draws
the only anchor is logistic regression (Table 5), and the reframed abstract's
clause "five of six flatter than the sqrt(n)-NN and XGBoost refits" is a
shipped-window statement on a window the disjoint record does not cover.

Governing protocols, unchanged: preregister_c9_disjoint_higgs_2026-08-22.md
arm DH (the disjoint draw: draw r uses default_rng(10_000 + r) over the rows
unused by draws 0 to r - 1 of the 3,440,379-row pool, one class-balance
redraw; scripts/exp/_draws.py draw_disjoint_supports; one n per invocation;
R = 48 to 8192, 24 at 16,384, 16 at 32,768; the 50 queries are the first 50
held-out rows); preregister_c8_classical_spread_2026-08-22.md arm CA (the
classical spread anchors through variance_vs_n.py --model classical: knnsqrt
built inline as StandardScaler + KNeighborsClassifier(n_neighbors =
round(sqrt(n))), xgb and knn through influence_decay_refit.build, that is
XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1,
random_state=0, n_jobs=1) and StandardScaler + KNeighborsClassifier(5), the
build seed 0 fixed across draws); preregister_k10_variance_2026-08-03.md (the
K10 statistic: per-query SD of the predicted probability across the R
supports, its mean over queries, OLS of log SD on log n);
preregister_k10b_tabpfn_2026-08-04.md (the order floor from 8 seeded
permutations of draw 0's support, rng 77_000 + j; a cell is unconfounded at
V >= 3F); preregister_rh5_logreg_c1e6_higgs_2026-09-05.md (the precedent for a
laptop refit on the disjoint draws: order-invariant refits, no platform line,
support indices asserted equal to the stored arm's per cell, halt on
inequality).

## Protocol (fixed now)

| arm | tag | runner and flags | machine | grid and R |
|---|---|---|---|---|
| K | ap-knnsqrt-dh-higgs | variance_vs_n.py --model classical --classical knnsqrt --dataset higgs_full --disjoint --ns <n> --reps <R> --order-reps 8 --n-query 50 (--store-probs is implied by --disjoint), one n per invocation | laptop CPU | 64, 128, 256, 512, 1024, 2048, 4096, 8192 at R = 48; 16,384 at R = 24; 32,768 at R = 16 (arm DH's schedule) |
| X | ap-xgb-dh-higgs | the same with --classical xgb | laptop CPU | the same |
| N | ap-knn5-dh-higgs | the same with --classical knn (5-NN; the schedule's "if it is free" arm: priced at seconds per cell from the stored CA arm, so it runs) | laptop CPU | the same |

R at each n equals arm DH's (the registered v2.5 grid: 48 to 8192, 24 at
16,384, 16 at 32,768), so every stored disjoint arm's draws at n are the first
R' <= R draws of this arm's (v3, TabICLv2, TabFM and Mitra: 24 to 16,384 and
16 at 32,768; v1: 48, 24, 16; logistic regression: 48 to 32,768 and 24 at
65,536). Draw r depends only on the seed 10_000 + r, the pool and the draws
before it, so the supports EQUAL the stored arms' at every shared draw index
by construction. The scorer asserts equality of the support indices against
scripts/exp/dh_v25_higgs.json at every n (the MA rule; halt on inequality)
and prefix equality against every checkpoint artifact it pairs with (halt on
inequality). The 64 to 512 cells are descriptive (the 64 to 1024 row of Table
5 for these refits; they cost seconds); the registered windows start at 1024.
Order reps 8 at every n: the refits are order-invariant up to float ties, the
floors are expected at zero and every cell unconfounded (a confounded cell
prints "conf." under Table 1's definition and leaves the fit, as everywhere).

Machine: the laptop's CPU, as RH5: order-invariant scikit-learn and xgboost
refits taking seconds to tens of seconds per cell, and every other refit row
of Tables 1, 4 and 5 was computed on this machine, so the rows carry no
platform line. The pairings with the platform checkpoints (v3, TabICLv2,
TabFM, v1 on the 2026-09 platforms; v2.5, Mitra and logistic regression on
the laptop) pair arms that ran on different machines: the pairing is by draw,
the refit being deterministic to float precision and order-invariant, as the
AP2 accuracy pairings are, and the sentence that prints such a pair says so
and prints the platform's gate distance (8.5e-4 to 3.2e-3 relative on a level,
about 0.001 on a slope) beside the interval it reads (the decision record A3).

Queue: scripts/exp/run_ap6.sh (echoes this file's sha256 and GIT_HEAD before
the first cell; timeout 600 s per cell, equal to the cap below; merges cells
by n as run_dh.sh's dh_merge does; manifests each arm through
make_run_manifest.py as runs/<stamp>_<tag>). Scorer: scripts/exp/rh_spread_score.py,
the three ARMS entries and the paired unit kind flatter_set, committed in the
same commit as this file, before any cell; scripts/exp/rh_ledger.py gains the
AP6 line in that commit. Outputs scripts/exp/ap_knnsqrt_dh_higgs.json,
ap_xgb_dh_higgs.json, ap_knn5_dh_higgs.json with their logs.

## Statistics (fixed now)

Per arm and window: the K10 slope over the unconfounded cells (V >= 3F) of
the window, the support-resampled 95 percent interval (B = 10^4,
default_rng(0), percentile; paired draw-index resampling where R is constant
across the window's cells and independent per-cell resampling where R differs,
the DH convention), P(attain), the query-resampled interval (descriptive),
the levels at the window's ends and the per-octave local slopes. Windows:
64 to 1024 (descriptive), 1024 to 8192, 1024 to 16,384 (the registered
window), 1024 to 32,768, and the full grid for the floor check.

The paired comparison against the checkpoints (unit kind flatter_set): for
each refit and each of the six checkpoints' stored disjoint arms (v2.5
scripts/exp/dh_v25_higgs.json; v3 scripts/exp/rh_v3_dh_higgs.json; TabICLv2
scripts/exp/rh_tabicl_dh_higgs.json; TabFM scripts/exp/rh_tabfm_dh_higgs.json;
v1 scripts/exp/rh_v1_dh_higgs.json; Mitra scripts/exp/dh_mitra_higgs.json), on
the window 1024 to 16,384 (1024 to 8192 for Mitra, whose grid ends at the
package's 8192-row support cap), over the cells unconfounded in both arms:
per cell the shared draws are the first R_c = min(R_refit, R_checkpoint)
draws, their support indices asserted equal (halt otherwise); the paired
difference of slopes, checkpoint minus refit, is computed on the shared draws
(a positive difference means the checkpoint is flatter), and its 95 percent
interval by resampling the SAME draw indices for both arms within a cell,
independently across cells (B = 10^4, default_rng(0)). A checkpoint is
FLATTER than the refit when that interval lies entirely above zero, LEVEL
when it contains zero, STEEPER when it lies entirely below. The pooled-SE
distance, the difference over sqrt(SE_c^2 + SE_r^2) with each SE the
bootstrap SD of that arm's slope on the shared draws, prints beside the
interval as a descriptive, as does the difference of the two arms' printed
slopes (each on its own R). The 1024 to 32,768 pairings print as descriptives
for the five checkpoints with a 32,768 cell.

## Predictions (honest priors, decided now; 12 units)

Vocabulary as Appendix S: short = point estimate above -1/2; resolved =
interval on one side of -1/2; at the bar = interval contains -1/2; attains =
point estimate at or below -1/2. Priors from the stored shipped-draw arms on
overlapping draws (runs/2026-08-22T0514_ca-knnsqrt-higgs: -0.273 over 64 to
1024 and -0.303 over 1024 to 8192; ca-xgb-higgs: -0.241 and -0.408;
ca-knn-higgs: -0.02 and -0.04) and the arithmetic Section 4.1 gives (a rule
averaging k = sqrt(n) labels sees its spread fall near n^-1/4; a rule
averaging a fixed number of labels sees no decay from the label average), and
from Table 5's checkpoint rows on the same draws (v2.5 -0.082, v3 -0.141,
TabICLv2 -0.100, TabFM -0.122 and v1 -0.409 over 1024 to 16,384; Mitra
-0.428 over 1024 to 8192).

- K1: sqrt(n)-NN short over 1024 to 16,384 (0.95).
- K2: sqrt(n)-NN resolved short over 1024 to 16,384, the interval entirely
  above -1/2 (0.90; expected near -0.30).
- K3: sqrt(n)-NN short over 1024 to 32,768 (0.95; unevaluable if the 32,768
  cell does not run).
- K4: the set of checkpoints flatter than sqrt(n)-NN (paired interval above
  zero) is exactly {v2.5, v3, TabICLv2, TabFM}; v1 and Mitra are not flatter
  (0.70; the four accelerator checkpoints read -0.08 to -0.14 on the window,
  v1 -0.41 and Mitra -0.43, both steeper than the expected -0.30).
- X1: XGBoost short over 1024 to 16,384 (0.70; the overlapping extension read
  -0.41 and steepened from -0.24 in the shipped window).
- X2: XGBoost resolved short over 1024 to 16,384 (0.55).
- X3: XGBoost short over 1024 to 32,768 (0.65; unevaluable if not run).
- X4: the set of checkpoints flatter than XGBoost is exactly {v2.5, v3,
  TabICLv2, TabFM} (0.55; v1 and Mitra sit near XGBoost's expected slope and
  are predicted LEVEL, which is the branch the prior counts as a hit; either
  of them FLATTER or STEEPER is a miss).
- N1: 5-NN short over 1024 to 16,384 (0.95; expected near flat).
- N2: 5-NN resolved short over 1024 to 16,384 (0.95).
- N3: 5-NN short over 1024 to 32,768 (0.95; unevaluable if not run).
- N4: no checkpoint is flatter than 5-NN with the paired interval above zero,
  the set is empty (0.80; v2.5 at -0.08 against an expected -0.03 is the
  closest pair).

Descriptives: the 64 to 1024 and 1024 to 8192 windows per refit; the 1024 to
32,768 pairings; every pair's difference, interval and pooled-SE distance; the
level ratios, refit over checkpoint, at 1024, 16,384 and 32,768; floors and
spread-to-floor ratios per cell.

## Outcome mapping, binding wording (decided now)

Either branch: Table 5 gains four rows per refit ("sqrt(n)-NN (refit)",
"XGBoost (refit)", "5-NN (refit)") at the windows 64 to 1024, 1024 to 8192,
1024 to 16,384 and 1024 to 32,768 with slope, support interval and R,
unmarked (laptop); the notes to Table 5 gain one sentence with each refit's
long-window slope and interval and the paired result (which checkpoints are
flatter, with the paired difference and its interval for the closest pair,
and the machine sentence of the decision record A3 for the platform
checkpoints); the three tags enter Table 5's runref list and S10's rows for
Table 5 and Section 4.1; S11 gains the record paragraph (units, cells,
floors, the pairings); the ledger totals are recomputed by rh_ledger.py and
printed in Appendix K, S9 and S12. No count is typed by hand.

K1, K2, X1 and X2 HIT (the expected branch): Section 4.1's "Past the shipped
window" paragraph gains one sentence in the mechanical form, the numbers from
the scorer: "The sqrt(n)-NN and XGBoost refits on the same draws read $-K$
$[K_lo, K_hi]$ and $-X$ $[X_lo, X_hi]$ over $1024$--$16{,}384$, short of the
rate; <count> of the six checkpoints (<names>) are flatter than both with the
paired interval above zero, and <names> are not." The paper-voice version
is drafted in the drafting note as section 1.11. main.tex's abstract is not touched
by this arm; the reframed draft (the reframed draft) scopes the abstract's
refit clause to the windows measured: the shipped-window count from Tables 1
and 4 and the disjoint-window count from this arm, both printed as scored.
K4 or X4 MISS: the sentence prints the measured set, whatever it is. K2 or X2
MISS with the interval containing -1/2: the sentence says "at the bar" for
that refit and prints the interval.

K1 or X1 MISS (a local refit attains at the point on the disjoint draws;
where its interval lies below -1/2 the attainment is resolved): the paper says
that the local refit reaches the rate on the disjoint draws where the
checkpoints do not. Section 4.1's closing sentence, "a consistent local
learner (Nagler's Theorem 5.4) would be short in just this way, as the
nonparametric refits are", loses its last clause for that refit (mechanical
form: "as the sqrt(n)-NN refit is; XGBoost reaches the rate on the disjoint
draws over $1024$--$16{,}384$", or the measured form); the conclusion's
"flatter than the local refits" gains "one of which reaches the rate there";
the reframed abstract's clause reads "flatter than the local refits, one of
which reaches the rate on the disjoint draws" with the measured count. Nothing
in the Holm family changes (spread units are not exponent cuts). The N units
print as descriptive rows in Table 5 either way; a MISS of N4 (a checkpoint
flatter than 5-NN) prints in the notes as measured.

## Cost cap and deviation policy

Priced from the stored arms: the DH logistic-regression cells took under 1 s
each on the laptop at R = 48; the CA XGBoost cells 0 to 4 s at R = 48 with
eight floor fits, to 8192; the sqrt(n)-NN and 5-NN cells under 1 s. Cap: 600
s per cell (the queue's timeout), 30 min per arm; a capped or failed cell ends
the arm at the last completed n, disclosed, and the arm is scored on its
completed cells with the window stated (K3, X3, N3 unevaluable if the 32,768
cell is not run). No scoring before all three arms' registered cells exist or
the cap fires (the scorer withholds an arm without a run directory). A
same-draws inequality halts the arm unscored. An instance is not used: nothing here
is faster on an instance than on the laptop.

## Filing stamp

Filed 2026-09-07T00:49:20 local time (this line appended by `date` at filing; the file's stat carries the same second). No cell of this registration has run at this time.
