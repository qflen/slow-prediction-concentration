# AP1 addendum 1 (pre-cell): the rules of the 2026-09-06 decision record applied to the vendor-default registration

Written 2026-09-06 (filing stamp at the end, from `date`) after reading the 2026-09-06 decision record
(our pre-read, file mtime 2026-09-05, which predates the registration's filing) and BEFORE ANY AP1 CELL: at this time the five instances are still building their
environments and no AP1 queue has started (the queue logs, when they exist, echo this file's hash
beside the registration's). The registration file itself is unchanged (its hash stands); this
addendum tightens, adds and states, never loosens. Everything in the registration not named here
stands as written.

## 1. Units tightened or added (the 2026-09-06 decision record section 1 rule 2 and section 2, AP1)

- V1b, V2b, V3b, V4b: the band on the paired slope difference is |slope(vendor) - slope(single
  estimator, same window)| < 0.05, not 0.10; the scorer prints the registration's 0.10 reading
  beside it as a descriptive. Priors at 0.05: V1b 0.55, V2b 0.50, V3b 0.50, V4b 0.45 (the v2.5
  ensemble precedent moved higgs by 0.025 and magic by 0.006, Table 4; eight and thirty-two
  shuffled views are a larger change of configuration than eight seeded estimators).
- V1a', V2a', V3a', V4a' (new): the vendor-default fit is short with its support interval entirely
  above -1/2 (resolved short). Priors: V1a' 0.85 (the single estimator's higgs interval is
  [-0.31, -0.24], Table 1), V2a' 0.70 (magic [-0.45, -0.30]), V3a' 0.80 (TabFM higgs [-0.16, -0.08]),
  V4a' 0.55 (TabFM magic [-0.47, -0.40]).
- V1e, V2e, V3e, V4e (new): the level ratio at n = 1024, the vendor default's sd_mean over the
  single-estimator arm's at the same n and the same supports. Averaging m independent views would
  give about 1/sqrt(m): 0.35 for eight, 0.18 for thirty-two; the views are correlated through the
  shared support, so the ratio sits above that. Bands: TabICLv2 (V1e, V2e) inside (0.15, 0.95),
  prior 0.75; TabFM (V3e, V4e) inside (0.10, 0.95), prior 0.70. A ratio above 1 is a miss on every
  arm (the averaging argument forbids it), never absorbed.
- V10b', V10d' (new, conditional with V10): |alpha_vd(Q_pair) - alpha_single(Q_pair)| <= 1.5 pooled
  SE against the single-estimator MPS arm (k11-magic-tabicl, k11-magic-tabfm), priors 0.55 each; the
  registration's 0.15 band (V10b, V10d) prints beside them. The V10 arms store their deletion
  matrices (--store-matrix) so the RMS exponent prints; their cuts with a signed t against 1/2 enter
  the Holm family through mult_score.py's groups at the program's close, the count recomputed by the
  tool and never edited by hand (the 2026-09-05 decision record A9).
- V7d, V8d (new): Mitra's package default has fine-tuning ON (MitraClassifier fine_tune=True, a
  training step on the support). A third accuracy arm per dataset, ap-mitra-acc-<dataset>-ft
  (accuracy_vs_n.py --vendor-stack --fine-tune: the seeded vendor inference stack with the package's
  fine-tuning left on, a fresh classifier per cell, the global RNGs seeded to the cell's seed), on
  the same draws and queries as V7 and V8, instance CPU, cap 7200 s. Unit: the mean paired accuracy
  difference (fine-tuning on minus the harness) over the thirty cells inside [-0.01, +0.05] (prior
  0.55; a few fine-tuning steps on 64 to 1024 rows may gain a point or two, and a loss below -0.01 or
  a gain above +0.05 is the informative miss). The step count and learning rate are the package's
  defaults; the record prints them from the installed package's signature, not from a reading of the
  source.

## 2. Gates and fallbacks stated before the cells

- TabFM at 32 bfloat16 views may fail the 1e-6 repeat-determinism gate. If it does, the runner
  switches to the arm VE protocol before any cell: the global generators (torch, numpy) are seeded to
  the draw's seed (10_000 + r; 77_000 + j for the floor permutations) before every fit, the gate is
  run again at 1e-6, and the arm halts if it still fails. Every row records whether per-draw seeding
  was used (per_draw_seeding). The floor rule (V >= 3F) is unchanged; the units above stand.
- The memory gate at 16,384 (eight TabICLv2 views, thirty-two TabFM views multiply the context
  batch): an out-of-memory failure or the 7200 s per-cell cap ends the disjoint arm at the last
  completed n. What prints: the arm's window ends there, marked with Table 1's dagger convention
  (the dagger defined in the caption as "to <n>", the reason printed as memory or the cap), and the
  long-window units (V5a, V6a) are unevaluable with the cause named; V6a' (short over 1024-8192)
  scores in that case, as registered.

## 3. Caps in seconds, equal to the queues' timeouts (rule 1)

Shipped-window spread arms 5400 s each (the registration's 90 min); disjoint cells 7200 s (2 h);
V7, V8 and the new V7d, V8d arms 7200 s each; V9 cells 10800 s with an arm cap of 28800 s (8 h,
enforced by the queue before each cell); V10a 10800 s; V10b 21600 s. A capped arm is scored on its
completed cells with the window stated.

## 4. Printing (rule 5 and section 2, as decided)

Table 4's vendor-default block gains the rows, marked p; Table 1 keeps the single-estimator rows as
the production record with one caption clause pointing at the block; Section 4.1's vendor-default
sentence takes the M46 form now and becomes the four-family sentence in the revision only when all four
families have a vendor-default spread arm; the title's "shipped" is not touched by this program.
Every miss prints in place; the ledger from rh_ledger.py; S10 rows and S11 records for every tag;
the platform paragraph names the driver set of the hosts used.

## 5. Scorer entries committed with this addendum

rh_spread_score.py: the near_arm tolerance 0.05, the resolved_up units (a'), the level_ratio units
(e); rh_inf_score.py batch ap1: the alpha_near_se units (V10b', V10d') and the V10 matrix directories;
ap_acc_score.py: V7d, V8d; accuracy_vs_n.py --fine-tune; variance_vs_n.py's per-draw seeding fallback;
run_ap1.sh: the ft configuration, --store-matrix on V10, and the echo of this file's hash and of the
registration-plus-addendum hash before the first cell.

## Filing stamp

Filed 2026-09-06T00:44:22 local time (appended by `date` at filing; the file's stat carries the same second).
