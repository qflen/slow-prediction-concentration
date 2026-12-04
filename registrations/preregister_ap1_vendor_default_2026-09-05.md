# Pre-registration AP1: vendor-default configurations, so "shipped" holds for four families (the 2026-09-06 registrations, arm 1)

Date 2026-09-05 (filing stamp at the end of this file, from `date`; the file's
stat gives the second). Status: registered before any cell runs. Author:
the authors, executing item 2 of the 2026-09-06 schedule on our own decision. Critique item answered: the critique's one change (the 2026-09-05 critique: "vendor-default
measurements for TabICLv2, TabFM and Mitra (with Mitra's harness accuracy) so
the shipped-model claim holds for all four families"; the critique's summary: "the title-level
claim is supported by direct checks for one family ... Cheap to close").

Governing protocols, unchanged in their draws and statistics:
preregister_k10_variance_2026-08-03.md (the K10 spread statistic: R
independent supports per n, seeds 10_000 + r, fixed first-50 queries, per-query
SD across supports, OLS of log SD on log n over unconfounded cells);
preregister_k10b_tabpfn_2026-08-04.md (the order-noise floor, 8 seeded
permutations of draw 0's support, rng 77_000 + j; a cell is unconfounded at
V >= 3F); preregister_c9_denominator_2026-08-22.md arm VE (the vendor-default
precedent: v2.5's eight-estimator ensemble and Mitra's seeded vendor inference
stack, fine_tune = False); preregister_c9_disjoint_higgs_2026-08-22.md arm DH
(the disjoint higgs draw over the 3,440,379-row pool, one n per invocation,
R = 24 to 16,384 and 16 at 32,768, the 2 h per-cell gate);
preregister_controls_2026-08-04.md R1 (accuracy against n: the first 200
test rows as fixed queries, supports si = default_rng(seed).choice(len(Xtr), n),
seeds 0 to 5, 64 to 1024); preregister_k11_magic_2026-08-03.md and
preregister_k7_lengthmatched_2026-08-03.md (the k = 32 deletion arms on magic
and higgs: six seeds, 64 to 512, 50 clean-correct queries, the pair statistics).

## What "vendor default" means here (printed from the installed packages, 2026-09-05)

- TabICLv2 (tabicl 2.1.1): TabICLClassifier(n_estimators=8, norm_methods=None,
  feat_shuffle_method='latin', class_shuffle_method='shift',
  softmax_temperature=0.9, average_logits=True, batch_size=8, use_amp='auto',
  random_state=42, checkpoint_version='tabicl-classifier-v2-20260212.ckpt').
  The paper's harness: n_estimators=1, random_state=0 (ticp/models/tabicl.py,
  variance_vs_n.py). The vendor-default arm constructs the wrapper with the
  package's defaults (the only argument given is the device), so the
  context-view averaging over eight views is on and AMP follows the package's
  'auto' rule on the NVIDIA A100.
- TabFM (the upstream commit b8a8b09 the paper's TabFM arms ran on, pinned in
  environments/tabfm.txt): load(model_type='classification', device=...) with
  the load function's default dtype (torch.bfloat16), and TabFMClassifier(model=m)
  with the package's defaults (n_estimators=32, feat_shuffle_method='random',
  class_shift=True, norm_methods=None, softmax_temperature=0.9,
  average_logits=True, use_amp=True, random_state=42). The paper's harness:
  one view, norm_methods='none', feat_shuffle_method='none', class_shift=False,
  use_amp=False, dtype=None (fp32), random_state=0 (influence_decay_tabfm.py).
- Mitra (autogluon 1.5.0): the AutoGluon inference stack as shipped
  (random_mirror_x augmentation, the per-predict support permutation, bfloat16
  autocast), n_estimators=1, fine_tune=False, the global RNGs seeded to the
  cell's seed before every fit so the cell is reproducible: variance_vs_n.py
  --vendor-stack exactly as arm VE ran it (the vendor default also fine-tunes;
  that is a training step and is not run, stated at every site). The paper's
  harness: --deterministic (the three stochastic or precision stages removed).

## Runner changes, committed before any cell (this commit)

- variance_vs_n.py --vendor-default (tabicl and tabfm only): the constructions
  above; a determinism pre-gate on two identical calls at n = 64 (the arm VE
  ensemble convention: max |dp| < 1e-6 halts the arm on failure, the value
  logged); every row records vendor_default=True. The K10 statistic, the draws,
  the floors and the stored matrices are unchanged.
- accuracy_vs_n.py --vendor-stack (mitra only): the arm VE inference stack with
  the global RNGs seeded to the cell's seed before each fit; the R1 statistic
  (accuracy on the fixed 200 queries) unchanged; rows record vendor_stack=True.
- influence_decay.py --vendor-default (TabICLv2: the wrapper at the package's
  defaults) and influence_decay_tabfm.py --vendor-default (the bfloat16 load
  and the TabFMClassifier defaults), for the conditional deletion arms; the
  deletion protocol and the pair statistics unchanged.
- scorers: rh_spread_score.py ARMS entries for every AP1 spread arm (this
  commit); rh_inf_score.py batch ap1 (the conditional deletion arms);
  ap_acc_score.py (the Mitra accuracy pairs). Every entry committed before
  its arm's first cell.

## Protocol (fixed now)

| arm | tag | runner and flags | machine | grid and R |
|---|---|---|---|---|
| V1 | ap-tabicl-vd-higgs-var | variance_vs_n.py --model tabicl --vendor-default --dataset higgs --ns 64 128 256 512 1024 --reps 24 --order-reps 8 --n-query 50 --store-probs --device cuda | instance GPU (NVIDIA A100 80 GB, gated) | 64 to 1024, R = 24 |
| V2 | ap-tabicl-vd-magic-var | the same, --dataset magic | instance GPU | 64 to 1024, R = 24 |
| V3 | ap-tabfm-vd-higgs-var | variance_vs_n.py --model tabfm --vendor-default --dataset higgs --ns 64 128 256 512 1024 --reps 24 --order-reps 8 --n-query 50 --store-probs --device cuda | instance GPU | 64 to 1024, R = 24 |
| V4 | ap-tabfm-vd-magic-var | the same, --dataset magic | instance GPU | 64 to 1024, R = 24 |
| V5 | ap-tabicl-vd-dh-higgs | variance_vs_n.py --model tabicl --vendor-default --dataset higgs_full --disjoint --ns <n> --reps 24 --order-reps 8 --n-query 50 --device cuda, one n per invocation on the DH grid 64 to 8192 and 16,384; the conditional 32,768 cell at R = 16 with 4 permutations only if the 16,384 cell completed in under 2 h | instance GPU | DH grid |
| V6 | ap-tabfm-vd-dh-higgs | the same with --model tabfm | instance GPU | DH grid |
| V7 | ap-mitra-acc-higgs-det and ap-mitra-acc-higgs-vs | accuracy_vs_n.py --model mitra --dataset higgs --ns 64 128 256 512 1024 --seeds 0 1 2 3 4 5 --n-query 200 --device cpu, once as the deterministic harness (the R1 configuration) and once with --vendor-stack | instance CPU (OMP_NUM_THREADS=8) | 30 cells each |
| V8 | ap-mitra-acc-magic-det and ap-mitra-acc-magic-vs | the same, --dataset magic | instance CPU | 30 cells each |
| V9 | ap-mitra-vs-higgs-var | variance_vs_n.py --model mitra --vendor-stack --dataset higgs --ns 64 128 256 512 1024 --reps 24 --order-reps 8 --n-query 50 --store-probs | instance CPU (OMP_NUM_THREADS=8) | 64 to 1024, R = 24 (arm VE's higgs row stopped at 256 by its 2 h gate) |
| V10a (conditional) | ap-tabicl-vd-inf-magic | influence_decay.py --vendor-default --dataset magic --k 32 --ns 64 128 256 512 --seeds 0 1 2 3 4 5 --n-query 50 | instance GPU | the K11 protocol |
| V10b (conditional) | ap-tabfm-vd-inf-magic | influence_decay_tabfm.py --vendor-default --dataset magic --k 32 --ns 64 128 256 512 --seeds 0 1 2 3 4 5 --n-query 50 --device cuda | instance GPU | the K11 protocol |

Machines: the vendor-default GPU arms run on rented NVIDIA A100 80 GB hosts after the
platform gate of the 2026-09-05 registrations section 3 has been run on that host
and its tier recorded (the registered rule; the tiers of the 2026-09-05 decision record
section 3; the printing decision of its A1). The Mitra CPU arms run on a gated
host's CPU with OMP_NUM_THREADS=8 (the RH4 convention; the deterministic
harness does not depend on the thread count, the vendor stack is bfloat16 and
seeded). Every arm runs whole on one machine; V7 and V8's two configurations
run on the same host so the paired accuracy difference is one-machine. V10
runs only if AP1 to AP4 are queued and a GPU queue is idle (the schedule's
condition), TabICLv2 first. Queues: scripts/queues/run_ap1.sh (echoes this file's
sha256 and the code tarball's SHA before the first cell).

Outputs: scripts/exp/ap_<arm>.json with logs (the disjoint arms one file per
cell merged by n as run_rh4.sh's dh_merge does), manifested as
runs/<stamp>_<tag> by make_run_manifest.py.

## Statistics (fixed now)

Spread arms: the K10 slope over the unconfounded cells of each window, the
paired support-resampled 95 percent interval (B = 10^4, default_rng(0);
independent per-cell resampling where R differs, the DH convention),
P(attain), local slopes, levels at the window's ends. The comparison with the
single-estimator row: because the vendor-default arm draws the same supports
as the stored single-estimator arm at every n (seeds 10_000 + r over the same
pool; the disjoint draw's first R supports are identical by construction), the
scorer prints the paired per-cell log level ratio (vendor default over single
estimator) and the paired slope difference with its support-resampled interval
(the same draw indices resampled for both arms), as a descriptive; the
registered unit is the "near" unit below, |slope(vendor) - slope(single)| <
tol, with the single-estimator slope computed by the scorer from the stored
artifact on the same window (Table 1's rows for the shipped window: K10 arms
k10-tabicl-higgs 2026-08-03 and the magic and TabFM arms the table cites;
Table 5's platform rows for the disjoint windows: rh-tabicl-dh-higgs,
rh-tabfm-dh-higgs).

Accuracy arms: accuracy on the fixed 200 queries per (n, seed); the paired
difference vendor stack minus harness per cell, mean and SE over the six seeds
per n and over the thirty cells; the harness arm's per-cell distance from the
laptop's R1 cells (runs/2026-08-04T1141_r1-accuracy-all, model mitra), the
CPU platform check for this arm.

Deletion arms (V10): the ask-2 conventions (negated per-seed OLS slope of log
stat on log n over 64 to 512, mean and SE over six seeds, t against 1/2, |t|
>= 3 classifies, both scales); the cross-machine distance from the
single-estimator MPS arm (k11-magic-tabicl, k11-magic-tabfm) on alpha(Q_pair)
as a descriptive (not a paired statistic: different machines).

## Predictions (honest priors, decided now; 31 units)

Vocabulary as Appendix S: short = point estimate above -1/2; resolved =
interval on one side of -1/2; at the bar = interval contains -1/2.

- V1a: TabICLv2 vendor default, higgs, short over the unconfounded 64 to 1024
  cells (0.90; the single estimator reads -0.28 [-0.30, -0.25]).
- V1b: |slope - slope(single estimator, same window)| < 0.10 (0.70; the v2.5
  ensemble precedent moved higgs by 0.03; eight views average
  support-independent randomizations, which lowers the level more than it
  tilts the slope).
- V1c: every cell unconfounded, V >= 3F (0.85).
- V2a: TabICLv2 vendor default, magic, short (0.85; single -0.37 [-0.45, -0.30]).
- V2b: |slope - slope(single)| < 0.10 (0.65).
- V2c: every cell unconfounded (0.85).
- V3a: TabFM vendor default, higgs, short (0.90; single -0.12 [-0.15, -0.09]).
- V3b: |slope - slope(single)| < 0.10 (0.65; bfloat16 and 32 shuffled views).
- V3c: every cell unconfounded (0.80; bfloat16 may lift the order floor off
  zero).
- V4a: TabFM vendor default, magic, short (0.80; single -0.43 [-0.54, -0.35]).
- V4b: |slope - slope(single)| < 0.10 (0.60).
- V4c: every cell unconfounded (0.80).
- V5a: TabICLv2 vendor default, disjoint higgs, short over 1024 to 16,384
  (0.85; the platform's single estimator is short there).
- V5b: |slope(1024 to 16,384) - slope(rh-tabicl-dh-higgs, same window)| < 0.05
  (0.60).
- V5c: every cell unconfounded (0.80).
- V5d: the 32,768 cell, if run: short over 1024 to 32,768 (0.85; unevaluable if
  the 16,384 cell took 2 h or more).
- V6a: TabFM vendor default, disjoint higgs, short over 1024 to 16,384 (0.85;
  unevaluable if the arm ends before 16,384 under the per-cell cap, in which
  case V6a' scores: short over 1024 to 8192, 0.85).
- V6b: |slope(long window) - slope(rh-tabfm-dh-higgs, same window)| < 0.05
  (0.55).
- V6c: every cell unconfounded (0.80).
- V6d: the 32,768 cell, if run: short over 1024 to 32,768 (0.80; unevaluable
  if not run; the 16,384 cell at 32 views is priced near the 2 h gate, so
  "not run" is the likelier branch and is disclosed as cost, not variance).
- V7a: Mitra, higgs: the mean paired accuracy difference (vendor stack minus
  harness) over the thirty cells lies within [-0.02, +0.02] (0.60; the
  augmentation and the permutation are test-time randomizations of a fixed
  function, bfloat16 rounds it; the harness is the same weights).
- V7b: at no n does the paired mean difference over six seeds exceed 3 SE in
  magnitude (0.55).
- V7c: the harness arm reproduces the laptop's R1 Mitra higgs cells to within
  0.005 accuracy on every one of the thirty cells (0.85; the harness
  reproduces across CPUs to 3e-5 in probability, so accuracies differ only at
  a query whose probability sits within 3e-5 of 1/2).
- V8a, V8b, V8c: the same three for magic (0.60, 0.55, 0.85).
- V9a: Mitra seeded vendor stack, higgs, short over the unconfounded 64 to
  1024 cells (0.75; arm VE's 64 to 256 window read +0.161 [+0.01, +0.34],
  rising; the harness reads -0.06 over 64 to 1024).
- V9b: the 64, 128 and 256 cells reproduce the laptop's arm VE cells
  (runs/2026-08-22T2218_ve-mitravs-higgs) in sd_mean to 1e-3 relative (0.50;
  the stack is bfloat16 and seeded, and bfloat16 arithmetic need not agree
  across CPUs).
- V9c: every cell unconfounded, V >= 3F (0.60; VE's floors sat at 6 to 10
  times below the spread).
- V10a (conditional): TabICLv2 vendor default, magic, alpha(Q_pair) three-way
  at 3 SE: above 0.70, unclassified 0.25, below 0.05 (the single estimator
  reads about 1.0 on this statistic).
- V10b: |alpha_vd(Q_pair) - alpha_single(Q_pair) (k11-magic-tabicl, MPS)| <
  0.15 (0.60; cross-machine, descriptive in nature, scored as registered).
- V10c (conditional): TabFM vendor default, magic, alpha(Q_pair) three-way:
  above 0.45, unclassified 0.45, below 0.10 (the single view reads 0.764 at
  +3.2).
- V10d: |alpha_vd(Q_pair) - alpha_single(Q_pair) (k11-magic-tabfm, MPS)| <
  0.15 (0.50).
- V11: every arm complete and gated: the registered cells present, the stored
  probability matrices reproducing sd_mean at 1e-9, the determinism pre-gates
  passed, the disjoint arms' support indices equal to the stored
  single-estimator arms' at every shared n (0.85; a V6 arm ending under its
  per-cell cap is complete at its stated window, not a miss of this unit,
  because the cap is registered here).

Descriptives (printed, not units): levels at 64 and 1024 for every arm beside
the single-estimator levels (the vendor default's variance reduction); the
paired log level ratios; the paired slope difference intervals; V/F per cell;
Mitra's accuracy per n under both configurations with the R1 laptop cells
beside them; V10's probability-scale twins and both-window fits.

## Outcome mapping, binding wording (decided now)

Cells, either branch: Table 4 (tab:spread) gains "TabICLv2 vendor default
(8 est.)", "TabFM vendor default (32 views, bf16)" and "Mitra vendor stack,
seeded, 64 to 1024" rows for higgs and magic where run, each marked p, beside
the existing v2.5 ensemble rows; Table 5 (tab:spreaddh) gains the two
vendor-default disjoint rows, marked p, for the windows that ran; Table 12
(tab:bothwindow) gains the V10 rows, marked p, if V10 runs; the Appendix D
accuracy-side paragraph gains Mitra's two configurations (30 cells each,
both datasets); S10 rows gain every tag; S11 the record paragraph; the ledger
totals recomputed by rh_ledger.py. The main-text sentence at Section 4.1 ("The
two vendor-default configurations read like the harness configurations:
v2.5's eight-estimator ensemble -0.15 (higgs) and ...") gains the two new
families and the Mitra stack's whole window in our voice, drafted with the cells cited; Section 4.5's practice paragraph
("determinism is not validity") cites V7 and V8. The Holm family is not
enlarged (the 2026-09-05 decision record A3 and A9): V10's cuts, if run, join the
disclosed unmapped list with their count.

V1a to V4a HIT: the "shipped" claim holds for four families at their vendor
defaults on the shipped window, and Section 4.1's sentence says so. A MISS on
any of them (a vendor default attaining the rate where the harness does not)
goes to the top of the open-items list the moment it is scored, with the value and its
interval, because it changes the abstract's "no trained checkpoint reaches
the rate" sentence for that configuration. V1b to V4b MISS: the difference is
printed as measured in the Table 4 notes ("the vendor default moves the slope
by <delta>"). V7a or V8a MISS: the accuracy difference is printed with its
interval in Appendix D and the practice paragraph says which way the stack
moves accuracy. V9a MISS (the seeded stack attaining on higgs to 1024): the
row prints as measured and Section 4.4's stack-hazard sentence is redrafted
for us. V9b MISS: the 64 to 256 cells print as the platform's own
row beside the laptop's VE row (the 2026-09-05 decision record A4's rule for
non-reproducing reruns); HIT: one row over 64 to 1024, marked p, with the
reproduction distance in the notes.

## Cost cap and deviation policy

Priced from the stored per-cell seconds on the NVIDIA A100 (single estimator or
view): TabICLv2 cells 30 to 41 s to 32,768, TabFM 3 s (64) to 186 s (16,384)
and 357 s (32,768 at R = 16). With eight TabICLv2 views: V1 and V2 about 15
min each, V5 about 1 h. With 32 TabFM views: V3 and V4 about 30 min each; V6's
16,384 cell about 100 min, near the 2 h gate. Mitra: arm VE's higgs cells took
476, 773 and 867 s (64 to 256) on the laptop; V9 is priced at 3 to 6 h of instance
CPU; V7 and V8 at about 40 min each per configuration. Caps: 2 h per disjoint
cell (the DH gate; an out-of-memory failure or a cap ends the arm at the last
completed n, disclosed); 90 min per shipped-window spread arm; 3 h per V9 cell
and 8 h for the V9 arm; 2 h per accuracy arm; V10a 3 h; V10b 6 h (a capped
V10b is scored on its complete cells with the window stated). A capped arm
is scored on its completed cells with the window stated, disclosed; no
scoring before an arm's registered cells exist or its cap fires (the scorers'
finished-arm guard: the run directory must exist).

## Filing stamp

Filed 2026-09-06T00:07:19 local time (this line appended by `date` at filing; the file's stat carries the same second). No cell of this registration has run at this time.
