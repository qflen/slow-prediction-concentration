# Pre-registration: the overlap-free, longer higgs extension on disjoint supports (priority 2, arm DH), 2026-08-22

Filed 2026-08-22, first written 15:59 local (file mtime is the record),
BEFORE any cell. Governing: priority 2 of the schedule;
the 2026-08-22 parent registration section 4 (GO gate). The two
pre-written abstracts of section 6 are appended as a dated pre-cell
amendment once the priority-3 rewrite's abstract is chosen, and in any
case BEFORE the first cell; no cell runs while section 6 is empty.

## 1. What is asked, and why this is the decisive arm

Three consecutive critiques named one
experiment as the one that would most change the paper's evidential
standing: the higgs extension record, which carries the contrast between
"the rate is in the weights" and "the shipped window is pre-asymptotic",
is drawn from a 40,000-row pool in which supports of 8192 rows share up
to 20 percent of their rows, so every higgs extension slope is printed
with a finite-pool overlap correction, and it stops at 8192 (4096 for
TabICLv2 and Mitra). UCI HIGGS has 11,000,000 rows. Drawing supports that
share NO rows from a pool of at least 3,000,000 rows removes the
correction entirely (f = 0 by construction) and doubles the range to
16,384 (32,768 where the gate allows), which is where a late bend, if
there is one, would show.

The question is symmetric and both answers are reported: either every
trained arm stays short on correction-free draws to 16,384 (BRANCH F,
the paper's reading strengthened and simplified), or a trained arm
reaches the rate past 8192 (BRANCH B, the title claim retired at every
site and the paper reframed around the late arrival and its dimension
dependence).

## 2. Data and draws (the code of priority 2(a), committed before any cell)

- Pool: `higgs_full` (ticp/data/higgs_full.py): the current loader's
  40,000 training rows first, in their order, followed by UCI HIGGS rows
  in file order that match NONE of the 98,050 OpenML rows (match on the
  28 feature values cast to float32), at least 3,000,000 rows in all;
  the test split is the current loader's (10,000 rows), so the 50 queries
  (its first 50 rows) are unchanged and no query row can appear in any
  support. The loader's verification (first 40,000 rows and the test
  split equal to the current loader's, exact; zero intersection of the
  extra rows' keys with the OpenML keys) is printed to the run log
  before the first cell; the zip and cache sha256s are recorded in
  data/higgs_full/cache_manifest.json.
- Draws (`--disjoint`): for each n, R supports that share no row; draw r
  is default_rng(10_000 + r) choosing n rows without replacement from the
  rows not used by draws 0..r-1 at that n, with the single class-balance
  redraw of the production convention. This is a NEW draw over a larger
  pool; the production pool's first 48 draws are not reused. Per-support
  probabilities and support indices are stored for every cell. Queries:
  the first 50 held-out rows, unfiltered, as in every spread arm.
- Order floors: v2.5 keeps the production convention (8 seeded
  permutations of draw 0's support per n); TabICLv2 8; Mitra 8 for
  n <= 1024 and 2 for n >= 2048 (its floors read 0.00000 at float level
  on every ext1 cell; the two permutations are a check, not an estimate;
  priced descope stated here). The unconfounded-cell rule V >= 3F of K10
  applies unchanged.

## 3. Cells, prices, and gates (timing-only probes of the parent registration, section 7; clock from `date`)

Probes on the CURRENT pool, one fit each, predictions discarded: v2.5
(MPS, fp32, single estimator) 8192 9.5 s, 16384 39.0 s, 32768 149.0 s;
Mitra (CPU, deterministic harness) 2048 27.2 s, 4096 80.8 s (8192
projected 250-300 s by the 3x-per-doubling trend).

Queue (serial on the MPS, priority order; the Mitra CPU arm may run
beside an MPS arm, its wall-clock gates absorbing any slowdown):

1. logreg (refit, CPU, variance_vs_n.py --model classical --classical
   logreg --disjoint): n in {64, 128, 256, 512, 1024, 2048, 4096, 8192,
   16384, 32768} at R = 48 and n = 65536 at R = 24 (24 x 65536 =
   1,572,864 rows); order-reps 8 (order-invariant, floors zero). Priced:
   minutes. Gate: none needed.
2. TabICLv2 (MPS, variance_vs_n.py --model tabicl --disjoint): n in {64,
   ..., 8192, 16384} at R = 24; order-reps 8. Priced from ext1 (64-4096 in
   156 s) and the v2.5 scaling: about 20-30 min. Conditional cell: 32768
   at R = 16 if the 16384 cell completes in under 2 h. Gate: any cell
   exceeding 2 h, or an out-of-memory failure, ends the arm at the last
   completed n (disclosed).
3. TabPFN v2.5 (MPS, k10b_tabpfn.py --disjoint, the shipped-default
   preprocessing, single estimator, fp32): n in {64, ..., 8192} at R =
   48, 16384 at R = 24; order-reps 8. Priced: 64-4096 about 9 min (ext1),
   8192 about 10 min, 16384 about 21 min; about 40 min in all.
   Conditional cell: 32768 at R = 16 (with 4 order permutations) if the
   16384 cell completes in under 2 h; priced at about 50 min. Gate: as
   for TabICLv2.
4. Mitra (CPU, variance_vs_n.py --model mitra --disjoint, the
   deterministic harness): n in {64, ..., 8192} at R = 24; order-reps as
   in section 2. Priced: 64-1024 about 25 min, 2048 about 12 min, 4096
   about 35 min, 8192 about 2 h; about 3.2 h in all. Gate: the 8192 cell
   is stopped at 4 h wall-clock from its start; if at least 12 draws are
   complete the cell is scored on them (R stated), otherwise the 8192
   cell is dropped and the arm's extension window is 1024-4096
   (disclosed). The arm as a whole is stopped at 6 h.

Every arm's shipped window 64-1024 and its 64-4096 cells are re-drawn
disjoint, so each arm is self-contained (no mixing with the stored
draws). Scoring: the same day the last queued arm completes, all arms
together; no cell is scored before its arm's registered count completes;
the scorer (scripts/exp/dh_score.py) is committed before the first cell.

## 4. Statistic and units (priors stated before any cell)

Statistic per arm and window: the registered K10 slope (OLS of log
sd_mean on log n over the unconfounded cells), the support-resampled
95 percent interval (B = 10^4, default_rng(0); paired draw-index
resampling, the spread_support_ci convention, when every cell of the
window has the same R; when cells differ in R (48 below 16384, 24 at
16384, 16 at 32768) each cell's draws are resampled independently, the
exact bootstrap for draws that are independent across n, as disjoint
draws are) and P(attain) = P(slope <= -1/2). NO overlap correction
(f = 0 by construction). Windows: long extension
1024-16384 (v2.5, TabICLv2; for logreg also 1024-65536, descriptive);
extension 1024-8192 (every arm, for comparability with the stored
arms); shipped 64-1024; full 64-max. Per-octave local slopes from the
cell means are printed as descriptives. Vocabulary as App. S:
"reaches the rate" / "attains" = point estimate <= -1/2; "resolved" =
interval on one side of -1/2; "at the bar" = interval contains -1/2;
"short" = point estimate > -1/2.

Units:
- DH1 v2.5-higgs short over 1024-16384 (prior 70%).
- DH2 TabICLv2-higgs short over 1024-16384 (70%).
- DH3 Mitra-higgs short over 1024-8192 (70%; if the 8192 cell is
  dropped, over 1024-4096, stated).
- DH4 logreg-higgs attains over 1024-16384 (90%).
- DH5 reproduction of the stored extension slopes by the disjoint draws,
  within 0.05 on the stored arm's own window: (a) v2.5 1024-8192 against
  the stored -0.12; (b) TabICLv2 1024-4096 against -0.12; (c) Mitra
  1024-4096 against -0.41; (d) logreg 1024-8192 against -0.53 measured
  (80% each; four units).
- DH6 reproduction of the stored shipped-window slopes within 0.05:
  v2.5 -0.12, TabICLv2 -0.28, Mitra -0.06, logreg -0.52 (80% each; four
  units). The stored draws and the disjoint draws share no seed
  structure past the pool change, so DH6 is a draw-independence test of
  the shipped-window record.
- DH7 the 32768 cells, if run: v2.5 and TabICLv2 short over 1024-32768
  (65% each; unevaluable if the cell is not run).
Thirteen to fifteen units. Every miss is reported in place and enters
the ledger in words and digits at both sites.

## 5. Outcome mapping (pre-worded; the registered wording binds)

BRANCH F (every trained arm short over its long window: DH1, DH2, DH3
hit): the abstract's higgs sentence becomes correction-free, "...or on
disjoint supports drawn from the full HIGGS pool to 16,384 rows", in the
voice of the abstract adopted by priority 3 (the exact 250-word text in
section 6); intro finding (1) gains the clause "and stays short on
disjoint supports to 16,384 rows, where the refit logistic regression
reaches the rate" with the two slopes; Section 4.1's higgs record is
stated on the disjoint draws (the stored overlapping higgs extension and
its kappa readings move to App. D, which keeps the kappa machinery for
magic); the Nagler's-testbed paragraph's discriminating sentence cites
the disjoint record; the conclusion's higgs clause becomes
correction-free; the claims table gains the DH row; Table tab:spread
gains the disjoint rows; Figure 1 extends its higgs panel to 16,384 with
the disjoint arms (the stored overlapping arms stay in App. D's record).
The title keeps its evidential basis; the closing critique's A/B runs.

BRANCH B (any trained arm attains over its long window: a point estimate
at or below -1/2 on 1024-16384 for v2.5 or TabICLv2, or on 1024-8192 for
Mitra): the title claim is RETIRED at every site (title, the 4.1 heading,
the abstract, intro (1), the conclusion, App. S); the measurement title
"Support Sensitivity of Tabular Foundation Models: No Shipped Model
Attains the One-Layer Rate" is NOT adopted either, since a shipped model
then attains; the title becomes "Support Sensitivity of Tabular
Foundation Models: The One-Layer Rate Arrives Late" (registered now);
the abstract's first finding becomes "the one-layer rate arrives late:
no trained model reaches it in the shipped window or to 8192 rows on
higgs, and <arm> reaches it on disjoint supports past 8192 (<slope>
[interval]), where Nagler's design shows the arrival moving later with
dimension" with arm DS as its companion; intro (1) and the conclusion
are reframed the same way; Section 4.1 says in its own voice that the
paper's own extension found the arrival; the claims table gains the DH
row with the miss; the 4.1 heading becomes "The one-layer rate arrives
late: the support-draw spread, measured directly". The closing critique's
A/B is not run (the title is decided by the branch).

BRANCH F-at-the-bar (a trained arm's long-window interval contains -1/2
with the point estimate above it): Branch F wording with "at the bar"
stated for that arm at every site, and the sentence "the disjoint record
to 16,384 rows leaves <arm> at the bar, short at the point estimate".

Mixed (DH4 misses: logreg short over 1024-16384): the anchor clause is
withdrawn on the long window at every site and the in-window attainment
(-0.52, draws sharing at most 3 percent) remains the anchor; the
sentence "over disjoint draws to 16,384 rows logistic regression itself
reads <slope>" is printed beside the trained arms.

DH5/DH6 misses are reported as what they are (a disjoint draw moving a
stored slope by more than 0.05), in Table tab:spread's caption and App. D,
and do not change a classification word (the disjoint draws become the
paper's higgs extension record on Branch F either way, the stored record
kept beside them).

## 6. The two abstracts (appended 16:46 local, BEFORE the first cell; the authors adopted candidate A at 16:45, see the parent registration's RESULTS)

Both render to exactly 250 words by the build gate's counting rule
(verified 16:46 by building each into a scratch copy of the manuscript
with candidate A's introduction and Section 4.1: 250 and 250). The
source texts are c9/dh/abstract_F.tex and abstract_B.tex.

ABSTRACT F (every trained arm short on the disjoint draws):

Tabular foundation models predict from $n$ labelled rows as if trained
on them. \citet{nagler2023statistical} supplies the guarantee behind
that reading. A per-row sensitivity exponent above $1/2$ makes the
variance across support draws vanish, and a one-layer theorem bounds
that spread at $n^{-1/2}$ at bounded weight norms. Neither had been
fitted against $n$ on real data. We fit both on six shipped
checkpoints from four families. First, no trained model reaches the
one-layer $n^{-1/2}$ spread rate in its shipped window ($n \le 1024$;
eleven checkpoint-dataset arms, two datasets) or on disjoint higgs
supports to $16{,}384$ rows; logistic regression refit on the same
higgs draws does. Two late crossings on magic do not survive a
finite-pool overlap correction. Weight-randomized copies of the same
architectures reach the rate at the point estimate. But they are
near-constant functions no longer reading their context: they show the
architecture admits the rate, not why the trained weights miss it.
Second, such copies fail as controls: weight randomization cuts the
label-flip response $3.9$--$252\times$, so the comparison decomposes
nothing. Third, the sensitivity exponent spans half to two thirds of
the classical range, and every rerun above-boundary max-type
classification collapses at the exact supremum. TabPFN's
below-boundary mean-type classifications are properties of its
default preprocessing (the max-type one at the exact supremum is
not): its fingerprint feature carries most of the measured per-row
influence on magic ($0.21\times$ with it off) at no measured accuracy
cost. On Nagler's testbed the instrument reproduces his Figure~1 past
the bias bend.

ABSTRACT B (a trained arm reaches the rate on the disjoint draws; ARM is
the arm's name and SLOPE its long-window slope; verified with "TabICLv2"
and "$-0.52$" as placeholders; if the arm's name renders as two tokens,
"TabPFN v2.5", the word "refit" in "logistic regression refit on the
same draws" is dropped so the count stays at 250):

Tabular foundation models predict from $n$ labelled rows as if trained
on them. \citet{nagler2023statistical} supplies the guarantee behind
that reading. A per-row sensitivity exponent above $1/2$ makes the
variance across support draws vanish, and a one-layer theorem bounds
that spread at $n^{-1/2}$ at bounded weight norms. Neither had been
fitted against $n$ on real data. We fit both on six shipped
checkpoints from four families. First, the one-layer $n^{-1/2}$ spread
rate arrives late: no trained model reaches it in its shipped window
($n \le 1024$; eleven checkpoint-dataset arms, two datasets) or on
higgs to $8192$, where logistic regression refit on the same draws
does; on disjoint higgs supports to $16{,}384$ rows ARM reaches it
(SLOPE), and Nagler's design moves the arrival later with
dimension. Two late crossings on magic do not survive a finite-pool
overlap correction. Weight-randomized copies reach the rate at the point
estimate, but as near-constant functions no longer reading their
context. Second, such copies fail as controls:
weight randomization cuts the label-flip response $3.9$--$252\times$,
so the comparison decomposes nothing. Third, the sensitivity exponent
spans half to two thirds of the classical range, and every rerun
above-boundary max-type classification collapses at the exact
supremum. TabPFN's below-boundary mean-type classifications are
properties of its default preprocessing (the max-type one at the exact
supremum is not): its fingerprint feature carries most of the measured
per-row influence on magic ($0.21\times$ with it off) at no measured
accuracy cost. On Nagler's testbed it reproduces his Figure~1 past
the bias bend.

On the at-the-bar branch (section 5), ABSTRACT F is used with "or on
disjoint higgs supports to $16{,}384$ rows" followed by "(one arm at
the bar)" if the words can be given back from the same sentence, else
the qualifier is carried by intro finding (1) and Section 4.1.

## 7. Integration timing

Integration into the draft happens only after the midpoint critique M1 has
run (the 2026-08-22 parent registration section 2(i)); cells may run
before M1.

## Run log (clock times from `date` and file mtimes)

- 15:43 UCI HIGGS download started; stalled at 1.15 GB at 15:55;
  resumed 15:57 with curl -C - and retries.
- 16:47:32 run_dh.sh committed (6878c9f); scorer dh_score.py committed
  16:01:49 (a8f9d1a); loader verification all-true at 16:39.
- 16:47:40 the MPS queue launched (run_dh.sh mps: logreg, TabICLv2,
  v2.5; log scripts/exp/dh_queue_mps.log) and the Mitra CPU queue
  launched beside it (run_dh.sh mitra; log dh_queue_mitra.log); 1-minute
  load average 5.6 at launch (below the registered 8).
- About 17:00 the machine rebooted (kernel boot time 17:03:55) while
  the TabICLv2 n = 16384 cell (started 16:55:33) and the Mitra n = 512
  cell (started 16:53:11) were running.
  Cells completed before the reboot are on disk, merged per arm:
  logreg all eleven (64-65536, done 16:48:11); TabICLv2 64-8192 (8192
  took 254 s); Mitra 64-256. Cause, established at 17:15 by a
  memory probe on the full pool under a capped MPS allocator
  (PYTORCH_MPS_HIGH_WATERMARK_RATIO 0.8, LOW 0.7; predictions
  discarded): TabICLv2 at n = 8192 fits in 5.7 s with the driver
  holding 15.3 GB, and at n = 16384 it requests a further 8.0 GiB
  above 18.2 GiB already held, past the 20 GiB cap, so the uncapped
  default allocator had driven unified memory to exhaustion. Under
  the registered gate ("an out-of-memory failure ends the arm at the
  last completed n") the TabICLv2 arm ends at 8192: its long window
  1024-16384 is unevaluable (DH2 unevaluable, stated), its extension
  window 1024-8192 is evaluable, and its 32768 cell is not run. The
  queues are relaunched in RESUME mode (run_dh.sh e3ddb7d and the
  watermark commit) with the allocator capped for every MPS cell; a
  re-run cell is bit-identical to the killed one (seeded draws). The
  Mitra arm's 6 h clock restarts at the relaunch (the registered gate
  bounds cost, and the killed cell's partial work is lost, not
  reused).

## RESULTS, arm DH (queues 16:47-18:38 MPS and 16:47-21:29 CPU, with the 17:00 reboot and 17:16 resume; scored 21:30 by dh_score.py a8f9d1a; scripts/exp/dh_score.json; four run directories manifested: dh-logreg-higgs, dh-tabicl-higgs, dh-v25-higgs, dh-mitra-higgs)

Pool 3,440,379 rows; every pair of supports at every n shares zero rows
(the scorer's halt check); every cell clears the 3x order-floor bar
(v2.5's minimum ratio 20.9; the others' floors read zero).
Slopes of log sd_mean on log n (support-resampled 95 percent
intervals; P(attain)); NO overlap correction:
- TabPFN v2.5 (R = 48 to 8192, 24 at 16384, 16 at 32768; 10 cells, 71
  min MPS): shipped 64-1024 -0.099 [-0.13, -0.06]; extension 1024-8192
  -0.055 [-0.08, -0.03]; LONG 1024-16384 -0.082 [-0.11, -0.07], short,
  resolved; to 32768 -0.120 [-0.15, -0.11], short, resolved; full
  64-32768 -0.112 [-0.13, -0.10]. Local slopes: 8192 -> 16384 -0.21,
  16384 -> 32768 -0.29 (a mild steepening at the largest contexts,
  far from the rate).
- TabICLv2 (R = 24; 8 cells to 8192, 7.4 min MPS; the 16384 cell ended
  the arm by the registered out-of-memory gate): shipped -0.256
  [-0.29, -0.23]; extension 1024-8192 -0.102 [-0.13, -0.07], short,
  resolved; full 64-8192 -0.190 [-0.20, -0.18]. Local slopes 1024 ->
  2048 -0.21, 2048 -> 4096 +0.00, 4096 -> 8192 -0.13.
- Mitra (R = 24; 8 cells to 8192; 4.2 h CPU, the 8192 cell 7873 s inside
  its 4 h gate): shipped -0.040 [-0.11, +0.05]; extension 1024-8192
  -0.428 [-0.46, -0.39], short, resolved; full -0.225 [-0.25, -0.19].
  Local slopes 1024 -> 2048 -0.47, 2048 -> 4096 -0.34, 4096 -> 8192
  -0.50: Mitra steepens toward the rate and its last octave reads at
  it, while the registered window stays resolved short.
- Logistic regression (refit; R = 48 to 32768, 24 at 65536; 11 cells,
  25 s CPU): shipped -0.504 [-0.53, -0.48], P 0.65 (attains at the
  point, at the bar); extension 1024-8192 -0.504 [-0.53, -0.48]; LONG
  1024-16384 -0.506 [-0.53, -0.48], P 0.70 (attains at the point, at
  the bar); 1024-65536 -0.518 [-0.53, -0.51], P 1.00, attains,
  RESOLVED; full 64-65536 -0.517 [-0.53, -0.51], attains, resolved.

Units: DH1 HIT (v2.5 short over 1024-16384); DH2 UNEVALUABLE (the
TabICLv2 16384 cell exceeded the accelerator's memory; the arm ends at
8192 by the registered gate; its 1024-8192 extension is short,
resolved); DH3 HIT (Mitra short over 1024-8192); DH4 HIT (logreg
attains over 1024-16384 at the point; at the bar there, resolved over
1024-65536); DH5a MISS (v2.5's disjoint 1024-8192 slope -0.055 differs
from the stored overlapping -0.12 by 0.065, more than the registered
0.05: the disjoint draws read FLATTER, the direction the overlap
correction predicts, since overlapping draws deflate the spread at
large n); DH5b HIT (TabICLv2 1024-4096: -0.104 vs -0.12); DH5c HIT
(Mitra 1024-4096: -0.405 vs -0.41); DH5d HIT (logreg 1024-8192: -0.504
vs -0.53); DH6a-d HIT (shipped-window reproduction within 0.05 for all
four: -0.099/-0.12, -0.256/-0.28, -0.040/-0.06, -0.504/-0.52); DH7a HIT
(v2.5 short over 1024-32768); DH7b UNEVALUABLE (TabICLv2's 32768 cell
not run). 11 HIT / 1 MISS / 2 unevaluable; ledger 37 -> 38
registrations, 195 -> 209 units, 59 -> 60 misses, 4 -> 6 unevaluable.

BRANCH F. Integration per section 5 (the abstract of section 6,
ABSTRACT F, composed with arm SA's registered scope clause and
re-counted to at most 250); the title keeps its evidential basis and
the closing critique's A/B runs (parent registration, section 5).
Integration proceeds after M1 (ran 17:23), together with arms SA and
RMS (already in the draft) and VE (pending its Mitra cells).
- Runner-version note for the record: the Mitra CPU arm's cells ran as
  separate invocations; its 64-256 cells started before commit 06a460b
  (17:27, which added the --vendor-stack mode for arm VE to
  variance_vs_n.py without touching the deterministic-harness path or
  the draw loops' semantics) and its 512-8192 cells after it. Both
  versions are committed; the default path is unchanged between them
  (the VE flag only adds a seed hook the deterministic branch never
  reads); the manifest records the HEAD at manifest time (21:29).

## Amendment (pre-cell), 22:08 local: one conditional v2.5 cell at n = 65,536

Filed BEFORE the cell, after the critique (the 2026-08-22 critique, category (iii) item 1) asked whether the steepening of
v2.5's local slopes at the top of the disjoint grid (-0.21 over 8192 ->
16,384, -0.29 over 16,384 -> 32,768) continues, i.e. whether a bend is
arriving near n = 10^4 on real data. The MPS is idle and the pool
allows it (8 x 65,536 = 524,288 rows).
- Cell: k10b_tabpfn.py --dataset higgs_full --disjoint --ns 65536
  --reps 8 --order-reps 2 --device mps (the capped allocator; the same
  shipped-default single-estimator fp32 configuration; draws seeded
  10_000 + r as every other cell). Priced from the probes (32,768: 149 s
  per fit) at about 10 min per fit, 10 fits: about 1.7 h. Gate: 2.5 h
  wall-clock or an out-of-memory failure ends the cell, disclosed;
  nothing else changes.
- Statistic: the registered K10 slope over 1024-65,536 with the
  independent per-cell resampling interval (R differs across cells),
  and the local slope 32,768 -> 65,536 from the cell means.
- Unit DH8: v2.5-higgs short over 1024-65,536 (prior 75%). Descriptive:
  the last local slope; "steepening continues" if it is below -0.29.
- Mapping: the window slope and the local slope enter Section 4.1's
  disjoint sentence and Table tab:spread (a row), App D's DH paragraph,
  and the claims row, in either branch; if DH8 misses (a point estimate
  at or below -1/2 over 1024-65,536), BRANCH B of section 5 governs for
  v2.5 (the registered wording); if the local slope is below -0.29 the
  4.1 sentence reads "with local slopes steepening to <value> at the
  largest contexts, consistent with a bend the measured range does not
  reach", else "with no further steepening (<value>)".

Run-log entry 22:32: the composed branch-F abstract was edited after integration (the registration's "ABSTRACT F verbatim" held at integration 21:54): "the reference model on
ten of twelve more, pol excepted" -> "the reference model on ten of
twelve more, pol and wilt excepted" (the SA2-miss template names every
exception); "logistic regression refit on the same higgs draws does"
-> "logistic regression refit on the same draws does, resolved over
1024-65,536 rows" (the in-window attainment is at the bar, stated in
the intro and 4.1); "Two late crossings on magic" -> "Two late magic
crossings"; the copies' two sentences joined with "but as". Rendered
word count 250 (the gate's ceiling). No branch word changed.

Run-log entry 22:38 (DH8, the conditional v2.5 cell at n = 65,536):
launched 22:08:50 under the capped allocator (0.8/0.7) with a 9000 s
wall-clock gate. At 22:36 the process (pid 73338) was in
uninterruptible wait with 9 s of CPU time after 28 minutes, resident
8 GB, the machine at 31 GB used with a 9-12 GB compressor, swap 8.5 of
10 GB and 101 MB free, the VE-Mitra CPU arm and two loop jobs
sharing the machine: the memory-thrash pattern that rebooted the
laptop at 17:00 (two virtualization processes hold 9 GB of the 34 GB
unified memory tonight). The cell was ended at 22:37:32
(SIGKILL) under the OOM gate established after the reboot (a memory
exhaustion ends the cell as unevaluable rather than risking the
machine). No cell output exists (dh_v25_higgs_n65536.json absent; the
cell log stops after the support draw). OUTCOME: DH8 UNEVALUABLE
under the amendment's gate mapping (App D's DH paragraph discloses
it; the ledger gains one unevaluable unit: 6 -> 7). A retry on an
idle machine is NOT taken this time (the v2.5 forward pass at
65,536 rows needs more unified memory than this laptop holds beside
its other work; the 32,768 cell, at 2953 s, was the largest that
ran); the cell is recorded as the rebuttal's first follow-up on a
larger accelerator. The manuscript's record to 32,768 stands as
integrated.
