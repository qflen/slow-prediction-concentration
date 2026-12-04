# Pre-registration: the synthetic-only TabPFN-2.5 classifier as a twin of the shipped v2.5 cells (the disjoint higgs spread, the disjoint accuracy, the shipped-window spread, the headline deletion cells), 2026-09-10

Date 2026-09-10 (filing stamp at the end of this file, from `date`; the file's stat gives the second). Status: registered
before any cell runs. Author: the authors.

## 1. Why

Every TabPFN v2.5 cell of the paper loaded `tabpfn-v2.5-classifier-v2.5_default.ckpt`, the package's default classifier
file (DEFAULT_CKPT in scripts/exp/influence_decay_tabpfn.py and scripts/exp/k10b_tabpfn.py). The vendor's model card
(https://huggingface.co/Prior-Labs/tabpfn_2_5/raw/main/README.md, fetched 2026-09-10, lines 91 and 92) lists that file as
"default classification checkpoint, finetuned on real-data" and names the synthetic-only classifier as
`tabpfn-v2.5-classifier-v2.5_default-2.ckpt` ("best classification synthetic checkpoint. Use this to get the default
TabPFN-2.5 classification model without real-data finetuning"). The repository's tree gives the default file the same
LFS object as `tabpfn-v2.5-classifier-v2.5_real-large-samples-and-features.ckpt` (sha256
5d7170e2d3af01f9c501bb09ec3bd12e9944f8604de18002c647873c6ec04a12), which is the sha256 of the local file every cell
loaded. The TabPFN-2.5 report (arXiv 2511.08667, Appendix C.1) lists 43 fine-tuning datasets by link; among them are
OpenML 23512 (higgs), the dataset the paper's higgs pool and queries are drawn from, and OpenML 1044 (eye_movements),
the source of the strip's dataset 44130. So the paper's v2.5 higgs cells measure a checkpoint that was fine-tuned on rows
of the dataset they are measured on (the vendor deduplicated its corpus against its benchmarks, not against these
datasets). This twin measures the synthetic-only classifier on the same draws and the same queries, so the disclosure
can state how far the fine-tuning moves the readings the paper prints.

## 2. The checkpoint

`tabpfn-v2.5-classifier-v2.5_default-2.ckpt`, downloaded 2026-09-10 through the package's Hugging Face download
function into the package's cache directory: repository revision 6c45f3a6d0d07c6c5f62572e04a0c2929de91b8b,
42,929,867 bytes, sha256 2d0fbd257a5a274f2a219836d5a68e9c27224845936b4685d85dd42e2b8092aa, equal to the tree's LFS
object id for that file (checked before this filing; the queue prints the local sha256 again before the first cell).
The repository's history: this object was uploaded 2025-11-04 as `v2.5_cls_04_11_25_synth_0.ckpt` and renamed to the
default file name the same day; on 2025-11-05 (commit 160e8b83, "update default") the default name was pointed at the
real-data object and this object took the `default-2` name. Everything else as the shipped v2.5 cells: package tabpfn
8.2.0 (.venv-tabpfn), torch 2.13.0, MPS, n_estimators = 1, inference precision float32, ignore_pretraining_limits, the
shipped preprocessing (fingerprint feature on).

## 3. Protocol (fixed now): four groups, in this order, every cell pairing with a stored cell on the same draws

| group | tag | runner and flags | pairs with (stored) | grid and R |
|---|---|---|---|---|
| 1 | v25synth-dh-higgs | k10b_tabpfn.py --ckpt <default-2> --device mps --dataset higgs_full --disjoint --order-reps 8 --n-query 50, one n per invocation, merged by n | runs/2026-08-22T1837_dh-v25-higgs (scripts/exp/dh_v25_higgs.json) | 64 to 8192 at R = 48; 16,384 at R = 24; 32,768 at R = 16 with 4 order permutations (arm DH's schedule) |
| 2 | v25synth-acc-dh | disjoint_accuracy.py --model tabpfn --ckpt <default-2> --device mps --reps 8 --n-query 2000 --same-draws-ref runs/2026-08-22T1837_dh-v25-higgs/metrics.json, one n per invocation, merged by n | runs/2026-09-05T2317_ap-acc-dh-v25 (scripts/exp/ap_acc_dh_v25.json) | 1024, 2048, 4096, 8192, 16,384, 32,768 at R = 8 |
| 3 | v25synth-k10c-higgs, v25synth-k10c-magic | k10b_tabpfn.py --ckpt <default-2> --device mps --dataset higgs (magic) --reps 48 --order-reps 8 --n-query 50 --store-probs | runs/2026-08-04T1016_k10c-v25-higgs, runs/2026-08-04T1017_k10c-v25-magic | 64, 128, 256, 512, 1024 at R = 48 |
| 4 | v25synth-k8-higgs-B, v25synth-k11-magic-B | influence_decay_tabpfn.py --ckpt <default-2> --device mps --dataset higgs (magic) --position-clean --k 32 --seeds 0 1 2 3 4 5 --n-query 50 | runs/2026-08-04T0650_k8-tabpfn25-B, runs/2026-08-04T0656_k11-magic-tabpfn25-B | 64, 128, 256, 512, six seeds |

The draws. Group 1's disjoint supports depend only on the seed 10_000 + r, the pool and the draws before (scripts/exp/
_draws.py), so they equal the stored arm's at every draw index; the scorer asserts equality of the support indices
against scripts/exp/dh_v25_higgs.json at every n and halts otherwise. Group 2's runner asserts the same against the
stored arm before any fit (its --same-draws-ref). Group 3 draws with the stored runner's own seeds (supports rng
10_000 + r with one class-balance redraw over the same pool), so its supports equal the stored cells' by construction;
the stored arm kept no support indices, so no assertion is possible there, and the twin stores its own (--store-probs).
Group 4's support draw, query pool and deletion subset come from the seeded generator in a fixed order (run_cell), so
they equal the stored cells' by construction; the queries are the protocol's own selection (the first 50 rows of the
seeded pool the fitted model classifies correctly), which can differ between the twin and the stored cell where the two
checkpoints disagree, as it does between any two models under this protocol. The order floor: 8 seeded permutations of
draw 0's support (rng 77_000 + j), 4 at 32,768, as the stored arms; a cell is unconfounded at V >= 3F.

Machine: the laptop (Apple silicon, MPS), .venv-tabpfn, the machine of the stored arms of groups 1, 3 and 4. Group 2's
stored arm ran on a rented CUDA instance, so that pairing is by draw across machines, and any sentence that reads it
prints the platform's gate distance (about 10^-3 relative on a level) beside the interval.

## 4. Statistics (fixed now)

Group 1: the K10 statistic (the per-query SD of the predicted probability across the R supports, its mean over
queries, OLS of log SD on log n over the unconfounded cells), the support-resampled 95 percent interval (B = 10^4,
default_rng(0); paired draw-index resampling where R is constant across the window's cells, independent per cell where
it differs, arm DH's convention, scripts/exp/dh_score.py score_window), P(attain), per-octave local slopes; windows 64
to 1024, 1024 to 8192, 1024 to 16,384 (the registered window), 1024 to 32,768 where the cell exists; the paired slope
difference twin minus fine-tuned on each window by resampling the same draw indices for both arms within a cell
(B = 10^4). Group 2: per cell the mean accuracy over the 8 supports with its 95 percent t-interval and SD; the paired
difference twin minus fine-tuned per support (the same draw index), its mean, SE and t over the 8 supports. Group 3: the
K10 slope over 64 to 1024 as group 1, the stored arm's point slope recomputed from its stored per-cell values (it holds
no probability matrices), the twin's support interval from its own. Group 4: per seed the OLS slope of log Q_pair on
log n over the four n (the runner's fit); alpha(Q_pair) = minus the mean slope over the six seeds, SE = std(ddof = 1) /
sqrt(6) (Table 2's statistic, margin scale), Q_mean the same as a descriptive; the stored arm's values recomputed from
its JSON the same way; pooled SE = sqrt(SE_twin^2 + SE_stored^2).

Scorer: scripts/exp/twin_score.py, committed with this file before any cell; it imports score_window, check_disjoint
and local_slopes from scripts/exp/dh_score.py. Output scripts/exp/twin_score.json (a "units" list);
scripts/exp/rh_ledger.py gains the line in the same commit. A group counts as finished once its run directory exists;
until then its units print UNEVALUABLE and no number is read.

## 5. Predictions (decided now; six units)

Vocabulary: short = point estimate above -1/2; resolved = interval on one side of -1/2; at the bar = interval contains
-1/2; attains = point at or below -1/2.

- P1: the twin's disjoint higgs slope over 1024 to 16,384 lies within 0.05 of the fine-tuned reading (-0.082, interval
  [-0.108, -0.066], scripts/exp/dh_score.json, recomputed by the scorer from scripts/exp/dh_v25_higgs.json) and its
  support interval lies entirely above -1/2 (short, resolved). Prior 0.85.
- P2: the twin's accuracy at 16,384 (the mean over the 8 supports, 2000 queries) lies within 0.02 of the fine-tuned
  0.7196 (printed 0.720; scripts/exp/ap_acc_dh_v25.json) and not above it, the side a fine-tuning on the source dataset
  predicts. Prior 0.70.
- P3a, P3b: the twin's shipped-window slopes (64 to 1024, over the unconfounded cells) lie within 0.05 of the
  fine-tuned readings, -0.119 on higgs and -0.338 on magic (runs/2026-08-04T1016_k10c-v25-higgs and
  runs/2026-08-04T1017_k10c-v25-magic, printed -0.12 and -0.34 in Table 5). Prior 0.80 each.
- P4a, P4b (group 4 runs after groups 1 to 3 have been scored, inside the budget): the twin's alpha(Q_pair) on higgs
  and on magic lie within 3 pooled SE of the fine-tuned 0.374 (0.123) and 0.285 (0.046) (Table 2's shipped v2.5 row;
  the stored JSONs recomputed). Prior 0.85 each.

Descriptives: every window's slope and interval, the per-cell levels and their ratio twin over fine-tuned at 1024,
16,384 and 32,768, the paired accuracy differences at every n, the floors and spread-to-floor ratios, the Q_mean
exponents, the local slopes.

## 6. Outcome mapping (decided now)

Either branch: the readings print in the paper's Appendix B (the pretraining-corpus disclosure sentence gains the
twin's P1 and P2 readings with hit or miss named), in records S11 (the same numbers with the per-window table) and in
the contamination record (a dated correction section); the twin's tags enter the run index; the ledger totals are
recomputed by scripts/exp/rh_ledger.py and printed wherever they print. No count is typed by hand. A miss prints as
measured, with its distance; nothing is smoothed. Whether the abstract and Section 4.1 keep v2.5 on higgs as the lead
example is the authors' decision, taken after the readings and not encoded here. A halt on unequal support indices ends
the group unscored, disclosed.

## 7. Cost cap and deviation policy

Priced from the stored arms' per-cell wall-clock on this machine (scripts/exp/dh_v25_higgs.json, field sec: the 64 to
512 cells 58 s together, 1024 28.9 s, 2048 56.7 s, 4096 140.8 s, 8192 468.1 s, 16,384 1114.6 s, 32,768 2953.1 s;
runs/2026-08-04T1016_k10c-v25-higgs 68 s and runs/2026-08-04T1017_k10c-v25-magic 70 s in total;
runs/2026-08-04T0650_k8-tabpfn25-B 347 s and runs/2026-08-04T0656_k11-magic-tabpfn25-B 347 s of cell time): group 1
about 80 minutes with the 32,768 cell; group 2 about 40 minutes at the upper estimate (the stored arm's fit-plus-predict
time per draw on this machine, 8 draws per cell, the query count raising the per-fit cost by at most
(n + 2000) / (n + 50)); group 3 under 3 minutes; group 4 about 12 minutes: about 2.3 hours in total. Cap: 7200 s per
cell (the queue's timeout, arm DH's gate) and 36 hours in total; a capped or failed cell ends its group at the last
completed n, disclosed, and the group is scored on its completed cells with the window stated. The 32,768 cell of group
1 runs if the 16,384 cell completed inside the cap (arm DH's gate); the stored cell's 2953 s lies inside it. No rented
instance is used. No scoring before every cell of a group exists or the cap fires.

## Filing stamp
Filed 2026-09-10T01:31:22 local time (this line appended by `date` at filing; the file's stat carries the same second). No cell of this registration has run at this time.
