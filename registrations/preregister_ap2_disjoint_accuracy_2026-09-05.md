# Pre-registration AP2: what the residual spread buys, accuracy of the refit anchor and the checkpoints on the disjoint higgs draws, 1024 to 32,768 rows, 2000 held-out queries (the 2026-09-06 registrations, arm 2)

Date 2026-09-05 (filing stamp at the end of this file, from `date`; the file's
stat gives the second). Status: registered before any cell runs. Author:
the authors, executing item 2 of the 2026-09-06 schedule. Critique item answered: the critique's summary
("Adding refit accuracy and log-loss beside the checkpoints on the same
disjoint draws (asked by the critiques) would let the reader judge whether the
residual spread buys a better fit") and the critique ("the
anchor-versus-checkpoint accuracy at large n so the reader can judge what the
residual spread buys"; "the accuracy at 8192 to 32,768 rows requires reruns
with more than 50 queries").

Governing protocols, unchanged: preregister_c9_disjoint_higgs_2026-08-22.md
arm DH (the disjoint draw: draw r uses default_rng(10_000 + r) over the rows
unused by draws 0 to r - 1 of the 3,440,379-row pool, single class-balance
redraw; scripts/exp/_draws.py draw_disjoint_supports, so the first R draws of
any call equal the first R draws of the stored arms at the same n);
preregister_controls_2026-08-04.md R1 (accuracy on fixed test rows,
descriptive); the model configurations of Table 1's rows exactly as their
runners load them (shipped TabPFN v2.5 and v3 at one estimator, fp32,
ignore_pretraining_limits; TabICLv2 at one estimator; TabFM one view fp32;
Mitra under the deterministic harness; logistic regression through
influence_decay_refit.build('logreg') at the default penalty and, as arm MA
and RH5 did, StandardScaler + LogisticRegression(C=1e6, max_iter=5000)).

## Runner, committed before any cell (this commit)

scripts/exp/disjoint_accuracy.py: for each n, the first R pairwise-disjoint
supports of the DH draw over --dataset higgs_full (the stored arms' supports;
the runner asserts support_indices equal to the stored artifact named by
--same-draws-ref at every shared n and halts on inequality, the MA rule); for
each support it fits the model once and predicts the FIXED query set, the
first --n-query rows of the higgs test split (the spread instrument's 50
queries are the first 50 of these), recording per support: accuracy, log loss
(probabilities clipped at 1e-12), Brier score, the probability vector, the
support indices and seconds; per cell: the mean, SD and 95 percent t-interval
over the R supports of each metric. One n per invocation for the GPU models
(run_ap2.sh merges cells by n, the run_rh4.sh dh_merge pattern); the laptop
refits run the whole grid in one invocation. Scorer: scripts/exp/ap_acc_score.py
(finished-arm guard on the manifest; units below), committed with the runner.

## Protocol (fixed now)

| arm | tag | model and flags | machine | grid |
|---|---|---|---|---|
| A-v25 | ap-acc-dh-v25 | --model tabpfn --ckpt tabpfn-v2.5-classifier-v2.5_default.ckpt (shipped configuration) --device cuda | instance GPU (NVIDIA A100, gated), tabpfn venv | 1024 2048 4096 8192 16384 32768, R = 8, 2000 queries |
| A-v3 | ap-acc-dh-v3 | --model tabpfn --ckpt tabpfn-v3-classifier-v3_default.ckpt (shipped) --device cuda | instance GPU, tabpfn venv | the same |
| A-icl | ap-acc-dh-tabicl | --model tabicl (one estimator, random_state 0) --device cuda | instance GPU, base venv | the same |
| A-fm | ap-acc-dh-tabfm | --model tabfm (one view, fp32) --device cuda | instance GPU, tabfm venv | the same |
| A-mitra | ap-acc-dh-mitra | --model mitra (deterministic harness) --device cpu | instance CPU (OMP_NUM_THREADS=8) | 1024 2048 4096 8192, R = 8; the 16,384 cell conditional on the 8192 cell completing in under 1 h |
| A-lr | ap-acc-dh-logreg | --model logreg (default penalty, C = 1) | laptop CPU | 1024 to 32,768, R = 8 |
| A-lr6 | ap-acc-dh-logreg-c1e6 | --model logreg --logreg-c 1e6 | laptop CPU | the same |
| A-knn (descriptive) | ap-acc-dh-knnsqrt | --model knnsqrt (k = round(sqrt n)) | laptop CPU | the same |
| A-xgb (descriptive) | ap-acc-dh-xgb | --model xgb (the Table 1 configuration through influence_decay_refit.build) | laptop CPU | the same |

R = 8 supports per cell: draws 0 to 7 of the DH draw at that n (the first eight
of the stored arms' 24 or 48). The query set: 2000 rows, the first 2000 rows
of the higgs test split. Same-draws references: runs/2026-08-22T1837_dh-v25-higgs/metrics.json
(v2.5), scripts/exp/rh_v3_dh_higgs.json (v3), scripts/exp/rh_tabicl_dh_higgs.json
(TabICLv2), scripts/exp/rh_tabfm_dh_higgs.json (TabFM), scripts/exp/dh_mitra_higgs.json
(Mitra, to 8192), scripts/exp/dh_logreg_higgs.json (the refits). Every arm runs
whole on one machine; the paired checkpoint-minus-refit statistics below pair
cells across arms on the same supports (the same draws by construction) and
are labelled with both machines where the arms differ (a checkpoint on the
platform against a refit on the laptop): the refit is order-invariant and
deterministic to float precision, and the paired object is a difference of
accuracies on identical rows, so the pairing is by draw, not by machine; this
is stated in the table notes. Queues: scripts/queues/run_ap2.sh (instance; echoes
this file's sha256 and the code SHA before the first cell) and
scripts/exp/run_ap_laptop.sh (laptop; echoes the sha256 and GIT_HEAD).

## Statistics (fixed now)

Per cell: mean accuracy over the eight supports with its 95 percent
t-interval (7 df), the SD across supports; the same for log loss and Brier.
Paired: for each checkpoint and n, the per-support difference (checkpoint
minus default-penalty logistic regression on the same support), its mean, SE
and t over the eight supports; the gap's change from 1024 to 16,384 (the
per-support difference of differences is not paired across n, so the change
is reported as the difference of two means with the SE from both). Intervals
are printed everywhere the mean is.

## Predictions (honest priors, decided now; 12 units)

- A1: TabPFN v2.5's mean accuracy at 16,384 exceeds default-penalty logistic
  regression's on the same eight supports, paired difference > 0 at >= 2 SE
  (0.90; on the 50-query cells v2.5's higgs accuracy sits near 0.72 and
  logistic regression's near 0.64).
- A2a, A2b, A2c: the same at 16,384 for TabPFN v3, TabICLv2 and TabFM (0.85 each).
- A3: every checkpoint's mean accuracy is higher at 16,384 than at 1024 (0.85;
  the accuracy-side measurement of Appendix D shows every model improving
  with n to 1024).
- A4: for v2.5 the paired gap (v2.5 minus logistic regression) at 16,384 is at
  least as large as at 1024 (0.60; the residual spread buying accuracy that
  grows with n is the reading a HIT supports, and a MISS says the gap closes).
- A5: the across-support SD of accuracy at 16,384 is larger for every
  checkpoint than for default-penalty logistic regression (0.70; the spread
  instrument's slopes say the checkpoints' predictions vary more across
  supports; whether that shows in accuracy on 2000 rows is the question).
- A6: Mitra's mean accuracy at 8192 exceeds logistic regression's at 8192,
  paired > 0 at >= 2 SE (0.70; the harness read 0.709 against about 0.64 at
  4096 on 2000 queries in the pricing run of 2026-09-05).
- A7: logistic regression at C = 1e6 and at C = 1 differ in mean accuracy at
  16,384 by less than 0.005 (0.80; the penalty is immaterial at that n).
- A8: every arm complete: the registered cells present with eight supports
  each, support indices equal to the stored arms' at every shared n, 2000
  queries, a probability vector stored per support (0.85; a Mitra arm ending
  at 8192 is complete at its registered window; the conditional 16,384 cell is
  a descriptive).

Descriptives: log loss and Brier per cell and their paired gaps; the two
local refits (knnsqrt, xgb) beside the anchor; the conditional Mitra 16,384
cell; the 32,768 cells' gaps; the per-support accuracies (the stored vectors
allow any later paired test).

## Outcome mapping, binding wording (decided now)

Either branch: a new table, "Accuracy on the disjoint higgs draws" (Appendix D
beside Table 5, or Section 4.1 if our presentation rules place it there),
one row per model and n with mean (95 percent interval) accuracy, the paired
gap to the refit anchor with its interval, and log loss; the refit rows
unmarked, the checkpoint rows marked p (the Mitra row's CPU platform line);
S10 rows for the tags; S11 the record paragraph; the ledger totals recomputed.
One sentence for Section 4.1 in our voice, drafted with the cells cited: on a HIT of A1 and A2 it says what the
residual spread buys (the checkpoints' accuracy lead over the refit anchor at
16,384 rows, with the interval); on a MISS of A1 or any A2 it says that the
checkpoint does not beat the anchor there and the residual spread buys no
accuracy on that model, printed as measured. A4 MISS: "the gap closes from
1024 to 16,384" with both values. A5 MISS: "the support-draw spread does not
show in accuracy on 2000 queries at 16,384" printed. Nothing in the Holm
family changes (accuracy units are not exponent cuts).

## Cost cap and deviation policy

Priced from the stored DH cells (each 24 to 48 fits with 50 queries): v2.5
1115 s at 16,384 and 2953 s at 32,768 (20 fits), so eight supports with 2000
queries about 8 x 150 s = 20 min at 32,768 and 35 min for the arm; v3 about 10
min; TabICLv2 and TabFM about 10 min each; Mitra on CPU: 28 s (1024), 108 s
(4096) per fit with 2000 queries on the laptop, so about 8 x (30 + 60 + 110 +
300) s = 70 min for 1024 to 8192 on the laptop and about twice that on an instance
CPU; the refits minutes. Caps: 1 h per GPU cell (an out-of-memory failure or
a cap ends the arm at the last completed n, disclosed); 2 h per Mitra cell
and 4 h for the conditional 16,384 cell; 30 min per refit cell. A capped arm
is scored on its completed cells with the window stated. No scoring before
an arm's registered cells exist or its cap fires.

## Filing stamp

Filed 2026-09-06T00:07:19 local time (this line appended by `date` at filing; the file's stat carries the same second). No cell of this registration has run at this time.
