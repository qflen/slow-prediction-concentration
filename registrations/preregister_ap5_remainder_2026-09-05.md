# Pre-registration AP5 (conditional): the cross-row remainder term of Proposition 1 against n, for Mitra (the 2026-09-06 registrations, arm 5)

Date 2026-09-05 (filing stamp at the end of this file, from `date`; the file's
stat gives the second). Status: registered before any cell runs; CONDITIONAL
on AP1 to AP4 being queued and a CPU queue being idle (the schedule's condition),
and on the internal aggregates being reachable without modifying vendor code
(they are: attention_vs_n.py already captures Mitra's cross-row attention by
replacing torch.nn.functional.scaled_dot_product_attention for the duration of
one predict call, and the same replacement returns the aggregated values;
no AutoGluon or Mitra source is edited). Author: the authors, executing item 2 of the 2026-09-06 schedule.
Critique item answered: the critique's one change (rescoring 1: "measure
the cross-row term epsilon_i (or an explicit Hahn/Li constant) against n for
one checkpoint so that the depth account becomes evidence"); Section 3 and
Appendix C state "the epsilon_i remainder term is not separately measured, so
the closure concerns the a_i-concentration channel only".

Governing statement: Proposition 1 (Appendix C, prop:dilution). With
f(S, x) = g(sum_i a_i(S) v_i(S)), a_i >= 0, sum a_i = 1, write
vtilde_i = (1 - a_i)^{-1} sum_{j != i} a_j v_j (the renormalized aggregate
of the undeleted pass without row i) and epsilon_i = || vbar(S \ i) - vtilde_i ||
(the distance between the ACTUAL aggregate after deleting row i and the
renormalized one). The bound Q_mean <= (2LD/n) kappa(S) + (L/n) sum_i epsilon_i
has a direct term (the a_i channel, measured by attention-vs-n) and the
remainder (unmeasured). The direct term for row i is || vtilde_i - vbar || =
(a_i / (1 - a_i)) || vbar - v_i || exactly.

## Protocol (fixed now)

Runner (committed before any cell): scripts/exp/remainder_vs_n.py, the
attention_vs_n.py capture extended: during a predict call on a support of n
rows and q queries under the deterministic harness, the replaced attention
function records, at every cross-row attention layer where the keys are the
support rows and the queries are the query rows (the existing condition
k.shape[-2] == n_sup and q.shape[-2] != k.shape[-2]), the softmax weights
w (batch, heads, q, n) and the values v (batch, heads, n, d), and the
aggregate w @ v (batch, heads, q, d). Batch element 0 is the label channel
(the y-channel of attention_vs_n.py); the analysis reports the label channel
and the mean over all channels. Per cell (dataset higgs, n in 64 128 256 512
1024, seed s in 0 to 5 as the deletion runners draw them: si =
default_rng(s).choice(len(Xtr), n), the K7 protocol's clean-correct query
selection replaced by the fixed first 20 test rows, attention_vs_n.py's
convention, because the object is the representation, not the margin):

1. the full pass on S: a_i(q) = w[q, i] and v_i (per head), vbar(q) =
   sum_i a_i(q) v_i, per layer;
2. for each of k = 32 sampled rows i (rng.choice(n, 32, replace=False) from
   the cell's rng after the support draw, the deletion runners' convention):
   the work on S \ i with n_sup = n - 1, recording its aggregate vbar(S \ i)(q)
   per layer; vtilde_i(q) from step 1; epsilon_i(q) = || vbar(S \ i)(q) -
   vtilde_i(q) ||_2 over heads and d (concatenated), and the direct term
   delta_i(q) = || vtilde_i(q) - vbar(q) ||_2;
3. per cell and layer: mean over queries and sampled rows of epsilon_i and of
   delta_i; the remainder share rho = epsilon / (epsilon + delta); the
   Frobenius-scale normalizer || vbar || so the terms print in relative units.

The layer reported in the main statistic is the last cross-row attention
layer (the readout side of Proposition 1's aggregation); every layer's values
are stored and the peak-a_i layer (layer 3 at n = 256 in the readout profile)
is printed beside it. Machine: a gated NVIDIA A100 host's CPU (OMP_NUM_THREADS=8;
the deterministic harness is CPU by construction), marked p; or the laptop if
no instance CPU frees before the instances close, stated in the record. Output:
scripts/exp/ap_remainder_mitra_higgs.json (tag ap-remainder-mitra-higgs),
manifested. Scorer: scripts/exp/ap_remainder_score.py, committed with the
runner; queue scripts/queues/run_ap5.sh (echoes this file's sha256 and the code
SHA before the first cell).

## Statistics (fixed now)

Per n: the mean over seeds of the cell means of epsilon (relative to || vbar
||), of delta, and of rho, with SEs over the six seeds; the negated OLS slope
of log(mean epsilon / || vbar ||) on log n over 64 to 1024, per seed, mean
and SE; the same for delta. Descriptive comparisons: the direct term's slope
against the attention-vs-n slope of max_i a_i (its expected order), and the
remainder's slope against Mitra's measured Q_mean exponent (0.34 on higgs
over the K7 window). No t against any boundary; the units below are
sign-and-share statements.

## Predictions (honest priors, decided now; 3 units)

- R1: the remainder share rho at the last cross-row layer is below 1/2 at
  every n from 64 to 1024 (0.50; a genuinely open question, which is why the critique asked for it: a deep network re-encodes the support after a
  deletion, so the remainder can dominate).
- R2: the remainder term's relative level (epsilon / || vbar ||) decays with n,
  negated slope > 0 over 64 to 1024 (0.60).
- R3: the arm complete: 30 cells, 32 deletions each, every layer captured, the
  full pass's aggregate reproducing the model's own attention output to 1e-5
  relative (the capture's self-check) (0.85).

## Outcome mapping, binding wording (decided now)

Either branch: Appendix C's sentence "the epsilon_i remainder term is not
separately measured, so the closure concerns the a_i-concentration channel
only" is replaced by the measurement in our voice (drafted with the cells cited): the remainder share per n with its
SE and its slope, and whether the a_i channel's closure extends to the
remainder (R1 HIT and R2 HIT: the remainder is the smaller term and shrinks;
R1 MISS: the remainder dominates at the named n, and the closure stays
confined to the a_i channel, printed so; R2 MISS: the remainder does not
shrink over the window, printed so). A short table in Appendix C or S11;
S10 rows; S11 paragraph; the ledger recomputed. If the condition does not
fire (no idle CPU queue before the instances close, or the capture's
self-check fails), the record says so and the paper keeps its sentence: one
paragraph in the results record on why not, as the schedule requires.

## Cost cap and deviation policy

Per cell 33 passes with 20 queries under the harness: 2 to 12 s per pass on
the laptop by n (the harness's pricing run of 2026-09-05), so about 30 cells
x 33 x 7 s = 7000 s on the laptop, about twice that on an instance CPU; cap 6 h for
the arm, 90 min per n. A capped arm is scored on its completed n with the
window stated. No scoring before the manifest exists.

## Filing stamp

Filed 2026-09-06T00:07:19 local time (this line appended by `date` at filing; the file's stat carries the same second). No cell of this registration has run at this time.
