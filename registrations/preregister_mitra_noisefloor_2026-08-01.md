# Pre-registration: Mitra call-noise diagnostic (suspected bf16 noise floor under Q_mean)

Date: 2026-08-01, late evening. Status: registered before the diagnostic runs.
Trigger: the readout-verification self-check found `predict_proba` differs across
two identical calls by max 1.56e-2 in probability space (n=256, higgs). Source
inspection then established, in the installed autogluon 1.5.0 Mitra:

1. `DatasetFinetune.__getitem__` applies `rng.choice(n_support, size=n_support,
   replace=False)`: a fresh random permutation of the full support on every
   predict call. The trainer rng is re-seeded at every `fit()` (fixed cfg seed),
   so a fit+predict pair is deterministic given the input arrays, but the
   model-seen row order changes whenever the input arrays change shape (n vs
   n-1), and differs between repeated predicts without refit.
2. Tab2D has no positional encoding over support rows, so the architecture is
   mathematically permutation-invariant over rows; any order sensitivity is
   finite-precision arithmetic.
3. `trainer.predict` runs under `torch.autocast(cpu, bfloat16)` (hyperparams
   precision = 'bfloat16'; weights stay fp32). bf16 eps is 2^-8 = 3.9e-3.

## The threat, stated before measuring

Accumulated rounding noise over n-row reductions grows roughly like sqrt(n).
In log-log against n that is slope +0.5. Mitra's v1 `Q_mean` slope was
+0.579 (0.169). If the per-call arithmetic noise floor at margin scale is
comparable to the measured `Q_mean` (0.04-0.17), then the "influence does not
dilute" finding, currently the paper's headline, is an artifact of inference
precision, not a property of the learner. TabICLv2 is not exposed: it runs fp32
on MPS, its wrapper injects no permutation, and K0 measured its order noise at
6.5e-6, four orders below its influence signal. The equivalent control was never
run for Mitra. Pre-registration section 9 ("order sensitivity larger than the
effect") names exactly this invalidation condition.

## Diagnostic protocol

Dataset higgs, support draws and query pool exactly as k3b seed 0, n in
{64, 256}. 50 clean-correct queries. Margin = log p1 - log p0 as in the runner.
All runs `nice -n 10` on CPU alongside k3b (timing is not a measured quantity).

| # | Measurement | Procedure | Decides |
| --- | --- | --- | --- |
| D1 | Repeat determinism | R=6 repeats of [fit(S); predict(Q)], identical arrays; max pairwise margin diff | whether fit+predict is a pure function of inputs (expected: yes) |
| D2 | Order/arithmetic noise, bf16 | R=6 of [fit(S row-permuted by fresh perm); predict(Q)]; per-query std and mean abs pairwise margin diff | sigma_order(n) in shipped bf16 mode |
| D3 | Same as D2, fp32 | autocast disabled via nullcontext patch (weights are already fp32) | sigma_order(n) with fp32 compute |
| D4 | LOO preview, both precisions | Q_mean over k=8 sampled deletions, 20 queries, n in {64,256}, bf16 vs fp32 | whether the non-dilution slope survives fp32 |

D4 is labelled pilot (k=8, 20 queries, 1 seed) and cannot carry a headline; its
only role is to decide whether the running k3b Mitra arms are measuring model or
arithmetic.

## Decision rules, registered now

- If D2 sigma_order at n=256 is within a factor ~3 of the k3b-measured Q_mean at
  comparable n, the bf16 noise floor confounds Q_mean: STOP the k3b Mitra arms,
  log the abandonment, redesign (fp32 compute, and delete-vs-order controlled),
  and re-run. The already-collected Mitra cells are quarantined as
  precision-confounded, kept on disk, not used in any table.
- If D2 sigma_order is at least ~10x below measured Q_mean at both n, the
  finding survives; k3b continues; D2/D3 numbers go into the paper as the Mitra
  order-noise control (the Mitra analogue of K0).
- Between those bands: run D4 fp32 at k=32, 50 queries before deciding.
- If D1 shows nonzero diffs, all bets off: diagnose before anything else runs.

## Cost

~56 forward calls total across D1-D4, 5-30 s each under contention: under 1 h.
