# Pre-registration: verify Mitra's readout family on our checkpoint

Date: 2026-08-01, evening. Status: registered before the measurement runs.

## 1. Why

Biloš et al. 2605.21288 classify Mitra as an attention-weighted vote reader at a
late layer (L9 for v1, L12 for v1.1). Our checkpoint is `autogluon/mitra-classifier`
(12 layers, dim 512, 4 heads, verified from the cached HF config). The paper's
attribution of Mitra's non-diluting influence to a "vote readout" currently leans
on that inherited label. This measurement either verifies the label on our exact
weights or forces the claim to be weakened. It also feeds the theory section: a
pure normalized vote over independently-embedded rows forces `Q_mean ~ 1/n`, which
Mitra violates, so we additionally record how much cross-row attention mass sits
OFF the y-channel (label tokens), which is where the violation must live if the
vote label survives.

## 2. Instrument, from source inspection of the installed package

`tab2d.py` CPU path: each of 12 layers runs (a) `attention1` row attention where
query rows attend to support rows, per feature channel, shapes
`(b*(f+1), heads, n_q, n_s)`, then (b) `attention2` feature attention within rows.
Cross-row support-to-query flow exists ONLY in the attention1 call whose q seq-len
(n_q) differs from its k seq-len (n_s). The y-token is channel 0 (einops.pack puts
`y_support` first). Attention is fused SDPA (line 662), so weights are recomputed
by patching `torch.nn.functional.scaled_dot_product_attention` with a manual
implementation, with module identity supplied by forward hooks on each
`layers[i].attention{1,2}`.

Self-check required before any number is used: with capture on and no ablation,
`predict_proba` must match the unpatched output within 1e-4 max abs difference.

## 3. Protocol

Dataset higgs (as in k3b), n = 256 support, seed 0 draw, CPU, `fine_tune=False`,
`n_estimators=1`. Not a grid; one support set, fixed.

1. **Attention profile.** 50 clean-correct queries. For each layer l in 1..12,
   on the query-to-support row attention: mean over queries of `max_i a_i`
   (heads averaged), for (i) the y-channel and (ii) the mean over all channels;
   plus the y-channel attention entropy. Uniform baseline is 1/256 = 0.0039.
2. **Uniform-forcing ablation.** Force the query-to-support row attention uniform
   (all channels, all heads) at layer sets {L12}, {L6}, {L1}, and {none}, and
   measure accuracy on 200 held-out queries against the unablated baseline.
   Chance is the higgs base rate 0.531.
3. **Vote surrogate.** From the captured L12 y-channel weights (heads averaged),
   predict `argmax_c sum_i a_i 1[y_i = c]` and record agreement with the model's
   own predictions on the 50 queries.

## 4. Verification criterion, registered now

The label "attention-weighted vote at a late layer" is VERIFIED for our checkpoint
iff all three hold:

- V1: mean max cross-row attention at L12 (y-channel) >= 0.2 (50x uniform), and
  higher than at L1.
- V2: uniform-forcing at L12 costs >= 15 accuracy points and >= 3x the cost of
  the same ablation at L1.
- V3: vote-surrogate agreement with model predictions >= 0.70.

If any fails, the paper claim becomes "Biloš classify Mitra as vote-family; on our
checkpoint we observe <what we measured>", and no stronger. Numbers are reported
either way; a failed verification is a result.

Predictions: V1-V3 all pass (the checkpoint shape matches the v1.1 Biloš audited);
secondary prediction, recorded for the theory section: a non-trivial fraction of
cross-row attention mass at late layers sits on feature channels, not the
y-channel, consistent with the non-1/n `Q_mean`.

## 5. Cost

Capture pass ~2-3 min CPU (manual attention at n=256, 50 queries); ablation 4
configs x 200 queries, ~5-10 min. Runs `nice -n 10` DURING k3b's Mitra arm; adds
roughly 15 minutes to an 11-hour run, accepted and noted here. Timing is not a
measured quantity anywhere in this protocol.

## 6. Output

`scripts/exp/mitra_readout_verify.json` + `.log`; table filled into
`registrations/results_mitra_readout_2026-08-01.md`.

## Amendment, 2026-08-01 19:05

First run crashed on a bf16 .numpy() after its passthrough self-check exposed
the wrapper nondeterminism (see preregister_mitra_noisefloor_2026-08-01.md and
design revision 2 of the influence-decay registration). Rerun conditions,
per K3c preregister section 6: deterministic harness (augmentation off, caller
row order, fp32). Thresholds V1-V3 unchanged. Runs after the K3c arms finish
to keep the decision experiment uncontended.
