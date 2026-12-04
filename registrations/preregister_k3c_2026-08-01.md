# Pre-registration: K3c, the deterministic Mitra decision experiment

Date 2026-08-01 18:50. Status: registered before any K3c cell has run.
Supersedes the k3b Mitra arms (stopped and quarantined; see design revision 2 in
`preregister_influence_decay_2026-07-31.md`). The TabICLv2 k3b arms stand and
are the comparison column.

## 1. Question

Unchanged: does Mitra's single-row deletion influence dilute with context size,
and how does its exponent compare to TabICLv2's, once the measurement is of the
model rather than of AutoGluon's stochastic inference wrapper?

## 2. Harness changes relative to k3b (the only changes)

`scripts/exp/influence_decay_mitra.py --deterministic`:

| Stage removed | Mechanism | Why removal is faithful |
| --- | --- | --- |
| random_mirror_x | test-time augmentation, unseeded global RNG, fresh per fit | ensembling aid for n_estimators=8; with 1 estimator it makes the prediction a random variable. TabICL side has no augmentation. Weights untouched. |
| support permutation per predict | DatasetFinetune rng.choice(n,n) | architecture has no row positional encoding; order is presentation only. Caller order restored, matching the TabICL protocol and K0. |
| bfloat16 autocast | cpu autocast in trainer.predict | weights are fp32; autocast is an inference-cost choice. fp32 removes a 3.9e-3-eps rounding channel and measured ~9x FASTER than the bf16 path on this CPU (D3 vs D2 wall time). |

Everything else identical to k3b: higgs, n in {64,128,256,512}, k=32, 50
clean-correct queries, seeds 0-5, same rng draws (paired cells against the
TabICLv2 k3b arms), Q_mean primary, Q_max secondary at fixed k, CV2/n_eff,
per-seed OLS log-log fits, mean and SE over seeds.

## 3. Gate before the arms run (K0-Mitra)

`scripts/exp/k0_mitra_order.py`, deterministic harness, fp32, higgs, n=256,
10 queries, seed 0:

- G-a Determinism: 3 repeats of fit+predict on identical arrays; max |d margin|
  must be < 1e-4 (expected ~0; the harness removed every known stochastic stage).
- G-b Order sensitivity: 20 random support permutations (applied by US to the
  input arrays); per-query margin std across permutations. PASS if max std is at
  least 30x below the k3b-quarantined Q_mean scale at n=256 (~0.1), i.e.
  < 3e-3. This is the Mitra analogue of K0's 6.5e-6-vs-0.43 margin.
- If G-a fails: an unknown stochastic stage remains; find it before any arm runs.
- If G-b fails at fp32 with fixed everything: Mitra is genuinely order-sensitive
  (architecturally unexpected); that becomes a finding, and the LOO design must
  hold model-seen order fixed across S and S-minus-i (delete-in-place), which
  the deterministic harness already provides.

## 4. Arms

| Arm | Weights | Est. cost (fp32, from D3/D4 timing, x1.0 safety) |
| --- | --- | --- |
| Mitra trained | pretrained autogluon/mitra-classifier | ~1.5-2.5 h |
| Mitra shuffled trunk | scripts/exp/mitra_shuffled_trunk.safetensors | ~1.5-2.5 h |

(Cost basis: bf16 was 8 s/call at n=64 scaling ~n^0.99; fp32 measured ~9x faster
at n=64 in the diagnostic. If the fp32 advantage shrinks at larger n, the arms
still fit overnight; a per-call time is logged per cell either way.)

## 5. Predictions, registered now, direction honest

The quarantined runs cannot support a directional prediction: their apparent
non-dilution is confounded at the ~60 percent level by wrapper noise. What is
registered instead is the decision tree:

1. TabICLv2 comparison column (k3b, standing): Q_mean -0.978 (0.045) shuffled,
   -1.057 (0.064) trained at k=32 on higgs.
2. If Mitra deterministic Q_mean slope lands in [-1.15, -0.85]: no
   family separation on the mean statistic; the ICLR thesis in its current form
   is dropped per the proposal section 5 row 2, and the registered
   recommendation is the companion study, recorded immediately. Q_max and
   n_eff are then examined for a concentration-only story on their own merits,
   without slope-rescue.
3. If Mitra Q_mean slope is materially above -0.5 AND the K0-Mitra noise floor
   is at least 10x below the smallest Q_mean cell in the fit: non-dilution is
   real, the separation argument proceeds exactly as in the k3b registration (gap to
   own shuffled control vs between-model gap).
4. Between -0.85 and -0.5: intermediate regime; report as measured with CIs; the
   framework (theory_v2) accommodates it as partial contraction, and whether it
   clears the shuffled-control floor decides if anything is attributable to
   training.
5. D4 pilot (k=8, 20 queries, 1 seed, running as part of the noise diagnostic)
   is recorded here as a pilot and BARRED from headline use; whatever it shows,
   the K3c arms run to completion.

## 6. Downstream consequences, registered

- The replication pre-registration (`preregister_replication_2026-08-01.md`)
  Mitra arms inherit `--deterministic` and the K0-Mitra gate; its section-3
  table is amended by this reference rather than silently.
- The readout-verification protocol (`preregister_mitra_readout_2026-08-01.md`)
  reruns under the deterministic harness (its bf16 capture crash and the
  passthrough mismatch are explained by the wrapper stages this file removes;
  thresholds unchanged).
- the model-API notes gains the three wrapper traps as verified facts.
- All comparisons to TabICL remain at matched protocol: both models now receive
  caller-ordered arrays, no augmentation, full-precision compute.

## Amendment, 2026-08-01 about 20:30: shuffled-arm loader defect found and fixed

The first K3c shuffled-arm launch reproduced the trained arm bit-for-bit.
Cause: sklearn_interface.USE_HF=True makes _train_ensemble ALWAYS load the HF
checkpoint; the state_dict kwarg is silently ignored. Consequence: no shuffled
Mitra arm has ever actually run (k3 v1's and k3b's would have had the same
defect); the v1 engineering note claiming state_dict works was inherited and
wrong. Fix in the runner only (no protocol change): enable_state_dict_override
wraps Tab2D.from_pretrained to load HF then overwrite all 392 tensors from the
given safetensors, with strict checks. Verified live before relaunch:
max|dm trained vs shuffled| = 1.41, corr = 0.16
(scripts/exp/verify_state_dict_override.py). The trained-arm cells are
unaffected. Shuffled arm relaunched with identical protocol.
