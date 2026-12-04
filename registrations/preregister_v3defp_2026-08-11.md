# Pre-registration: v3 one-flag defingerprinted rerun (hardening arm a)

Date 2026-08-11. Status: registered before any cell runs. Author: the authors.
Basis: priority 5(a) of the schedule ("v3 one-flag defingerprinted rerun
(~30 min MPS, needs a small registration)"), the standing option flagged
open in the 08-05 and later progress notes, and the draft's own disclosed gap
("A one-flag rerun closes the same question for v3, which shares the
fingerprint step; we have not run it and say so"). Hardening arm (b), the
defingerprinted strip twin, is DECLINED on schedule grounds (its own registration, ~2 h compute, and an integration step would displace the reopened critique); the decline is recorded
in the progress note.

## Protocol

Runner: scripts/exp/influence_decay_tabpfn.py (committed, unchanged;
current HEAD). One arm:

    PYTHONPATH=.:scripts/exp .venv-tabpfn/bin/python \
      scripts/exp/influence_decay_tabpfn.py --dataset magic \
      --ckpt tabpfn-v3-classifier-v3_default.ckpt \
      --position-clean --t9-arm A --device mps --k 32 \
      --ns 64 128 256 512 --seeds 0 1 2 3 4 5 --n-query 50 \
      --out scripts/exp/v3defp_armA_inf_magic.json \
      --tag v3defp-armA-inf-magic

Arm A is the supported config flag FINGERPRINT_FEATURE=False
(_t9_arms.py, unchanged). Scheme B (position-clean), MPS, k = 32, 24
cells (4 ns x 6 seeds): protocol-, device-, and window-matched to the
existing shipped-default comparator runs/2026-08-04T0644_k12-magic-
tabpfn3-B (24 cells, scheme B, MPS), so contrasts are paired per seed
with no cross-device correction. The runner's t9 determinism and effect
gates apply as committed. Manifest via make_run_manifest.py after
completion. Scorer scripts/exp/v3defp_score.py committed BEFORE launch;
scoring only after all 24 registered cells complete; no mid-run scoring.

Scale scope, stated now: the k12 comparator artifact stores margin-scale
statistics only, so every registered unit below is a margin-scale unit;
if the current runner emits probability-scale twins for the new arm they
are reported descriptively with no registered prediction attached.

## Predictions (priors honest, decided now)

- D1: paired per-seed delta of alpha(Q_pair_max), armA minus shipped
  (k12), is positive at >= 2 SE (defingerprinting raises the fitted
  exponent on magic, as it did for v2.5: 0.30 -> 0.73). Prior 75.
- D2: armA alpha(Q_pair_max), full 64-512 window, three-way vs 1/2 at
  the 3 SE bar (below / above / unclassified). Priors 10 / 45 / 45.
  Any above-classification is a sampled-max (k = 32) statement under
  the paper's standing marking rule; no k = n rerun exists for v3.
- D3: armA Q_mean influence LEVEL sits below shipped at every n
  (geometric mean of paired per-cell ratios < 1; v2.5-magic was 0.21x).
  Prior 85.
- D4: runner determinism gate exact (0.0) and t9 effect gate pass.
  Prior 90. HALT on failure: no scoring, no integration, same-day
  diagnosis note.

Ledger: 4 units, entering the cumulative registered ledger (no
multiplicity correction, denominators stated, per the paper's standing
convention). Modal-branch convention for the three-way.

## Outcome mapping, decided now

- Scored, any branch: the draft's two disclosed-gap sentences (main
  hazards tail; app:noise tail) are REPLACED by the scored result, and
  the integration rides the already-reopened critique (the critique
  reads the post-integration state).
- D2 above: worded as arm-level consistency with the v2.5 direction
  ("the same flag moves v3-magic across the boundary, a sampled-max
  statement"), never as a mechanism claim; the sampled-max scope is
  mandatory (rule of the ask-2 outcome mapping).
- D2 below or unclassified: reported as the v3 contrast with v2.5,
  stated plainly (informative either way; no pooling).
- D1 miss: the "v3 shares the fingerprint channel" presumption is
  weakened and the draft says so; the structural fact (v3 ships the
  fingerprint step) is unchanged.
- Cell-count shortfall or gate failure: nothing enters the draft.

## Cost estimate

24 cells, scheme B at k = 32 (~65 calls per cell within the runner's
existing call pattern) at 0.4-0.7 s/call MPS: ~15-30 min including
model load. Runs strictly serial, nothing else owns the MPS.

## Deviation policy

Deviations logged in the deviations log and disclosed at scoring; same-day
scoring and literature-notes addendum; the launch log echoes this file's sha256.

---

(RESULTS section to be appended by the scorer run, after all 24 cells.)

## RESULTS, scored 2026-08-11 (registered counts met: 24 cells, 4 ns x 6
## seeds, no gate failures in the launch log; scored by the pre-committed
## v3defp_score.py, commit 876cb57; run manifested as
## runs/2026-08-11T0615_v3defp-armA-inf-magic)

| unit | registered | measured | outcome |
| --- | --- | --- | --- |
| D1 | paired delta alpha(Q_pair_max) > 0 at >= 2 SE | +0.389 +/- 0.049 (t = +8.0) | HIT |
| D2 | three-way vs 1/2 at 3 SE (10/45/45) | 0.743 +/- 0.021, t = +11.5, ABOVE | modal HIT |
| D3 | Q_mean level ratio armA/shipped < 1 at every n | 0.454 / 0.303 / 0.234 / 0.133 | HIT |
| D4 | gates pass, 24 cells complete | exact; 24/24 | HIT |

Ledger: 4 HIT + 0 MISS. Descriptive (no registered predictions):
armA alpha(Q_mean) 0.848 +/- 0.045, alpha(Q_pair) 0.813 +/- 0.037,
alpha(Q_max) 0.705 +/- 0.023; probability scale alpha(Q_pair_max_p)
1.013 +/- 0.061, alpha(Q_mean_p) 1.118 +/- 0.051.

OUTCOME-MAPPING EXECUTION (D2-above branch): the draft's two
disclosed-gap sentences are replaced by the scored result, worded as
arm-level consistency with the v2.5 direction and carrying the
mandatory sampled-max scope (no k = n rerun exists for v3); the
exp-main configuration sentence gains the v3 clause; ledger totals
move to 26 registrations / 119 units / 39 misses; run-directory counts
to 179 with 168 recoverable. Integration rides the already-reopened critique; the critique reads the post-integration state.
