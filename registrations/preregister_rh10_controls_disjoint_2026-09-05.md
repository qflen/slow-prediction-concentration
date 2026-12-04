# Pre-registration: RH10, the two weight-randomized copies on the disjoint higgs arm (the 2026-09-05 registrations, priority 10)

Date 2026-09-05. Status: registered before any cell runs; the cells run on
the cloud platform instance after the platform gate of the 2026-09-05 registrations section
3 has been recorded. Author: the authors, executing priority 10 of the 2026-09-05 schedule: Table 1's
"--" cells for "Mitra shuffled" and "TabICLv2 full-shuffled" on the
disjoint higgs columns. Governing protocols, unchanged:
preregister_c9_disjoint_higgs_2026-08-22.md (arm DH: the Mitra grid and
gates for the Mitra copy, the TabICLv2 grid and gates for the TabICLv2
copy) and the controls' registrations named in RH8. The checkpoints are
the stored ones (sha256 16939c67... and f607f1c1..., checksummed on the
instance).

## Protocol (fixed now)

- Arm K1, rh-mitra-shuf-dh-higgs: variance_vs_n.py --model mitra
  --state-dict scripts/exp/mitra_shuffled_trunk.safetensors --dataset
  higgs_full --disjoint --n-query 50, the DH Mitra grid: 64 to 1024 at
  R = 24 with order-reps 8, 2048 and 4096 with order-reps 2, 8192 with
  order-reps 2 under a 4 h cell gate (fallback: the identical first 12
  draws), the arm stopped at 6 h; the deterministic harness on the instance's
  CPU (OMP_NUM_THREADS=8).
- Arm K2, rh-tabicl-fullshuf-dh-higgs: variance_vs_n.py --model tabicl
  --model-path scripts/exp/tabicl_v2_shuffled_full.ckpt --device cuda
  --dataset higgs_full --disjoint --n-query 50, the DH TabICLv2 grid: 64
  to 8192 and 16,384 at R = 24 with order-reps 8, the conditional 32,768
  at R = 16 with 4 permutations under the 2 h rule; an out-of-memory
  failure ends the arm at the last completed n.

One n per invocation, as run_dh.sh. Outputs scripts/exp/rh_<arm>.json
(merged per n), manifested. Queue: scripts/queues/run_rh10.sh (cpu and gpu
queues). Scorer: rh_spread_score.py, entries committed before any cell.

## Statistics (fixed now)

The DH statistics (the 2026-09-05 record section 2), windows shipped 64-1024,
extension 1024-8192, long 1024-16,384 and ext32 where the cells exist.

## Predictions (honest priors, decided now; 6 units)

- K1a: the Mitra-shuffled copy attains at the point over 1024-8192 (prior
  0.60; a near-constant readout averages at the central-limit rate, and
  the higgs copy reads -0.55 on the shipped window).
- K1b: its disjoint shipped-window slope within 0.05 of the stored -0.55
  (0.50).
- K1c: every Mitra-shuffled cell unconfounded (0.95).
- K2a: the TabICLv2 full-shuffled copy attains at the point over
  1024-16,384 (0.55; its shipped copy reads -0.502).
- K2b: its disjoint shipped-window slope within 0.05 of the stored -0.502
  (0.50).
- K2c: every TabICLv2 full-shuffled cell unconfounded (0.90).

Descriptives: the support intervals and P(attain) on every window; the
32,768 cell if run; the absolute levels against the trained disjoint arms.

## Outcome mapping, binding wording (decided now)

Either branch: Table 1's two control rows fill their disjoint cells (the
1024-16,384 window for TabICLv2, 1024-8192 with a dagger for Mitra, as the
trained Mitra row prints); Table 5 gains the two arms' rows; S10's Section
4.3 row gains the tags; S11 the record paragraph; the ledger totals
recomputed; the platform line of the gate's tier.

Section 4.3's "on higgs, randomized weights track the rate at point
estimates and trained weights miss it, so the class admits the rate"
stays true on K1a and K2a HIT and gains "to 16,384 rows on disjoint
supports" in our voice; on a MISS for either copy the sentence
gains its window condition ("in the shipped window; on disjoint supports
past 1024 the <copy> reads <value>"), a truth change, to the top of
the open-items list the moment it is scored. No classification word depends on the
copies (Appendix G: no pass criterion registered for the primary
controls).

## Cost cap and deviation policy

Priced from the DH artifacts: the trained Mitra disjoint arm took 4.2 h
of laptop CPU to 8192; the copy runs the same grid, about 4 h on the instance's
CPU. The TabICLv2 copy: minutes to 8192, about 20 min with 16,384 and
32,768. Caps: the DH gates (6 h Mitra arm, 4 h TabICLv2 arm). A capped arm
is scored on its completed cells with the window stated, disclosed.
