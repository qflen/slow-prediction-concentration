# Pre-registration: RH8, the two weight-randomized copies on the magic spread instrument (the 2026-09-05 registrations, priority 8)

Date 2026-09-05. Status: registered before any cell runs; the cells run on
the cloud platform instance after the platform gate of the 2026-09-05 registrations section
3 has been recorded. Author: the authors, executing priority 8 of the 2026-09-05 schedule: Table 1's
"--" cells for "Mitra shuffled" and "TabICLv2 full-shuffled" on magic.
Governing protocols, unchanged: preregister_k10_variance_2026-08-03.md
(the K10 spread statistic), preregister_c5_smallclosures_2026-08-11.md
(arm sc1: the Mitra-shuffled spread with stored probabilities, R = 24,
order-reps 8) and preregister_g8_tabicl_shuffle_2026-08-05.md with
preregister_asks_1_4_2026-08-09.md's ask-4 rider (the full-scope TabICLv2
copy's spread arm, R = 24, order-reps 8, stored probabilities). The
checkpoints are the stored ones: scripts/exp/mitra_shuffled_trunk.safetensors
(sha256 16939c67...) and scripts/exp/tabicl_v2_shuffled_full.ckpt (sha256
f607f1c1...), copied to the instance and checksummed.

## Protocol (fixed now)

- Arm C1, rh-mitra-shuf-magic-var: variance_vs_n.py --model mitra
  --dataset magic --state-dict scripts/exp/mitra_shuffled_trunk.safetensors
  --ns 64 128 256 512 1024 --reps 24 --order-reps 8 --n-query 50
  --store-probs; the deterministic harness on the instance's CPU
  (OMP_NUM_THREADS=8), as the higgs copy ran on the laptop's CPU.
- Arm C2, rh-tabicl-fullshuf-magic-var: variance_vs_n.py --model tabicl
  --dataset magic --model-path scripts/exp/tabicl_v2_shuffled_full.ckpt
  --device cuda --ns 64 128 256 512 1024 --reps 24 --order-reps 8
  --n-query 50 --store-probs (the higgs copy ran on the laptop's CPU; the
  instance runs it on the NVIDIA A100, the platform line covering the change).

Draws seeded 10_000 + r over the magic training pool (the same 24 draws
the trained Mitra, TabICLv2 and TabFM magic arms used); queries the first
50 held-out rows; order floor on draw 0's support. Outputs
scripts/exp/rh_<arm>.json with logs, manifested. Queue:
scripts/queues/run_rh8.sh (cpu and gpu queues). Scorer: rh_spread_score.py,
entries committed before any cell.

## Statistics (fixed now)

The K10 slope over the unconfounded cells of 64-1024, the paired
support-resampled 95 percent interval, P(attain), the query interval,
levels at 64 and 1024, local slopes (the 2026-09-05 record section 2's conventions).
Vocabulary as Appendix S.

## Predictions (honest priors, decided now; 6 units)

- M1: the Mitra-shuffled copy attains at the point on magic (slope <=
  -1/2). Prior 0.70 (its higgs copy reads -0.55; a near-constant readout
  averages at the central-limit rate on any dataset).
- M2: its support interval, three-way: entirely below -1/2 0.30,
  contains -1/2 0.60 (modal; the higgs interval [-0.68, -0.44] contains
  it), entirely above 0.10.
- M3: every Mitra-shuffled cell unconfounded (V >= 3F; the harness's
  floors read zero). Prior 0.95.
- T1: the TabICLv2 full-shuffled copy attains at the point on magic.
  Prior 0.60 (its higgs copy reads -0.502).
- T2: its support interval, three-way: entirely below 0.20, contains
  0.65 (modal; higgs [-0.60, -0.41]), entirely above 0.15.
- T3: every TabICLv2 full-shuffled cell unconfounded. Prior 0.90.

Descriptives: the absolute levels against the trained magic arms at
n = 64 and 1024 (Appendix D prints the higgs ratios, 20x and 160x); the
query intervals.

## Outcome mapping, binding wording (decided now)

Either branch: Table 1's two control rows fill their magic slope and
support-CI cells; Table 4 gains "Mitra shuffled & magic" and "TabICLv2
full-shuffled & magic" rows; S10's Section 4.3 row gains the two tags;
S11 the record paragraph; the ledger totals recomputed; both cells carry
the platform line of the gate's tier.

Section 4.3, "Two copies track the one-layer rate (Table 1)": on M1 and
T1 HIT the sentence stays true and gains "on both datasets" in the
author's voice; on a MISS for either copy the sentence gains its
dataset condition ("on higgs; on magic the <copy> reads <value>"), a
truth change, to the top of the open-items list the moment it is scored. Section
4.3's "on higgs, randomized weights track the rate at point estimates
and trained weights miss it, so the class admits the rate" is already
conditioned on higgs and stays true either way. Appendix D's level
sentence ("the bar-reaching copies vary about 20x and 160x less across
supports than the trained arms at n = 64") gains the magic ratios as
descriptives. The controls score no pass criterion (Appendix G: "no pass
criterion having been registered for the primary controls"), so no
classification word beyond Table 1's cells depends on these arms.

## Cost cap and deviation policy

Priced from the artifacts: the Mitra-shuffled higgs arm (sc1) ran in about
25 min of laptop CPU; the TabICLv2 full-shuffled higgs arm in minutes.
Caps: 2 h for C1, 1 h for C2; a capped arm is scored on its completed
cells with the window stated (K10's three-cell minimum), disclosed. No
scoring before an arm's five cells exist or its cap fires.
