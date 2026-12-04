# Pre-registration: RH3, TabPFN v3 on the deletion instrument: the higgs arms in both configurations, the exact supremum on magic in both, and the same-machine magic k = 32 reruns (the 2026-09-05 registrations, priorities 3 and 6)

Date 2026-09-05. Status: registered before any cell runs; the cells run on
the cloud platform NVIDIA A100 (instance <INSTANCE_ID>, NVIDIA A100 80 GB PCIe, driver 550, cuda,
fp32, TF32 off, deterministic algorithms with warn_only) after the
platform gate of the 2026-09-05 registrations section 3 has been recorded.
Author: the authors, executing priorities 3 and 6 of the 2026-09-05 schedule. Governing
protocols, unchanged: preregister_k12_tabpfn3_2026-08-04.md (the shipped
v3 arm, scheme B), preregister_v3defp_2026-08-11.md (the supported v3 arm,
t9 arm A), preregister_asks_1_4_2026-08-09.md ask 2 (the k = n exact
supremum, matched 64-512 window), preregister_c9_rms_2026-08-22.md
(stored deletion matrices and the root-mean-square pair statistic).

## Why six arms and not four

The schedule's priority 3 is the v3 higgs deletion arm in both configurations
and v3's exact-supremum reruns on magic; priority 6 is the shipped v3
magic k = 32 arm rerun so its probability-scale statistics exist. The
exact-supremum arms are scored against a k = 32 arm by a paired per-seed
delta (ask 2's convention), and the schedule forbids mixing cells of one
arm across machines, so the k = 32 magic arms are rerun on the instance in
both configurations: the shipped rerun is priority 6, and the supported
rerun gives the supported exact arm its same-machine pair. The two
reruns also measure the platform effect on the deletion instrument,
against the MPS arms k12-magic-tabpfn3-B and v3defp-armA-inf-magic, by
the paper's own z.

## Protocol (fixed now)

Runner scripts/exp/influence_decay_tabpfn.py at the committed HEAD
(7fdf4b4 adds --store-matrix, an artifact flag that changes no statistic;
the instance's code tarball is that commit or later, echoed by the queue).
Every arm: --dataset as named, --ckpt tabpfn-v3-classifier-v3_default.ckpt,
--ns 64 128 256 512, --n-query 50 (clean-correct queries from the same
rng stream as every K7 to K13 arm), --seeds 0 1 2 3 4 5, --position-clean
(scheme B, two calls per row), --device cuda, single estimator, fp32.
Supported arms add --t9-arm A (FINGERPRINT_FEATURE=False through the
constructor-level override in _t9_arms.py); its determinism and effect
gates halt the run on failure.

| arm | tag | dataset | config | k | matrices |
|---|---|---|---|---|---|
| D1 | rh-v3-inf-higgs | higgs | shipped | 32 | no |
| D2 | rh-v3A-inf-higgs | higgs | supported (arm A) | 32 | no |
| D3 | rh-v3-inf-magic | magic | shipped | 32 | no |
| D4 | rh-v3A-inf-magic | magic | supported (arm A) | 32 | no |
| D5 | rh-v3-exact-magic | magic | shipped | n (--k 512) | --store-matrix |
| D6 | rh-v3A-exact-magic | magic | supported (arm A) | n (--k 512) | --store-matrix |

D3 is protocol-identical to k12-magic-tabpfn3-B and D4 to
v3defp-armA-inf-magic except for the machine; D1 and D2 are the same two
protocols with the dataset changed; D5 and D6 are ask 2's exact-supremum
protocol (k = 512 clamps to k = n at every cell) with the v3 checkpoint.
Outputs scripts/exp/rh_<arm>.json with logs and, for D5 and D6, the
per-cell matrices under scripts/exp/rh_<arm>_mats/; each manifested as
runs/<stamp>_<tag>. Queue: scripts/queues/run_rh3.sh (echoes this file's
sha256 and the code tarball name). Scorer: scripts/exp/rh_inf_score.py,
committed before any cell.

## Statistics (fixed now; the paper's conventions verbatim)

alpha = negated per-seed OLS slope of log stat on log n over the four
cells {64, 128, 256, 512}; mean over six seeds; SE = std (ddof 1) over
root six; t = (alpha - 1/2)/SE; a cut classifies at |t| >= 3, below if
alpha < 1/2 and above if alpha > 1/2. Statistics: Q_pair_max, Q_pair,
Q_max, Q_mean on the margin scale and their probability-scale twins
(_p). Also per arm: the two-point registered window {256, 512} per seed
(c18_recompute.py's convention, for Table 12's registered column and the
registered-window universe of Appendix E); for D5 and D6 the paired
per-seed exact-minus-sampled delta against D3 and D4 respectively (same
seeds, supports and queries by the rng stream), mean and SE; the mean
per-row influence level ratio, geometric mean over cells of paired
Q_mean ratios, supported over shipped, per n; Q_pair_rms on both scales
from the stored matrices (rms_score.py's cell_stats, verbatim), with the
matrices' own Q_pair and Q_pair_max refit as the reproduction check
against the JSON statistics (relative 1e-6, halt). Platform measurement:
for D3 against k12-magic-tabpfn3-B and D4 against v3defp-armA-inf-magic,
z = |alpha_platform - alpha_mps| over the root sum of squared SEs on every
statistic (t9_score.py's statistic), printed with the raw alphas.

## Predictions (honest priors, decided now)

- E1: D1, alpha(Q_pair), margin, three-way at 3 SE: below 0.35,
  unclassified 0.55 (modal), above 0.10. (v2.5 shipped on higgs reads
  0.374 (0.123), unclassified; v3 shipped on magic 0.313 (0.058), below.)
- E2: D2, alpha(Q_pair), margin, three-way: above 0.50 (modal),
  unclassified 0.40, below 0.10. (v2.5 supported on higgs 0.563 (0.135),
  unclassified; v3 supported on magic 0.813 (0.037), above.)
- E3: paired per-seed delta of alpha(Q_pair_max), D2 minus D1 on higgs,
  positive at >= 2 SE (v2.5 on higgs moved 0.38 to 0.53; v3 on magic
  +0.389 at 8.0 SE). Prior 0.70.
- E4: Q_mean level ratio, D2 over D1, below 1 at every n. Prior 0.80.
- E5: D5, alpha(Q_pair_max) at k = n on magic classifies BELOW 1/2 at
  >= 3 SE (every magic exact-supremum rerun of every family did: -21.2,
  -5.0, -4.4, -4.5, -3.4). Prior 0.80.
- E6: D6, alpha(Q_pair_max) at k = n on magic classifies BELOW (the
  supported v2.5 on magic read 0.22 at -5.0). Prior 0.70.
- E7a, E7b: mean-type k-invariance, |alpha_exact(Q_pair) -
  alpha_sampled(Q_pair)| <= 0.05, D5 against D3 and D6 against D4 (paired;
  the Table 2 caption's "deltas at most 0.04" is the record). Prior 0.75
  each.
- E8: D6, alpha(Q_pair) at k = n on magic ABOVE 1/2 at >= 3 SE (its
  sampled value 0.813 at +8.6, and mean-type exponents are k-invariant).
  Prior 0.75.
- E9: D5, alpha(Q_pair) at k = n on magic, three-way: below 0.50 (modal),
  unclassified 0.45, above 0.05 (its sampled value 0.313 at -3.2, a
  marginal classification).
- E10a, E10b: platform reproduction of the MPS arms: z <= 0.01 on both
  alpha(Q_pair_max) and alpha(Q_pair), margin scale, for D3 against
  k12-magic-tabpfn3-B and D4 against v3defp-armA-inf-magic. Prior 0.35
  each. A miss is the measured platform effect on the deletion
  instrument and is printed as a number beside the two alphas.
- E11: every arm complete and gated: 24 rows per arm, k = n on every
  D5/D6 row, the t9 gates exact on D2, D4, D6, the matrices' refit
  reproducing the JSON statistics at 1e-6. Prior 0.90. Halt on failure:
  the failing arm's cells stay a dash, disclosed.

Fourteen units. Descriptives, no prediction attached: the probability-
scale twins of every cut (Table 2's right block for the v3 rows, Table
10's v3 rows on both scales and both windows); the two-point
registered-window fits (Table 12's v3 higgs cells; the sixteen-row
universe of Appendix E's registered-window paragraph); Q_pair_rms for
v3 at k = n on magic in both configurations (Table 11's RMS column).

## Outcome mapping, binding wording (decided now)

Cells, either branch: Table 2's v3 rows fill from the instance arms with the
platform line of the gate's tier (mean-type higgs cells and their t
from D1 and D2; exact-supremum magic cells from D5 and D6; the
probability-scale higgs cells from D1 and D2; the shipped magic
probability cell from D3). Table 11 gains two rows, "TabPFN v3 & magic"
and "v3 defing. & magic", k = 32 columns from D3 and D4, k = n from D5
and D6, the RMS column from the matrices, one machine per row. Table 12
gains v3's higgs cells from D1. Table 10's v3 rows fill from D1 and D3
(both instance, one machine per row). S10 rows for Tables 2, 10, 11, 12 and
Section 4.4 gain the six tags; S11 gains the record paragraph; the
ledger totals are recomputed from the registration files.

The machine question Table 2's shipped-v3 magic row raises (its margin
cells are the MPS K12 values the paper's sentences cite, its probability
cell would be the instance's) is not decided here: the report prints D3's
margin-scale alphas beside K12's with the z, and we decide whether
the row prints K12's margin values with the instance's probability value and a
footnote, or the instance's values throughout. Nothing in the main text is
softened either way.

Sentences that change truth on a HIT, drafted in the paper's voice:
Table 2's caption, "the shipped v3 arm ran margin-only": deleted once D3
prints. Table 10's notes, "TabPFN v3 was not re-measured (margin scale
only, Table 2)": becomes the v3 rows. Appendix E, "TabPFN v3 was
measured on magic only, pre-registered in the git-anchored K12
registration": gains "and on higgs in the 2026-09
(supplement S11)". Appendix G, "a sampled-max statement, since no
exact-supremum rerun exists for v3": replaced by the exact-supremum
value with its t. Section 4.4's second reading, "on the exact supremum
every [rerun] model on magic sits below 1/2, shipped and supported
TabPFN alike": stays true on E5 and E6 HIT and gains v3 in its
denominator; on a MISS of either the sentence is FALSE for that
configuration and goes to the top of the open-items list the moment it is scored,
with the value and its t, the wording ours. The
registered-window sentence's universe (fourteen rows, twenty-eight fits
in the 2026-09-05 edits' edit 19) becomes sixteen rows, thirty-two fits, and the
null on the sampled maximum is re-checked over the enlarged set by
c18_recompute.py with D1 and D2 added to its universe; any new
classification there is branch B of the decision record and goes to
the open-items list. The Holm family: mult_score.py's TABLE1 gains the shipped
v3-higgs arm and EXACT gains both v3 exact-supremum arms; the supported
k = 32 cuts stay outside the family as Appendix E's not-mapped sentence
discloses for their v2.5 siblings; the 106 and 22 are recomputed, never
edited.

E1 and E2 land in Table 2 whichever way; E3 and E4 in Appendix G's v3
paragraph beside the magic values; E7 in the Table 2 caption's
k-invariance clause (a miss names the delta, as the caption's rule is);
E10 in the platform paragraph of the reproducibility statement and S9.

## Cost cap and deviation policy

Priced from the MPS artifacts: k12 ran at 0.7 to 1.0 s per call, 24
cells of about 65 calls, about 25 min per k = 32 arm on the MPS; the
exact arms are 5,760 deleted rows, two calls each, about 1.6 h per arm
at 0.5 s per call. On the NVIDIA A100 the four k = 32 arms are priced at 15 min
each and the two exact arms at 1 h each, about 3.5 GPU-hours in all.
Cap: 3 h per exact arm; if the n = 512 cells are incomplete at the cap
the arm is scored on 64-256 with the window stated (the Mitra descope
precedent), disclosed. Deviations logged here as dated addenda and
disclosed at scoring; no scoring before an arm's 24 cells exist or its
cap fires; no mid-run scoring.
