# Pre-registration: closure arms (TabICLv2 magic spread; defingerprinted extension spread; TabFM-magic exact supremum; Mitra-higgs 4096) and one caption correction

Date 2026-08-18 about 05:40. Status: registered before any cell runs. Author: the authors, on
the authors' decision on a presentation revision preceded by cheap gap-closers
the critiques named. The critique is closed (2026-08-18,
the critiques); integrating anything from this file reopens it (it reopens anyway for the presentation revision).

Execution rules, binding: registration before run; scorer and
queue committed before any cell; strictly serial queue in the order
below (A, B, D CPU/MPS one arm at a time; the MPS owned by one arm at
a time); same-day scoring after registered counts complete; no
mid-run scoring; a runs/ manifest per arm; deviations to the deviations log
same day; every unit enters the ledger; no multiplicity correction.

## Arm A: TabICLv2 support-draw spread on MAGIC (the missing magic arm)

Why: the paper's limitations name "TabICLv2 has no magic spread arm";
the critique's q7 asked; every model's magic spread is steeper than its higgs
spread by 0.1-0.3, TabICLv2's higgs is -0.28, so this arm has a REAL
chance of reaching the bar in the shipped window. Better known now.
Protocol: variance_vs_n.py --model tabicl --dataset magic --ns 64 128
256 512 1024 --reps 24 --order-reps 8 --n-query 50 --device cpu
--store-probs (the ask-4/K10 row; CPU reproduces production exactly
for TabICLv2). Cost ~1-2 min. Statistics: the K10 row (slope over
unconfounded cells; 10^4 query bootstrap; paired support-resampling CI
and P(attain); consistency gate 1e-9). Scorer: c7_score.py.
Predictions:
- A1: slope > -0.5 in the shipped window. Prior 60 (genuinely
  uncertain; TabICLv2's k = n magic exponent is 0.33 and its spread
  levels on magic are unknown).
- A2: support CI entirely above -0.5. Prior 55.
- A3: every cell unconfounded (V >= 3F). Prior 95.
Outcome mapping, binding both ways:
- A1 HIT (short): Table 2 gains the row; the limitations' "TabICLv2 has
  no magic spread arm" retires; the abstract count becomes "eleven
  checkpoint-dataset arms, four families"; the intro's list unchanged;
  App D's TabFM why-late clause gains "TabICLv2's magic arm likewise".
- A1 MISS (attains at the point estimate; A2 decides resolved vs at
  the bar): HEADLINE-GRADE. The lead sentence "No trained model we
  measured attains the guaranteed rate in its shipped window ... or
  over the higgs extensions" DIES in its current form at every site:
  abstract -> "Of eleven checkpoint-dataset arms in the shipped window
  ($n \le 1024$; four families), one attains the guaranteed rate,
  TabICLv2 on magic [resolved / at the bar, unresolved]; the other ten
  do not, nor do the higgs extensions; on magic no late TabPFN crossing
  survives overlap correction ..."; intro finding (1) rewritten in the
  same form; 4.1's trained-arms passage leads with the attaining arm and
  its dataset dependence (higgs -0.28, short); the conclusion's "No
  shipped trained model we measured attains" -> "One trained arm of
  eleven attains (TabICLv2 on magic); ..."; the title slogan ("the rate
  is in the weights") SURVIVES (a weights-and-data-dependent rate,
  strengthened by a trained attainer beside trained non-attainers on the
  same architecture's other dataset); the claims table row 1 rewritten;
  Figure 1's magic panel gains the curve either way. If A2 MISSES with
  A1 MISS (point past the bar, interval straddling): "at the bar,
  unresolved", the S1 vocabulary. A3 MISS: confounded cells excluded and
  named; < 3 unconfounded -> inconclusive per registration.

## Arm B: defingerprinted extension spread (the critique item 6)

Why: 4.4/App K now say the spread is clean of the fingerprint channel on
the production window only; the extension cells were never rerun
defingerprinted, and a fresh fingerprint column per draw could inflate
across-draw spread where model spread is smallest (the 8192 cells).
Protocol: k10b_tabpfn.py --dataset magic (primary) then higgs
(secondary) --ns 64 128 256 512 1024 2048 4096 8192 --reps 48
--order-reps 8 --n-query 50 --device mps --t9-arm A --store-probs (the
ext1 arms' exact configuration plus arm A; k10b's built-in t9 gates:
exact repeat determinism, nonzero effect vs unmodified). Cost ~12 +
~25 min. Statistics: per n, level ratio sd_mean(arm A) / sd_mean(ext1
arm 0, stored) with the same 48 seeds (paired); the extension-window
(1024-8192) slope of arm A vs arm 0 with the paired draw-index
resampling CI of the delta (spread_support_ci.py convention, B = 10^4);
the shipped-window slope likewise. Reproduction gate: none needed (arm
0 is the stored ext1 arm; the arm-A rep-0 cell has no stored twin);
consistency gate 1e-9 on the new file.
Predictions:
- B1: magic level ratios within [0.95, 1.05] at every n incl. 2048-8192.
  Prior 65 (the production-window ratios were 0.98-1.04; the extension
  cells have smaller spread, so a fixed perturbation would show first
  at 8192).
- B2: magic extension-window slope delta (A minus 0) within +/-0.05.
  Prior 70.
- B3: higgs extension-window slope delta within +/-0.05. Prior 75.
- B4: both t9 gates pass on both datasets. Prior 90 (halt semantics).
Outcome mapping: B1/B2/B3 HIT -> 4.4 and App K state "measured clean of
the channel on the full grid to 8192 (level ratios [..])"; the
limitations' "extension cells not rerun defingerprinted" retires.
Any MISS -> the defingerprinted extension slopes are printed beside the
shipped ones in Table 2's caption and App D, the direction stated (a
ratio > 1 means the fingerprint inflates spread and the shipped slope
is FLATTER than the clean one, i.e. the shipped-arm readings are
conservative for the lead on higgs and anti-conservative for none of
the magic readings unless the clean slope reaches the bar); if the
defingerprinted v2.5-magic extension slope, overlap-corrected at the
kappa <= 1 ceiling, reaches -0.5, it is reported as a
configuration-dependent crossing in the registered vocabulary and the
abstract's magic clause gains "under the shipped default".

## Arm D: TabFM-magic exact supremum (the one un-rerun above-row)

Why: the critiques asked; every rerun above-boundary max
classification has collapsed at k = n; TabFM-magic's +4.2 SE above-row
"stands sampled-max because never rerun". Protocol:
influence_decay_tabfm.py --dataset magic --ns 64 128 256 512 --k 512
--n-query 50 --seeds 0 1 2 3 4 5 --device mps (k = min(512, n) = n at
every cell, the ask-2 convention; same supports/queries as the K11
sampled arm k11_magic_tabfm.json, per the shared run_cell rng). Cost
~2 h (n+1 calls per seed-cell; 0.4-1.6 s per call). Statistics
(ask2_score.py conventions): per-seed OLS over 64-512 for Q_pair_max,
Q_max, Q_pair, Q_mean, sampled (K11 file) vs exact (new file); t vs 1/2
from unrounded fits; paired per-seed deltas with SE. Scorer c7_score.py.
Predictions:
- D1: exact-sup alpha(Q_pair_max), margin, does NOT classify above 1/2
  at 3 SE (below or unclassified). Prior 85 (priors within: below 45,
  unclassified 40, above 15).
- D2: mean-type paired deltas (Q_pair, Q_mean) within +/-0.05 (the
  k-invariance seen on every other rerun arm). Prior 80.
Outcome mapping: D1 HIT -> Table 8 gains the TabFM row; 4.3's "TabFM's,
never rerun, stands sampled-max" RETIRES: "every rerun above-boundary
max classification collapses, TabFM's included; no un-rerun exception
remains"; the claims table's exact-sup row updated. D1 MISS (survives
above at 3 SE) -> "TabFM-magic is the one max-type above-classification
that survives the exact supremum" stated in 4.3 and Table 8, the
spectrum sentence unchanged. D2 MISS -> the mean-type deviation printed
with its size.

## Arm E: Mitra-higgs n = 4096 spread cell (the open bend)

Why: Table 2's caption names Mitra-higgs's single 1024->2048 local slope
(-0.39) as an open bend; "flat for Mitra" is a lead item. Protocol:
variance_vs_n.py --model mitra --dataset higgs --ns 4096 --reps 24
--order-reps 8 --n-query 50 --store-probs (deterministic Mitra harness;
per-cell rng independent across cells, so merging with
ext1_mitra_higgs_part1.json (64-2048) is bit-identical to a single
invocation, the ext1 registration's own argument). Cost: the 2048 cell
took 5962 s under contention (~1000 s projected); 4096 projected 1-3 h.
GATE (registered): the runner is launched with a wall-clock watchdog;
if the cell exceeds 4.0 h it is killed, the unit UNEVALUABLE, disclosed
(the ext1 40-min-gate precedent). Statistics: the merged full-grid
slope (64-4096) with support CI; the extension window {1024, 2048,
4096} slope with support CI and P(attain); the local slope 2048->4096.
Predictions:
- E1: full-grid slope > -0.5. Prior 85.
- E2: local slope 2048->4096 > -0.5. Prior 60 (the previous octave read
  -0.39; a bend could steepen).
- E3: extension-window (1024-4096) slope > -0.5 with support CI above.
  Prior 65.
Outcome mapping: E1/E3 HIT -> Table 2's Mitra ext row becomes a real
three-point extension fit; the "cost-descoped at 2048" clauses retire;
the caption's open-bend sentence is replaced by the measured local
slopes. E2/E3 MISS -> "Mitra-higgs bends toward the rate past 2048
(local slope X, extension fit Y [..])": the shipped-window "flat"
stands as a window statement, the intro's "flat for Mitra" gains "to
1024, bending past 2048", App D's discriminating-evidence sentence names
Mitra among the steepening arms, and the lead's higgs persistence
sentence is scoped to the arms that persist. UNEVALUABLE -> the open
bend stays open, stated.

## Item C (no arm): Table 3 caption correction

The witness accuracies in Table 3 come from the 200-query label-flip
runs (control_validity.py --n-query 200; this registration's parent,
preregister_c5_witness_2026-08-11.md, "Protocol per point": n_query
200; runs/2026-08-11T1425_wit1-a500-flip etc.), not 50 queries; the
caption's "(50 queries; binomial SE ~0.07)" conflated the spread arm's
query count with the diagnostic's. Corrected to 200 queries, SE ~0.035:
the attaining mixes' 0.54/0.51 vs trained 0.69 are ~3.1/3.7 SE apart on
the unpaired binomial approximation (per-query correctness vectors were
not stored, so no paired test), and the a = 0.125 column's 0.72 vs 0.69
stays within one SE. Sites: Table 3 caption, 4.1's parenthetical, the
claims-table witness row. Disclosed here and in the deviations log.

## Deviation policy

Deviations logged in the deviations log and disclosed at scoring; no scoring
before registered counts complete; the queue script run_c7.sh echoes
this file's sha256 at launch; scorer c7_score.py committed before any
cell.

## RESULTS, arm A (scored 2026-08-18 06:05, c7_score.py on c7_tabicl_magic_var.json; run dir runs/2026-08-18T0545_c7-tabicl-magic-var)

Cells 64-1024, R = 24, all unconfounded (V/F 6.1e4-2.1e5). Slope -0.370;
query CI [-0.452, -0.304]; support CI [-0.411, -0.331]; P(attain) 0.00.
- A1 HIT (slope > -0.5: -0.370, short).
- A2 HIT (support CI above -0.5).
- A3 HIT (every cell unconfounded).
Mapping applied (A1 HIT branch): Table 2 gains the TabICLv2-magic row;
the limitations' "TabICLv2 has no magic spread arm" retires; abstract
count "eleven checkpoint-dataset arms, four families" (also intro (1),
4.1, claims table row 1); App D's why-late clause gains TabICLv2's magic
arm; Figure 1's magic panel gains the curve (five arms).

## RESULTS, arm B (scored 2026-08-18 06:05, c7_score.py on c7_v25A_{magic,higgs}_var.json vs the stored ext1_v25_{magic,higgs}.json arm 0; run dirs runs/2026-08-18T0550_c7-v25A-magic-var, runs/2026-08-18T0601_c7-v25A-higgs-var)

Level ratios sd_mean(arm A, defingerprinted) / sd_mean(arm 0, shipped),
paired seeds:
- magic: 64 0.993, 128 1.020, 256 1.006, 512 0.985, 1024 0.995,
  2048 1.050, 4096 1.168, 8192 1.154.
- higgs: 64 0.992, 128 0.982, 256 1.038, 512 0.988, 1024 0.976,
  2048 0.966, 4096 0.971, 8192 0.959.
Extension-window (1024-8192) slopes, arm A vs arm 0:
- magic: -0.429 vs -0.508; delta +0.079, paired draw-index CI
  [+0.052, +0.110] (excludes zero).
- higgs: -0.130 vs -0.123; delta -0.007, CI [-0.030, +0.016].
Shipped-window (64-1024) slopes: magic -0.343 vs -0.338; higgs -0.123
vs -0.119.
t9 gates: magic and higgs both pass (exact repeat determinism max|dp| =
0; nonzero effect vs the unmodified model, 0.2481 on magic and 0.0927 on
higgs).
- B1 MISS (magic ratios leave [0.95, 1.05] at 4096 and 8192: 1.168,
  1.154; 2048 sits at the edge, 1.050).
- B2 MISS (magic extension delta +0.079, outside +/-0.05; resolved).
- B3 HIT (higgs delta -0.007).
- B4 HIT (both gates, both datasets).
Direction, stated as the mapping requires. The registered ratio is
clean/shipped; ratios ABOVE one at 4096 and 8192 on magic mean the
FINGERPRINTED (shipped) spread is the smaller one there, i.e. the
fingerprint column DEFLATES the magic spread at the two largest cells
(by 13-14%) and thereby STEEPENS the shipped extension fit (-0.51
against the clean -0.43). The registration's own parenthetical ("a
ratio > 1 means the fingerprint inflates spread and the shipped slope
is FLATTER") stated the inverse of what its own ratio definition
implies; the definition governs, the parenthetical is corrected here
and logged in the deviations log. Consequence for the readings: the shipped
v2.5-magic late crossing (-0.51, already reduced to short by the
overlap correction) is ABSENT in the defingerprinted configuration
(-0.43, no correction needed to read short), so the shipped-arm
readings on magic are ANTI-conservative for attainment (the
fingerprint makes the model look closer to the rate), the opposite of
the registration's guess; on higgs the spread is clean of the channel
to 8192 (B3), so the lead's higgs statements are unaffected. The
defingerprinted magic extension slope does not reach -0.5 (nor
corrected), so no configuration-dependent crossing is reported. The
production-window statement ("defingerprinted spread matches the
default at every n <= 1024") stands (ratios 0.985-1.020 to 1024,
1.05 at 2048).
Mapping applied (MISS branch): the defingerprinted extension slopes
printed beside the shipped ones in Table 2's caption and App D with the
direction; 4.4/App K's "extension cells not rerun defingerprinted"
replaced by the measured statement (higgs clean to 8192; magic clean to
2048, deflated 13-14% at 4096-8192 with the steepening quantified); the
limitations' clause retires; abstract's magic-crossing clause gains
"v2.5's absent with the fingerprint off".

## RESULTS, arm D (scored 2026-08-18 07:26, c7_score.py on c7_exact_tabfm_magic.json vs the stored k11_magic_tabfm.json; run dir runs/2026-08-18T0724_c7-exact-tabfm-magic, 24 cells, k = n at every cell, seeds 0-5, MPS)

Per-seed OLS over 64-512, margin scale, sampled (k = 32) -> exact (k = n),
mean (SE) over six seeds, t vs 1/2 from unrounded fits:
- alpha(Q_pair_max): 0.736 (0.057), above +4.2 -> 0.314 (0.054), BELOW
  t = -3.43; paired delta -0.422 (SE 0.023).
- alpha(Q_max): 0.735 (0.054) -> 0.303 (0.061), below t = -3.21;
  delta -0.432 (0.026).
- alpha(Q_pair): 0.764 (0.082) -> 0.745 (0.077), above t = +3.20;
  delta -0.019 (0.011).
- alpha(Q_mean): 0.806 (0.098) -> 0.793 (0.090), above t = +3.24;
  delta -0.012 (0.010).
- D1 HIT (exact-sup alpha(Q_pair_max) does not classify above; it
  classifies BELOW at 3.4 SE, the registered "below" sub-branch, prior
  45 within the 85).
- D2 HIT (mean-type paired deltas 0.019 and 0.012, within +/-0.05).
Mapping applied (D1 HIT branch): Table 8 gains the TabFM row (0.74 ->
0.31 (-3.4); 0.76 -> 0.75 (+3.2)); 4.3's "TabFM's, never rerun, stands
sampled-max" retires: every rerun above-boundary max classification
collapses, TabFM's included, and no un-rerun exception remains; the
claims table's exact-supremum row updated; App G's "TabFM was not
rerun" and Table 8's caption updated; the drop ranges printed in 4.3
(0.27-0.58 for Q_pair_max, 0.24-0.57 for Q_max) already contain
TabFM's 0.42 / 0.43.

## RESULTS, arm E (scored 2026-08-18 08:10, c7_score.py on c7_mitra_higgs_4096.json merged with the stored ext1_mitra_higgs_part1.json; run dir runs/2026-08-18T0804_c7-mitra-higgs-4096, one cell, R = 24, wall 1624 s, well inside the 4.0 h watchdog; V/F 1.0e5, unconfounded)

Level sd_mean(4096) = 0.0492 (2048: 0.0664; 1024: 0.0870).
- Full grid 64-4096: slope -0.176; query CI [-0.203, -0.150]; support CI
  [-0.210, -0.133]; P(attain) 0.00.
- Extension window 1024-4096 (three points): slope -0.412; query CI
  [-0.452, -0.371]; support CI [-0.477, -0.338]; P(attain) 0.004.
- Local slope 2048 -> 4096: -0.433 (1024 -> 2048 was -0.390).
- E1 HIT (full-grid slope > -0.5).
- E2 HIT (local 2048->4096 slope -0.433 > -0.5).
- E3 HIT (extension slope -0.412 > -0.5 with support CI above -0.5).
Mapping applied (E1/E3 HIT branch): Table 2's Mitra ext row becomes a
real three-point extension fit (-0.41 [-0.48, -0.34]); the
"cost-descoped at 2048" clauses retire; the caption's open-bend sentence
is replaced by the measured local slopes (-0.39, -0.43); the extension
record now reads Mitra -0.06 -> -0.41 to 4096 (short, resolved on the
support axis), stated where the higgs extensions are listed (4.1, App D
discriminating-evidence sentence, intro's "flat for Mitra" scoped to the
shipped window with the steepening named).
