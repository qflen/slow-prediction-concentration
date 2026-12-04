# Pre-registration: K3d, extend the Mitra decision arms to n = 1024 and 2048

Date 2026-08-02 about 02:40. Status: registered before any K3d cell runs.
Trigger: independent claim audit (the 2026-08-02 claim audit),
finding 2, verified independently before writing this file.

## 1. The problem, stated exactly

The 2026-07-31 registration section 7 makes the `n >= 256` fit the HEADLINE and
is binding on the writeup. With `n` in {64,128,256,512} that window holds only
TWO points, so a per-seed OLS slope is a two-point slope and its across-seed SE
balloons. Recomputed both ways (paired per-seed, trained minus own shuffled
control, `d log Q_mean / d log n`):

| dataset | all n (4 pts) | n >= 256 (2 pts) |
| --- | --- | --- |
| higgs | +0.654 (0.133), t = 4.9 | +0.359 (0.179), t = 2.0 |
| magic | +0.282 (0.047), t = 6.0 | +0.370 (0.167), t = 2.2 |
| higgs TabICL (negative control) | -0.079 (0.073), t = -1.1 | -0.016 (0.109), t = -0.1 |

The point estimates do not collapse in the registered window; they stay
positive and, notably, agree BETTER across datasets (+0.359 vs +0.370) than
the full-window estimates do (+0.654 vs +0.282). What collapses is power: the
SE roughly triples. The honest diagnosis is an underpowered window, not a
vanishing effect, and the fix is more `n`, not a better paragraph.

Separately verified and not in dispute: the LEVEL separation is enormous and
tightly measured at every individual `n` (trained/shuffled `Q_mean` ratio on
higgs 18.7x, 20.0x, 49.0x, 62.8x at n = 64,128,256,512, per-`n` log-ratio SEs
0.06 to 0.22), and it grows monotonically with `n` in both datasets. The
TabICL negative control's ratio is flat-to-shrinking (2.70x to 2.31x).

## 2. What K3d adds

`n` in {1024, 2048} appended to the existing four, Mitra trained and
shuffled-trunk, higgs and magic, deterministic fp32 harness, k = 32, 50
clean-correct queries, seeds 0-5. Everything else identical to K3c/K3b, so the
new cells extend the existing fits rather than replacing them.

This makes the registered `n >= 256` window a FOUR-point fit, at which point
the pre-registered headline and the full-range fit are both properly powered
and the section-7 requirement ("report both; if they disagree beyond their
CIs, that disagreement is the result") becomes answerable rather than
vacuous.

## 3. Cost, checked against the cheapest design that answers it

Measured fp32 deterministic cost scales ~ `n^0.99`: ~6.7 s/call at n = 512, so
~13 s/call at 1024 and ~27 s/call at 2048, times 33 calls per seed-cell.

| arm-dataset | n=1024 | n=2048 | per arm-dataset |
| --- | --- | --- | --- |
| 6 seeds | ~43 min | ~86 min | ~2.2 h |

Four arm-datasets (trained/shuffled x higgs/magic) = ~8.6 h, overnight.
Cheaper alternatives considered and rejected: (a) fewer seeds at large n
(seed variance is the binding noise, per the k3b design revision, so this is
the wrong axis to cut); (b) n = 1024 only (leaves a 3-point window, still
weak, saves 4 h of an overnight run that costs nothing in attention);
(c) k = 16 to halve cost (Q_mean is unbiased at any k, but Q_max comparability
requires k fixed across ALL n and both models, and changing k mid-grid would
break every Q_max comparison in the paper).
Not run: spambase (flagged, excluded from headline pooling; extending it buys
nothing), TabICL at 1024/2048 on higgs/magic (cheap on MPS, ~15 min total, so
included for free to keep the comparison column matched).

## 4. Predictions, registered before the run

1. Mitra trained `alpha(Q_mean)` over `n >= 256`, four points: between -0.4
   and -0.8 on both datasets, with SE at or below 0.10 (i.e. the current
   0.18-0.19 roughly halves once the window is 4 points).
2. Paired trained-minus-control slope difference over `n >= 256` stays
   positive on both datasets at t >= 3.
3. The trained/shuffled `Q_mean` ratio keeps growing at 1024 and 2048 on both
   datasets (monotone in `n`).
4. TabICL trained-minus-control paired slope difference over `n >= 256` stays
   consistent with zero (negative control).

If prediction 2 fails, the registered-window separation is genuinely weak, the
paper says so in those words, and the headline claim is demoted to the
level-based statement (which does not depend on any fit) with the slope
reported as underpowered. That fallback is registered here in advance so it
cannot be improvised later.

## 5. Reporting rule, binding

Every table reports BOTH fit windows: all-`n` (6 points after K3d) and
`n >= 256` (4 points). Neither is dropped, whichever is more favourable.

---

## Scope revision, 2026-08-02 ~about 16:30, on a 4x cost miss

**The registered cost estimate was wrong by 4x.** Section 3 estimated ~2.2 h
per arm-dataset from an assumed ~13 s/call at n=1024 and ~27 s at n=2048.
Measured on the running arm: n=1024 cells take 593 to 1392 s (mean ~900 s) and
n=2048 cells take 3690 to 4770 s (mean ~4200 s), i.e. ~70 min per seed-cell.
Per arm-dataset that is 8.5 h, and the registered four-arm plan is ~34 h
remaining rather than 8.6 h total. Logged as a budget-discipline failure: the
extrapolation used the fp32-vs-bf16 speedup measured at n=64 and assumed it
held at 32x the context, which it does not.

**Revised design, and why it is the cheapest one that answers the question.**
The purpose of K3d is to give the pre-registered `n >= 256` window more than
two points. Going 2 -> 3 points (adding n=1024) costs ~1.5 h per arm and
removes most of the degrees-of-freedom problem. Going 3 -> 4 (adding n=2048)
costs a further ~7 h per arm for one more point. The marginal value is not
worth 28 h of CPU on the secondary dataset.

| arms | n added | rationale |
| --- | --- | --- |
| higgs trained, higgs shuffled | 1024 AND 2048 | primary dataset, carries the headline separation; the trained arm is already most of the way through n=2048, and a paired control must share its `n` grid |
| magic trained, magic shuffled | 1024 only | replication dataset; a 3-point registered window is sufficient to show the separation is not an artifact of the sub-floor cells |

Cost after revision: ~15 h instead of ~34 h.

**Binding on reporting**: the two datasets now have different `n` grids above
the floor (higgs to 2048, magic to 1024). Every table states the grid per row.
No fit mixes them, and the paired trained-vs-control comparisons remain
within-dataset and therefore unaffected. Nothing already collected is
discarded.

---

## K3d higgs trained arm landed, 2026-08-02 about 23:20: registered prediction 1 MISSES, and the miss is curvature

Merged k3c + k3d cells, Mitra trained, higgs, 6 seeds:

| window | alpha(Q_mean) |
| --- | --- |
| all n (6 pts, 64-2048) | -0.588 (0.081) |
| n >= 256 (4 pts, registered headline) | **-0.867 (0.077)** |

Registered prediction 1 said the 4-point registered window would land in
[-0.8, -0.4] with SE <= 0.10. Measured -0.867: OUTSIDE the interval (by 0.067,
marginal at its 0.077 SE), precision met. Scored as a MISS.

What the extension actually reveals: the trained Mitra curve is not a single
power law over 1.5 decades. Local log-log slopes: 256->512 about -0.65,
512->1024 about -1.10, 1024->2048 about -0.75. The escape from contraction is
strongest below n~512 and the curve steepens toward (but stays above) the
posterior rate at larger n. Q_mean levels remain far above the architecture's
(n=2048 trained 0.0061; control cells at 1024/2048 land overnight, ratio
computable then; at n=512 the paired ratio was 62.8x).

Predictions 2 (paired t>=3 in the registered window) and 3 (level ratio keeps
growing) are evaluable when the shuffled 1024/2048 cells land. Binding on the
writeup regardless of their outcome: the paper reports BOTH windows plus the
per-n level ratios, states the curvature plainly, and does not describe
Mitra's departure as a constant exponent. If the paired registered-window test
lands below t=3, the registered fallback (demote the slope claim to the
level-based statement) fires exactly as written in section 4.

---

## Prediction 4 RESULTS, scored 2026-08-18 (LATE; disclosed)

Surfaced by the blind audit (the 2026-08-18 claim audit):
the TabICL negative-control cells this registration added (n = 1024 and
2048, trained and shuffled-trunk, higgs and magic; scripts/exp/
k3d_{higgs,magic}_tabicl(_shuf).json, complete 2026-08-02 11:55-12:13,
runner influence_decay.py at commit 8faa5e2, HEAD at launch) were never
scored against prediction 4, never manifested, and never cited; the
2026-08-04 miss ledger's exclusion list named prediction 3 as never
scored but omitted prediction 4. Scored now, sixteen days late, against
the registered criterion verbatim ("TabICL trained-minus-control paired
slope difference over n >= 256 stays consistent with zero"): per-seed
OLS of log Q_mean on log n over n in {256, 512, 1024, 2048} (base cells
from k3b_tabicl(_shuf).json on higgs and repl_magic_tabicl(_shuf).json
on magic, extension cells from the K3d files), trained minus
shuffled-trunk, six paired seeds:

| dataset | paired difference | t |
| --- | --- | --- |
| higgs | -0.010 (0.018) | -0.56, consistent with zero |
| magic | +0.109 (0.032) | +3.37, NOT consistent with zero (the trunk-shuffled copy contracts faster than the trained model over 256-2048) |

Outcome: MISS (one unit, the prediction line's joint statement fails on
magic; the higgs half holds). Full-window (64-2048) differences for the
record: higgs -0.049 (0.034), magic +0.060 (0.037). Ledger 170/51 ->
171/52. The four artifact files are manifested today
(runs/2026-08-02T1155_k3d-higgs-tabicl, T1200_k3d-higgs-tabicl-shuf,
T1210_k3d-magic-tabicl, T1213_k3d-magic-tabicl-shuf; provenance
corrected to the producing revision 8faa5e2 as for the k6b precedent)
and reported in the paper where the TabICLv2 control comparison is
made (Section 4.2's separations sentence and Appendix G's K3d
passage), with the late scoring disclosed in Appendix P and in
the deviations log. Prediction 3 (Mitra level ratio keeps growing at 1024
and 2048 on both datasets) remains on the never-unambiguously-scored
exclusion list as before, and the reason is stated precisely now
(corrected 2026-08-18 after the artifact check): no Mitra magic
extension cell exists at all (the revised design's magic-1024 cells
never ran), so the "both datasets" criterion has no evaluable magic
half, and the higgs half is non-monotone at the point estimate
(62.8x -> 57.2x -> 67.0x, the dip inside its ~0.1 log-ratio SE) with no
registered bar for "keeps growing"; App F/G print the ratios.
