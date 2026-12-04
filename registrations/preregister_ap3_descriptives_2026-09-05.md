# Pre-registration AP3: analysis-only descriptives from stored artifacts, registered as post-hoc before they run (the 2026-09-06 registrations, arm 3)

Date 2026-09-05 (filing stamp at the end of this file, from `date`; the file's
stat gives the second). Status: registered before the analysis runs; no new
model call is made. Author: the authors,
executing item 2 of the 2026-09-06 schedule. Critique item answered:
the critique ("report exact-supremum levels normalized by margin",
rescoring 3) and the critique's summary's second weakness ("a margin-scale spread on
pol and wilt can be computed from the stored per-support probabilities").

Both analyses are DESCRIPTIVE and POST HOC: they are registered here so that
the statistics are fixed before any number is seen, and they carry no
prediction and no unit. They enter the paper marked as post hoc descriptives
(the convention for recomputed analyses), never as classifications.

## (a) Exact-supremum worst-row levels normalized by the same-n median margin

Inputs, stored deletion matrices of the exact-supremum arms (k = n; file
n<n>_s<seed>.npz with D (k x q deletion margins), DP (probabilities), base,
basep, ki, si, sel): scripts/exp/rh_v25_exact_higgs_rms_mats and
rh_v25_exact_magic_rms_mats (shipped v2.5, platform), rh_v25A_exact_higgs_rms_mats
and rh_v25A_exact_magic_rms_mats (supported v2.5, platform),
rh_v3_exact_higgs_mats, rh_v3_exact_magic_mats, rh_v3A_exact_higgs_mats,
rh_v3A_exact_magic_mats (v3, both configurations, platform),
rh_tabfm_exact_higgs_mats and rh_tabfm_exact_magic_rms_mats (TabFM, platform),
rh_mitra_exact_higgs_laptop_mats (Mitra higgs, laptop, 64 to 256),
rh_mitra_exact_magic_rms_mats (Mitra magic, platform, 64 to 256),
rms_tabicl_higgs_mats and rms_tabicl_magic_mats (TabICLv2, laptop),
rh_refit_kn_higgs_rms_mats and rh_refit_kn_magic_rms_mats (refit logistic
regression and 5-NN, laptop; files <model>_n<n>_s<seed>.npz). Each directory's
run directory is the one its arm's manifest names in S10.

Statistics, per cell (n, seed): for each query q, the worst single-row
deletion effect W_q = max_i |D[i, q] - base[q]| over the n deleted rows (the
per-query object whose mean over queries is Q_max, _pairstat.py), and the
same-n median margin M = median_q |base[q]| over the cell's queries. The
normalized worst-row level is the median over queries of W_q / M (the
median, not the mean, so one saturated query does not carry the cell); also
printed: the mean over queries, and the probability-scale twin from DP and
basep (W_q^p = max_i |DP[i, q] - basep[q]|, normalized by the median
|basep - 1/2|, the probability margin). Per arm and n: mean and SE over the
six seeds; the negated OLS slope of log(median normalized level) on log n
over the arm's window, mean and SE over seeds, printed as a descriptive with
no t against any boundary. Output: scripts/exp/ap3_descriptives.json and a
markdown table in the results record; manifested as runs/<stamp>_ap3-descriptives
(the JSON's provenance names every input directory and its sha256 list).

## (b) Margin-scale spread on pol and wilt from the stored per-support probabilities

Inputs: scripts/exp/sa_pol.json and sa_wilt.json (arm SA, shipped TabPFN v2.5,
64 to 512, R = 24, 8 floor permutations, probabilities stored; laptop MPS;
runs/2026-08-22T1843_sa-pol and 2026-08-22T1841_sa-wilt), and the refit
anchors on the same datasets with stored probabilities: scripts/exp/rs_logreg_pol.json,
rs_logreg_wilt.json, rs_knnsqrt_pol.json, rs_knnsqrt_wilt.json, rs_xgb_pol.json,
rs_xgb_wilt.json (arm RS, laptop CPU).

Statistics: the stored per-support, per-query probabilities p[r, q] are mapped
to the margin scale m = log(clip(p, eps, 1)) - log(clip(1 - p, eps, 1)), the
deletion runners' convention with eps = 1e-12 (the paper's margin); the K10
statistic is then computed on m exactly as on p: the per-query SD across the
R supports, its mean over queries, the OLS slope of log SD on log n over 64
to 512, the paired support-resampled 95 percent interval (B = 10^4,
default_rng(0)), P(attain), and the order floor from the stored floor
matrices mapped the same way (V/F per cell; a cell is unconfounded at V >=
3F). Because clipping at 1e-12 turns a saturated probability into a margin of
27.6, the analysis also prints, per cell, the share of (support, query)
entries with p outside [1e-6, 1 - 1e-6] and the slope recomputed with eps =
1e-6, so a reader sees how much of the margin-scale spread is saturation.
The probability-scale slope on the same draws (Table 15's value) prints
beside each margin-scale slope. Vocabulary as Appendix S (attains, short,
resolved, at the bar) is applied to the margin-scale reading as a
description, with no unit.

## What is printed and where (decided now)

Either analysis's numbers enter the paper only as post hoc descriptives: (a)
as a short table in the appendix beside Table 11 or in supplement S11 ("worst
single-row deletion effect at the exact supremum, in units of the same-n
median margin") with one sentence in Section 4.4 or 4.5 in the paper's voice, drafted with the cells cited; (b) as two rows per
dataset in the strip's spread table (Table 15) or its notes ("margin scale")
with the saturation share, and one clause in the abstract's pol-and-wilt
sentence and in Section 4.2 in the paper's voice, again drafted, again
cited. Neither analysis moves any classification, enters the Holm family, or
changes a unit tally; the ledger records AP3 as a registration with zero
units (analysis only), stated.

## Cost

Minutes of laptop CPU (the matrices total under 2 GB; the bootstrap is 10^4
replicates per window). Machine: the laptop. Queue: scripts/exp/run_ap_laptop.sh
(echoes this file's sha256 and GIT_HEAD before the analysis).

## Filing stamp

Filed 2026-09-06T00:07:19 local time (this line appended by `date` at filing; the file's stat carries the same second). No cell of this registration has run at this time.
