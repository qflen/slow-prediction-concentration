#!/usr/bin/env python3
r"""Scorer for the deletion arms of the rh and ap batches.

Registered per batch in registrations/preregister_rh*_2026-09-*.md; the
scoring conventions follow ask2_score.py, kn_refit_score.py, and
c18_recompute.py:

- alpha = NEGATED per-seed OLS slope of log(stat) on log(n) over the window
  (full: {64, 128, 256, 512}; registered two-point: {256, 512}); mean over
  seeds; SE = std(ddof=1)/sqrt(S); t = (alpha - 1/2)/SE; |t| >= 3 classifies
  (below if alpha < 1/2, above if alpha > 1/2);
- statistics Q_pair_max, Q_pair, Q_max, Q_mean and their probability-scale
  twins (_p) where stored;
- paired contrasts are per-seed differences (same seeds, supports and
  queries by construction of the rng stream), mean and SE over seeds;
- the platform measurement is t9_score.py's z = |a - b| / sqrt(se_a^2 +
  se_b^2) on the fitted alphas;
- Q_pair_rms from stored deletion matrices is rms_score.py's cell_stats,
  copied verbatim, with the matrices' Q_pair and Q_pair_max refit as the
  reproduction check against the JSON statistics (relative 1e-6, halt).

Usage: python scripts/exp/rh_inf_score.py [--batch rh3] [--out path]"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import numpy as np

E = "scripts/exp"
NS_FULL = (64, 128, 256, 512)
NS_REG = (256, 512)
SEEDS = (0, 1, 2, 3, 4, 5)
STATS = ["Q_pair_max", "Q_pair", "Q_max", "Q_mean"]

# batch -> arms: tag -> dict(path, k ('32' or 'n'), dataset, config, ref (same-machine k=32 arm tag for exact arms),
#                             platform_ref (MPS artifact path for the platform z), mats (matrix dir or None))
ARMS = {
    "rh3": {
        "rh-v3-inf-higgs":   dict(path=f"{E}/rh_v3_inf_higgs.json",   k="32", dataset="higgs", config="shipped"),
        "rh-v3A-inf-higgs":  dict(path=f"{E}/rh_v3A_inf_higgs.json",  k="32", dataset="higgs", config="supported"),
        "rh-v3-inf-magic":   dict(path=f"{E}/rh_v3_inf_magic.json",   k="32", dataset="magic", config="shipped",
                                  platform_ref="runs/2026-08-04T0644_k12-magic-tabpfn3-B/metrics.json"),
        "rh-v3A-inf-magic":  dict(path=f"{E}/rh_v3A_inf_magic.json",  k="32", dataset="magic", config="supported",
                                  platform_ref="runs/2026-08-11T0615_v3defp-armA-inf-magic/metrics.json"),
        "rh-v3-exact-magic": dict(path=f"{E}/rh_v3_exact_magic.json", k="n", dataset="magic", config="shipped",
                                  ref="rh-v3-inf-magic", mats=f"{E}/rh_v3_exact_magic_mats"),
        "rh-v3A-exact-magic": dict(path=f"{E}/rh_v3A_exact_magic.json", k="n", dataset="magic", config="supported",
                                   ref="rh-v3A-inf-magic", mats=f"{E}/rh_v3A_exact_magic_mats"),
    },
}

ARMS["rh4"] = {
    # preregister_rh4_tabfm_mitra_2026-09-05.md; TabFM on cuda, Mitra on the instance's CPU (deterministic harness)
    "rh-tabfm-inf-higgs":  dict(path=f"{E}/rh_tabfm_inf_higgs.json",  k="32", dataset="higgs", config="1 view, fp32",
                                platform_ref="runs/2026-08-03T0144_k7-higgs-tabfm/metrics.json"),
    "rh-tabfm-inf-magic":  dict(path=f"{E}/rh_tabfm_inf_magic.json",  k="32", dataset="magic", config="1 view, fp32",
                                platform_ref="runs/2026-08-03T1442_k11-magic-tabfm/metrics.json"),
    "rh-tabfm-exact-higgs": dict(path=f"{E}/rh_tabfm_exact_higgs.json", k="n", dataset="higgs", config="1 view, fp32",
                                 ref="rh-tabfm-inf-higgs", mats=f"{E}/rh_tabfm_exact_higgs_mats"),
    "rh-mitra-inf-higgs":  dict(path=f"{E}/rh_mitra_inf_higgs.json",  k="32", dataset="higgs", config="det. harness, CPU",
                                platform_ref="runs/2026-08-04T1439_k13-mitra-higgs-merged/metrics.json"),
    "rh-mitra-exact-higgs": dict(path=f"{E}/rh_mitra_exact_higgs.json", k="n", dataset="higgs", config="det. harness, CPU",
                                 ref="rh-mitra-inf-higgs", mats=f"{E}/rh_mitra_exact_higgs_mats"),
}

ARMS["rh11"] = {
    # preregister_rh11_v3_exact_higgs_2026-09-05.md: v3 at the all-deletion maximum on higgs, both configurations,
    # the D5/D6 protocol; ref is the platform's own k = 32 twin (D1, D2) for the k-invariance units.
    "rh-v3-exact-higgs":  dict(path=f"{E}/rh_v3_exact_higgs.json",  k="n", dataset="higgs", config="shipped",
                               ref="rh-v3-inf-higgs", mats=f"{E}/rh_v3_exact_higgs_mats"),
    "rh-v3A-exact-higgs": dict(path=f"{E}/rh_v3A_exact_higgs.json", k="n", dataset="higgs", config="supported",
                               ref="rh-v3A-inf-higgs", mats=f"{E}/rh_v3A_exact_higgs_mats"),
    "rh-v3-inf-higgs":    dict(path=f"{E}/rh_v3_inf_higgs.json",    k="32", dataset="higgs", config="shipped"),
    "rh-v3A-inf-higgs":   dict(path=f"{E}/rh_v3A_inf_higgs.json",   k="32", dataset="higgs", config="supported"),
}

ARMS["rh4b"] = {
    # preregister_rh4b_mitra_exact_higgs_laptop_2026-09-05.md (conditional; references RH4 units F6a, F6b, F7): F6 completed on the
    # macOS system's CPU over 64 to 256; the k-invariance twin is the macOS system's own k13 arm (same machine).
    "rh-mitra-exact-higgs-laptop": dict(path=f"{E}/rh_mitra_exact_higgs_laptop.json", k="n", dataset="higgs",
                                        config="det. harness, laptop CPU", ns_full=[64, 128, 256], ref="k13-mitra-higgs",
                                        mats=f"{E}/rh_mitra_exact_higgs_laptop_mats"),
    "k13-mitra-higgs": dict(path="runs/2026-08-04T1439_k13-mitra-higgs-merged/metrics.json", k="32", dataset="higgs",
                            config="det. harness, laptop CPU", ns_full=[64, 128, 256]),
}

ARMS["rh7"] = {
    # preregister_rh7_rms_2026-09-05.md: the all-deletion arms rerun with stored matrices; repro_ref is the
    # stored arm each rerun reproduces (per-cell Q_pair/Q_pair_max, both scales, relative 1e-6).
    "rh-v25-exact-higgs-rms":   dict(path=f"{E}/rh_v25_exact_higgs_rms.json",   k="n", dataset="higgs", config="v2.5 shipped",
                                     mats=f"{E}/rh_v25_exact_higgs_rms_mats",  repro_ref="runs/2026-08-09T1744_ask2-exact-v25-higgs/metrics.json"),
    "rh-v25-exact-magic-rms":   dict(path=f"{E}/rh_v25_exact_magic_rms.json",   k="n", dataset="magic", config="v2.5 shipped",
                                     mats=f"{E}/rh_v25_exact_magic_rms_mats",  repro_ref="runs/2026-08-09T1826_ask2-exact-v25-magic/metrics.json"),
    "rh-v25A-exact-magic-rms":  dict(path=f"{E}/rh_v25A_exact_magic_rms.json",  k="n", dataset="magic", config="v2.5 supported",
                                     mats=f"{E}/rh_v25A_exact_magic_rms_mats", repro_ref="runs/2026-08-10T0155_ask2-exact-v25A-magic/metrics.json"),
    "rh-v25A-exact-higgs-rms":  dict(path=f"{E}/rh_v25A_exact_higgs_rms.json",  k="n", dataset="higgs", config="v2.5 supported",
                                     mats=f"{E}/rh_v25A_exact_higgs_rms_mats", repro_ref="scripts/exp/a4c_exact_v25A_higgs.json"),
    "rh-tabfm-exact-magic-rms": dict(path=f"{E}/rh_tabfm_exact_magic_rms.json", k="n", dataset="magic", config="TabFM 1 view",
                                     mats=f"{E}/rh_tabfm_exact_magic_rms_mats", repro_ref="runs/2026-08-18T0724_c7-exact-tabfm-magic/metrics.json"),
    "rh-mitra-exact-magic-rms": dict(path=f"{E}/rh_mitra_exact_magic_rms.json", k="n", dataset="magic", config="Mitra det. harness, CPU",
                                     mats=f"{E}/rh_mitra_exact_magic_rms_mats", repro_ref="runs/2026-08-11T2046_mex1-mitra-magic/metrics.json"),
    # pre-cell addendum of 2026-09-05 12:45 (preregister_rh7_rms_2026-09-05_addendum_1245.md): the platform's k = 32 twins of the two
    # shipped v2.5 rows that print as their own Table 11 rows; platform_ref is the macOS system production arm.
    "rh-v25-inf-higgs":         dict(path=f"{E}/rh_v25_inf_higgs.json", k="32", dataset="higgs", config="v2.5 shipped",
                                     platform_ref="runs/2026-08-05T0429_t9l-arm0-inf-higgs/metrics.json"),
    "rh-v25-inf-magic":         dict(path=f"{E}/rh_v25_inf_magic.json", k="32", dataset="magic", config="v2.5 shipped",
                                     platform_ref="runs/2026-08-05T0452_t9l-arm0-inf-magic/metrics.json"),
    "rh-refit-kn-higgs-rms":    dict(path=f"{E}/rh_refit_kn_higgs_rms.json",    k="n", dataset="higgs", config="refit logreg + 5-NN",
                                     mats=f"{E}/rh_refit_kn_higgs_rms_mats", repro_ref="scripts/exp/kn_refit_higgs.json", by_model=True),
    "rh-refit-kn-magic-rms":    dict(path=f"{E}/rh_refit_kn_magic_rms.json",    k="n", dataset="magic", config="refit logreg + 5-NN",
                                     mats=f"{E}/rh_refit_kn_magic_rms_mats", repro_ref="scripts/exp/kn_refit_magic.json", by_model=True),
}

# AP1 batch (preregister_ap1_vendor_default_2026-09-05.md): the conditional
# vendor-default deletion arms on magic, k = 32, against the single-estimator MPS arms (platform_ref) for the
# cross-machine descriptive and the alpha_near unit. AP4 batch (preregister_ap4_last_cells_2026-09-05.md):
# mex1 extended to n = 512 (the merged macOS system arm; matrices for the 512 cell only, mats_partial) against the
# macOS system's k13-mitra-magic arm, and the full-scope TabICLv2 copy's deletion cells (copy_ref: the trained arm
# whose base statistics the copy must differ from).
ARMS["ap1"] = {
    "ap-tabicl-vd-inf-magic": dict(path=f"{E}/ap_tabicl_vd_inf_magic.json", k="32", dataset="magic", config="TabICLv2 vendor default (8 est.)",
                                   platform_ref="runs/2026-08-03T1428_k11-magic-tabicl/metrics.json", mats=f"{E}/ap_tabicl_vd_inf_magic_mats"),
    "ap-tabfm-vd-inf-magic":  dict(path=f"{E}/ap_tabfm_vd_inf_magic.json",  k="32", dataset="magic", config="TabFM vendor default (32 views, bf16)",
                                   platform_ref="runs/2026-08-03T1442_k11-magic-tabfm/metrics.json", mats=f"{E}/ap_tabfm_vd_inf_magic_mats"),
}
ARMS["ap4"] = {
    "ap-mitra-exact-magic": dict(path=f"{E}/ap_mitra_exact_magic.json", k="n", dataset="magic", config="det. harness, laptop CPU (mex1 + 512)",
                                 ns_full=[64, 128, 256, 512], ref="k13-mitra-magic", mats=f"{E}/ap_mitra_exact_magic_mats", mats_partial=True),
    "k13-mitra-magic": dict(path="runs/2026-08-04T1509_k13-mitra-magic/metrics.json", k="32", dataset="magic",
                            config="det. harness, laptop CPU", ns_full=[64, 128, 256, 512]),
    "ap-tabicl-fullshuf-inf-higgs": dict(path=f"{E}/ap_tabicl_fullshuf_inf_higgs.json", k="32", dataset="higgs", config="full-shuffled TabICLv2 copy",
                                         copy_ref="runs/2026-08-03T0932_k7-higgs-tabicl/metrics.json"),
    "ap-tabicl-fullshuf-inf-magic": dict(path=f"{E}/ap_tabicl_fullshuf_inf_magic.json", k="32", dataset="magic", config="full-shuffled TabICLv2 copy",
                                         copy_ref="runs/2026-08-03T1428_k11-magic-tabicl/metrics.json"),
}

# units per batch: (id, text, kind, params). kinds:
#   threeway   (tag, stat, priors) -> reports below/unclassified/above at 3 SE; outcome MODAL HIT if the modal branch
#   below      (tag, stat)         -> HIT if classifies below at 3 SE
#   above      (tag, stat)         -> HIT if classifies above at 3 SE
#   delta_pos  (tag_a, tag_b, stat, se_mult) -> paired per-seed alpha delta (a - b) > 0 at >= se_mult SE
#   level_lt1  (tag_a, tag_b)      -> geometric-mean paired Q_mean ratio a/b < 1 at every n
#   kinv       (tag_exact, tag_sampled, stat, tol) -> |alpha_exact - alpha_sampled| <= tol (paired means)
#   platform_z (tag, stats, tol)   -> z <= tol on every named stat against the arm's platform_ref
#   complete   (tags)              -> 24 rows each; k == n on every row of exact arms; matrices reproduce JSON at 1e-6
#   cell_repro (tag, tol)          -> every cell's Q_pair, Q_pair_max and their _p twins within tol relative of the
#                                     stored arm named by the spec's repro_ref (the RMS registration's gate)
UNITS = {
    "rh3": [
        ("E1", "D1 shipped v3 higgs alpha(Q_pair) three-way at 3 SE (priors below .35, unclassified .55, above .10)",
         "threeway", ("rh-v3-inf-higgs", "Q_pair", {"below": .35, "unclassified": .55, "above": .10})),
        ("E2", "D2 supported v3 higgs alpha(Q_pair) three-way (above .50, unclassified .40, below .10)",
         "threeway", ("rh-v3A-inf-higgs", "Q_pair", {"above": .50, "unclassified": .40, "below": .10})),
        ("E3", "paired delta alpha(Q_pair_max), supported minus shipped, higgs, > 0 at >= 2 SE",
         "delta_pos", ("rh-v3A-inf-higgs", "rh-v3-inf-higgs", "Q_pair_max", 2.0)),
        ("E4", "Q_mean level ratio supported/shipped on higgs below 1 at every n", "level_lt1", ("rh-v3A-inf-higgs", "rh-v3-inf-higgs")),
        ("E5", "D5 shipped v3 magic alpha(Q_pair_max) at k = n below 1/2 at >= 3 SE", "below", ("rh-v3-exact-magic", "Q_pair_max")),
        ("E6", "D6 supported v3 magic alpha(Q_pair_max) at k = n below 1/2 at >= 3 SE", "below", ("rh-v3A-exact-magic", "Q_pair_max")),
        ("E7a", "k-invariance |alpha_exact(Q_pair) - alpha_sampled(Q_pair)| <= 0.05, shipped magic (D5 vs D3)",
         "kinv", ("rh-v3-exact-magic", "rh-v3-inf-magic", "Q_pair", 0.05)),
        ("E7b", "k-invariance, supported magic (D6 vs D4)", "kinv", ("rh-v3A-exact-magic", "rh-v3A-inf-magic", "Q_pair", 0.05)),
        ("E8", "D6 supported v3 magic alpha(Q_pair) at k = n above 1/2 at >= 3 SE", "above", ("rh-v3A-exact-magic", "Q_pair")),
        ("E9", "D5 shipped v3 magic alpha(Q_pair) at k = n three-way (below .50, unclassified .45, above .05)",
         "threeway", ("rh-v3-exact-magic", "Q_pair", {"below": .50, "unclassified": .45, "above": .05})),
        ("E10a", "platform: D3 vs k12-magic-tabpfn3-B (MPS), z <= 0.01 on alpha(Q_pair_max) and alpha(Q_pair)",
         "platform_z", ("rh-v3-inf-magic", ("Q_pair_max", "Q_pair"), 0.01)),
        ("E10b", "platform: D4 vs v3defp-armA-inf-magic (MPS), z <= 0.01 on alpha(Q_pair_max) and alpha(Q_pair)",
         "platform_z", ("rh-v3A-inf-magic", ("Q_pair_max", "Q_pair"), 0.01)),
        ("E11", "every arm complete and gated (24 rows; k = n on exact rows; matrices reproduce the JSON at 1e-6)",
         "complete", tuple(ARMS["rh3"])),
    ],
    "rh4": [
        ("F2a", "TabFM higgs alpha_p(Q_pair) (probability scale) three-way (above .45, unclassified .45, below .10)",
         "threeway", ("rh-tabfm-inf-higgs", "Q_pair_p", {"above": .45, "unclassified": .45, "below": .10})),
        ("F3a", "TabFM magic alpha_p(Q_pair) three-way (above .65, unclassified .30, below .05)",
         "threeway", ("rh-tabfm-inf-magic", "Q_pair_p", {"above": .65, "unclassified": .30, "below": .05})),
        ("F2b", "platform: TabFM higgs instance vs k7-higgs-tabfm (MPS), z <= 0.01 on alpha(Q_pair_max) and alpha(Q_pair)",
         "platform_z", ("rh-tabfm-inf-higgs", ("Q_pair_max", "Q_pair"), 0.01)),
        ("F3b", "platform: TabFM magic instance vs k11-magic-tabfm (MPS), z <= 0.01", "platform_z", ("rh-tabfm-inf-magic", ("Q_pair_max", "Q_pair"), 0.01)),
        ("F4a", "TabFM higgs alpha(Q_pair_max) at k = n below 1/2 at >= 3 SE", "below", ("rh-tabfm-exact-higgs", "Q_pair_max")),
        ("F4b", "k-invariance |alpha_exact(Q_pair) - alpha_sampled(Q_pair)| <= 0.05, TabFM higgs", "kinv", ("rh-tabfm-exact-higgs", "rh-tabfm-inf-higgs", "Q_pair", 0.05)),
        ("F4c", "TabFM higgs alpha(Q_pair) at k = n three-way (above .35, unclassified .55, below .10)",
         "threeway", ("rh-tabfm-exact-higgs", "Q_pair", {"above": .35, "unclassified": .55, "below": .10})),
        ("F5a", "platform: Mitra higgs instance CPU vs k13-mitra-higgs-merged (laptop CPU), z <= 0.01", "platform_z", ("rh-mitra-inf-higgs", ("Q_pair_max", "Q_pair"), 0.01)),
        ("F6a", "Mitra higgs alpha(Q_pair_max) at k = n (its window) below 1/2 at >= 3 SE", "below", ("rh-mitra-exact-higgs", "Q_pair_max")),
        ("F6b", "k-invariance, Mitra higgs on the exact arm's window", "kinv", ("rh-mitra-exact-higgs", "rh-mitra-inf-higgs", "Q_pair", 0.05)),
        ("F7", "every arm complete and gated (6 rows per n of its window; k = n on exact rows; matrices reproduce the JSON)",
         "complete", tuple(ARMS["rh4"])),
    ],
    "rh11": [
        ("E12", "shipped v3 higgs alpha(Q_pair_max) at k = n three-way (below .60, unclassified .35, above .05)",
         "threeway", ("rh-v3-exact-higgs", "Q_pair_max", {"below": .60, "unclassified": .35, "above": .05})),
        ("E13", "supported v3 higgs alpha(Q_pair) at k = n three-way (unclassified .55, above .35, below .10)",
         "threeway", ("rh-v3A-exact-higgs", "Q_pair", {"unclassified": .55, "above": .35, "below": .10})),
        ("E14a", "k-invariance |alpha_exact(Q_pair) - alpha_k32(Q_pair)| <= 0.05, shipped v3 higgs (vs D1)", "kinv", ("rh-v3-exact-higgs", "rh-v3-inf-higgs", "Q_pair", 0.05)),
        ("E14b", "k-invariance, supported v3 higgs (vs D2)", "kinv", ("rh-v3A-exact-higgs", "rh-v3A-inf-higgs", "Q_pair", 0.05)),
        ("E15", "shipped v3 higgs alpha(Q_pair_max) at k = n, registered two-point window, below at 3 SE", "below_reg", ("rh-v3-exact-higgs", "Q_pair_max")),
        ("E16", "both arms complete and gated (24 rows; k = n on every row; matrices reproduce the JSON at 1e-6)", "complete", ("rh-v3-exact-higgs", "rh-v3A-exact-higgs")),
    ],
    "rh4b": [
        ("F6a-L", "Mitra higgs alpha(Q_pair_max) at k = n over 64-256 below 1/2 at >= 3 SE (laptop)", "below", ("rh-mitra-exact-higgs-laptop", "Q_pair_max")),
        ("F6b-L", "k-invariance |alpha_exact(Q_pair) - alpha_k32(Q_pair)| <= 0.05 over 64-256, against the laptop's k13 arm", "kinv", ("rh-mitra-exact-higgs-laptop", "k13-mitra-higgs", "Q_pair", 0.05)),
        ("F7-L", "the laptop arm complete (18 rows, k = n on every row, matrices reproduce the JSON at 1e-6)", "complete", ("rh-mitra-exact-higgs-laptop",)),
    ],
    "ap1": [
        ("V10a", "TabICLv2 vendor default, magic, alpha(Q_pair) three-way at 3 SE (above .70, unclassified .25, below .05)",
         "threeway", ("ap-tabicl-vd-inf-magic", "Q_pair", {"above": .70, "unclassified": .25, "below": .05})),
        ("V10b", "|alpha_vd(Q_pair) - alpha_single(Q_pair) (k11-magic-tabicl, MPS)| < 0.15", "alpha_near", ("ap-tabicl-vd-inf-magic", "Q_pair", 0.15)),
        ("V10b'", "addendum 1: |alpha_vd(Q_pair) - alpha_single(Q_pair)| <= 1.5 pooled SE (the k11-magic-tabicl arm)", "alpha_near_se", ("ap-tabicl-vd-inf-magic", "Q_pair", 1.5)),
        ("V10c", "TabFM vendor default, magic, alpha(Q_pair) three-way (above .45, unclassified .45, below .10)",
         "threeway", ("ap-tabfm-vd-inf-magic", "Q_pair", {"above": .45, "unclassified": .45, "below": .10})),
        ("V10d", "|alpha_vd(Q_pair) - alpha_single(Q_pair) (k11-magic-tabfm, MPS)| < 0.15", "alpha_near", ("ap-tabfm-vd-inf-magic", "Q_pair", 0.15)),
        ("V10d'", "addendum 1: |alpha_vd(Q_pair) - alpha_single(Q_pair)| <= 1.5 pooled SE (the k11-magic-tabfm arm)", "alpha_near_se", ("ap-tabfm-vd-inf-magic", "Q_pair", 1.5)),
    ],
    "ap4": [
        ("L3a", "Mitra magic alpha(Q_pair_max) at k = n over 64-512 below 1/2 at >= 3 SE", "below", ("ap-mitra-exact-magic", "Q_pair_max")),
        ("L3b", "k-invariance |alpha_exact(Q_pair) - alpha_k32(Q_pair)| <= 0.05 over 64-512 against k13-mitra-magic", "kinv", ("ap-mitra-exact-magic", "k13-mitra-magic", "Q_pair", 0.05)),
        ("L3c", "the merged arm complete (24 rows, k = n on every row, the 512 matrices reproduce the JSON at 1e-6)", "complete", ("ap-mitra-exact-magic",)),
        ("L4a", "the full-shuffled TabICLv2 copy's alpha(Q_mean) above 1/2 at >= 3 SE on both datasets", "above_all", (("ap-tabicl-fullshuf-inf-higgs", "ap-tabicl-fullshuf-inf-magic"), "Q_mean")),
        ("L4b", "alpha(Q_pair) above 1/2 at >= 3 SE on both datasets", "above_all", (("ap-tabicl-fullshuf-inf-higgs", "ap-tabicl-fullshuf-inf-magic"), "Q_pair")),
        ("L4c", "both L4 arms complete (24 rows each) and the copy differs from the trained arm on every shared cell", "complete_copy", ("ap-tabicl-fullshuf-inf-higgs", "ap-tabicl-fullshuf-inf-magic")),
    ],
    "rh7": [
        ("G1", "v2.5 shipped higgs Q_pair_rms three-way (below .55, unclassified .40, above .05)", "threeway", ("rh-v25-exact-higgs-rms", "Q_pair_rms", {"below": .55, "unclassified": .40, "above": .05})),
        ("G2", "v2.5 shipped magic Q_pair_rms three-way (below .90, unclassified .09, above .01)", "threeway", ("rh-v25-exact-magic-rms", "Q_pair_rms", {"below": .90, "unclassified": .09, "above": .01})),
        ("G3", "v2.5 supported magic Q_pair_rms three-way (unclassified .55, above .30, below .15)", "threeway", ("rh-v25A-exact-magic-rms", "Q_pair_rms", {"unclassified": .55, "above": .30, "below": .15})),
        ("G4", "v2.5 supported higgs Q_pair_rms three-way (unclassified .70, below .20, above .10)", "threeway", ("rh-v25A-exact-higgs-rms", "Q_pair_rms", {"unclassified": .70, "below": .20, "above": .10})),
        ("G5", "TabFM magic Q_pair_rms three-way (unclassified .55, above .30, below .15)", "threeway", ("rh-tabfm-exact-magic-rms", "Q_pair_rms", {"unclassified": .55, "above": .30, "below": .15})),
        ("G6", "Mitra magic (64-256) Q_pair_rms three-way (unclassified .50, above .30, below .20)", "threeway", ("rh-mitra-exact-magic-rms", "Q_pair_rms", {"unclassified": .50, "above": .30, "below": .20})),
        ("G7", "logreg higgs Q_pair_rms three-way (above .95, unclassified .05)", "threeway", ("rh-refit-kn-higgs-rms:logreg", "Q_pair_rms", {"above": .95, "unclassified": .05, "below": 0.0})),
        ("G8", "logreg magic Q_pair_rms three-way (above .65, unclassified .35)", "threeway", ("rh-refit-kn-magic-rms:logreg", "Q_pair_rms", {"above": .65, "unclassified": .35, "below": 0.0})),
        ("G9", "5-NN higgs Q_pair_rms three-way (unclassified .50, below .35, above .15)", "threeway", ("rh-refit-kn-higgs-rms:knn", "Q_pair_rms", {"unclassified": .50, "below": .35, "above": .15})),
        ("G10", "5-NN magic Q_pair_rms three-way (unclassified .45, above .35, below .20)", "threeway", ("rh-refit-kn-magic-rms:knn", "Q_pair_rms", {"unclassified": .45, "above": .35, "below": .20})),
        ("G11", "R1 reproduces ask2-exact-v25-higgs at 1e-6 per cell (platform; prior .25)", "cell_repro", ("rh-v25-exact-higgs-rms", 1e-6)),
        ("G12", "R2 reproduces ask2-exact-v25-magic at 1e-6 (prior .25)", "cell_repro", ("rh-v25-exact-magic-rms", 1e-6)),
        ("G13", "R3 reproduces ask2-exact-v25A-magic at 1e-6 (prior .25)", "cell_repro", ("rh-v25A-exact-magic-rms", 1e-6)),
        ("G14", "R4 reproduces a4c-exact-v25A-higgs at 1e-6 (prior .25)", "cell_repro", ("rh-v25A-exact-higgs-rms", 1e-6)),
        ("G15", "R5 reproduces c7-exact-tabfm-magic and R6 reproduces mex1-mitra-magic at 1e-6 (prior .25 each)", "cell_repro", ("rh-tabfm-exact-magic-rms", 1e-6)),
        ("G15b", "R6 reproduces mex1-mitra-magic at 1e-6 (prior .25)", "cell_repro", ("rh-mitra-exact-magic-rms", 1e-6)),
        ("G16", "R7 and R8 reproduce kn-refit-higgs and kn-refit-magic at 1e-6 (same machine; prior .95)", "cell_repro", ("rh-refit-kn-higgs-rms", 1e-6)),
        ("G16b", "R8 reproduces kn-refit-magic at 1e-6 (prior .95)", "cell_repro", ("rh-refit-kn-magic-rms", 1e-6)),
        ("G17", "platform k = 32 twin, shipped v2.5 higgs: paired delta alpha_exact - alpha_k32 on Q_pair_max has the stored row's sign (negative; prior .90)", "delta_sign", ("rh-v25-exact-higgs-rms", "rh-v25-inf-higgs", "Q_pair_max", -1)),
        ("G18", "platform k = 32 twin, shipped v2.5 magic: the same (negative; prior .95)", "delta_sign", ("rh-v25-exact-magic-rms", "rh-v25-inf-magic", "Q_pair_max", -1)),
    ],
}

HALTS = []


def halt(m):
    HALTS.append(m); print(f"  HALT: {m}")


def load(path):
    if not os.path.exists(path):
        halt(f"missing artifact {path}"); return None
    rows = json.load(open(path))
    return [r for r in rows if isinstance(r, dict) and "seed" in r and "n" in r]


def per_seed_alphas(rows, stat, ns):
    out = []
    for s in sorted({r["seed"] for r in rows}):
        sub = sorted([r for r in rows if r["seed"] == s and r["n"] in ns and stat in r], key=lambda r: r["n"])
        if len(sub) < len(ns):
            continue
        out.append(-np.polyfit(np.log([r["n"] for r in sub]), np.log([max(r[stat], 1e-30) for r in sub]), 1)[0])
    return np.array(out)


def summarize(a):
    if len(a) < 3:
        return None
    m = float(a.mean()); se = float(a.std(ddof=1) / np.sqrt(len(a))); t = (m - 0.5) / se
    cls = "below" if (t <= -3) else ("above" if t >= 3 else "unclassified")
    return dict(alpha=m, se=se, t=float(t), cls=cls, seeds=len(a))


def fit_table(rows, ns):
    out = {}
    for st in STATS + [s + "_p" for s in STATS]:
        if any(st in r for r in rows):
            f = summarize(per_seed_alphas(rows, st, ns))
            if f:
                out[st] = f
    return out


def cell_stats_from_mats(z):  # rms_score.py, verbatim
    D, DP = z["D"], z["DP"]
    out = {}
    for tag, M in (("", D), ("_p", DP)):
        k = M.shape[0]
        iu = np.triu_indices(k, 1)
        P = M[:, None, :] - M[None, :, :]
        Pabs = np.abs(P[iu])
        out["Q_pair" + tag] = float(Pabs.mean(axis=0).mean())
        out["Q_pair_max" + tag] = float(Pabs.max(axis=0).mean())
        sq = (P[iu] ** 2)
        out["Q_pair_rms" + tag] = float(np.sqrt(sq.mean(axis=0)).mean())
        out["Q_pair_rms_global" + tag] = float(np.sqrt(sq.mean()))
    return out


def rms_rows(tag, spec, rows):
    """Recompute Q_pair/Q_pair_max from the matrices (halt on mismatch) and attach Q_pair_rms per row."""
    mats = spec.get("mats")
    if not mats or not os.path.isdir(mats):
        return None
    got = 0
    for r in rows:
        prefix = f"{spec['model']}_" if spec.get("model") else ""
        p = os.path.join(mats, f"{prefix}n{r['n']}_s{r['seed']}.npz")
        if not os.path.exists(p):
            if spec.get("mats_partial"):
                continue   # AP4 L3: matrices exist for the 512 cell only (registered so)
            halt(f"{tag}: matrix {p} missing"); continue
        cs = cell_stats_from_mats(np.load(p))
        for st in ("Q_pair", "Q_pair_max", "Q_pair_p", "Q_pair_max_p"):
            if st in r:
                rel = abs(cs[st] - r[st]) / max(abs(r[st]), 1e-30)
                if rel > 1e-6:
                    halt(f"{tag}: matrix refit of {st} at n={r['n']} seed={r['seed']} differs from the JSON (rel {rel:.2e})")
        r["Q_pair_rms"] = cs["Q_pair_rms"]; r["Q_pair_rms_p"] = cs["Q_pair_rms_p"]
        got += 1
    return got


def zstat(fa, fb):
    return abs(fa["alpha"] - fb["alpha"]) / np.sqrt(fa["se"] ** 2 + fb["se"] ** 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", default="rh3")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    arms, units = ARMS[a.batch], UNITS[a.batch]
    out_path = a.out or f"{E}/rh_inf_score_{a.batch}.json"
    R = {"batch": a.batch, "arms": {}, "units": []}
    data = {}
    # refit arms hold several models in one JSON: split into sub-arms "tag:model" with the same spec
    expanded = {}
    for tag, spec in list(arms.items()):
        if spec.get("by_model"):
            rows_all = load(spec["path"])
            if rows_all is None:
                continue
            for m in sorted({r.get("model") for r in rows_all}):
                sub = dict(spec); sub["model"] = m; sub["_rows"] = [r for r in rows_all if r.get("model") == m]
                expanded[f"{tag}:{m}"] = sub
        else:
            expanded[tag] = spec
    arms = expanded
    for tag, spec in arms.items():
        rows = spec.pop("_rows", None) if "_rows" in spec else load(spec["path"])
        if rows is None:
            continue
        ns = sorted({r["n"] for r in rows}); seeds = sorted({r["seed"] for r in rows})
        print(f"\n== {tag} ({spec['dataset']}, {spec['config']}, k={spec['k']}) rows={len(rows)} ns={ns} seeds={seeds}")
        # never score mid-run: an arm counts as finished once its run directory (the manifest,
        # written after the runner exits) exists; until then the halt prints and no fit does.
        # (a reference arm whose path already lies inside runs/ is a manifested production
        # directory and is finished by construction.)
        if not (spec["path"].startswith("runs/") or glob.glob(f"runs/*_{tag.split(':')[0]}")):
            halt(f"{tag}: no run directory yet (arm not finished); fits withheld")
            R["arms"][tag] = dict(spec=spec, rows=len(rows), unfinished=True)
            continue
        # the arm's fit window: registered ns_full, else the cells present within NS_FULL
        # (the Mitra exact arms end at 256 under their cost descope)
        NSF = tuple(spec.get("ns_full") or [n for n in NS_FULL if n in ns])
        spec["_ns_full"] = NSF
        expected = 6 * len(NSF)
        if len(rows) != expected:
            # a finished (manifested) arm with fewer rows was capped by its timeout: score its complete
            # cells with the window stated (the registrations' capped-arm rule); partial cells drop
            complete = tuple(n for n in NSF if sum(1 for r in rows if r["n"] == n) == 6)
            dropped = [(n, sum(1 for r in rows if r["n"] == n)) for n in NSF if n not in complete]
            if len(complete) < 2:
                halt(f"{tag}: {len(rows)} rows, expected {expected} for window {NSF}; fewer than two complete cells, fits withheld")
                R["arms"][tag] = dict(spec=spec, rows=len(rows), incomplete=True)
                continue
            print(f"  CAPPED: {len(rows)} rows of {expected}; window reduced to {complete}; dropped {dropped} (n, seeds)")
            spec["capped"] = dict(window=list(complete), dropped=dropped)
            rows = [r for r in rows if r["n"] in complete]
            NSF = complete; spec["_ns_full"] = NSF
        data[tag] = rows
        if spec["k"] == "n":
            bad = [r for r in rows if r.get("k") != r["n"]]
            if bad:
                halt(f"{tag}: {len(bad)} rows with k != n")
        nm = rms_rows(tag, spec, rows)
        full = fit_table(rows, NSF)
        reg = fit_table(rows, NS_REG) if all(n in ns for n in NS_REG) else {}
        rms = {}
        if nm:
            for st in ("Q_pair_rms", "Q_pair_rms_p"):
                f = summarize(per_seed_alphas(rows, st, NSF))
                if f:
                    rms[st] = f
            if spec.get("mats_partial"):
                cells_rms = {f"n{r['n']}_s{r['seed']}": {"Q_pair_rms": r["Q_pair_rms"], "Q_pair_rms_p": r["Q_pair_rms_p"]} for r in rows if "Q_pair_rms" in r}
                R["arms"].setdefault(tag, {})
                spec["_rms_cells"] = cells_rms
                print(f"  RMS cells (partial matrices, descriptive): {len(cells_rms)} rows: " + ", ".join(f"{k} {v['Q_pair_rms']:.4f}" for k, v in cells_rms.items()))
        print(f"  full window {NSF}:")
        for st, f in {**full, **rms}.items():
            print(f"    {st:14s} alpha {f['alpha']:+.3f} ({f['se']:.3f})  t {f['t']:+6.2f}  {f['cls']}")
        print("  registered two-point 256-512:")
        for st, f in reg.items():
            print(f"    {st:14s} alpha {f['alpha']:+.3f} ({f['se']:.3f})  t {f['t']:+6.2f}  {f['cls']}")
        levels = {n: float(np.mean([r["Q_mean"] for r in rows if r["n"] == n])) for n in ns}
        secs = float(np.mean([r.get("sec_per_call", np.nan) for r in rows]))
        R["arms"][tag] = dict(spec=spec, rows=len(rows), ns=ns, full=full, registered=reg, rms=rms, levels_Q_mean=levels,
                              sec_per_call_mean=secs, matrices=nm)
        if spec.get("platform_ref"):
            ref = load(spec["platform_ref"])
            if ref is not None:
                pf = fit_table(ref, NSF)
                zs = {}
                print(f"  platform vs {spec['platform_ref']}:")
                for st in STATS:
                    if st in pf and st in full:
                        z = zstat(full[st], pf[st]); zs[st] = float(z)
                        print(f"    {st:12s} instance {full[st]['alpha']:+.4f} ({full[st]['se']:.4f})  mps {pf[st]['alpha']:+.4f} ({pf[st]['se']:.4f})  z {z:.4f}")
                # per-cell raw distance on the primary statistic, too
                rm = {(r["n"], r["seed"]): r for r in ref}
                d = [abs(r["Q_pair_max"] - rm[(r["n"], r["seed"])]["Q_pair_max"]) / max(rm[(r["n"], r["seed"])]["Q_pair_max"], 1e-30)
                     for r in rows if (r["n"], r["seed"]) in rm]
                print(f"    per-cell Q_pair_max relative distance: max {max(d):.2e} median {np.median(d):.2e} over {len(d)} cells")
                R["arms"][tag]["platform"] = dict(ref=spec["platform_ref"], z=zs, mps=pf,
                                                  cell_rel_max=float(max(d)), cell_rel_median=float(np.median(d)))
        if spec.get("copy_ref") and os.path.exists(spec["copy_ref"]):
            tr = {(r["n"], r["seed"]): r for r in load(spec["copy_ref"]) or []}
            shared = [(r["n"], r["seed"]) for r in rows if (r["n"], r["seed"]) in tr]
            differs = [abs(r["Q_mean"] - tr[(r["n"], r["seed"])]["Q_mean"]) > 0 for r in rows if (r["n"], r["seed"]) in tr]
            R["arms"][tag]["copy_check"] = dict(ref=spec["copy_ref"], shared_cells=len(shared), all_differ=bool(differs and all(differs)))
            print(f"  copy check vs {spec['copy_ref']}: {len(shared)} shared cells, Q_mean differs on {sum(differs)}")
        if spec.get("ref") and spec["ref"] in data:
            sam = data[spec["ref"]]
            pd_ = {}
            print(f"  paired exact-minus-sampled deltas vs {spec['ref']}:")
            for st in STATS + [s + "_p" for s in STATS]:
                ae, as_ = per_seed_alphas(rows, st, NSF), per_seed_alphas(sam, st, NSF)
                if len(ae) == len(as_) == 6:
                    dd = ae - as_
                    pd_[st] = [float(dd.mean()), float(dd.std(ddof=1) / np.sqrt(6))]
                    print(f"    {st:14s} delta {dd.mean():+.3f} +/- {dd.std(ddof=1) / np.sqrt(6):.3f}")
            R["arms"][tag]["paired_delta"] = pd_

    def fit(tag, st, ns=NS_FULL):
        a_ = R["arms"].get(tag, {})
        return a_.get("full" if ns == NS_FULL else "registered", {}).get(st) or a_.get("rms", {}).get(st)

    print("\n== units ==")
    for uid, text, kind, prm in units:
        outcome, measured = "UNEVALUABLE", None
        try:
            if kind == "threeway":
                tag, st, priors = prm; f = fit(tag, st)
                if f:
                    measured = f; modal = max(priors, key=priors.get)
                    outcome = f"{f['cls'].upper()} ({'modal HIT' if f['cls'] == modal else 'non-modal branch'}; priors {priors})"
            elif kind == "below_reg":
                tag, st = prm; f = fit(tag, st, NS_REG)
                if f:
                    measured = f; outcome = "HIT" if f["cls"] == "below" else f"MISS ({f['cls']})"
            elif kind in ("below", "above"):
                tag, st = prm; f = fit(tag, st)
                if f:
                    measured = f; outcome = "HIT" if f["cls"] == kind else f"MISS ({f['cls']})"
            elif kind == "above_all":
                tags, st = prm; fs = {t: fit(t, st) for t in tags}
                if all(fs.values()):
                    measured = fs; outcome = "HIT" if all(f["cls"] == "above" for f in fs.values()) else "MISS (" + ", ".join(f"{t}: {f['cls']}" for t, f in fs.items()) + ")"
            elif kind == "alpha_near":
                tag, st, tol = prm
                blk = R["arms"].get(tag, {}).get("platform", {})
                f = fit(tag, st); pf = blk.get("mps", {}).get(st)
                if f and pf:
                    measured = dict(alpha=f["alpha"], ref_alpha=pf["alpha"], diff=f["alpha"] - pf["alpha"])
                    outcome = "HIT" if abs(f["alpha"] - pf["alpha"]) < tol else "MISS"
            elif kind == "alpha_near_se":
                tag, st, mult = prm
                blk = R["arms"].get(tag, {}).get("platform", {})
                f = fit(tag, st); pf = blk.get("mps", {}).get(st)
                if f and pf:
                    pooled = float(np.sqrt(f["se"] ** 2 + pf["se"] ** 2))
                    measured = dict(alpha=f["alpha"], ref_alpha=pf["alpha"], diff=f["alpha"] - pf["alpha"], pooled_se=pooled, ratio=abs(f["alpha"] - pf["alpha"]) / max(pooled, 1e-30))
                    outcome = "HIT" if abs(f["alpha"] - pf["alpha"]) <= mult * pooled else "MISS"
            elif kind == "complete_copy":
                ok = all(t in R["arms"] and not R["arms"][t]["spec"].get("capped")
                         and R["arms"][t]["rows"] == 6 * len(arms[t].get("_ns_full", NS_FULL))
                         and R["arms"][t].get("copy_check", {}).get("all_differ") for t in prm)
                measured = {t: dict(rows=R["arms"].get(t, {}).get("rows"), copy=R["arms"].get(t, {}).get("copy_check")) for t in prm}
                outcome = "HIT" if ok else "MISS"
            elif kind == "delta_pos":
                ta, tb, st, mult = prm
                if ta in data and tb in data:
                    W_ = arms[ta].get("_ns_full", NS_FULL)
                    d = per_seed_alphas(data[ta], st, W_) - per_seed_alphas(data[tb], st, W_)
                    m, se = float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))
                    measured = [m, se, m / se]; outcome = "HIT" if (m > 0 and m / se >= mult) else "MISS"
            elif kind == "delta_sign":
                ta, tb, st, sign = prm
                if ta in data and tb in data:
                    W_ = arms[ta].get("_ns_full", NS_FULL)
                    ae, as_ = per_seed_alphas(data[ta], st, W_), per_seed_alphas(data[tb], st, W_)
                    if len(ae) == 6 and len(as_) == 6:
                        d = float((ae - as_).mean())
                        measured = dict(delta=d, exact=float(ae.mean()), k32=float(as_.mean()))
                        outcome = "HIT" if (d < 0) == (sign < 0) else "MISS"
            elif kind == "level_lt1":
                ta, tb = prm
                if ta in data and tb in data:
                    rb = {(r["n"], r["seed"]): r["Q_mean"] for r in data[tb]}
                    ratios = {}
                    for n in arms[ta].get("_ns_full", NS_FULL):
                        rr = [r["Q_mean"] / rb[(n, r["seed"])] for r in data[ta] if r["n"] == n and (n, r["seed"]) in rb]
                        ratios[n] = float(np.exp(np.mean(np.log(rr)))) if rr else None
                    measured = ratios; outcome = "HIT" if all(v is not None and v < 1 for v in ratios.values()) else "MISS"
            elif kind == "kinv":
                te, ts, st, tol = prm
                if te in data and ts in data:
                    W_ = arms[te].get("_ns_full", NS_FULL)
                    d = per_seed_alphas(data[te], st, W_) - per_seed_alphas(data[ts], st, W_)
                    measured = [float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))]
                    outcome = "HIT" if abs(measured[0]) <= tol else "MISS"
            elif kind == "platform_z":
                tag, sts, tol = prm
                zs = R["arms"].get(tag, {}).get("platform", {}).get("z", {})
                if all(s in zs for s in sts):
                    measured = {s: zs[s] for s in sts}; outcome = "HIT" if all(zs[s] <= tol for s in sts) else "MISS"
            elif kind == "cell_repro":
                tag, tol = prm
                subs = [k_ for k_ in data if k_ == tag or k_.startswith(tag + ":")]   # by-model arms expand to tag:model
                worst, ncell = 0.0, 0
                for sub in subs:
                    spec_ = arms[sub]
                    if not (spec_.get("repro_ref") and os.path.exists(spec_["repro_ref"])):
                        continue
                    ref = [r for r in json.load(open(spec_["repro_ref"])) if isinstance(r, dict) and "seed" in r]
                    if spec_.get("model"):
                        ref = [r for r in ref if r.get("model") == spec_["model"]]
                    rm = {(r["n"], r["seed"]): r for r in ref}
                    for r in data[sub]:
                        key = (r["n"], r["seed"])
                        if key not in rm:
                            continue
                        ncell += 1
                        for st in ("Q_pair", "Q_pair_max", "Q_pair_p", "Q_pair_max_p"):
                            if st in r and st in rm[key]:
                                worst = max(worst, abs(r[st] - rm[key][st]) / max(abs(rm[key][st]), 1e-30))
                if subs:
                    measured = {"max_rel": worst, "cells": ncell}; outcome = "HIT" if (ncell and worst <= tol) else "MISS"
            elif kind == "complete":
                # a capped arm (window reduced to its complete cells) is not complete
                ok = all(t in R["arms"] and not R["arms"][t]["spec"].get("capped")
                         and R["arms"][t]["rows"] == 6 * len(arms[t].get("_ns_full", NS_FULL)) for t in prm) \
                    and not any("k != n" in h or "matrix" in h for h in HALTS)
                measured = {t: R["arms"].get(t, {}).get("rows") for t in prm}; outcome = "HIT" if ok else "MISS"
        except Exception as e:  # report, never hide
            outcome = f"UNEVALUABLE (error: {e})"
        R["units"].append(dict(id=uid, text=text, kind=kind, measured=measured, outcome=outcome))
        print(f"  {uid}: {text} -> {outcome}  (measured {measured})")
    json.dump(R, open(out_path, "w"), indent=1, default=float)
    print(f"\nwrote {out_path}")
    if HALTS:
        print(f"{len(HALTS)} halt(s):")
        for h in HALTS:
            print("  -", h)
        sys.exit(2)


if __name__ == "__main__":
    main()
