#!/usr/bin/env python3
r"""Scorer for the RH spread arms.

Registered per arm in registrations/preregister_rh*_2026-09-*.md; the
statistics follow the paper's scorers:

- consistency gate (halt): sd_mean recomputed from the stored per-support
  probability matrix matches the runner's stored sd_mean to 1e-9 relative
  per cell (spread_support_ci.py);
- slope: OLS of log sd_mean on log n over the UNCONFOUNDED cells (V >= 3F,
  the K10 order-floor bar) inside the registered window;
- support CI: paired draw-index resampling, B = 10^4, default_rng(0),
  percentile 95 percent, degenerate-replicate redraw, P(attain) =
  P(slope <= -1/2) (spread_support_ci.py); when the window's cells differ
  in R (disjoint arms above 8192) each cell is resampled independently,
  the exact bootstrap for draws independent across n (dh_score.py);
- query CI: 10^4 query-index replicates of the per-query SDs (tfs_score.py),
  descriptive;
- levels at the window's ends and per-n floor ratios, descriptive;
- per-octave local slopes from the cell means (dh_score.py), descriptive.

Units are scored against the thresholds written in each registration and
copied here. Vocabulary (Appendix S): short = point estimate above -1/2;
resolved = interval on one side of -1/2; at the bar = interval contains
-1/2; attains = point estimate at or below -1/2.

Usage: python scripts/exp/rh_spread_score.py [--arms tag ...] [--out path]"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

B = 10_000
BAR = -0.5

# tag -> registration, artifact, expected reps per cell (None: as stored),
# expected ns, windows to fit {name: (lo, hi)}, units.
# A unit is (id, text, window, kind, param). kinds:
#   short        slope > BAR
#   resolved_up  support CI lower bound > BAR
#   unconf_all   every cell of the window unconfounded (V >= 3F)
#   near         |slope - param| < tol   (param = (reference, tol))
#   attains      slope <= BAR
#   resolved_down support CI upper bound <= BAR (resolved attainment)
#   ci_threeway  support CI vs BAR: below (upper <= BAR) / contains / above (lower > BAR); param = priors;
#                outcome is the branch, marked modal HIT when it is the modal prior
# A spec may carry same_draws_ref: a stored artifact whose per-n support_indices must EQUAL
# the arm's (np.array_equal per cell; the MA rule); inequality HALTS the arm unscored.
ARMS = {
    "rh-v3-magic-var": dict(
        registration="registrations/preregister_rh1_v3_magic_spread_2026-09-05.md",
        path="scripts/exp/rh_v3_magic_var.json",
        reps=24, ns=(64, 128, 256, 512, 1024),
        windows={"shipped": (64, 1024)},
        units=[
            ("H1", "v3 magic slope over unconfounded 64-1024 cells above -1/2 (short)", "shipped", "short", None),
            ("H2", "support-resampled 95% interval entirely above -1/2 (resolved short)", "shipped", "resolved_up", None),
            ("H3", "all five cells unconfounded (V >= 3F)", "shipped", "unconf_all", None),
            ("H4", "|slope(v3, magic) - (-0.34)| < 0.15 (Table 1's v2.5 magic)", "shipped", "near", (-0.34, 0.15)),
        ]),
    # RH2 (preregister_rh2_v3_disjoint_higgs_2026-09-05.md): the DH windows; R per cell as
    # stored (24 to 16,384; 16 at 32,768), independent per-cell resampling where R differs.
    "rh-v3-dh-higgs": dict(
        registration="registrations/preregister_rh2_v3_disjoint_higgs_2026-09-05.md",
        path="scripts/exp/rh_v3_dh_higgs.json",
        reps=24, ns=None,
        windows={"shipped": (64, 1024), "extension": (1024, 8192), "long": (1024, 16384),
                 "ext32": (1024, 32768), "full": (64, 10 ** 9)},
        units=[
            ("V1", "v3 short over 1024-16,384", "long", "short", None),
            ("V2", "v3 short over 1024-8192", "extension", "short", None),
            ("V3", "|disjoint shipped-window slope - (-0.100)| < 0.05 (the stored MPS v3 higgs arm)", "shipped", "near", (-0.100, 0.05)),
            ("V4", "v3 short over 1024-32,768 (unevaluable if the cell is not run)", "ext32", "short", None),
            ("V5", "every v3 cell unconfounded (V >= 3F)", "full", "unconf_all", None),
        ]),
    "rh-tabicl-dh-higgs": dict(
        registration="registrations/preregister_rh2_v3_disjoint_higgs_2026-09-05.md",
        path="scripts/exp/rh_tabicl_dh_higgs.json",
        reps=24, ns=None,
        windows={"shipped": (64, 1024), "extension": (1024, 8192), "long": (1024, 16384),
                 "ext32": (1024, 32768), "full": (64, 10 ** 9)},
        units=[
            ("T1", "TabICLv2 short over 1024-16,384", "long", "short", None),
            ("T2", "|instance extension slope - (-0.102)| < 0.05 (the stored MPS DH extension)", "extension", "near", (-0.102, 0.05)),
            ("T4", "TabICLv2 short over 1024-32,768 (unevaluable if the cell is not run)", "ext32", "short", None),
        ]),
    # T3 (per-cell sd_mean reproduction of the MPS DH cells within 1e-3 relative) is scored by
    # scripts/queues/compare_cells.py against runs/2026-08-22T1655_dh-tabicl-higgs/metrics.json.
    # RH4 (preregister_rh4_tabfm_mitra_2026-09-05.md): TabFM on the disjoint higgs arm, DH grid at R = 24.
    "rh-tabfm-dh-higgs": dict(
        registration="registrations/preregister_rh4_tabfm_mitra_2026-09-05.md",
        path="scripts/exp/rh_tabfm_dh_higgs.json",
        reps=24, ns=None,
        windows={"shipped": (64, 1024), "extension": (1024, 8192), "long": (1024, 16384),
                 "ext32": (1024, 32768), "full": (64, 10 ** 9)},
        units=[
            ("F1a", "TabFM short over 1024-16,384", "long", "short", None),
            ("F1b", "TabFM short over 1024-8192", "extension", "short", None),
            ("F1c", "|disjoint shipped-window slope - (-0.12)| < 0.05 (the stored MPS TabFM higgs arm)", "shipped", "near", (-0.12, 0.05)),
            ("F1d", "every TabFM cell unconfounded (V >= 3F)", "full", "unconf_all", None),
            ("F1e", "TabFM short over 1024-32,768 (unevaluable if the cell is not run)", "ext32", "short", None),
        ]),
    # RH8 (preregister_rh8_controls_magic_spread_2026-09-05.md): the two weight-randomized copies on magic.
    "rh-mitra-shuf-magic-var": dict(
        registration="registrations/preregister_rh8_controls_magic_spread_2026-09-05.md",
        path="scripts/exp/rh_mitra_shuf_magic_var.json",
        reps=24, ns=(64, 128, 256, 512, 1024),
        windows={"shipped": (64, 1024)},
        units=[
            ("M1", "Mitra-shuffled magic attains at the point (slope <= -1/2)", "shipped", "attains", None),
            ("M2", "Mitra-shuffled magic support CI three-way vs -1/2 (below .30, contains .60, above .10)", "shipped", "ci_threeway", {"below": .30, "contains": .60, "above": .10}),
            ("M3", "every Mitra-shuffled cell unconfounded (V >= 3F)", "shipped", "unconf_all", None),
        ]),
    "rh-tabicl-fullshuf-magic-var": dict(
        registration="registrations/preregister_rh8_controls_magic_spread_2026-09-05.md",
        path="scripts/exp/rh_tabicl_fullshuf_magic_var.json",
        reps=24, ns=(64, 128, 256, 512, 1024),
        windows={"shipped": (64, 1024)},
        units=[
            ("T1", "TabICLv2 full-shuffled magic attains at the point", "shipped", "attains", None),
            ("T2", "TabICLv2 full-shuffled magic support CI three-way (below .20, contains .65, above .15)", "shipped", "ci_threeway", {"below": .20, "contains": .65, "above": .15}),
            ("T3", "every TabICLv2 full-shuffled cell unconfounded", "shipped", "unconf_all", None),
        ]),
    # RH9 (preregister_rh9_v1_disjoint_2026-09-05.md): TabPFN v1 on the disjoint higgs arm, past its cap.
    "rh-v1-dh-higgs": dict(
        registration="registrations/preregister_rh9_v1_disjoint_2026-09-05.md",
        path="scripts/exp/rh_v1_dh_higgs.json",
        reps=48, ns=None,
        windows={"shipped": (64, 1024), "extension": (1024, 8192), "long": (1024, 16384),
                 "ext32": (1024, 32768), "full": (64, 10 ** 9)},
        units=[
            ("U1", "v1 short over 1024-16,384", "long", "short", None),
            ("U2", "v1 short over 1024-8192", "extension", "short", None),
            ("U3", "|disjoint shipped-window slope - (-0.07)| < 0.05 (the stored v1 higgs arm)", "shipped", "near", (-0.07, 0.05)),
            ("U4", "v1 short over 1024-32,768 (unevaluable if the cell is not run)", "ext32", "short", None),
            ("U5", "every v1 cell unconfounded (V >= 3F)", "full", "unconf_all", None),
        ]),
    # RH10 (preregister_rh10_controls_disjoint_2026-09-05.md): the two copies on the disjoint arm.
    "rh-mitra-shuf-dh-higgs": dict(
        registration="registrations/preregister_rh10_controls_disjoint_2026-09-05.md",
        path="scripts/exp/rh_mitra_shuf_dh_higgs.json",
        reps=24, ns=None,
        windows={"shipped": (64, 1024), "extension": (1024, 8192), "full": (64, 10 ** 9)},
        units=[
            ("K1a", "Mitra-shuffled copy attains at the point over 1024-8192", "extension", "attains", None),
            ("K1b", "|disjoint shipped-window slope - (-0.55)| < 0.05 (the stored copy)", "shipped", "near", (-0.55, 0.05)),
            ("K1c", "every Mitra-shuffled cell unconfounded", "full", "unconf_all", None),
        ]),
    "rh-tabicl-fullshuf-dh-higgs": dict(
        registration="registrations/preregister_rh10_controls_disjoint_2026-09-05.md",
        path="scripts/exp/rh_tabicl_fullshuf_dh_higgs.json",
        reps=24, ns=None,
        windows={"shipped": (64, 1024), "extension": (1024, 8192), "long": (1024, 16384),
                 "ext32": (1024, 32768), "full": (64, 10 ** 9)},
        units=[
            ("K2a", "TabICLv2 full-shuffled copy attains at the point over 1024-16,384", "long", "attains", None),
            ("K2b", "|disjoint shipped-window slope - (-0.502)| < 0.05 (the stored copy)", "shipped", "near", (-0.502, 0.05)),
            ("K2c", "every TabICLv2 full-shuffled cell unconfounded", "full", "unconf_all", None),
        ]),
    # RH5 (preregister_rh5_logreg_c1e6_higgs_2026-09-05.md): the unregularized logreg anchor on
    # higgs, shipped draws (the CA grid) and disjoint draws (the DH grid); macOS system CPU.
    "rh-logreg-c1e6-higgs": dict(
        registration="registrations/preregister_rh5_logreg_c1e6_higgs_2026-09-05.md",
        path="scripts/exp/rh_logreg_c1e6_higgs.json",
        same_draws_ref="scripts/exp/ca_logreg_higgs.json",
        reps=48, ns=(64, 128, 256, 512, 1024, 2048, 4096, 8192),
        windows={"shipped": (64, 1024), "extension": (1024, 8192), "full": (64, 10 ** 9)},
        units=[
            ("L1", "C = 1e6 attains at the point on the shipped window (slope <= -1/2)", "shipped", "attains", None),
            ("L2", "C = 1e6 resolved on the shipped window (support CI entirely at or below -1/2)", "shipped", "resolved_down", None),
        ]),
    "rh-logreg-c1e6-dh-higgs": dict(
        registration="registrations/preregister_rh5_logreg_c1e6_higgs_2026-09-05.md",
        path="scripts/exp/rh_logreg_c1e6_dh_higgs.json",
        same_draws_ref="scripts/exp/dh_logreg_higgs.json",
        reps=48, ns=None,
        windows={"shipped": (64, 1024), "extension": (1024, 8192), "long": (1024, 16384),
                 "logreg_long": (1024, 65536), "full": (64, 10 ** 9)},
        units=[
            ("L3", "C = 1e6 attains at the point over 1024-16,384 (disjoint)", "long", "attains", None),
            ("L4", "C = 1e6 resolved over 1024-65,536 (disjoint)", "logreg_long", "resolved_down", None),
        ]),
}

# AP1 (preregister_ap1_vendor_default_2026-09-05.md): the vendor-default
# spread arms; each carries paired_ref, the stored single-estimator arm drawn from the same supports, for
# the paired descriptives, and the "near_arm" unit compares the slopes on the same window (the reference
# slope computed here from the stored artifact's unconfounded cells, never quoted). AP4
# (preregister_ap4_last_cells_2026-09-05.md): the two Mitra disjoint arms extended to 16,384 (merged JSONs).
DH_WIN = {"shipped": (64, 1024), "extension": (1024, 8192), "long": (1024, 16384),
          "ext32": (1024, 32768), "full": (64, 10 ** 9), "cell16k": (16384, 16384)}
ARMS.update({
    "ap-tabicl-vd-higgs-var": dict(
        registration="registrations/preregister_ap1_vendor_default_2026-09-05.md",
        path="scripts/exp/ap_tabicl_vd_higgs_var.json", reps=24, ns=(64, 128, 256, 512, 1024),
        windows={"shipped": (64, 1024)}, paired_ref="runs/2026-08-10T0345_ask4-tabicl-higgs-var/metrics.json",
        same_draws_ref="runs/2026-08-10T0345_ask4-tabicl-higgs-var/metrics.json",
        units=[("V1a", "TabICLv2 vendor default, higgs, short over the unconfounded 64-1024 cells", "shipped", "short", None),
               ("V1b", "|slope - slope(single estimator, same window)| < 0.05 (addendum 1: 0.05, the registration's 0.10 printed beside it) (ask4-tabicl-higgs-var)", "shipped", "near_arm", ("runs/2026-08-10T0345_ask4-tabicl-higgs-var/metrics.json", 0.05)),
               ("V1c", "every cell unconfounded (V >= 3F)", "shipped", "unconf_all", None),
               ("V1a'", "addendum 1: the vendor-default interval lies entirely above -1/2 (resolved short)", "shipped", "resolved_up", None),
               ("V1e", "addendum 1: level ratio at n = 1024, vendor default over the single-estimator arm, inside (0.15, 0.95) (a ratio above 1 is a miss)", "shipped", "level_ratio", ("runs/2026-08-10T0345_ask4-tabicl-higgs-var/metrics.json", 1024, 0.15, 0.95))]),
    "ap-tabicl-vd-magic-var": dict(
        registration="registrations/preregister_ap1_vendor_default_2026-09-05.md",
        path="scripts/exp/ap_tabicl_vd_magic_var.json", reps=24, ns=(64, 128, 256, 512, 1024),
        windows={"shipped": (64, 1024)}, paired_ref="runs/2026-08-18T0545_c7-tabicl-magic-var/metrics.json",
        same_draws_ref="runs/2026-08-18T0545_c7-tabicl-magic-var/metrics.json",
        units=[("V2a", "TabICLv2 vendor default, magic, short", "shipped", "short", None),
               ("V2b", "|slope - slope(single estimator)| < 0.05 (addendum 1: 0.05, the registration's 0.10 printed beside it) (c7-tabicl-magic-var)", "shipped", "near_arm", ("runs/2026-08-18T0545_c7-tabicl-magic-var/metrics.json", 0.05)),
               ("V2c", "every cell unconfounded", "shipped", "unconf_all", None),
               ("V2a'", "addendum 1: the vendor-default interval lies entirely above -1/2 (resolved short)", "shipped", "resolved_up", None),
               ("V2e", "addendum 1: level ratio at n = 1024, vendor default over the single-estimator arm, inside (0.15, 0.95) (a ratio above 1 is a miss)", "shipped", "level_ratio", ("runs/2026-08-18T0545_c7-tabicl-magic-var/metrics.json", 1024, 0.15, 0.95))]),
    "ap-tabfm-vd-higgs-var": dict(
        registration="registrations/preregister_ap1_vendor_default_2026-09-05.md",
        path="scripts/exp/ap_tabfm_vd_higgs_var.json", reps=24, ns=(64, 128, 256, 512, 1024),
        windows={"shipped": (64, 1024)}, paired_ref="runs/2026-08-18T0133_tfs-tabfm-higgs/metrics.json",
        same_draws_ref="runs/2026-08-18T0133_tfs-tabfm-higgs/metrics.json",
        units=[("V3a", "TabFM vendor default, higgs, short", "shipped", "short", None),
               ("V3b", "|slope - slope(single view)| < 0.05 (addendum 1: 0.05, the registration's 0.10 printed beside it) (tfs-tabfm-higgs)", "shipped", "near_arm", ("runs/2026-08-18T0133_tfs-tabfm-higgs/metrics.json", 0.05)),
               ("V3c", "every cell unconfounded", "shipped", "unconf_all", None),
               ("V3a'", "addendum 1: the vendor-default interval lies entirely above -1/2 (resolved short)", "shipped", "resolved_up", None),
               ("V3e", "addendum 1: level ratio at n = 1024, vendor default over the single-estimator arm, inside (0.10, 0.95) (a ratio above 1 is a miss)", "shipped", "level_ratio", ("runs/2026-08-18T0133_tfs-tabfm-higgs/metrics.json", 1024, 0.10, 0.95))]),
    "ap-tabfm-vd-magic-var": dict(
        registration="registrations/preregister_ap1_vendor_default_2026-09-05.md",
        path="scripts/exp/ap_tabfm_vd_magic_var.json", reps=24, ns=(64, 128, 256, 512, 1024),
        windows={"shipped": (64, 1024)}, paired_ref="runs/2026-08-18T0136_tfs-tabfm-magic/metrics.json",
        same_draws_ref="runs/2026-08-18T0136_tfs-tabfm-magic/metrics.json",
        units=[("V4a", "TabFM vendor default, magic, short", "shipped", "short", None),
               ("V4b", "|slope - slope(single view)| < 0.05 (addendum 1: 0.05, the registration's 0.10 printed beside it) (tfs-tabfm-magic)", "shipped", "near_arm", ("runs/2026-08-18T0136_tfs-tabfm-magic/metrics.json", 0.05)),
               ("V4c", "every cell unconfounded", "shipped", "unconf_all", None),
               ("V4a'", "addendum 1: the vendor-default interval lies entirely above -1/2 (resolved short)", "shipped", "resolved_up", None),
               ("V4e", "addendum 1: level ratio at n = 1024, vendor default over the single-estimator arm, inside (0.10, 0.95) (a ratio above 1 is a miss)", "shipped", "level_ratio", ("runs/2026-08-18T0136_tfs-tabfm-magic/metrics.json", 1024, 0.10, 0.95))]),
    "ap-tabicl-vd-dh-higgs": dict(
        registration="registrations/preregister_ap1_vendor_default_2026-09-05.md",
        path="scripts/exp/ap_tabicl_vd_dh_higgs.json", reps=24, ns=None, windows=dict(DH_WIN),
        paired_ref="scripts/exp/rh_tabicl_dh_higgs.json", same_draws_ref="scripts/exp/rh_tabicl_dh_higgs.json",
        units=[("V5a", "TabICLv2 vendor default, disjoint higgs, short over 1024-16,384", "long", "short", None),
               ("V5b", "|slope(1024-16,384) - slope(rh-tabicl-dh-higgs, same window)| < 0.05", "long", "near_arm", ("scripts/exp/rh_tabicl_dh_higgs.json", 0.05)),
               ("V5c", "every cell unconfounded", "full", "unconf_all", None),
               ("V5d", "the 32,768 cell, if run: short over 1024-32,768 (unevaluable if not run)", "ext32", "short", None)]),
    "ap-tabfm-vd-dh-higgs": dict(
        registration="registrations/preregister_ap1_vendor_default_2026-09-05.md",
        path="scripts/exp/ap_tabfm_vd_dh_higgs.json", reps=24, ns=None, windows=dict(DH_WIN),
        paired_ref="scripts/exp/rh_tabfm_dh_higgs.json", same_draws_ref="scripts/exp/rh_tabfm_dh_higgs.json",
        units=[("V6a", "TabFM vendor default, disjoint higgs, short over 1024-16,384 (unevaluable if the arm ends earlier)", "long", "short", None),
               ("V6a'", "short over 1024-8192 (scores when V6a is unevaluable)", "extension", "short", None),
               ("V6b", "|slope(long window) - slope(rh-tabfm-dh-higgs, same window)| < 0.05", "long", "near_arm", ("scripts/exp/rh_tabfm_dh_higgs.json", 0.05)),
               ("V6c", "every cell unconfounded", "full", "unconf_all", None),
               ("V6d", "the 32,768 cell, if run: short over 1024-32,768 (unevaluable if not run)", "ext32", "short", None)]),
    "ap-mitra-vs-higgs-var": dict(
        registration="registrations/preregister_ap1_vendor_default_2026-09-05.md",
        path="scripts/exp/ap_mitra_vs_higgs_var.json", reps=24, ns=None, windows={"shipped": (64, 1024), "ve": (64, 256)},
        paired_ref="runs/2026-08-22T2218_ve-mitravs-higgs/metrics.json",
        units=[("V9a", "Mitra seeded vendor stack, higgs, short over the unconfounded 64-1024 cells", "shipped", "short", None),
               ("V9b", "the 64, 128 and 256 cells reproduce the laptop's arm VE cells in sd_mean to 1e-3 relative", "ve", "cells_repro", ("runs/2026-08-22T2218_ve-mitravs-higgs/metrics.json", 1e-3)),
               ("V9c", "every cell unconfounded (V >= 3F)", "shipped", "unconf_all", None)]),
    "ap-mitra-dh-higgs": dict(
        registration="registrations/preregister_ap4_last_cells_2026-09-05.md",
        path="scripts/exp/ap_mitra_dh_higgs.json", reps=24, ns=None,
        windows={k: DH_WIN[k] for k in ("shipped", "extension", "long", "full", "cell16k")},
        units=[("L1a", "Mitra short over 1024-16,384 (slope > -1/2)", "long", "short", None),
               ("L1b", "support CI over 1024-16,384 three-way vs -1/2 (above .30, contains .55, below .15)", "long", "ci_threeway", {"above": .30, "contains": .55, "below": .15}),
               ("L1c", "the 16,384 cell unconfounded (V >= 3F)", "cell16k", "unconf_all", None)]),
    "ap-mitra-shuf-dh-higgs": dict(
        registration="registrations/preregister_ap4_last_cells_2026-09-05.md",
        path="scripts/exp/ap_mitra_shuf_dh_higgs.json", reps=24, ns=None,
        windows={k: DH_WIN[k] for k in ("shipped", "extension", "long", "full", "cell16k")},
        units=[("L2a", "the Mitra-shuffled copy attains at the point over 1024-16,384", "long", "attains", None),
               ("L2b", "support CI over 1024-16,384 three-way (below .45, contains .45, above .10; no modal branch)", "long", "ci_threeway", {"below": .45, "contains": .45, "above": .10}),
               ("L2c", "the 16,384 cell unconfounded", "cell16k", "unconf_all", None)]),
})

# AP6 (preregister_ap6_local_refits_disjoint_2026-09-07.md): the local refits (sqrt(n)-NN,
# XGBoost, 5-NN) on the disjoint higgs draws, arm DH's grid and R schedule (48 to 8192, 24 at 16,384, 16 at 32,768),
# macOS system CPU. The paired unit (kind flatter_set) compares the refit with each of the six checkpoints' stored disjoint
# arms on the shared draws (the first min(R_refit, R_checkpoint) draws per cell, support indices asserted equal):
# the paired slope difference, checkpoint minus refit, with a joint support-resampled interval (the same draw
# indices for both arms within a cell, independent across cells); FLATTER when the interval lies above zero.
AP6_CKPTS = [("v2.5", "scripts/exp/dh_v25_higgs.json", "long"), ("v3", "scripts/exp/rh_v3_dh_higgs.json", "long"),
             ("TabICLv2", "scripts/exp/rh_tabicl_dh_higgs.json", "long"), ("TabFM", "scripts/exp/rh_tabfm_dh_higgs.json", "long"),
             ("v1", "scripts/exp/rh_v1_dh_higgs.json", "long"), ("Mitra", "scripts/exp/dh_mitra_higgs.json", "extension")]
AP6_FOUR = ("v2.5", "v3", "TabICLv2", "TabFM")


def _ap6(path, uid, name, expected, level_required=()):
    return dict(registration="registrations/preregister_ap6_local_refits_disjoint_2026-09-07.md", path=path, reps=48, ns=None,
                windows=dict(DH_WIN), same_draws_ref="scripts/exp/dh_v25_higgs.json",
                units=[(uid + "1", f"{name} short over 1024-16,384 (slope > -1/2)", "long", "short", None),
                       (uid + "2", f"{name} resolved short over 1024-16,384 (support CI entirely above -1/2)", "long", "resolved_up", None),
                       (uid + "3", f"{name} short over 1024-32,768 (unevaluable if the 32,768 cell is not run)", "ext32", "short", None),
                       (uid + "4", f"the set of checkpoints flatter than {name} (paired difference's joint 95% interval above zero) is exactly {sorted(expected)}"
                        + (f"; {' and '.join(level_required)} LEVEL (the registration's parenthetical: FLATTER or STEEPER for either is a miss)" if level_required else ""),
                        "long", "flatter_set", (AP6_CKPTS, tuple(expected), tuple(level_required)))])


# X4's registration text predicts v1 and Mitra LEVEL with XGBoost and declares FLATTER or STEEPER for either a miss; the
# level_required tuple applies the registration's own wording, the stricter one.
ARMS.update({
    "ap-knnsqrt-dh-higgs": _ap6("scripts/exp/ap_knnsqrt_dh_higgs.json", "K", "sqrt(n)-NN refit", AP6_FOUR),
    "ap-xgb-dh-higgs": _ap6("scripts/exp/ap_xgb_dh_higgs.json", "X", "XGBoost refit", AP6_FOUR, level_required=("v1", "Mitra")),
    "ap-knn5-dh-higgs": _ap6("scripts/exp/ap_knn5_dh_higgs.json", "N", "5-NN refit", ()),
})

HALTS = []


def halt(msg):
    HALTS.append(msg)
    print(f"  HALT: {msg}")


def slope_from_v(ns, v):
    return float(np.polyfit(np.log(ns), np.log(v), 1)[0])


def slope_from_P(mats, ns, idx=None):
    v = []
    for P in mats:
        M = P if idx is None else P[idx]
        v.append(M.std(axis=0, ddof=1).mean())
    v = np.array(v)
    if (v <= 0).any():
        return None
    return slope_from_v(ns, v)


def score_window(rows, lo, hi):
    inwin = [r for r in rows if lo <= r["n"] <= hi]
    cells = [r for r in inwin if ("ratio" not in r) or r["ratio"] >= 3.0]
    out = dict(lo=lo, hi=hi, n_in_window=len(inwin), n_unconfounded=len(cells),
               confounded=[r["n"] for r in inwin if r not in cells])
    if len(cells) < 3:
        out["inconclusive"] = True
        return out
    ns = [r["n"] for r in cells]
    v = [r["sd_mean"] for r in cells]
    out["cells"] = ns
    out["slope"] = slope_from_v(ns, v)
    # query CI (descriptive)
    Sq = np.array([r["sd_per_query"] for r in cells])
    Q = Sq.shape[1]
    rng = np.random.default_rng(0)
    qs = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, Q, Q)
        qs[b] = slope_from_v(ns, Sq[:, idx].mean(axis=1))
    out["query_ci95"] = [float(np.percentile(qs, 2.5)), float(np.percentile(qs, 97.5))]
    # support CI (registered)
    mats = [np.asarray(r["probs"]) for r in cells]
    Rs = [int(m.shape[0]) for m in mats]
    paired = len(set(Rs)) == 1
    rng = np.random.default_rng(0)
    reps, redrawn = [], 0
    while len(reps) < B:
        if paired:
            idx = rng.integers(0, Rs[0], Rs[0])
            s = slope_from_P(mats, ns, idx)
        else:
            vv = []
            for m in mats:
                idx = rng.integers(0, m.shape[0], m.shape[0])
                vv.append(m[idx].std(axis=0, ddof=1).mean())
            vv = np.array(vv)
            s = None if (vv <= 0).any() else slope_from_v(ns, vv)
        if s is None:
            redrawn += 1
            continue
        reps.append(s)
    reps = np.array(reps)
    out["support_ci95"] = [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))]
    out["p_attain"] = float((reps <= BAR).mean())
    out["paired"] = paired
    out["redrawn"] = redrawn
    out["level_lo"] = v[0]
    out["level_hi"] = v[-1]
    out["local_slopes"] = {f"{ns[i]}->{ns[i+1]}": slope_from_v(ns[i:i+2], v[i:i+2]) for i in range(len(ns) - 1)}
    lo_ci, hi_ci = out["support_ci95"]
    out["reading"] = ("attains" if out["slope"] <= BAR else "short") + ", " + \
        ("resolved" if (lo_ci > BAR or hi_ci < BAR) else "at the bar")
    return out


def ref_slope(path, lo, hi):
    """The stored arm's K10 slope over its unconfounded cells in [lo, hi] (sd_mean and ratio from the
    artifact; no bootstrap), for the near_arm unit; None when fewer than three cells qualify."""
    rows = json.load(open(path))
    cells = sorted([r for r in rows if isinstance(r, dict) and "sd_mean" in r and lo <= r["n"] <= hi
                    and (("ratio" not in r) or r["ratio"] >= 3.0)], key=lambda r: r["n"])
    if len(cells) < 3:
        return None, [r["n"] for r in cells]
    return slope_from_v([r["n"] for r in cells], [r["sd_mean"] for r in cells]), [r["n"] for r in cells]


def paired_descriptives(rows, ref_path, lo, hi):
    """Per shared n the log level ratio (this arm over the stored arm) and, where the two
    arms hold the same supports (equal support_indices) with probability matrices, the paired slope
    difference with a joint support-resampled 95 percent interval (the same draw indices for both arms)."""
    ref = {r["n"]: r for r in json.load(open(ref_path)) if isinstance(r, dict) and "sd_mean" in r}
    shared = sorted(n for n in {r["n"] for r in rows} if n in ref and lo <= n <= hi)
    out = {"ref": ref_path, "shared_ns": shared,
           "log_level_ratio": {str(n): float(np.log(next(r for r in rows if r["n"] == n)["sd_mean"] / ref[n]["sd_mean"])) for n in shared}}
    new_c = [r for r in rows if r["n"] in shared and (("ratio" not in r) or r["ratio"] >= 3.0)]
    ref_c = [ref[r["n"]] for r in new_c if (("ratio" not in ref[r["n"]]) or ref[r["n"]]["ratio"] >= 3.0)]
    new_c = [r for r in new_c if ref[r["n"]] in ref_c]
    if len(new_c) >= 3:
        ns = [r["n"] for r in new_c]
        out["slope_diff"] = slope_from_v(ns, [r["sd_mean"] for r in new_c]) - slope_from_v(ns, [r["sd_mean"] for r in ref_c])
        same = all("probs" in r and "probs" in q and "support_indices" in r and "support_indices" in q
                   and np.array_equal(np.asarray(r["support_indices"]), np.asarray(q["support_indices"])) for r, q in zip(new_c, ref_c))
        out["same_supports"] = bool(same)
        if same:
            A = [np.asarray(r["probs"]) for r in new_c]; Bm = [np.asarray(q["probs"]) for q in ref_c]
            R0 = A[0].shape[0]
            if all(m.shape[0] == R0 for m in A + Bm):
                rng = np.random.default_rng(0); reps = []
                while len(reps) < B:
                    idx = rng.integers(0, R0, R0)
                    sa = slope_from_P(A, ns, idx); sb = slope_from_P(Bm, ns, idx)
                    if sa is None or sb is None:
                        continue
                    reps.append(sa - sb)
                reps = np.array(reps)
                out["slope_diff_ci95"] = [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))]
    return out


def paired_vs_checkpoint(rows, ref_path, lo, hi):
    """AP6: the paired slope difference (checkpoint minus this arm) on the SHARED draws over the cells of [lo, hi]
    unconfounded in both arms (per cell the first min(R_arm, R_ref) draws; support indices asserted equal), with a
    joint support-resampled 95 percent interval (the same draw indices for both arms within a cell, independent
    across cells, B = 10^4, default_rng(0)), each arm's bootstrap SE on the shared draws and the pooled-SE distance.
    Verdict: FLATTER (interval above zero: the checkpoint's slope is closer to zero), LEVEL, STEEPER."""
    ref = {r["n"]: r for r in json.load(open(ref_path)) if isinstance(r, dict) and "probs" in r}
    cells = []
    for r in sorted(rows, key=lambda r: r["n"]):
        n = r["n"]
        if not (lo <= n <= hi) or n not in ref:
            continue
        q = ref[n]
        if (("ratio" in r) and r["ratio"] < 3.0) or (("ratio" in q) and q["ratio"] < 3.0):
            continue
        A, Bm = np.asarray(r["probs"]), np.asarray(q["probs"])
        Rc = int(min(A.shape[0], Bm.shape[0]))
        sa, sb = np.asarray(r["support_indices"])[:Rc], np.asarray(q["support_indices"])[:Rc]
        if sa.shape != sb.shape or not np.array_equal(sa, sb):
            return {"ref": ref_path, "halt": f"SAME_DRAWS_FAILED at n={n} on the first {Rc} draws"}
        cells.append((n, A[:Rc], Bm[:Rc], Rc))
    if len(cells) < 3:
        return {"ref": ref_path, "inconclusive": True, "cells": [c[0] for c in cells]}
    ns = [c[0] for c in cells]

    def two_slopes(idx_list):
        va, vb = [], []
        for (n, A, Bm, Rc), idx in zip(cells, idx_list):
            Ai, Bi = (A, Bm) if idx is None else (A[idx], Bm[idx])
            va.append(Ai.std(axis=0, ddof=1).mean()); vb.append(Bi.std(axis=0, ddof=1).mean())
        va, vb = np.array(va), np.array(vb)
        if (va <= 0).any() or (vb <= 0).any():
            return None
        return slope_from_v(ns, va), slope_from_v(ns, vb)

    s_arm, s_ref = two_slopes([None] * len(cells))
    rng = np.random.default_rng(0)
    da, sa_, sb_, redrawn = [], [], [], 0
    while len(da) < B:
        idx = [rng.integers(0, Rc, Rc) for (_, _, _, Rc) in cells]
        s = two_slopes(idx)
        if s is None:
            redrawn += 1
            continue
        sa_.append(s[0]); sb_.append(s[1]); da.append(s[1] - s[0])
    da, sa_, sb_ = np.array(da), np.array(sa_), np.array(sb_)
    ci = [float(np.percentile(da, 2.5)), float(np.percentile(da, 97.5))]
    se_a, se_b = float(sa_.std(ddof=1)), float(sb_.std(ddof=1))
    pooled = float(np.hypot(se_a, se_b))
    diff = float(s_ref - s_arm)
    verdict = "FLATTER" if ci[0] > 0 else ("STEEPER" if ci[1] < 0 else "LEVEL")
    return dict(ref=ref_path, cells=ns, R=[c[3] for c in cells], slope_arm=float(s_arm), slope_ckpt=float(s_ref), diff=diff,
                diff_ci95=ci, se_arm=se_a, se_ckpt=se_b, pooled_se=pooled, z=(diff / pooled if pooled > 0 else None),
                verdict=verdict, redrawn=redrawn)


def score_arm(tag, spec):
    print(f"\n== {tag} ==  ({spec['registration']})")
    if not os.path.exists(spec["path"]):
        halt(f"{tag}: artifact {spec['path']} missing")
        return None
    # never score mid-run: an arm counts as finished once its run directory (the manifest) exists.
    if not glob.glob(f"runs/*_{tag}"):
        halt(f"{tag}: no run directory yet (arm not finished); fits withheld")
        return None
    rows = json.load(open(spec["path"]))
    rows = [r for r in rows if "probs" in r]
    if not rows:
        halt(f"{tag}: no stored probability matrices")
        return None
    got_ns = tuple(sorted(r["n"] for r in rows))
    if spec.get("ns") and got_ns != tuple(spec["ns"]):
        halt(f"{tag}: cells {got_ns}, registered {tuple(spec['ns'])}")
    for r in rows:
        P = np.asarray(r["probs"])
        if spec.get("reps") and r.get("reps") not in (spec["reps"],) and P.shape[0] != spec["reps"]:
            # disjoint arms register a per-window R; report, do not halt
            print(f"  note: n={r['n']} reps={P.shape[0]} (registered default {spec['reps']})")
        rel = abs(P.std(axis=0, ddof=1).mean() - r["sd_mean"]) / max(abs(r["sd_mean"]), 1e-30)
        if rel > 1e-9:
            halt(f"{tag}: stored sd_mean mismatch at n={r['n']} (rel {rel:.2e})")
    if spec.get("same_draws_ref"):
        ref = {r["n"]: r for r in json.load(open(spec["same_draws_ref"])) if "support_indices" in r}
        for r in rows:
            if r["n"] in ref:
                same = np.array_equal(np.asarray(r["support_indices"]), np.asarray(ref[r["n"]]["support_indices"]))
                if not same:
                    halt(f"{tag}: SAME_DRAWS_FAILED at n={r['n']} against {spec['same_draws_ref']}")
            else:
                print(f"  note: n={r['n']} has no cell in {spec['same_draws_ref']} (no same-draws check there)")
        if not any("SAME_DRAWS_FAILED" in h for h in HALTS):
            print(f"  same-draws check against {spec['same_draws_ref']}: equal on every shared n")
    res = dict(tag=tag, registration=spec["registration"], path=spec["path"],
               cells={str(r["n"]): dict(reps=int(np.asarray(r["probs"]).shape[0]),
                                        sd_mean=r["sd_mean"], floor_mean=r.get("floor_mean"),
                                        ratio=r.get("ratio"), sec=r.get("sec")) for r in rows},
               windows={}, units=[])
    print("  n     V         floor     V/F")
    for r in sorted(rows, key=lambda r: r["n"]):
        print(f"  {r['n']:5d} {r['sd_mean']:.5f}  {r.get('floor_mean', float('nan')):.5f}  {r.get('ratio', float('nan')):8.1f}")
    for wname, (lo, hi) in spec["windows"].items():
        w = score_window(rows, lo, hi)
        res["windows"][wname] = w
        if w.get("inconclusive"):
            print(f"  window {wname} {lo}-{hi}: INCONCLUSIVE ({w['n_unconfounded']} unconfounded cells)")
            continue
        print(f"  window {wname} {lo}-{hi}: slope {w['slope']:+.4f}  support CI [{w['support_ci95'][0]:+.3f}, {w['support_ci95'][1]:+.3f}]"
              f"  P(attain) {w['p_attain']:.3f}  query CI [{w['query_ci95'][0]:+.3f}, {w['query_ci95'][1]:+.3f}]"
              f"  {'paired' if w['paired'] else 'independent'} resampling, redrawn {w['redrawn']}  -> {w['reading']}")
        print(f"    levels {lo}: {w['level_lo']:.4f}  {hi}: {w['level_hi']:.4f}; local slopes "
              + ", ".join(f"{k} {v:+.2f}" for k, v in w["local_slopes"].items()))
    if spec.get("paired_ref") and os.path.exists(spec["paired_ref"]):
        lo_, hi_ = min(w_[0] for w_ in spec["windows"].values()), max(w_[1] for w_ in spec["windows"].values())
        try:
            res["paired"] = paired_descriptives(rows, spec["paired_ref"], lo_, hi_)
            pd_ = res["paired"]
            print(f"  paired vs {spec['paired_ref']}: shared ns {pd_['shared_ns']}; log level ratio "
                  + ", ".join(f"{k} {v:+.3f}" for k, v in pd_["log_level_ratio"].items())
                  + (f"; slope diff {pd_['slope_diff']:+.4f}" if "slope_diff" in pd_ else "")
                  + (f" CI [{pd_['slope_diff_ci95'][0]:+.3f}, {pd_['slope_diff_ci95'][1]:+.3f}] (same supports)" if "slope_diff_ci95" in pd_ else ""))
        except Exception as e:  # descriptive only; report, never hide
            print(f"  paired descriptives failed: {e}")
    for uid, text, wname, kind, param in spec["units"]:
        w = res["windows"].get(wname, {})
        if kind == "unconf_all" and "confounded" in w:
            measured = w["confounded"]; outcome = "HIT" if (not measured and w.get("n_in_window", 0) > 0) else ("UNEVALUABLE" if w.get("n_in_window", 0) == 0 else "MISS")
        elif kind == "level_ratio":
            # AP1 addendum: sd_mean at n (vendor default) over the stored single-estimator arm's at the same n, inside [lo_b, hi_b]
            ref_path, n_at, lo_b, hi_b = param
            refm = {r["n"]: r["sd_mean"] for r in json.load(open(ref_path)) if isinstance(r, dict) and "sd_mean" in r}
            mine = {r["n"]: r["sd_mean"] for r in rows}
            if n_at in refm and n_at in mine:
                ratio = mine[n_at] / refm[n_at]
                measured = {"ratio": ratio, "n": n_at, "band": [lo_b, hi_b]}; outcome = "HIT" if lo_b <= ratio <= hi_b else "MISS"
            else:
                measured, outcome = {"n": n_at}, "UNEVALUABLE"
        elif kind == "cells_repro":
            ref_path, tol = param
            refm = {r["n"]: r["sd_mean"] for r in json.load(open(ref_path)) if isinstance(r, dict) and "sd_mean" in r}
            lo_, hi_ = spec["windows"][wname]
            d = {str(r["n"]): abs(r["sd_mean"] - refm[r["n"]]) / max(abs(refm[r["n"]]), 1e-30) for r in rows if r["n"] in refm and lo_ <= r["n"] <= hi_}
            measured = d; outcome = ("HIT" if all(v <= tol for v in d.values()) else "MISS") if d else "UNEVALUABLE"
        elif kind == "flatter_set":
            ckpts, expected, level_required = (param + ((),))[:3]
            res.setdefault("paired_ckpts", {}); res.setdefault("paired_ckpts_ext32", {})
            flat = []
            for label, ref_path, wn in ckpts:
                lo_, hi_ = spec["windows"][wn]
                pr = paired_vs_checkpoint(rows, ref_path, lo_, hi_) if os.path.exists(ref_path) else {"ref": ref_path, "missing": True}
                res["paired_ckpts"][label] = pr
                if pr.get("halt"):
                    halt(f"{tag}: paired with {label}: {pr['halt']}")
                if pr.get("verdict") == "FLATTER":
                    flat.append(label)
                if "diff" in pr:
                    print(f"  paired vs {label} ({wn} {lo_}-{hi_}, cells {pr['cells']}, R {pr['R']}): checkpoint {pr['slope_ckpt']:+.4f} refit {pr['slope_arm']:+.4f}"
                          f" diff {pr['diff']:+.4f} CI [{pr['diff_ci95'][0]:+.3f}, {pr['diff_ci95'][1]:+.3f}] pooled SE {pr['pooled_se']:.4f} z {pr['z']:+.2f} -> {pr['verdict']}")
                else:
                    print(f"  paired vs {label}: {pr}")
                if wn == "long" and os.path.exists(ref_path):
                    lo32, hi32 = spec["windows"]["ext32"]
                    pr32 = paired_vs_checkpoint(rows, ref_path, lo32, hi32)
                    res["paired_ckpts_ext32"][label] = pr32
                    if "diff" in pr32:
                        print(f"    ext32 descriptive vs {label}: diff {pr32['diff']:+.4f} CI [{pr32['diff_ci95'][0]:+.3f}, {pr32['diff_ci95'][1]:+.3f}] -> {pr32['verdict']}")
            measured = {"flatter": flat, "expected": sorted(expected), "level_required": list(level_required),
                        "verdicts": {k: v.get("verdict", "inconclusive") for k, v in res["paired_ckpts"].items()}}
            level_ok = all(res["paired_ckpts"].get(k, {}).get("verdict") == "LEVEL" for k in level_required)
            outcome = "HIT" if (sorted(flat) == sorted(expected) and level_ok) else "MISS"
        elif w.get("inconclusive") or "slope" not in w:
            outcome, measured = "UNEVALUABLE", None
        elif kind == "near_arm":
            ref_path, tol = param
            lo_, hi_ = spec["windows"][wname]
            rs, rcells = ref_slope(ref_path, lo_, hi_)
            if rs is None:
                outcome, measured = "UNEVALUABLE", {"ref_cells": rcells}
            else:
                measured = {"slope": w["slope"], "ref_slope": rs, "diff": w["slope"] - rs, "ref_cells": rcells}
                outcome = "HIT" if abs(w["slope"] - rs) < tol else "MISS"
        elif kind == "short":
            measured = w["slope"]; outcome = "HIT" if measured > BAR else "MISS"
        elif kind == "attains":
            measured = w["slope"]; outcome = "HIT" if measured <= BAR else "MISS"
        elif kind == "resolved_up":
            measured = w["support_ci95"]; outcome = "HIT" if measured[0] > BAR else "MISS"
        elif kind == "resolved_down":
            measured = w["support_ci95"]; outcome = "HIT" if measured[1] <= BAR else "MISS"
        elif kind == "ci_threeway":
            lo_, hi_ = w["support_ci95"]
            branch = "below" if hi_ <= BAR else ("above" if lo_ > BAR else "contains")
            modal = max(param, key=param.get)
            measured = w["support_ci95"]
            outcome = f"{branch.upper()} ({'modal HIT' if branch == modal else 'non-modal branch'}; priors {param})"
        elif kind == "unconf_all":
            measured = w["confounded"]; outcome = "HIT" if not measured else "MISS"
        elif kind == "near":
            ref, tol = param
            measured = w["slope"] - ref; outcome = "HIT" if abs(measured) < tol else "MISS"
        else:
            raise SystemExit(f"unknown unit kind {kind}")
        res["units"].append(dict(id=uid, text=text, window=wname, kind=kind, measured=measured, outcome=outcome))
        print(f"  {uid}: {text} -> {outcome}  (measured {measured})")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--out", default="scripts/exp/rh_spread_score.json")
    a = ap.parse_args()
    tags = a.arms or list(ARMS)
    results = {}
    for tag in tags:
        if tag not in ARMS:
            halt(f"unknown arm {tag}")
            continue
        r = score_arm(tag, ARMS[tag])
        if r is not None:
            results[tag] = r
    prev = {}
    if os.path.exists(a.out):
        try:
            prev = json.load(open(a.out))
        except Exception:
            prev = {}
    prev.update(results)
    # an arm scored this run but withheld (unfinished, missing, or halted) must not keep a stale entry
    for tag in tags:
        if tag in ARMS and tag not in results:
            prev.pop(tag, None)
    json.dump(prev, open(a.out, "w"), indent=1)
    print(f"\nwrote {a.out}")
    if HALTS:
        print(f"{len(HALTS)} halt(s):")
        for h in HALTS:
            print("  -", h)
        sys.exit(2)


if __name__ == "__main__":
    main()
