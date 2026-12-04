#!/usr/bin/env python3
"""Scorer for arm ES: the Efron-Stein check on MATCHED queries.

Registered: registrations/preregister_c10_efron_stein_2026-08-23.md.
Inputs: scripts/exp/es_tabicl_higgs.json + es_tabicl_higgs_mats/
n{512,1024,2048}_s{0..5}.npz (influence_decay.py --query-mode unfiltered
--k 512 --store-matrix; TabICLv2, higgs), the GATE artifact
scripts/exp/es_gate_higgs.json + es_gate_higgs_mats/n512_s0.npz
(--query-mode clean-correct, the RMS-arm protocol), and the stored
spread references dh_tabicl_higgs.json (disjoint; primary),
ask4_tabicl_higgs_var.json and ext1_tabicl_higgs.json (overlapping stored;
descriptive).

GATE (halting): the clean-correct n=512 seed-0 cell's Q_pair and Q_pair_max
on both scales, recomputed from es_gate mats, must match the stored RMS
arm cell (rms_tabicl_higgs_mats/n512_s0.npz) to relative 1e-6: the runner,
environment and support draw are unchanged; only the query mode differs in
the arm proper.

Statistics (rms_score.py conventions, imported): per cell Q_pair,
Q_pair_max, Q_pair_rms (query mean of per-query RMS over pairs) and the
global RMS, both scales; exponents = negated per-seed OLS of log Q on log n
over 512-2048 (three points per seed, six seeds), mean, SE, t vs 1/2.
LEVEL CHECK per n: ratio(n) = sqrt((n-1)/2) * mean-over-seeds
Q_pair_rms_p(n) / sd_mean_spread(n), with the DISJOINT dh arm's sd_mean as
the governing reference and the overlapping stored arms' beside it
(descriptive).

Units: ES1 = ratio(n) >= 1 at every measured cell (governing reference);
ES2 = the fitted alpha over Q_pair_rms_p (512-2048, matched queries), point
estimate, at or below 0.75 (unevaluable with fewer than three ns).

Usage: python scripts/exp/es_score.py --out scripts/exp/es_score.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rms_score import cell_stats, fit  # noqa: E402

NS = (512, 1024, 2048)
SEEDS = (0, 1, 2, 3, 4, 5)


def spread_ref():
    """sd_mean at 512/1024/2048: disjoint dh (governing) and overlapping
    stored (ask4 shipped cells; ext1 extension cells) beside it."""
    dh = {r["n"]: r["sd_mean"] for r in json.load(open("scripts/exp/dh_tabicl_higgs.json"))}
    ov = {}
    for p, keep in (("scripts/exp/ask4_tabicl_higgs_var.json", (512, 1024)),
                    ("scripts/exp/ext1_tabicl_higgs.json", (2048,))):
        if os.path.exists(p):
            for r in json.load(open(p)):
                if r["n"] in keep:
                    ov[r["n"]] = r["sd_mean"]
    return {n: dh.get(n) for n in NS}, {n: ov.get(n) for n in NS}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="scripts/exp/es_score.json")
    a = ap.parse_args()

    # ---- gate ------------------------------------------------------------
    gz = "scripts/exp/es_gate_higgs_mats/n512_s0.npz"
    rz = "scripts/exp/rms_tabicl_higgs_mats/n512_s0.npz"
    if not os.path.exists(gz):
        raise SystemExit(f"HALT: gate cell {gz} missing")
    st_g, st_r = cell_stats(np.load(gz)), cell_stats(np.load(rz))
    for key in ("Q_pair", "Q_pair_max", "Q_pair_p", "Q_pair_max_p"):
        rel = abs(st_g[key] - st_r[key]) / max(abs(st_r[key]), 1e-30)
        if rel > 1e-6:
            raise SystemExit(f"HALT: gate {key} recomputed {st_g[key]:.8f} vs stored RMS "
                             f"{st_r[key]:.8f} (rel {rel:.2e})")
    print("[es] gate PASSED: clean-correct n=512 s0 reproduces the stored RMS cell "
          "(rel 1e-6 on Q_pair and Q_pair_max, both scales)")

    # ---- cells -----------------------------------------------------------
    rows = json.load(open("scripts/exp/es_tabicl_higgs.json")) if os.path.exists(
        "scripts/exp/es_tabicl_higgs.json") else []
    have = {(r["n"], r["seed"]) for r in rows}
    cells = []
    for n in NS:
        for s in SEEDS:
            zp = f"scripts/exp/es_tabicl_higgs_mats/n{n}_s{s}.npz"
            if not os.path.exists(zp):
                continue
            st = cell_stats(np.load(zp))
            st.update(n=n, seed=s)
            cells.append(st)
    ns_measured = sorted(set(c["n"] for c in cells))
    print(f"[es] cells on disk: {len(cells)} (ns {ns_measured}); runner rows: {len(have)}")

    fits = {key: fit(cells, key) for key in ("Q_pair", "Q_pair_max", "Q_pair_rms",
                                             "Q_pair_rms_global", "Q_pair_p", "Q_pair_max_p",
                                             "Q_pair_rms_p", "Q_pair_rms_global_p")} if len(ns_measured) >= 3 else {}
    for k, v in fits.items():
        print(f"[es] {k}: alpha {v['alpha']:.3f} ({v['se']:.3f}) t {v['t_vs_half']:+.1f}")

    # ---- level check -----------------------------------------------------
    gov, ov = spread_ref()
    level = {}
    for n in ns_measured:
        drms = float(np.mean([c["Q_pair_rms_p"] for c in cells if c["n"] == n]))
        row = {"delta_rms_p": drms, "bound": float(np.sqrt((n - 1) / 2.0) * drms)}
        if gov[n]:
            row["sd_disjoint"] = gov[n]
            row["ratio_disjoint"] = row["bound"] / gov[n]
        if ov[n]:
            row["sd_overlap_stored"] = ov[n]
            row["ratio_overlap"] = row["bound"] / ov[n]
        level[n] = row
        print(f"[es] level n={n}: sqrt((n-1)/2)*Delta_rms_p = {row['bound']:.3f}; "
              + (f"vs disjoint sd {gov[n]:.4f} -> ratio {row['ratio_disjoint']:.2f}x; " if gov[n] else "")
              + (f"vs stored overlapping sd {ov[n]:.4f} -> ratio {row['ratio_overlap']:.2f}x" if ov[n] else ""))

    units = {}
    ratios = [level[n].get("ratio_disjoint") for n in ns_measured if level[n].get("ratio_disjoint")]
    cond1 = None if not ratios else all(r >= 1.0 for r in ratios)
    units["ES1"] = {"prediction": "the bound holds (ratio >= 1) at every measured matched cell "
                                  "(governing reference: the disjoint dh spread)",
                    "prior": 0.8, "outcome": None if cond1 is None else ("HIT" if cond1 else "MISS"),
                    "ratios": ratios}
    if len(ns_measured) >= 3 and fits:
        al = fits["Q_pair_rms_p"]["alpha"]
        cond2 = al <= 0.75
    else:
        al, cond2 = None, None
    units["ES2"] = {"prediction": "alpha over Q_pair_rms_p (512-2048, matched queries) at or "
                                  "below 0.75 at the point estimate",
                    "prior": 0.5, "outcome": None if cond2 is None else ("HIT" if cond2 else "MISS"),
                    "alpha": al}
    for k, v in units.items():
        print(f"  {k}: {v['prediction']}: {v['outcome']}")
    json.dump({"cells": cells, "fits": fits, "level": {str(k): v for k, v in level.items()},
               "units": units, "gate": "passed"}, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
