#!/usr/bin/env python3
r"""Scorer for arm SB, the spread instrument for TabICLv2 on the twelve additional datasets.

Registered: registrations/preregister_c9_strip_tabicl_2026-08-22.md.
Per dataset JSON (variance_vs_n.py --model tabicl --store-probs, ns 64-512,
R = 24): the same window scorer as arm SA (sa_score.score: K10 slope over
the unconfounded cells, paired support-resampled interval B = 10^4,
P(attain), the kappa = 1 sensitivity adjustment where the 512-row draws share more than
5 percent of the pool), the absolute levels, the check that the support
indices equal arm SA's on every cell, the Spearman (average ranks) between
TabICLv2's and v2.5's twelve slopes, then the units SB1-SB6.

Usage: python scripts/exp/sb_score.py --glob 'scripts/exp/sb_*.json' --sa scripts/exp/sa_score.json --out scripts/exp/sb_score.json"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sa_score import STRIP_D, score, spearman  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="scripts/exp/sb_*.json")
    ap.add_argument("--sa", default="scripts/exp/sa_score.json")
    ap.add_argument("--b", type=int, default=10_000)
    ap.add_argument("--out", default="scripts/exp/sb_score.json")
    a = ap.parse_args()
    sa = json.load(open(a.sa))["arms"]
    arms = {}
    for path in sorted(glob.glob(a.glob)):
        m = re.search(r"sb_([a-z0-9_]+)\.json$", os.path.basename(path))
        if not m or m.group(1) not in STRIP_D:
            continue
        ds = m.group(1)
        rows = [r for r in json.load(open(path)) if "probs" in r]
        for r in rows:
            P = np.asarray(r["probs"])
            rel = abs(P.std(axis=0, ddof=1).mean() - r["sd_mean"]) / max(abs(r["sd_mean"]), 1e-30)
            if rel > 1e-9:
                raise SystemExit(f"HALT: {path} n={r['n']} stored sd_mean mismatch (rel {rel:.2e})")
        lv = {int(r["n"]): float(r["sd_mean"]) for r in rows}
        # same draws as arm SA? compare the stored support indices cell by cell
        same = None
        if ds in sa:
            sa_rows = {int(r["n"]): r for r in json.load(open(sa[ds]["file"])) if "probs" in r}
            same = all(int(r["n"]) in sa_rows and
                       np.array_equal(np.asarray(r["support_indices"]), np.asarray(sa_rows[int(r["n"])]["support_indices"]))
                       for r in rows)
        arms[ds] = {"file": path, "d": STRIP_D[ds], "levels": lv, "same_draws_as_sa": same,
                    "cells": [{"n": r["n"], "sd_mean": r["sd_mean"], "floor_mean": r.get("floor_mean"), "ratio": r.get("ratio")} for r in rows],
                    "window": score(rows, a.b)}
        w = arms[ds]["window"]
        print(f"[sb] {ds} (d={STRIP_D[ds]}): " + (f"64-512 {w['point']:+.3f} [{w['ci'][0]:+.2f}, {w['ci'][1]:+.2f}] P={w['p_attain']:.2f} ({w['status']})"
              + (f"; ceiling-corrected {w['corrected_ceiling']['point']:+.3f}" if "corrected_ceiling" in w else "")
              + f"; level 64 {lv.get(64, float('nan')):.4f}, 512 {lv.get(512, float('nan')):.4f}; same draws as SA: {same}"
              if not w.get("inconclusive") else f"inconclusive ({w['n_cells']} cells)"))
    ev = {k: v for k, v in arms.items() if not v["window"].get("inconclusive")}
    pts = {k: v["window"]["point"] for k, v in ev.items()}
    units = {}

    def unit(name, pred, cond, prior):
        units[name] = {"prediction": pred, "prior": prior, "outcome": None if cond is None else ("HIT" if cond else "MISS")}
    full = len(ev) == 12
    unit("SB1", "at least nine of twelve short at the point estimate over 64-512",
         None if not full else sum(1 for p in pts.values() if p > -0.5) >= 9, 0.85)
    unit("SB2", "no dataset reaches the rate resolved over 64-512",
         None if not full else not any(v["window"]["resolved_attain"] for v in ev.values()), 0.70)
    unit("SB3", "no dataset reaches the rate at the point estimate over 64-512",
         None if not full else not any(p <= -0.5 for p in pts.values()), 0.55)
    common = [k for k in ev if k in sa and not sa[k]["window"].get("inconclusive")]
    rho = spearman([pts[k] for k in common], [sa[k]["window"]["point"] for k in common]) if len(common) >= 5 else None
    unit("SB4", "Spearman (average ranks) between TabICLv2's and v2.5's slopes above +0.3",
         None if rho is None else rho > 0.3, 0.60)
    unit("SB5", "TabICLv2 reaches the rate on pol at the point estimate",
         None if "pol" not in pts else pts["pol"] <= -0.5, 0.50)
    l512 = [ev[k]["levels"].get(512) for k in ev]
    unit("SB6", "query-mean spread at n = 512 in [0.03, 0.20] on at least eleven of twelve datasets",
         None if not full or any(v is None for v in l512) else sum(1 for v in l512 if 0.03 <= v <= 0.20) >= 11, 0.60)
    for k, v in units.items():
        print(f"  {k}: {v['prediction']}: {v['outcome']} (prior {v['prior']:.2f})")
    n_hit = sum(1 for v in units.values() if v["outcome"] == "HIT"); n_miss = sum(1 for v in units.values() if v["outcome"] == "MISS")
    print(f"  units: {n_hit} HIT, {n_miss} MISS, {sum(1 for v in units.values() if v['outcome'] is None)} unevaluable; "
          f"spearman tabicl vs v2.5 {rho} on {len(common)} datasets; datasets complete {len(ev)}/12")
    print("  slopes: " + ", ".join(f"{k} {pts[k]:+.2f}" for k in sorted(pts, key=lambda k: pts[k])))
    json.dump({"arms": arms, "units": units, "n_hit": n_hit, "n_miss": n_miss,
               "spearman_tabicl_vs_v25": rho, "n_common": len(common)}, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
