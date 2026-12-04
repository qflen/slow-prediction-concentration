#!/usr/bin/env python3
r"""Scorer for arm SA, the spread instrument on the twelve additional datasets (v2.5).

Registered: registrations/preregister_c9_denominator_2026-08-22.md
(section 2). Per dataset JSON (k10b_tabpfn.py --store-probs, ns 64-512,
R = 24): the K10 slope of log sd_mean on log n over the unconfounded cells
(V >= 3F), the paired support-resampled 95 percent interval (B = 10^4,
default_rng(0)), P(attain); the kappa=1 sensitivity-adjusted slope (kappa = 1,
Delta_lin from the stored support indices as ovl_score.py computes it) where
the 512-row draws share more than 5 percent of the pool; the absolute
query-mean spread at n = 64 and 512; the Spearman correlation of the slope
with the feature count; then the units SA1-SA5.

Usage: python scripts/exp/sa_score.py --glob 'scripts/exp/sa_*.json' --out scripts/exp/sa_score.json"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
import re

import numpy as np

STRIP_D = {"electricity": 8, "jm1": 21, "phoneme": 5, "numerai": 21, "churn": 20, "wilt": 5,
           "credit_gmsc": 10, "covertype_b": 10, "pol": 26, "house_16h": 16, "miniboone": 50,
           "eye_movements": 20}


def fbar(si):
    S = [set(int(v) for v in s) for s in si]
    n = len(si[0])
    return float(np.mean([len(S[r] & S[s]) / n for r, s in itertools.combinations(range(len(S)), 2)]))


def slope_from_P(mats, ns, idx=None):
    v = []
    for P in mats:
        M = P if idx is None else P[idx]
        v.append(M.std(axis=0, ddof=1).mean())
    v = np.array(v)
    if (v <= 0).any():
        return None
    return float(np.polyfit(np.log(ns), np.log(v), 1)[0])


def score(rows, B):
    cells = [r for r in rows if 64 <= r["n"] <= 512 and ("ratio" not in r or r["ratio"] >= 3.0)]
    if len(cells) < 3:
        return {"n_cells": len(cells), "inconclusive": True}
    ns = [r["n"] for r in cells]
    mats = [np.asarray(r["probs"]) for r in cells]
    R = mats[0].shape[0]
    point = slope_from_P(mats, ns)
    rng = np.random.default_rng(0)
    reps, redrawn = [], 0
    while len(reps) < B:
        idx = rng.integers(0, R, R)
        s = slope_from_P(mats, ns, idx)
        if s is None:
            redrawn += 1
            continue
        reps.append(s)
    reps = np.array(reps)
    out = {"n_cells": len(cells), "ns": ns, "R": int(R), "point": point,
           "ci": [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))],
           "p_attain": float(np.mean(reps <= -0.5)), "redrawn": redrawn}
    out["attains"] = point <= -0.5
    out["resolved_attain"] = out["ci"][1] <= -0.5
    out["status"] = ("attains, resolved" if (point <= -0.5 and out["ci"][1] <= -0.5) else
                     "short, resolved" if (point > -0.5 and out["ci"][0] > -0.5) else
                     "attains at the point, at the bar" if point <= -0.5 else "short at the point, at the bar")
    if all("support_indices" in r for r in cells):
        fbs = np.array([fbar(r["support_indices"]) for r in cells])
        out["fbar"] = [float(x) for x in fbs]
        if fbs.max() > 0.05:
            delta_lin = float(np.polyfit(np.log(ns), -0.5 * np.log(1 - fbs), 1)[0])
            out["delta_lin"] = delta_lin
            out["corrected_ceiling"] = {"kappa": 1.0, "point": point + delta_lin,
                                        "ci": [out["ci"][0] + delta_lin, out["ci"][1] + delta_lin],
                                        "p_attain": float(np.mean(reps + delta_lin <= -0.5))}
    return out


def spearman(x, y):
    # Spearman's rank correlation with average ranks for ties (the standard
    # definition; the first cut used argsort ranks, which break ties by input
    # order and made the printed digit depend on file order: -0.54 under
    # alphabetical order against -0.50 with average ranks; the SA4 outcome is
    # the same under every tie order). Corrected 2026-08-22; the registration's
    # wording ("Spearman rank correlation") binds.
    from scipy.stats import rankdata
    rx = rankdata(np.asarray(x, dtype=float), method="average")
    ry = rankdata(np.asarray(y, dtype=float), method="average")
    return float(np.corrcoef(rx, ry)[0, 1])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="scripts/exp/sa_*.json")
    ap.add_argument("--b", type=int, default=10_000)
    ap.add_argument("--out", default="scripts/exp/sa_score.json")
    a = ap.parse_args()
    arms = {}
    for path in sorted(glob.glob(a.glob)):
        m = re.search(r"sa_([a-z0-9_]+)\.json$", os.path.basename(path))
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
        arms[ds] = {"file": path, "d": STRIP_D[ds], "levels": lv,
                    "cells": [{"n": r["n"], "sd_mean": r["sd_mean"], "floor_mean": r.get("floor_mean"), "ratio": r.get("ratio")} for r in rows],
                    "window": score(rows, a.b)}
        w = arms[ds]["window"]
        print(f"[sa] {ds} (d={STRIP_D[ds]}): " + (f"64-512 {w['point']:+.3f} [{w['ci'][0]:+.2f}, {w['ci'][1]:+.2f}] P={w['p_attain']:.2f} ({w['status']})"
              + (f"; ceiling-corrected {w['corrected_ceiling']['point']:+.3f}" if "corrected_ceiling" in w else "")
              + f"; level 64 {lv.get(64, float('nan')):.4f}, 512 {lv.get(512, float('nan')):.4f}" if not w.get("inconclusive") else f"inconclusive ({w['n_cells']} cells)"))
    ev = {k: v for k, v in arms.items() if not v["window"].get("inconclusive")}
    pts = {k: v["window"]["point"] for k, v in ev.items()}
    units = {}

    def unit(name, pred, cond, prior):
        units[name] = {"prediction": pred, "prior": prior, "outcome": None if cond is None else ("HIT" if cond else "MISS")}
    full = len(ev) == 12
    unit("SA1", "at least nine of twelve short at the point estimate over 64-512",
         None if not full else sum(1 for p in pts.values() if p > -0.5) >= 9, 0.80)
    unit("SA2", "no dataset reaches the rate resolved over 64-512",
         None if not full else not any(v["window"]["resolved_attain"] for v in ev.values()), 0.65)
    unit("SA3", "no dataset reaches the rate at the point estimate over 64-512",
         None if not full else not any(p <= -0.5 for p in pts.values()), 0.50)
    rho = spearman([ev[k]["d"] for k in ev], [pts[k] for k in ev]) if len(ev) >= 5 else None
    unit("SA4", "slope flatter at higher d (Spearman rho > 0 between slope and d)", None if rho is None or not full else rho > 0, 0.60)
    l512 = [ev[k]["levels"].get(512) for k in ev]
    unit("SA5", "query-mean spread at n = 512 in [0.03, 0.20] on every dataset",
         None if not full or any(v is None for v in l512) else all(0.03 <= v <= 0.20 for v in l512), 0.70)
    for k, v in units.items():
        print(f"  {k}: {v['prediction']}: {v['outcome']} (prior {v['prior']:.2f})")
    n_hit = sum(1 for v in units.values() if v["outcome"] == "HIT"); n_miss = sum(1 for v in units.values() if v["outcome"] == "MISS")
    print(f"  units: {n_hit} HIT, {n_miss} MISS, {sum(1 for v in units.values() if v['outcome'] is None)} unevaluable; spearman rho {rho}")
    print(f"  slopes: " + ", ".join(f"{k} {pts[k]:+.2f}" for k in sorted(pts, key=lambda k: pts[k])))
    json.dump({"arms": arms, "units": units, "n_hit": n_hit, "n_miss": n_miss, "spearman_slope_vs_d": rho},
              open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
