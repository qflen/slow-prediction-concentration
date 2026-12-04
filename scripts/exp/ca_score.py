#!/usr/bin/env python3
r"""Scorer for arm CA, the classical refit anchors of the spread instrument.

Registered: registrations/preregister_c8_classical_spread_2026-08-22.md
(sections 2-4). Per learner x dataset JSON (variance_vs_n.py --model classical
--store-probs): the OLS slope of log sd_mean on log n over the unconfounded
cells (V >= 3F) of three windows (shipped 64-1024, extension 1024-8192, full
64-8192), the registered support-resampled 95 percent interval (paired
draw-index resampling, B = 10^4, default_rng(0); spread_support_ci
convention, including the sd_mean consistency gate and the degenerate-
replicate redraw), P(attain) = P(slope <= -1/2), and, for magic extension
windows, the overlap-corrected slope at kappa = 1 (the registered sensitivity setting) and
kappa = 0.8 (the within-arm value) with Delta_lin from the stored support
indices exactly as ovl_score.py computes it. Then the units CA1-CA8.

Usage: python scripts/exp/ca_score.py --glob 'scripts/exp/ca_*.json' --out scripts/exp/ca_score.json"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
import re

import numpy as np

WINDOWS = {"shipped": (64, 1024), "extension": (1024, 8192), "full": (64, 8192)}
KAPPAS = {"ceiling": 1.0, "within": 0.8}


def fbar(si) -> float:
    S = [set(int(v) for v in s) for s in si]
    n = len(si[0])
    f = [len(S[r] & S[s]) / n for r, s in itertools.combinations(range(len(S)), 2)]
    return float(np.mean(f))


def slope_from_P(mats, ns, idx=None):
    v = []
    for P in mats:
        M = P if idx is None else P[idx]
        v.append(M.std(axis=0, ddof=1).mean())
    v = np.array(v)
    if (v <= 0).any():
        return None
    return float(np.polyfit(np.log(ns), np.log(v), 1)[0])


def score_window(rows, lo, hi, B, dataset):
    cells = [r for r in rows if lo <= r["n"] <= hi and ("ratio" not in r or r["ratio"] >= 3.0)]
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
    out = {"n_cells": len(cells), "ns": ns, "point": point,
           "ci": [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))],
           "p_attain": float(np.mean(reps <= -0.5)), "redrawn": redrawn, "R": R}
    out["attains"] = point <= -0.5
    out["resolved"] = out["ci"][1] <= -0.5 or out["ci"][0] > -0.5
    out["status"] = ("attains, resolved" if (point <= -0.5 and out["ci"][1] <= -0.5) else
                     "short, resolved" if (point > -0.5 and out["ci"][0] > -0.5) else
                     "attains at the point, at the bar" if point <= -0.5 else "short at the point, at the bar")
    if dataset == "magic" and any("support_indices" in r for r in cells):
        fbs = np.array([fbar(r["support_indices"]) for r in cells])
        delta_lin = float(np.polyfit(np.log(ns), -0.5 * np.log(1 - fbs), 1)[0])
        out["fbar"] = [float(x) for x in fbs]
        out["delta_lin"] = delta_lin
        for name, k in KAPPAS.items():
            corr = point + k * delta_lin
            ci = [out["ci"][0] + k * delta_lin, out["ci"][1] + k * delta_lin]
            out[f"corrected_{name}"] = {"kappa": k, "point": corr, "ci": ci,
                                        "p_attain": float(np.mean(reps + k * delta_lin <= -0.5)),
                                        "attains": corr <= -0.5}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="scripts/exp/ca_*.json")
    ap.add_argument("--b", type=int, default=10_000)
    ap.add_argument("--out", default="scripts/exp/ca_score.json")
    a = ap.parse_args()
    arms = {}
    for path in sorted(glob.glob(a.glob)):
        m = re.search(r"ca_([a-z]+)_(higgs|magic)\.json$", os.path.basename(path))
        if not m:
            continue
        learner, ds = m.group(1), m.group(2)
        rows = [r for r in json.load(open(path)) if "probs" in r]
        for r in rows:  # consistency gate (registered halt)
            P = np.asarray(r["probs"])
            got = P.std(axis=0, ddof=1).mean()
            rel = abs(got - r["sd_mean"]) / max(abs(r["sd_mean"]), 1e-30)
            if rel > 1e-9:
                raise SystemExit(f"HALT: {path} n={r['n']} stored sd_mean mismatch (rel {rel:.2e})")
        arms[f"{learner}-{ds}"] = {"file": path, "learner": learner, "dataset": ds,
                                   "cells": [{"n": r["n"], "sd_mean": r["sd_mean"], "ratio": r.get("ratio")} for r in rows],
                                   "windows": {w: score_window(rows, lo, hi, a.b, ds) for w, (lo, hi) in WINDOWS.items()}}
        print(f"[ca] {learner}-{ds}: " + "; ".join(
            f"{w} {v.get('point', float('nan')):+.3f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}] P={v['p_attain']:.2f} ({v['status']})"
            if not v.get("inconclusive") else f"{w} inconclusive ({v['n_cells']} cells)"
            for w, v in arms[f"{learner}-{ds}"]["windows"].items()))
        if ds == "magic":
            for w in ("extension", "full"):
                v = arms[f"{learner}-{ds}"]["windows"][w]
                if "corrected_ceiling" in v:
                    print(f"      {w} magic corrected: ceiling {v['corrected_ceiling']['point']:+.3f} "
                          f"[{v['corrected_ceiling']['ci'][0]:+.2f}, {v['corrected_ceiling']['ci'][1]:+.2f}]; "
                          f"within {v['corrected_within']['point']:+.3f}; delta_lin {v['delta_lin']:+.3f}")

    def g(arm, w, key="point", corrected=None):
        v = arms.get(arm, {}).get("windows", {}).get(w, {})
        if v.get("inconclusive", False):
            return None
        return v[corrected][key] if corrected else v[key]

    units = {}
    def unit(name, pred, cond, prior):
        units[name] = {"prediction": pred, "prior": prior,
                       "outcome": None if cond is None else ("HIT" if cond else "MISS")}
    p = g("logreg-higgs", "extension"); unit("CA1", "logreg-higgs extension attains", None if p is None else p <= -0.5, 0.80)
    p = g("logreg-magic", "extension", corrected="corrected_ceiling"); unit("CA2", "logreg-magic extension attains (ceiling-corrected)", None if p is None else p <= -0.5, 0.65)
    p = g("logreg-higgs", "shipped"); unit("CA3a", "logreg-higgs shipped short", None if p is None else p > -0.5, 0.70)
    p = g("logreg-magic", "shipped"); unit("CA3b", "logreg-magic shipped short", None if p is None else p > -0.5, 0.60)
    ks = [g("knnsqrt-higgs", "full"), g("knnsqrt-magic", "full")]
    unit("CA4", "knnsqrt full slope in [-0.35, -0.15] on both", None if None in ks else all(-0.35 <= k <= -0.15 for k in ks), 0.80)
    ks = [g("knn-higgs", "full"), g("knn-magic", "full")]
    unit("CA5", "knn (k=5) full slope > -0.15 on both", None if None in ks else all(k > -0.15 for k in ks), 0.80)
    xs = [g("xgb-higgs", "shipped"), g("xgb-magic", "shipped"), g("xgb-higgs", "extension"), g("xgb-magic", "extension", corrected="corrected_ceiling")]
    unit("CA6", "xgb short on both datasets, shipped and extension", None if None in xs else all(x > -0.5 for x in xs), 0.80)
    rs = [g("rf-higgs", "full"), g("rf-magic", "full", corrected="corrected_ceiling")]
    unit("CA7", "rf short on both datasets, full window", None if None in rs else all(r > -0.5 for r in rs), 0.65)
    pairs = [(g(f"{L}-higgs", "shipped"), g(f"{L}-magic", "shipped")) for L in ("logreg", "xgb", "mlp", "knnsqrt", "rf")]
    unit("CA8", "higgs shipped slope flatter than magic for every learner except knn", None if any(None in pr for pr in pairs) else all(h > m for h, m in pairs), 0.60)
    for k, v in units.items():
        print(f"  {k}: {v['prediction']}: {v['outcome']} (prior {v['prior']:.2f})")
    n_hit = sum(1 for v in units.values() if v["outcome"] == "HIT"); n_miss = sum(1 for v in units.values() if v["outcome"] == "MISS")
    print(f"  units: {n_hit} HIT, {n_miss} MISS, {sum(1 for v in units.values() if v['outcome'] is None)} unevaluable")
    json.dump({"arms": arms, "units": units, "n_hit": n_hit, "n_miss": n_miss}, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
