#!/usr/bin/env python3
r"""Scorer for arm VE, the vendor-default ensemble spread (v2.5 eight-estimator
ensemble; Mitra's seeded vendor inference stack).

Registered: registrations/preregister_c9_denominator_2026-08-22.md
(section 3). Files: ve_v25ens_{higgs,magic}.json (k10b_tabpfn.py
--n-estimators 8 --store-probs, ns 64-4096, R = 24) and
ve_mitravs_{higgs,magic}.json (variance_vs_n.py --model mitra --vendor-stack
--store-probs, ns 64-1024, R = 24). Per arm: the K10 slope over the
unconfounded cells (V >= 3F) of the shipped window 64-1024 (and 64-4096 for
the ensemble, kappa=1 sensitivity-adjusted on magic as in App. D), the paired
support-resampled 95 percent interval (B = 10^4, default_rng(0)), P(attain),
the per-cell V/F ratios; then the units VE1-VE7.

Usage: python scripts/exp/ve_score.py --glob 'scripts/exp/ve_*.json' --out scripts/exp/ve_score.json"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
import re

import numpy as np

SINGLE = {"higgs": -0.12, "magic": -0.34}  # v2.5 single-estimator shipped-window slopes (Table tab:spread)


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


def score_window(rows, lo, hi, B, correct):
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
    out = {"n_cells": len(cells), "ns": ns, "R": int(R), "point": point,
           "ci": [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))],
           "p_attain": float(np.mean(reps <= -0.5)), "redrawn": redrawn}
    out["status"] = ("attains, resolved" if (point <= -0.5 and out["ci"][1] <= -0.5) else
                     "short, resolved" if (point > -0.5 and out["ci"][0] > -0.5) else
                     "attains at the point, at the bar" if point <= -0.5 else "short at the point, at the bar")
    if correct and all("support_indices" in r for r in cells):
        fbs = np.array([fbar(r["support_indices"]) for r in cells])
        delta_lin = float(np.polyfit(np.log(ns), -0.5 * np.log(1 - fbs), 1)[0])
        out["fbar"] = [float(x) for x in fbs]
        out["delta_lin"] = delta_lin
        out["corrected_ceiling"] = {"kappa": 1.0, "point": point + delta_lin,
                                    "ci": [out["ci"][0] + delta_lin, out["ci"][1] + delta_lin],
                                    "p_attain": float(np.mean(reps + delta_lin <= -0.5))}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="scripts/exp/ve_*.json")
    ap.add_argument("--b", type=int, default=10_000)
    ap.add_argument("--out", default="scripts/exp/ve_score.json")
    a = ap.parse_args()
    arms = {}
    for path in sorted(glob.glob(a.glob)):
        m = re.search(r"ve_(v25ens|mitravs)_(higgs|magic)\.json$", os.path.basename(path))
        if not m:
            continue
        arm, ds = m.group(1), m.group(2)
        rows = [r for r in json.load(open(path)) if "probs" in r]
        for r in rows:
            P = np.asarray(r["probs"])
            rel = abs(P.std(axis=0, ddof=1).mean() - r["sd_mean"]) / max(abs(r["sd_mean"]), 1e-30)
            if rel > 1e-9:
                raise SystemExit(f"HALT: {path} n={r['n']} stored sd_mean mismatch (rel {rel:.2e})")
        win = {"shipped": score_window(rows, 64, 1024, a.b, False)}
        if arm == "v25ens" and any(r["n"] >= 2048 for r in rows):
            win["full4096"] = score_window(rows, 64, 4096, a.b, ds == "magic")
        arms[f"{arm}-{ds}"] = {"file": path, "arm": arm, "dataset": ds,
                               "cells": [{"n": r["n"], "sd_mean": r["sd_mean"], "floor_mean": r.get("floor_mean"), "ratio": r.get("ratio"), "sec": r.get("sec")} for r in rows],
                               "windows": win}
        print(f"[ve] {arm}-{ds}: " + "; ".join(
            f"{w} {v['point']:+.3f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}] P={v['p_attain']:.2f} ({v['status']})"
            + (f"; ceiling {v['corrected_ceiling']['point']:+.3f}" if "corrected_ceiling" in v else "")
            if not v.get("inconclusive") else f"{w} inconclusive ({v['n_cells']} cells)" for w, v in win.items())
            + "; V/F " + ", ".join(f"{c['n']}:{(c['ratio'] if c['ratio'] is not None else float('nan')):.1f}" for c in arms[f'{arm}-{ds}']['cells']))

    def g(arm, w="shipped"):
        v = arms.get(arm, {}).get("windows", {}).get(w)
        return None if v is None or v.get("inconclusive") else v["point"]

    units = {}

    def unit(name, pred, cond, prior):
        units[name] = {"prediction": pred, "prior": prior, "outcome": None if cond is None else ("HIT" if cond else "MISS")}
    p = g("v25ens-higgs"); unit("VE1", "v2.5 ensemble higgs 64-1024 short", None if p is None else p > -0.5, 0.80)
    p = g("v25ens-magic"); unit("VE2", "v2.5 ensemble magic 64-1024 short", None if p is None else p > -0.5, 0.75)
    ps = [g("v25ens-higgs"), g("v25ens-magic")]
    unit("VE3", "ensemble 64-1024 slopes within 0.10 of single-estimator (-0.12, -0.34)",
         None if None in ps else all(abs(p - SINGLE[d]) <= 0.10 for p, d in zip(ps, ("higgs", "magic"))), 0.65)
    p = g("mitravs-higgs"); unit("VE4", "Mitra vendor stack (seeded) higgs 64-1024 short", None if p is None else p > -0.5, 0.75)
    p = g("mitravs-magic"); unit("VE5", "Mitra vendor stack (seeded) magic 64-1024 short", None if p is None else p > -0.5, 0.70)
    mc = [c for k in ("mitravs-higgs", "mitravs-magic") if k in arms for c in arms[k]["cells"] if c["n"] <= 1024]
    unit("VE6", "Mitra vendor stack floor below the spread at 3x on every 64-1024 cell",
         None if len(mc) < 10 or any(c["ratio"] is None for c in mc) else all(c["ratio"] >= 3.0 for c in mc), 0.60)
    p = g("v25ens-higgs", "full4096"); unit("VE7", "v2.5 ensemble higgs 64-4096 short", None if p is None else p > -0.5, 0.70)
    for k, v in units.items():
        print(f"  {k}: {v['prediction']}: {v['outcome']} (prior {v['prior']:.2f})")
    n_hit = sum(1 for v in units.values() if v["outcome"] == "HIT"); n_miss = sum(1 for v in units.values() if v["outcome"] == "MISS")
    print(f"  units: {n_hit} HIT, {n_miss} MISS, {sum(1 for v in units.values() if v['outcome'] is None)} unevaluable")
    json.dump({"arms": arms, "units": units, "n_hit": n_hit, "n_miss": n_miss}, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
