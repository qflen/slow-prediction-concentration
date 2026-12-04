#!/usr/bin/env python3
"""Scorer for arm DH, the overlap-free higgs extension on disjoint supports.

Registered: registrations/preregister_c9_disjoint_higgs_2026-08-22.md
(sections 2-5). Per arm JSON (variance_vs_n.py / k10b_tabpfn.py --disjoint
--dataset higgs_full): the OLS slope of log sd_mean on log n over the
unconfounded cells (V >= 3F) of the registered windows (shipped 64-1024,
extension 1024-8192, long 1024-16384, ext32 1024-32768 where the cell exists,
logreg_long 1024-65536 for the refit anchor, full 64-max), the registered
support-resampled 95 percent interval (paired draw-index resampling, B = 10^4,
default_rng(0); spread_support_ci convention with the sd_mean consistency gate
and the degenerate-replicate redraw), P(attain) = P(slope <= -1/2), per-octave
local slopes from the cell means, and a disjointness check on the stored
support indices (every pair of supports at each n shares zero rows; the
scorer HALTS otherwise). NO overlap correction (f = 0 by construction). Then
the units DH1-DH7.

Usage: python scripts/exp/dh_score.py --glob 'scripts/exp/dh_*.json' --out scripts/exp/dh_score.json
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
import re

import numpy as np

WINDOWS = {"shipped": (64, 1024), "extension": (1024, 8192), "long": (1024, 16384),
           "ext32": (1024, 32768), "logreg_long": (1024, 65536), "full": (64, 10 ** 9)}
STORED_EXT = {"v25": (1024, 8192, -0.12), "tabicl": (1024, 4096, -0.12),
              "mitra": (1024, 4096, -0.41), "logreg": (1024, 8192, -0.53)}
STORED_SHIPPED = {"v25": -0.12, "tabicl": -0.28, "mitra": -0.06, "logreg": -0.52}


def slope_from_P(mats, ns, idx=None):
    v = []
    for P in mats:
        M = P if idx is None else P[idx]
        v.append(M.std(axis=0, ddof=1).mean())
    v = np.array(v)
    if (v <= 0).any():
        return None
    return float(np.polyfit(np.log(ns), np.log(v), 1)[0])


def score_window(rows, lo, hi, B):
    cells = [r for r in rows if lo <= r["n"] <= hi and ("ratio" not in r or r["ratio"] >= 3.0)]
    if len(cells) < 3:
        return {"n_cells": len(cells), "inconclusive": True}
    ns = [r["n"] for r in cells]
    mats = [np.asarray(r["probs"]) for r in cells]
    Rs = [int(m.shape[0]) for m in mats]
    paired = len(set(Rs)) == 1
    point = slope_from_P(mats, ns)
    rng = np.random.default_rng(0)
    reps, redrawn = [], 0
    while len(reps) < B:
        # Registered: paired draw-index resampling (the spread_support_ci
        # convention) when every cell has the same R; when cells differ in R
        # (R = 48 below 16384, 24 at 16384, 16 at 32768) each cell's draws are
        # resampled independently, which is the exact bootstrap for draws
        # that are independent across n, as disjoint draws are.
        if paired:
            idx = rng.integers(0, Rs[0], Rs[0])
            s = slope_from_P(mats, ns, idx)
        else:
            v = []
            for m in mats:
                idx = rng.integers(0, m.shape[0], m.shape[0])
                v.append(m[idx].std(axis=0, ddof=1).mean())
            v = np.array(v)
            s = None if (v <= 0).any() else float(np.polyfit(np.log(ns), np.log(v), 1)[0])
        if s is None:
            redrawn += 1
            continue
        reps.append(s)
    reps = np.array(reps)
    out = {"n_cells": len(cells), "ns": ns, "R_per_cell": Rs, "paired_resampling": paired,
           "point": point, "ci": [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))],
           "p_attain": float(np.mean(reps <= -0.5)), "redrawn": redrawn}
    out["attains"] = point <= -0.5
    out["resolved"] = out["ci"][1] <= -0.5 or out["ci"][0] > -0.5
    out["status"] = ("attains, resolved" if (point <= -0.5 and out["ci"][1] <= -0.5) else
                     "short, resolved" if (point > -0.5 and out["ci"][0] > -0.5) else
                     "attains at the point, at the bar" if point <= -0.5 else "short at the point, at the bar")
    return out


def check_disjoint(rows):
    report = {}
    for r in rows:
        si = r.get("support_indices")
        if si is None:
            raise SystemExit(f"HALT: n={r['n']} has no stored support indices")
        S = [set(int(v) for v in s) for s in si]
        shared = max((len(a & b) for a, b in itertools.combinations(S, 2)), default=0)
        sizes = sorted(set(len(s) for s in S))
        report[int(r["n"])] = {"R": len(S), "max_shared_rows": int(shared), "sizes": sizes}
        if shared != 0 or sizes != [int(r["n"])]:
            raise SystemExit(f"HALT: n={r['n']} supports not disjoint or wrong size: {report[int(r['n'])]}")
        if not r.get("disjoint", False):
            raise SystemExit(f"HALT: n={r['n']} record not flagged disjoint")
    return report


def local_slopes(rows):
    rows = sorted(rows, key=lambda r: r["n"])
    out = []
    for a, b in zip(rows, rows[1:]):
        if ("ratio" in a and a["ratio"] < 3.0) or ("ratio" in b and b["ratio"] < 3.0):
            continue
        out.append({"from": a["n"], "to": b["n"],
                    "slope": float((np.log(b["sd_mean"]) - np.log(a["sd_mean"])) / (np.log(b["n"]) - np.log(a["n"])))})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="scripts/exp/dh_*.json")
    ap.add_argument("--b", type=int, default=10_000)
    ap.add_argument("--out", default="scripts/exp/dh_score.json")
    a = ap.parse_args()
    arms = {}
    for path in sorted(glob.glob(a.glob)):
        m = re.search(r"dh_(logreg|tabicl|v25|mitra)_higgs\.json$", os.path.basename(path))
        if not m:
            continue
        model = m.group(1)
        rows = [r for r in json.load(open(path)) if "probs" in r]
        for r in rows:  # consistency gate (registered halt)
            P = np.asarray(r["probs"])
            got = P.std(axis=0, ddof=1).mean()
            rel = abs(got - r["sd_mean"]) / max(abs(r["sd_mean"]), 1e-30)
            if rel > 1e-9:
                raise SystemExit(f"HALT: {path} n={r['n']} stored sd_mean mismatch (rel {rel:.2e})")
        disj = check_disjoint(rows)
        win = {}
        for w, (lo, hi) in WINDOWS.items():
            if w == "logreg_long" and model != "logreg":
                continue
            if w == "ext32" and not any(r["n"] == 32768 for r in rows):
                continue
            if w == "long" and not any(r["n"] == 16384 for r in rows):
                continue
            win[w] = score_window(rows, lo, hi, a.b)
        arms[model] = {"file": path, "model": model,
                       "cells": [{"n": r["n"], "R": int(np.asarray(r["probs"]).shape[0]), "sd_mean": r["sd_mean"],
                                  "floor_mean": r.get("floor_mean"), "ratio": r.get("ratio"), "sec": r.get("sec"),
                                  "pool_rows": r.get("pool_rows")} for r in rows],
                       "disjointness": disj, "local_slopes": local_slopes(rows), "windows": win}
        print(f"[dh] {model}-higgs (pool {rows[0].get('pool_rows')} rows; max shared rows {max(v['max_shared_rows'] for v in disj.values())}): " + "; ".join(
            f"{w} {v['point']:+.3f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}] P={v['p_attain']:.2f} ({v['status']}; R {v['R_per_cell']})"
            if not v.get("inconclusive") else f"{w} inconclusive ({v['n_cells']} cells)" for w, v in win.items()))
        print("      local slopes: " + ", ".join(f"{s['from']}->{s['to']} {s['slope']:+.2f}" for s in arms[model]["local_slopes"]))

    def g(model, w, key="point"):
        v = arms.get(model, {}).get("windows", {}).get(w)
        if v is None or v.get("inconclusive", False):
            return None
        return v[key]

    units = {}

    def unit(name, pred, cond, prior):
        units[name] = {"prediction": pred, "prior": prior,
                       "outcome": None if cond is None else ("HIT" if cond else "MISS")}

    p = g("v25", "long"); unit("DH1", "v2.5-higgs short over 1024-16384", None if p is None else p > -0.5, 0.70)
    p = g("tabicl", "long"); unit("DH2", "TabICLv2-higgs short over 1024-16384", None if p is None else p > -0.5, 0.70)
    p = g("mitra", "extension")
    if p is None:
        p = g("mitra", "full") if arms.get("mitra") and max(c["n"] for c in arms["mitra"]["cells"]) < 8192 else None
        pred = "Mitra-higgs short over 1024-4096 (8192 cell dropped)"
    else:
        pred = "Mitra-higgs short over 1024-8192"
    unit("DH3", pred, None if p is None else p > -0.5, 0.70)
    p = g("logreg", "long"); unit("DH4", "logreg-higgs attains over 1024-16384", None if p is None else p <= -0.5, 0.90)
    for tag, model in zip("abcd", ("v25", "tabicl", "mitra", "logreg")):
        lo, hi, stored = STORED_EXT[model]
        v = arms.get(model, {}).get("windows", {})
        # the stored arm's own window: recompute on exactly that window
        rows = [r for r in (json.load(open(arms[model]["file"])) if model in arms else []) if "probs" in r]
        sw = score_window(rows, lo, hi, 2000) if rows else {"inconclusive": True}
        pt = None if sw.get("inconclusive") else sw["point"]
        units[f"DH5{tag}"] = {"prediction": f"{model} disjoint {lo}-{hi} within 0.05 of stored {stored:+.2f}", "prior": 0.80,
                              "disjoint_point": pt, "outcome": None if pt is None else ("HIT" if abs(pt - stored) <= 0.05 else "MISS")}
    for tag, model in zip("abcd", ("v25", "tabicl", "mitra", "logreg")):
        pt = g(model, "shipped"); stored = STORED_SHIPPED[model]
        units[f"DH6{tag}"] = {"prediction": f"{model} disjoint shipped 64-1024 within 0.05 of stored {stored:+.2f}", "prior": 0.80,
                              "disjoint_point": pt, "outcome": None if pt is None else ("HIT" if abs(pt - stored) <= 0.05 else "MISS")}
    for tag, model in zip("ab", ("v25", "tabicl")):
        pt = g(model, "ext32")
        units[f"DH7{tag}"] = {"prediction": f"{model} short over 1024-32768 (if the cell ran)", "prior": 0.65,
                              "outcome": None if pt is None else ("HIT" if pt > -0.5 else "MISS")}
    branch = "F"
    for model, w in (("v25", "long"), ("tabicl", "long"), ("mitra", "extension")):
        pt = g(model, w)
        if pt is not None and pt <= -0.5:
            branch = "B"
    at_bar = [m for m, w in (("v25", "long"), ("tabicl", "long"), ("mitra", "extension"))
              if arms.get(m, {}).get("windows", {}).get(w) and not arms[m]["windows"][w].get("inconclusive")
              and arms[m]["windows"][w]["ci"][0] <= -0.5 < arms[m]["windows"][w]["point"]]
    for k, v in units.items():
        print(f"  {k}: {v['prediction']}: {v['outcome']} (prior {v['prior']:.2f})" + (f" [disjoint {v['disjoint_point']:+.3f}]" if v.get("disjoint_point") is not None else ""))
    n_hit = sum(1 for v in units.values() if v["outcome"] == "HIT"); n_miss = sum(1 for v in units.values() if v["outcome"] == "MISS")
    print(f"  units: {n_hit} HIT, {n_miss} MISS, {sum(1 for v in units.values() if v['outcome'] is None)} unevaluable")
    print(f"  BRANCH: {branch}" + (f" (at the bar: {at_bar})" if at_bar else ""))
    json.dump({"arms": arms, "units": units, "n_hit": n_hit, "n_miss": n_miss, "branch": branch, "at_bar": at_bar},
              open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
