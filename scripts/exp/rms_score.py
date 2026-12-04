#!/usr/bin/env python3
"""Scorer for arm RMS: the root-mean-square replace-one exponent for TabICLv2.

Registered: registrations/preregister_c9_rms_2026-08-22.md (sections 2-4).
Inputs: scripts/exp/rms_tabicl_{higgs,magic}.json (influence_decay.py --k 512
--store-matrix, ns 64-512, seeds 0-5) and the per-cell matrices in
rms_tabicl_<ds>_mats/n<n>_s<seed>.npz (D: margins with row i deleted, k x q;
DP: probabilities; base, basep; ki, si, sel).

Reproduction gate (halt): each cell's Q_pair and Q_pair_max on both scales,
recomputed from the stored matrices, must match the ask-2 artifact
(ask2_exact_tabicl_<ds>.json, same seeds and protocol) to a relative 1e-6.

Statistics per cell: Q_pair_rms = query mean of sqrt(mean over pairs i<j of
(m_i - m_j)^2), on the margin scale (from D) and the probability scale (from
DP); the global RMS (sqrt of the mean over pairs and queries) as a secondary;
the exponents: negated per-seed OLS slopes of log Q on log n over 64-512,
mean and SE over six seeds, t against 1/2. For comparison Q_pair and
Q_pair_max (k = n) are refit from the same matrices. Then units R1-R5.

Usage: python scripts/exp/rms_score.py --out scripts/exp/rms_score.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re

import numpy as np

SPREAD_SLOPE = {"higgs": -0.28, "magic": -0.37}  # TabICLv2 shipped-window spread slopes (Table tab:spread-main)


def cell_stats(z):
    D, DP = z["D"], z["DP"]
    out = {}
    for tag, M, base in (("", D, z["base"]), ("_p", DP, z["basep"])):
        k = M.shape[0]
        iu = np.triu_indices(k, 1)
        P = M[:, None, :] - M[None, :, :]
        Pabs = np.abs(P[iu])                       # (pairs, queries)
        out["Q_pair" + tag] = float(Pabs.mean(axis=0).mean())
        out["Q_pair_max" + tag] = float(Pabs.max(axis=0).mean())
        sq = (P[iu] ** 2)
        out["Q_pair_rms" + tag] = float(np.sqrt(sq.mean(axis=0)).mean())   # query mean of per-query RMS
        out["Q_pair_rms_global" + tag] = float(np.sqrt(sq.mean()))         # global RMS
    return out


def fit(rows, key):
    seeds = sorted(set(r["seed"] for r in rows))
    slopes = []
    for s in seeds:
        cells = sorted([r for r in rows if r["seed"] == s], key=lambda r: r["n"])
        if len(cells) < 3:
            continue
        x = np.log([c["n"] for c in cells]); y = np.log([c[key] for c in cells])
        slopes.append(-float(np.polyfit(x, y, 1)[0]))
    a = float(np.mean(slopes)); se = float(np.std(slopes, ddof=1) / np.sqrt(len(slopes))) if len(slopes) > 1 else float("nan")
    return {"alpha": a, "se": se, "t_vs_half": (a - 0.5) / se if se > 0 else float("nan"), "n_seeds": len(slopes), "per_seed": slopes}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="scripts/exp/rms_score.json")
    a = ap.parse_args()
    res = {}
    for ds in ("higgs", "magic"):
        path = f"scripts/exp/rms_tabicl_{ds}.json"
        if not os.path.exists(path):
            print(f"[rms] {ds}: no artifact"); continue
        rows = json.load(open(path))
        ask2 = {(r["n"], r["seed"]): r for r in json.load(open(f"scripts/exp/ask2_exact_tabicl_{ds}.json"))}
        cells = []
        for r in rows:
            zp = f"scripts/exp/rms_tabicl_{ds}_mats/n{r['n']}_s{r['seed']}.npz"
            z = np.load(zp)
            st = cell_stats(z)
            ref = ask2.get((r["n"], r["seed"]))
            if ref is None:
                raise SystemExit(f"HALT: no ask-2 reference cell for n={r['n']} seed={r['seed']}")
            for key in ("Q_pair", "Q_pair_max", "Q_pair_p", "Q_pair_max_p"):
                rel = abs(st[key] - ref[key]) / max(abs(ref[key]), 1e-30)
                if rel > 1e-6:
                    raise SystemExit(f"HALT: {ds} n={r['n']} seed={r['seed']} {key} recomputed {st[key]:.8f} vs ask-2 {ref[key]:.8f} (rel {rel:.2e})")
            st.update(n=r["n"], seed=r["seed"], k=r["k"], wall_s=r.get("wall_s"))
            cells.append(st)
        fits = {key: fit(cells, key) for key in ("Q_pair", "Q_pair_max", "Q_pair_rms", "Q_pair_rms_global",
                                                  "Q_pair_p", "Q_pair_max_p", "Q_pair_rms_p", "Q_pair_rms_global_p")}
        res[ds] = {"cells": cells, "fits": fits, "reproduction_gate": "passed (rel 1e-6 on Q_pair and Q_pair_max, both scales, every cell)"}
        print(f"[rms] {ds}: " + "; ".join(f"{k} alpha {v['alpha']:.3f} ({v['se']:.3f}) t {v['t_vs_half']:+.1f}" for k, v in fits.items()))
    units = {}

    def unit(name, pred, cond, prior):
        units[name] = {"prediction": pred, "prior": prior, "outcome": None if cond is None else ("HIT" if cond else "MISS")}
    if len(res) == 2:
        order_ok = []
        for ds in ("higgs", "magic"):
            f = res[ds]["fits"]
            for sc in ("", "_p"):
                lo, hi = sorted([f["Q_pair_max" + sc]["alpha"], f["Q_pair" + sc]["alpha"]])
                order_ok.append(lo <= f["Q_pair_rms" + sc]["alpha"] <= hi)
        unit("R1", "alpha_rms between mean-type and sup-type on both datasets and scales", all(order_ok), 0.75)
        fm, fh = res["magic"]["fits"]["Q_pair_rms_p"], res["higgs"]["fits"]["Q_pair_rms_p"]
        unit("R2", "magic alpha_rms_p above 1/2 at 3 SE", fm["t_vs_half"] >= 3, 0.60)
        unit("R3", "higgs alpha_rms_p above 1/2 at 3 SE", fh["t_vs_half"] >= 3, 0.55)
        unit("R4", "alpha_rms_p within the spread cap (0.78 higgs, 0.87 magic)",
             fh["alpha"] <= 0.5 - SPREAD_SLOPE["higgs"] and fm["alpha"] <= 0.5 - SPREAD_SLOPE["magic"], 0.70)
        unit("R5", "alpha_rms_p >= alpha_rms - 0.10 on both datasets",
             all(res[ds]["fits"]["Q_pair_rms_p"]["alpha"] >= res[ds]["fits"]["Q_pair_rms"]["alpha"] - 0.10 for ds in ("higgs", "magic")), 0.65)
        res["orderings"] = order_ok
    for k, v in units.items():
        print(f"  {k}: {v['prediction']}: {v['outcome']} (prior {v['prior']:.2f})")
    n_hit = sum(1 for v in units.values() if v["outcome"] == "HIT"); n_miss = sum(1 for v in units.values() if v["outcome"] == "MISS")
    print(f"  units: {n_hit} HIT, {n_miss} MISS, {sum(1 for v in units.values() if v['outcome'] is None)} unevaluable")
    res["units"] = units; res["n_hit"] = n_hit; res["n_miss"] = n_miss
    json.dump(res, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
