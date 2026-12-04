r"""Scorer for the TabFM support-draw spread arms.

Registered statistics (preregister_c6_tabfm_spread_2026-08-18.md),
verbatim: per arm, (a) consistency gate: sd_mean recomputed from the
stored matrix matches the runner's to 1e-9 relative per cell (halt);
(b) slope: OLS of log sd_mean on log n over the UNCONFOUNDED (V >= 3F)
cells of 64-1024; (c) query CI: 10^4 query-index bootstrap replicates
(default_rng(0)), percentile 95%; (d) support CI: paired draw-index
resampling exactly as spread_support_ci.py (B = 10^4, default_rng(0),
degenerate-redraw rule) and P(attain); (e) descriptives: absolute levels
at n = 64 / 1024, per-n floor ratios, two-window slopes. Units T1-T5
scored against the registered thresholds; the magic tier scores only if
run.
"""
from __future__ import annotations
import argparse, json, os
import numpy as np

ARMS = {"higgs": "scripts/exp/tfs_tabfm_higgs.json",
        "magic": "scripts/exp/tfs_tabfm_magic.json"}
B = 10_000


def slope_from_v(ns, v):
    return float(np.polyfit(np.log(ns), np.log(v), 1)[0])


def score_arm(ds, path):
    if not os.path.exists(path):
        return None
    rows = json.load(open(path))
    for r in rows:
        P = np.asarray(r["probs"])
        rel = abs(P.std(axis=0, ddof=1).mean() - r["sd_mean"]) / max(abs(r["sd_mean"]), 1e-30)
        if rel > 1e-9:
            raise SystemExit(f"HALT {ds}: stored sd_mean mismatch at n={r['n']} rel {rel:.2e}")
    unconf = [r for r in rows if r["ratio"] >= 3.0]
    out = dict(dataset=ds, cells=[r["n"] for r in rows], reps=rows[0]["reps"],
               ratios={str(r["n"]): r["ratio"] for r in rows},
               unconfounded=[r["n"] for r in unconf],
               level_64=next((r["sd_mean"] for r in rows if r["n"] == 64), None),
               level_1024=next((r["sd_mean"] for r in rows if r["n"] == 1024), None))
    if len(unconf) < 3:
        out["inconclusive"] = True
        return out
    ns = [r["n"] for r in unconf]
    v = [r["sd_mean"] for r in unconf]
    out["slope"] = slope_from_v(ns, v)
    # query bootstrap
    Sq = np.array([r["sd_per_query"] for r in unconf])  # cells x Q
    Q = Sq.shape[1]
    rng = np.random.default_rng(0)
    qs = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, Q, Q)
        qs[b] = slope_from_v(ns, Sq[:, idx].mean(axis=1))
    out["query_ci95"] = [float(np.percentile(qs, 2.5)), float(np.percentile(qs, 97.5))]
    # support resampling (spread_support_ci.py convention)
    mats = [np.asarray(r["probs"]) for r in unconf]
    R = rows[0]["reps"]
    rng = np.random.default_rng(0)
    ss, redrawn = [], 0
    while len(ss) < B:
        idx = rng.integers(0, R, R)
        vv = [M[idx].std(axis=0, ddof=1).mean() for M in mats]
        if any(x <= 0 for x in vv):
            redrawn += 1
            continue
        ss.append(slope_from_v(ns, vv))
    ss = np.array(ss)
    out["support_ci95"] = [float(np.percentile(ss, 2.5)), float(np.percentile(ss, 97.5))]
    out["p_attain"] = float((ss <= -0.5).mean())
    out["support_redrawn"] = redrawn
    # two-window descriptives
    sub = [r for r in unconf if r["n"] <= 512]
    if len(sub) >= 3:
        out["slope_64_512"] = slope_from_v([r["n"] for r in sub], [r["sd_mean"] for r in sub])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="scripts/exp/tfs_score.json")
    a = ap.parse_args()
    res = {ds: score_arm(ds, p) for ds, p in ARMS.items()}
    units = {}
    h = res["higgs"]
    if h is not None and not h.get("inconclusive"):
        units["T1"] = dict(pred="tabfm-higgs slope > -0.5", value=h["slope"],
                           outcome="HIT" if h["slope"] > -0.5 else "MISS")
        units["T2"] = dict(pred="tabfm-higgs support CI entirely above -0.5",
                           value=h["support_ci95"],
                           outcome="HIT" if h["support_ci95"][0] > -0.5 else "MISS")
    if h is not None:
        units["T3"] = dict(pred="every higgs cell unconfounded (V >= 3F)",
                           value=h["ratios"],
                           outcome="HIT" if len(h["unconfounded"]) == len(h["cells"]) else "MISS")
    m = res["magic"]
    if m is not None and not m.get("inconclusive"):
        units["T4"] = dict(pred="tabfm-magic slope > -0.5 (tier)", value=m["slope"],
                           outcome="HIT" if m["slope"] > -0.5 else "MISS")
        units["T5"] = dict(pred="tabfm-magic support CI above -0.5 (tier)",
                           value=m["support_ci95"],
                           outcome="HIT" if m["support_ci95"][0] > -0.5 else "MISS")
    for ds, r in res.items():
        if r is None:
            print(f"[{ds}] NOT RUN"); continue
        print(f"[{ds}] cells {r['cells']} R={r['reps']} unconfounded {r['unconfounded']} "
              f"ratios {[round(x, 1) for x in r['ratios'].values()]}")
        if not r.get("inconclusive"):
            print(f"   slope {r['slope']:+.4f} query CI [{r['query_ci95'][0]:+.3f}, {r['query_ci95'][1]:+.3f}] "
                  f"support CI [{r['support_ci95'][0]:+.3f}, {r['support_ci95'][1]:+.3f}] "
                  f"P(attain) {r['p_attain']:.3f}; levels {r['level_64']:.4f} -> {r['level_1024']:.4f}; "
                  f"64-512 slope {r.get('slope_64_512', float('nan')):+.3f}")
    for k, u in units.items():
        print(f"[unit] {k}: {u['pred']} -> {u['outcome']} ({u['value']})")
    json.dump(dict(arms=res, units=units), open(a.out, "w"), indent=1)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
