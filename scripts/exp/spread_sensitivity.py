r"""Post-hoc descriptive sensitivities of the support-draw spread arms
(not a registered arm; nothing here
changes a registered classification word).

For every spread arm that stores per-support probabilities:
  1. slope of the registered statistic (query mean of per-query SDs) vs the
     slope of the query mean of per-query VARIANCES (halved, so it is on the
     SD scale) over the same cells;
  2. absolute levels sd_mean at the first and last cell of the shipped window;
  3. a JOINT query x support resampling interval for the shipped-window slope
     (draw R support indices with replacement and Q query indices with
     replacement per replicate; 10^4 replicates, rng 0), beside the
     registered support-only interval;
  4. last-octave local slopes for the extension arms.
"""
from __future__ import annotations
import json, os
import numpy as np

B = 10_000
ARMS = {  # label: (file, shipped-window cells)
    "Mitra trained higgs": ("scripts/exp/ask4_mitra_higgs_var.json", (64, 1024)),
    "Mitra shuffled higgs": ("scripts/exp/sc1_mitra_shuf_var.json", (64, 1024)),
    "Mitra trained magic": ("scripts/exp/ask3_mitra_magic_var.json", (64, 1024)),
    "TabICLv2 trained higgs": ("scripts/exp/ask4_tabicl_higgs_var.json", (64, 1024)),
    "TabICLv2 trunk-shuffled higgs": ("scripts/exp/sc1_tabicl_shuf_var.json", (64, 1024)),
    "TabICLv2 full-shuffled higgs": ("scripts/exp/ask4_g8full_higgs_var.json", (64, 1024)),
    "TabICLv2 trained magic": ("scripts/exp/c7_tabicl_magic_var.json", (64, 1024)),
    "TabPFN v2.5 higgs": ("scripts/exp/ask4_v25_higgs_var.json", (64, 1024)),
    "TabPFN v2.5 magic": ("scripts/exp/ask4_v25_magic_var.json", (64, 1024)),
    "TabPFN v3 higgs": ("scripts/exp/ask4_v3_higgs_var.json", (64, 1024)),
    "TabPFN v1 higgs": ("scripts/exp/ask1_v1_var_higgs.json", (64, 1024)),
    "TabPFN v1 magic": ("scripts/exp/ask1_v1_var_magic.json", (64, 1024)),
    "TabFM trained higgs": ("scripts/exp/tfs_tabfm_higgs.json", (64, 1024)),
    "TabFM trained magic": ("scripts/exp/tfs_tabfm_magic.json", (64, 1024)),
    "mix a=0.125 higgs": ("scripts/exp/wit1_a125_var.json", (64, 1024)),
    "mix a=0.25 higgs": ("scripts/exp/wit1_a250_var.json", (64, 1024)),
    "mix a=0.5 higgs": ("scripts/exp/wit1_a500_var.json", (64, 1024)),
    "mix a=0.75 higgs": ("scripts/exp/wit1_a750_var.json", (64, 1024)),
}
EXT = {
    "TabPFN v2.5 higgs ext": "scripts/exp/ext1_v25_higgs.json",
    "TabPFN v2.5 magic ext": "scripts/exp/ext1_v25_magic.json",
    "TabPFN v1 higgs ext": "scripts/exp/amd1_v1_var_higgs.json",
    "TabPFN v1 magic ext": "scripts/exp/amd1_v1_var_magic.json",
    "TabICLv2 higgs ext": "scripts/exp/ext1_tabicl_higgs.json",
    "Mitra higgs ext": "scripts/exp/ext1_mitra_higgs.json",
}


def slope(ns, v):
    return float(np.polyfit(np.log(ns), np.log(v), 1)[0])


def main():
    out = {}
    for label, (f, (lo, hi)) in ARMS.items():
        if not os.path.exists(f):
            continue
        rows = [r for r in json.load(open(f)) if lo <= r["n"] <= hi and r.get("ratio", 1e9) >= 3.0]
        ns = [r["n"] for r in rows]
        mats = [np.asarray(r["probs"]) for r in rows]          # (R, Q)
        sd_mean = [M.std(axis=0, ddof=1).mean() for M in mats]
        rms = [np.sqrt((M.var(axis=0, ddof=1)).mean()) for M in mats]  # sqrt of query-mean variance
        s_reg, s_var = slope(ns, sd_mean), slope(ns, rms)
        R, Q = mats[0].shape
        rng = np.random.default_rng(0); joint = []
        while len(joint) < B:
            ri = rng.integers(0, R, R); qi = rng.integers(0, Q, Q)
            v = [M[ri][:, qi].std(axis=0, ddof=1).mean() for M in mats]
            if any(x <= 0 for x in v):
                continue
            joint.append(slope(ns, v))
        joint = np.array(joint)
        rng = np.random.default_rng(0); sup = []
        while len(sup) < B:
            ri = rng.integers(0, R, R)
            v = [M[ri].std(axis=0, ddof=1).mean() for M in mats]
            if any(x <= 0 for x in v):
                continue
            sup.append(slope(ns, v))
        sup = np.array(sup)
        out[label] = dict(cells=ns, R=R, Q=Q, slope_sdmean=s_reg, slope_rms=s_var,
                          level_first=sd_mean[0], level_last=sd_mean[-1],
                          joint_ci95=[float(np.percentile(joint, 2.5)), float(np.percentile(joint, 97.5))],
                          joint_p_attain=float((joint <= -0.5).mean()),
                          support_ci95=[float(np.percentile(sup, 2.5)), float(np.percentile(sup, 97.5))])
        e = out[label]
        print(f"{label:32s} sd_mean slope {s_reg:+.3f} rms slope {s_var:+.3f} | levels {sd_mean[0]:.4f} -> {sd_mean[-1]:.4f} "
              f"| support CI [{e['support_ci95'][0]:+.3f}, {e['support_ci95'][1]:+.3f}] joint CI [{e['joint_ci95'][0]:+.3f}, {e['joint_ci95'][1]:+.3f}] P_joint(attain) {e['joint_p_attain']:.2f}")
    loc = {}
    for label, f in EXT.items():
        if not os.path.exists(f):
            continue
        rows = sorted(json.load(open(f)), key=lambda r: r["n"])
        ns = [r["n"] for r in rows]; v = [r["sd_mean"] for r in rows]
        ls = {f"{ns[i]}->{ns[i+1]}": float(np.log(v[i+1] / v[i]) / np.log(ns[i+1] / ns[i])) for i in range(len(ns) - 1)}
        loc[label] = ls
        print(f"{label:24s} local slopes " + ", ".join(f"{k} {x:+.3f}" for k, x in ls.items()))
    out["_local_slopes"] = loc
    json.dump(out, open("scripts/exp/spread_sensitivity.json", "w"), indent=1)


if __name__ == "__main__":
    main()
