r"""AP3 (preregister_ap3_descriptives_2026-09-05.md): two analysis-only, post hoc
descriptives from stored artifacts. No model call. No unit.

(a) All-deletion worst-row levels normalized by the same-n median margin,
    from the stored deletion matrices (k = n): per cell, W_q = max_i |D[i, q]
    - base[q]| per query, M = median_q |base[q]|; the cell's value is the
    median over queries of W_q / M (mean also printed), the probability-scale
    twin from DP and basep normalized by median |basep - 1/2|; per arm and n
    the mean and SE over seeds; the negated OLS slope of log(median level)
    on log n over the arm's window, per seed, mean and SE. Descriptive.

(b) Margin-scale spread on pol and wilt from the stored per-support
    probabilities of arm SA (shipped v2.5) and arm RS (the refit anchors):
    m = log(clip(p, eps, 1)) - log(clip(1 - p, eps, 1)) with eps = 1e-12 (the
    deletion runners' margin) and, for the saturation reading, eps = 1e-6;
    then the K10 statistic on m: per-query SD across supports, mean over
    queries, slope of log SD on log n over 64 to 512, the paired
    support-resampled 95 percent interval (B = 10^4, default_rng(0)),
    P(attain), the order floor mapped the same way (V/F). The
    probability-scale slope on the same draws prints beside it.

Usage: PYTHONPATH=.:scripts/exp python scripts/exp/ap3_descriptives.py [--out scripts/exp/ap3_descriptives.json]"""
from __future__ import annotations
import argparse, glob, hashlib, json, os, re
import numpy as np

E = "scripts/exp"
B = 10_000

# (a) inputs: label -> (matrix dir, file prefix or None, model tag for by-model dirs)
MATS = {
    "v2.5 shipped, higgs (platform)":        (f"{E}/rh_v25_exact_higgs_rms_mats", None),
    "v2.5 shipped, magic (platform)":        (f"{E}/rh_v25_exact_magic_rms_mats", None),
    "v2.5 supported, higgs (platform)":      (f"{E}/rh_v25A_exact_higgs_rms_mats", None),
    "v2.5 supported, magic (platform)":      (f"{E}/rh_v25A_exact_magic_rms_mats", None),
    "v3 shipped, higgs (platform)":          (f"{E}/rh_v3_exact_higgs_mats", None),
    "v3 shipped, magic (platform)":          (f"{E}/rh_v3_exact_magic_mats", None),
    "v3 supported, higgs (platform)":        (f"{E}/rh_v3A_exact_higgs_mats", None),
    "v3 supported, magic (platform)":        (f"{E}/rh_v3A_exact_magic_mats", None),
    "TabFM, higgs (platform)":               (f"{E}/rh_tabfm_exact_higgs_mats", None),
    "TabFM, magic (platform)":               (f"{E}/rh_tabfm_exact_magic_rms_mats", None),
    "Mitra, higgs (laptop, 64-256)":         (f"{E}/rh_mitra_exact_higgs_laptop_mats", None),
    "Mitra, magic (platform, 64-256)":       (f"{E}/rh_mitra_exact_magic_rms_mats", None),
    "TabICLv2, higgs (laptop)":              (f"{E}/rms_tabicl_higgs_mats", None),
    "TabICLv2, magic (laptop)":              (f"{E}/rms_tabicl_magic_mats", None),
    "logreg refit, higgs (laptop)":          (f"{E}/rh_refit_kn_higgs_rms_mats", "logreg"),
    "logreg refit, magic (laptop)":          (f"{E}/rh_refit_kn_magic_rms_mats", "logreg"),
    "5-NN refit, higgs (laptop)":            (f"{E}/rh_refit_kn_higgs_rms_mats", "knn"),
    "5-NN refit, magic (laptop)":            (f"{E}/rh_refit_kn_magic_rms_mats", "knn"),
}
# (b) inputs: label -> (probs artifact, dataset)
SPREAD = {
    "v2.5 shipped, pol (arm SA)":  (f"{E}/sa_pol.json", "pol"),
    "v2.5 shipped, wilt (arm SA)": (f"{E}/sa_wilt.json", "wilt"),
    "logreg refit, pol (arm RS)":  (f"{E}/rs_logreg_pol.json", "pol"),
    "logreg refit, wilt (arm RS)": (f"{E}/rs_logreg_wilt.json", "wilt"),
    "sqrt-n-NN refit, pol (arm RS)":  (f"{E}/rs_knnsqrt_pol.json", "pol"),
    "sqrt-n-NN refit, wilt (arm RS)": (f"{E}/rs_knnsqrt_wilt.json", "wilt"),
    "XGBoost refit, pol (arm RS)":  (f"{E}/rs_xgb_pol.json", "pol"),
    "XGBoost refit, wilt (arm RS)": (f"{E}/rs_xgb_wilt.json", "wilt"),
}


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


def slope(ns, v):
    return float(np.polyfit(np.log(ns), np.log(v), 1)[0])


def part_a():
    out = {}
    for label, (d, prefix) in MATS.items():
        if not os.path.isdir(d):
            out[label] = dict(missing=d); continue
        pat = os.path.join(d, f"{prefix + '_' if prefix else ''}n*_s*.npz")
        cells = {}
        for f in sorted(glob.glob(pat)):
            m = re.search(r"n(\d+)_s(\d+)\.npz$", f)
            if not m:
                continue
            n, s = int(m.group(1)), int(m.group(2))
            z = np.load(f)
            D, base = z["D"], z["base"]
            W = np.abs(D - base[None, :]).max(axis=0)            # worst single-row effect per query
            M = float(np.median(np.abs(base)))                   # same-n median margin
            rec = dict(n=n, seed=s, k=int(D.shape[0]), q=int(D.shape[1]),
                       median_norm=float(np.median(W / M)), mean_norm=float(np.mean(W / M)),
                       median_margin=M, median_worst=float(np.median(W)))
            if "DP" in z and "basep" in z:
                DP, basep = z["DP"], z["basep"]
                Wp = np.abs(DP - basep[None, :]).max(axis=0)
                Mp = float(np.median(np.abs(basep - 0.5)))
                rec.update(median_norm_p=float(np.median(Wp / Mp)) if Mp > 0 else float("nan"),
                           median_worst_p=float(np.median(Wp)), median_pmargin=Mp)
            cells[(n, s)] = rec
        ns = sorted({n for n, _ in cells}); seeds = sorted({s for _, s in cells})
        per_n = {}
        for n in ns:
            v = [cells[(n, s)]["median_norm"] for s in seeds if (n, s) in cells]
            vp = [cells[(n, s)].get("median_norm_p", np.nan) for s in seeds if (n, s) in cells]
            per_n[n] = dict(seeds=len(v), median_norm_mean=float(np.mean(v)), median_norm_se=float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None,
                            median_norm_p_mean=float(np.nanmean(vp)) if len(vp) else None,
                            median_margin_mean=float(np.mean([cells[(n, s)]["median_margin"] for s in seeds if (n, s) in cells])))
        sl = []
        for s in seeds:
            sub = [(n, cells[(n, s)]["median_norm"]) for n in ns if (n, s) in cells]
            if len(sub) >= 2:
                sl.append(-slope([x[0] for x in sub], [x[1] for x in sub]))
        out[label] = dict(dir=d, files=len(cells), ns=ns, seeds=seeds, per_n={str(k): v for k, v in per_n.items()},
                          neg_slope_median_norm=dict(mean=float(np.mean(sl)), se=float(np.std(sl, ddof=1) / np.sqrt(len(sl))) if len(sl) > 1 else None, seeds=len(sl)) if sl else None,
                          sha256_first=sha(sorted(glob.glob(pat))[0]) if cells else None)
        print(f"== (a) {label}: ns {ns}, {len(cells)} cells")
        for n in ns:
            p = per_n[n]
            print(f"   n={n:4d} worst-row / median margin: median over queries {p['median_norm_mean']:.3f} (SE {p['median_norm_se'] if p['median_norm_se'] is None else round(p['median_norm_se'], 3)}); prob-scale twin {p['median_norm_p_mean']}")
        if sl:
            print(f"   negated slope of log(median level) on log n: {np.mean(sl):+.3f} (SE {np.std(sl, ddof=1) / np.sqrt(len(sl)):.3f}) over {len(sl)} seeds")
    return out


def margin(p, eps):
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return np.log(p) - np.log(1 - p)


def k10_on(rows, transform, lo=64, hi=512):
    cells = [r for r in rows if lo <= r["n"] <= hi and "probs" in r]
    ns = [r["n"] for r in cells]
    mats = [transform(np.asarray(r["probs"])) for r in cells]
    v = np.array([M.std(axis=0, ddof=1).mean() for M in mats])
    res = dict(ns=ns, levels=[float(x) for x in v])
    if len(cells) < 3:
        res["inconclusive"] = True; return res
    res["slope"] = slope(ns, v)
    Rs = [m.shape[0] for m in mats]; paired = len(set(Rs)) == 1
    rng = np.random.default_rng(0); reps = []
    while len(reps) < B:
        if paired:
            idx = rng.integers(0, Rs[0], Rs[0]); vv = np.array([M[idx].std(axis=0, ddof=1).mean() for M in mats])
        else:
            vv = np.array([M[rng.integers(0, M.shape[0], M.shape[0])].std(axis=0, ddof=1).mean() for M in mats])
        if (vv <= 0).any():
            continue
        reps.append(slope(ns, vv))
    reps = np.array(reps)
    res.update(support_ci95=[float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))],
               p_attain=float((reps <= -0.5).mean()), paired=paired)
    if all("floor_probs" in r for r in cells):
        fl = np.array([transform(np.asarray(r["floor_probs"])).std(axis=0, ddof=1).mean() for r in cells])
        res.update(floor_levels=[float(x) for x in fl], vf=[float(a / max(b, 1e-30)) for a, b in zip(v, fl)])
    lo_ci, hi_ci = res["support_ci95"]
    res["reading"] = ("attains" if res["slope"] <= -0.5 else "short") + ", " + ("resolved" if (lo_ci > -0.5 or hi_ci < -0.5) else "at the bar")
    return res


def part_b():
    out = {}
    for label, (path, dsname) in SPREAD.items():
        if not os.path.exists(path):
            out[label] = dict(missing=path); continue
        rows = json.load(open(path))
        rows = [r for r in rows if isinstance(r, dict) and "probs" in r]
        sat = {}
        for r in rows:
            P = np.asarray(r["probs"]); sat[r["n"]] = float(((P < 1e-6) | (P > 1 - 1e-6)).mean())
        res = dict(path=path, sha256=sha(path), dataset=dsname, reps=[int(np.asarray(r["probs"]).shape[0]) for r in rows],
                   saturation_share_1e6={str(k): v for k, v in sat.items()},
                   prob_scale=k10_on(rows, lambda P: P),
                   margin_eps1e12=k10_on(rows, lambda P: margin(P, 1e-12)),
                   margin_eps1e6=k10_on(rows, lambda P: margin(P, 1e-6)))
        out[label] = res
        print(f"== (b) {label}: ns {res['prob_scale']['ns']} R {res['reps']}; saturation share at 1e-6 per n {sat}")
        for k in ("prob_scale", "margin_eps1e12", "margin_eps1e6"):
            w = res[k]
            if w.get("inconclusive"):
                print(f"   {k:16s} inconclusive"); continue
            print(f"   {k:16s} slope {w['slope']:+.3f}  CI [{w['support_ci95'][0]:+.3f}, {w['support_ci95'][1]:+.3f}]  P(attain) {w['p_attain']:.3f}  -> {w['reading']}"
                  + (f"  V/F {[round(x, 1) for x in w['vf']]}" if "vf" in w else ""))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{E}/ap3_descriptives.json")
    a = ap.parse_args()
    R = dict(registration="registrations/preregister_ap3_descriptives_2026-09-05.md",
             a_worst_row_normalized=part_a(), b_margin_scale_spread=part_b())
    json.dump(R, open(a.out, "w"), indent=1, default=float)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
