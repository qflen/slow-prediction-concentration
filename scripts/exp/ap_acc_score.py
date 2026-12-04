#!/usr/bin/env python3
r"""Scorer for the accuracy arms (AP2, preregister_ap2_disjoint_accuracy_2026-09-05.md)
and AP1's Mitra accuracy pairs and completeness unit (preregister_ap1_vendor_default_2026-09-05.md).
Scoring conventions:

- an arm counts as finished once its run directory (the manifest) exists; until then its units print
  UNEVALUABLE and no number is read (the finished-arm guard of rh_inf_score.py);
- per cell: the mean accuracy over the R supports with its 95 percent t-interval (R - 1 df), the SD;
- paired: per support (the same draw index across arms, the same supports by construction) the
  difference checkpoint minus default-penalty logistic regression; mean, SE, t over the R supports;
- the Mitra pairs (AP1 V7, V8): per (n, seed) accuracy difference vendor stack minus deterministic
  harness; mean and SE over the six seeds per n and over the thirty cells; the harness arm's per-cell
  distance from the macOS system's R1 cells (runs/2026-08-04T1141_r1-accuracy-all).

Usage: PYTHONPATH=. python scripts/exp/ap_acc_score.py [--out scripts/exp/ap_acc_score.json]"""
from __future__ import annotations
import argparse, glob, json, os, sys
import numpy as np
from scipy import stats

E = "scripts/exp"
ACC = {  # tag -> path (AP2)
    "ap-acc-dh-v25": f"{E}/ap_acc_dh_v25.json", "ap-acc-dh-v3": f"{E}/ap_acc_dh_v3.json",
    "ap-acc-dh-tabicl": f"{E}/ap_acc_dh_tabicl.json", "ap-acc-dh-tabfm": f"{E}/ap_acc_dh_tabfm.json",
    "ap-acc-dh-mitra": f"{E}/ap_acc_dh_mitra.json",
    "ap-acc-dh-logreg": f"{E}/ap_acc_dh_logreg.json", "ap-acc-dh-logreg-c1e6": f"{E}/ap_acc_dh_logreg-c1e6.json",
    "ap-acc-dh-knnsqrt": f"{E}/ap_acc_dh_knnsqrt.json", "ap-acc-dh-xgb": f"{E}/ap_acc_dh_xgb.json",
}
CHECKPOINTS = ["ap-acc-dh-v25", "ap-acc-dh-v3", "ap-acc-dh-tabicl", "ap-acc-dh-tabfm"]
ANCHOR = "ap-acc-dh-logreg"
MITRA_ACC = {  # AP1 V7, V8
    "higgs": (f"{E}/ap_mitra_acc_higgs_det.json", f"{E}/ap_mitra_acc_higgs_vs.json", "ap-mitra-acc-higgs-det", "ap-mitra-acc-higgs-vs"),
    "magic": (f"{E}/ap_mitra_acc_magic_det.json", f"{E}/ap_mitra_acc_magic_vs.json", "ap-mitra-acc-magic-det", "ap-mitra-acc-magic-vs"),
}
R1_REF = "runs/2026-08-04T1141_r1-accuracy-all/metrics.json"
AP1_SPREAD_TAGS = ["ap-tabicl-vd-higgs-var", "ap-tabicl-vd-magic-var", "ap-tabfm-vd-higgs-var", "ap-tabfm-vd-magic-var",
                   "ap-tabicl-vd-dh-higgs", "ap-tabfm-vd-dh-higgs", "ap-mitra-vs-higgs-var"]
HALTS = []


def halt(m):
    HALTS.append(m); print(f"  HALT: {m}")


def finished(tag):
    return bool(glob.glob(f"runs/*_{tag}"))


def load_acc(tag):
    p = ACC[tag]
    if not os.path.exists(p):
        return None
    if not finished(tag):
        print(f"  {tag}: no run directory yet (arm not finished); withheld"); return None
    rows = json.load(open(p))
    return {r["n"]: r for r in rows}


def tint(x):
    x = np.asarray(x, float)
    m = x.mean(); se = x.std(ddof=1) / np.sqrt(x.size); q = stats.t.ppf(0.975, x.size - 1)
    return float(m), float(se), [float(m - q * se), float(m + q * se)]


def paired(a, b, n):
    """per-support difference a - b at n (same draws); returns mean, se, t, count"""
    pa = {x["draw"]: x["acc"] for x in a[n]["per_support"]}; pb = {x["draw"]: x["acc"] for x in b[n]["per_support"]}
    d = np.array([pa[k] - pb[k] for k in sorted(set(pa) & set(pb))])
    if d.size < 2:
        return None
    return dict(mean=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(d.size)), t=float(d.mean() / max(d.std(ddof=1) / np.sqrt(d.size), 1e-30)), n_pairs=int(d.size))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{E}/ap_acc_score.json")
    a = ap.parse_args()
    R = {"arms": {}, "units": []}
    data = {}
    print("== AP2 accuracy arms ==")
    for tag in ACC:
        d = load_acc(tag)
        if d is None:
            continue
        data[tag] = d
        R["arms"][tag] = {}
        for n in sorted(d):
            r = d[n]
            accs = [x["acc"] for x in r["per_support"]]
            m, se, ci = tint(accs)
            R["arms"][tag][str(n)] = dict(acc_mean=m, acc_se=se, acc_t95=ci, acc_sd=float(np.std(accs, ddof=1)),
                                          logloss_mean=r["logloss_mean"], logloss_t95=r["logloss_t95"], brier_mean=r["brier_mean"], reps=r["reps"], n_query=r["n_query"])
            print(f"  {tag:22s} n={n:6d} acc {m:.4f} [{ci[0]:.4f}, {ci[1]:.4f}] sd {np.std(accs, ddof=1):.4f}  logloss {r['logloss_mean']:.4f}  R={r['reps']} q={r['n_query']}")
    gaps = {}
    if ANCHOR in data:
        print("\n== paired gaps (checkpoint minus default-penalty logistic regression, same supports) ==")
        for tag in CHECKPOINTS + ["ap-acc-dh-mitra", "ap-acc-dh-logreg-c1e6", "ap-acc-dh-knnsqrt", "ap-acc-dh-xgb"]:
            if tag not in data:
                continue
            gaps[tag] = {}
            for n in sorted(set(data[tag]) & set(data[ANCHOR])):
                g = paired(data[tag], data[ANCHOR], n)
                if g:
                    gaps[tag][str(n)] = g
                    print(f"  {tag:22s} n={n:6d} gap {g['mean']:+.4f} (SE {g['se']:.4f}, t {g['t']:+.2f}, {g['n_pairs']} pairs)")
    R["gaps"] = gaps

    def unit(uid, text, outcome, measured):
        R["units"].append(dict(id=uid, text=text, outcome=outcome, measured=measured))
        print(f"  {uid}: {text} -> {outcome}  (measured {measured})")

    print("\n== AP2 units ==")
    def gap_unit(uid, tag, n, text, mult=2.0):
        g = gaps.get(tag, {}).get(str(n))
        unit(uid, text, "UNEVALUABLE" if not g else ("HIT" if (g["mean"] > 0 and g["t"] >= mult) else "MISS"), g)
    gap_unit("A1", "ap-acc-dh-v25", 16384, "v2.5 mean accuracy at 16,384 above default-penalty logreg on the same eight supports, paired > 0 at >= 2 SE")
    gap_unit("A2a", "ap-acc-dh-v3", 16384, "the same for v3 at 16,384")
    gap_unit("A2b", "ap-acc-dh-tabicl", 16384, "the same for TabICLv2 at 16,384")
    gap_unit("A2c", "ap-acc-dh-tabfm", 16384, "the same for TabFM at 16,384")
    # A3: every checkpoint's mean accuracy higher at 16,384 than at 1024
    m3 = {}
    for tag in CHECKPOINTS:
        if tag in data and 1024 in data[tag] and 16384 in data[tag]:
            m3[tag] = [data[tag][1024]["acc_mean"], data[tag][16384]["acc_mean"]]
    unit("A3", "every checkpoint's mean accuracy is higher at 16,384 than at 1024",
         "UNEVALUABLE" if len(m3) < len(CHECKPOINTS) else ("HIT" if all(v[1] > v[0] for v in m3.values()) else "MISS"), m3)
    g1, g2 = gaps.get("ap-acc-dh-v25", {}).get("1024"), gaps.get("ap-acc-dh-v25", {}).get("16384")
    unit("A4", "v2.5's paired gap at 16,384 at least as large as at 1024",
         "UNEVALUABLE" if not (g1 and g2) else ("HIT" if g2["mean"] >= g1["mean"] else "MISS"),
         None if not (g1 and g2) else dict(gap_1024=g1["mean"], gap_16384=g2["mean"], se_diff=float(np.hypot(g1["se"], g2["se"]))))
    m5 = {}
    if ANCHOR in data and 16384 in data[ANCHOR]:
        sd_a = np.std([x["acc"] for x in data[ANCHOR][16384]["per_support"]], ddof=1)
        for tag in CHECKPOINTS:
            if tag in data and 16384 in data[tag]:
                m5[tag] = [float(np.std([x["acc"] for x in data[tag][16384]["per_support"]], ddof=1)), float(sd_a)]
    unit("A5", "the across-support SD of accuracy at 16,384 is larger for every checkpoint than for logreg",
         "UNEVALUABLE" if len(m5) < len(CHECKPOINTS) else ("HIT" if all(v[0] > v[1] for v in m5.values()) else "MISS"), m5)
    gap_unit("A6", "ap-acc-dh-mitra", 8192, "Mitra mean accuracy at 8192 above logreg at 8192, paired > 0 at >= 2 SE")
    m7 = None
    if "ap-acc-dh-logreg-c1e6" in data and ANCHOR in data and 16384 in data["ap-acc-dh-logreg-c1e6"] and 16384 in data[ANCHOR]:
        m7 = dict(c1e6=data["ap-acc-dh-logreg-c1e6"][16384]["acc_mean"], c1=data[ANCHOR][16384]["acc_mean"])
        m7["diff"] = m7["c1e6"] - m7["c1"]
    unit("A7", "logreg at C = 1e6 and C = 1 differ in mean accuracy at 16,384 by less than 0.005",
         "UNEVALUABLE" if m7 is None else ("HIT" if abs(m7["diff"]) < 0.005 else "MISS"), m7)
    reg = {"ap-acc-dh-v25": [1024, 2048, 4096, 8192, 16384, 32768], "ap-acc-dh-v3": [1024, 2048, 4096, 8192, 16384, 32768],
           "ap-acc-dh-tabicl": [1024, 2048, 4096, 8192, 16384, 32768], "ap-acc-dh-tabfm": [1024, 2048, 4096, 8192, 16384, 32768],
           "ap-acc-dh-mitra": [1024, 2048, 4096, 8192], "ap-acc-dh-logreg": [1024, 2048, 4096, 8192, 16384, 32768],
           "ap-acc-dh-logreg-c1e6": [1024, 2048, 4096, 8192, 16384, 32768]}
    comp = {}
    for tag, ns in reg.items():
        d = data.get(tag)
        comp[tag] = None if d is None else dict(cells=sorted(d), complete=all(n in d and d[n]["reps"] == 8 and d[n]["n_query"] == 2000 and len(d[n]["per_support"]) == 8 for n in ns))
    unit("A8", "every AP2 arm complete: the registered cells with eight supports, 2000 queries, same-draws check passed (halts are in the runner)",
         "UNEVALUABLE" if any(v is None for v in comp.values()) else ("HIT" if all(v["complete"] for v in comp.values()) else "MISS"), comp)

    # addendum 1: the gain from 1024 to the window's top against 2 binomial SE, and gap bands
    print("\n== AP2 addendum units ==")
    BSE = 2 * float(np.sqrt(0.7 * 0.3 / 2000))   # 2 binomial SE at 2000 queries, 0.0205
    gains = {}
    for tag, top in (("ap-acc-dh-v25", 32768), ("ap-acc-dh-v3", 32768), ("ap-acc-dh-tabicl", 32768), ("ap-acc-dh-tabfm", 32768), ("ap-acc-dh-mitra", 8192)):
        d = data.get(tag)
        if d and 1024 in d and top in d:
            gains[tag] = dict(gain=d[top]["acc_mean"] - d[1024]["acc_mean"], top=top, bar=BSE)
    unit("A9", "addendum 1: every checkpoint's mean accuracy at the top of its window exceeds its 1024 value by more than 2 binomial SE (0.0205 at 2000 queries)",
         "UNEVALUABLE" if len(gains) < 5 else ("HIT" if all(v["gain"] > BSE for v in gains.values()) else "MISS"), gains)
    for uid, tag, lo_b, hi_b in (("A10", "ap-acc-dh-v25", 0.03, 0.12), ("A11a", "ap-acc-dh-v3", 0.02, 0.12), ("A11b", "ap-acc-dh-tabicl", 0.02, 0.12), ("A11c", "ap-acc-dh-tabfm", 0.02, 0.12)):
        g = gaps.get(tag, {}).get("16384")
        unit(uid, f"addendum 1: paired gap {tag} minus logreg at 16,384 inside [{lo_b}, {hi_b}]", "UNEVALUABLE" if not g else ("HIT" if lo_b <= g["mean"] <= hi_b else "MISS"), g)
    g = gaps.get("ap-acc-dh-mitra", {}).get("8192")
    unit("A12", "addendum 1: paired gap Mitra minus logreg at 8192 inside [0.02, 0.10]", "UNEVALUABLE" if not g else ("HIT" if 0.02 <= g["mean"] <= 0.10 else "MISS"), g)

    print("\n== AP1 Mitra accuracy pairs (V7, V8) ==")
    r1 = {}
    if os.path.exists(R1_REF):
        for r in json.load(open(R1_REF)):
            if r.get("model") == "mitra":
                r1[(r["dataset"], r["n"], r["seed"])] = r["acc"]
    for ds, (pdet, pvs, tdet, tvs) in MITRA_ACC.items():
        uid = "V7" if ds == "higgs" else "V8"
        if not (os.path.exists(pdet) and os.path.exists(pvs) and finished(tdet) and finished(tvs)):
            print(f"  {ds}: arms not finished or missing; V units withheld")
            for k, txt in (("a", "mean paired accuracy difference (vendor stack minus harness) over the 30 cells within [-0.02, +0.02]"),
                           ("b", "at no n does the paired mean difference over six seeds exceed 3 SE in magnitude"),
                           ("c", "the harness arm reproduces the laptop's R1 cells to within 0.005 accuracy on every cell")):
                unit(f"{uid}{k}", f"Mitra {ds}: {txt}", "UNEVALUABLE", None)
            continue
        det = {(r["n"], r["seed"]): r["acc"] for r in json.load(open(pdet))}
        vs = {(r["n"], r["seed"]): r["acc"] for r in json.load(open(pvs))}
        keys = sorted(set(det) & set(vs))
        d = np.array([vs[k] - det[k] for k in keys])
        per_n = {}
        for n in sorted({k[0] for k in keys}):
            dn = np.array([vs[k] - det[k] for k in keys if k[0] == n])
            per_n[str(n)] = dict(mean=float(dn.mean()), se=float(dn.std(ddof=1) / np.sqrt(dn.size)) if dn.size > 1 else None, seeds=int(dn.size))
        overall = dict(mean=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(d.size)), cells=int(d.size))
        R["arms"][f"mitra-acc-{ds}"] = dict(per_n=per_n, overall=overall,
                                            det_mean_by_n={str(n): float(np.mean([det[k] for k in keys if k[0] == n])) for n in sorted({k[0] for k in keys})},
                                            vs_mean_by_n={str(n): float(np.mean([vs[k] for k in keys if k[0] == n])) for n in sorted({k[0] for k in keys})})
        print(f"  {ds}: vendor minus harness over {d.size} cells: {overall['mean']:+.4f} (SE {overall['se']:.4f}); per n " + ", ".join(f"{n} {v['mean']:+.4f}" for n, v in per_n.items()))
        unit(f"{uid}a", f"Mitra {ds}: mean paired accuracy difference (vendor stack minus harness) over the 30 cells within [-0.02, +0.02]",
             "HIT" if abs(overall["mean"]) <= 0.02 else "MISS", overall)
        big = {n: v for n, v in per_n.items() if v["se"] and abs(v["mean"]) > 3 * v["se"]}
        unit(f"{uid}b", f"Mitra {ds}: at no n does the paired mean difference over six seeds exceed 3 SE in magnitude", "HIT" if not big else "MISS", per_n)
        dist = {f"{k[0]}_{k[1]}": abs(det[k] - r1[(ds, k[0], k[1])]) for k in keys if (ds, k[0], k[1]) in r1}
        unit(f"{uid}c", f"Mitra {ds}: the harness arm reproduces the laptop's R1 cells to within 0.005 accuracy on every cell",
             "UNEVALUABLE" if not dist else ("HIT" if max(dist.values()) <= 0.005 else "MISS"), dict(max=max(dist.values()) if dist else None, cells=len(dist)))
        # addendum 1: the package default with fine-tuning ON (a training step), paired against the harness
        pft, tft = f"{E}/ap_mitra_acc_{ds}_ft.json", f"ap-mitra-acc-{ds}-ft"
        if os.path.exists(pft) and finished(tft):
            ft_rows = json.load(open(pft))
            # the registered capped-arm rule (AP1 addendum 1, section 3): a capped arm is scored on its
            # COMPLETE cells (six seeds per n); the higgs fine-tuning arm hit its 7200 s cap with 2 of 6
            # seeds at n = 1024, so that cell drops and the window is stated
            per_n_count = {}
            for r in ft_rows:
                per_n_count[r["n"]] = per_n_count.get(r["n"], 0) + 1
            complete_ns = sorted(n for n, c in per_n_count.items() if c == 6)
            dropped = {str(n): c for n, c in per_n_count.items() if c != 6}
            ft = {(r["n"], r["seed"]): r["acc"] for r in ft_rows if r["n"] in complete_ns}
            kf = sorted(set(det) & set(ft)); dft = np.array([ft[k] - det[k] for k in kf])
            m_ft = dict(mean=float(dft.mean()), se=float(dft.std(ddof=1) / np.sqrt(dft.size)), cells=int(dft.size), window=[complete_ns[0], complete_ns[-1]] if complete_ns else None,
                        dropped_incomplete_cells=dropped,
                        per_n={str(n): float(np.mean([ft[k] - det[k] for k in kf if k[0] == n])) for n in sorted({k[0] for k in kf})},
                        ft_mean_by_n={str(n): float(np.mean([ft[k] for k in kf if k[0] == n])) for n in sorted({k[0] for k in kf})})
            R["arms"][f"mitra-acc-{ds}"]["fine_tune_minus_harness"] = m_ft
            unit(f"{uid}d", f"Mitra {ds}: addendum 1: mean paired accuracy difference (fine-tuning on, the package default, minus harness) over the complete cells inside [-0.01, +0.05] (fractions; a capped arm scores on its complete cells)",
                 "HIT" if -0.01 <= m_ft["mean"] <= 0.05 else "MISS", m_ft)
        else:
            unit(f"{uid}d", f"Mitra {ds}: addendum 1: mean paired accuracy difference (fine-tuning on minus harness) inside [-0.01, +0.05]", "UNEVALUABLE", None)

    print("\n== AP1 V11 (every spread arm complete and gated) ==")
    sp = json.load(open(f"{E}/rh_spread_score.json")) if os.path.exists(f"{E}/rh_spread_score.json") else {}
    st = {t: dict(scored=t in sp, finished=finished(t)) for t in AP1_SPREAD_TAGS}
    unit("V11", "every AP1 spread arm finished and scored without a halt (rh_spread_score.py), plus V7/V8 finished",
         "UNEVALUABLE" if not all(v["finished"] for v in st.values()) else ("HIT" if all(v["scored"] for v in st.values()) and all(finished(t) for _, _, t1, t2 in [(0, 0, MITRA_ACC[d][2], MITRA_ACC[d][3]) for d in MITRA_ACC] for t in (t1, t2)) else "MISS"), st)
    json.dump(R, open(a.out, "w"), indent=1, default=float)
    print(f"\nwrote {a.out}")
    if HALTS:
        print(f"{len(HALTS)} halt(s)"); sys.exit(2)


if __name__ == "__main__":
    main()
