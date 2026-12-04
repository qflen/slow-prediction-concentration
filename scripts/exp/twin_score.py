#!/usr/bin/env python3
r"""Scorer for the synthetic-only TabPFN-2.5 classifier twin (registrations/preregister_v25_synthetic_twin_2026-09-10.md,
sections 4 and 5). Every reading pairs a twin cell with the stored fine-tuned cell on the same draws.

Groups and files (twin, stored):
  1 disjoint higgs spread    scripts/exp/v25synth_dh_higgs.json        scripts/exp/dh_v25_higgs.json         (runs/2026-08-22T1837_dh-v25-higgs)
  2 disjoint accuracy        scripts/exp/v25synth_acc_dh.json          scripts/exp/ap_acc_dh_v25.json        (runs/2026-09-05T2317_ap-acc-dh-v25)
  3 shipped-window spread    scripts/exp/v25synth_k10c_{higgs,magic}.json   scripts/exp/k10c_v25_{higgs,magic}.json
  4 main deletion measurements  scripts/exp/v25synth_k8_higgs_B.json, v25synth_k11_magic_B.json   scripts/exp/k8_higgs_tabpfn25_B.json, k11_magic_tabpfn25_B.json

A group counts as finished once its run directory exists (runs/*_<tag>); until then its units print UNEVALUABLE and no number
is read. Statistics: dh_score.score_window (the K10 slope over the unconfounded cells, the support-resampled interval,
P(attain)); the point slope from stored per-cell values where a stored arm holds no probability matrices; the paired slope
difference by joint draw-index resampling; the per-support paired accuracy difference; Table 2's per-seed OLS of log Q_pair
on log n with SE = std(ddof = 1) / sqrt(seeds).

    PYTHONPATH=.:scripts/exp python scripts/exp/twin_score.py [--out scripts/exp/twin_score.json] [--b 10000]"""
from __future__ import annotations
import argparse, collections, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dh_score import score_window, check_disjoint, local_slopes  # noqa: E402

E = "scripts/exp"
REG = "registrations/preregister_v25_synthetic_twin_2026-09-10.md"
G = {
    "dh": dict(twin=f"{E}/v25synth_dh_higgs.json", stored=f"{E}/dh_v25_higgs.json", tag="v25synth-dh-higgs",
               stored_dir="runs/2026-08-22T1837_dh-v25-higgs"),
    "acc": dict(twin=f"{E}/v25synth_acc_dh.json", stored=f"{E}/ap_acc_dh_v25.json", tag="v25synth-acc-dh",
                stored_dir="runs/2026-09-05T2317_ap-acc-dh-v25"),
    "k10c_higgs": dict(twin=f"{E}/v25synth_k10c_higgs.json", stored=f"{E}/k10c_v25_higgs.json", tag="v25synth-k10c-higgs",
                       stored_dir="runs/2026-08-04T1016_k10c-v25-higgs"),
    "k10c_magic": dict(twin=f"{E}/v25synth_k10c_magic.json", stored=f"{E}/k10c_v25_magic.json", tag="v25synth-k10c-magic",
                       stored_dir="runs/2026-08-04T1017_k10c-v25-magic"),
    "k8_higgs": dict(twin=f"{E}/v25synth_k8_higgs_B.json", stored=f"{E}/k8_higgs_tabpfn25_B.json", tag="v25synth-k8-higgs-B",
                     stored_dir="runs/2026-08-04T0650_k8-tabpfn25-B"),
    "k11_magic": dict(twin=f"{E}/v25synth_k11_magic_B.json", stored=f"{E}/k11_magic_tabpfn25_B.json", tag="v25synth-k11-magic-B",
                      stored_dir="runs/2026-08-04T0656_k11-magic-tabpfn25-B"),
}
WINDOWS = {"shipped": (64, 1024), "extension": (1024, 8192), "long": (1024, 16384), "ext32": (1024, 32768)}


def finished(tag):
    return sorted(glob.glob(f"runs/*_{tag}"))


def load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def point_from_sd(rows, lo, hi):
    """The K10 point slope from the stored per-cell sd_mean over the unconfounded cells (ratio >= 3) of the window."""
    cells = [r for r in rows if lo <= r["n"] <= hi and r.get("ratio", float("inf")) >= 3.0]
    if len(cells) < 3:
        return None, len(cells)
    return float(np.polyfit(np.log([r["n"] for r in cells]), np.log([r["sd_mean"] for r in cells]), 1)[0]), len(cells)


def paired_slope_diff(tw, st, lo, hi, B):
    """Twin minus stored slope over the cells unconfounded in both arms, joint draw-index resampling per cell (B draws)."""
    T = {r["n"]: r for r in tw if "probs" in r}
    S = {r["n"]: r for r in st if "probs" in r}
    ns = sorted(n for n in T if n in S and lo <= n <= hi
                and T[n].get("ratio", float("inf")) >= 3 and S[n].get("ratio", float("inf")) >= 3)
    if len(ns) < 3:
        return {"inconclusive": True, "n_cells": len(ns)}
    PT = [np.asarray(T[n]["probs"]) for n in ns]
    PS = [np.asarray(S[n]["probs"]) for n in ns]
    R = [min(a.shape[0], b.shape[0]) for a, b in zip(PT, PS)]
    for n, r in zip(ns, R):
        if [list(map(int, s)) for s in T[n]["support_indices"][:r]] != [list(map(int, s)) for s in S[n]["support_indices"][:r]]:
            raise SystemExit(f"HALT: support indices differ at n={n} between the twin and the stored arm")
    PT = [m[:r] for m, r in zip(PT, R)]
    PS = [m[:r] for m, r in zip(PS, R)]
    lns = np.log(ns)

    def sl(mats, idxs):
        v = np.array([m[i].std(axis=0, ddof=1).mean() for m, i in zip(mats, idxs)])
        if (v <= 0).any():
            return None
        return float(np.polyfit(lns, np.log(v), 1)[0])

    full = [np.arange(r) for r in R]
    point = sl(PT, full) - sl(PS, full)
    rng = np.random.default_rng(0)
    reps, redrawn = [], 0
    while len(reps) < B:
        idxs = [rng.integers(0, r, r) for r in R]
        a, b = sl(PT, idxs), sl(PS, idxs)
        if a is None or b is None:
            redrawn += 1
            continue
        reps.append(a - b)
    reps = np.array(reps)
    return {"ns": ns, "R": R, "diff": point, "ci": [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))],
            "redrawn": redrawn}


def alpha(rows, stat):
    """Table 2's statistic: per seed the OLS slope of log stat on log n; alpha = minus the mean; SE = std(ddof = 1) / sqrt(seeds)."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r["seed"]].append((r["n"], r[stat]))
    sl = []
    for s, v in sorted(by.items()):
        v.sort()
        if len(v) >= 3:
            sl.append(np.polyfit(np.log([a for a, _ in v]), np.log(np.maximum([b for _, b in v], 1e-30)), 1)[0])
    sl = np.array(sl)
    return {"alpha": float(-sl.mean()), "se": float(sl.std(ddof=1) / np.sqrt(len(sl))) if len(sl) > 1 else float("nan"),
            "seeds": int(len(sl)), "per_seed_alpha": [float(-x) for x in sl]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{E}/twin_score.json")
    ap.add_argument("--b", type=int, default=10_000)
    a = ap.parse_args()
    out = {"registration": REG, "groups": {}, "units": []}

    def unit(uid, text, outcome, prior, **vals):
        out["units"].append(dict(id=uid, text=text, outcome=outcome, prior=prior, **vals))
        print(f"  {uid}: {text}: {outcome}" + (f" {vals}" if vals else ""))

    # group 1: the disjoint higgs spread
    g = G["dh"]; tw, st = load(g["twin"]), load(g["stored"]); done = finished(g["tag"])
    rec = {"run_dirs": done, "twin_file": g["twin"]}
    if done and tw:
        tw = [r for r in tw if "probs" in r]; st = [r for r in st if "probs" in r]
        for r in tw:
            P = np.asarray(r["probs"]); got = P.std(axis=0, ddof=1).mean()
            if abs(got - r["sd_mean"]) / max(abs(r["sd_mean"]), 1e-30) > 1e-9:
                raise SystemExit(f"HALT: {g['twin']} n={r['n']} stored sd_mean mismatch")
        rec["disjointness"] = check_disjoint(tw)
        S = {r["n"]: r for r in st}
        for r in tw:
            if r["n"] in S:
                Rr = min(len(r["support_indices"]), len(S[r["n"]]["support_indices"]))
                if [list(map(int, s)) for s in r["support_indices"][:Rr]] != [list(map(int, s)) for s in S[r["n"]]["support_indices"][:Rr]]:
                    raise SystemExit(f"HALT: twin support indices differ from the stored arm's at n={r['n']}")
        rec["support_indices_equal_stored"] = True
        rec["cells"] = [{"n": r["n"], "R": len(r["probs"]), "sd_mean": r["sd_mean"], "floor_mean": r.get("floor_mean"),
                         "ratio": r.get("ratio"), "sec": r.get("sec"),
                         "stored_sd_mean": S[r["n"]]["sd_mean"] if r["n"] in S else None,
                         "level_ratio_twin_over_stored": (r["sd_mean"] / S[r["n"]]["sd_mean"]) if r["n"] in S else None} for r in tw]
        rec["local_slopes"] = local_slopes(tw)
        rec["windows"] = {}
        for w, (lo, hi) in WINDOWS.items():
            if w == "ext32" and not any(r["n"] == 32768 for r in tw):
                continue
            if w == "long" and not any(r["n"] == 16384 for r in tw):
                continue
            rec["windows"][w] = {"twin": score_window(tw, lo, hi, a.b), "stored": score_window(st, lo, hi, a.b),
                                 "paired_diff_twin_minus_stored": paired_slope_diff(tw, st, lo, hi, a.b)}
        L = rec["windows"].get("long")
        if L and not L["twin"].get("inconclusive") and not L["stored"].get("inconclusive"):
            pt, ps = L["twin"]["point"], L["stored"]["point"]
            unit("P1", "twin disjoint higgs slope over 1024-16384 within 0.05 of the fine-tuned reading and its support interval above -1/2",
                 "HIT" if (abs(pt - ps) <= 0.05 and L["twin"]["ci"][0] > -0.5) else "MISS", 0.85,
                 twin_point=pt, twin_ci=L["twin"]["ci"], stored_point=ps, stored_ci=L["stored"]["ci"], distance=abs(pt - ps),
                 twin_status=L["twin"]["status"])
        else:
            unit("P1", "twin disjoint higgs slope over 1024-16384 within 0.05 of the fine-tuned reading and its support interval above -1/2",
                 "UNEVALUABLE (the registered window has fewer than three unconfounded cells)", 0.85)
    else:
        unit("P1", "twin disjoint higgs slope over 1024-16384 within 0.05 of the fine-tuned reading and its support interval above -1/2",
             "UNEVALUABLE (group 1 not finished)", 0.85)
    out["groups"]["dh"] = rec

    # group 2: the disjoint accuracy
    g = G["acc"]; tw, st = load(g["twin"]), load(g["stored"]); done = finished(g["tag"])
    rec = {"run_dirs": done, "twin_file": g["twin"]}
    if done and tw:
        S = {r["n"]: r for r in st}
        rec["cells"] = []
        for r in sorted(tw, key=lambda r: r["n"]):
            n = r["n"]; s = S.get(n)
            c = {"n": n, "R": len(r["per_support"]), "n_query": r["n_query"], "acc_mean": r["acc_mean"], "acc_t95": r["acc_t95"], "acc_sd": r["acc_sd"],
                 "logloss_mean": r.get("logloss_mean"), "brier_mean": r.get("brier_mean"), "sec": r.get("sec")}
            if s:
                if [list(map(int, x)) for x in r["support_indices"]] != [list(map(int, x)) for x in s["support_indices"][:len(r["support_indices"])]]:
                    raise SystemExit(f"HALT: accuracy twin support indices differ from the stored arm's at n={n}")
                d = np.array([p["acc"] for p in r["per_support"]]) - np.array([p["acc"] for p in s["per_support"]][:len(r["per_support"])])
                c.update(stored_acc_mean=s["acc_mean"], stored_acc_t95=s["acc_t95"], paired_diff_mean=float(d.mean()),
                         paired_diff_se=float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else None,
                         paired_t=float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))) if len(d) > 1 and d.std(ddof=1) > 0 else None)
            rec["cells"].append(c)
        c16 = next((c for c in rec["cells"] if c["n"] == 16384), None)
        if c16 and "stored_acc_mean" in c16:
            d = c16["acc_mean"] - c16["stored_acc_mean"]
            unit("P2", "twin accuracy at 16384 within 0.02 of the fine-tuned reading and not above it",
                 "HIT" if (abs(d) <= 0.02 and d <= 0) else "MISS", 0.70,
                 twin_acc=c16["acc_mean"], stored_acc=c16["stored_acc_mean"], difference=d, twin_t95=c16["acc_t95"], stored_t95=c16["stored_acc_t95"])
        else:
            unit("P2", "twin accuracy at 16384 within 0.02 of the fine-tuned reading and not above it", "UNEVALUABLE (no 16384 cell)", 0.70)
    else:
        unit("P2", "twin accuracy at 16384 within 0.02 of the fine-tuned reading and not above it", "UNEVALUABLE (group 2 not finished)", 0.70)
    out["groups"]["acc"] = rec

    # group 3: the shipped-window spread
    for key, uid, ds in (("k10c_higgs", "P3a", "higgs"), ("k10c_magic", "P3b", "magic")):
        g = G[key]; tw, st = load(g["twin"]), load(g["stored"]); done = finished(g["tag"])
        rec = {"run_dirs": done, "twin_file": g["twin"]}
        text = f"twin shipped-window slope (64-1024) on {ds} within 0.05 of the fine-tuned reading"
        if done and tw:
            twp, ntw = point_from_sd(tw, 64, 1024)
            stp, nst = point_from_sd(st, 64, 1024)
            rec.update(twin_point=twp, twin_cells=ntw, stored_point=stp, stored_cells=nst,
                       twin_window=score_window([r for r in tw if "probs" in r], 64, 1024, a.b) if any("probs" in r for r in tw) else None,
                       cells=[{"n": r["n"], "sd_mean": r["sd_mean"], "ratio": r.get("ratio"), "sec": r.get("sec"),
                               "stored_sd_mean": next((s["sd_mean"] for s in st if s["n"] == r["n"]), None)} for r in tw],
                       local_slopes=local_slopes(tw))
            if twp is not None and stp is not None:
                unit(uid, text, "HIT" if abs(twp - stp) <= 0.05 else "MISS", 0.80, twin_point=twp, stored_point=stp, distance=abs(twp - stp),
                     twin_ci=(rec["twin_window"] or {}).get("ci"))
            else:
                unit(uid, text, "UNEVALUABLE (fewer than three unconfounded cells)", 0.80)
        else:
            unit(uid, text, "UNEVALUABLE (group 3 not finished)", 0.80)
        out["groups"][key] = rec

    # group 4: the main deletion measurements (Table 2's alpha(Q_pair), margin scale)
    for key, uid, ds in (("k8_higgs", "P4a", "higgs"), ("k11_magic", "P4b", "magic")):
        g = G[key]; tw, st = load(g["twin"]), load(g["stored"]); done = finished(g["tag"])
        rec = {"run_dirs": done, "twin_file": g["twin"]}
        text = f"twin alpha(Q_pair) on {ds} (64-512, six seeds, position-clean) within 3 pooled SE of the fine-tuned reading"
        if done and tw:
            at, ast = alpha(tw, "Q_pair"), alpha(st, "Q_pair")
            rec.update(twin=at, stored=ast, twin_qmean=alpha(tw, "Q_mean"), stored_qmean=alpha(st, "Q_mean"),
                       cells=[{"n": r["n"], "seed": r["seed"], "Q_pair": r["Q_pair"], "Q_mean": r["Q_mean"], "wall_s": r.get("wall_s")} for r in tw])
            pooled = float(np.sqrt(at["se"] ** 2 + ast["se"] ** 2))
            d = at["alpha"] - ast["alpha"]
            rec.update(pooled_se=pooled, difference=d, distance_in_pooled_se=(abs(d) / pooled) if pooled > 0 else None)
            unit(uid, text, "HIT" if abs(d) <= 3 * pooled else "MISS", 0.85, twin_alpha=at["alpha"], twin_se=at["se"],
                 stored_alpha=ast["alpha"], stored_se=ast["se"], pooled_se=pooled, distance_in_pooled_se=rec["distance_in_pooled_se"])
        else:
            unit(uid, text, "UNEVALUABLE (group 4 not run)", 0.85)
        out["groups"][key] = rec

    n_hit = sum(1 for u in out["units"] if u["outcome"] == "HIT")
    n_miss = sum(1 for u in out["units"] if u["outcome"] == "MISS")
    n_un = len(out["units"]) - n_hit - n_miss
    out.update(n_hit=n_hit, n_miss=n_miss, n_unevaluable=n_un)
    print(f"  units: {n_hit} HIT, {n_miss} MISS, {n_un} unevaluable")
    json.dump(out, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
