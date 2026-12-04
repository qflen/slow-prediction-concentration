r"""Scorer for the witness path (Mitra weight-space interpolation).

Registered statistics (preregister_c5_witness_2026-08-11.md), verbatim:
per point a, READS CONTEXT iff R(a, 512) >= 0.5 * R(trained, 512) from
the same run; ATTAINS iff the OLS slope of log sd_mean on log n over
the point's unconfounded (V >= 3F) cells is <= -0.5 (support-resampled
CI, B = 10_000, rng(0), printed beside); trained-twin reproduction
check vs runs/2026-08-03T1212 at <= 1e-6 relative (halt); endpoints
a = 0 (ask4_mitra_higgs_var + the 2026-08-03 control-validity run) and
a = 1 (k10_mitra_shuf + the same run) come from the production
artifacts. Refinement rule: refine the LOWEST-a adjacent pair whose
ATTAINS status differs, at its arithmetic midpoint, at most once.
Units W1-W5 as registered.

Modes: --curve (after the three registered points; prints the curve and
the refinement decision) and --final (after any refinement point ran;
scores W1-W5).
"""
from __future__ import annotations
import argparse, glob, json, os, re
import numpy as np

B = 10_000
PROD_FLIP = "runs/2026-08-03T1212_control-validity-mitra/metrics.json"


def sdmean(P, idx=None):
    M = P if idx is None else P[idx]
    return M.std(axis=0, ddof=1).mean()


def spread_stats(path):
    rows = json.load(open(path))
    for r in rows:
        P = np.asarray(r["probs"])
        rel = abs(sdmean(P) - r["sd_mean"]) / max(abs(r["sd_mean"]), 1e-30)
        if rel > 1e-9:
            raise SystemExit(f"HALT {path}: stored sd_mean mismatch at n={r['n']}")
    unconf = [r for r in rows if "ratio" not in r or r["ratio"] >= 3.0]
    ns = [r["n"] for r in unconf]
    if len(unconf) < 3:
        return dict(slope=None, n_unconf=len(unconf), cells=[r["n"] for r in rows])
    mats = [np.asarray(r["probs"]) for r in unconf]
    v = [sdmean(P) for P in mats]
    point = float(np.polyfit(np.log(ns), np.log(v), 1)[0])
    R = rows[0]["reps"]
    rng = np.random.default_rng(0)
    sl, redrawn = [], 0
    while len(sl) < B:
        idx = rng.integers(0, R, R)
        vv = [sdmean(P, idx) for P in mats]
        if any(x <= 0 for x in vv):
            redrawn += 1
            continue
        sl.append(np.polyfit(np.log(ns), np.log(vv), 1)[0])
    sl = np.array(sl)
    return dict(slope=point,
                ci95=[float(np.percentile(sl, 2.5)), float(np.percentile(sl, 97.5))],
                p_attain=float((sl <= -0.5).mean()), n_unconf=len(unconf),
                cells=ns, redrawn=redrawn,
                V_by_n=[[r["n"], round(r["sd_mean"], 6)] for r in rows])


def flip_stats(path):
    rows = json.load(open(path))
    tr = {r["n"]: r for r in rows if r["arm"] == "trained"}
    pt = {r["n"]: r for r in rows if r["arm"] == "shuffled"}
    prod = {r["n"]: r for r in json.load(open(PROD_FLIP)) if r["arm"] == "trained"}
    for n, r in tr.items():
        for key in ("label_flip_response", "acc"):
            rel = abs(r[key] - prod[n][key]) / max(abs(prod[n][key]), 1e-30)
            if rel > 1e-6:
                raise SystemExit(f"HALT {path}: trained twin mismatch at n={n} "
                                 f"{key} rel {rel:.2e}")
    return dict(R512=pt[512]["label_flip_response"],
                R512_trained=tr[512]["label_flip_response"],
                ratio_vs_trained=tr[512]["label_flip_response"]
                / max(pt[512]["label_flip_response"], 1e-30),
                acc512=pt[512]["acc"],
                R_by_n={n: pt[n]["label_flip_response"] for n in sorted(pt)},
                acc_by_n={n: pt[n]["acc"] for n in sorted(pt)})


def endpoint_rows():
    a0s = spread_stats("scripts/exp/ask4_mitra_higgs_var.json")
    prod = {r["n"]: r for r in json.load(open(PROD_FLIP)) if r["arm"] == "trained"}
    shuf = {r["n"]: r for r in json.load(open(PROD_FLIP)) if r["arm"] == "shuffled"}
    # a = 1 spread: production k10 file (no stored probs -> point slope only,
    # computed from sd_mean)
    rows = json.load(open("scripts/exp/k10_mitra_shuf.json"))
    ns = [r["n"] for r in rows]
    a1_slope = float(np.polyfit(np.log(ns), np.log([r["sd_mean"] for r in rows]), 1)[0])
    a0 = dict(a=0.0, slope=a0s["slope"], ci95=a0s.get("ci95"),
              R512=prod[512]["label_flip_response"], acc512=prod[512]["acc"],
              reads=True, attains=a0s["slope"] <= -0.5)
    a1 = dict(a=1.0, slope=a1_slope, ci95=None,
              R512=shuf[512]["label_flip_response"], acc512=shuf[512]["acc"],
              reads=shuf[512]["label_flip_response"] >= 0.5 * prod[512]["label_flip_response"],
              attains=a1_slope <= -0.5)
    return a0, a1


def collect():
    a0, a1 = endpoint_rows()
    pts = [a0]
    for f in sorted(glob.glob("scripts/exp/wit1_a*_var.json")):
        m = re.search(r"wit1_a(\d{3})_var", f)
        a = int(m.group(1)) / 1000.0
        fs = flip_stats(f.replace("_var", "_flip"))
        ss = spread_stats(f)
        pts.append(dict(a=a, slope=ss["slope"], ci95=ss.get("ci95"),
                        p_attain=ss.get("p_attain"), n_unconf=ss["n_unconf"],
                        V_by_n=ss.get("V_by_n"), R512=fs["R512"],
                        R512_trained=fs["R512_trained"], acc512=fs["acc512"],
                        reads=fs["R512"] >= 0.5 * fs["R512_trained"],
                        attains=(ss["slope"] is not None and ss["slope"] <= -0.5)))
    pts.append(a1)
    pts.sort(key=lambda p: p["a"])
    return pts


def refinement(pts):
    for lo, hi in zip(pts, pts[1:]):
        if lo["attains"] != hi["attains"]:
            return (lo["a"] + hi["a"]) / 2.0
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["curve", "final"], required=True)
    ap.add_argument("--out", default="scripts/exp/wit1_score.json")
    a = ap.parse_args()
    pts = collect()
    print(f"{'a':>6} {'slope':>8} {'CI':>18} {'R512':>8} {'reads':>6} "
          f"{'attains':>8} {'acc512':>7}")
    for p in pts:
        ci = "" if not p.get("ci95") else f"[{p['ci95'][0]:.3f},{p['ci95'][1]:.3f}]"
        print(f"{p['a']:6.3f} {p['slope']:8.4f} {ci:>18} {p['R512']:8.4f} "
              f"{str(p['reads']):>6} {str(p['attains']):>8} {p['acc512']:7.3f}")
    ref = refinement(pts)
    out = dict(points=pts, refinement_midpoint=ref)

    if a.mode == "curve":
        n_meas = len(pts) - 2
        print(f"\nmeasured interpolates: {n_meas}; refinement rule -> "
              f"{'a = %.3f' % ref if ref is not None and n_meas == 3 else 'none'}")
        json.dump(out, open(a.out, "w"), indent=1, default=float)
        return

    interp = [p for p in pts if 0.0 < p["a"] < 1.0]
    units = []
    def unit(uid, desc, cond):
        units.append((uid, desc, "HIT" if cond else "MISS"))
    unit("W1", "no measured point both reads context and attains",
         not any(p["reads"] and p["attains"] for p in interp))
    grid = [p for p in pts if p["a"] in (0.0, 0.25, 0.5, 0.75, 1.0)]
    unit("W2", "R(a,512) monotone non-increasing over the base grid",
         all(x["R512"] >= y["R512"] - 1e-12 for x, y in zip(grid, grid[1:])))
    unit("W3", "every interpolated point has >= 3 unconfounded cells",
         all(p.get("n_unconf", 0) >= 3 for p in interp))
    attaining = [p["a"] for p in pts if p["attains"]]
    unit("W4", "smallest measured attaining a is > 0.5",
         bool(attaining) and min(attaining) > 0.5)
    unit("W5", "every attaining measured point has acc512 < 0.6",
         all(p["acc512"] < 0.6 for p in pts if p["attains"]))
    print("\n=== registered units ===")
    hits = sum(1 for *_, o in units if o == "HIT")
    for uid, desc, o in units:
        print(f"  {uid}: {desc}: {o}")
    print(f"  ledger: {hits} HIT + {len(units) - hits} MISS")
    out["_units"] = [dict(id=u, desc=d, outcome=o) for u, d, o in units]
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
