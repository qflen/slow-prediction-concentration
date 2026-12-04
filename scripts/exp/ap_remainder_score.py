#!/usr/bin/env python3
r"""Scorer for AP5 (preregister_ap5_remainder_2026-09-05.md, conditional): the cross-row remainder term
of Proposition 1 against n, Mitra, higgs. Finished-arm guard: the
run directory must exist.

Per n: the mean over seeds of the cell means of epsilon / ||vbar||, delta / ||vbar|| and rho at the last
cross-row layer, SEs over seeds; the negated OLS slope of log(eps_rel) and log(delta_rel) on log n per
seed, mean and SE. Units: R1 (rho < 1/2 at every n), R2 (negated slope of eps_rel > 0), R3 (complete:
30 cells, 32 deletions each, every layer captured, a-sum deviation <= 1e-4).

Usage: PYTHONPATH=. python scripts/exp/ap_remainder_score.py [--out scripts/exp/ap_remainder_score.json]"""
from __future__ import annotations
import argparse, glob, json, os, sys
import numpy as np

E = "scripts/exp"
TAG = "ap-remainder-mitra-higgs"
PATH = f"{E}/ap_remainder_mitra_higgs.json"
NS = (64, 128, 256, 512, 1024)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{E}/ap_remainder_score.json")
    a = ap.parse_args()
    R = {"arm": TAG, "units": []}

    def unit(uid, text, outcome, measured):
        R["units"].append(dict(id=uid, text=text, outcome=outcome, measured=measured))
        print(f"  {uid}: {text} -> {outcome}  (measured {measured})")
    if not os.path.exists(PATH) or not glob.glob(f"runs/*_{TAG}"):
        print(f"{TAG}: artifact or run directory missing (arm not finished); units UNEVALUABLE")
        for uid, text in (("R1", "remainder share rho at the last cross-row layer below 1/2 at every n from 64 to 1024"),
                          ("R2", "the remainder's relative level decays with n (negated slope > 0 over 64 to 1024)"),
                          ("R3", "the arm complete: 30 cells, 32 deletions each, every layer captured, a-sum deviation <= 1e-4")):
            unit(uid, text, "UNEVALUABLE", None)
        json.dump(R, open(a.out, "w"), indent=1); print(f"wrote {a.out}"); return
    rows = json.load(open(PATH))
    ns = sorted({r["n"] for r in rows}); seeds = sorted({r["seed"] for r in rows})
    per_n = {}
    for n in ns:
        sub = [r for r in rows if r["n"] == n]
        for key in ("eps_rel_last", "delta_rel_last", "rho_last", "max_a_last"):
            v = np.array([r[key] for r in sub])
            per_n.setdefault(str(n), {})[key] = dict(mean=float(v.mean()), se=float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else None, seeds=int(v.size))
        print(f"  n={n:5d} eps/|vbar| {per_n[str(n)]['eps_rel_last']['mean']:.4f}  delta/|vbar| {per_n[str(n)]['delta_rel_last']['mean']:.4f}  rho {per_n[str(n)]['rho_last']['mean']:.3f}  max a_i {per_n[str(n)]['max_a_last']['mean']:.4f}  (seeds {len(sub)})")
    slopes = {}
    for key in ("eps_rel_last", "delta_rel_last"):
        sl = []
        for s in seeds:
            sub = sorted([r for r in rows if r["seed"] == s], key=lambda r: r["n"])
            if len(sub) >= 3:
                sl.append(-np.polyfit(np.log([r["n"] for r in sub]), np.log([max(r[key], 1e-30) for r in sub]), 1)[0])
        slopes[key] = dict(mean=float(np.mean(sl)), se=float(np.std(sl, ddof=1) / np.sqrt(len(sl))) if len(sl) > 1 else None, seeds=len(sl)) if sl else None
        if sl:
            print(f"  negated slope of log({key}) on log n: {np.mean(sl):+.3f} (SE {np.std(sl, ddof=1) / np.sqrt(len(sl)):.3f}) over {len(sl)} seeds")
    R.update(per_n=per_n, slopes=slopes, layers=sorted({r["n_layers"] for r in rows}), a_sum_dev_max=float(max(r["a_sum_dev_max"] for r in rows)))
    rho_ok = {n: v["rho_last"]["mean"] for n, v in per_n.items()}
    unit("R1", "remainder share rho at the last cross-row layer below 1/2 at every n from 64 to 1024",
         "UNEVALUABLE" if not all(str(n) in per_n for n in NS) else ("HIT" if all(v < 0.5 for v in rho_ok.values()) else "MISS"), rho_ok)
    se = slopes.get("eps_rel_last")
    unit("R2", "the remainder's relative level decays with n (negated slope > 0 over 64 to 1024)",
         "UNEVALUABLE" if not se or not all(str(n) in per_n for n in NS) else ("HIT" if se["mean"] > 0 else "MISS"), se)
    comp = dict(cells=len(rows), expected=6 * len(NS), k=sorted({r["k"] for r in rows}), a_sum_dev_max=R["a_sum_dev_max"], layers=R["layers"])
    unit("R3", "the arm complete: 30 cells, 32 deletions each, every layer captured, a-sum deviation <= 1e-4",
         "HIT" if (len(rows) == 30 and comp["k"] == [32] and R["a_sum_dev_max"] <= 1e-4 and len(R["layers"]) == 1) else "MISS", comp)
    json.dump(R, open(a.out, "w"), indent=1, default=float)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
