r"""Score the additional datasets individually and in the registered aggregate.

Registration: registrations/preregister_strip_2026-08-05.md
(statistics section 3, predictions section 4). Electricity's cells come
from the pilot files (same protocol; strip dataset #1). Refuses to score
any dataset whose registered counts (probe 2, influence 24) are
incomplete; missing datasets are listed, not silently skipped."""
from __future__ import annotations
import argparse, json, os
import numpy as np

SLATE = ["electricity", "jm1", "phoneme", "numerai", "churn", "wilt",
         "credit_gmsc", "covertype_b", "pol", "house_16h", "miniboone",
         "eye_movements"]
STATS = ["Q_pair_max", "Q_pair_max_p", "Q_mean", "Q_mean_p"]


def alpha(rows, stat):
    sl = []
    for s in sorted({r["seed"] for r in rows}):
        d = sorted([r for r in rows if r["seed"] == s], key=lambda r: r["n"])
        if len(d) >= 3:
            sl.append(-np.polyfit(np.log([r["n"] for r in d]),
                                  np.log([max(r[stat], 1e-30) for r in d]), 1)[0])
    sl = np.array(sl)
    return float(sl.mean()), float(sl.std(ddof=1) / np.sqrt(len(sl)))


def classify(m, se):
    t = (0.5 - m) / se
    if t >= 3:
        return "below", t
    if t <= -3:
        return "above", t
    return "point", t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="scripts/exp/strip_results.json")
    a = ap.parse_args()
    table, missing = [], []
    for ds in SLATE:
        pre = ("scripts/exp/pilot_electricity" if ds == "electricity"
               else f"scripts/exp/strip_{ds}")
        pf, inf = f"{pre}_probe.json", f"{pre}_inf.json"
        if not (os.path.exists(pf) and os.path.exists(inf)):
            missing.append(ds)
            continue
        probe = json.load(open(pf))
        rows = json.load(open(inf))
        if len(probe) != 2 or len(rows) != 24:
            missing.append(f"{ds} (counts {len(probe)}/{len(rows)})")
            continue
        scheme = "B" if any(r["order_std_max"] > 1e-4 for r in probe) else "A"
        if scheme == "B":
            assert all(r.get("Q_clean") for r in rows), ds
        rec = dict(dataset=ds, scheme=scheme,
                   floor_256=float([r for r in probe if r["n"] == 256][0]["order_std_max"]),
                   floor_1024=float([r for r in probe if r["n"] == 1024][0]["order_std_max"]))
        for st in STATS:
            m, se = alpha(rows, st)
            rec[st] = [m, se]
        cls, t = classify(*rec["Q_pair_max"])
        rec["class_primary"] = cls
        rec["t_vs_half"] = t
        table.append(rec)
    if missing:
        raise SystemExit(f"no scoring before counts complete; missing: {missing}")

    n_below3 = sum(1 for r in table if r["class_primary"] == "below")
    n_above3 = sum(1 for r in table if r["class_primary"] == "above")
    n_ptbelow = sum(1 for r in table if r["Q_pair_max"][0] < 0.5)
    out = dict(table=table, aggregate=dict(
        n=len(table), below_3se=n_below3, above_3se=n_above3,
        point_below=n_ptbelow,
        crossings_above=[r["dataset"] for r in table if r["Q_pair_max"][0] >= 0.5]),
        ledger={
            "P-strip-1 (>=9/12 point-below)": "HIT" if n_ptbelow >= 9 else "MISS",
            "P-strip-2 (>=4/12 below at 3SE)": "HIT" if n_below3 >= 4 else "MISS",
            "P-strip-3 (0 above at 3SE)": "HIT" if n_above3 == 0 else "MISS"})
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"{'dataset':14s} {'scheme':6s} {'alpha(Qpm)':>14s} {'p-scale':>14s} "
          f"{'t vs 1/2':>8s} class")
    for r in table:
        m, se = r["Q_pair_max"]; mp, sep = r["Q_pair_max_p"]
        print(f"{r['dataset']:14s} {r['scheme']:6s} {m:+.3f} ({se:.3f})  "
              f"{mp:+.3f} ({sep:.3f})  {r['t_vs_half']:+7.1f}  {r['class_primary']}")
    print(json.dumps(out["aggregate"]))
    for k, v in out["ledger"].items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
