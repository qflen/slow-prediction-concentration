r"""Compare fingerprint-off and shipped configurations on the additional datasets.

Registered statistics (preregister_c5_striptwin_2026-08-11.md): per
dataset, alpha(Q_pair_max) margin (primary, sampled-max marks),
alpha(Q_pair_max_p), alpha(Q_mean), alpha(Q_mean_p); per-seed OLS over
the {64,128,256,512} grid, SE = std(ddof=1)/sqrt(6), 3-SE
classification; aggregates in the registered claim shape; paired
per-dataset movements (defp - shipped, same seeds). Units D1-D4."""
from __future__ import annotations
import argparse, json, os
import numpy as np

DATASETS = ["electricity", "jm1", "phoneme", "churn", "wilt", "credit_gmsc",
            "covertype_b", "pol", "eye_movements", "house_16h", "miniboone",
            "numerai"]
SHIPPED = {ds: (f"scripts/exp/strip_{ds}_inf.json" if ds != "electricity"
                else "scripts/exp/pilot_electricity_inf.json")
           for ds in DATASETS}
STATS = ["Q_pair_max", "Q_pair_max_p", "Q_mean", "Q_mean_p"]


def per_seed(rows, stat):
    out = {}
    for s in sorted({r["seed"] for r in rows}):
        d = sorted([r for r in rows if r["seed"] == s], key=lambda r: r["n"])
        if len(d) >= 3:
            out[s] = -np.polyfit(np.log([r["n"] for r in d]),
                                 np.log([max(r[stat], 1e-30) for r in d]), 1)[0]
    return out


def summ(vals):
    a = np.array(list(vals.values()))
    m, se = float(a.mean()), float(a.std(ddof=1) / np.sqrt(len(a)))
    t = (m - 0.5) / se if se > 0 else float("inf")
    cls = "below" if t <= -3 else ("above" if t >= 3 else "unclassified")
    return m, se, float(t), cls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="scripts/exp/dstrip_score.json")
    a = ap.parse_args()
    table, movements = {}, []
    missing = []
    for ds in DATASETS:
        tw = f"scripts/exp/dstrip_{ds}_inf.json"
        if not os.path.exists(tw):
            missing.append(ds)
            continue
        twin = json.load(open(tw))
        ship = json.load(open(SHIPPED[ds]))
        row = {}
        for st in STATS:
            pv, sv = per_seed(twin, st), per_seed(ship, st)
            row[st] = dict(twin=summ(pv), shipped=summ(sv),
                           paired_move=[float(np.mean([pv[s] - sv[s] for s in pv])),
                                        float(np.std([pv[s] - sv[s] for s in pv],
                                                     ddof=1) / np.sqrt(len(pv)))])
        table[ds] = row
        movements.append(row["Q_pair_max"]["paired_move"][0])
        r = row["Q_pair_max"]
        print(f"{ds:14s} pair-max twin {r['twin'][0]:6.3f} ({r['twin'][3]:12s}) "
              f"shipped {r['shipped'][0]:6.3f} ({r['shipped'][3]:12s}) "
              f"move {r['paired_move'][0]:+.3f}")
    if missing:
        print(f"MISSING twin artifacts: {missing}")
        if len(missing) == len(DATASETS):
            return
    pb = sum(1 for ds in table if table[ds]["Q_pair_max"]["twin"][0] < 0.5)
    sb = sum(1 for ds in table if table[ds]["Q_pair_max"]["twin"][3] == "below")
    ab = sum(1 for ds in table if table[ds]["Q_pair_max"]["twin"][3] == "above")
    qb = sum(1 for ds in table if table[ds]["Q_mean"]["twin"][3] == "above")
    med = float(np.median(movements))
    agg = dict(point_below=pb, se3_below=sb, above=ab, qmean_above=qb,
               median_pairmax_move=med, n=len(table))
    units = [
        ("D1", "at least 6/12 point-below on pair-max (twin)", pb >= 6),
        ("D2", "3-SE-below count <= shipped 4", sb <= 4),
        ("D3", "zero 3-SE above on Q_mean margin (twin)", qb == 0),
        ("D4", "median paired pair-max movement positive", med > 0),
    ]
    print(f"\naggregate: {pb}/12 point-below, {sb} at 3-SE below, {ab} above "
          f"(pair-max); Q_mean above: {qb}; median move {med:+.3f}")
    print("=== registered units ===")
    hits = 0
    outunits = []
    for uid, desc, cond in units:
        o = "HIT" if cond else "MISS"
        hits += o == "HIT"
        outunits.append(dict(id=uid, desc=desc, outcome=o))
        print(f"  {uid}: {desc}: {o}")
    print(f"  ledger: {hits} HIT + {len(units) - hits} MISS")
    json.dump(dict(table=table, aggregate=agg, units=outunits, missing=missing),
              open(a.out, "w"), indent=1)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
