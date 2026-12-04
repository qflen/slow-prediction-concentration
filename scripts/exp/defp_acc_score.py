r"""Scorer: paired accuracy, defingerprinted vs shipped.

Registered statistics (preregister_c6_defp_accuracy_2026-08-18.md): paired
delta per (dataset, n, seed) = acc_A - acc_0; per-dataset mean and SE over
cells; per-n dataset-level means; pooled = mean of the twelve per-dataset
means with SE over datasets (t CI, 11 df); all-cells mean, descriptive;
shipped accuracy per dataset per n. Units F1-F4.
"""
from __future__ import annotations
import argparse, json, os
import numpy as np
from scipy import stats

DATASETS = ["electricity", "jm1", "phoneme", "churn", "wilt", "credit_gmsc",
            "covertype_b", "pol", "eye_movements", "house_16h", "miniboone", "numerai"]
NS = [64, 128, 256, 512]


def load(ds, arm):
    p = f"scripts/exp/dacc_{ds}_{arm}.json"
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="scripts/exp/defp_acc_score.json")
    a = ap.parse_args()
    per_ds = {}
    gate_ok = {}
    for ds in DATASETS:
        r0, rA = load(ds, "0"), load(ds, "A")
        if r0 is None or rA is None:
            print(f"[{ds}] MISSING"); continue
        m0 = {(r["n"], r["seed"]): r["acc"] for r in r0}
        mA = {(r["n"], r["seed"]): r["acc"] for r in rA}
        keys = sorted(set(m0) & set(mA))
        d = np.array([mA[k] - m0[k] for k in keys])
        ent = dict(cells=len(keys), delta=float(d.mean()),
                   se=float(d.std(ddof=1) / np.sqrt(len(d))),
                   t=float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))),
                   per_n={}, acc_shipped={}, acc_defp={})
        for n in NS:
            dn = np.array([mA[k] - m0[k] for k in keys if k[0] == n])
            ent["per_n"][str(n)] = dict(delta=float(dn.mean()), se=float(dn.std(ddof=1) / np.sqrt(len(dn))),
                                        cells=len(dn))
            ent["acc_shipped"][str(n)] = float(np.mean([m0[k] for k in keys if k[0] == n]))
            ent["acc_defp"][str(n)] = float(np.mean([mA[k] for k in keys if k[0] == n]))
        # gates from the arm-A log
        lg = open(f"scripts/exp/dacc_{ds}_A.log").read()
        gline = [l for l in lg.splitlines() if "t9 arm A" in l]
        gate_ok[ds] = bool(gline) and ("max|dp|=0.00e+00" in gline[-1]) and ("effect vs unmodified max|dp|=0.0000" not in gline[-1])
        ent["gate_line"] = gline[-1] if gline else None
        per_ds[ds] = ent
        print(f"[{ds:14s}] cells {len(keys):3d} delta {d.mean():+.4f} ({d.std(ddof=1)/np.sqrt(len(d)):.4f}) "
              f"t {ent['t']:+.2f} | shipped acc@512 {ent['acc_shipped']['512']:.3f} -> defp {ent['acc_defp']['512']:.3f}"
              f" | gate {'ok' if gate_ok[ds] else 'FAIL'}")
    means = np.array([e["delta"] for e in per_ds.values()])
    pooled = float(means.mean()); pse = float(means.std(ddof=1) / np.sqrt(len(means)))
    tcrit = stats.t.ppf(0.975, len(means) - 1)
    ci = [pooled - tcrit * pse, pooled + tcrit * pse]
    per_n_pooled = {}
    for n in NS:
        v = np.array([e["per_n"][str(n)]["delta"] for e in per_ds.values()])
        per_n_pooled[str(n)] = dict(delta=float(v.mean()), se=float(v.std(ddof=1) / np.sqrt(len(v))))
    out = dict(per_dataset=per_ds, pooled=dict(delta=pooled, se=pse, ci95=ci, n_datasets=len(means)),
               per_n_pooled=per_n_pooled)
    U = {}
    U["F1"] = dict(pred="pooled dataset-level delta >= -0.010 and CI contains 0",
                   value=dict(delta=pooled, ci95=ci),
                   outcome="HIT" if (pooled >= -0.010 and ci[0] <= 0 <= ci[1]) else "MISS")
    bad = [ds for ds, e in per_ds.items() if e["delta"] < -0.020 and e["t"] <= -3]
    U["F2"] = dict(pred="no dataset drop worse than -0.020 at >= 3 SE", value=bad,
                   outcome="HIT" if not bad else "MISS")
    U["F3"] = dict(pred="n=512 dataset-level pooled delta >= -0.010", value=per_n_pooled["512"],
                   outcome="HIT" if per_n_pooled["512"]["delta"] >= -0.010 else "MISS")
    U["F4"] = dict(pred="k10b gates pass on all twelve datasets", value=gate_ok,
                   outcome="HIT" if len(gate_ok) == 12 and all(gate_ok.values()) else "MISS")
    out["units"] = U
    print(f"POOLED (dataset-level) delta {pooled:+.4f} +/- {pse:.4f}, 95% CI [{ci[0]:+.4f}, {ci[1]:+.4f}]; "
          + "; ".join(f"n={n}: {v['delta']:+.4f} ({v['se']:.4f})" for n, v in per_n_pooled.items()))
    for k, u in U.items():
        print(f"[unit] {k}: {u['pred']} -> {u['outcome']} ({u['value']})")
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
