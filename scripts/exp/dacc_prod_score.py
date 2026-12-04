r"""Score A4(b): paired accuracy, defingerprinted vs shipped, on higgs and magic.

Registered: registrations/preregister_a4b_dacc_prod_2026-09-04.md.
The scorer
(defp_acc_score.py) with the dataset list replaced by the two production
datasets and the per-dataset t interval (23 df) as the primary unit.
Statistics: paired delta per (dataset, n, seed) = acc_A - acc_0; per-dataset
mean, SE over cells, 95% t CI; per-n means within dataset; all-cells mean
(descriptive). Units B1-B4."""
from __future__ import annotations
import argparse, json, os
import numpy as np
from scipy import stats

DATASETS = ["higgs", "magic"]
NS = [64, 128, 256, 512]


def load(ds, arm):
    p = f"scripts/exp/dacc_{ds}_{arm}.json"
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="scripts/exp/dacc_prod_score.json")
    a = ap.parse_args()
    per_ds, gate_ok, all_d = {}, {}, []
    for ds in DATASETS:
        r0, rA = load(ds, "0"), load(ds, "A")
        if r0 is None or rA is None:
            print(f"[{ds}] MISSING"); continue
        m0 = {(r["n"], r["seed"]): r["acc"] for r in r0}
        mA = {(r["n"], r["seed"]): r["acc"] for r in rA}
        keys = sorted(set(m0) & set(mA))
        d = np.array([mA[k] - m0[k] for k in keys]); all_d.extend(d.tolist())
        se = float(d.std(ddof=1) / np.sqrt(len(d)))
        tcrit = stats.t.ppf(0.975, len(d) - 1)
        ent = dict(cells=len(keys), delta=float(d.mean()), se=se,
                   ci95=[float(d.mean() - tcrit * se), float(d.mean() + tcrit * se)],
                   t=float(d.mean() / se) if se > 0 else 0.0, per_n={}, acc_shipped={}, acc_defp={})
        for n in NS:
            dn = np.array([mA[k] - m0[k] for k in keys if k[0] == n])
            ent["per_n"][str(n)] = dict(delta=float(dn.mean()), se=float(dn.std(ddof=1) / np.sqrt(len(dn))), cells=len(dn))
            ent["acc_shipped"][str(n)] = float(np.mean([m0[k] for k in keys if k[0] == n]))
            ent["acc_defp"][str(n)] = float(np.mean([mA[k] for k in keys if k[0] == n]))
        lg = open(f"scripts/exp/dacc_{ds}_A.log").read()
        gline = [l for l in lg.splitlines() if "t9 arm A" in l]
        gate_ok[ds] = bool(gline) and ("max|dp|=0.00e+00" in gline[-1]) and ("effect vs unmodified max|dp|=0.0000" not in gline[-1])
        ent["gate_line"] = gline[-1] if gline else None
        per_ds[ds] = ent
        print(f"[{ds:6s}] cells {len(keys):3d} delta {d.mean():+.4f} ({se:.4f}) CI [{ent['ci95'][0]:+.4f}, {ent['ci95'][1]:+.4f}] "
              f"t {ent['t']:+.2f} | shipped acc@512 {ent['acc_shipped']['512']:.3f} -> defp {ent['acc_defp']['512']:.3f}"
              f" | gate {'ok' if gate_ok[ds] else 'FAIL'}")
    all_d = np.array(all_d)
    out = dict(per_dataset=per_ds,
               all_cells=dict(delta=float(all_d.mean()), se=float(all_d.std(ddof=1) / np.sqrt(len(all_d))), cells=int(len(all_d))) if len(all_d) else None)
    U = {}
    ok1 = all(e["delta"] >= -0.010 and e["ci95"][0] <= 0 <= e["ci95"][1] for e in per_ds.values()) and len(per_ds) == 2
    U["B1"] = dict(pred="per dataset: delta >= -0.010 and 95% CI contains 0, both datasets",
                   value={ds: dict(delta=e["delta"], ci95=e["ci95"]) for ds, e in per_ds.items()},
                   outcome="HIT" if ok1 else ("UNEVALUABLE" if len(per_ds) < 2 else "MISS"))
    bad = [ds for ds, e in per_ds.items() if e["delta"] < -0.020 and e["t"] <= -3]
    U["B2"] = dict(pred="no dataset drop worse than -0.020 at >= 3 SE", value=bad,
                   outcome="HIT" if (not bad and len(per_ds) == 2) else ("UNEVALUABLE" if len(per_ds) < 2 else "MISS"))
    ok3 = all(e["per_n"]["512"]["delta"] >= -0.010 for e in per_ds.values()) and len(per_ds) == 2
    U["B3"] = dict(pred="n=512 per-dataset delta >= -0.010, both datasets",
                   value={ds: e["per_n"]["512"] for ds, e in per_ds.items()},
                   outcome="HIT" if ok3 else ("UNEVALUABLE" if len(per_ds) < 2 else "MISS"))
    U["B4"] = dict(pred="k10b gates pass on both datasets", value=gate_ok,
                   outcome="HIT" if (len(gate_ok) == 2 and all(gate_ok.values())) else "MISS")
    out["units"] = U
    if len(all_d):
        print(f"ALL CELLS delta {all_d.mean():+.4f} +/- {all_d.std(ddof=1)/np.sqrt(len(all_d)):.4f} over {len(all_d)} cells")
    for k, u in U.items():
        print(f"[unit] {k}: {u['pred']} -> {u['outcome']} ({u['value']})")
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
