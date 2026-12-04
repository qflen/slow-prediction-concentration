r"""K3 summary: paired TabICLv2 vs Mitra influence-decay exponents on higgs."""
import json, numpy as np, pathlib, sys

def fit(path):
    p = pathlib.Path(path)
    if not p.exists(): return None
    rows = json.load(open(p))
    if not rows: return None
    out, ns = {}, sorted({r["n"] for r in rows})
    for st in ["Q_mean","Q_max","Q_p99","n_eff"]:
        sl=[]
        for s in sorted({r["seed"] for r in rows}):
            d=[r for r in rows if r["seed"]==s]
            if len(d)<3: continue
            x=np.log([r["n"] for r in d]); y=np.log([max(r[st],1e-30) for r in d])
            sl.append(np.polyfit(x,y,1)[0])
        if sl:
            sl=np.array(sl)
            out[st]=(sl.mean(), sl.std(ddof=1)/np.sqrt(len(sl)) if len(sl)>1 else float("nan"), len(sl))
    out["_ns"]=ns
    return out

A={"TabICLv2 trained":"scripts/exp/k3b_tabicl.json",
   "TabICLv2 shuffled":"scripts/exp/k3b_tabicl_shuf.json",
   "Mitra trained":"scripts/exp/k3c_mitra.json",
   "Mitra shuffled":"scripts/exp/k3c_mitra_shuf.json"}
R={k:fit(v) for k,v in A.items()}
print("\nK3 decision: higgs, k=32, 50 queries, 6 seeds."
      "\nTabICL arms = k3b (MPS fp32); Mitra arms = k3c deterministic harness"
      "\n(no augmentation, caller order, fp32); see preregister_k3c_2026-08-01.md\n")
print(f"{'arm':22s} {'Q_mean':>16s} {'Q_max':>16s} {'n_eff':>16s}  n-values")
for k,v in R.items():
    if v is None: print(f"{k:22s} {'-- not finished --':>16s}"); continue
    f=lambda s: f"{v[s][0]:+.3f} ({v[s][1]:.3f})" if s in v else "n/a"
    print(f"{k:22s} {f('Q_mean'):>16s} {f('Q_max'):>16s} {f('n_eff'):>16s}  {v['_ns']}")

t,m = R["TabICLv2 trained"], R["Mitra trained"]
if t and m:
    print("\n--- DECISION: readout-family separation ---")
    for st in ["Q_max","n_eff"]:
        if st in t and st in m:
            gap=abs(t[st][0]-m[st][0]); se=np.hypot(t[st][1],m[st][1])
            print(f"  {st:6s}  TabICL {t[st][0]:+.3f}  Mitra {m[st][0]:+.3f}  gap {gap:.3f}  "
                  f"pooled SE {se:.3f}  gap/SE {gap/se if se else float('nan'):.1f}")
    ts,ms = R["TabICLv2 shuffled"], R["Mitra shuffled"]
    if ts and ms and "n_eff" in ts and "n_eff" in ms:
        arch=abs(ts["n_eff"][0]-ms["n_eff"][0])
        print(f"\n  architectural floor gap (both shuffled), n_eff: {arch:.3f}")
        print("  the family separation must clearly exceed this to mean anything")
    print("\n  Reference: TabICLv2 trained-vs-shuffled n_eff gap on THESE k=32 arms")
    print("  is 0.041 (2.9 pooled SE). The 0.056/3.8 SE figure came from the")
    print("  superseded k=128 3-seed arms and must not be quoted for k3b.")
print()
