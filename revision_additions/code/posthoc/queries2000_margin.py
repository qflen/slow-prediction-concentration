"""Margin-scale check of queries2000.py: spread of logit(p) (eps 1e-6) across the 8 supports."""
import glob, json, numpy as np
from scipy.stats import spearmanr
R="<RUNS>"; rng=np.random.default_rng(1)
lg=lambda p: np.log(np.clip(p,1e-6,1))-np.log(np.clip(1-p,1e-6,1))
print(f"{'model':12s} margin slope [95% boot]       frac_q<=-0.4  rho(qslope,|m|)  med|m|@1024->16k")
for t in ["v25","v3","tabicl","tabfm","mitra","logreg","xgb","knnsqrt"]:
    m=json.load(open(glob.glob(f"{R}/*_ap-acc-dh-{t}/metrics.json")[0])); recs=sorted(m,key=lambda r:r["n"])
    ns=[r["n"] for r in recs if r["n"]<=16384]; M={r["n"]:lg(np.array(r["probs"],float)) for r in recs}
    def sl(qi=None,si=None):
        y=[]
        for n in ns:
            a=M[n] if si is None else M[n][si[n]]
            a=a if qi is None else a[:,qi]
            y.append(a.std(0,ddof=1).mean())
        return np.polyfit(np.log(ns),np.log(y),1)[0]
    s=sl(); bs=[sl(rng.integers(0,2000,2000),{n:rng.integers(0,8,8) for n in ns}) for _ in range(1000)]
    lo,hi=np.percentile(bs,[2.5,97.5])
    qs=np.polyfit(np.log(ns),np.log(np.stack([M[n].std(0,ddof=1) for n in ns])+1e-12),1)[0]
    absm=np.abs(np.mean([M[n].mean(0) for n in ns],axis=0))
    print(f"{t:12s} {s:+.3f} [{lo:+.3f},{hi:+.3f}]   {np.mean(qs<=-0.4):.2f}          {spearmanr(qs,absm)[0]:+.2f}          {np.median(np.abs(M[ns[0]].mean(0))):.2f}->{np.median(np.abs(M[ns[-1]].mean(0))):.2f}")
