"""Post hoc: disjoint-higgs spread slopes recomputed from the stored 2000-query x 8-support
probability matrices of the accuracy runs (no model calls). Spread(n) = mean over queries of the
SD (ddof=1) across the 8 disjoint supports. OLS slope of log spread on log n over 1024-16384.
Interval: 2000 joint bootstrap resamples of queries and supports (supports resampled within n).
Also: the same slope using only the first 50 of the 2000 queries, and per-query slope heterogeneity."""
import glob, json, numpy as np
R="<RUNS>"
rng=np.random.default_rng(0)
tags=["v25","v3","tabicl","tabfm","mitra","logreg","logreg-c1e6","xgb","knnsqrt"]
print(f"{'model':12s} window        slope2000  [95% boot]        slope_first50  frac_q<=-0.4  rho(slope,|p-1/2|)  acc@16k")
for t in tags:
    fs=glob.glob(f"{R}/*_ap-acc-dh-{t}/metrics.json")
    if not fs: print(t,"missing"); continue
    m=json.load(open(fs[0])); recs=sorted(m,key=lambda r:r["n"])
    ns=[r["n"] for r in recs if r["n"]<=16384]
    P={r["n"]:np.array(r["probs"],float) for r in recs}
    def slope(ns_,qidx=None,sidx=None):
        y=[]
        for n in ns_:
            p=P[n]
            if sidx is not None: p=p[sidx[n]]
            if qidx is not None: p=p[:,qidx]
            y.append(p.std(0,ddof=1).mean())
        return np.polyfit(np.log(ns_),np.log(y),1)[0]
    s_all=slope(ns); s50=slope(ns,qidx=np.arange(50))
    bs=[]
    for b in range(2000):
        qi=rng.integers(0,2000,2000); si={n:rng.integers(0,P[n].shape[0],P[n].shape[0]) for n in ns}
        bs.append(slope(ns,qi,si))
    lo,hi=np.percentile(bs,[2.5,97.5])
    # per-query slopes
    L=np.log(ns); sdq=np.log(np.stack([P[n].std(0,ddof=1) for n in ns])+1e-12)
    qs=np.polyfit(L,sdq,1)[0]
    amb=np.abs(np.mean([P[n].mean(0) for n in ns],axis=0)-0.5)
    from scipy.stats import spearmanr
    acc=[r for r in recs if r["n"]==16384][0]["acc_mean"] if 16384 in P else float('nan')
    print(f"{t:12s} {ns[0]}-{ns[-1]:5d}  {s_all:+.3f}  [{lo:+.3f},{hi:+.3f}]   {s50:+.3f}        {np.mean(qs<=-0.4):.2f}          {spearmanr(qs,amb)[0]:+.2f}             {acc:.3f}")
