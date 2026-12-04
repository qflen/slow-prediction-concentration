"""Unbiased drift estimate from independent support halves (disjoint supports are independent):
Delta^2(n->2n) = mean over the 35 balanced half-splits of mean_q[(mb1_2n - mb1_n)(mb2_2n - mb2_n)],
with halves of 4 supports at each n. Ratio sqrt(mean over octaves of Delta^2)/sqrt(mean over
octaves of mean_q s_n^2). Interval: 1000 bootstrap resamples of the 2000 queries (supports fixed),
so it omits support-sampling uncertainty."""
import glob, json, os, itertools, numpy as np
R="<RUNS>"
pil=np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),"adaptive_pilot_probs.npz"))
def load(t):
    if t in ("rf","hgb_es"): return {n:pil[f"{t}_n{n}"] for n in [1024,2048,4096,8192,16384]}
    m=json.load(open(glob.glob(f"{R}/*_ap-acc-dh-{t}/metrics.json")[0])); return {r["n"]:np.array(r["probs"],float)[:8] for r in m}
splits=[np.array(c) for c in itertools.combinations(range(8),4) if 0 in c]   # 35 balanced splits
rng=np.random.default_rng(0)
for t in ["v25","v3","tabicl","tabfm","mitra","rf","hgb_es","xgb","knnsqrt","logreg"]:
    P=load(t); ns=sorted(n for n in P if n<=16384)
    # per-query contributions, averaged over splits: prod[q] and var[q]
    prod=np.zeros(P[ns[0]].shape[1]); var=np.zeros_like(prod)
    for a,b in zip(ns[:-1],ns[1:]):
        acc=0
        for h in splits:
            o=np.setdiff1d(np.arange(8),h)
            acc=acc+(P[b][h].mean(0)-P[a][h].mean(0))*(P[b][o].mean(0)-P[a][o].mean(0))
        prod+=acc/len(splits); var+=P[a].var(0,ddof=1)
    r=lambda q: np.sqrt(max(prod[q].mean(),0)/var[q].mean())
    full=r(np.arange(len(prod))); bs=[r(rng.integers(0,len(prod),len(prod))) for _ in range(1000)]
    print(f"{t:9s} {full:.2f} [{np.percentile(bs,2.5):.2f},{np.percentile(bs,97.5):.2f}]",flush=True)
