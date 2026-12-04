"""Exploratory pilot (unregistered): do adaptive-capacity classical learners reproduce the TFM
signature on the SAME disjoint higgs supports (support_indices of ap-acc-dh-v25, 8 per n) and the
SAME 2000 fixed queries (first 2000 higgs test rows)?
  hgb_es : HistGradientBoosting, lr 0.05, up to 3000 iterations, early stopping on a 15% internal
           validation split (capacity = n_iter_ grows with n)
  rf     : RandomForest, 300 fully grown trees, max_features sqrt
Outputs per model: accuracy, median |log-odds|, capacity, spread on both scales, slopes 1024-16384
with 1000 joint query/support bootstrap resamples."""
import sys, json, glob, time, numpy as np
ROOT="<CODE_ROOT>"; sys.path[:0]=[ROOT,f"{ROOT}/scripts/exp"]
from _loaders import get_loader
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
ref=json.load(open(glob.glob(f"{ROOT}/runs/*_ap-acc-dh-v25/metrics.json")[0]))
SI={r["n"]:r["support_indices"] for r in ref}
ns=[1024,2048,4096,8192,16384]
ds=get_loader("higgs_full")()
Xtr=ds.X_train.reset_index(drop=True).values.astype(np.float32); ytr=ds.y_train.reset_index(drop=True).values.astype(int)
Xq=ds.X_test.reset_index(drop=True).values[:2000].astype(np.float32); yq=ds.y_test.reset_index(drop=True).values[:2000].astype(int)
print("pool",Xtr.shape,flush=True)
def make(name):
    if name=="hgb_es": return HistGradientBoostingClassifier(learning_rate=0.05,max_iter=3000,early_stopping=True,validation_fraction=0.15,n_iter_no_change=50,random_state=0)
    return RandomForestClassifier(n_estimators=300,max_features="sqrt",n_jobs=-1,random_state=0)
lg=lambda p: np.log(np.clip(p,1e-6,1))-np.log(np.clip(1-p,1e-6,1))
out={}
for name in ["hgb_es","rf"]:
    P={}; cap={}; t0=time.time()
    for n in ns:
        rows=[]; c=[]
        for si in SI[n][:8]:
            si=np.array(si); m=make(name).fit(Xtr[si],ytr[si])
            rows.append(m.predict_proba(Xq)[:,1]); c.append(getattr(m,"n_iter_",np.nan))
        P[n]=np.array(rows); cap[n]=float(np.nanmean(c)) if name=="hgb_es" else float("nan")
        print(f"{name} n={n} acc={np.mean((P[n]>0.5)==yq[None,:]):.3f} cap={cap[n]:.0f} {time.time()-t0:.0f}s",flush=True)
    out[name]=(P,cap)
rng=np.random.default_rng(0)
def slope(D,f,qi=None,si=None):
    y=[]
    for n in ns:
        a=f(D[n]); a=a if si is None else a[si[n]]; a=a if qi is None else a[:,qi]
        y.append(a.std(0,ddof=1).mean())
    return np.polyfit(np.log(ns),np.log(y),1)[0]
print(f"\n{'model':8s} prob slope [95%]          margin slope [95%]        acc@16k  med|m| 1k->16k  capacity 1k->16k")
for name,(P,cap) in out.items():
    res=[]
    for f in (lambda a:a, lg):
        s=slope(P,f); bs=[slope(P,f,rng.integers(0,2000,2000),{n:rng.integers(0,8,8) for n in ns}) for _ in range(1000)]
        res.append((s,*np.percentile(bs,[2.5,97.5])))
    acc=np.mean((P[16384]>0.5)==yq[None,:])
    print(f"{name:8s} {res[0][0]:+.3f} [{res[0][1]:+.3f},{res[0][2]:+.3f}]   {res[1][0]:+.3f} [{res[1][1]:+.3f},{res[1][2]:+.3f}]   {acc:.3f}   {np.median(np.abs(lg(P[1024]).mean(0))):.2f}->{np.median(np.abs(lg(P[16384]).mean(0))):.2f}    {cap[1024]:.0f}->{cap[16384]:.0f}")
np.savez_compressed(__file__.replace(".py","_probs.npz"),**{f"{k}_n{n}":v[0][n] for k,v in out.items() for n in ns})
