"""Exploratory pilot: random forest spread on the disjoint higgs supports with the Monte Carlo
(finite-forest) variance removed. For support s and query q, per-tree probabilities give
between-tree variance v_sq; the forest's MC variance is v_sq / B. The corrected across-support
variance per query is max(Var_s(f_sq) - mean_s(v_sq / B), 0); spread = mean_q sqrt(corrected).
Also reports the raw spread and the MC floor sqrt(mean v/B). B = 1000 trees, fully grown, sqrt features.
Second variant: min_samples_leaf scaled so leaves hold ~n^(1/2)... not run; only the default forest."""
import sys, json, glob, time, numpy as np
ROOT="<CODE_ROOT>"; sys.path[:0]=[ROOT,f"{ROOT}/scripts/exp"]
from _loaders import get_loader
from sklearn.ensemble import RandomForestClassifier
ref=json.load(open(glob.glob(f"{ROOT}/runs/*_ap-acc-dh-v25/metrics.json")[0]))
SI={r["n"]:r["support_indices"] for r in ref}; ns=[1024,2048,4096,8192,16384]
ds=get_loader("higgs_full")()
Xtr=ds.X_train.reset_index(drop=True).values.astype(np.float32); ytr=ds.y_train.reset_index(drop=True).values.astype(int)
Xq=ds.X_test.reset_index(drop=True).values[:2000].astype(np.float32)
B=1000; raw=[]; corr=[]; floor=[]; t0=time.time(); Fall={}; Vall={}
for n in ns:
    F=[]; V=[]
    for si in SI[n][:8]:
        si=np.array(si); m=RandomForestClassifier(n_estimators=B,max_features="sqrt",n_jobs=-1,random_state=0).fit(Xtr[si],ytr[si])
        T=np.stack([t.predict_proba(Xq)[:,1] for t in m.estimators_])   # B x 2000
        F.append(T.mean(0)); V.append(T.var(0,ddof=1))
    F=np.array(F); V=np.array(V); Fall[n]=F; Vall[n]=V
    tot=F.var(0,ddof=1); mc=V.mean(0)/B
    raw.append(np.sqrt(tot).mean()); corr.append(np.sqrt(np.maximum(tot-mc,0)).mean()); floor.append(np.sqrt(mc).mean())
    print(f"n={n} raw={raw[-1]:.4f} corrected={corr[-1]:.4f} mc_floor={floor[-1]:.4f} {time.time()-t0:.0f}s",flush=True)
L=np.log(ns)
print(f"slopes: raw {np.polyfit(L,np.log(raw),1)[0]:+.3f}  corrected {np.polyfit(L,np.log(corr),1)[0]:+.3f}")
# bootstrap the corrected slope over queries and supports
rng=np.random.default_rng(0); bs=[]
for _ in range(500):
    qi=rng.integers(0,2000,2000); y=[]
    for n in ns:
        s=rng.integers(0,8,8); F=Fall[n][s][:,qi]; V=Vall[n][s][:,qi]
        y.append(np.sqrt(np.maximum(F.var(0,ddof=1)-V.mean(0)/B,0)).mean())
    bs.append(np.polyfit(L,np.log(y),1)[0])
print("corrected slope 95% boot", np.percentile(bs,[2.5,97.5]).round(3))
