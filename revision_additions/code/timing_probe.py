"""Timing probe only (no scientific output kept): one fit/predict at n rows, 2000 higgs queries, on MPS."""
import sys, time, numpy as np
ROOT="<CODE_ROOT>"; sys.path[:0]=[ROOT,f"{ROOT}/scripts/exp"]
from _loaders import get_loader
from disjoint_accuracy import get_prob
model, ckpt, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
ds=get_loader("higgs_full")(); Xtr=ds.X_train.reset_index(drop=True); ytr=ds.y_train.reset_index(drop=True)
Xq=ds.X_test.reset_index(drop=True).values[:2000]
prob,desc=get_prob(model,"mps",ckpt,None,Xtr.columns)
rng=np.random.default_rng(0); si=rng.choice(len(Xtr),n,replace=False)
for rep in range(2):
    t=time.time(); p=prob(Xtr.values[si],ytr.values[si],Xq,n); print(f"{desc[:60]} n={n} rep{rep} {time.time()-t:.1f}s mean_p={p.mean():.3f}",flush=True)
