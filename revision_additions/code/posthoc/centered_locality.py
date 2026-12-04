"""Post hoc: centered (shared-shift removed) deletion responses and their locality profile.
c_i(q) = D[i,q] - median_j D[j,q]  (deleted-vs-deleted at equal length, like Q_pair; order
contamination retained for order-sensitive models). Reports per arm and n:
  essc   mean_q (sum|c|)^2 / sum c^2, and its per-seed log-log slope
  shareK share of sum|c| carried by the query's nearest 5% / 20% support rows (null 0.05 / 0.20)
  rank1  median absolute distance-rank (1 = nearest) of the top-|c| row
"""
import csv, glob, os, re, sys
import numpy as np
ROOT="<CODE_ROOT>"; E=f"{ROOT}/scripts/exp"
sys.path[:0]=[ROOT,E]; from _loaders import get_loader
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from influential_rows import ARMS, load_qids
qids=load_qids()
for ds_name, arms in ARMS.items():
    ds=get_loader(ds_name)()
    Xtr=ds.X_train.reset_index(drop=True).values.astype(float); Xte=ds.X_test.reset_index(drop=True).values.astype(float)
    mu,sd=Xtr.mean(0),Xtr.std(0)+1e-12; Ztr,Zte=(Xtr-mu)/sd,(Xte-mu)/sd
    print(f"\n=== {ds_name}")
    print(f"{'arm':22s}   n   essc(n-frac)  near5%  near20%  rank1")
    for label,d,prefix in arms:
        rows_out={}
        for fp in sorted(glob.glob(f"{E}/{d}/{prefix+'_' if prefix else ''}n*_s*.npz")):
            n,seed=map(int,re.search(r"n(\d+)_s(\d+)\.npz$",fp).groups())
            z=np.load(fp,allow_pickle=False); D=z["D"]
            if D.shape[0]!=n: continue
            tq=qids[os.path.relpath(fp,E)]; rows=z["si"][z["ki"]]
            c=D-np.median(D,axis=0,keepdims=True); a=np.abs(c)
            dist=np.linalg.norm(Ztr[rows][:,None,:]-Zte[tq][None,:,:],axis=2)
            rk=dist.argsort(0).argsort(0)  # 0 = nearest
            s1,s2=a.sum(0),(a**2).sum(0)
            essc=np.nanmean(np.where(s2>0,s1**2/np.maximum(s2,1e-300),np.nan))
            near5=np.nanmean([(a[rk[:,j]<max(1,int(0.05*n)),j].sum()/s1[j]) if s1[j]>0 else np.nan for j in range(a.shape[1])])
            near20=np.nanmean([(a[rk[:,j]<int(0.20*n),j].sum()/s1[j]) if s1[j]>0 else np.nan for j in range(a.shape[1])])
            r1=np.median(rk[a.argmax(0),np.arange(a.shape[1])]+1)
            rows_out.setdefault(n,[]).append((seed,essc,near5,near20,r1))
        sl=[]
        for s in sorted({r[0] for v in rows_out.values() for r in v}):
            pts=[(n,r[1]) for n,v in rows_out.items() for r in v if r[0]==s]
            if len(pts)>=3: sl.append(np.polyfit(np.log([p[0] for p in pts]),np.log([p[1] for p in pts]),1)[0])
        for n in sorted(rows_out):
            v=np.array([r[1:] for r in rows_out[n]])
            m=v.mean(0)
            print(f"{label:22s} {n:4d}  {m[0]:7.1f}({m[0]/n:.2f})   {m[1]:.3f}   {m[2]:.3f}   {np.median(v[:,3]):5.1f}")
        sl=np.array(sl); print(f"{label:22s} essc slope {sl.mean():+.3f} (SE {sl.std(ddof=1)/np.sqrt(len(sl)):.3f}, {len(sl)} seeds)")
