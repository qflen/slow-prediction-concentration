"""Post hoc on the common-query study: does deleting a label-atypical row improve the fixed
50-query log-loss? For each cell and sampled deleted row j: dLL_j = mean_q LL(deleted) - mean_q
LL(reordered base) on the 50 unfiltered queries (negative = deletion improves). Rows split by
p_oof(y_j | x_j) < 0.5 (atypical) vs >= 0.5. Mean (SE over cells) of dLL x 1000 per group, and the
paired seed-level difference atypical minus typical."""
import glob, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_predict
EV="<CQ_EVIDENCE>"
def ll(P,y):  # P: (...,50,2) float32
    p=np.clip(P[...,1].astype(float),1e-12,1-1e-12); return -(y*np.log(p)+(1-y)*np.log(1-p)).mean(-1)
for ds in ["higgs","magic"]:
    inp=np.load(f"{EV}/inputs/{ds}.npz"); Xtr,ytr=inp["X_train"],inp["y_train"]
    p=cross_val_predict(HistGradientBoostingClassifier(max_iter=300,learning_rate=0.05,random_state=0),Xtr,ytr,cv=5,method="predict_proba")[:,1]
    plab=np.where(ytr==1,p,1-p); rid={r:i for i,r in enumerate(inp["train_row_ids"])}
    print(f"\n=== {ds}: dLL x1000 when deleting one row (negative = deletion helps the 50 queries)")
    print("arm  n    atypical        typical         diff(SE)        n_atyp/n_typ")
    for arm in ["0","A","D"]:
        for n in [64,128,256,512]:
            at=[];ty=[];diff=[]
            for f in sorted(glob.glob(f"{EV}/gpu-runs/*/cells/{ds}/n{n}/seed*/{arm}/cell.npz")):
                z=np.load(f); yq=z["y_query"]
                d=ll(z["deletion_probabilities"],yq)-ll(z["reordered_base_probabilities"],yq)   # 32
                pl=np.array([plab[rid[i]] for i in z["support_original_row_ids"]])[z["deletion_indices"]]
                a,t=d[pl<0.5],d[pl>=0.5]; at+=list(a); ty+=list(t)
                if len(a) and len(t): diff.append(a.mean()-t.mean())
            diff=np.array(diff)
            print(f"{arm:3s} {n:4d}  {1e3*np.mean(at):+7.2f}         {1e3*np.mean(ty):+7.2f}         {1e3*diff.mean():+6.2f}({1e3*diff.std(ddof=1)/np.sqrt(len(diff)):.2f})   {len(at)}/{len(ty)}")
