"""Post hoc on the common-query CUDA study (fixed first 50 unfiltered queries, k = 32 sampled
deletions, six seeds, n = 64..512; arms 0 shipped, A fingerprint off, B salt pinned, D frozen
preprocessing). Position-clean response r_j(q) = deletion_margin - reordered_base_margin.
  rho      mean over queries of Spearman(|r_j|, -dist(row_j, q)) across the 32 sampled rows
  near10   share of total |r| from sampled rows in the query's nearest 10% of the full support,
           divided by their share of the sampled rows (1 = no locality)
  atyp     share of each query's top sampled row with p_oof(y|x) < 0.5 (base rate in brackets)
  help     share of queries where deleting the top row moves the margin toward the TRUE label
  acc      base accuracy of the cell on the 50 queries"""
import glob, os, numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_predict
EV="<CQ_EVIDENCE>"
for ds in ["higgs","magic"]:
    inp=np.load(f"{EV}/inputs/{ds}.npz"); Xtr,ytr=inp["X_train"],inp["y_train"]
    mu,sd=Xtr.mean(0),Xtr.std(0)+1e-12
    p=cross_val_predict(HistGradientBoostingClassifier(max_iter=300,learning_rate=0.05,random_state=0),Xtr,ytr,cv=5,method="predict_proba")[:,1]
    rid={r:i for i,r in enumerate(inp["train_row_ids"])}
    plab=np.where(ytr==1,p,1-p)
    print(f"\n=== {ds}  (atypical-label base rate {np.mean(plab<0.5):.2f})")
    print("arm   n    rho     near10  atyp(base)   help   acc")
    for arm in ["0","A","B","D"]:
        for n in [64,128,256,512]:
            R=dict(rho=[],near=[],atyp=[],atypb=[],help=[],acc=[])
            for f in sorted(glob.glob(f"{EV}/gpu-runs/*/cells/{ds}/n{n}/seed*/{arm}/cell.npz")):
                z=np.load(f)
                Zs=(z["X_support"]-mu)/sd; Zq=(z["X_query"]-mu)/sd; yq=z["y_query"]
                di=z["deletion_indices"]; r=z["deletion_margins"]-z["reordered_base_margins"]   # 32 x 50
                a=np.abs(r); dist=np.linalg.norm(Zs[:,None,:]-Zq[None,:,:],axis=2)       # n x 50
                rk=dist.argsort(0).argsort(0)/(n-1); dsamp=dist[di]; near=rk[di]<0.10
                R["rho"]+= [spearmanr(a[:,q],-dsamp[:,q])[0] for q in range(50)]
                for q in range(50):
                    if a[:,q].sum()>0 and near[:,q].any():
                        R["near"].append((a[near[:,q],q].sum()/a[:,q].sum())/near[:,q].mean())
                top=a.argmax(0); rows=di[top]
                ids=z["support_original_row_ids"]; pl=np.array([plab[rid[i]] for i in ids])
                R["atyp"]+=list(pl[rows]<0.5); R["atypb"].append(np.mean(pl<0.5))
                sgn=2*yq-1; R["help"]+=list(r[top,np.arange(50)]*sgn>0)
                R["acc"].append(np.mean((z["base_margins"]>0)==yq))
            print(f"{arm:3s} {n:4d}  {np.nanmean(R['rho']):+.3f}  {np.nanmean(R['near']):5.2f}   {np.mean(R['atyp']):.2f}({np.mean(R['atypb']):.2f})   {np.mean(R['help']):.2f}  {np.mean(R['acc']):.2f}")
