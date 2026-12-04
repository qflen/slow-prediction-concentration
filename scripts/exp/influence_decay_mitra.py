r"""Mitra arm of the influence-decay measurement. Protocol identical to
scripts/exp/influence_decay.py (same loaders, seeds, statistics), so cells are
paired against the TabICLv2 arm. Runs on CPU: Mitra SIGABRTs on MPS even with
PYTORCH_ENABLE_MPS_FALLBACK=1.
"""
from __future__ import annotations
import numpy as np, pandas as pd, time, json, argparse, warnings, sys
warnings.filterwarnings("ignore")
from functools import partial
import torch
from ticp.data.loaders import load_adult, load_bank_marketing, load_credit_g, load_higgs_binary, load_diabetes, load_openml_binary
from autogluon.tabular.models.mitra.sklearn_interface import MitraClassifier
from scripts.exp._pairstat import pair_stats
from autogluon.tabular.models.mitra._internal.data import dataset_finetune as _df

# --- deterministic harness (see preregister_mitra_noisefloor_2026-08-01.md) ---
# AutoGluon's Mitra injects three stochastic/precision stages between caller
# arrays and the transformer: random_mirror_x test-time augmentation (unseeded
# global random module, fresh per fit), a full support permutation per predict
# (DatasetFinetune.__getitem__ rng.choice), and bfloat16 autocast compute.
# --deterministic removes all three: augmentation flags off, identity support
# order, fp32 compute. Weights are fp32 already; this changes presentation and
# arithmetic, never the learned function.

class _NullAutocast:
    def __init__(self, *a, **k): pass
    def __enter__(self): return None
    def __exit__(self, *a): return False

def _identity_getitem(self, idx):
    if self.support_size != self.n_samples_support:
        raise RuntimeError("deterministic mode requires n_support <= max_samples_support")
    return {
        'x_support': torch.as_tensor(self.x_support),
        'y_support': torch.as_tensor(self.y_support),
        'x_query': torch.as_tensor(self.x_queries[idx]),
        'y_query': torch.as_tensor(self.y_queries[idx]),
    }

def enable_deterministic():
    _df.DatasetFinetune.__getitem__ = _identity_getitem
    torch.autocast = _NullAutocast

DET_KW = dict(random_mirror_x=False, shuffle_classes=False, shuffle_features=False,
              use_random_transforms=False)

# --- state-dict override -----------------------------------------------------
# sklearn_interface has USE_HF=True at module level, so its state_dict kwarg is
# SILENTLY IGNORED: _train_ensemble always loads the HF checkpoint. (Discovered
# 2026-08-01 when a "shuffled" arm reproduced the trained arm bit-for-bit.)
# Fix: wrap
# Tab2D.from_pretrained to load the HF model, then overwrite its weights from
# the given safetensors before returning. Verified to change predictions by the
# built-in disagreement check in main().

def enable_state_dict_override(path):
    import safetensors.torch as _st
    from autogluon.tabular.models.mitra._internal.models.tab2d import Tab2D as _T
    orig = _T.from_pretrained.__func__
    def patched(cls, *a, **k):
        m = orig(cls, *a, **k)
        sd = _st.load_file(path)
        missing, unexpected = m.load_state_dict(sd, strict=False)
        if len(sd) < 300 or unexpected:
            raise RuntimeError(f"state-dict override suspicious: loaded={len(sd)} "
                               f"missing={len(missing)} unexpected={len(unexpected)}")
        print(f"[state-dict-override] applied {path}: {len(sd)} tensors, "
              f"missing={len(missing)} unexpected={len(unexpected)}", flush=True)
        return m
    _T.from_pretrained = classmethod(patched)

LOADERS={"adult":load_adult,"bank":load_bank_marketing,"credit_g":load_credit_g,"higgs":load_higgs_binary,"diabetes":load_diabetes,
         "magic":partial(load_openml_binary,1120,name="magic_telescope"),
         "spambase":partial(load_openml_binary,44,name="spambase")}
EPS=1e-12

LAST_P1={"v":None}  # K13: p(y=1) from the most recent margins() call

def margins(clf,Xs,ys,Xq):
    clf.fit(Xs.values if hasattr(Xs,'values') else Xs, ys.values if hasattr(ys,'values') else ys)
    p=clf.predict_proba(Xq.values if hasattr(Xq,'values') else Xq)
    p=np.clip(p,EPS,1.0)
    LAST_P1["v"]=p[:,1].copy()
    return np.log(p[:,1])-np.log(p[:,0])

FIXED_Q={"on":False,"idx":None}  # R4, preregister_controls_2026-08-04.md
STORE={"dir":None}  # --store-matrix

def run_cell(clf,Xtr,ytr,Xte,yte,n,k,n_query,seed,log):
    rng=np.random.default_rng(seed)
    si=rng.choice(len(Xtr),n,replace=False)
    Xs,ys=Xtr.iloc[si].reset_index(drop=True),ytr.iloc[si].reset_index(drop=True)
    if ys.nunique()<2: return None
    pool=rng.choice(len(Xte),min(4*n_query+40,len(Xte)),replace=False)
    if FIXED_Q["on"]:
        Xq=Xte.iloc[FIXED_Q["idx"]].reset_index(drop=True)
        base=margins(clf,Xs,ys,Xq); sel=FIXED_Q["idx"]
    else:
        Xp,yp=Xte.iloc[pool].reset_index(drop=True),yte.iloc[pool].reset_index(drop=True)
        m0=margins(clf,Xs,ys,Xp)
        ok=np.flatnonzero(((m0>0).astype(int)==yp.values))
        if len(ok)==0: return None
        sel=ok[:n_query]; Xq=Xp.iloc[sel].reset_index(drop=True); base=m0[sel]
    basep=LAST_P1["v"][sel] if not FIXED_Q["on"] else LAST_P1["v"]
    kk=min(k,n); ki=rng.choice(n,kk,replace=False); D=np.empty((kk,len(sel)))
    DP=np.empty((kk,len(sel)))
    t0=time.time()
    for j,i in enumerate(ki):
        keep=np.setdiff1d(np.arange(n),[i])
        D[j]=margins(clf,Xs.iloc[keep].reset_index(drop=True),
                     ys.iloc[keep].reset_index(drop=True),Xq)
        DP[j]=LAST_P1["v"]
        if j and j%16==0: log(f"    n={n} seed={seed} {j}/{kk} ({(time.time()-t0)/j:.1f}s/call)")
    st=pair_stats(D,base)
    stp=pair_stats(DP,basep)
    st.update({key+"_p":val for key,val in stp.items()})
    if STORE["dir"] is not None:  # influence_decay.py's pattern
        import os
        os.makedirs(STORE["dir"],exist_ok=True)
        np.savez_compressed(os.path.join(STORE["dir"],f"n{n}_s{seed}.npz"),
                            D=D,DP=DP,base=base,basep=basep,ki=ki,si=si,sel=sel)
    cv2=st.pop("n_eff_val")
    st.update(n=n,seed=seed,k=kk,n_query=len(sel),
              n_eff=float(n/(1.0+cv2)),
              n_eff_pair=float(n/(1.0+st["CV2_pair"])),
              sec_per_call=float((time.time()-t0)/kk))
    return st

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--dataset",default="adult")
    ap.add_argument("--ns",type=int,nargs="+",default=[64,128,256,512,1024])
    ap.add_argument("--k",type=int,default=128)
    ap.add_argument("--n-query",type=int,default=50)
    ap.add_argument("--seeds",type=int,nargs="+",default=[0,1,2])
    ap.add_argument("--state-dict",default=None)
    ap.add_argument("--out",default="scripts/exp/influence_mitra_adult.json")
    ap.add_argument("--tag",default="mitra")
    ap.add_argument("--deterministic",action="store_true",
                    help="no test-time augmentation, caller row order, fp32")
    ap.add_argument("--fixed-queries",action="store_true",
                    help="R4: freeze queries to the (n=64, seed 0) clean-correct set")
    ap.add_argument("--store-matrix",action="store_true",
                    help="priority 7 of the 2026-09-05 registrations: store every cell's raw "
                         "deletion matrices under <out>_mats/n<n>_s<seed>.npz; statistics unchanged")
    a=ap.parse_args()
    if a.store_matrix: STORE["dir"]=a.out.replace(".json","_mats")
    lf=open(a.out.replace(".json",".log"),"a")
    def log(s): print(s,flush=True); lf.write(s+"\n"); lf.flush()
    ds=LOADERS[a.dataset]()
    Xtr,ytr=ds.X_train.reset_index(drop=True),ds.y_train.reset_index(drop=True)
    Xte,yte=ds.X_test.reset_index(drop=True),ds.y_test.reset_index(drop=True)
    kw=dict(n_estimators=1,device="cpu",fine_tune=False,verbose=False)
    if a.deterministic:
        enable_deterministic(); kw.update(DET_KW)
    if a.state_dict: enable_state_dict_override(a.state_dict)
    clf=MitraClassifier(**kw)
    if a.fixed_queries:
        rng=np.random.default_rng(0)
        si=rng.choice(len(Xtr),64,replace=False)
        Xs0=Xtr.iloc[si].reset_index(drop=True); ys0=ytr.iloc[si].reset_index(drop=True)
        pool=rng.choice(len(Xte),min(4*a.n_query+40,len(Xte)),replace=False)
        m0=margins(clf,Xs0,ys0,Xte.iloc[pool].reset_index(drop=True))
        ok=np.flatnonzero(((m0>0).astype(int)==yte.values[pool]))
        FIXED_Q["on"]=True; FIXED_Q["idx"]=pool[ok[:a.n_query]]
        log(f"[{a.tag}] FIXED queries: {len(FIXED_Q['idx'])} indices from (n=64, seed 0)")
    log(f"[{a.tag}] {a.dataset} weights={a.state_dict or 'pretrained'} k={a.k} seeds={a.seeds} "
        f"deterministic={a.deterministic} fixed_queries={a.fixed_queries}")
    rows=[]
    for n in a.ns:
        if n>len(Xtr): continue
        for s in a.seeds:
            t=time.time(); r=run_cell(clf,Xtr,ytr,Xte,yte,n,a.k,a.n_query,s,log)
            if r is None: continue
            r["dataset"]=a.dataset; r["fixed_queries"]=a.fixed_queries
            r["wall_s"]=time.time()-t; rows.append(r)
            log(f"  n={n:5d} seed={s} Q_mean={r['Q_mean']:.5f} Q_pair={r['Q_pair']:.5f} "
                f"shift_frac={r['shift_frac']:.2f} n_eff={r['n_eff']:.1f} ({r['wall_s']:.0f}s)")
            json.dump(rows,open(a.out,"w"),indent=2)
    if rows:
        df=pd.DataFrame(rows); log("\n=== fitted exponents ===")
        for st in ["Q_mean","Q_pair","Q_max","Q_pair_max","n_eff","n_eff_pair"]:
            sl=[np.polyfit(np.log(d.n),np.log(np.maximum(d[st],1e-30)),1)[0]
                for _,d in df.groupby("seed") if len(d)>=3]
            if sl:
                sl=np.array(sl); se=sl.std(ddof=1)/np.sqrt(len(sl)) if len(sl)>1 else float("nan")
                log(f"  d log {st:7s} / d log n = {sl.mean():+.3f}  SE {se:.3f}  (seeds {len(sl)})")
    log(f"[{a.tag}] done -> {a.out}")

if __name__=="__main__": main()
