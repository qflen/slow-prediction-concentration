"""Post hoc, disjoint higgs, 2000 fixed queries, 8 disjoint supports per n.
Drift D(n->2n): RMS over queries of the change in the support-averaged prediction between n and 2n,
noise-corrected: D^2 = mean_q[(mbar_2n - mbar_n)^2] - mean_q[(s_n^2 + s_2n^2)/8].
Spread S(n): RMS over queries of the across-support SD at n. Ratio D/S on both scales.
A fixed-capacity learner converges in mean, so D/S -> 0; an adaptive learner whose bias and
variance stay balanced keeps D/S of order one."""
import glob, json, numpy as np
R="<RUNS>"
lg=lambda p: np.log(np.clip(p,1e-6,1))-np.log(np.clip(1-p,1e-6,1))
pil=np.load(__file__.replace("drift_vs_spread.py","adaptive_pilot_probs.npz"))
def load(t):
    if t in ("rf","hgb_es"):
        return {n:pil[f"{t}_n{n}"] for n in [1024,2048,4096,8192,16384]}
    m=json.load(open(glob.glob(f"{R}/*_ap-acc-dh-{t}/metrics.json")[0]))
    return {r["n"]:np.array(r["probs"],float) for r in m}
print(f"{'model':9s} scale   D/S at n=1k->2k  2k->4k  4k->8k  8k->16k   mean")
for t in ["v25","v3","tabicl","tabfm","mitra","rf","hgb_es","xgb","knnsqrt","logreg"]:
    P=load(t); ns=sorted(n for n in P if n<=16384)
    for sc,f in (("prob",lambda a:a),("margin",lg)):
        out=[]
        for a,b in zip(ns[:-1],ns[1:]):
            A,B=f(P[a]),f(P[b]); ka,kb=A.shape[0],B.shape[0]
            sa,sb=A.var(0,ddof=1),B.var(0,ddof=1)
            d2=np.mean((B.mean(0)-A.mean(0))**2)-np.mean(sa/ka+sb/kb)
            out.append(np.sqrt(max(d2,0))/np.sqrt(np.mean(sa)))
        print(f"{t:9s} {sc:6s}  "+"  ".join(f"{x:6.2f}" for x in out)+"   "*(4-len(out))+f"   {np.mean(out):.2f}")
