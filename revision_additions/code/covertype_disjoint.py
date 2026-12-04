"""Second large-context dataset: disjoint covertype (binarised, OpenML 44121; 453,281 training rows).
Same protocol as the disjoint higgs runs: draw_disjoint_supports (seed base as in the paper), 24
supports per size, the first 50 test rows as fixed queries, one estimator, fp32. Added after the
specified experiments R1-R4, without a pre-specified criterion.
Usage: python covertype_disjoint.py --model v25|tabicl|logreg|knnsqrt|rf|hgb --ns ... --out f.npz"""
import argparse, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import make, ROOT  # noqa: E402
sys.path[:0] = [ROOT, f"{ROOT}/scripts/exp"]
from _loaders import get_loader  # noqa: E402
from _draws import draw_disjoint_supports, check_disjoint_capacity  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--ns", type=int, nargs="+", required=True)
ap.add_argument("--reps", type=int, default=24)
ap.add_argument("--device", default="mps")
ap.add_argument("--out", required=True)
a = ap.parse_args()
ds = get_loader("covertype_b")()
Xtr = ds.X_train.reset_index(drop=True); cols = Xtr.columns
Xtr = Xtr.values.astype(float); ytr = ds.y_train.reset_index(drop=True).values.astype(int)
Xte = ds.X_test.reset_index(drop=True).values.astype(float); yte = ds.y_test.reset_index(drop=True).values.astype(int)
Xq = Xte[:50]; Xacc, yacc = Xte[50:2050], yte[50:2050]
check_disjoint_capacity(len(Xtr), a.ns, a.reps)
if a.model == "knnsqrt":
    from variance_vs_n import make_classical_model
    def margin(Xs, ys, Xqq):
        p = make_classical_model("knnsqrt", 0, None, len(ys)).fit(Xs, ys).predict_proba(Xqq)[:, 1]
        return None, p
elif a.model == "hgb":
    from sklearn.ensemble import HistGradientBoostingClassifier
    def margin(Xs, ys, Xqq):
        m = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=3000, early_stopping=True, validation_fraction=0.15,
                                           n_iter_no_change=50, random_state=0).fit(Xs, ys)
        return None, m.predict_proba(Xqq)[:, 1]
else:
    margin, _ = make(a.model, a.device, cols)
out = {"ns": np.array(a.ns)}
t0 = time.time()
for n in a.ns:
    sis = draw_disjoint_supports(ytr, n, a.reps)
    P, V, A = [], [], []
    for si in sis:
        si = np.asarray(si)
        XX = np.vstack([Xq, Xacc])
        _, p = margin(Xtr[si], ytr[si], XX)
        P.append(p[:50]); A.append(np.mean((p[50:] > 0.5) == yacc))
        if a.model == "rf":
            V.append(margin.last_var[:50])
    out[f"p_n{n}"] = np.array(P); out[f"acc_n{n}"] = np.array(A); out[f"si_n{n}"] = np.array([np.asarray(s) for s in sis])
    if V:
        out[f"v_n{n}"] = np.array(V)
    np.savez_compressed(a.out, **out)
    print(f"[{a.model}] covertype n={n} {time.time()-t0:.0f}s acc={np.mean(A):.3f}", flush=True)
print("complete", flush=True)
