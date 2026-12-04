"""Disjoint covertype: spread slopes (support x query bootstrap), split-half drift/spread, accuracy,
paired slope differences against logistic regression, boosting and the forest. Same estimators as R2.
Writes results/cov_scored.json and tables/tab_cov.tex (argument: tables dir)."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import spread_of, rf_spread, slope, drift_ratio, RES

TAB = sys.argv[1]
rng = np.random.default_rng(11)
models = ["v25", "tabicl", "rf", "knnsqrt", "hgb", "logreg"]
lab = {"v25": "TabPFN v2.5", "tabicl": "TabICLv2", "rf": "random forest (MC-corrected)", "knnsqrt": "$\\sqrt n$-NN",
       "hgb": "boosting, early stop", "logreg": "logistic regression"}
P, V, A = {}, {}, {}
for m in models:
    f = os.path.join(RES, f"cov_{m}.npz")
    if not os.path.exists(f):
        continue
    z = dict(np.load(f))
    g = os.path.join(RES, f"cov_{m}_16k.npz")
    if os.path.exists(g):
        z16 = np.load(g)
        if "p_n16384" in z16.files:
            for k in z16.files:
                if k != "ns":
                    z[k] = z16[k]
    ns = sorted(int(k.split("_n")[1]) for k in z if k.startswith("p_n"))
    P[m] = {n: z[f"p_n{n}"] for n in ns}
    A[m] = {n: float(np.mean(z[f"acc_n{n}"])) for n in ns}
    if m == "rf":
        V[m] = {n: z[f"v_n{n}"] for n in ns}
full_models = [m for m in P if 16384 in P[m]]
common = sorted(set.intersection(*[set(P[m]) for m in full_models]))
small = [1024, 2048, 4096]
print("full window", common, "models", full_models, "| short window", small, "for all")
def sp(m, n, qi=None, si=None):
    p = P[m][n]; p = p if si is None else p[si]; p = p if qi is None else p[:, qi]
    if m == "rf":
        v = V[m][n]; v = v if si is None else v[si]; v = v if qi is None else v[:, qi]
        return rf_spread(p, v)
    return spread_of(p)
def window(ns, ms):
    full = {m: slope(ns, [sp(m, n) for n in ns]) for m in ms}
    boots = []
    for _ in range(1000):
        qi = rng.integers(0, 50, 50); si = {n: rng.integers(0, 24, 24) for n in ns}
        boots.append({m: slope(ns, [sp(m, n, qi, si[n]) for n in ns]) for m in ms})
    ci = {m: np.percentile([b[m] for b in boots], [2.5, 97.5]).tolist() for m in ms}
    diffs = {f"{r}-{t}": np.percentile([b[r] - b[t] for b in boots], [2.5, 97.5]).tolist()
             for t in ("v25", "tabicl") if t in ms for r in ("logreg", "hgb", "rf") if r in ms}
    dr = {m: drift_ratio({n: P[m][n] for n in ns}, rng) for m in ms}
    return full, ci, diffs, dr
full, ci, diffs, dr = window(common, full_models)
sfull, sci, sdiffs, sdr = window(small, list(P))
out = dict(sizes=common, slope=full, slope_ci=ci, diff_ci=diffs, drift=dr,
           short=dict(sizes=small, slope=sfull, slope_ci=sci, diff_ci=sdiffs, drift=sdr),
           acc_largest={m: A[m][common[-1]] for m in full_models}, acc=A)
json.dump(out, open(os.path.join(RES, "cov_scored.json"), "w"), indent=1)
for m in full_models:
    print(f"{m:8s} 1k-16k slope {full[m]:+.3f} [{ci[m][0]:+.3f},{ci[m][1]:+.3f}] drift {dr[m]:.2f} acc@16k {A[m][common[-1]]:.3f}")
for k, v in diffs.items():
    print("diff 1k-16k", k, [round(x, 3) for x in v])
for m in P:
    print(f"{m:8s} 1k-4k  slope {sfull[m]:+.3f} [{sci[m][0]:+.3f},{sci[m][1]:+.3f}] drift {sdr[m]:.2f} acc@4096 {A[m][4096]:.3f}")
for k, v in sdiffs.items():
    print("diff 1k-4k", k, [round(x, 3) for x in v])
def cell(m):
    a = f"${full[m]:+.2f}$ & $[{ci[m][0]:+.2f}, {ci[m][1]:+.2f}]$ & ${dr[m]:.2f}$ & ${A[m][common[-1]]:.3f}$" if m in full else "-- & -- & -- & --"
    b = f"${sfull[m]:+.2f}$ & $[{sci[m][0]:+.2f}, {sci[m][1]:+.2f}]$ & ${A[m][4096]:.3f}$"
    return a + " & " + b
rows = [f"{lab[m]} & " + cell(m) + " \\\\" for m in models if m in P]
tex = r"""\begin{table}[h]\centering\scriptsize
\caption{Disjoint covertype (binarised; 453{,}281 training rows), 24 disjoint supports per
size, the first 50 test rows as queries. Left: $%s$--$%s$ rows; TabICLv2 was measured to
$4096$ rows only. Right: $1024$--$4096$ rows for every learner. Slope intervals resample
queries and supports (1000 resamples). Drift/spread uses the split-half estimator. Accuracy is
the mean over supports on 2000 further test rows, at the largest size of each window.}
\label{tab:cov}
\resizebox{\linewidth}{!}{%%
\begin{tabular}{l cccc ccc}
\toprule
& \multicolumn{4}{c}{$%s$--$%s$ rows} & \multicolumn{3}{c}{$1024$--$4096$ rows}\\
\cmidrule(lr){2-5}\cmidrule(lr){6-8}
Model & slope & 95\%% interval & drift/spread & accuracy & slope & 95\%% interval & accuracy\\
\midrule
""" % tuple((f"{v:,}".replace(",", "{,}") if v >= 10000 else str(v)) for v in (common[0], common[-1], common[0], common[-1])) + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
open(os.path.join(TAB, "tab_cov.tex"), "w").write(tex)
