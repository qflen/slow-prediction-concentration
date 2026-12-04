r"""Compare deletion schemes to assess support-position effects in TabPFN.

Scheme A deletes row i in place, shifting later rows. Scheme B moves row i
to the end before the base prediction, then deletes it; retained rows keep
their positions between base and deletion calls. The difference between
schemes is a diagnostic, not an isolated causal estimate of row shifting.
Pilot configuration: HIGGS, n=256, one seed, 20 queries, k=16."""
import sys, json, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "scripts/exp"); sys.path.insert(0, ".")
import numpy as np
import influence_decay_tabpfn as T
from scripts.exp._loaders import get_loader

ds = get_loader("higgs")()
Xtr, ytr = ds.X_train.values, ds.y_train.values
Xte, yte = ds.X_test.values, ds.y_test.values
rng = np.random.default_rng(0)
n = 256
si = rng.choice(len(Xtr), n, replace=False)
Xs, ys = Xtr[si], ytr[si]
clf = T.build(T.DEFAULT_CKPT, "cpu")
pool = rng.choice(len(Xte), 120, replace=False)
m0 = T.margins(clf, Xs, ys, Xte[pool])
ok = np.flatnonzero((m0 > 0).astype(int) == yte[pool])
sel = pool[ok[:20]]
Xq = Xte[sel]
baseA = T.margins(clf, Xs, ys, Xq)
ki = rng.choice(n, 16, replace=False)
dA, dB, rows = [], [], []
for i in ki:
    keep = np.setdiff1d(np.arange(n), [i])
    mdel = T.margins(clf, Xs[keep], ys[keep], Xq)      # shared deleted call
    a = np.abs(mdel - baseA)                            # scheme A
    order_end = np.concatenate([keep, [i]])
    baseB = T.margins(clf, Xs[order_end], ys[order_end], Xq)
    b = np.abs(mdel - baseB)                            # scheme B
    dA.append(a); dB.append(b)
    rows.append(dict(i=int(i), dA=float(a.mean()), dB=float(b.mean())))
    print(f"row {i:3d}: dA={a.mean():.4f} dB={b.mean():.4f}", flush=True)
dA, dB = np.array(dA), np.array(dB)
res = dict(n=n, k=16, n_query=20, pilot=True,
           Q_mean_A=float(dA.mean()), Q_mean_B=float(dB.mean()),
           mean_abs_diff=float(np.abs(dA - dB).mean()),
           ratio_B_over_A=float(dB.mean() / dA.mean()), rows=rows)
json.dump(res, open("scripts/exp/tabpfn_delscheme_probe.json", "w"), indent=2)
print(f"\nQ_mean scheme A={res['Q_mean_A']:.4f}  scheme B={res['Q_mean_B']:.4f}  "
      f"B/A={res['ratio_B_over_A']:.3f}  mean|dA-dB|={res['mean_abs_diff']:.4f}")
print("If B/A near 1 and |dA-dB| << Q_mean: suffix-shift artifact negligible.")
