r"""One-shot check: the state-dict override actually changes Mitra's predictions.

Run before any shuffled-trunk arm. Compares margins on a fixed (support, query)
pair between the HF checkpoint and the override weights, in the SAME process
order (trained first, then patch, then shuffled). Exits 1 if they agree too
closely, which is the k3b/k3 v1 silent-ignore failure mode.
"""
from __future__ import annotations
import sys, warnings
warnings.filterwarnings("ignore")
import numpy as np
from ticp.data.loaders import load_higgs_binary
from influence_decay_mitra import (MitraClassifier, enable_deterministic, DET_KW,
                                   enable_state_dict_override)

EPS = 1e-12

def margins(clf, Xs, ys, Xq):
    clf.fit(Xs, ys)
    p = np.clip(clf.predict_proba(Xq), EPS, 1.0)
    return np.log(p[:, 1]) - np.log(p[:, 0])

path = sys.argv[1] if len(sys.argv) > 1 else "scripts/exp/mitra_shuffled_trunk.safetensors"
enable_deterministic()
ds = load_higgs_binary()
Xtr, ytr = ds.X_train.reset_index(drop=True), ds.y_train.reset_index(drop=True)
rng = np.random.default_rng(0)
si = rng.choice(len(Xtr), 64, replace=False)
Xs, ys = Xtr.iloc[si].reset_index(drop=True).values, ytr.iloc[si].reset_index(drop=True).values
Xq = ds.X_test.iloc[:32].reset_index(drop=True).values

m_trained = margins(MitraClassifier(n_estimators=1, device="cpu", fine_tune=False,
                                    verbose=False, **DET_KW), Xs, ys, Xq)
enable_state_dict_override(path)
m_shuf = margins(MitraClassifier(n_estimators=1, device="cpu", fine_tune=False,
                                 verbose=False, **DET_KW), Xs, ys, Xq)
d = float(np.abs(m_trained - m_shuf).max())
corr = float(np.corrcoef(m_trained, m_shuf)[0, 1])
print(f"max|dm trained vs shuffled|={d:.4f}  corr={corr:.3f}")
if d < 0.05:
    print("FAIL: override did not change predictions (silent-ignore bug)")
    sys.exit(1)
print("OK: shuffled weights are live")
