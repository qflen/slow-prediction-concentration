r"""Compare the TabPFN fingerprint column across numerical environments.

Records the training-side fingerprint column for v2.5 with one estimator,
CPU, fp32, and random_state=0. Uses the HIGGS support drawn by the original
diagnostic: n=256, default_rng(0). The NPZ includes support indices;
--compare checks that indices match before reporting fingerprint differences.

    python scripts/exp/rh_fingerprint_rows.py --out fp_reference.npz
    python scripts/exp/rh_fingerprint_rows.py --out fp_comparison.npz --compare fp_reference.npz"""
import argparse, json, platform, sys, warnings
import numpy as np, torch
warnings.filterwarnings("ignore")
from tabpfn import TabPFNClassifier
from tabpfn.preprocessing.steps import add_fingerprint_features_step as F
from scripts.exp._loaders import get_loader

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--compare", default=None)
ap.add_argument("--dataset", default="higgs")
ap.add_argument("--n", type=int, default=256)
ap.add_argument("--ckpt", default="tabpfn-v2.5-classifier-v2.5_default.ckpt")
a = ap.parse_args()

REC = {"train": None, "calls": 0}
_orig = F.AddFingerprintFeaturesStep._transform

def _rec(self, X, *, is_test=False):
    out = _orig(self, X, is_test=is_test)
    if not is_test:
        REC["train"] = np.asarray(out[1]).ravel().copy(); REC["calls"] += 1
    return out

F.AddFingerprintFeaturesStep._transform = _rec

ds = get_loader(a.dataset)()
Xtr, ytr = ds.X_train.values, ds.y_train.values
Xq = ds.X_test.values[:4]
si = np.random.default_rng(0).choice(len(Xtr), a.n, replace=False)
Xs, ys = Xtr[si], ytr[si]

def fingerprints():
    clf = TabPFNClassifier(model_path=a.ckpt, n_estimators=1, device="cpu", random_state=0,
                           inference_precision=torch.float32, ignore_pretraining_limits=True)
    clf.fit(Xs, ys); clf.predict_proba(Xq)
    return REC["train"].copy()

fp1 = fingerprints(); fp2 = fingerprints()
same_machine_repeat = float(np.mean(fp1 == fp2))
print(f"rows {len(fp1)}; dtype {fp1.dtype}; repeat on this machine identical fraction {same_machine_repeat:.4f} (expect 1.0)")
xs = np.asarray(Xs, dtype=np.float64)
np.savez(a.out, fp=fp1, si=si, x_sha=np.frombuffer(__import__('hashlib').sha256(xs.tobytes()).digest(), dtype=np.uint8),
         host=np.array([platform.platform()]), torch=np.array([torch.__version__]))
print(f"wrote {a.out}")
if a.compare:
    o = np.load(a.compare, allow_pickle=False)
    assert np.array_equal(o["si"], si), "support indices differ; not the same support"
    same_x = bool(np.array_equal(o["x_sha"], np.load(a.out)["x_sha"]))
    diff = fp1 != o["fp"]
    print(f"raw support bytes identical across machines: {same_x}")
    print(f"fingerprint rows differing from the other machine: {int(diff.sum())} of {len(fp1)} "
          f"(fraction {float(diff.mean()):.4f}); max |delta| {float(np.max(np.abs(fp1 - o['fp']))):.3e}")
    json.dump(dict(dataset=a.dataset, n=a.n, ckpt=a.ckpt, rows=int(len(fp1)), differing=int(diff.sum()),
                   fraction=float(diff.mean()), raw_support_identical=same_x,
                   repeat_identical_fraction=same_machine_repeat,
                   this=platform.platform(), other=str(o["host"][0])),
              open(a.out.replace(".npz", "_compare.json"), "w"), indent=1)
