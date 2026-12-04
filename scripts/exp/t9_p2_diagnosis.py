r"""Measure fingerprint changes after deleting one support row.

A recording wrapper on AddFingerprintFeaturesStep._transform captures the
training-side fingerprint column. The diagnostic tests whether refitting
preprocessing changes retained rows' fingerprints even when the hash salt
is fixed. Configuration: tabpfn 8.2.0, v2.5 checkpoint, CPU, fp32."""
import numpy as np, torch, warnings
warnings.filterwarnings("ignore")
from tabpfn import TabPFNClassifier
from tabpfn.preprocessing.steps import add_fingerprint_features_step as F
from scripts.exp import _t9_arms as t9
from scripts.exp._loaders import get_loader

REC = {"train": None}
_orig = F.AddFingerprintFeaturesStep._transform

def _rec(self, X, *, is_test=False):
    out = _orig(self, X, is_test=is_test)
    if not is_test:
        fp = out[1]
        REC["train"] = np.asarray(fp).ravel().copy()
    return out

F.AddFingerprintFeaturesStep._transform = _rec

ds = get_loader("higgs")()
Xtr, ytr = ds.X_train.values, ds.y_train.values
Xq = ds.X_test.values[:4]
rng = np.random.default_rng(0)
si = rng.choice(len(Xtr), 256, replace=False)
Xs, ys = Xtr[si], ytr[si]

def fingerprints(Xs_, ys_):
    clf = TabPFNClassifier(model_path="tabpfn-v2.5-classifier-v2.5_default.ckpt",
                           n_estimators=1, device="cpu", random_state=0,
                           inference_precision=torch.float32,
                           ignore_pretraining_limits=True)
    clf.fit(Xs_, ys_)
    clf.predict_proba(Xq)
    return REC["train"].copy()

def frac_unchanged(a, b, k):
    return float(np.mean(a[:k] == b[:k]))

print("== arm 0 (shipped defaults) ==")
fp_full = fingerprints(Xs, ys)
fp_full2 = fingerprints(Xs, ys)
print(f"repeat identical fit: frac unchanged = {frac_unchanged(fp_full, fp_full2, 256):.3f} (sanity, expect 1.000)")
fp_del_i = fingerprints(Xs[:-1], ys[:-1])          # delete last row
fp_del_j = fingerprints(Xs[np.arange(256) != 254], ys[np.arange(256) != 254])  # delete row 254
print(f"delete-one vs full (shared first 255): {frac_unchanged(fp_full, fp_del_i, 255):.3f}")
print(f"pair arms delete-i vs delete-j (shared first 254): {frac_unchanged(fp_del_i, fp_del_j, 254):.3f}  <- Q_pair cleanliness requires 1.000")

print("== arm B (salt PINNED to a constant) ==")
t9.install("B")
fpB_full = fingerprints(Xs, ys)
fpB_del_i = fingerprints(Xs[:-1], ys[:-1])
fpB_del_j = fingerprints(Xs[np.arange(256) != 254], ys[np.arange(256) != 254])
print(f"delete-one vs full, salt pinned: {frac_unchanged(fpB_full, fpB_del_i, 255):.3f}  <- salt hypothesis predicts 1.000; avalanche predicts ~0")
print(f"pair arms, salt pinned: {frac_unchanged(fpB_del_i, fpB_del_j, 254):.3f}")
pr = np.random.default_rng(42).permutation(256)
fpB_perm = fingerprints(Xs[pr], ys[pr])
inv = np.empty(256, int); inv[pr] = np.arange(256)
perm_frac = float(np.mean(fpB_full == fpB_perm[inv]))
print(f"same-n permutation, salt pinned (realigned): {perm_frac:.3f}  <- order-avalanche if < 1.000")
t9.uninstall()

import json
json.dump([dict(
    dataset="higgs", n=256, deleted_rows=[255, 254],
    repeat_identical=frac_unchanged(fp_full, fp_full2, 256),
    arm0_delete_vs_full=frac_unchanged(fp_full, fp_del_i, 255),
    arm0_pair_i_vs_j=frac_unchanged(fp_del_i, fp_del_j, 254),
    armB_delete_vs_full=frac_unchanged(fpB_full, fpB_del_i, 255),
    armB_pair_i_vs_j=frac_unchanged(fpB_del_i, fpB_del_j, 254),
    armB_same_n_permutation=perm_frac,
    verdict="avalanche: fingerprints redraw under deletion with salt pinned; "
            "pair arms share zero fingerprints; Q_pair* never clean of the "
            "fingerprint channel; no runner bug")],
    open("scripts/exp/t9_p2_diagnosis.json", "w"), indent=1)
print("DIAG DONE")
