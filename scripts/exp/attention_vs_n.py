r"""Measure Mitra's maximum cross-row attention as context size increases.

Records attention by layer and fits log-log slopes of its maximum weight.
These measurements assess attention concentration only. Applying the
aggregation bound also requires its Lipschitz, representation, and
deletion-remainder assumptions; this diagnostic does not establish them."""
from __future__ import annotations
import argparse, json, warnings
warnings.filterwarnings("ignore")
import numpy as np
import torch
import torch.nn.functional as TF
from scripts.exp._loaders import get_loader
from influence_decay_mitra import (MitraClassifier, enable_deterministic, DET_KW)

ORIG = TF.scaled_dot_product_attention
CAP = {"on": False, "n_sup": None, "layers": {}}


def patched(q, k, v, attn_mask=None, dropout_p=0.0, *a, **kw):
    if not CAP["on"] or k.shape[-2] != CAP["n_sup"] or q.shape[-2] == k.shape[-2]:
        return ORIG(q, k, v, attn_mask, dropout_p, *a, **kw)
    d = q.shape[-1]
    w = (q @ k.transpose(-2, -1) / d**0.5).softmax(-1)
    idx = len(CAP["layers"])
    wa = w.detach().float()
    # y-channel is flattened batch element 0; heads averaged
    ych = wa[0].mean(0)
    CAP["layers"][idx] = dict(max_y=float(ych.max(-1).values.mean()),
                              max_allch=float(wa.mean(1).max(-1).values.mean()))
    return w @ v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", type=int, nargs="+", default=[64, 128, 256, 512, 1024])
    ap.add_argument("--dataset", default="higgs")
    ap.add_argument("--n-query", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="scripts/exp/attention_vs_n.json")
    a = ap.parse_args()
    enable_deterministic()
    ds = get_loader(a.dataset)()
    Xtr, ytr = ds.X_train.reset_index(drop=True), ds.y_train.reset_index(drop=True)
    Xte = ds.X_test.reset_index(drop=True)
    rows = []
    for n in a.ns:
        rng = np.random.default_rng(a.seed)
        si = rng.choice(len(Xtr), n, replace=False)
        clf = MitraClassifier(n_estimators=1, device="cpu", fine_tune=False,
                              verbose=False, **DET_KW)
        clf.fit(Xtr.iloc[si].values, ytr.iloc[si].values)
        CAP.update(on=True, n_sup=n, layers={})
        TF.scaled_dot_product_attention = patched
        clf.predict_proba(Xte.iloc[:a.n_query].values)
        TF.scaled_dot_product_attention = ORIG
        CAP["on"] = False
        L = CAP["layers"]
        last = max(L)
        rec = dict(n=n, uniform=1.0 / n,
                   max_y_last=L[last]["max_y"],
                   max_y_mean=float(np.mean([v["max_y"] for v in L.values()])),
                   max_y_peak=float(max(v["max_y"] for v in L.values())),
                   n_calls=len(L))
        rows.append(rec)
        print(f"n={n:5d} uniform={rec['uniform']:.5f} max_attn(y) last={rec['max_y_last']:.5f} "
              f"mean={rec['max_y_mean']:.5f} peak={rec['max_y_peak']:.5f} "
              f"ratio_to_uniform={rec['max_y_peak']/rec['uniform']:.1f}", flush=True)
        json.dump(rows, open(a.out, "w"), indent=2)
    x = np.log([r["n"] for r in rows])
    for key in ("max_y_last", "max_y_mean", "max_y_peak"):
        s = np.polyfit(x, np.log([r[key] for r in rows]), 1)[0]
        print(f"d log {key} / d log n = {s:+.3f}   (uniform would be -1.000)")
    print("\nProp-1 delta is n-independent only if max attention stays bounded "
          "away from 1; a slope near -1 means attention stays near-uniform and "
          "the class exclusion is safe.")


if __name__ == "__main__":
    main()
