r"""Estimate extended-context inference time on synthetic random inputs.

Times fit and predict_proba with the configuration in k10b_tabpfn.py,
then estimates costs for preregister_c5_extwindow_2026-08-11.md. The probe
uses standard-normal features rather than the study datasets. Timings are
resource estimates, not measurements of prediction spread or influence."""
from __future__ import annotations
import argparse, json, time
import numpy as np
import torch
from tabpfn import TabPFNClassifier

DEFAULT_CKPT = "tabpfn-v2.5-classifier-v2.5_default.ckpt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ns", type=int, nargs="+", default=[1024, 2048, 4096, 8192])
    ap.add_argument("--n-features", type=int, nargs="+", default=[28, 10],
                    help="higgs has 28 features, magic 10")
    ap.add_argument("--n-query", type=int, default=50)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--calls", type=int, default=2)
    ap.add_argument("--out", default="scripts/exp/c5_price_probe.json")
    a = ap.parse_args()

    clf = TabPFNClassifier(model_path=a.ckpt, n_estimators=1, device=a.device,
                           random_state=0, inference_precision=torch.float32,
                           ignore_pretraining_limits=True)
    rng = np.random.default_rng(123)
    rows = []
    # warmup (compile/cache paths) on a tiny blob
    Xw = rng.standard_normal((64, a.n_features[0]))
    yw = np.arange(64) % 2
    clf.fit(Xw, yw); clf.predict_proba(rng.standard_normal((a.n_query, a.n_features[0])))
    for f in a.n_features:
        for n in a.ns:
            X = rng.standard_normal((n, f))
            y = (np.arange(n) % 2).astype(int)
            Xq = rng.standard_normal((a.n_query, f))
            ts = []
            for _ in range(a.calls):
                t0 = time.time()
                clf.fit(X, y)
                clf.predict_proba(Xq)
                ts.append(time.time() - t0)
            sec = float(np.median(ts))
            rows.append(dict(n=n, n_features=f, sec_per_call=sec,
                             cell_R48=sec * 56, cell_R24=sec * 32))
            print(f"n={n:5d} f={f:3d} {sec:6.2f} s/call  "
                  f"cell(R=48+8fl)={sec*56/60:6.1f} min  "
                  f"cell(R=24+8fl)={sec*32/60:6.1f} min", flush=True)
            json.dump(rows, open(a.out, "w"), indent=1)
    for f in a.n_features:
        sub = {r["n"]: r for r in rows if r["n_features"] == f}
        ext48 = sum(sub[n]["cell_R48"] for n in sub if n >= 2048)
        ext24 = sum(sub[n]["cell_R24"] for n in sub if n >= 2048)
        print(f"f={f}: extension cells (n>=2048) at R=48: {ext48/60:.1f} min; "
              f"at R=24: {ext24/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
