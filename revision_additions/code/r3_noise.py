"""R3 (preregister_rebuttal_2026-11-06.md): label-noise injection.

  part spread   : per dataset, n in {128,256,512,1024}, r = 0..23, rho in {0,0.1,0.2}; probabilities on
                  the first 200 test rows (true labels); RF-MC also stores between-tree variance.
  part influence: magic and pol, n = 256, rho = 0.1, r = 0..5; delete the 26 flipped rows and the
                  26 unflipped rows at permutation positions 26..51; first 50 test rows as queries;
                  position-clean base call for order-sensitive TabPFN.
Usage: python r3_noise.py --part spread|influence --model v25|v25A|tabicl|rf|logreg --datasets ... --out f.npz
"""
import argparse, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import make, draw_support, flips, ROOT  # noqa: E402
sys.path[:0] = [ROOT, f"{ROOT}/scripts/exp"]
from _loaders import get_loader  # noqa: E402

RHOS = (0.0, 0.1, 0.2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["spread", "influence"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {}
    for dsn in a.datasets:
        ds = get_loader(dsn)()
        Xtr = ds.X_train.reset_index(drop=True); cols = Xtr.columns
        Xtr = Xtr.values.astype(float); ytr = ds.y_train.reset_index(drop=True).values.astype(int)
        Xte = ds.X_test.reset_index(drop=True).values.astype(float)
        margin, order_sensitive = make(a.model, a.device, cols)
        t0 = time.time()
        if a.part == "spread":
            Xq = Xte[:200]
            for n in (128, 256, 512, 1024):
                P = np.full((len(RHOS), 24, 200), np.nan); V = np.full_like(P, np.nan)
                for r in range(24):
                    si = draw_support(ytr, n, r)
                    for k, rho in enumerate(RHOS):
                        f, _ = flips(n, r, rho)
                        ys = ytr[si].copy(); ys[f] = 1 - ys[f]
                        if len(np.unique(ys)) < 2:
                            continue
                        _, p = margin(Xtr[si], ys, Xq); P[k, r] = p
                        if a.model == "rf":
                            V[k, r] = margin.last_var
                out[f"{dsn}_n{n}_p"] = P
                if a.model == "rf":
                    out[f"{dsn}_n{n}_v"] = V
                print(f"[{a.model}] {dsn} n={n} {time.time()-t0:.0f}s", flush=True)
                np.savez_compressed(a.out, **out)
        else:
            Xq = Xte[:50]; n = 256
            for r in range(6):
                si = draw_support(ytr, n, r)
                f, perm = flips(n, r, 0.1)
                ys = ytr[si].copy(); ys[f] = 1 - ys[f]; Xs = Xtr[si]
                dele = np.concatenate([perm[:26], perm[26:52]])          # 26 flipped, 26 unflipped
                base, _ = margin(Xs, ys, Xq)
                Dm = np.empty((len(dele), 50)); Bm = np.empty((len(dele), 50))
                for j, i in enumerate(dele):
                    keep = np.setdiff1d(np.arange(n), [i])
                    if order_sensitive:
                        order_end = np.concatenate([keep, [i]])
                        Bm[j], _ = margin(Xs[order_end], ys[order_end], Xq)
                    else:
                        Bm[j] = base
                    Dm[j], _ = margin(Xs[keep], ys[keep], Xq)
                out[f"{dsn}_r{r}_D"] = Dm; out[f"{dsn}_r{r}_B"] = Bm; out[f"{dsn}_r{r}_base"] = base
                out[f"{dsn}_r{r}_si"] = si; out[f"{dsn}_r{r}_del"] = dele; out[f"{dsn}_r{r}_flip"] = f
                print(f"[{a.model}] {dsn} r={r} {time.time()-t0:.0f}s", flush=True)
                np.savez_compressed(a.out, **out)
    print("complete", flush=True)


if __name__ == "__main__":
    main()
