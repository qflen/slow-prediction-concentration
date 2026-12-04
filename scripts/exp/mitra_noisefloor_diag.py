r"""Mitra call-noise diagnostic: is Q_mean sitting on a bf16 noise floor?

Registration: registrations/preregister_mitra_noisefloor_2026-08-01.md.

D1 repeat determinism (same arrays, fit+predict repeated)
D2 order/arithmetic noise in shipped bf16 (support row-permuted per repeat)
D3 same as D2 with autocast disabled (fp32 compute)
D4 LOO Q_mean preview at k=8, 20 queries, bf16 vs fp32 (pilot only)

Margins via log p1 - log p0, clip 1e-12, matching influence_decay_mitra.py."""
from __future__ import annotations
import contextlib, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import torch
from ticp.data.loaders import load_higgs_binary
from autogluon.tabular.models.mitra.sklearn_interface import MitraClassifier

EPS = 1e-12
ORIG_AUTOCAST = torch.autocast

class NullAutocast:
    def __init__(self, *a, **k): pass
    def __enter__(self): return None
    def __exit__(self, *a): return False

def set_fp32(on: bool):
    torch.autocast = NullAutocast if on else ORIG_AUTOCAST

def margins(clf, Xs, ys, Xq):
    clf.fit(Xs, ys)
    p = np.clip(clf.predict_proba(Xq), EPS, 1.0)
    return np.log(p[:, 1]) - np.log(p[:, 0])

def main():
    out = {"dataset": "higgs", "seed": 0}
    lf = open("scripts/exp/mitra_noisefloor_diag.log", "a")
    def log(s):
        print(s, flush=True); lf.write(s + "\n"); lf.flush()

    torch.set_num_threads(max(1, (torch.get_num_threads() or 8) // 2))
    ds = load_higgs_binary()
    Xtr, ytr = ds.X_train.reset_index(drop=True), ds.y_train.reset_index(drop=True)
    Xte, yte = ds.X_test.reset_index(drop=True), ds.y_test.reset_index(drop=True)
    clf = MitraClassifier(n_estimators=1, device="cpu", fine_tune=False, verbose=False)

    R = 6
    for n in (64, 256):
        rng = np.random.default_rng(0)                     # k3b seed-0 draws
        si = rng.choice(len(Xtr), n, replace=False)
        Xs = Xtr.iloc[si].reset_index(drop=True).values
        ys = ytr.iloc[si].reset_index(drop=True).values
        pool = rng.choice(len(Xte), min(4 * 50 + 40, len(Xte)), replace=False)
        Xp = Xte.iloc[pool].reset_index(drop=True).values
        yp = yte.iloc[pool].reset_index(drop=True).values
        m0 = margins(clf, Xs, ys, Xp)
        ok = np.flatnonzero(((m0 > 0).astype(int) == yp))
        sel = ok[:50]
        Xq = Xp[sel]
        med_absm = float(np.median(np.abs(m0[sel])))
        log(f"[diag] n={n} median|margin|={med_absm:.3f}")
        res = {"n": n, "median_abs_margin": med_absm}

        # D1: repeat determinism
        M = np.stack([margins(clf, Xs, ys, Xq) for _ in range(R)])
        d1 = float(np.abs(M - M[0]).max())
        log(f"[D1] n={n} repeat fit+predict max|dm|={d1:.2e}")
        res["D1_max_abs_dm"] = d1

        # D2 (bf16) and D3 (fp32): order/arithmetic noise
        for tag, fp32 in (("D2_bf16", False), ("D3_fp32", True)):
            set_fp32(fp32)
            prng = np.random.default_rng(1234)
            Ms = []
            t0 = time.time()
            for r in range(R):
                perm = prng.permutation(n)
                Ms.append(margins(clf, Xs[perm], ys[perm], Xq))
            Ms = np.stack(Ms)
            set_fp32(False)
            std_q = Ms.std(axis=0, ddof=1)                 # per-query across orders
            pair = np.abs(Ms[None, :, :] - Ms[:, None, :])
            iu = np.triu_indices(R, 1)
            mean_pair = float(pair[iu].mean()); max_pair = float(pair[iu].max())
            log(f"[{tag}] n={n} sigma_order: mean per-query std={std_q.mean():.4f} "
                f"max={std_q.max():.4f}; pairwise |dm| mean={mean_pair:.4f} max={max_pair:.4f} "
                f"({time.time()-t0:.0f}s)")
            res[tag] = {"std_mean": float(std_q.mean()), "std_max": float(std_q.max()),
                        "pair_mean": mean_pair, "pair_max": max_pair}

        # D4: LOO preview, k=8, 20 queries, both precisions (PILOT)
        k = 8
        lrng = np.random.default_rng(7)
        ki = lrng.choice(n, k, replace=False)
        Xq20 = Xq[:20]
        for tag, fp32 in (("D4_bf16", False), ("D4_fp32", True)):
            set_fp32(fp32)
            base = margins(clf, Xs, ys, Xq20)
            D = np.empty((k, 20))
            t0 = time.time()
            for j, i in enumerate(ki):
                keep = np.setdiff1d(np.arange(n), [i])
                D[j] = np.abs(margins(clf, Xs[keep], ys[keep], Xq20) - base)
            set_fp32(False)
            qm = float(D.mean())
            log(f"[{tag}] n={n} PILOT Q_mean(k=8,20q)={qm:.4f} ({time.time()-t0:.0f}s)")
            res[tag] = qm
        out.setdefault("cells", []).append(res)
        json.dump(out, open("scripts/exp/mitra_noisefloor_diag.json", "w"), indent=2)

    log("[diag] done")

if __name__ == "__main__":
    main()
