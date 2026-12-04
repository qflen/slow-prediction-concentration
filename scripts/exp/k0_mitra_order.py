r"""K0-Mitra: determinism and order-sensitivity gate under the deterministic harness.

Registration: registrations/preregister_k3c_2026-08-01.md section 3.
G-a: 3 repeats of fit+predict on identical arrays, max |d margin| < 1e-4.
G-b: 20 caller-applied support permutations, max per-query margin std < 3e-3."""
from __future__ import annotations
import json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
from ticp.data.loaders import load_higgs_binary
from influence_decay_mitra import MitraClassifier, enable_deterministic, DET_KW

EPS = 1e-12

def margins(clf, Xs, ys, Xq):
    clf.fit(Xs, ys)
    p = np.clip(clf.predict_proba(Xq), EPS, 1.0)
    return np.log(p[:, 1]) - np.log(p[:, 0])

def main():
    enable_deterministic()
    lf = open("scripts/exp/k0_mitra_order.log", "a")
    def log(s):
        print(s, flush=True); lf.write(s + "\n"); lf.flush()

    ds = load_higgs_binary()
    Xtr, ytr = ds.X_train.reset_index(drop=True), ds.y_train.reset_index(drop=True)
    Xte, yte = ds.X_test.reset_index(drop=True), ds.y_test.reset_index(drop=True)
    n = 256
    rng = np.random.default_rng(0)
    si = rng.choice(len(Xtr), n, replace=False)
    Xs = Xtr.iloc[si].reset_index(drop=True).values
    ys = ytr.iloc[si].reset_index(drop=True).values
    pool = rng.choice(len(Xte), 240, replace=False)
    Xp = Xte.iloc[pool].reset_index(drop=True).values
    yp = yte.iloc[pool].reset_index(drop=True).values

    clf = MitraClassifier(n_estimators=1, device="cpu", fine_tune=False, verbose=False, **DET_KW)
    t0 = time.time()
    m0 = margins(clf, Xs, ys, Xp)
    ok = np.flatnonzero((m0 > 0).astype(int) == yp)
    Xq = Xp[ok[:10]]
    base = margins(clf, Xs, ys, Xq)
    log(f"[k0-mitra] n={n} 10 queries, {time.time()-t0:.0f}s setup, "
        f"median|margin|={np.median(np.abs(base)):.3f}")

    # G-a determinism
    reps = np.stack([margins(clf, Xs, ys, Xq) for _ in range(3)])
    ga = float(np.abs(reps - base).max())
    log(f"[G-a] repeat determinism max|dm|={ga:.2e}  (gate < 1e-4)")

    # G-b order sensitivity, caller-applied permutations
    prng = np.random.default_rng(42)
    M = np.stack([margins(clf, Xs[p], ys[p], Xq) for p in
                  (prng.permutation(n) for _ in range(20))])
    std_q = M.std(axis=0, ddof=1)
    gb_max, gb_mean = float(std_q.max()), float(std_q.mean())
    log(f"[G-b] order sensitivity per-query margin std: mean={gb_mean:.2e} "
        f"max={gb_max:.2e}  (gate max < 3e-3)")

    ga_pass, gb_pass = ga < 1e-4, gb_max < 3e-3
    out = dict(n=n, ga_max_dm=ga, gb_std_mean=gb_mean, gb_std_max=gb_max,
               ga_pass=ga_pass, gb_pass=gb_pass, gate_pass=bool(ga_pass and gb_pass),
               median_abs_margin=float(np.median(np.abs(base))))
    json.dump(out, open("scripts/exp/k0_mitra_result.json", "w"), indent=2)
    log(f"[k0-mitra] gate_pass={out['gate_pass']}")

if __name__ == "__main__":
    main()
