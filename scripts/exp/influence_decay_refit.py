r"""Measure deletion influence for classical classifiers refitted on each support.

Registration: preregister_k7_lengthmatched_2026-08-03.md, section 6.
Uses the ICL runners' support draws and deletion statistics. Logistic
regression provides a reference; an O(1/n) influence approximation under
regularity assumptions does not require a fitted finite-range slope of -1.
The other refits provide comparisons with different learning rules."""
from __future__ import annotations
import argparse, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scripts.exp._loaders import get_loader
from scripts.exp._pairstat import pair_stats

EPS = 1e-12


def build(name, seed):
    if name == "logreg":
        return make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=2000, random_state=seed))
    if name == "mlp":
        return make_pipeline(StandardScaler(),
                             MLPClassifier(hidden_layer_sizes=(64,), max_iter=600,
                                           random_state=seed))
    if name == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1,
                             random_state=seed, verbosity=0, n_jobs=1)
    if name == "knn":
        # R1b (preregister_controls_2026-08-04.md): canonical local
        # learner; registered signature alpha(Q_mean) near 1, alpha(Q_pair_max)
        # near 0.
        from sklearn.neighbors import KNeighborsClassifier
        return make_pipeline(StandardScaler(),
                             KNeighborsClassifier(n_neighbors=5))
    if name == "rf":
        # R1b: stable bagged ensemble anchor.
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=100, random_state=seed,
                                      n_jobs=1)
    raise ValueError(name)


LAST_P1 = {"v": None}  # K13: p(y=1) from the most recent margins() call
STORE = {"dir": None}  # --store-matrix


def margins(model, Xs, ys, Xq):
    model.fit(Xs, ys)
    p = np.clip(model.predict_proba(Xq), EPS, 1.0)
    LAST_P1["v"] = p[:, 1].copy()
    return np.log(p[:, 1]) - np.log(p[:, 0])


def run_cell(name, Xtr, ytr, Xte, yte, n, k, n_query, seed, log):
    rng = np.random.default_rng(seed)
    si = rng.choice(len(Xtr), n, replace=False)
    Xs, ys = Xtr.iloc[si].reset_index(drop=True), ytr.iloc[si].reset_index(drop=True)
    if ys.nunique() < 2:
        return None
    pool = rng.choice(len(Xte), min(4 * n_query + 40, len(Xte)), replace=False)
    Xp, yp = Xte.iloc[pool].reset_index(drop=True), yte.iloc[pool].reset_index(drop=True)
    m0 = margins(build(name, seed), Xs.values, ys.values, Xp.values)
    ok = np.flatnonzero((m0 > 0).astype(int) == yp.values)
    if len(ok) == 0:
        return None
    sel = ok[:n_query]
    Xq, base = Xp.values[sel], m0[sel]
    basep = LAST_P1["v"][sel]
    kk = min(k, n)
    ki = rng.choice(n, kk, replace=False)
    D = np.empty((kk, len(sel)))
    DP = np.empty((kk, len(sel)))
    t0 = time.time()
    for j, i in enumerate(ki):
        keep = np.setdiff1d(np.arange(n), [i])
        D[j] = margins(build(name, seed), Xs.values[keep], ys.values[keep], Xq)
        DP[j] = LAST_P1["v"]
    st = pair_stats(D, base)
    stp = pair_stats(DP, basep)
    st.update({key + "_p": val for key, val in stp.items()})
    if STORE["dir"] is not None:  # influence_decay.py's pattern
        import os
        os.makedirs(STORE["dir"], exist_ok=True)
        np.savez_compressed(os.path.join(STORE["dir"], f"{name}_n{n}_s{seed}.npz"),
                            D=D, DP=DP, base=base, basep=basep, ki=ki, si=si, sel=sel)
    cv2 = st.pop("n_eff_val")
    st.update(n=n, seed=seed, k=kk, n_query=len(sel), model=name,
              n_eff=float(n / (1.0 + cv2)),
              n_eff_pair=float(n / (1.0 + st["CV2_pair"])),
              sec_per_call=float((time.time() - t0) / kk))
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["logreg", "xgb", "mlp"])
    ap.add_argument("--dataset", default="higgs")
    ap.add_argument("--ns", type=int, nargs="+", default=[64, 128, 256, 512])
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--n-query", type=int, default=50)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    ap.add_argument("--out", default="scripts/exp/k7_refit_reference.json")
    ap.add_argument("--store-matrix", action="store_true",
                    help="priority 7 of the 2026-09-05 registrations: store every cell's raw "
                         "deletion matrices under <out>_mats/<model>_n<n>_s<seed>.npz; statistics unchanged")
    a = ap.parse_args()
    if a.store_matrix:
        STORE["dir"] = a.out.replace(".json", "_mats")
    lf = open(a.out.replace(".json", ".log"), "a")

    def log(s):
        print(s, flush=True); lf.write(s + "\n"); lf.flush()

    ds = get_loader(a.dataset)()
    Xtr, ytr = ds.X_train.reset_index(drop=True), ds.y_train.reset_index(drop=True)
    Xte, yte = ds.X_test.reset_index(drop=True), ds.y_test.reset_index(drop=True)
    rows = []
    for name in a.models:
        log(f"[refit] {name} on {a.dataset}")
        for n in a.ns:
            for s in a.seeds:
                r = run_cell(name, Xtr, ytr, Xte, yte, n, a.k, a.n_query, s, log)
                if r is None:
                    continue
                r["dataset"] = a.dataset
                rows.append(r)
                log(f"  {name:7s} n={n:5d} seed={s} Q_mean={r['Q_mean']:.5f} "
                    f"Q_pair={r['Q_pair']:.5f} shift_frac={r['shift_frac']:.2f}")
                json.dump(rows, open(a.out, "w"), indent=2)
        sub = [r for r in rows if r["model"] == name]
        for st in ("Q_mean", "Q_pair"):
            sl = []
            for s in sorted({r["seed"] for r in sub}):
                d = [r for r in sub if r["seed"] == s]
                if len(d) < 3:
                    continue
                sl.append(np.polyfit(np.log([r["n"] for r in d]),
                                     np.log([r[st] for r in d]), 1)[0])
            if sl:
                sl = np.array(sl)
                log(f"  == {name} alpha({st}) = {sl.mean():+.3f} "
                    f"SE {sl.std(ddof=1)/np.sqrt(len(sl)):.3f}")
    log("[refit] done")


if __name__ == "__main__":
    main()
