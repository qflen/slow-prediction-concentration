"""R1/R2 (preregister_rebuttal_2026-11-06.md): RF-MC and HGB-es refit on the stored support draws.

For each n in the reference run, refit on the reference run's stored support_indices (first --reps),
predict the run's queries (first n_query test rows of the loader), and store per-support probabilities
and, for RF-MC, the per-query between-tree variance. A logreg sanity gate first checks that the
default-penalty pipeline reproduces a stored logreg run on two draws (max |dp| < 1e-6).

Usage:
  python fit_adaptive.py --dataset magic --ref ask4-v25-magic-var --gate ca-logreg-magic --reps 48 --out ../results/r1_magic.npz
"""
import argparse, glob, json, os, sys, time
import numpy as np

ROOT = "<CODE_ROOT>"
sys.path[:0] = [ROOT, f"{ROOT}/scripts/exp"]
from _loaders import get_loader  # noqa: E402
from influence_decay_refit import build  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier  # noqa: E402

B_TREES = 1000


def load_run(tag):
    fs = sorted(glob.glob(f"{ROOT}/runs/*_{tag}/metrics.json"))
    if len(fs) != 1:
        raise SystemExit(f"expected one run for {tag}, found {fs}")
    m = json.load(open(fs[0]))
    return {r["n"]: r for r in m if isinstance(r, dict) and "probs" in r}, fs[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--ref", required=True, help="run tag whose support_indices are reused")
    ap.add_argument("--gate", required=True, help="stored logreg run tag on the same draws")
    ap.add_argument("--reps", type=int, required=True)
    ap.add_argument("--nmax", type=int, default=10**9)
    ap.add_argument("--nmin", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ds = get_loader(a.dataset)()
    Xtr = ds.X_train.reset_index(drop=True).values
    ytr = ds.y_train.reset_index(drop=True).values
    Xte = ds.X_test.reset_index(drop=True).values
    ref, ref_path = load_run(a.ref)
    gate, gate_path = load_run(a.gate)
    ns = sorted(n for n in ref if a.nmin <= n <= a.nmax)
    nq = len(ref[ns[0]]["probs"][0])
    Xq = Xte[:nq]
    print(f"[{a.dataset}] ref={ref_path} gate={gate_path} ns={ns} nq={nq} reps={a.reps}", flush=True)

    # support identity between reference and gate runs at every shared n (first reps)
    for n in ns:
        if n in gate:
            k = min(a.reps, len(gate[n]["support_indices"]))
            for r in range(k):
                if list(ref[n]["support_indices"][r]) != list(gate[n]["support_indices"][r]):
                    raise SystemExit(f"support mismatch ref vs gate at n={n} r={r}")
    # logreg sanity gate on two draws at the smallest shared n
    n0 = min(n for n in ns if n in gate)
    for r in (0, 1):
        si = np.array(gate[n0]["support_indices"][r])
        m = build("logreg", 0).fit(Xtr[si], ytr[si])
        dp = np.abs(m.predict_proba(Xq)[:, 1] - np.array(gate[n0]["probs"][r]))
        print(f"  gate n={n0} r={r} max|dp|={dp.max():.2e}", flush=True)
        if dp.max() >= 1e-6:
            raise SystemExit("logreg sanity gate failed; stop and amend")

    out = {"ns": np.array(ns), "nq": nq}
    for n in ns:
        sis = ref[n]["support_indices"][: a.reps]
        if len(sis) < a.reps:
            raise SystemExit(f"reference has {len(sis)} supports at n={n}, need {a.reps}")
        PR, VR, PH, it, fl = [], [], [], [], []
        t0 = time.time()
        for si in sis:
            si = np.array(si)
            rf = RandomForestClassifier(n_estimators=B_TREES, max_features="sqrt",
                                        n_jobs=a.jobs, random_state=0).fit(Xtr[si], ytr[si])
            T = np.stack([t.predict_proba(Xq)[:, list(rf.classes_).index(1)] for t in rf.estimators_])
            PR.append(T.mean(0)); VR.append(T.var(0, ddof=1))
            # Addendum 1: stratified early-stopping split needs >= 2 rows per class
            if np.bincount(ytr[si].astype(int), minlength=2).min() >= 2:
                hg = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=3000, early_stopping=True,
                                                    validation_fraction=0.15, n_iter_no_change=50,
                                                    random_state=0).fit(Xtr[si], ytr[si])
                fl.append(0)
            else:
                hg = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=100, early_stopping=False,
                                                    random_state=0).fit(Xtr[si], ytr[si])
                fl.append(1)
            PH.append(hg.predict_proba(Xq)[:, list(hg.classes_).index(1)]); it.append(hg.n_iter_)
        out[f"rf_p_n{n}"] = np.array(PR); out[f"rf_v_n{n}"] = np.array(VR)
        out[f"hgb_p_n{n}"] = np.array(PH); out[f"hgb_iter_n{n}"] = np.array(it); out[f"hgb_flag_n{n}"] = np.array(fl)
        out[f"si_n{n}"] = np.array([np.array(s) for s in sis])
        print(f"  n={n} done in {time.time()-t0:.0f}s (hgb iters mean {np.mean(it):.0f}, flagged {sum(fl)})", flush=True)
        np.savez_compressed(a.out, **out)
    print("complete", flush=True)


if __name__ == "__main__":
    main()
