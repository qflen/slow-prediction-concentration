r"""Measure single-row deletion influence across context sizes.

Registration: registrations/preregister_influence_decay_2026-07-31.md.
For each query, d_i is the absolute change in log-odds after deleting row i.
Q_mean and Q_max average, over queries, the mean and maximum of d_i over
the sampled deletions. Q_max is an all-deletion maximum only when k = n.
Pair statistics compare two deleted contexts at the same length; _p fields
use probabilities. See _pairstat.py for their definitions.

CV2 is the query-averaged squared coefficient of variation across the
sampled deletions, and n_eff = n / (1 + CV2). Both depend on the deletion
sample. Fitted slopes describe the measured context range."""
from __future__ import annotations
import numpy as np, pandas as pd, time, json, argparse, os
from functools import partial
from ticp.data.loaders import load_adult, load_bank_marketing, load_credit_g, load_higgs_binary, load_diabetes, load_openml_binary
from ticp.models.tabicl import TabICLWrapper
from scripts.exp._pairstat import pair_stats

LOADERS = {"adult": load_adult, "bank": load_bank_marketing, "credit_g": load_credit_g, "higgs": load_higgs_binary, "diabetes": load_diabetes,
           "magic": partial(load_openml_binary, 1120, name="magic_telescope"),
           "spambase": partial(load_openml_binary, 44, name="spambase")}

LAST_P1 = {"v": None}  # K13: p(y=1) from the most recent margins() call


def margins(w, Xs, ys, Xq):
    lg = w.predict_logits(Xs, ys, Xq)
    m = lg[:, 1] - lg[:, 0]
    LAST_P1["v"] = 1.0 / (1.0 + np.exp(-m))  # binary softmax of the two logits
    return m

def unfiltered_queries(Xte, n_query):
    r"""Return the first n_query held-out rows without correctness filtering."""
    return Xte.iloc[:n_query]


def run_cell(w, Xtr, ytr, Xte, yte, n, k, n_query, seed, log, store_dir=None,
             query_mode="clean-correct"):
    rng = np.random.default_rng(seed)
    si = rng.choice(len(Xtr), n, replace=False)
    Xs, ys = Xtr.iloc[si].reset_index(drop=True), ytr.iloc[si].reset_index(drop=True)
    if ys.nunique() < 2:
        return None
    # clean-correct query pool (drawn in BOTH query modes so the deleted-row
    # sample ki below coincides draw-for-draw across modes)
    pool = rng.choice(len(Xte), min(4 * n_query + 40, len(Xte)), replace=False)
    if query_mode == "unfiltered":
        # No clean-correct filtering; the pool draw above is unused.
        Xq = unfiltered_queries(Xte, n_query)
        base = margins(w, Xs, ys, Xq)
        basep = LAST_P1["v"].copy()
        sel = np.arange(len(Xq))
    else:
        Xp, yp = Xte.iloc[pool].reset_index(drop=True), yte.iloc[pool].reset_index(drop=True)
        m0_pool = margins(w, Xs, ys, Xp)
        correct = (m0_pool > 0).astype(int) == yp.values
        ok = np.flatnonzero(correct)
        if len(ok) < n_query:
            log(f"    only {len(ok)} clean-correct, need {n_query}")
            if len(ok) == 0: return None
        sel = ok[:n_query]
        Xq = Xp.iloc[sel].reset_index(drop=True)
        base = m0_pool[sel]
        basep = LAST_P1["v"][sel]

    kk = min(k, n)
    ki = rng.choice(n, kk, replace=False)
    D = np.empty((kk, len(sel)))
    DP = np.empty((kk, len(sel)))
    t0 = time.time()
    for j, i in enumerate(ki):
        keep = np.setdiff1d(np.arange(n), [i])
        D[j] = margins(w, Xs.iloc[keep].reset_index(drop=True),
                       ys.iloc[keep].reset_index(drop=True), Xq)
        DP[j] = LAST_P1["v"]
        if j and j % 32 == 0:
            el = time.time() - t0
            log(f"    n={n} seed={seed} {j}/{kk} ({el/j:.2f}s/call)")
    st = pair_stats(D, base)
    stp = pair_stats(DP, basep)
    st.update({key + "_p": val for key, val in stp.items()})
    if store_dir is not None:
        # arm RMS (preregister_c9_rms_2026-08-22.md): the full deletion
        # matrices, so the root-mean-square replace-one statistic (the
        # Efron-Stein object) can be computed by the scorer from the raw
        # per-deletion margins and probabilities.
        os.makedirs(store_dir, exist_ok=True)
        np.savez_compressed(os.path.join(store_dir, f"n{n}_s{seed}.npz"),
                            D=D, DP=DP, base=base, basep=basep, ki=ki, si=si, sel=sel)
    cv2 = st.pop("n_eff_val")
    st.update(n=n, seed=seed, k=kk, n_query=len(sel),
              n_eff=float(n / (1.0 + cv2)),
              n_eff_pair=float(n / (1.0 + st["CV2_pair"])),
              sec_per_call=float((time.time()-t0)/kk))
    if query_mode != "clean-correct":
        st["query_mode"] = query_mode
    return st

def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="adult")
    ap.add_argument("--ns", type=int, nargs="+", default=[64,128,256,512,1024,2048])
    ap.add_argument("--k", type=int, default=128)
    ap.add_argument("--n-query", type=int, default=50)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0,1,2])
    ap.add_argument("--out", default="scripts/exp/influence_adult.json")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--vendor-default", action="store_true",
                    help="AP1 (preregister_ap1_vendor_default_2026-09-05.md): the wrapper at "
                         "the package's defaults (n_estimators=8, latin feature shuffles, class "
                         "shift, logit averaging, random_state=42) instead of the single-estimator "
                         "harness; the deletion protocol and statistics are unchanged; rows record "
                         "vendor_default")
    ap.add_argument("--store-matrix", action="store_true",
                    help="arm RMS: store every cell's raw deletion-margin and "
                         "probability matrices (k x queries), the base margins, the "
                         "deleted-row and support indices, as <out>_mats/n<n>_s<seed>.npz")
    ap.add_argument("--query-mode", choices=["clean-correct", "unfiltered"],
                    default="clean-correct",
                    help="query-set selection. clean-correct is the "
                         "original behavior (default; output unchanged). "
                         "unfiltered scores the FIRST --n-query held-out rows "
                         "with no clean-correct filtering -- exactly "
                         "variance_vs_n.py's fixed queries -- and records "
                         "query_mode in every output row; the clean-correct "
                         "pool draw is still consumed so si and ki match "
                         "draw-for-draw across modes")
    return ap


def main():
    a = build_parser().parse_args()
    logf = open(a.out.replace(".json", ".log"), "a")
    def log(s):
        print(s, flush=True); logf.write(s+"\n"); logf.flush()

    ds = LOADERS[a.dataset]()
    Xtr, ytr = ds.X_train.reset_index(drop=True), ds.y_train.reset_index(drop=True)
    Xte, yte = ds.X_test.reset_index(drop=True), ds.y_test.reset_index(drop=True)
    log(f"[{a.tag}] {a.dataset} train={len(Xtr)} test={len(Xte)} base_rate={ytr.mean():.3f}")
    wk = {"model_path": a.model_path} if a.model_path else {}
    if a.vendor_default and a.model_path:
        raise SystemExit("--vendor-default is the trained checkpoint only")
    w = TabICLWrapper(**wk) if a.vendor_default else TabICLWrapper(n_estimators=1, random_state=0, **wk)
    log(f"[{a.tag}] ckpt={a.model_path or 'default-v2'}"
        + (f" configuration=vendor-default n_estimators={w.n_estimators} random_state={w.random_state}" if a.vendor_default else ""))
    log(f"[{a.tag}] device={w.device} k={a.k} n_query={a.n_query} seeds={a.seeds}")
    if a.query_mode != "clean-correct":
        log(f"[{a.tag}] query-mode={a.query_mode} (queries = first {a.n_query} "
            "held-out rows, no clean-correct filter)")

    rows = []
    for n in a.ns:
        if n > len(Xtr): continue
        for s in a.seeds:
            t = time.time()
            r = run_cell(w, Xtr, ytr, Xte, yte, n, a.k, a.n_query, s, log,
                         store_dir=(a.out.replace(".json", "_mats") if a.store_matrix else None),
                         query_mode=a.query_mode)
            if r is None: continue
            r["dataset"] = a.dataset; r["wall_s"] = time.time()-t
            if a.vendor_default: r["vendor_default"] = True
            rows.append(r)
            log(f"  n={n:5d} seed={s} Q_mean={r['Q_mean']:.5f} Q_pair={r['Q_pair']:.5f} "
                f"shift_frac={r['shift_frac']:.2f} n_eff={r['n_eff']:.1f} ({r['wall_s']:.0f}s)")
            json.dump(rows, open(a.out, "w"), indent=2)

    if rows:
        df = pd.DataFrame(rows)
        log("\n=== fitted exponents (OLS log-log, per seed then mean) ===")
        for stat in ["Q_mean", "Q_pair", "Q_max", "Q_pair_max", "n_eff", "n_eff_pair"]:
            sl = []
            for s in df.seed.unique():
                d = df[df.seed == s]
                if len(d) < 3: continue
                sl.append(np.polyfit(np.log(d.n), np.log(np.maximum(d[stat], 1e-30)), 1)[0])
            if sl:
                sl = np.array(sl)
                se = sl.std(ddof=1)/np.sqrt(len(sl)) if len(sl) > 1 else float("nan")
                log(f"  d log {stat:7s} / d log n = {sl.mean():+.3f}  SE {se:.3f}  (seeds {len(sl)})")
    log(f"[{a.tag}] done -> {a.out}")

if __name__ == "__main__":
    main()
