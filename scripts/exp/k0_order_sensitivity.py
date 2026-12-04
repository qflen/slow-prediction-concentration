r"""Measure TabICL prediction changes under support-row permutations.

Compares order-induced log-odds variation with single-row deletion changes
to assess whether row order affects the influence measurement."""
from __future__ import annotations
import numpy as np, time, json, sys
from ticp.data.loaders import load_adult
from ticp.models.tabicl import TabICLWrapper

N_SUP, N_QUERY, N_PERM, SEED = 256, 10, 20, 0

def margin(w, Xs, ys, Xq):
    lg = w.predict_logits(Xs, ys, Xq)
    return lg[:, 1] - lg[:, 0]

def main():
    rng = np.random.default_rng(SEED)
    ds = load_adult()
    Xtr, ytr = ds.X_train.reset_index(drop=True), ds.y_train.reset_index(drop=True)
    idx = rng.choice(len(Xtr), N_SUP, replace=False)
    Xs, ys = Xtr.iloc[idx].reset_index(drop=True), ytr.iloc[idx].reset_index(drop=True)
    qi = rng.choice(len(ds.X_test), N_QUERY, replace=False)
    Xq = ds.X_test.iloc[qi].reset_index(drop=True)

    # n_estimators=1: measure the raw model, not the 8-member context ensemble.
    w = TabICLWrapper(n_estimators=1, random_state=SEED)
    t0 = time.time()
    base = margin(w, Xs, ys, Xq)
    per_call = time.time() - t0
    print(f"device={w.device} n_sup={N_SUP} n_query={N_QUERY} per_call={per_call:.2f}s")

    perm_margins = [base]
    for p in range(N_PERM - 1):
        o = rng.permutation(N_SUP)
        perm_margins.append(margin(w, Xs.iloc[o].reset_index(drop=True),
                                   ys.iloc[o].reset_index(drop=True), Xq))
        if p % 5 == 0:
            print(f"  perm {p+1}/{N_PERM-1}", flush=True)
    P = np.stack(perm_margins)                      # (n_perm, n_query)
    order_sd = P.std(axis=0)
    order_range = P.max(axis=0) - P.min(axis=0)

    # Reference scale: leave-one-out changes on the fixed ordering.
    K = 64
    ki = rng.choice(N_SUP, K, replace=False)
    loo = []
    for j, i in enumerate(ki):
        keep = np.setdiff1d(np.arange(N_SUP), [i])
        m = margin(w, Xs.iloc[keep].reset_index(drop=True),
                   ys.iloc[keep].reset_index(drop=True), Xq)
        loo.append(np.abs(m - base))
        if j % 16 == 0:
            print(f"  loo {j+1}/{K}", flush=True)
    L = np.stack(loo)                               # (K, n_query)

    out = dict(
        n_sup=N_SUP, n_query=N_QUERY, n_perm=N_PERM, k_loo=K, seed=SEED,
        per_call_s=per_call,
        order_sd_mean=float(order_sd.mean()), order_sd_max=float(order_sd.max()),
        order_range_mean=float(order_range.mean()),
        loo_mean=float(L.mean()), loo_max=float(L.max()),
        loo_p99=float(np.percentile(L, 99)),
        ratio_loomax_to_ordersd=float(L.max() / max(order_sd.mean(), 1e-12)),
    )
    print("\n=== K0 RESULT ===")
    for k, v in out.items():
        print(f"{k:28s} {v}")
    verdict = ("PASS: order noise small vs single-row influence"
               if out["ratio_loomax_to_ordersd"] > 5 else
               "FAIL: order sensitivity comparable to influence, must pin ordering")
    print("\n" + verdict)
    out["verdict"] = verdict
    json.dump(out, open("scripts/exp/k0_result.json", "w"), indent=2)

if __name__ == "__main__":
    sys.exit(main())
