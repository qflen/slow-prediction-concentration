r"""AP5 (preregister_ap5_remainder_2026-09-05.md, conditional): the cross-row remainder term of
Proposition 1 against n, for Mitra under the deterministic harness.

attention_vs_n.py's capture, extended: torch.nn.functional.scaled_dot_product_attention is replaced for
the duration of a predict call; at every cross-row attention where the keys are the support rows and
the queries are the query rows (k.shape[-2] == n_sup and q.shape[-2] != k.shape[-2]) it records the
softmax weights w (batch, heads, q, n_sup), the values v (batch, heads, n_sup, d) and the aggregate
w @ v. Per cell (n, seed): the full pass on S gives a_i(q) = w[q, i], v_i and vbar(q) = sum_i a_i v_i
per layer; for each of k = 32 sampled rows i the work on S \ i gives the actual aggregate vbar(S \ i);
vtilde_i(q) = (1 - a_i(q))^{-1} sum_{j != i} a_j(q) v_j from the full pass; epsilon_i(q) =
|| vbar(S \ i)(q) - vtilde_i(q) ||_2 (heads and d concatenated) and the direct term delta_i(q) =
|| vtilde_i(q) - vbar(q) ||_2 = (a_i / (1 - a_i)) || vbar - v_i ||. Batch element 0 is the label
channel (attention_vs_n.py's y-channel); the mean over all channels is recorded too. No vendor code is
edited. Self-check: the recorded aggregate w @ v is what the patched function returns to the model, so
the full pass's aggregate equals the model's own attention output by construction; the runner also
checks that the sum of a_i over the support is 1 to 1e-4 per query and layer.

Usage: PYTHONPATH=.:scripts/exp python scripts/exp/remainder_vs_n.py --ns 64 128 256 512 1024 --seeds 0 1 2 3 4 5 --k 32 --n-query 20 --out scripts/exp/ap_remainder_mitra_higgs.json --tag ap-remainder-mitra-higgs
"""
from __future__ import annotations
import argparse, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import torch
import torch.nn.functional as TF
from scripts.exp._loaders import get_loader
from influence_decay_mitra import MitraClassifier, enable_deterministic, DET_KW

ORIG = TF.scaled_dot_product_attention
CAP = {"on": False, "n_sup": None, "layers": []}


def patched(q, k, v, attn_mask=None, dropout_p=0.0, *a, **kw):
    if not CAP["on"] or k.shape[-2] != CAP["n_sup"] or q.shape[-2] == k.shape[-2]:
        return ORIG(q, k, v, attn_mask, dropout_p, *a, **kw)
    d = q.shape[-1]
    w = (q @ k.transpose(-2, -1) / d ** 0.5).softmax(-1)
    out = w @ v
    CAP["layers"].append(dict(w=w.detach().float().cpu().numpy(), v=v.detach().float().cpu().numpy(), agg=out.detach().float().cpu().numpy()))
    return out


def capture(clf, Xs, ys, Xq, n_sup):
    clf.fit(Xs, ys)
    CAP.update(on=True, n_sup=n_sup, layers=[])
    TF.scaled_dot_product_attention = patched
    try:
        p = clf.predict_proba(Xq)
    finally:
        TF.scaled_dot_product_attention = ORIG
        CAP["on"] = False
    return p, CAP["layers"]


def norms(x):  # x: (batch, heads, q, d) -> per (batch, q) norm over heads and d
    return np.sqrt((x ** 2).sum(axis=(1, 3)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="higgs")
    ap.add_argument("--ns", type=int, nargs="+", default=[64, 128, 256, 512, 1024])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--n-query", type=int, default=20)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="ap-remainder")
    a = ap.parse_args()
    lf = open(a.out.replace(".json", ".log"), "a")

    def log(s):
        print(s, flush=True); lf.write(s + "\n"); lf.flush()

    enable_deterministic()
    ds = get_loader(a.dataset)()
    Xtr, ytr = ds.X_train.reset_index(drop=True).values, ds.y_train.reset_index(drop=True).values
    Xq = ds.X_test.reset_index(drop=True).values[:a.n_query]
    clf = MitraClassifier(n_estimators=1, device="cpu", fine_tune=False, verbose=False, **DET_KW)
    log(f"[{a.tag}] {a.dataset} ns={a.ns} seeds={a.seeds} k={a.k} n_query={a.n_query} deterministic harness cpu")
    rows = []
    for n in a.ns:
        for s in a.seeds:
            rng = np.random.default_rng(s)
            si = rng.choice(len(Xtr), n, replace=False)
            Xs, ys = Xtr[si], ytr[si]
            if len(np.unique(ys)) < 2:
                log(f"  n={n} seed={s} single-class support, skipped"); continue
            t0 = time.time()
            p_full, L_full = capture(clf, Xs, ys, Xq, n)
            nl = len(L_full)
            # per layer: a (heads-averaged? no: per head) w: (B, H, q, n); v: (B, H, n, d); agg: (B, H, q, d)
            asum_dev = max(float(np.abs(l["w"].sum(-1) - 1.0).max()) for l in L_full)
            kk = min(a.k, n)
            ki = rng.choice(n, kk, replace=False)
            eps = np.zeros((nl, kk)); delta = np.zeros((nl, kk)); eps_all = np.zeros((nl, kk)); delta_all = np.zeros((nl, kk))
            vbar_norm = np.array([norms(l["agg"])[0].mean() for l in L_full])          # label channel, mean over queries
            vbar_norm_all = np.array([norms(l["agg"]).mean() for l in L_full])
            for j, i in enumerate(ki):
                keep = np.setdiff1d(np.arange(n), [i])
                _, L_del = capture(clf, Xs[keep], ys[keep], Xq, n - 1)
                if len(L_del) != nl:
                    raise SystemExit(f"layer count changed under deletion ({len(L_del)} vs {nl}); halting")
                for l in range(nl):
                    w, v, agg = L_full[l]["w"], L_full[l]["v"], L_full[l]["agg"]     # (B,H,q,n) (B,H,n,d) (B,H,q,d)
                    a_i = w[:, :, :, i]                                                 # (B,H,q)
                    wv_i = a_i[..., None] * v[:, :, i, :][:, :, None, :]               # (B,H,q,d)
                    vtilde = (agg - wv_i) / np.clip(1.0 - a_i[..., None], 1e-12, None)
                    e = norms(L_del[l]["agg"] - vtilde)                                # (B,q)
                    dlt = norms(vtilde - agg)
                    eps[l, j] = e[0].mean(); delta[l, j] = dlt[0].mean()
                    eps_all[l, j] = e.mean(); delta_all[l, j] = dlt.mean()
            rec = dict(n=n, seed=s, k=kk, n_query=len(Xq), n_layers=nl, a_sum_dev_max=asum_dev,
                       eps_by_layer=eps.mean(1).tolist(), delta_by_layer=delta.mean(1).tolist(),
                       eps_all_by_layer=eps_all.mean(1).tolist(), delta_all_by_layer=delta_all.mean(1).tolist(),
                       vbar_norm_by_layer=vbar_norm.tolist(), vbar_norm_all_by_layer=vbar_norm_all.tolist(),
                       rho_last=float(eps[-1].mean() / max(eps[-1].mean() + delta[-1].mean(), 1e-30)),
                       eps_rel_last=float(eps[-1].mean() / max(vbar_norm[-1], 1e-30)),
                       delta_rel_last=float(delta[-1].mean() / max(vbar_norm[-1], 1e-30)),
                       peak_layer=int(np.argmax([l["w"][0].mean(0).max(-1).mean() for l in L_full])),
                       max_a_last=float(L_full[-1]["w"][0].mean(0).max(-1).mean()),
                       sec=float(time.time() - t0), dataset=a.dataset)
            rows.append(rec)
            log(f"  n={n:5d} seed={s} layers={nl} last layer: eps/|vbar|={rec['eps_rel_last']:.4f} delta/|vbar|={rec['delta_rel_last']:.4f} rho={rec['rho_last']:.3f}"
                f" max a_i={rec['max_a_last']:.4f} (a-sum dev {asum_dev:.1e}) ({rec['sec']:.0f}s)")
            json.dump(rows, open(a.out, "w"), indent=1)
    log(f"[{a.tag}] done -> {a.out}")


if __name__ == "__main__":
    main()
