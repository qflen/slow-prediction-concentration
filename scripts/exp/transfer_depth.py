r"""Transfer-depth profile: at which block does a model import its context?

Registration: registrations/preregister_k4_tabfm_2026-08-02.md section 3.

For each ICL block l, force the query-to-support attention uniform at l only
and measure accuracy on held-out queries. The accuracy-drop-weighted mean
layer index, normalised by depth, is the "transfer centroid" L* in [0,1].

Mitra's profile is already measured (mitra_readout_verify.py): all the drop is
at L1, L* ~ 0.08, alpha(Q_mean) = -0.344. This script supplies the TabICLv2
calibration point and the TabFM test point under one identical intervention.

Both models concatenate [support; query] (or mask keys) so that queries attend
only to support rows, and both route through fused SDPA. The intervention is
the same in each: on the ICL blocks' attention, replace the attention weights
over the allowed support keys with the uniform distribution."""
from __future__ import annotations
import argparse, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import torch
import torch.nn.functional as TF

ORIG_SDPA = TF.scaled_dot_product_attention
# ICL cross-row calls are identified by shape, not by module hooks: fit()
# rebuilds the model, so instance hooks go stale. In both models the ICL trunk
# is the run of SDPA calls whose keys are exactly the support rows.
ABL = {"layer": None, "train_size": None, "counter": 0, "seen": 0,
       "shapes": [], "n_query": 0, "model": None}


def _is_icl_call(q, k, attn_mask):
    """Per-model predicate for "this is an ICL trunk cross-row call".

    TabICL: ICL keys are exactly the support rows, no mask, head dim 64
    (d_model 512 / 8 heads); verified 12 calls == icl_num_blocks.
    TabFM: ICL attends over the FULL sequence with a key-side train mask and
    head dim 256 (icl_dim 2048 / 8 heads). Its column stage uses 256 induced
    points, which collides with a 256-row support if you match on key length,
    so head dim is the discriminator, not shape equality.
    Mitra: query rows attend support rows per feature channel, so key length
    is the support size and q != k length.
    """
    ts = ABL["train_size"]
    m = ABL["model"]
    if m == "tabfm":
        return attn_mask is not None and q.shape[-1] == 256 and q.shape[-2] == k.shape[-2]
    if m == "mitra":
        # Each Mitra layer makes TWO row-attention calls: support-self
        # (q_len == k_len == n_s) and query-to-support (q_len == n_q). Only the
        # latter carries support-to-query information, so match strictly on it.
        return k.shape[-2] == ts and q.shape[-2] != k.shape[-2]
    return k.shape[-2] == ts and q.shape[-2] >= ts


def sdpa_patched(q, k, v, attn_mask=None, dropout_p=0.0, *a, **kw):
    if not _is_icl_call(q, k, attn_mask):
        return ORIG_SDPA(q, k, v, attn_mask, dropout_p, *a, **kw)
    idx = ABL["counter"]
    ABL["counter"] += 1
    ABL["seen"] = max(ABL["seen"], ABL["counter"])
    if len(ABL["shapes"]) < 3:
        ABL["shapes"].append((idx, tuple(q.shape), tuple(k.shape),
                              None if attn_mask is None else tuple(attn_mask.shape)))
    if ABL["layer"] != idx:
        return ORIG_SDPA(q, k, v, attn_mask, dropout_p, *a, **kw)
    # Force uniform attention over the support keys: the plain mean of v.
    allowed = None
    if attn_mask is not None:
        allowed = (attn_mask if attn_mask.dtype == torch.bool
                   else attn_mask > -1e30).to(q.dtype)
    if allowed is None:
        out = v.mean(dim=-2, keepdim=True).expand(*q.shape[:-1], v.shape[-1])
        return out.contiguous()
    w = allowed.expand(*q.shape[:-1], k.shape[-2]).to(q.dtype)
    w = w / w.sum(-1, keepdim=True).clamp_min(1.0)
    return w @ v


# ---------------------------------------------------------------- TabICLv2 --
def run_tabicl(n, n_query, seed, dataset):
    from ticp.data.loaders import LOADERS as _L
    from scripts.exp._loaders import get_loader
    from ticp.models.tabicl import TabICLWrapper
    ds = get_loader(dataset)()
    Xtr, ytr = ds.X_train.reset_index(drop=True), ds.y_train.reset_index(drop=True)
    Xte, yte = ds.X_test.reset_index(drop=True), ds.y_test.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    si = rng.choice(len(Xtr), n, replace=False)
    Xs, ys = Xtr.iloc[si].reset_index(drop=True), ytr.iloc[si].reset_index(drop=True)
    pool = rng.choice(len(Xte), n_query, replace=False)
    Xq, yq = Xte.iloc[pool].reset_index(drop=True), yte.iloc[pool].reset_index(drop=True)

    w = TabICLWrapper(n_estimators=1, random_state=0)
    ABL["train_size"] = n
    TF.scaled_dot_product_attention = sdpa_patched

    def acc():
        ABL["counter"] = 0
        lg = w.predict_logits(Xs, ys, Xq)
        return float((((lg[:, 1] - lg[:, 0]) > 0).astype(int) == yq.values).mean())

    return _profile(acc, base_rate=float(yq.mean()))


# ------------------------------------------------------------------ TabFM --
def run_tabfm(n, n_query, seed, dataset):
    import tabfm
    from scripts.exp._loaders import get_loader
    ds = get_loader(dataset)()
    Xtr, ytr = ds.X_train.reset_index(drop=True), ds.y_train.reset_index(drop=True)
    Xte, yte = ds.X_test.reset_index(drop=True), ds.y_test.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    si = rng.choice(len(Xtr), n, replace=False)
    pool = rng.choice(len(Xte), n_query, replace=False)
    Xq, yq = Xte.iloc[pool], yte.iloc[pool]

    model = tabfm.tabfm_v1_0_0_pytorch.load(model_type="classification",
                                            device="mps", dtype=None)
    ABL["train_size"] = n
    TF.scaled_dot_product_attention = sdpa_patched

    def acc():
        ABL["counter"] = 0
        clf = tabfm.TabFMClassifier(model=model, n_estimators=1, norm_methods="none",
                                    feat_shuffle_method="none", class_shift=False,
                                    use_amp=False, random_state=0, verbose=False)
        clf.fit(Xtr.iloc[si], ytr.iloc[si].values)
        p = clf.predict_proba(Xq)
        return float(((p[:, 1] > 0.5).astype(int) == yq.values).mean())

    return _profile(acc, base_rate=float(yq.mean()))


# ------------------------------------------------------------------ Mitra --
def run_mitra(n, n_query, seed, dataset):
    from scripts.exp._loaders import get_loader
    from influence_decay_mitra import (MitraClassifier, enable_deterministic, DET_KW)
    enable_deterministic()
    ds = get_loader(dataset)()
    Xtr, ytr = ds.X_train.reset_index(drop=True), ds.y_train.reset_index(drop=True)
    Xte, yte = ds.X_test.reset_index(drop=True), ds.y_test.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    si = rng.choice(len(Xtr), n, replace=False)
    Xs = Xtr.iloc[si].reset_index(drop=True).values
    ys = ytr.iloc[si].reset_index(drop=True).values
    pool = rng.choice(len(Xte), n_query, replace=False)
    Xq, yq = Xte.iloc[pool].reset_index(drop=True).values, yte.iloc[pool].reset_index(drop=True)
    clf = MitraClassifier(n_estimators=1, device="cpu", fine_tune=False,
                          verbose=False, **DET_KW)
    ABL["train_size"] = n
    TF.scaled_dot_product_attention = sdpa_patched

    def acc():
        ABL["counter"] = 0
        clf.fit(Xs, ys)
        p = clf.predict_proba(Xq)
        return float(((p[:, 1] > 0.5).astype(int) == yq.values).mean())

    return _profile(acc, base_rate=float(yq.mean()))


def _profile(acc_fn, base_rate):
    ABL["layer"] = None
    base = acc_fn()
    depth = ABL["seen"]
    if depth == 0:
        raise RuntimeError("no ICL cross-row SDPA calls intercepted; shape rule wrong")
    print(f"  baseline acc={base:.3f} (base rate {base_rate:.3f}), "
          f"ICL cross-row calls intercepted={depth}")
    for s in ABL["shapes"]:
        print(f"    shape probe: call={s[0]} q={s[1]} k={s[2]} mask={s[3]}")
    # Binomial noise on an accuracy estimated from nq queries. Drops below
    # 2 SE are indistinguishable from noise and must not enter the centroid:
    # several ablations read ABOVE baseline, which is the same noise upward.
    nq = ABL["n_query"]
    se = (base * (1 - base) / nq) ** 0.5
    thresh = 2 * se
    rows = []
    for l in range(depth):
        ABL["layer"] = l
        t0 = time.time()
        a = acc_fn()
        drop = base - a
        rows.append(dict(layer=l + 1, acc=a, drop=drop,
                         sig=bool(drop > thresh)))
        print(f"  L{l+1:2d}: acc={a:.3f} drop={drop:+.3f}"
              f"{' *' if drop > thresh else '  '} ({time.time()-t0:.1f}s)")
    ABL["layer"] = None
    TF.scaled_dot_product_attention = ORIG_SDPA
    eff = [max(0.0, r["drop"] - thresh) if r["sig"] else 0.0 for r in rows]
    tot = sum(eff)
    centroid = (sum(e * (r["layer"] - 0.5) for e, r in zip(eff, rows)) / tot / depth
                if tot > 0 else float("nan"))
    raw = [max(0.0, r["drop"]) for r in rows]
    raw_tot = sum(raw)
    raw_centroid = (sum(d * (r["layer"] - 0.5) for d, r in zip(raw, rows))
                    / raw_tot / depth if raw_tot > 0 else float("nan"))
    return dict(depth=depth, baseline_acc=base, base_rate=base_rate, n_query=nq,
                noise_se=se, sig_threshold=thresh,
                total_drop_sig=tot, transfer_centroid=centroid,
                total_drop_raw=raw_tot, transfer_centroid_raw=raw_centroid,
                max_drop=max(r["drop"] for r in rows),
                argmax_layer=max(rows, key=lambda r: r["drop"])["layer"],
                n_sig_layers=sum(r["sig"] for r in rows), layers=rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["tabicl", "tabfm", "mitra"], required=True)
    ap.add_argument("--dataset", default="higgs")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--n-query", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out_path = f"scripts/exp/transfer_depth_{a.model}.json"
    ABL["n_query"] = a.n_query
    ABL["model"] = a.model
    print(f"[transfer-depth] {a.model} {a.dataset} n={a.n} nq={a.n_query}")
    r = {"tabicl": run_tabicl, "tabfm": run_tabfm, "mitra": run_mitra}[a.model](
        a.n, a.n_query, a.seed, a.dataset)
    r.update(model=a.model, dataset=a.dataset, n=a.n, n_query=a.n_query, seed=a.seed)
    crit = (r["max_drop"] / max(r["baseline_acc"] - r["base_rate"], 1e-9))
    r["criticality"] = crit
    json.dump(r, open(out_path, "w"), indent=2)
    print(f"[transfer-depth] L*={r['transfer_centroid']:.3f} "
          f"max_drop={r['max_drop']:.3f} at L{r['argmax_layer']} "
          f"criticality={crit:.3f} sig_layers={r['n_sig_layers']} -> {out_path}")


if __name__ == "__main__":
    main()
