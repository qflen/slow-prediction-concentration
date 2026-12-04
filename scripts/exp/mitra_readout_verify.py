r"""Measure layerwise context transfer in the autogluon/mitra-classifier checkpoint.

Registration: registrations/preregister_mitra_readout_2026-08-01.md.
Records cross-row attention, accuracy when attention is forced uniform at
L12, L6, or L1, and agreement with an L12 label-channel vote surrogate.
Forward hooks identify the modules and a patched SDPA call records the
weights. The unablated patched output is checked against the original."""
from __future__ import annotations
import argparse, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import torch
import torch.nn.functional as TF
from ticp.data.loaders import load_higgs_binary
from influence_decay_mitra import MitraClassifier, enable_deterministic, DET_KW

ORIG_SDPA = TF.scaled_dot_product_attention

# Module context, set by hooks: (layer_idx, kind) with kind in {"row","feat"}.
CTX = {"cur": None}
# Capture config/results. Keyed (layer, "cross") -> list of summaries.
CAP = {"on": False, "store_full_layer": None, "full": [], "prof": {}, "nchan": None}
# Ablation: set of layer indices whose row-attention CROSS call is forced uniform.
ABL = {"layers": set()}


def sdpa_patched(q, k, v, *args, **kwargs):
    ctx = CTX["cur"]
    if ctx is None or (not CAP["on"] and not ABL["layers"]):
        return ORIG_SDPA(q, k, v, *args, **kwargs)
    layer, kind = ctx
    cross = kind == "row" and q.shape[-2] != k.shape[-2]
    if not cross and not CAP["on"]:
        return ORIG_SDPA(q, k, v, *args, **kwargs)
    if not cross:
        return ORIG_SDPA(q, k, v, *args, **kwargs)
    # Manual attention on the query->support cross call only.
    d = q.shape[-1]
    w = (q @ k.transpose(-2, -1) / d**0.5).softmax(-1)  # (b*(f+1), h, n_q, n_s)
    if ABL["layers"] and layer in ABL["layers"]:
        w = torch.full_like(w, 1.0 / w.shape[-1])
    elif CAP["on"]:
        wa = w.detach()
        if CAP["nchan"] is not None and wa.shape[0] != CAP["nchan"]:
            raise RuntimeError(
                f"cross-attn batch {wa.shape[0]} != n_features+1 = {CAP['nchan']}; "
                "b=1 flattening assumption broken, y-channel index unsafe")
        # y-channel = flattened batch element 0 (einops.pack puts y first, b=1).
        ych = wa[0].float().mean(0)               # (n_q, n_s) heads averaged
        mx_y = ych.max(-1).values                 # (n_q,)
        # per-channel max then channel-mean, heads averaged:
        mx_ch = wa.float().mean(1).max(-1).values  # (b*(f+1), n_q)
        ent = -(ych.clamp_min(1e-12) * ych.clamp_min(1e-12).log()).sum(-1)  # (n_q,)
        rec = CAP["prof"].setdefault(layer, {"mx_y": [], "mx_all": [], "ent": []})
        rec["mx_y"].append(mx_y.numpy())
        rec["mx_all"].append(mx_ch.mean(0).numpy())
        rec["ent"].append(ent.numpy())
        if CAP["store_full_layer"] == layer:
            CAP["full"].append(ych.numpy())       # (n_q, n_s)
    return w @ v


def install_hooks(model):
    handles = []
    for i, layer in enumerate(model.layers):
        for kind, mod in (("row", layer.attention1), ("feat", layer.attention2)):
            def pre(mod_, inp, i=i, kind=kind):
                CTX["cur"] = (i, kind)
            def post(mod_, inp, out):
                CTX["cur"] = None
            handles.append(mod.register_forward_pre_hook(pre))
            handles.append(mod.register_forward_hook(post))
    return handles


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--n-query", type=int, default=50)
    ap.add_argument("--n-abl-query", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="scripts/exp/mitra_readout_verify.json")
    a = ap.parse_args()
    lf = open(a.out.replace(".json", ".log"), "a")
    def log(s):
        print(s, flush=True); lf.write(s + "\n"); lf.flush()

    torch.set_num_threads(max(1, (torch.get_num_threads() or 8) // 2))
    ds = load_higgs_binary()
    Xtr, ytr = ds.X_train.reset_index(drop=True), ds.y_train.reset_index(drop=True)
    Xte, yte = ds.X_test.reset_index(drop=True), ds.y_test.reset_index(drop=True)
    rng = np.random.default_rng(a.seed)
    si = rng.choice(len(Xtr), a.n, replace=False)
    Xs, ys = Xtr.iloc[si].reset_index(drop=True), ytr.iloc[si].reset_index(drop=True)
    pool = rng.choice(len(Xte), max(2 * a.n_abl_query, 400), replace=False)
    Xp, yp = Xte.iloc[pool].reset_index(drop=True), yte.iloc[pool].reset_index(drop=True)
    CAP["nchan"] = Xtr.shape[1] + 1

    enable_deterministic()   # no augmentation, caller row order, fp32 (see K3c preregister)
    clf = MitraClassifier(n_estimators=1, device="cpu", fine_tune=False, verbose=False, **DET_KW)
    t0 = time.time()
    clf.fit(Xs.values, ys.values)
    model = clf.trainers[0].model
    log(f"[verify] fit {time.time()-t0:.0f}s; model layers={len(model.layers)} "
        f"dim={model.dim} heads={model.n_heads}")
    handles = install_hooks(model)
    TF.scaled_dot_product_attention = sdpa_patched
    torch.nn.functional.scaled_dot_product_attention = sdpa_patched

    out = {"n": a.n, "seed": a.seed, "dataset": "higgs"}

    # --- self-check + baseline (patch installed, capture off, no ablation) ---
    CAP["on"] = False; ABL["layers"] = set()
    p_base = clf.predict_proba(Xp.values)
    TF.scaled_dot_product_attention = ORIG_SDPA
    torch.nn.functional.scaled_dot_product_attention = ORIG_SDPA
    p_ref = clf.predict_proba(Xp.values)
    TF.scaled_dot_product_attention = sdpa_patched
    torch.nn.functional.scaled_dot_product_attention = sdpa_patched
    selfcheck_passthrough = float(np.abs(p_base - p_ref).max())
    acc_base = float(((p_base[:, 1] > 0.5).astype(int) == yp.values).mean())
    log(f"[verify] passthrough max|dp|={selfcheck_passthrough:.2e} acc_base={acc_base:.3f}")
    out["selfcheck_passthrough"] = selfcheck_passthrough
    out["acc_base_pool"] = acc_base

    # clean-correct queries for the profile
    ok = np.flatnonzero((p_base[:, 1] > 0.5).astype(int) == yp.values)
    selq = ok[: a.n_query]
    Xq = Xp.iloc[selq].reset_index(drop=True)
    yq = yp.iloc[selq].reset_index(drop=True)

    # --- capture pass (manual attention on cross calls; must equal fused) ---
    CAP["on"] = True; CAP["store_full_layer"] = len(model.layers) - 1
    t0 = time.time()
    p_cap = clf.predict_proba(Xq.values)
    CAP["on"] = False
    p_base_q = p_base[selq]
    selfcheck_manual = float(np.abs(p_cap - p_base_q).max())
    log(f"[verify] capture pass {time.time()-t0:.0f}s; manual-vs-fused max|dp|={selfcheck_manual:.2e}")
    out["selfcheck_manual"] = selfcheck_manual

    prof = {}
    for l, rec in sorted(CAP["prof"].items()):
        mx_y = np.concatenate(rec["mx_y"]); ent = np.concatenate(rec["ent"])
        mx_all = np.stack(rec["mx_all"]).mean(0)
        prof[l] = dict(layer=l + 1,
                       max_attn_y=float(mx_y.mean()), max_attn_y_se=float(mx_y.std() / len(mx_y)**0.5),
                       max_attn_allch=float(np.mean(mx_all)),
                       entropy_y=float(ent.mean()))
        log(f"  L{l+1:2d} max_attn(y)={prof[l]['max_attn_y']:.4f} "
            f"max_attn(all-ch)={prof[l]['max_attn_allch']:.4f} H(y)={prof[l]['entropy_y']:.3f} "
            f"(uniform max={1/a.n:.4f}, H={np.log(a.n):.3f})")
    out["profile"] = list(prof.values())

    # --- vote surrogate at last layer ---
    W = np.concatenate(CAP["full"], axis=0)[: len(selq)]  # (n_q, n_s), y-channel, heads avg
    ysup = ys.values
    vote1 = (W * (ysup == 1)).sum(1); vote0 = (W * (ysup == 0)).sum(1)
    pred_vote = (vote1 > vote0).astype(int)
    pred_model = (p_cap[:, 1] > 0.5).astype(int)
    agree = float((pred_vote == pred_model).mean())
    out["vote_surrogate_agreement_L12"] = agree
    out["vote_surrogate_acc"] = float((pred_vote == yq.values).mean())
    log(f"[verify] vote surrogate (L12, y-channel): agreement={agree:.3f} "
        f"acc={out['vote_surrogate_acc']:.3f} (model acc on these=1.000 by construction)")

    # --- uniform-forcing ablations on 200-query pool ---
    out["ablation"] = []
    for name, layers in (("none", set()), ("L1", {0}), ("L6", {5}), ("L12", {len(model.layers) - 1})):
        ABL["layers"] = layers
        t0 = time.time()
        p = clf.predict_proba(Xp.values[: a.n_abl_query])
        acc = float(((p[:, 1] > 0.5).astype(int) == yp.values[: a.n_abl_query]).mean())
        out["ablation"].append({"forced_uniform": name, "acc": acc})
        log(f"[verify] ablation {name:4s}: acc={acc:.3f} ({time.time()-t0:.0f}s)")
    ABL["layers"] = set()

    json.dump(out, open(a.out, "w"), indent=2)
    log(f"[verify] done -> {a.out}")


if __name__ == "__main__":
    main()
