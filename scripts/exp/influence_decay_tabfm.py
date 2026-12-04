r"""Measure TabFM deletion influence with the shared support-draw protocol.

Configuration: preregister_k4_tabfm_2026-08-02.md, section 7. The measurement
uses one view, no feature shuffle or class shift, norm="none", fp32
(dtype=None), and MPS. This configuration differs from the vendor defaults.

--shuffle-trunk permutes floating-point ICL-trunk tensors within each
tensor. It preserves their value multisets, but need not preserve operator
norms. Controls are constructed in memory; no modified weights are saved."""
from __future__ import annotations
import argparse, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import torch
import tabfm
from scripts.exp._loaders import get_loader
from scripts.exp._pairstat import pair_stats

EPS = 1e-12


def build_clf(model):
    return tabfm.TabFMClassifier(model=model, n_estimators=1, norm_methods="none",
                                 feat_shuffle_method="none", class_shift=False,
                                 use_amp=False, random_state=0, verbose=False)


def build_clf_vendor(model):
    """AP1 (preregister_ap1_vendor_default_2026-09-05.md): the package's defaults
    (32 views, random feature shuffles, class shift, amp, random_state=42)."""
    return tabfm.TabFMClassifier(model=model)


BUILD = {"fn": build_clf}  # AP1: swapped to build_clf_vendor by --vendor-default


def shuffle_trunk(model, seed=0, scope=None):
    """Within-tensor permutation of every float tensor under `scope`.

    scope=None -> icl_predictor (the trunk control used everywhere);
    scope=model -> FULL shuffle including the induced-point column stages
    (K6, preregister_k6_fullshuffle_2026-08-02.md).
    """
    g = torch.Generator().manual_seed(seed)
    trunk = model.icl_predictor if scope is None else scope
    n = 0
    with torch.no_grad():
        for name, p in trunk.named_parameters():
            if not p.is_floating_point() or p.numel() < 2:
                continue
            flat = p.detach().reshape(-1).cpu()
            perm = torch.randperm(flat.numel(), generator=g)
            p.copy_(flat[perm].reshape(p.shape).to(p.device))
            n += 1
    return n


LAST_P1 = {"v": None}  # p(y=1) of the most recent
# margins() call, so the probability-scale twins (_p) exist for TabFM as they do for the other three
# deletion runners; the margin-scale statistics are computed exactly as before.
STORE = {"dir": None}  # --store-matrix, the influence_decay.py pattern


def margins(clf, Xs, ys, Xq):
    clf.fit(Xs, ys)
    p = np.clip(clf.predict_proba(Xq), EPS, 1.0)
    LAST_P1["v"] = p[:, 1].copy()
    return np.log(p[:, 1]) - np.log(p[:, 0])


def run_cell(model, Xtr, ytr, Xte, yte, n, k, n_query, seed, log):
    rng = np.random.default_rng(seed)
    si = rng.choice(len(Xtr), n, replace=False)
    Xs, ys = Xtr.iloc[si].reset_index(drop=True), ytr.iloc[si].reset_index(drop=True)
    if ys.nunique() < 2:
        return None
    pool = rng.choice(len(Xte), min(4 * n_query + 40, len(Xte)), replace=False)
    Xp, yp = Xte.iloc[pool].reset_index(drop=True), yte.iloc[pool].reset_index(drop=True)
    clf = BUILD["fn"](model)
    m0 = margins(clf, Xs, ys.values, Xp)
    ok = np.flatnonzero(((m0 > 0).astype(int) == yp.values))
    if len(ok) == 0:
        return None
    sel = ok[:n_query]
    Xq, base = Xp.iloc[sel].reset_index(drop=True), m0[sel]
    basep = LAST_P1["v"][sel]
    kk = min(k, n)
    ki = rng.choice(n, kk, replace=False)
    D = np.empty((kk, len(sel)))
    DP = np.empty((kk, len(sel)))
    t0 = time.time()
    for j, i in enumerate(ki):
        keep = np.setdiff1d(np.arange(n), [i])
        D[j] = margins(clf, Xs.iloc[keep].reset_index(drop=True),
                       ys.iloc[keep].reset_index(drop=True).values, Xq)
        DP[j] = LAST_P1["v"]
        if j and j % 16 == 0:
            log(f"    n={n} seed={seed} {j}/{kk} ({(time.time()-t0)/j:.1f}s/call)")
    st = pair_stats(D, base)
    stp = pair_stats(DP, basep)
    st.update({key + "_p": val for key, val in stp.items()})
    if STORE["dir"] is not None:
        import os
        os.makedirs(STORE["dir"], exist_ok=True)
        np.savez_compressed(os.path.join(STORE["dir"], f"n{n}_s{seed}.npz"),
                            D=D, DP=DP, base=base, basep=basep, ki=ki, si=si, sel=sel)
    cv2 = st.pop("n_eff_val")
    st.update(n=n, seed=seed, k=kk, n_query=len(sel),
              n_eff=float(n / (1.0 + cv2)),
              n_eff_pair=float(n / (1.0 + st["CV2_pair"])),
              sec_per_call=float((time.time() - t0) / kk))
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="higgs")
    ap.add_argument("--ns", type=int, nargs="+", default=[64, 128, 256, 512, 1024, 2048])
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--n-query", type=int, default=50)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    ap.add_argument("--shuffle-trunk", action="store_true")
    ap.add_argument("--shuffle-full", action="store_true",
                    help="shuffle EVERY float parameter, incl. column stages (K6)")
    ap.add_argument("--shuffle-columns", action="store_true",
                    help="shuffle trunk PLUS both induced-point column stages (K6b)")
    ap.add_argument("--trunk-depth", type=int, default=0,
                    help="truncate the ICL trunk to L blocks (0 = full); K5")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--vendor-default", action="store_true",
                    help="AP1 (preregister_ap1_vendor_default_2026-09-05.md): load() at its "
                         "default dtype (bfloat16) and TabFMClassifier(model=m) at the package's "
                         "defaults (32 views, random feature shuffles, class shift, amp, "
                         "random_state=42) instead of the one-view fp32 harness; the deletion "
                         "protocol and statistics are unchanged; rows record vendor_default")
    ap.add_argument("--out", default="scripts/exp/k4_tabfm.json")
    ap.add_argument("--tag", default="k4-tabfm")
    ap.add_argument("--store-matrix", action="store_true",
                    help="priority 7 of the 2026-09-05 registrations: store every cell's "
                         "raw deletion-margin and probability matrices, base values and indices "
                         "under <out>_mats/n<n>_s<seed>.npz (influence_decay.py's pattern); "
                         "statistics unchanged")
    a = ap.parse_args()
    if a.store_matrix:
        STORE["dir"] = a.out.replace(".json", "_mats")
    lf = open(a.out.replace(".json", ".log"), "a")

    def log(s):
        print(s, flush=True); lf.write(s + "\n"); lf.flush()

    ds = get_loader(a.dataset)()
    Xtr, ytr = ds.X_train.reset_index(drop=True), ds.y_train.reset_index(drop=True)
    Xte, yte = ds.X_test.reset_index(drop=True), ds.y_test.reset_index(drop=True)
    if a.vendor_default:
        if a.shuffle_trunk or a.shuffle_full or a.shuffle_columns or a.trunk_depth:
            raise SystemExit("--vendor-default is the trained checkpoint only")
        BUILD["fn"] = build_clf_vendor
        model = tabfm.tabfm_v1_0_0_pytorch.load(model_type="classification", device=a.device)
        log(f"[{a.tag}] configuration=vendor-default: load dtype default, TabFMClassifier defaults")
    else:
        model = tabfm.tabfm_v1_0_0_pytorch.load(model_type="classification",
                                                device=a.device, dtype=None)
    if a.trunk_depth:
        blocks = model.icl_predictor.tf_icl.blocks
        if a.trunk_depth > len(blocks):
            raise SystemExit(f"trunk has {len(blocks)} blocks, asked for {a.trunk_depth}")
        model.icl_predictor.tf_icl.blocks = blocks[:a.trunk_depth]
        log(f"[{a.tag}] trunk truncated {len(blocks)} -> {a.trunk_depth} blocks")
    if a.shuffle_columns:
        ntens = shuffle_trunk(model)                       # trunk as in the control
        ntens += shuffle_trunk(model, seed=1, scope=model.col_embedder)
        ntens += shuffle_trunk(model, seed=2, scope=model.col_embedder_2)
        ref = tabfm.tabfm_v1_0_0_pytorch.load(model_type="classification",
                                              device=a.device, dtype=None,
                                              use_cache=False)
        shuffle_trunk(ref)                                 # trunk-only reference
        Xs0, ys0 = Xtr.iloc[:64], ytr.iloc[:64].values
        Xq0 = Xte.iloc[:32]
        d = float(np.abs(margins(build_clf(model), Xs0, ys0, Xq0)
                         - margins(build_clf(ref), Xs0, ys0, Xq0)).max())
        log(f"[{a.tag}] trunk+columns shuffle {ntens} tensors; vs trunk-only max|dm|={d:.4f}")
        if d < 0.05:
            raise SystemExit("column shuffle indistinguishable from trunk-only at gate")
        del ref
    elif a.shuffle_full:
        ntens = shuffle_trunk(model, scope=model)
        # gate against the TRUNK-shuffled model: does the extra scope matter?
        ref = tabfm.tabfm_v1_0_0_pytorch.load(model_type="classification",
                                              device=a.device, dtype=None,
                                              use_cache=False)
        shuffle_trunk(ref)
        Xs0, ys0 = Xtr.iloc[:64], ytr.iloc[:64].values
        Xq0 = Xte.iloc[:32]
        d = float(np.abs(margins(build_clf(model), Xs0, ys0, Xq0)
                         - margins(build_clf(ref), Xs0, ys0, Xq0)).max())
        log(f"[{a.tag}] FULL shuffle {ntens} tensors; vs trunk-shuffle max|dm|={d:.4f}")
        if d < 0.05:
            raise SystemExit("full shuffle indistinguishable from trunk shuffle at gate")
        del ref
    elif a.shuffle_trunk:
        ntens = shuffle_trunk(model)
        # Disagreement gate, same discipline as the Mitra override: a control
        # that silently equals the trained model is worse than no control.
        ref = tabfm.tabfm_v1_0_0_pytorch.load(model_type="classification",
                                              device=a.device, dtype=None,
                                              use_cache=False)
        if a.trunk_depth:
            ref.icl_predictor.tf_icl.blocks = ref.icl_predictor.tf_icl.blocks[:a.trunk_depth]
        Xs0, ys0 = Xtr.iloc[:64], ytr.iloc[:64].values
        Xq0 = Xte.iloc[:32]
        d = float(np.abs(margins(build_clf(model), Xs0, ys0, Xq0)
                         - margins(build_clf(ref), Xs0, ys0, Xq0)).max())
        log(f"[{a.tag}] shuffled {ntens} trunk tensors; disagreement max|dm|={d:.4f}")
        if d < 0.05:
            raise SystemExit("shuffle had no effect on predictions; aborting")
        del ref
    log(f"[{a.tag}] {a.dataset} shuffled={a.shuffle_trunk} k={a.k} seeds={a.seeds} "
        f"device={a.device}")

    rows = []
    for n in a.ns:
        if n > len(Xtr):
            continue
        for s in a.seeds:
            t = time.time()
            r = run_cell(model, Xtr, ytr, Xte, yte, n, a.k, a.n_query, s, log)
            if r is None:
                continue
            r["dataset"] = a.dataset
            r["wall_s"] = time.time() - t
            if a.vendor_default:
                r["vendor_default"] = True
            rows.append(r)
            log(f"  n={n:5d} seed={s} Q_mean={r['Q_mean']:.5f} Q_pair={r['Q_pair']:.5f} "
                f"shift_frac={r['shift_frac']:.2f} n_eff={r['n_eff']:.1f} ({r['wall_s']:.0f}s)")
            json.dump(rows, open(a.out, "w"), indent=2)

    if rows:
        import pandas as pd
        df = pd.DataFrame(rows)
        log("\n=== fitted exponents ===")
        for st in ["Q_mean", "Q_pair", "Q_max", "Q_pair_max", "n_eff", "n_eff_pair"]:
            for lo, lab in ((0, "all n"), (256, "n>=256")):
                sl = [np.polyfit(np.log(d.n), np.log(np.maximum(d[st], 1e-30)), 1)[0]
                      for _, d in df[df.n >= lo].groupby("seed") if len(d) >= 2]
                if sl:
                    sl = np.array(sl)
                    se = sl.std(ddof=1) / np.sqrt(len(sl)) if len(sl) > 1 else float("nan")
                    log(f"  d log {st:7s} / d log n [{lab:7s}] = {sl.mean():+.3f}  SE {se:.3f}")
    log(f"[{a.tag}] done -> {a.out}")


if __name__ == "__main__":
    main()
