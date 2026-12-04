r"""TabPFN arm of the influence-decay measurement (K8).

Registration: registrations/preregister_k8_tabpfn_2026-08-03.md.
Protocol identical to the TabICL/Mitra/TabFM runners so cells are paired.

Config: single view (n_estimators=1), fp32, MPS, ignore_pretraining_limits so
n>1000 is allowed. Verified exactly deterministic across repeat fit+predict.

--shuffle-full permutes every float parameter within-tensor (full scope, per
the K6 finding that a trunk-scoped control can miss the carrier). Done in
memory; nothing is written, so no licensed weights are redistributed."""
from __future__ import annotations
import argparse, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import torch
from tabpfn import TabPFNClassifier
from scripts.exp._loaders import get_loader
from scripts.exp._pairstat import pair_stats
from scripts.exp import _t9_arms as t9

EPS = 1e-12
DEFAULT_CKPT = "tabpfn-v2.5-classifier-v2.5_default.ckpt"
POSITION_CLEAN = {"on": False}
# T9 preprocessing-channel ladder (preregister_t9_ladder_2026-08-05.md).
# Arm D needs per-call capture/frozen switching inside run_cell.
T9 = {"arm": None}


def build(ckpt, device, seed=0, n_estimators=1, extra_kwargs=None):
    return TabPFNClassifier(model_path=ckpt, n_estimators=n_estimators,
                            device=device,
                            random_state=seed, inference_precision=torch.float32,
                            ignore_pretraining_limits=True, **(extra_kwargs or {}))


# R4 (preregister_controls_2026-08-04.md): fixed query set, computed
# once from the (n=64, seed 0) cell's clean-correct filter and reused for
# every cell. All rng draws in run_cell are kept in place so supports and
# deleted-row subsets match the production cells exactly; only the queries
# differ.
FIXED_Q = {"on": False, "idx": None}

# --store-matrix
# writes every cell's raw deletion matrices as influence_decay.py's arm RMS
# does (D, DP, base, basep, ki, si, sel; plus the position-clean Dclean and
# DPclean when scheme B is on), so the root-mean-square pair statistic can be
# computed by the scorer. No registered statistic changes when it is off.
STORE = {"dir": None}


def shuffle_all(clf, seed=0):
    """Within-tensor permutation of every float parameter of the fitted model."""
    g = torch.Generator().manual_seed(seed)
    m = clf.model_
    n = 0
    with torch.no_grad():
        for _, p in m.named_parameters():
            if not p.is_floating_point() or p.numel() < 2:
                continue
            flat = p.detach().reshape(-1).cpu()
            p.copy_(flat[torch.randperm(flat.numel(), generator=g)].reshape(p.shape).to(p.device))
            n += 1
    return n


# TabPFN's fit() constructs a NEW model object and reloads clean weights from
# the checkpoint, so a shuffle applied once is wiped by the next fit (verified:
# shuffle effect 0.766 without refit, 0.000 after). SHUFFLE_SEED is re-applied
# after every fit with the same generator seed, giving the identical permutation
# each time, so the arm measures one fixed randomized function.
SHUFFLE_SEED = {"on": False, "seed": 0}


LAST_P1 = {"v": None}  # K13: probability of class 1 from the most recent margins() call


def margins(clf, Xs, ys, Xq):
    clf.fit(Xs, ys)
    if SHUFFLE_SEED["on"]:
        shuffle_all(clf, seed=SHUFFLE_SEED["seed"])
    p = np.clip(clf.predict_proba(Xq), EPS, 1.0)
    LAST_P1["v"] = p[:, 1].copy()
    return np.log(p[:, 1]) - np.log(p[:, 0])


def run_cell(clf, Xtr, ytr, Xte, yte, n, k, n_query, seed, log):
    rng = np.random.default_rng(seed)
    si = rng.choice(len(Xtr), n, replace=False)
    Xs, ys = Xtr.values[si], ytr.values[si]
    if len(np.unique(ys)) < 2:
        return None
    pool = rng.choice(len(Xte), min(4 * n_query + 40, len(Xte)), replace=False)
    if FIXED_Q["on"]:
        Xq = Xte.values[FIXED_Q["idx"]]
        base = margins(clf, Xs, ys, Xq)
        basep = LAST_P1["v"]
        sel = FIXED_Q["idx"]
    else:
        Xp, yp = Xte.values[pool], yte.values[pool]
        m0 = margins(clf, Xs, ys, Xp)
        p0 = LAST_P1["v"]
        ok = np.flatnonzero((m0 > 0).astype(int) == yp)
        if len(ok) == 0:
            return None
        sel = ok[:n_query]
        Xq, base = Xp[sel], m0[sel]
        basep = p0[sel]
    kk = min(k, n)
    ki = rng.choice(n, kk, replace=False)
    D = np.empty((kk, len(sel)))
    DP = np.empty((kk, len(sel)))
    Dclean = np.empty((kk, len(sel))) if POSITION_CLEAN["on"] else None
    DPclean = np.empty((kk, len(sel))) if POSITION_CLEAN["on"] else None
    d_ident = None
    t0 = time.time()
    for j, i in enumerate(ki):
        keep = np.setdiff1d(np.arange(n), [i])
        if POSITION_CLEAN["on"]:
            # Scheme B base call runs FIRST (behavior-preserving reorder; both
            # calls are deterministic and independent) so T9 arm D can capture
            # the base-fit pipelines before the frozen deleted call.
            order_end = np.concatenate([keep, [i]])
            t9.set_mode("capture")
            baseB = margins(clf, Xs[order_end], ys[order_end], Xq)
            basePB = LAST_P1["v"]
            if T9["arm"] == "D" and j == 0:
                # per-cell identity floor: frozen path on the SAME support
                t9.set_mode("frozen")
                d_ident = float(np.abs(
                    margins(clf, Xs[order_end], ys[order_end], Xq) - baseB).max())
            t9.set_mode("frozen")
            D[j] = margins(clf, Xs[keep], ys[keep], Xq)
            DP[j] = LAST_P1["v"]
            t9.set_mode(None)
            Dclean[j] = np.abs(D[j] - baseB)
            DPclean[j] = np.abs(DP[j] - basePB)
        else:
            D[j] = margins(clf, Xs[keep], ys[keep], Xq)
            DP[j] = LAST_P1["v"]
        if j and j % 8 == 0:
            log(f"    n={n} seed={seed} {j}/{kk} ({(time.time()-t0)/j:.1f}s/call)")
    st = pair_stats(D, base)
    stp = pair_stats(DP, basep)
    st.update({key + "_p": val for key, val in stp.items()})
    if POSITION_CLEAN["on"]:
        # Position-clean per-row stats replace the base-vs-deleted ones; the
        # pairwise stats (deleted-vs-deleted) remain order-contaminated for an
        # order-sensitive model and are kept under their own names, flagged.
        mi, mx = Dclean.mean(axis=0), Dclean.max(axis=0)
        st["Q_mean"] = float(mi.mean()); st["Q_max"] = float(mx.mean())
        mip, mxp = DPclean.mean(axis=0), DPclean.max(axis=0)
        st["Q_mean_p"] = float(mip.mean()); st["Q_max_p"] = float(mxp.mean())
        st["Q_clean"] = True
    if STORE["dir"] is not None:
        import os
        os.makedirs(STORE["dir"], exist_ok=True)
        extra = {}
        if POSITION_CLEAN["on"]:
            extra = dict(Dclean=Dclean, DPclean=DPclean)
        np.savez_compressed(os.path.join(STORE["dir"], f"n{n}_s{seed}.npz"),
                            D=D, DP=DP, base=base, basep=basep, ki=ki, si=si, sel=sel, **extra)
    cv2 = st.pop("n_eff_val")
    st.update(n=n, seed=seed, k=kk, n_query=len(sel),
              n_eff=float(n / (1.0 + cv2)),
              n_eff_pair=float(n / (1.0 + st["CV2_pair"])),
              sec_per_call=float((time.time() - t0) / kk))
    if d_ident is not None:
        st["d_ident"] = d_ident
    if POSITION_CLEAN["on"]:
        # Additive artifact fields for the T6-0 diagnostics (link-function
        # audit needs per-query base margins; the extremity Spearman needs
        # per-deleted-row influence and the deletion indices). No registered
        # statistic is computed from these here.
        st["row_indices"] = [int(v) for v in ki]
        st["row_influence"] = [float(v) for v in Dclean.mean(axis=1)]
        st["row_influence_p"] = [float(v) for v in DPclean.mean(axis=1)]
        st["base_margins"] = [float(v) for v in base]
        st["base_p"] = [float(v) for v in basep]
        st["support_seed"] = int(seed)
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="higgs")
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--ns", type=int, nargs="+", default=[64, 128, 256, 512])
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--n-query", type=int, default=50)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    ap.add_argument("--shuffle-full", action="store_true")
    ap.add_argument("--position-clean", action="store_true",
                    help="scheme B: per-row base with target row pre-moved to the end, "
                         "so kept rows hold identical positions in base and deleted calls. "
                         "Required for TabPFN, which is order-sensitive (C1 fail, "
                         "preregister_k12_tabpfn3_2026-08-04.md).")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--n-estimators", type=int, default=1,
                    help="R2: vendor-default ensemble is 8; every other arm uses 1")
    ap.add_argument("--fixed-queries", action="store_true",
                    help="R4: freeze the query set to the (n=64, seed 0) "
                         "clean-correct selection and reuse it for every cell")
    ap.add_argument("--t9-arm", default=None, choices=list(t9.ARMS),
                    help="T9 preprocessing-channel ladder arm "
                         "(preregister_t9_ladder_2026-08-05.md). Requires "
                         "--position-clean. Arm 0 is the same-device baseline.")
    ap.add_argument("--store-matrix", action="store_true",
                    help="priority 7 of the 2026-09-05 registrations: store every "
                         "cell's raw deletion-margin and probability matrices, base "
                         "margins and indices under <out>_mats/n<n>_s<seed>.npz, as "
                         "influence_decay.py --store-matrix does; statistics unchanged")
    ap.add_argument("--out", default="scripts/exp/k8_tabpfn.json")
    ap.add_argument("--tag", default="k8-tabpfn")
    a = ap.parse_args()
    if a.store_matrix:
        STORE["dir"] = a.out.replace(".json", "_mats")
    lf = open(a.out.replace(".json", ".log"), "a")

    def log(s):
        print(s, flush=True); lf.write(s + "\n"); lf.flush()

    ds = get_loader(a.dataset)()
    Xtr, ytr = ds.X_train.reset_index(drop=True), ds.y_train.reset_index(drop=True)
    Xte, yte = ds.X_test.reset_index(drop=True), ds.y_test.reset_index(drop=True)

    extra = None
    if a.t9_arm:
        if not a.position_clean:
            raise SystemExit("--t9-arm requires --position-clean (scheme B)")
        # Reference margins from an unmodified model BEFORE any class patch
        # (arms B and D patch classes), for the effect gate below.
        ref = build(a.ckpt, a.device)
        m_ref = margins(ref, Xtr.values[:64], ytr.values[:64], Xte.values[:32])
        del ref
        t9.install(a.t9_arm)
        extra = t9.classifier_kwargs(a.t9_arm)
        T9["arm"] = a.t9_arm
    clf = build(a.ckpt, a.device, n_estimators=a.n_estimators, extra_kwargs=extra)
    if a.t9_arm:
        # Gates (smoke checks, not scored): exact repeat determinism; the arm
        # must change predictions (A/B/C) or pass through untouched (0/D).
        m1 = margins(clf, Xtr.values[:64], ytr.values[:64], Xte.values[:32])
        m2 = margins(clf, Xtr.values[:64], ytr.values[:64], Xte.values[:32])
        det = float(np.abs(m2 - m1).max())
        eff = float(np.abs(m1 - m_ref).max())
        log(f"[{a.tag}] t9 arm {a.t9_arm}: repeat determinism max|dm|={det:.2e}, "
            f"effect vs unmodified max|dm|={eff:.4f}")
        if det != 0.0:
            raise SystemExit("t9 gate: arm not exactly deterministic; aborting")
        if a.t9_arm in "ABC" and eff == 0.0:
            raise SystemExit("t9 gate: arm has no effect on predictions; aborting")
        if a.t9_arm in ("0", "D") and eff != 0.0:
            raise SystemExit("t9 gate: passthrough arm changed predictions; aborting")
        if a.t9_arm == "D":
            t9.set_mode("capture")
            mb = margins(clf, Xtr.values[:64], ytr.values[:64], Xte.values[:32])
            t9.set_mode("frozen")
            mi_ = margins(clf, Xtr.values[:64], ytr.values[:64], Xte.values[:32])
            t9.set_mode(None)
            ident = float(np.abs(mi_ - mb).max())
            log(f"[{a.tag}] t9 arm D identity smoke max|dm|={ident:.2e}")
            if ident > 1e-6:
                raise SystemExit("t9 gate: frozen path not faithful; aborting")
    if a.fixed_queries:
        rng = np.random.default_rng(0)
        si = rng.choice(len(Xtr), 64, replace=False)
        Xs0, ys0 = Xtr.values[si], ytr.values[si]
        pool = rng.choice(len(Xte), min(4 * a.n_query + 40, len(Xte)), replace=False)
        m0 = margins(clf, Xs0, ys0, Xte.values[pool])
        ok = np.flatnonzero((m0 > 0).astype(int) == yte.values[pool])
        FIXED_Q["on"] = True
        FIXED_Q["idx"] = pool[ok[:a.n_query]]
        log(f"[{a.tag}] FIXED queries: {len(FIXED_Q['idx'])} indices from (n=64, seed 0)")
    # materialise model_ so weights can be permuted
    clf.fit(Xtr.values[:64], ytr.values[:64])
    if a.position_clean:
        POSITION_CLEAN["on"] = True
        log(f"[{a.tag}] position-clean deletion scheme ON (2 calls per row)")
    if a.shuffle_full:
        # Reference margins FIRST, while the shuffle flag is still off, so the
        # gate compares shuffled against trained rather than shuffled against
        # shuffled (the flag is global and would otherwise hit both).
        ref = build(a.ckpt, a.device)
        m_ref = margins(ref, Xtr.values[:64], ytr.values[:64], Xte.values[:32])
        del ref
        ntens = shuffle_all(clf)
        SHUFFLE_SEED["on"] = True
        m_shuf = margins(clf, Xtr.values[:64], ytr.values[:64], Xte.values[:32])
        d = float(np.abs(m_shuf - m_ref).max())
        log(f"[{a.tag}] FULL shuffle {ntens} tensors; disagreement max|dm|={d:.4f}")
        if d < 0.05:
            raise SystemExit("shuffle had no effect on predictions; aborting")
        # determinism of the re-applied permutation across fits
        m_shuf2 = margins(clf, Xtr.values[:64], ytr.values[:64], Xte.values[:32])
        dd = float(np.abs(m_shuf2 - m_shuf).max())
        log(f"[{a.tag}] shuffled-arm refit determinism max|dm|={dd:.2e}")
        if dd > 1e-6:
            raise SystemExit("shuffled arm not deterministic across refits; aborting")
    log(f"[{a.tag}] {a.dataset} ckpt={a.ckpt} shuffled={a.shuffle_full} "
        f"k={a.k} seeds={a.seeds} device={a.device} n_estimators={a.n_estimators} "
        f"fixed_queries={a.fixed_queries}")

    rows = []
    for n in a.ns:
        if n > len(Xtr):
            continue
        for s in a.seeds:
            t = time.time()
            r = run_cell(clf, Xtr, ytr, Xte, yte, n, a.k, a.n_query, s, log)
            if r is None:
                continue
            r["dataset"] = a.dataset
            r["ckpt"] = a.ckpt
            r["n_estimators"] = a.n_estimators
            r["fixed_queries"] = a.fixed_queries
            if a.t9_arm:
                r["t9_arm"] = a.t9_arm
            r["wall_s"] = time.time() - t
            rows.append(r)
            log(f"  n={n:5d} seed={s} Q_mean={r['Q_mean']:.5f} Q_pair={r['Q_pair']:.5f} "
                f"shift_frac={r['shift_frac']:.2f} n_eff={r['n_eff']:.1f} ({r['wall_s']:.0f}s)")
            json.dump(rows, open(a.out, "w"), indent=2)

    if rows:
        import pandas as pd
        df = pd.DataFrame(rows)
        log("\n=== fitted exponents ===")
        for st in ["Q_mean", "Q_pair", "Q_max", "n_eff"]:
            sl = [np.polyfit(np.log(d.n), np.log(np.maximum(d[st], 1e-30)), 1)[0]
                  for _, d in df.groupby("seed") if len(d) >= 3]
            if sl:
                sl = np.array(sl)
                se = sl.std(ddof=1) / np.sqrt(len(sl)) if len(sl) > 1 else float("nan")
                log(f"  d log {st:7s} / d log n = {sl.mean():+.3f}  SE {se:.3f}")
    log(f"[{a.tag}] done -> {a.out}")


if __name__ == "__main__":
    main()
