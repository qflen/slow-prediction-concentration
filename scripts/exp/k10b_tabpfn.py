"""K10b: support-draw predictive spread vs n for TabPFN v2.5, with an
order-noise floor per n (preregister_k10b_tabpfn_2026-08-04.md).

Mirrors variance_vs_n.py exactly (same rng seeds 10_000+r, same statistic),
adds F(n): per-query SD over 6 seeded permutations of one fixed support.
"""
from __future__ import annotations
import argparse, json, time
import numpy as np
import torch

from scripts.exp._loaders import get_loader
from scripts.exp._draws import check_disjoint_capacity, draw_disjoint_supports
from scripts.exp import _t9_arms as t9
from tabpfn import TabPFNClassifier

DEFAULT_CKPT = "tabpfn-v2.5-classifier-v2.5_default.ckpt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="higgs")
    ap.add_argument("--ns", type=int, nargs="+", default=[64, 128, 256, 512, 1024])
    ap.add_argument("--reps", type=int, default=24)
    ap.add_argument("--order-reps", type=int, default=6)
    ap.add_argument("--n-query", type=int, default=50)
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--t9-arm", default=None, choices=list(t9.ARMS),
                    help="T9 preprocessing-channel ladder arm "
                         "(preregister_t9_ladder_2026-08-05.md). Arm D: "
                         "pipelines captured on rep 0 per n, frozen for "
                         "reps 1..R-1 and the order-floor permutations.")
    ap.add_argument("--store-probs", action="store_true",
                    help="ask-4 / ask-A artifact (preregister_asks_1_4_"
                         "2026-08-09.md): store the raw per-support, "
                         "per-query probability matrix, support seeds and "
                         "indices per draw, and the floor matrix")
    ap.add_argument("--disjoint", action="store_true",
                    help="(preregister_c9_disjoint_higgs_2026-08-22.md): per n, "
                         "the R supports are drawn pairwise DISJOINT from the pool "
                         "(scripts/exp/_draws.py: draw r uses rng 10_000+r over the "
                         "rows unused by draws 0..r-1, single class-balance redraw); "
                         "a NEW draw over a larger pool (--dataset higgs_full), not "
                         "a reproduction of the overlapping draws. Implies "
                         "--store-probs; the order floor uses draw 0's support. "
                         "Exits if reps*n exceeds the pool")
    ap.add_argument("--n-estimators", type=int, default=1,
                    help="arm VE (preregister_c9_denominator_2026-08-22.md): "
                         "TabPFN's n_estimators (8 = the vendor default ensemble, "
                         "seeded by random_state=0 as in the ensemble exponent "
                         "arm); 1 = the single-estimator convention of every "
                         "earlier spread arm")
    ap.add_argument("--out", default="scripts/exp/k10b_tabpfn.json")
    ap.add_argument("--tag", default="k10b")
    a = ap.parse_args()
    if a.disjoint:
        a.store_probs = True
    lf = open(a.out.replace(".json", ".log"), "a")

    def log(s):
        print(s, flush=True); lf.write(s + "\n"); lf.flush()

    ds = get_loader(a.dataset)()
    Xtr, ytr = ds.X_train.reset_index(drop=True), ds.y_train.reset_index(drop=True)
    Xq = ds.X_test.reset_index(drop=True).iloc[:a.n_query]
    Xtr_v, ytr_v = Xtr.values, ytr.values

    def make_clf(extra=None):
        return TabPFNClassifier(model_path=a.ckpt, n_estimators=a.n_estimators, device=a.device,
                                random_state=0, inference_precision=torch.float32,
                                ignore_pretraining_limits=True, **(extra or {}))

    extra = None
    if a.t9_arm:
        ref = make_clf()
        ref.fit(Xtr_v[:64], ytr_v[:64])
        p_ref = ref.predict_proba(Xq.values)[:, 1]
        del ref
        t9.install(a.t9_arm)
        extra = t9.classifier_kwargs(a.t9_arm)
    clf = make_clf(extra)

    def prob(Xs, ys):
        clf.fit(Xs, ys)
        return clf.predict_proba(Xq.values)[:, 1]

    if a.t9_arm:
        p1 = prob(Xtr_v[:64], ytr_v[:64])
        p2 = prob(Xtr_v[:64], ytr_v[:64])
        det = float(np.abs(p2 - p1).max())
        eff = float(np.abs(p1 - p_ref).max())
        log(f"[{a.tag}] t9 arm {a.t9_arm}: repeat determinism max|dp|={det:.2e}, "
            f"effect vs unmodified max|dp|={eff:.4f}")
        if det != 0.0:
            raise SystemExit("t9 gate: arm not exactly deterministic; aborting")
        if a.t9_arm in "ABC" and eff == 0.0:
            raise SystemExit("t9 gate: arm has no effect on predictions; aborting")
        if a.t9_arm in ("0", "D") and eff != 0.0:
            raise SystemExit("t9 gate: passthrough arm changed predictions; aborting")

    log(f"[{a.tag}] tabpfn {a.dataset} ckpt={a.ckpt} reps={a.reps} "
        f"order_reps={a.order_reps} n_query={a.n_query} device={a.device} "
        f"t9_arm={a.t9_arm} n_estimators={a.n_estimators}")
    if a.n_estimators != 1:
        # VE determinism pre-gate (registered halt): two identical calls at n=256
        si_g = np.random.default_rng(0).choice(len(Xtr_v), 256, replace=False)
        g1 = prob(Xtr_v[si_g], ytr_v[si_g]); g2 = prob(Xtr_v[si_g], ytr_v[si_g])
        det = float(np.abs(g2 - g1).max())
        log(f"[{a.tag}] ensemble determinism gate at n=256: repeat max|dp|={det:.2e}")
        if det >= 1e-6:
            raise SystemExit("ensemble gate: not repeat-deterministic at 1e-6; halting")
    if a.disjoint:
        log(f"[{a.tag}] disjoint supports over pool_rows={len(Xtr_v)} "
            f"(max reps*n = {a.reps * max(a.ns)})")
        check_disjoint_capacity(len(Xtr_v), a.ns, a.reps)
    rows = []
    for n in a.ns:
        if n > len(Xtr_v):
            continue
        t0 = time.time()
        d_ident = None
        P = np.empty((a.reps, len(Xq)))
        if a.disjoint:
            si_list = draw_disjoint_supports(ytr_v, n, a.reps)
        else:
            si_list = []
            for r in range(a.reps):
                rng = np.random.default_rng(10_000 + r)
                si = rng.choice(len(Xtr_v), n, replace=False)
                if len(np.unique(ytr_v[si])) < 2:
                    si = rng.choice(len(Xtr_v), n, replace=False)
                si_list.append(si)
        for r in range(a.reps):
            si = si_list[r]
            # arm D: rep 0 is the capture draw; every later draw and every
            # floor permutation reuses its fitted preprocessing state.
            t9.set_mode("capture" if r == 0 else "frozen")
            P[r] = prob(Xtr_v[si], ytr_v[si])
            if a.t9_arm == "D" and r == 0:
                t9.set_mode("frozen")
                d_ident = float(np.abs(prob(Xtr_v[si], ytr_v[si]) - P[0]).max())
        sd = P.std(axis=0, ddof=1)
        # order-noise floor: fixed support (rep 0's), permuted order_reps times
        if a.disjoint:
            si0 = si_list[0]
        else:
            rng0 = np.random.default_rng(10_000)
            si0 = rng0.choice(len(Xtr_v), n, replace=False)
            if len(np.unique(ytr_v[si0])) < 2:
                si0 = rng0.choice(len(Xtr_v), n, replace=False)
        Q = np.empty((a.order_reps, len(Xq)))
        for j in range(a.order_reps):
            pr = np.random.default_rng(77_000 + j).permutation(n)
            t9.set_mode("frozen" if a.t9_arm == "D" else None)
            Q[j] = prob(Xtr_v[si0][pr], ytr_v[si0][pr])
        t9.set_mode(None)
        fl = Q.std(axis=0, ddof=1)
        rec = dict(n=n, reps=a.reps, order_reps=a.order_reps,
                   sd_mean=float(sd.mean()), sd_median=float(np.median(sd)),
                   floor_mean=float(fl.mean()), floor_median=float(np.median(fl)),
                   ratio=float(sd.mean() / max(fl.mean(), 1e-12)),
                   mean_prob=float(P.mean()), sec=float(time.time() - t0),
                   sd_per_query=[float(v) for v in sd],
                   floor_per_query=[float(v) for v in fl])
        if a.t9_arm:
            rec["t9_arm"] = a.t9_arm
        if d_ident is not None:
            rec["d_ident"] = d_ident
        if a.store_probs:
            rec.update(
                probs=[[float(v) for v in row] for row in P],
                support_seeds=[10_000 + r for r in range(a.reps)],
                support_indices=[[int(v) for v in si] for si in si_list],
                floor_probs=[[float(v) for v in row] for row in Q],
                floor_perm_seeds=[77_000 + j for j in range(a.order_reps)],
                floor_support_indices=[int(v) for v in si0])
        if a.disjoint:
            rec.update(disjoint=True, pool_rows=int(len(Xtr_v)))
        rows.append(rec)
        log(f"  n={n:5d} V={rec['sd_mean']:.5f} floor={rec['floor_mean']:.5f} "
            f"V/F={rec['ratio']:.1f} ({rec['sec']:.0f}s)")
        json.dump(rows, open(a.out, "w"), indent=2)

    ok = [r for r in rows if r["ratio"] >= 3.0]
    if len(ok) >= 3:
        x = np.log([r["n"] for r in ok])
        s = np.polyfit(x, np.log([r["sd_mean"] for r in ok]), 1)[0]
        log(f"  d log V / d log n over unconfounded cells ({len(ok)}) = {s:+.3f}"
            f"   (guaranteed rate is <= -0.5)")
    else:
        log("  fewer than 3 unconfounded cells: K10b inconclusive per registration")
    log(f"[{a.tag}] done -> {a.out}")


if __name__ == "__main__":
    main()
