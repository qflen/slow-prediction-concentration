r"""TabPFN v1 (pip 0.1.8) arms: influence (scheme B) and spread (K10 protocol).

Ask 1 of preregister_asks_1_4_2026-08-09.md. Runs in .venv-tabpfn-v1
(python 3.12.13, torch 2.5.1, numpy 1.26.4, scikit-learn 1.3.2,
tabpfn 0.1.8 [yanked on PyPI for "no max python version" only]); the
checkpoint is the v1.0.0-tag epoch-42 file installed under the package's
expected local name, sha256
3c9aadaeddbf51462af8c0ee4b3ca3c697890f77e92318abbb0821b75261c392.
Self-contained except for scripts/exp/_pairstat.py (pure numpy, imported
by path), so the pair statistics are byte-identical to production.

Datasets: higgs/magic load the production splits exported verbatim by
export_v1_data.py (float64 npz). "synthetic" generates Nagler's Fig-1
model in-runner: X ~ N(0, I_5), p0(1|x) = 1/2 + sin(1^T x)/2, Y ~
Bernoulli(p0); train pool 20_000 rows (default_rng(4242)), 100 fixed
queries with labels and true p0 (default_rng(4243)).

Conventions mirrored from production runners:
- margin = logit of clip(p1, EPS, 1-EPS), EPS = 1e-7 (0.1.8 has no raw
  logit API; the clip bar is registered).
- influence: run_cell of influence_decay_tabpfn.py verbatim (same rng
  draw order: support, query pool, correct-classified first-50 selection,
  deletion subset), scheme-B position-clean unconditionally (v1's order
  floor measured at float level, 1.7e-6 on random data; scheme B is valid
  under order-invariance and keeps the cells comparable to v2.5's).
- spread: k10b_tabpfn.py verbatim (supports rng 10_000+r, single
  class-balance redraw, floors rng 77_000+j on rep-0's support), probs
  always stored (ask-A convention).
- determinism gate before any cell: two identical fits must agree exactly.
- v1 structural note: 0.1.8 has no AddFingerprintFeaturesStep, so every
  v1 cell is free of the fingerprint channel by construction.
"""
from __future__ import annotations
import argparse, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _pairstat import pair_stats

EPS = 1e-7
LAST_P1 = {"v": None}


def load_data(dataset, dims=5):
    if dataset == "synthetic":
        # Arm DS (preregister_c8_classical_spread_2026-08-22.md section 5):
        # dims > 5 appends dims - 5 pure-noise coordinates AFTER the five
        # signal coordinates are drawn, so the signal part of every row, the
        # labels, and the queries are byte-identical to the dims = 5 design
        # (the noise coordinates are drawn from a separate stream).
        rng_tr = np.random.default_rng(4242)
        Xtr = rng_tr.standard_normal((20_000, 5))
        p_tr = 0.5 + np.sin(Xtr.sum(axis=1)) / 2.0
        ytr = (rng_tr.random(20_000) < p_tr).astype(np.int64)
        rng_te = np.random.default_rng(4243)
        Xte = rng_te.standard_normal((100, 5))
        p_te = 0.5 + np.sin(Xte.sum(axis=1)) / 2.0
        yte = (rng_te.random(100) < p_te).astype(np.int64)
        if dims > 5:
            rng_nz = np.random.default_rng(4244)
            Xtr = np.hstack([Xtr, rng_nz.standard_normal((20_000, dims - 5))])
            Xte = np.hstack([Xte, rng_nz.standard_normal((100, dims - 5))])
        return Xtr, ytr, Xte, yte, p_te
    z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             f"v1_data_{dataset}.npz"))
    return (z["X_train"], z["y_train"], z["X_test"], z["y_test"], None)


def load_disjoint_pool():
    """The DH pool (ticp/data/higgs_full.py) as exported by export_v1_data.py --higgs-full."""
    z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "v1_data_higgs_full.npz"))
    return (z["X_train"], z["y_train"], z["X_test"], z["y_test"], None)


def make_clf():
    from tabpfn import TabPFNClassifier
    return TabPFNClassifier(device="cpu", N_ensemble_configurations=1, seed=0)


def margins(clf, Xs, ys, Xq):
    # overwrite_warning: 0.1.8's fit() RAISES above n = 1024 without it;
    # the amendment's beyond-cap cells (registered, cap excess disclosed)
    # require the flag, and it is a no-op at n <= 1024.
    clf.fit(Xs, ys, overwrite_warning=True)
    p = np.clip(clf.predict_proba(Xq), EPS, 1.0)
    LAST_P1["v"] = p[:, 1].copy()
    return np.log(p[:, 1]) - np.log(p[:, 0])


def determinism_gate(clf, Xtr, ytr, log):
    X64, y64 = Xtr[:64], ytr[:64]
    if len(np.unique(y64)) < 2:
        X64, y64 = Xtr[:128], ytr[:128]
    m1 = margins(clf, X64, y64, Xtr[-32:])
    m2 = margins(clf, X64, y64, Xtr[-32:])
    det = float(np.abs(m2 - m1).max())
    log(f"  determinism gate: repeat max|dm|={det:.2e}")
    if det != 0.0:
        raise SystemExit("v1 gate: not exactly deterministic; aborting")


def run_influence_cell(clf, Xtr, ytr, Xte, yte, n, k, n_query, seed, log):
    """influence_decay_tabpfn.run_cell mirrored, scheme B unconditional."""
    rng = np.random.default_rng(seed)
    si = rng.choice(len(Xtr), n, replace=False)
    Xs, ys = Xtr[si], ytr[si]
    if len(np.unique(ys)) < 2:
        return None
    pool = rng.choice(len(Xte), min(4 * n_query + 40, len(Xte)), replace=False)
    Xp, yp = Xte[pool], yte[pool]
    m0 = margins(clf, Xs, ys, Xp)
    p0 = LAST_P1["v"]
    ok = np.flatnonzero((m0 > 0).astype(int) == yp)
    if len(ok) == 0:
        return None
    sel = ok[:n_query]
    Xq, base, basep = Xp[sel], m0[sel], p0[sel]
    kk = min(k, n)
    ki = rng.choice(n, kk, replace=False)
    D = np.empty((kk, len(sel)))
    DP = np.empty((kk, len(sel)))
    Dclean = np.empty((kk, len(sel)))
    DPclean = np.empty((kk, len(sel)))
    t0 = time.time()
    for j, i in enumerate(ki):
        keep = np.setdiff1d(np.arange(n), [i])
        order_end = np.concatenate([keep, [i]])
        baseB = margins(clf, Xs[order_end], ys[order_end], Xq)
        basePB = LAST_P1["v"]
        D[j] = margins(clf, Xs[keep], ys[keep], Xq)
        DP[j] = LAST_P1["v"]
        Dclean[j] = np.abs(D[j] - baseB)
        DPclean[j] = np.abs(DP[j] - basePB)
        if j and j % 8 == 0:
            log(f"    n={n} seed={seed} {j}/{kk} ({(time.time()-t0)/j:.2f}s/call)")
    st = pair_stats(D, base)
    stp = pair_stats(DP, basep)
    st.update({key + "_p": val for key, val in stp.items()})
    mi, mx = Dclean.mean(axis=0), Dclean.max(axis=0)
    st["Q_mean"] = float(mi.mean()); st["Q_max"] = float(mx.mean())
    mip, mxp = DPclean.mean(axis=0), DPclean.max(axis=0)
    st["Q_mean_p"] = float(mip.mean()); st["Q_max_p"] = float(mxp.mean())
    st["Q_clean"] = True
    cv2 = st.pop("n_eff_val")
    st.update(n=n, seed=seed, k=kk, n_query=len(sel),
              n_eff=float(n / (1.0 + cv2)),
              n_eff_pair=float(n / (1.0 + st["CV2_pair"])),
              sec_per_call=float((time.time() - t0) / kk),
              row_indices=[int(v) for v in ki],
              row_influence=[float(v) for v in Dclean.mean(axis=1)],
              row_influence_p=[float(v) for v in DPclean.mean(axis=1)],
              base_margins=[float(v) for v in base],
              base_p=[float(v) for v in basep],
              support_seed=int(seed))
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["influence", "spread"], required=True)
    ap.add_argument("--dataset", choices=["higgs", "magic", "synthetic"],
                    required=True)
    ap.add_argument("--ns", type=int, nargs="+",
                    default=[64, 128, 256, 512, 1024])
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    ap.add_argument("--reps", type=int, default=48)
    ap.add_argument("--order-reps", type=int, default=8)
    ap.add_argument("--n-query", type=int, default=50)
    ap.add_argument("--dims", type=int, default=5,
                    help="synthetic only (arm DS): total dimension; dims - 5 "
                         "pure-noise coordinates appended to Nagler's design")
    ap.add_argument("--disjoint", action="store_true",
                    help="priority 9 of the 2026-09-05 registrations (the 2026-09-05 registrations; arm DH's protocol, "
                         "preregister_c9_disjoint_higgs_2026-08-22.md): spread mode over the "
                         "exported higgs_full pool (v1_data_higgs_full.npz, export_v1_data.py "
                         "--higgs-full) with the R supports at each n drawn pairwise DISJOINT by "
                         "scripts/exp/_draws.draw_disjoint_supports (seeds 10_000 + r); the order "
                         "floor uses draw 0's support. The grid runs past v1's 1024-row cap, the "
                         "package's gate, disclosed as the amendment arms are.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    lf = open(a.out.replace(".json", ".log"), "a")

    def log(s):
        print(s, flush=True); lf.write(s + "\n"); lf.flush()

    Xtr, ytr, Xte, yte, p_true = load_disjoint_pool() if a.disjoint else load_data(a.dataset, a.dims)
    clf = make_clf()
    log(f"[{a.tag}] tabpfn-v1(0.1.8) {a.mode} {a.dataset}{'' if a.dims == 5 else f' dims={a.dims}'} ns={a.ns} "
        f"k={a.k} seeds={a.seeds} reps={a.reps} order_reps={a.order_reps} "
        f"n_query={a.n_query} device=cpu N_ensemble_configurations=1")
    determinism_gate(clf, Xtr, ytr, log)

    rows = []
    if a.mode == "influence":
        for n in a.ns:
            if n > len(Xtr):
                continue
            for s in a.seeds:
                r = run_influence_cell(clf, Xtr, ytr, Xte, yte, n, a.k,
                                       a.n_query, s, log)
                if r is None:
                    log(f"  n={n} seed={s} SKIPPED (single-class or no "
                        f"correct query)")
                    continue
                rows.append(r)
                log(f"  n={n:5d} seed={s} Q_mean={r['Q_mean']:.5f} "
                    f"Q_pair={r['Q_pair']:.5f} Q_pair_max={r['Q_pair_max']:.5f} "
                    f"({r['sec_per_call']:.2f}s/call)")
                json.dump(rows, open(a.out, "w"), indent=1)
        # per-seed OLS of log stat on log n, production convention
        for key in ["Q_mean", "Q_pair", "Q_max", "Q_pair_max"]:
            sl = []
            for s in a.seeds:
                sub = [r for r in rows if r["seed"] == s]
                if len(sub) >= 3:
                    x = np.log([r["n"] for r in sub])
                    sl.append(np.polyfit(x, np.log([r[key] for r in sub]), 1)[0])
            if sl:
                sl = np.array(sl)
                se = sl.std(ddof=1) / np.sqrt(len(sl)) if len(sl) > 1 else 0.0
                log(f"  alpha({key}) = {-sl.mean():.3f} +/- {se:.3f} "
                    f"(negated slope, {len(sl)} seeds)")
    else:
        n_query = len(Xte) if a.dataset == "synthetic" else a.n_query
        Xq = Xte[:n_query]
        def prob(Xs, ys):
            clf.fit(Xs, ys, overwrite_warning=True)
            return np.clip(clf.predict_proba(Xq)[:, 1], EPS, 1.0 - EPS)
        for n in a.ns:
            if n > len(Xtr):
                continue
            t0 = time.time()
            P = np.empty((a.reps, n_query))
            if a.disjoint:
                from scripts.exp._draws import draw_disjoint_supports
                si_list = draw_disjoint_supports(ytr, n, a.reps)
                for r in range(a.reps):
                    P[r] = prob(Xtr[si_list[r]], ytr[si_list[r]])
            else:
                si_list = []
                for r in range(a.reps):
                    rng = np.random.default_rng(10_000 + r)
                    si = rng.choice(len(Xtr), n, replace=False)
                    if len(np.unique(ytr[si])) < 2:
                        si = rng.choice(len(Xtr), n, replace=False)
                    si_list.append(si)
                    P[r] = prob(Xtr[si], ytr[si])
            sd = P.std(axis=0, ddof=1)
            if a.disjoint:
                si0 = si_list[0]
            else:
                rng0 = np.random.default_rng(10_000)
                si0 = rng0.choice(len(Xtr), n, replace=False)
                if len(np.unique(ytr[si0])) < 2:
                    si0 = rng0.choice(len(Xtr), n, replace=False)
            Q = np.empty((a.order_reps, n_query))
            for j in range(a.order_reps):
                pr = np.random.default_rng(77_000 + j).permutation(n)
                Q[j] = prob(Xtr[si0][pr], ytr[si0][pr])
            fl = Q.std(axis=0, ddof=1)
            rec = dict(n=n, reps=a.reps, order_reps=a.order_reps,
                       sd_mean=float(sd.mean()),
                       sd_median=float(np.median(sd)),
                       floor_mean=float(fl.mean()),
                       floor_median=float(np.median(fl)),
                       ratio=float(sd.mean() / max(fl.mean(), 1e-12)),
                       mean_prob=float(P.mean()),
                       sec=float(time.time() - t0),
                       sd_per_query=[float(v) for v in sd],
                       floor_per_query=[float(v) for v in fl],
                       probs=[[float(v) for v in row] for row in P],
                       support_seeds=[10_000 + r for r in range(a.reps)],
                       support_indices=[[int(v) for v in si] for si in si_list],
                       floor_probs=[[float(v) for v in row] for row in Q],
                       floor_perm_seeds=[77_000 + j for j in range(a.order_reps)],
                       floor_support_indices=[int(v) for v in si0])
            if a.disjoint:
                rec.update(disjoint=True, pool_rows=int(len(Xtr)))
            if p_true is not None:
                # Nagler Fig-1 statistics: mean over queries of the
                # across-draw variance, and of the squared bias vs p0
                rec["nagler_var_mean"] = float(P.var(axis=0, ddof=1).mean())
                rec["nagler_bias2_mean"] = float(
                    ((P.mean(axis=0) - p_true) ** 2).mean())
            rows.append(rec)
            log(f"  n={n:5d} V={rec['sd_mean']:.5f} floor={rec['floor_mean']:.5f} "
                f"V/F={rec['ratio']:.1f} ({rec['sec']:.0f}s)"
                + (f" nagler_var={rec['nagler_var_mean']:.6f}"
                   if p_true is not None else ""))
            json.dump(rows, open(a.out, "w"), indent=1)
        ok = [r for r in rows if r["ratio"] >= 3.0]
        if len(ok) >= 3:
            x = np.log([r["n"] for r in ok])
            s = np.polyfit(x, np.log([r["sd_mean"] for r in ok]), 1)[0]
            log(f"  d log V / d log n over unconfounded cells ({len(ok)}) = "
                f"{s:+.3f}   (guaranteed rate is <= -0.5)")
            if p_true is not None:
                sv = np.polyfit(x, np.log([r["nagler_var_mean"] for r in ok]), 1)[0]
                log(f"  d log Var / d log n (Nagler Fig-1 statistic) = "
                    f"{sv:+.3f}   (theorem-implied is <= -1.0)")
        else:
            log("  fewer than 3 unconfounded cells: inconclusive per registration")
    if p_true is not None:
        json.dump(dict(p0=[float(v) for v in p_true],
                       y_test=[int(v) for v in yte]),
                  open(a.out.replace(".json", "_p0.json"), "w"), indent=1)
    log(f"[{a.tag}] done -> {a.out}")


if __name__ == "__main__":
    main()
