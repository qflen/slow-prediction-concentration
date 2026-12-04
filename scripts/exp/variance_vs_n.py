r"""Measure predictive-probability spread across support draws.

Registration: registrations/preregister_k10_variance_2026-08-03.md.
At each context size, predict on fixed queries using independently drawn
supports, compute each query's standard deviation across supports, and
average those standard deviations. This measures prediction spread,
separately from single-row deletion influence.

The single-layer n^(-1/2) rate is a reference. Finite-range slopes do not
establish asymptotic behavior or verify the theorem's assumptions.
Within-tensor shuffling preserves Frobenius norms, but need not preserve
operator norms; randomized-model comparisons require the label-response
and accuracy diagnostics."""
from __future__ import annotations
import argparse, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scripts.exp._loaders import get_loader
from scripts.exp._draws import check_disjoint_capacity, draw_disjoint_supports


def fixed_queries(Xte, n_query):
    """The fixed query set: the first n_query rows of the reset-index test
    split. Factored out (selection unchanged) so influence_decay.py's
    --query-mode unfiltered can be unit-tested to select exactly these rows."""
    return Xte.iloc[:n_query]


def make_classical_model(name, seed, logreg_c=None, n_support=None):
    """Estimator refit on each draw (--model classical).

    logreg_c None is arm CA exactly: knnsqrt built inline with
    k = round(sqrt(n)), every other learner through
    influence_decay_refit.build (the Table 1 classical configurations).
    --logreg-c (magic anchor, preregister_c10_magic_anchor_2026-08-23.md)
    swaps in the SAME pipeline shape as build("logreg") -- StandardScaler then
    LogisticRegression, random_state=seed -- but with C = float(logreg_c), or
    C = the current cell's n when logreg_c is the literal "n", and
    max_iter = 5000.
    """
    if name == "xgb-exact":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1,
                             random_state=seed, verbosity=0, n_jobs=1,
                             tree_method="exact")
    if name == "knnsqrt":
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        kk = max(1, int(round(np.sqrt(n_support))))
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=kk))
    if logreg_c is not None and name == "logreg":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        c = float(n_support) if logreg_c == "n" else float(logreg_c)
        return make_pipeline(StandardScaler(),
                             LogisticRegression(C=c, max_iter=5000, random_state=seed))
    from influence_decay_refit import build
    return build(name, seed)


def validate_logreg_c(a):
    """--logreg-c gate: valid only with --model classical --classical logreg,
    and the value must be a float literal or the literal "n"."""
    if a.logreg_c is None:
        return
    if a.model != "classical" or a.classical != "logreg":
        raise SystemExit("--logreg-c is only valid with --model classical --classical logreg")
    if a.logreg_c != "n":
        try:
            float(a.logreg_c)
        except ValueError:
            raise SystemExit(
                f"--logreg-c must be a float literal or the literal 'n', got {a.logreg_c!r}") from None


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mitra", "tabicl", "tabfm", "classical"], required=True)
    ap.add_argument("--classical", default=None,
                    choices=["logreg", "xgb", "xgb-exact", "mlp", "knn", "knnsqrt", "rf"],
                    help="classical spread anchors (preregister_c8_classical_"
                         "spread_2026-08-22.md): the learner is REFIT from scratch "
                         "on every support draw through influence_decay_refit.build "
                         "(the Table 1 classical configurations; knnsqrt uses "
                         "k = round(sqrt(n))); the K10 statistic is unchanged")
    ap.add_argument("--seed", type=int, default=0,
                    help="classical only: the build() seed (fixed across draws)")
    ap.add_argument("--logreg-c", default=None,
                    help="magic anchor (preregister_c10_magic_anchor_"
                         "2026-08-23.md); classical logreg only: refit "
                         "StandardScaler + LogisticRegression(C=<this float>, "
                         "max_iter=5000, random_state=--seed), the same "
                         "pipeline shape as influence_decay_refit.build"
                         "('logreg'); the literal 'n' sets C to the current "
                         "cell's n. Recorded per cell as logreg_c / "
                         "logreg_c_value; absent, the behavior is unchanged")
    ap.add_argument("--dataset", default="higgs")
    ap.add_argument("--ns", type=int, nargs="+", default=[64, 128, 256, 512, 1024])
    ap.add_argument("--reps", type=int, default=24)
    ap.add_argument("--order-reps", type=int, default=0,
                    help="per-n order-noise floor from this many seeded "
                         "permutations of the rep-0 support (K10b/K10c "
                         "convention, rng 77_000+j); 0 preserves the "
                         "original K10 behavior")
    ap.add_argument("--n-query", type=int, default=50)
    ap.add_argument("--state-dict", default=None)
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--device", default=None,
                    help="tabicl: torch device (default: wrapper's MPS-first "
                         "auto-selection); tabfm: device for the checkpoint "
                         "(default mps, the K4 configuration)")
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
    ap.add_argument("--vendor-stack", action="store_true",
                    help="mitra only; arm VE (preregister_c9_denominator_"
                         "2026-08-22.md): the AutoGluon inference stack as "
                         "shipped (random_mirror_x augmentation, the per-predict "
                         "support permutation from RandomState(seed=0), bfloat16 "
                         "autocast) instead of the deterministic harness, with "
                         "the global RNGs (random, numpy, torch) seeded to the "
                         "draw's seed (10_000+r; 77_000+j for floor permutations) "
                         "before each fit so the cell is reproducible; "
                         "fine_tune=False (the vendor default also fine-tunes; "
                         "that is a training step and is not run)")
    ap.add_argument("--vendor-default", action="store_true",
                    help="AP1 (preregister_ap1_vendor_default_2026-09-05.md); tabicl "
                         "and tabfm only: the package's own default configuration "
                         "instead of the paper's single-estimator harness. tabicl: "
                         "TabICLClassifier at its defaults (n_estimators=8, latin "
                         "feature shuffles, class shift, softmax temperature 0.9, "
                         "logit averaging, use_amp 'auto', random_state=42) through "
                         "the wrapper's defaults; tabfm: load() at its default dtype "
                         "(bfloat16) and TabFMClassifier(model=m) at its defaults "
                         "(32 views, random feature shuffles, class shift, amp, "
                         "random_state=42). Determinism pre-gate: two identical calls "
                         "at n = 64 must agree to max|dp| < 1e-6 (the arm VE ensemble "
                         "convention) or the arm halts. Rows record vendor_default")
    ap.add_argument("--out", default="scripts/exp/k10_variance.json")
    ap.add_argument("--tag", default="k10")
    return ap


def main():
    a = build_parser().parse_args()
    validate_logreg_c(a)
    if a.vendor_default and a.model not in ("tabicl", "tabfm"):
        raise SystemExit("--vendor-default is only valid with --model tabicl or tabfm")
    if a.vendor_default and (a.state_dict or a.model_path):
        raise SystemExit("--vendor-default is the trained checkpoint only")
    if a.disjoint:
        a.store_probs = True
    SEED_HOOK = [None]  # set by the draw loops; read by the vendor-stack prob()
    PER_DRAW_SEEDING = [False]  # AP1 addendum: set when the TabFM vendor default needed per-draw seeding
    lf = open(a.out.replace(".json", ".log"), "a")

    def log(s):
        print(s, flush=True); lf.write(s + "\n"); lf.flush()

    ds = get_loader(a.dataset)()
    Xtr, ytr = ds.X_train.reset_index(drop=True), ds.y_train.reset_index(drop=True)
    Xte = ds.X_test.reset_index(drop=True)
    Xq = fixed_queries(Xte, a.n_query)

    if a.model == "mitra" and a.vendor_stack:
        import random, torch
        from influence_decay_mitra import MitraClassifier
        if a.state_dict:
            raise SystemExit("--vendor-stack is the trained checkpoint only")
        clf = MitraClassifier(n_estimators=1, device="cpu", fine_tune=False,
                              verbose=False)  # vendor defaults: mirror on, bf16 autocast

        def prob(Xs, ys):
            seed = SEED_HOOK[0]
            if seed is None:
                raise SystemExit("vendor-stack: seed hook unset")
            random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
            clf.fit(Xs, ys)
            return clf.predict_proba(Xq.values)[:, 1]
        Xtr_v, ytr_v = Xtr.values, ytr.values
    elif a.model == "mitra":
        from influence_decay_mitra import (MitraClassifier, enable_deterministic,
                                           DET_KW, enable_state_dict_override)
        enable_deterministic()
        if a.state_dict:
            enable_state_dict_override(a.state_dict)
        clf = MitraClassifier(n_estimators=1, device="cpu", fine_tune=False,
                              verbose=False, **DET_KW)

        def prob(Xs, ys):
            clf.fit(Xs, ys)
            return clf.predict_proba(Xq.values)[:, 1]
        Xtr_v, ytr_v = Xtr.values, ytr.values
    elif a.model == "tabfm":
        # preregister_c6_tabfm_spread_2026-08-18.md: the K4
        # single-view fp32 configuration, exactly as influence_decay_tabfm.py
        # and accuracy_vs_n.py load it; the K10 statistic is otherwise unchanged.
        import tabfm
        from influence_decay_tabfm import build_clf
        if a.vendor_default:
            # AP1: the package's defaults; load() defaults to bfloat16, the classifier to 32 views
            m = tabfm.tabfm_v1_0_0_pytorch.load(model_type="classification",
                                                device=a.device or "mps")
            clf = tabfm.TabFMClassifier(model=m)
        else:
            m = tabfm.tabfm_v1_0_0_pytorch.load(model_type="classification",
                                                device=a.device or "mps", dtype=None)
            clf = build_clf(m)
        Xq_v = Xq.values

        def prob(Xs, ys):
            clf.fit(Xs, ys)
            return clf.predict_proba(Xq_v)[:, 1]
        Xtr_v, ytr_v = Xtr.values, ytr.values
        # determinism pre-gate (registered halt): two identical calls at n=64
        si_g = np.random.default_rng(10_000).choice(len(Xtr_v), 64, replace=False)
        g1 = prob(Xtr_v[si_g], ytr_v[si_g]); g2 = prob(Xtr_v[si_g], ytr_v[si_g])
        det = float(np.abs(g2 - g1).max())
        log(f"[{a.tag}] tabfm determinism gate: repeat max|dp|={det:.2e}"
            + (" (vendor default: bar 1e-6)" if a.vendor_default else ""))
        if a.vendor_default:
            if det >= 1e-6:
                # AP1 addendum: the VE protocol; the global generators seeded per draw
                # (torch.manual_seed with the draw's seed before every fit), then the gate again at 1e-6
                import torch
                log(f"[{a.tag}] vendor-default gate failed at 1e-6 ({det:.2e}); switching to per-draw seeding (the arm VE protocol)")
                _prob0 = prob

                def prob(Xs, ys):  # noqa: F811
                    seed = SEED_HOOK[0]
                    if seed is None:
                        raise SystemExit("per-draw seeding: seed hook unset")
                    torch.manual_seed(seed); np.random.seed(seed)
                    return _prob0(Xs, ys)
                SEED_HOOK[0] = 10_000
                g1 = prob(Xtr_v[si_g], ytr_v[si_g]); g2 = prob(Xtr_v[si_g], ytr_v[si_g])
                det = float(np.abs(g2 - g1).max())
                log(f"[{a.tag}] tabfm vendor-default determinism gate with per-draw seeding: repeat max|dp|={det:.2e} (bar 1e-6)")
                if det >= 1e-6:
                    raise SystemExit("vendor-default gate: not repeat-deterministic at 1e-6 even with per-draw seeding; halting")
                PER_DRAW_SEEDING[0] = True
        elif det != 0.0:
            raise SystemExit("tabfm gate: not exactly repeat-deterministic; halting")
    elif a.model == "classical":
        if a.classical is None:
            raise SystemExit("--classical is required with --model classical")
        Xq_v = Xq.values

        def prob(Xs, ys):
            m = make_classical_model(a.classical, a.seed, a.logreg_c, len(ys))
            m.fit(Xs, ys)
            return m.predict_proba(Xq_v)[:, 1]
        Xtr_v, ytr_v = Xtr.values, ytr.values
    else:
        from ticp.models.tabicl import TabICLWrapper
        wk = {"model_path": a.model_path} if a.model_path else {}
        if a.device:
            wk["device"] = a.device
        if a.vendor_default:
            # AP1: the wrapper's defaults are the package's (n_estimators=8, random_state=42)
            w = TabICLWrapper(**wk)
        else:
            w = TabICLWrapper(n_estimators=1, random_state=0, **wk)

        def prob(Xs, ys):
            import pandas as pd
            lg = w.predict_logits(pd.DataFrame(Xs, columns=Xtr.columns),
                                  pd.Series(ys), Xq)
            m = lg[:, 1] - lg[:, 0]
            return 1.0 / (1.0 + np.exp(-m))
        Xtr_v, ytr_v = Xtr.values, ytr.values
        if a.vendor_default:
            si_g = np.random.default_rng(10_000).choice(len(Xtr_v), 64, replace=False)
            g1 = prob(Xtr_v[si_g], ytr_v[si_g]); g2 = prob(Xtr_v[si_g], ytr_v[si_g])
            det = float(np.abs(g2 - g1).max())
            log(f"[{a.tag}] tabicl vendor-default determinism gate: repeat max|dp|={det:.2e} (bar 1e-6)")
            if det >= 1e-6:
                raise SystemExit("vendor-default gate: not repeat-deterministic at 1e-6; halting")

    log(f"[{a.tag}] {a.model}{('/' + a.classical) if a.classical else ''} {a.dataset} weights={a.state_dict or a.model_path or 'pretrained'} "
        f"reps={a.reps} n_query={a.n_query}" + (" configuration=vendor-default" if a.vendor_default else ""))
    if a.logreg_c is not None:
        log(f"[{a.tag}] logreg-c override: C="
            f"{'per-cell n' if a.logreg_c == 'n' else a.logreg_c}, max_iter=5000")
    if a.disjoint:
        log(f"[{a.tag}] disjoint supports over pool_rows={len(Xtr_v)} "
            f"(max reps*n = {a.reps * max(a.ns)})")
        check_disjoint_capacity(len(Xtr_v), a.ns, a.reps)
    rows = []
    for n in a.ns:
        if n > len(Xtr_v):
            continue
        P = np.empty((a.reps, len(Xq)))
        t0 = time.time()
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
            SEED_HOOK[0] = 10_000 + r
            P[r] = prob(Xtr_v[si], ytr_v[si])
        sd = P.std(axis=0, ddof=1)
        rec = dict(n=n, reps=a.reps, sd_mean=float(sd.mean()),
                   sd_median=float(np.median(sd)),
                   mean_prob=float(P.mean()), sec=float(time.time() - t0),
                   sd_per_query=[float(v) for v in sd])
        if a.order_reps > 0:
            # order-noise floor: rep-0's fixed support, seeded permutations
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
                SEED_HOOK[0] = 77_000 + j
                Q[j] = prob(Xtr_v[si0][pr], ytr_v[si0][pr])
            fl = Q.std(axis=0, ddof=1)
            rec.update(order_reps=a.order_reps,
                       floor_mean=float(fl.mean()),
                       floor_median=float(np.median(fl)),
                       ratio=float(sd.mean() / max(fl.mean(), 1e-12)),
                       floor_per_query=[float(v) for v in fl])
            if a.store_probs:
                rec.update(
                    floor_probs=[[float(v) for v in row] for row in Q],
                    floor_perm_seeds=[77_000 + j for j in range(a.order_reps)],
                    floor_support_indices=[int(v) for v in si0])
        if a.store_probs:
            rec.update(
                probs=[[float(v) for v in row] for row in P],
                support_seeds=[10_000 + r for r in range(a.reps)],
                support_indices=[[int(v) for v in si] for si in si_list])
        if a.disjoint:
            rec.update(disjoint=True, pool_rows=int(len(Xtr_v)))
        if a.vendor_default:
            rec.update(vendor_default=True, per_draw_seeding=bool(PER_DRAW_SEEDING[0]))
        if a.logreg_c is not None:
            rec.update(logreg_c=a.logreg_c,
                       logreg_c_value=float(n) if a.logreg_c == "n" else float(a.logreg_c))
        rows.append(rec)
        log(f"  n={n:5d} SD(q) mean={rec['sd_mean']:.5f} median={rec['sd_median']:.5f}"
            + (f" floor={rec['floor_mean']:.5f} V/F={rec['ratio']:.1f}"
               if a.order_reps > 0 else "") + f" ({rec['sec']:.0f}s)")
        json.dump(rows, open(a.out, "w"), indent=2)

    if a.order_reps > 0:
        ok = [r for r in rows if r["ratio"] >= 3.0]
        if len(ok) >= 3:
            x = np.log([r["n"] for r in ok])
            for key in ("sd_mean", "sd_median"):
                s = np.polyfit(x, np.log([r[key] for r in ok]), 1)[0]
                log(f"  d log {key} / d log n over unconfounded cells ({len(ok)}) = "
                    f"{s:+.3f}   (Thm 6.2 predicts <= -0.5)")
        else:
            log("  fewer than 3 unconfounded cells (V >= 3F): inconclusive")
    elif len(rows) >= 3:
        x = np.log([r["n"] for r in rows])
        for key in ("sd_mean", "sd_median"):
            s = np.polyfit(x, np.log([r[key] for r in rows]), 1)[0]
            log(f"  d log {key} / d log n = {s:+.3f}   (Thm 6.2 predicts <= -0.5)")
    log(f"[{a.tag}] done -> {a.out}")


if __name__ == "__main__":
    main()
