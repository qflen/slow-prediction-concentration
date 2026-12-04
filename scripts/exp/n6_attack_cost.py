r"""N6: attack cost vs support size, four models.

Registration: registrations/preregister_n6_attack_cost_2026-08-09.md. Measures the budget b*(n) of
influence-ranked label flips needed to move the median query margin by a
fixed DELTA, and the budget exponent beta = d log b* / d log n, against
each model's measured sensitivity exponent alpha.

Protocol verbatim from the registration: support rng default_rng(seed);
queries = first 50 test rows, no correctness filter; ranking = single-row
label flip scored by mean_q |dmargin|; attack = flip the top-b rows at
once; S(b) = median_q |dmargin|; b* = smallest grid b with S(b) >= DELTA,
refined by log-linear interpolation between bracketing grid points;
cells that never reach DELTA are right-censored and excluded from the
fit, counted in the output.

The model factory mirrors control_validity.py's, so "the same model" here
means the same object the rest of the paper measures."""
from __future__ import annotations
import argparse, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scripts.exp._loaders import get_loader

BUDGETS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]


def build(model, ds, Xtr, ytr, device=None):
    """Returns f(Xs, ys, Xq) -> margins, for the trained model."""
    if model == "mitra":
        from influence_decay_mitra import (MitraClassifier, enable_deterministic,
                                           DET_KW)
        enable_deterministic()
        clf = MitraClassifier(n_estimators=1, device="cpu", fine_tune=False,
                              verbose=False, **DET_KW)

        def f(Xs, ys, Xq):
            clf.fit(Xs, ys)
            p = np.clip(clf.predict_proba(Xq), 1e-12, 1.0)
            return np.log(p[:, 1]) - np.log(p[:, 0])
        return f
    if model == "tabfm":
        import tabfm
        from influence_decay_tabfm import build_clf, margins as fm_margins
        m = tabfm.tabfm_v1_0_0_pytorch.load(model_type="classification",
                                            device="mps", dtype=None,
                                            use_cache=False)
        return lambda Xs, ys, Xq: fm_margins(build_clf(m), Xs, ys, Xq)
    if model == "tabpfn":
        import influence_decay_tabpfn as T
        T.SHUFFLE_SEED["on"] = False
        c = T.build(T.DEFAULT_CKPT, device or "mps")
        c.fit(Xtr[:64], ytr[:64])
        return lambda Xs, ys, Xq: T.margins(c, Xs, ys, Xq)
    from ticp.models.tabicl import TabICLWrapper
    import pandas as pd
    wk = {"device": device} if device else {}
    w = TabICLWrapper(n_estimators=1, random_state=0, **wk)
    cols = ds.X_train.columns

    def f(Xs, ys, Xq):
        lg = w.predict_logits(pd.DataFrame(Xs, columns=cols), pd.Series(ys),
                              pd.DataFrame(Xq, columns=cols))
        return lg[:, 1] - lg[:, 0]
    return f


def budget_star(S_by_b, delta):
    """Smallest budget reaching delta, log-linearly interpolated.

    S_by_b is [(b, S)] ascending in b. Returns None when right-censored.
    """
    prev = None
    for b, s in S_by_b:
        if s >= delta:
            if prev is None:
                return float(b)
            pb, ps = prev
            if s <= ps:
                return float(b)
            # interpolate in log b against S
            w = (delta - ps) / (s - ps)
            return float(np.exp(np.log(pb) + w * (np.log(b) - np.log(pb))))
        prev = (b, s)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["tabpfn", "tabicl", "mitra", "tabfm"],
                    required=True)
    ap.add_argument("--dataset", default="higgs")
    ap.add_argument("--ns", type=int, nargs="+", default=[64, 128, 256, 512])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-query", type=int, default=50)
    ap.add_argument("--delta", type=float, default=1.0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    lf = open(a.out.replace(".json", ".log"), "a")

    def log(s):
        print(s, flush=True); lf.write(s + "\n"); lf.flush()

    ds = get_loader(a.dataset)()
    Xtr, ytr = ds.X_train.values, ds.y_train.values
    Xte = ds.X_test.values
    Xq = Xte[:a.n_query]
    fn = build(a.model, ds, Xtr, ytr, a.device)

    log(f"[{a.tag}] N6 {a.model} {a.dataset} ns={a.ns} seeds={a.seeds} "
        f"delta={a.delta} n_query={a.n_query} device={a.device or 'default'}")
    # determinism gate: the ranking is meaningless if repeat calls differ
    g1 = fn(Xtr[:64], ytr[:64], Xq)
    g2 = fn(Xtr[:64], ytr[:64], Xq)
    det = float(np.abs(g2 - g1).max())
    log(f"  determinism gate: repeat max|dm|={det:.2e}")
    if det > 1e-9:
        raise SystemExit("N6 gate: model not deterministic; aborting")

    rows = []
    for n in a.ns:
        for s in a.seeds:
            t0 = time.time()
            rng = np.random.default_rng(s)
            si = rng.choice(len(Xtr), n, replace=False)
            Xs, ys = Xtr[si], ytr[si]
            if len(np.unique(ys)) < 2:
                log(f"  n={n} seed={s} SKIPPED (single class)")
                continue
            base = fn(Xs, ys, Xq)
            # per-row flip influence (the ranking)
            infl = np.empty(n)
            for i in range(n):
                yf = ys.copy(); yf[i] = 1 - yf[i]
                infl[i] = float(np.abs(fn(Xs, yf, Xq) - base).mean())
            order = np.argsort(-infl)
            curve = []
            for b in BUDGETS:
                if b > n:
                    break
                yf = ys.copy()
                yf[order[:b]] = 1 - yf[order[:b]]
                shift = float(np.median(np.abs(fn(Xs, yf, Xq) - base)))
                curve.append((b, shift))
            bstar = budget_star(curve, a.delta)
            rows.append(dict(model=a.model, dataset=a.dataset, n=n, seed=s,
                             delta=a.delta, b_star=bstar,
                             censored=bstar is None,
                             curve_b=[b for b, _ in curve],
                             curve_shift=[v for _, v in curve],
                             infl_top=[float(v) for v in infl[order[:8]]],
                             infl_mean=float(infl.mean()),
                             infl_max=float(infl.max()),
                             base_median_abs=float(np.median(np.abs(base))),
                             sec=float(time.time() - t0)))
            log(f"  n={n:5d} seed={s} b*={bstar if bstar is None else round(bstar,2)} "
                f"S(1)={curve[0][1]:.3f} S(max)={curve[-1][1]:.3f} "
                f"infl_mean={infl.mean():.4f} ({rows[-1]['sec']:.0f}s)")
            json.dump(rows, open(a.out, "w"), indent=1)

    # budget exponent per seed, censored cells excluded
    sl = []
    for s in a.seeds:
        sub = [r for r in rows if r["seed"] == s and r["b_star"]]
        if len(sub) >= 3:
            x = np.log([r["n"] for r in sub])
            y = np.log([r["b_star"] for r in sub])
            sl.append(float(np.polyfit(x, y, 1)[0]))
    n_cens = sum(1 for r in rows if r["censored"])
    if sl:
        arr = np.array(sl)
        se = float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
        log(f"  beta (budget exponent) = {arr.mean():+.3f} +/- {se:.3f} "
            f"({len(arr)} seeds; {n_cens} censored cells excluded)")
    else:
        log(f"  beta UNEVALUABLE ({n_cens} censored cells)")
    log(f"[{a.tag}] done -> {a.out}")


if __name__ == "__main__":
    main()
