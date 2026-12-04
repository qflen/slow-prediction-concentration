r"""AP2 (preregister_ap2_disjoint_accuracy_2026-09-05.md): accuracy of the refit
anchor and the checkpoints on the disjoint higgs draws, 1024 to 32,768 rows,
2000 held-out queries.

For each n the first R pairwise-disjoint supports of the DH draw over the
higgs_full pool (scripts/exp/_draws.py, seeds 10_000 + r; the first R draws
equal the stored arms' first R draws by construction), each fitted once and
predicting the FIXED query set: the first --n-query rows of the higgs test
split (the spread instrument's 50 queries are the first 50 of these). Per
support: accuracy, log loss (clip 1e-12), Brier score, the probability vector,
the support indices, seconds. Per cell: mean, SD and the 95 percent t-interval
over the R supports of each metric. --same-draws-ref asserts the support
indices equal the stored artifact's at every shared n and halts on inequality
(the MA rule) before any fit.

Models load exactly as Table 1's rows load them: tabpfn (one estimator, fp32,
ignore_pretraining_limits, the shipped preprocessing), tabicl (one estimator,
random_state 0), tabfm (one view, fp32), mitra (the deterministic harness,
CPU), logreg (influence_decay_refit.build('logreg'), or the C = 1e6 pipeline
of arm MA with --logreg-c), knnsqrt (k = round(sqrt n)), xgb (Table 1's
configuration).

Usage (one n per invocation on the platform, merged by n; the whole grid in
one call for the macOS system refits):
  PYTHONPATH=.:scripts/exp python scripts/exp/disjoint_accuracy.py --model tabpfn \
      --ckpt tabpfn-v2.5-classifier-v2.5_default.ckpt --device cuda --ns 16384 \
      --reps 8 --n-query 2000 --same-draws-ref runs/2026-08-22T1837_dh-v25-higgs/metrics.json \
      --out scripts/exp/ap_acc_dh_v25_n16384.json --tag ap-acc-dh-v25"""
from __future__ import annotations
import argparse, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np

from scripts.exp._loaders import get_loader
from scripts.exp._draws import check_disjoint_capacity, draw_disjoint_supports

EPS = 1e-12


def t95(x):
    x = np.asarray(x, float)
    if x.size < 2:
        return [float("nan"), float("nan")]
    from scipy import stats
    m = x.mean(); se = x.std(ddof=1) / np.sqrt(x.size)
    q = stats.t.ppf(0.975, x.size - 1)
    return [float(m - q * se), float(m + q * se)]


def get_prob(model, device, ckpt, logreg_c, cols):
    """Return prob(Xs, ys, Xq, n) -> p(y = 1) for the query rows; lazy imports per family."""
    if model == "tabpfn":
        import torch
        from tabpfn import TabPFNClassifier
        clf = TabPFNClassifier(model_path=ckpt, n_estimators=1, device=device, random_state=0,
                               inference_precision=torch.float32, ignore_pretraining_limits=True)

        def prob(Xs, ys, Xq, n):
            clf.fit(Xs, ys)
            return clf.predict_proba(Xq)[:, 1]
        return prob, f"tabpfn ckpt={ckpt} n_estimators=1 fp32 shipped preprocessing device={device}"
    if model == "tabicl":
        import pandas as pd
        from ticp.models.tabicl import TabICLWrapper
        wk = {"device": device} if device else {}
        w = TabICLWrapper(n_estimators=1, random_state=0, **wk)

        def prob(Xs, ys, Xq, n):
            lg = w.predict_logits(pd.DataFrame(Xs, columns=cols), pd.Series(ys),
                                  pd.DataFrame(Xq, columns=cols))
            m = lg[:, 1] - lg[:, 0]
            return 1.0 / (1.0 + np.exp(-m))
        return prob, f"tabicl n_estimators=1 random_state=0 device={w.device}"
    if model == "tabfm":
        import tabfm
        from influence_decay_tabfm import build_clf
        m = tabfm.tabfm_v1_0_0_pytorch.load(model_type="classification", device=device or "mps", dtype=None)
        clf = build_clf(m)

        def prob(Xs, ys, Xq, n):
            clf.fit(Xs, ys)
            return clf.predict_proba(Xq)[:, 1]
        return prob, f"tabfm one view fp32 device={device}"
    if model == "mitra":
        from influence_decay_mitra import MitraClassifier, enable_deterministic, DET_KW
        enable_deterministic()
        clf = MitraClassifier(n_estimators=1, device="cpu", fine_tune=False, verbose=False, **DET_KW)

        def prob(Xs, ys, Xq, n):
            clf.fit(Xs, ys)
            return clf.predict_proba(Xq)[:, 1]
        return prob, "mitra deterministic harness cpu"
    if model in ("logreg", "knnsqrt", "xgb"):
        from variance_vs_n import make_classical_model

        def prob(Xs, ys, Xq, n):
            m = make_classical_model(model, 0, logreg_c if model == "logreg" else None, n)
            m.fit(Xs, ys)
            return m.predict_proba(Xq)[:, 1]
        return prob, f"{model} refit per support" + (f" C={logreg_c}" if logreg_c else "")
    raise SystemExit(f"unknown model {model}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["tabpfn", "tabicl", "tabfm", "mitra", "logreg", "knnsqrt", "xgb"])
    ap.add_argument("--ckpt", default="tabpfn-v2.5-classifier-v2.5_default.ckpt")
    ap.add_argument("--logreg-c", default=None, help="logreg only: C as a float literal (arm MA's pipeline); absent = the default penalty through influence_decay_refit.build")
    ap.add_argument("--dataset", default="higgs_full")
    ap.add_argument("--ns", type=int, nargs="+", required=True)
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--n-query", type=int, default=2000)
    ap.add_argument("--device", default=None)
    ap.add_argument("--same-draws-ref", default=None,
                    help="stored arm (JSON rows with support_indices per n): the first --reps supports must equal this arm's at every shared n; halt otherwise")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="ap-acc-dh")
    a = ap.parse_args()
    if a.logreg_c is not None:
        if a.model != "logreg":
            raise SystemExit("--logreg-c is only valid with --model logreg")
        float(a.logreg_c)
    lf = open(a.out.replace(".json", ".log"), "a")

    def log(s):
        print(s, flush=True); lf.write(s + "\n"); lf.flush()

    ds = get_loader(a.dataset)()
    Xtr, ytr = ds.X_train.reset_index(drop=True), ds.y_train.reset_index(drop=True)
    Xte, yte = ds.X_test.reset_index(drop=True), ds.y_test.reset_index(drop=True)
    nq = min(a.n_query, len(Xte))
    Xq, yq = Xte.values[:nq], yte.values[:nq].astype(int)
    Xtr_v, ytr_v = Xtr.values, ytr.values
    cols = Xtr.columns
    prob, desc = get_prob(a.model, a.device, a.ckpt, a.logreg_c, cols)
    log(f"[{a.tag}] {desc}; dataset={a.dataset} pool_rows={len(Xtr_v)} reps={a.reps} n_query={nq} ns={a.ns}")
    check_disjoint_capacity(len(Xtr_v), a.ns, a.reps)
    ref = None
    if a.same_draws_ref:
        rows_ref = json.load(open(a.same_draws_ref))
        ref = {r["n"]: r["support_indices"] for r in rows_ref if isinstance(r, dict) and "support_indices" in r}
        log(f"[{a.tag}] same-draws reference {a.same_draws_ref}: ns {sorted(ref)}")
    rows = []
    for n in a.ns:
        if n > len(Xtr_v):
            continue
        si_list = draw_disjoint_supports(ytr_v, n, a.reps)
        if ref is not None and n in ref:
            R0 = ref[n]
            if len(R0) < a.reps:
                raise SystemExit(f"same-draws reference has {len(R0)} supports at n={n}, fewer than reps={a.reps}")
            for r in range(a.reps):
                if not np.array_equal(np.asarray(si_list[r]), np.asarray(R0[r])):
                    raise SystemExit(f"SAME_DRAWS_FAILED at n={n} draw {r} against {a.same_draws_ref}; halting before any fit")
            log(f"  n={n}: the {a.reps} supports equal the reference arm's first {a.reps} draws")
        elif ref is not None:
            log(f"  n={n}: no cell in the reference arm (no same-draws check at this n)")
        per, P = [], np.empty((a.reps, nq))
        t_cell = time.time()
        for r in range(a.reps):
            si = si_list[r]
            t0 = time.time()
            p1 = np.asarray(prob(Xtr_v[si], ytr_v[si], Xq, n), float)
            pc = np.clip(p1, EPS, 1 - EPS)
            acc = float(((p1 > 0.5).astype(int) == yq).mean())
            ll = float(-np.mean(yq * np.log(pc) + (1 - yq) * np.log(1 - pc)))
            br = float(np.mean((p1 - yq) ** 2))
            P[r] = p1
            per.append(dict(draw=r, seed=10_000 + r, acc=acc, logloss=ll, brier=br, sec=float(time.time() - t0)))
            log(f"    n={n} draw={r} acc={acc:.4f} logloss={ll:.4f} brier={br:.4f} ({per[-1]['sec']:.0f}s)")
        accs = [x["acc"] for x in per]; lls = [x["logloss"] for x in per]; brs = [x["brier"] for x in per]
        rec = dict(model=a.model, dataset=a.dataset, n=n, reps=a.reps, n_query=nq, disjoint=True,
                   pool_rows=int(len(Xtr_v)), config=desc,
                   acc_mean=float(np.mean(accs)), acc_sd=float(np.std(accs, ddof=1)), acc_t95=t95(accs),
                   logloss_mean=float(np.mean(lls)), logloss_sd=float(np.std(lls, ddof=1)), logloss_t95=t95(lls),
                   brier_mean=float(np.mean(brs)), brier_sd=float(np.std(brs, ddof=1)), brier_t95=t95(brs),
                   per_support=per, sec=float(time.time() - t_cell),
                   probs=[[float(v) for v in row] for row in P],
                   support_seeds=[10_000 + r for r in range(a.reps)],
                   support_indices=[[int(v) for v in si] for si in si_list])
        if a.logreg_c is not None:
            rec.update(logreg_c=a.logreg_c, logreg_c_value=float(a.logreg_c))
        rows.append(rec)
        log(f"  n={n:6d} acc {rec['acc_mean']:.4f} [{rec['acc_t95'][0]:.4f}, {rec['acc_t95'][1]:.4f}] sd {rec['acc_sd']:.4f}"
            f"  logloss {rec['logloss_mean']:.4f}  brier {rec['brier_mean']:.4f}  ({rec['sec']:.0f}s)")
        json.dump(rows, open(a.out, "w"), indent=1)
    log(f"[{a.tag}] done -> {a.out}")


if __name__ == "__main__":
    main()
