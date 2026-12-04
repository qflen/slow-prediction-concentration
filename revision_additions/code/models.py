"""Model factories for R3/R4 (preregister_rebuttal_2026-11-06.md), matching the paper's arms:
TabPFN v2.5 (shipped, or FINGERPRINT_FEATURE=False) with n_estimators=1, fp32, random_state 0,
ignore_pretraining_limits; TabICLv2 with n_estimators=1, random_state 0; RF-MC; default-penalty logreg.
Every factory returns margin(Xs, ys, Xq) -> (log p1 - log p0, p1)."""
import sys
import numpy as np

ROOT = "<CODE_ROOT>"
sys.path[:0] = [ROOT, f"{ROOT}/scripts/exp"]
EPS = 1e-12


def _from_p(p1):
    p1 = np.asarray(p1, float)
    return np.log(np.clip(p1, EPS, 1.0)) - np.log(np.clip(1.0 - p1, EPS, 1.0)), p1


def make(kind, device="mps", cols=None):
    if kind in ("v25", "v25A"):
        import torch
        from tabpfn import TabPFNClassifier
        extra = {"inference_config": {"FINGERPRINT_FEATURE": False}} if kind == "v25A" else {}
        clf = TabPFNClassifier(model_path="tabpfn-v2.5-classifier-v2.5_default.ckpt", n_estimators=1,
                               device=device, random_state=0, inference_precision=torch.float32,
                               ignore_pretraining_limits=True, **extra)

        def margin(Xs, ys, Xq):
            clf.fit(Xs, ys)
            p = np.clip(clf.predict_proba(Xq), EPS, 1.0)
            return np.log(p[:, 1]) - np.log(p[:, 0]), p[:, 1]
        return margin, True          # order-sensitive: use position-clean deletion
    if kind == "tabicl":
        import pandas as pd
        from ticp.models.tabicl import TabICLWrapper
        w = TabICLWrapper(n_estimators=1, random_state=0, device=device)

        def margin(Xs, ys, Xq):
            lg = w.predict_logits(pd.DataFrame(Xs, columns=cols), pd.Series(ys), pd.DataFrame(Xq, columns=cols))
            m = lg[:, 1] - lg[:, 0]
            return m, 1.0 / (1.0 + np.exp(-m))
        return margin, False
    if kind == "logreg":
        from influence_decay_refit import build

        def margin(Xs, ys, Xq):
            return _from_p(build("logreg", 0).fit(Xs, ys).predict_proba(Xq)[:, 1])
        return margin, False
    if kind == "rf":
        from sklearn.ensemble import RandomForestClassifier

        def margin(Xs, ys, Xq):
            rf = RandomForestClassifier(n_estimators=1000, max_features="sqrt", n_jobs=4, random_state=0).fit(Xs, ys)
            T = np.stack([t.predict_proba(Xq)[:, list(rf.classes_).index(1)] for t in rf.estimators_])
            m, p = _from_p(T.mean(0))
            margin.last_var = T.var(0, ddof=1)
            return m, p
        return margin, False
    raise SystemExit(f"unknown model {kind}")


def draw_support(ytr, n, r):
    """The paper's spread draws: rng 10_000 + r, redrawn once if single-class."""
    rng = np.random.default_rng(10_000 + r)
    si = rng.choice(len(ytr), n, replace=False)
    if len(np.unique(ytr[si])) < 2:
        si = rng.choice(len(ytr), n, replace=False)
    return si


def flips(n, r, rho):
    perm = np.random.default_rng(70_000 + r).permutation(n)
    return perm[: int(round(rho * n))], perm
