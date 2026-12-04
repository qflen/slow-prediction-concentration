r"""T9 ladder: margin-scale order-noise probe per arm (k0/C1 protocol).

Registration: registrations/preregister_t9_ladder_2026-08-05.md.

Instrument: k0_order_generic protocol at fixed n. One fixed support (rng 0),
20 caller-applied permutations (rng 42 chain), fixed first-10 test queries,
per-query std of the logit margin (and of p1) across permutations.

Arm D runs capture-on-base then frozen-on-permutations, so its floor is the
forward-pass-only component; the Arm-0 minus Arm-D gap is the fit()-code
contribution. Prediction P4: under arm C the higgs floor collapses toward
magic's float level if the support-fit SVD (arpack on a near-degenerate
spectrum) is the order-keyed carrier."""
from __future__ import annotations
import argparse, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np
import torch
from tabpfn import TabPFNClassifier
from scripts.exp._loaders import get_loader
from scripts.exp import _t9_arms as t9

EPS = 1e-12
DEFAULT_CKPT = "tabpfn-v2.5-classifier-v2.5_default.ckpt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="higgs")
    ap.add_argument("--ns", type=int, nargs="+", default=[256, 1024])
    ap.add_argument("--perms", type=int, default=20)
    ap.add_argument("--n-query", type=int, default=10)
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--t9-arm", default=None, choices=list(t9.ARMS))
    ap.add_argument("--out", default="scripts/exp/t9_order_probe.json")
    ap.add_argument("--tag", default="t9-probe")
    a = ap.parse_args()
    lf = open(a.out.replace(".json", ".log"), "a")

    def log(s):
        print(s, flush=True); lf.write(s + "\n"); lf.flush()

    ds = get_loader(a.dataset)()
    Xtr, ytr = ds.X_train.values, ds.y_train.values
    Xq = ds.X_test.values[: a.n_query]

    def make_clf(extra=None):
        return TabPFNClassifier(model_path=a.ckpt, n_estimators=1, device=a.device,
                                random_state=0, inference_precision=torch.float32,
                                ignore_pretraining_limits=True, **(extra or {}))

    extra = None
    if a.t9_arm:
        t9.install(a.t9_arm)
        extra = t9.classifier_kwargs(a.t9_arm)
    clf = make_clf(extra)

    def call(Xs, ys):
        clf.fit(Xs, ys)
        p = np.clip(clf.predict_proba(Xq), EPS, 1.0)
        return np.log(p[:, 1]) - np.log(p[:, 0]), p[:, 1]

    log(f"[{a.tag}] tabpfn {a.dataset} ns={a.ns} perms={a.perms} "
        f"n_query={a.n_query} device={a.device} t9_arm={a.t9_arm}")
    rows = []
    for n in a.ns:
        if n > len(Xtr):
            continue
        t0 = time.time()
        rng = np.random.default_rng(0)
        si = rng.choice(len(Xtr), n, replace=False)
        Xs, ys = Xtr[si], ytr[si]
        t9.set_mode("capture")
        base_m, base_p = call(Xs, ys)
        if a.t9_arm == "D":
            t9.set_mode("frozen")
            mi_, _ = call(Xs, ys)
            if float(np.abs(mi_ - base_m).max()) > 1e-6:
                raise SystemExit("t9 probe gate: frozen path not faithful; aborting")
        elif a.t9_arm:
            m2, _ = call(Xs, ys)
            if float(np.abs(m2 - base_m).max()) != 0.0:
                raise SystemExit("t9 probe gate: not exactly deterministic; aborting")
        prng = np.random.default_rng(42)
        M = np.empty((a.perms, a.n_query))
        P1 = np.empty((a.perms, a.n_query))
        for j in range(a.perms):
            p = prng.permutation(n)
            t9.set_mode("frozen" if a.t9_arm == "D" else None)
            M[j], P1[j] = call(Xs[p], ys[p])
        t9.set_mode(None)
        std_m = M.std(axis=0, ddof=1)
        std_p = P1.std(axis=0, ddof=1)
        rec = dict(n=n, perms=a.perms, n_query=a.n_query, dataset=a.dataset,
                   order_std_mean=float(std_m.mean()),
                   order_std_max=float(std_m.max()),
                   order_std_mean_p=float(std_p.mean()),
                   order_std_max_p=float(std_p.max()),
                   median_abs_margin=float(np.median(np.abs(base_m))),
                   sec=float(time.time() - t0))
        if a.t9_arm:
            rec["t9_arm"] = a.t9_arm
        rows.append(rec)
        log(f"  n={n:5d} order std margin mean={rec['order_std_mean']:.2e} "
            f"max={rec['order_std_max']:.2e} p mean={rec['order_std_mean_p']:.2e} "
            f"({rec['sec']:.0f}s)")
        json.dump(rows, open(a.out, "w"), indent=2)
    log(f"[{a.tag}] done -> {a.out}")


if __name__ == "__main__":
    main()
