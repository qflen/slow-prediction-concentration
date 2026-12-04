r"""R1: accuracy versus context size, all models, under the paper harnesses.

Registration: registrations/preregister_controls_2026-08-04.md.

For each (model, dataset, n, seed): draw the support with the same rng
discipline as the influence runners (si = default_rng(seed).choice(len(Xtr),
n, replace=False), cell skipped if single-class), fit, predict a FIXED set of
200 unfiltered queries (first 200 test rows, shared across n, seeds, and
models per dataset), record accuracy. Descriptive; no fits.

Run once per model family in its own venv:
  tabicl -> .venv (mps), mitra -> .venv-mitra (cpu, deterministic harness),
  tabfm -> .venv-tabfm (mps, single view fp32), tabpfn -> .venv-tabpfn (mps),
  refit -> .venv (cpu; logreg/xgb/mlp/knn/rf via influence_decay_refit)."""
from __future__ import annotations
import argparse, json, time, warnings
warnings.filterwarnings("ignore")
import numpy as np

from scripts.exp._loaders import get_loader

T9_ARM = {"arm": None, "clf": None, "ref": None}
VENDOR = {"on": False, "seed": None, "fine_tune": False}  # AP1 (preregister_ap1_vendor_default_2026-09-05.md): Mitra's vendor inference stack


def get_predict(model, device, ckpt):
    """Return (predict(Xs, ys, Xq) -> labels, tag). Lazy imports per family."""
    if model == "tabicl":
        import pandas as pd
        from ticp.models.tabicl import TabICLWrapper
        w = TabICLWrapper(n_estimators=1, random_state=0)

        def predict(Xs, ys, Xq, cols):
            lg = w.predict_logits(pd.DataFrame(Xs, columns=cols),
                                  pd.Series(ys), pd.DataFrame(Xq, columns=cols))
            return (lg[:, 1] > lg[:, 0]).astype(int)
        return predict
    if model == "mitra":
        from influence_decay_mitra import (MitraClassifier, enable_deterministic,
                                           DET_KW)
        if VENDOR["on"]:
            # AP1: the AutoGluon inference stack as shipped (random_mirror_x, the per-predict
            # support permutation, bfloat16 autocast), fine_tune=False, the global RNGs seeded
            # to the cell's seed before each fit (variance_vs_n.py --vendor-stack, arm VE)
            import random, torch
            # AP1 addendum: with --fine-tune the package default fine_tune=True
            # (per-task fine-tuning, a training step) is left on; a fresh classifier per cell so no state carries
            def predict(Xs, ys, Xq, cols):
                seed = VENDOR["seed"]
                if seed is None:
                    raise SystemExit("vendor-stack: seed hook unset")
                random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
                clf = MitraClassifier(n_estimators=1, device="cpu", fine_tune=bool(VENDOR["fine_tune"]), verbose=False)
                clf.fit(Xs, ys)
                return np.argmax(clf.predict_proba(Xq), axis=1)
            return predict
        enable_deterministic()
        clf = MitraClassifier(n_estimators=1, device="cpu", fine_tune=False,
                              verbose=False, **DET_KW)

        def predict(Xs, ys, Xq, cols):
            clf.fit(Xs, ys)
            return np.argmax(clf.predict_proba(Xq), axis=1)
        return predict
    if model == "tabfm":
        import tabfm
        from influence_decay_tabfm import build_clf
        m = tabfm.tabfm_v1_0_0_pytorch.load(model_type="classification",
                                            device=device, dtype=None)
        clf = build_clf(m)

        def predict(Xs, ys, Xq, cols):
            clf.fit(Xs, ys)
            return np.argmax(clf.predict_proba(Xq), axis=1)
        return predict
    if model == "tabpfn":
        import torch
        from tabpfn import TabPFNClassifier
        extra = {}
        if T9_ARM["arm"]:
            # preregister_c6_defp_accuracy_2026-08-18.md: the
            # T9 ladder's constructor-level arm (A: FINGERPRINT_FEATURE=False),
            # exactly as k10b_tabpfn.py / influence_decay_tabpfn.py apply it.
            from scripts.exp import _t9_arms as t9
            t9.install(T9_ARM["arm"])
            extra = t9.classifier_kwargs(T9_ARM["arm"])
        clf = TabPFNClassifier(model_path=ckpt, n_estimators=1, device=device,
                               random_state=0,
                               inference_precision=torch.float32,
                               ignore_pretraining_limits=True, **extra)
        T9_ARM["clf"] = clf
        T9_ARM["ref"] = TabPFNClassifier(model_path=ckpt, n_estimators=1, device=device,
                                         random_state=0,
                                         inference_precision=torch.float32,
                                         ignore_pretraining_limits=True) if T9_ARM["arm"] else None

        def predict(Xs, ys, Xq, cols):
            clf.fit(Xs, ys)
            return np.argmax(clf.predict_proba(Xq), axis=1)
        return predict
    # refits
    from influence_decay_refit import build as build_refit

    def predict(Xs, ys, Xq, cols, _name=model):
        m = build_refit(_name, seed=0)
        m.fit(Xs, ys)
        return np.argmax(m.predict_proba(Xq), axis=1)
    return predict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True,
                    choices=["tabicl", "mitra", "tabfm", "tabpfn",
                             "logreg", "xgb", "mlp", "knn", "rf"])
    ap.add_argument("--dataset", default="higgs")
    ap.add_argument("--ns", type=int, nargs="+", default=[64, 128, 256, 512, 1024])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    ap.add_argument("--n-query", type=int, default=200)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--ckpt", default="tabpfn-v2.5-classifier-v2.5_default.ckpt")
    ap.add_argument("--t9-arm", default=None, choices=["A"],
                    help="tabpfn only: T9 constructor-level arm A "
                         "(FINGERPRINT_FEATURE=False), priority 4")
    ap.add_argument("--vendor-stack", action="store_true",
                    help="mitra only; AP1 (preregister_ap1_vendor_default_2026-09-05.md): "
                         "the AutoGluon inference stack as shipped (augmentation, per-predict "
                         "support permutation, bfloat16 autocast) instead of the deterministic "
                         "harness, the global RNGs seeded to the cell's seed before each fit; "
                         "fine_tune=False; rows record vendor_stack")
    ap.add_argument("--fine-tune", action="store_true",
                    help="mitra --vendor-stack only; AP1 addendum: keep the package default fine_tune=True (per-task "
                         "fine-tuning, a training step) so the arm measures the package's default configuration; rows record fine_tune")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", default="r1-accuracy")
    a = ap.parse_args()
    if a.vendor_stack and a.model != "mitra":
        raise SystemExit("--vendor-stack is only valid with --model mitra")
    if a.fine_tune and not a.vendor_stack:
        raise SystemExit("--fine-tune is only valid with --vendor-stack")
    VENDOR["on"] = bool(a.vendor_stack); VENDOR["fine_tune"] = bool(a.fine_tune)
    lf = open(a.out.replace(".json", ".log"), "a")

    def log(s):
        print(s, flush=True); lf.write(s + "\n"); lf.flush()

    ds = get_loader(a.dataset)()
    Xtr, ytr = ds.X_train.reset_index(drop=True), ds.y_train.reset_index(drop=True)
    Xte, yte = ds.X_test.reset_index(drop=True), ds.y_test.reset_index(drop=True)
    nq = min(a.n_query, len(Xte))
    Xq, yq = Xte.values[:nq], yte.values[:nq]
    cols = Xtr.columns

    T9_ARM["arm"] = a.t9_arm
    predict = get_predict(a.model, a.device, a.ckpt)
    log(f"[{a.tag}] {a.model} {a.dataset} n_query={nq} seeds={a.seeds} device={a.device}"
        + (f" t9_arm={a.t9_arm}" if a.t9_arm else "") + (" configuration=vendor-stack" if a.vendor_stack else "") + (" fine_tune=True" if a.fine_tune else ""))
    if a.t9_arm:
        # registered gates (k10b convention): exact repeat determinism of the
        # arm, and a nonzero effect against the unmodified configuration, on
        # the first 64 training rows and the fixed queries.
        X64, y64 = Xtr.values[:64], ytr.values[:64]
        if len(np.unique(y64)) < 2:
            X64, y64 = Xtr.values[:128], ytr.values[:128]
        c, ref = T9_ARM["clf"], T9_ARM["ref"]
        c.fit(X64, y64); p1 = c.predict_proba(Xq)[:, 1]
        c.fit(X64, y64); p2 = c.predict_proba(Xq)[:, 1]
        ref.fit(X64, y64); pr = ref.predict_proba(Xq)[:, 1]
        det, eff = float(np.abs(p2 - p1).max()), float(np.abs(p1 - pr).max())
        log(f"[{a.tag}] t9 arm {a.t9_arm}: repeat determinism max|dp|={det:.2e}, "
            f"effect vs unmodified max|dp|={eff:.4f}")
        if det != 0.0:
            raise SystemExit("t9 gate: arm not exactly deterministic; aborting")
        if eff == 0.0:
            raise SystemExit("t9 gate: arm has no effect on predictions; aborting")
    rows = []
    for n in a.ns:
        if n > len(Xtr):
            continue
        for s in a.seeds:
            rng = np.random.default_rng(s)
            si = rng.choice(len(Xtr), n, replace=False)
            ys = ytr.values[si]
            if len(np.unique(ys)) < 2:
                log(f"  n={n} seed={s} single-class support, skipped")
                continue
            t0 = time.time()
            VENDOR["seed"] = s
            pred = predict(Xtr.values[si], ys, Xq, cols)
            acc = float((pred == yq).mean())
            rows.append(dict(model=a.model, dataset=a.dataset, n=n, seed=s,
                             n_query=nq, acc=acc, sec=float(time.time() - t0),
                             **({"vendor_stack": True} if a.vendor_stack else {}), **({"fine_tune": True} if a.fine_tune else {})))
            log(f"  n={n:5d} seed={s} acc={acc:.4f} ({rows[-1]['sec']:.1f}s)")
            json.dump(rows, open(a.out, "w"), indent=2)
    log(f"[{a.tag}] done -> {a.out}")


if __name__ == "__main__":
    main()
