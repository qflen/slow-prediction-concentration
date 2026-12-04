r"""Compare trained and randomized models' responses to support labels.

Flips every support label and reports the median absolute change in
log-odds, separately for each model and configuration. A small response
limits interpretation of a randomized model's influence slope. These are
descriptive measurements: no numerical validity threshold was registered."""
from __future__ import annotations
import argparse, json, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scripts.exp._loaders import get_loader


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mitra", "tabicl", "tabfm", "tabpfn"], required=True)
    ap.add_argument("--dataset", default="higgs")
    ap.add_argument("--ns", type=int, nargs="+", default=[64, 256, 512])
    ap.add_argument("--n-query", type=int, default=200)
    ap.add_argument("--model-path", default=None,
                    help="tabicl only: shuffled-arm checkpoint override "
                         "(default: the trunk-scoped control; pass the "
                         "full-scope ckpt for the G8 arm)")
    ap.add_argument("--mitra-state-dict", default=None,
                    help="mitra only: state-dict override for the second "
                         "arm (witness path: an interpolated checkpoint "
                         "instead of the default shuffled control)")
    ap.add_argument("--device", default=None, help="tabicl only")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or f"scripts/exp/control_validity_{a.model}.json"
    ds = get_loader(a.dataset)()
    Xtr, ytr = ds.X_train.values, ds.y_train.values
    Xte, yte = ds.X_test.values, ds.y_test.values

    def make(shuffled):
        if a.model == "mitra":
            from influence_decay_mitra import (MitraClassifier, enable_deterministic,
                                               DET_KW, enable_state_dict_override)
            enable_deterministic()
            if shuffled:
                enable_state_dict_override(a.mitra_state_dict or
                                           "scripts/exp/mitra_shuffled_trunk.safetensors")
            clf = MitraClassifier(n_estimators=1, device="cpu", fine_tune=False,
                                  verbose=False, **DET_KW)
            def f(Xs, ys, Xq):
                clf.fit(Xs, ys)
                p = np.clip(clf.predict_proba(Xq), 1e-12, 1.0)
                return np.log(p[:, 1]) - np.log(p[:, 0])
            return f
        if a.model == "tabfm":
            import tabfm
            from influence_decay_tabfm import build_clf, shuffle_trunk, margins as fm_margins
            m = tabfm.tabfm_v1_0_0_pytorch.load(model_type="classification",
                                                device="mps", dtype=None, use_cache=False)
            if shuffled:
                shuffle_trunk(m, scope=m)
            return lambda Xs, ys, Xq: fm_margins(build_clf(m), Xs, ys, Xq)
        if a.model == "tabpfn":
            import influence_decay_tabpfn as T
            T.SHUFFLE_SEED["on"] = False
            c = T.build(T.DEFAULT_CKPT, "mps"); c.fit(Xtr[:64], ytr[:64])
            if shuffled:
                T.shuffle_all(c); T.SHUFFLE_SEED["on"] = True
            return lambda Xs, ys, Xq: T.margins(c, Xs, ys, Xq)
        from ticp.models.tabicl import TabICLWrapper
        import pandas as pd
        shuf_path = a.model_path or "scripts/exp/tabicl_v2_shuffled_trunk.ckpt"
        wk = {"model_path": shuf_path} if shuffled else {}
        if a.device:
            wk["device"] = a.device
        w = TabICLWrapper(n_estimators=1, random_state=0, **wk)
        cols = ds.X_train.columns
        def f(Xs, ys, Xq):
            lg = w.predict_logits(pd.DataFrame(Xs, columns=cols), pd.Series(ys),
                                  pd.DataFrame(Xq, columns=cols))
            return lg[:, 1] - lg[:, 0]
        return f

    rows = []
    for shuffled in (False, True):
        fn = make(shuffled)
        for n in a.ns:
            rng = np.random.default_rng(0)
            si = rng.choice(len(Xtr), n, replace=False)
            Xq = Xte[:a.n_query]
            m = fn(Xtr[si], ytr[si], Xq)
            m_flip = fn(Xtr[si], 1 - ytr[si], Xq)
            r = float(np.median(np.abs(m_flip - m)))
            acc = float(((m > 0).astype(int) == yte[:a.n_query]).mean())
            rows.append(dict(arm="shuffled" if shuffled else "trained", n=n,
                             label_flip_response=r, acc=acc,
                             median_abs_margin=float(np.median(np.abs(m)))))
            print(f"{rows[-1]['arm']:9s} n={n:5d} acc={acc:.3f} "
                  f"med|margin|={rows[-1]['median_abs_margin']:.4f} "
                  f"LABEL-FLIP RESPONSE={r:.4f}", flush=True)
            json.dump(rows, open(out, "w"), indent=2)
    tr = {r["n"]: r["label_flip_response"] for r in rows if r["arm"] == "trained"}
    sh = {r["n"]: r["label_flip_response"] for r in rows if r["arm"] == "shuffled"}
    print("\nratio trained/shuffled label-flip response:")
    for n in sorted(tr):
        if n in sh and sh[n] > 0:
            print(f"  n={n:5d}: {tr[n]/sh[n]:8.1f}x   "
                  f"{'CONTROL CONTEXT-BLIND, exponent uninterpretable' if tr[n]/sh[n] > 10 else 'control reads context, valid'}")


if __name__ == "__main__":
    main()
