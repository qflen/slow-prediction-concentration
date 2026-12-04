r"""C1 order-sensitivity diagnostic for TabFM and TabPFN (K12 registration, sec 4).

20 caller-applied support permutations, fixed queries, per-query margin std.
The models lack row positional encodings, so the registered prediction is
noise below 1e-4."""
from __future__ import annotations
import argparse, json, warnings
warnings.filterwarnings("ignore")
import numpy as np
from scripts.exp._loaders import get_loader


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["tabfm", "tabpfn"], required=True)
    ap.add_argument("--dataset", default="higgs")
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--n-query", type=int, default=10)
    ap.add_argument("--perms", type=int, default=20)
    a = ap.parse_args()
    out = f"scripts/exp/k0_order_{a.model}.json"
    ds = get_loader(a.dataset)()
    Xtr, ytr = ds.X_train.values, ds.y_train.values
    Xq = ds.X_test.values[: a.n_query]

    if a.model == "tabfm":
        import tabfm
        from influence_decay_tabfm import build_clf, margins as mg
        m = tabfm.tabfm_v1_0_0_pytorch.load(model_type="classification",
                                            device="mps", dtype=None)
        f = lambda Xs, ys: mg(build_clf(m), Xs, ys, Xq)
    else:
        import influence_decay_tabpfn as T
        c = T.build(T.DEFAULT_CKPT, "mps")
        f = lambda Xs, ys: T.margins(c, Xs, ys, Xq)

    rng = np.random.default_rng(0)
    si = rng.choice(len(Xtr), a.n, replace=False)
    Xs, ys = Xtr[si], ytr[si]
    base = f(Xs, ys)
    prng = np.random.default_rng(42)
    M = np.stack([f(Xs[p], ys[p]) for p in (prng.permutation(a.n) for _ in range(a.perms))])
    std_q = M.std(axis=0, ddof=1)
    res = dict(model=a.model, dataset=a.dataset, n=a.n, perms=a.perms,
               n_query=a.n_query, order_std_mean=float(std_q.mean()),
               order_std_max=float(std_q.max()),
               median_abs_margin=float(np.median(np.abs(base))),
               gate_pass=bool(std_q.max() < 1e-4))
    json.dump(res, open(out, "w"), indent=2)
    print(f"[{a.model}] order std mean={res['order_std_mean']:.2e} "
          f"max={res['order_std_max']:.2e} vs median|margin|="
          f"{res['median_abs_margin']:.3f}  gate_pass={res['gate_pass']}")


if __name__ == "__main__":
    main()
