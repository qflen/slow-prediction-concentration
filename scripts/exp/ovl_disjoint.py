r"""Stage b: disjoint-partition support-draw spread arm.

Registration: registrations/preregister_c6_overlap_2026-08-18.md. Purpose: measure, with new compute, how much
finite-pool support overlap attenuates the measured across-draw spread of
the two TabPFN extension arms on magic (primary) and higgs (secondary), by
drawing DISJOINT supports (random partitions of the training pool into
m = floor(N/n) blocks of size n) and comparing their across-block spread
to the stored overlapping arms' (amd1-v1-var-*, ext1-v25-*).

Protocol (registration verbatim): for each n and partition p, perm =
default_rng(20_000 + p).permutation(N); block j = perm[j n:(j+1) n]; the
predictive probability of class 1 on the first 50 test rows (the stored
arms' queries) is recorded per block. No deletion, no order floor (the
stored arms carry the floors at these n). Reproduction gate before any
partition cell: the stored arm's rep-0 support at every disjoint n is
refit from its stored support_indices and must reproduce probs[0] to
max|dp| <= 1e-5, else HALT.

--model v25: k10b_tabpfn.py's classifier verbatim (tabpfn 8.2.0,
  n_estimators=1, random_state=0, float32, ignore_pretraining_limits,
  device mps); data via scripts.exp._loaders (PYTHONPATH=.).
--model v1: tabpfn_v1_arms.py's spread branch verbatim (tabpfn 0.1.8 in
  .venv-tabpfn-v1, N_ensemble_configurations=1, seed=0, cpu,
  overwrite_warning=True, probs clipped to [1e-7, 1-1e-7]); data from
  scripts/exp/v1_data_{dataset}.npz. Self-contained (no ticp import)."""
from __future__ import annotations
import argparse, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EPS = 1e-7
GATE = 1e-5


def load_v1(dataset):
    z = np.load(os.path.join(HERE, f"v1_data_{dataset}.npz"))
    return z["X_train"], z["y_train"], z["X_test"]


def load_v25(dataset):
    sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
    from scripts.exp._loaders import get_loader
    ds = get_loader(dataset)()
    Xtr = ds.X_train.reset_index(drop=True).values
    ytr = ds.y_train.reset_index(drop=True).values
    Xte = ds.X_test.reset_index(drop=True).values
    return Xtr, ytr, Xte


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["v25", "v1"], required=True)
    ap.add_argument("--dataset", choices=["magic", "higgs"], required=True)
    ap.add_argument("--cells", nargs="+", required=True,
                    help="n:P pairs, e.g. 512:4 1024:7 2048:14 4096:32")
    ap.add_argument("--ref", required=True,
                    help="stored overlapping arm JSON (rep-0 reproduction gate)")
    ap.add_argument("--n-query", type=int, default=50)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--ckpt", default="tabpfn-v2.5-classifier-v2.5_default.ckpt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    lf = open(a.out.replace(".json", ".log"), "a")

    def log(s):
        print(s, flush=True); lf.write(s + "\n"); lf.flush()

    if a.model == "v25":
        import torch
        from tabpfn import TabPFNClassifier
        Xtr, ytr, Xte = load_v25(a.dataset)
        clf = TabPFNClassifier(model_path=a.ckpt, n_estimators=1, device=a.device,
                               random_state=0, inference_precision=torch.float32,
                               ignore_pretraining_limits=True)

        def prob(Xs, ys):
            clf.fit(Xs, ys)
            return clf.predict_proba(Xq)[:, 1]
        desc = f"tabpfn-v2.5 ckpt={a.ckpt} device={a.device} n_estimators=1 fp32"
    else:
        from tabpfn import TabPFNClassifier
        Xtr, ytr, Xte = load_v1(a.dataset)
        clf = TabPFNClassifier(device="cpu", N_ensemble_configurations=1, seed=0)

        def prob(Xs, ys):
            clf.fit(Xs, ys, overwrite_warning=True)
            return np.clip(clf.predict_proba(Xq)[:, 1], EPS, 1.0 - EPS)
        desc = "tabpfn-v1(0.1.8) cpu N_ensemble_configurations=1"
    Xq = Xte[:a.n_query]
    N = len(Xtr)
    cells = [(int(c.split(":")[0]), int(c.split(":")[1])) for c in a.cells]
    ref = {r["n"]: r for r in json.load(open(a.ref))}
    log(f"[{a.tag}] {desc} dataset={a.dataset} N={N} n_query={a.n_query} "
        f"cells={cells} ref={a.ref}")

    # reproduction gate at every disjoint n, before any partition cell
    gates = {}
    for n, _ in cells:
        rr = ref[n]
        si0 = np.asarray(rr["support_indices"][0])
        p0 = np.asarray(rr["probs"][0])
        got = prob(Xtr[si0], ytr[si0])
        d = float(np.abs(got - p0).max())
        gates[n] = d
        log(f"  gate n={n}: rep-0 refit max|dp|={d:.2e} ({'PASS' if d <= GATE else 'FAIL'})")
    if any(d > GATE for d in gates.values()):
        log(f"[{a.tag}] HALT: reproduction gate failed; no partition cell run")
        raise SystemExit(3)

    rows = []
    for n, P in cells:
        m = N // n
        t0 = time.time()
        probs = np.empty((P, m, len(Xq)))
        blocks = []
        skipped = []
        for p in range(P):
            perm = np.random.default_rng(20_000 + p).permutation(N)
            bl = []
            for j in range(m):
                si = perm[j * n:(j + 1) * n]
                bl.append([int(v) for v in si])
                if len(np.unique(ytr[si])) < 2:
                    skipped.append((p, j))
                    probs[p, j] = np.nan
                    continue
                probs[p, j] = prob(Xtr[si], ytr[si])
            blocks.append(bl)
        # descriptive per-cell summaries (the registered statistics live in
        # ovl_score.py, which recomputes everything from the stored probs)
        v_disj = np.nanmean(np.nanvar(probs, axis=1, ddof=1), axis=0).mean()
        v_all = probs.reshape(P * m, -1).var(axis=0, ddof=1).mean()
        v_ovl = np.asarray(ref[n]["probs"]).var(axis=0, ddof=1).mean()
        rec = dict(n=n, N=N, m=m, P=P, fits=P * m,
                   partition_seeds=[20_000 + p for p in range(P)],
                   gate_max_dp=gates[n], skipped_blocks=skipped,
                   v_disj=float(v_disj), v_all=float(v_all),
                   v_ovl_stored=float(v_ovl),
                   sd_ratio_disj_over_ovl=float(np.sqrt(v_disj / v_ovl)),
                   sec=float(time.time() - t0),
                   probs=[[[float(v) for v in row] for row in blk] for blk in probs],
                   block_indices=blocks)
        rows.append(rec)
        log(f"  n={n:5d} m={m} P={P} fits={P*m} V_disj={v_disj:.6f} V_all={v_all:.6f} "
            f"V_ovl(stored)={v_ovl:.6f} SD ratio disj/ovl={rec['sd_ratio_disj_over_ovl']:.4f} "
            f"lin-extreme={(1-n/N)**-0.5:.4f} ({rec['sec']:.0f}s)")
        json.dump(rows, open(a.out, "w"))
    log(f"[{a.tag}] done -> {a.out}")


if __name__ == "__main__":
    main()
