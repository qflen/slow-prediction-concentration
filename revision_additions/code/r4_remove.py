"""R4 (preregister_rebuttal_2026-11-06.md): remove the most influential rows vs random rows.

For each stored k = n matrix at n = 512 (seeds 0-5), rank support rows by mean influence over the
cell's 50 ranking queries (margin scale; Dclean when stored, else |D - base|). Remove the top m
(m in {5, 26}) or m random rows (5 sets, rng 90_000 + seed); refit; evaluate on the first 2000 test
rows not among the ranking queries. Stores per-fit accuracy, log-loss, Brier, removed row ids.
Usage: python r4_remove.py --model v25|v25A|tabicl|logreg --out f.npz
"""
import argparse, csv, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import make, ROOT  # noqa: E402
sys.path[:0] = [ROOT, f"{ROOT}/scripts/exp"]
from _loaders import get_loader  # noqa: E402

E = f"{ROOT}/scripts/exp"
QID = "<QUERY_IDENTITIES_CSV>"
MATS = {
    ("v25", "higgs"): "rh_v25_exact_higgs_rms_mats", ("v25", "magic"): "rh_v25_exact_magic_rms_mats",
    ("v25A", "higgs"): "rh_v25A_exact_higgs_rms_mats", ("v25A", "magic"): "rh_v25A_exact_magic_rms_mats",
    ("tabicl", "higgs"): "rms_tabicl_higgs_mats", ("tabicl", "magic"): "rms_tabicl_magic_mats",
    ("logreg", "higgs"): "rh_refit_kn_higgs_rms_mats", ("logreg", "magic"): "rh_refit_kn_magic_rms_mats",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    qids = {}
    with open(QID) as f:
        for row in csv.DictReader(f):
            qids[row["file"]] = np.array([int(x) for x in row["test_row_indices"].split()])
    out = {}; t0 = time.time()
    for dsn in ("higgs", "magic"):
        ds = get_loader(dsn)()
        Xtr = ds.X_train.reset_index(drop=True); cols = Xtr.columns
        Xtr = Xtr.values.astype(float); ytr = ds.y_train.reset_index(drop=True).values.astype(int)
        Xte = ds.X_test.reset_index(drop=True).values.astype(float); yte = ds.y_test.reset_index(drop=True).values.astype(int)
        margin, _ = make(a.model, a.device, cols)
        d = MATS[(a.model, dsn)]
        for seed in range(6):
            rel = f"{d}/{'logreg_' if a.model == 'logreg' else ''}n512_s{seed}.npz"
            z = np.load(f"{E}/{rel}", allow_pickle=False)
            D, base, si, ki = z["D"], z["base"].astype(float), z["si"], z["ki"]
            assert D.shape[0] == 512
            infl = z["Dclean"] if "Dclean" in z.files else np.abs(D - base[None, :])
            score = np.zeros(512); score[ki] = infl.mean(1)            # per support position
            order = np.argsort(-score)
            rank_q = set(qids[rel].tolist())
            ev = np.array([i for i in range(len(Xte)) if i not in rank_q][:2000])
            Xe, ye = Xte[ev], yte[ev]
            rng = np.random.default_rng(90_000 + seed)
            for m in (5, 26):
                sets = [("top", order[:m])] + [(f"rand{j}", rng.choice(512, m, replace=False)) for j in range(5)]
                for name, rem in sets:
                    keep = np.setdiff1d(np.arange(512), rem)
                    _, p = margin(Xtr[si[keep]], ytr[si[keep]], Xe)
                    pc = np.clip(p, 1e-12, 1 - 1e-12)
                    out[f"{dsn}_s{seed}_m{m}_{name}"] = np.array([
                        np.mean((p > 0.5) == ye), -np.mean(ye * np.log(pc) + (1 - ye) * np.log(1 - pc)),
                        np.mean((p - ye) ** 2)])
                    out[f"{dsn}_s{seed}_m{m}_{name}_rows"] = si[rem]
            # unremoved reference fit on the same evaluation rows
            _, p = margin(Xtr[si], ytr[si], Xe); pc = np.clip(p, 1e-12, 1 - 1e-12)
            out[f"{dsn}_s{seed}_full"] = np.array([np.mean((p > 0.5) == ye),
                                                   -np.mean(ye * np.log(pc) + (1 - ye) * np.log(1 - pc)),
                                                   np.mean((p - ye) ** 2)])
            print(f"[{a.model}] {dsn} seed={seed} {time.time()-t0:.0f}s", flush=True)
            np.savez_compressed(a.out, **out)
    print("complete", flush=True)


if __name__ == "__main__":
    main()
