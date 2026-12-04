"""Post hoc, analysis-only characterization of influential support rows.

Reads the recovered k = n deletion matrices (no model calls). For each arm, cell
(n, seed) and fixed query q, the margin-scale deletion response of support row i
is d_i(q) = Dclean[i, q] when position-clean values exist, else |D[i, q] - base[q]|.

Per arm and n, pooled over seeds and the 50 queries:
  nn_pct     median distance-rank percentile of the top-influence row among the
             support (0 = query's nearest support row; 0.5 = no locality)
  rho_close  mean over queries of Spearman(d_i, -||z_i - z_q||)
  lab_q      share of top rows whose label differs from the query's label
             (base: same share over all support rows)
  atyp       share of top rows whose label is improbable given x under 5-fold
             out-of-fold HistGradientBoosting (p_oof(y_i | x_i) < 0.5); base rate over all rows
  bnd        median |p_oof(x_i) - 1/2| of top rows (all rows in brackets)
  sparse     median local-sparsity percentile (distance to 10th train NN) of top rows
  harm       share of queries where deleting the top row moves the margin toward the
             query's true label (the row was pulling that query toward the wrong class)
  ess        mean over queries of (sum_i d_i)^2 / sum_i d_i^2  (participation count)
  top5       mean share of total influence carried by the 5 largest rows
Slopes: per-seed OLS of log(ess) on log n, mean (SE) over seeds.
"""
from __future__ import annotations
import csv, glob, json, os, re, sys
import numpy as np
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_predict
from sklearn.neighbors import NearestNeighbors

ROOT = "<CODE_ROOT>"
E = f"{ROOT}/scripts/exp"
QID = "<QUERY_IDENTITIES_CSV>"
sys.path[:0] = [ROOT, f"{ROOT}/scripts/exp"]
from _loaders import get_loader  # noqa: E402

ARMS = {
    "higgs": [
        ("TabPFN v2.5 shipped", "rh_v25_exact_higgs_rms_mats", None),
        ("TabPFN v2.5 fp off", "rh_v25A_exact_higgs_rms_mats", None),
        ("TabPFN v3 shipped", "rh_v3_exact_higgs_mats", None),
        ("TabPFN v3 fp off", "rh_v3A_exact_higgs_mats", None),
        ("TabICLv2", "rms_tabicl_higgs_mats", None),
        ("TabFM", "rh_tabfm_exact_higgs_mats", None),
        ("Mitra (64-256)", "rh_mitra_exact_higgs_laptop_mats", None),
        ("logreg refit", "rh_refit_kn_higgs_rms_mats", "logreg"),
        ("5-NN refit", "rh_refit_kn_higgs_rms_mats", "knn"),
    ],
    "magic": [
        ("TabPFN v2.5 shipped", "rh_v25_exact_magic_rms_mats", None),
        ("TabPFN v2.5 fp off", "rh_v25A_exact_magic_rms_mats", None),
        ("TabPFN v3 shipped", "rh_v3_exact_magic_mats", None),
        ("TabPFN v3 fp off", "rh_v3A_exact_magic_mats", None),
        ("TabICLv2", "rms_tabicl_magic_mats", None),
        ("TabFM", "rh_tabfm_exact_magic_rms_mats", None),
        ("Mitra (64-256)", "rh_mitra_exact_magic_rms_mats", None),
        ("logreg refit", "rh_refit_kn_magic_rms_mats", "logreg"),
        ("5-NN refit", "rh_refit_kn_magic_rms_mats", "knn"),
    ],
}


def load_qids():
    out = {}
    with open(QID) as f:
        for r in csv.DictReader(f):
            out[r["file"]] = np.array([int(x) for x in r["test_row_indices"].split()])
    return out


def main():
    qids = load_qids()
    results = {}
    for ds_name, arms in ARMS.items():
        ds = get_loader(ds_name)()
        Xtr = ds.X_train.reset_index(drop=True).values.astype(float)
        ytr = ds.y_train.reset_index(drop=True).values.astype(int)
        Xte = ds.X_test.reset_index(drop=True).values.astype(float)
        yte = ds.y_test.reset_index(drop=True).values.astype(int)
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-12
        Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
        hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
        p_oof = cross_val_predict(hgb, Xtr, ytr, cv=5, method="predict_proba")[:, 1]
        p_lab = np.where(ytr == 1, p_oof, 1 - p_oof)          # p_oof(y_i | x_i)
        nn = NearestNeighbors(n_neighbors=11).fit(Ztr)
        d10 = nn.kneighbors(Ztr)[0][:, 10]                     # 10th NN, self excluded
        sparse_pct = d10.argsort().argsort() / (len(d10) - 1)
        hgb_acc = float(((p_oof > 0.5) == ytr).mean())
        results[ds_name] = {"hgb_oof_acc": hgb_acc, "arms": {}}
        print(f"\n=== {ds_name}: train {Xtr.shape}, HGB out-of-fold acc {hgb_acc:.3f}, "
              f"atypical-label base rate {np.mean(p_lab < 0.5):.3f}")
        for label, d, prefix in arms:
            pat = f"{E}/{d}/{prefix + '_' if prefix else ''}n*_s*.npz"
            files = sorted(glob.glob(pat))
            per_n = {}
            for fp in files:
                m = re.search(r"n(\d+)_s(\d+)\.npz$", fp)
                n, seed = int(m.group(1)), int(m.group(2))
                z = np.load(fp, allow_pickle=False)
                rel = os.path.relpath(fp, E)
                if rel not in qids:
                    raise SystemExit(f"no query identities for {rel}")
                tq = qids[rel]
                D, base, si, ki = z["D"], z["base"].astype(float), z["si"], z["ki"]
                if D.shape[0] != n:
                    continue  # only exact k = n cells
                infl = z["Dclean"] if "Dclean" in z.files else np.abs(D - base[None, :])
                signed = (D - base[None, :]) * np.sign(base)[None, :]
                rows = si[ki]                                   # train index of each deleted row
                ylab_q = yte[tq]
                assert np.all(ylab_q == (base > 0)), "query labels must equal sign(base)"
                Zs, Zq = Ztr[rows], Zte[tq]
                dist = np.linalg.norm(Zs[:, None, :] - Zq[None, :, :], axis=2)   # n x 50
                rank_pct = dist.argsort(0).argsort(0) / (n - 1)
                top = infl.argmax(0)
                qi = np.arange(len(tq))
                rec = per_n.setdefault(n, {k: [] for k in
                    ["nn_pct", "rho", "labq", "labq_all", "atyp", "atyp_all", "bnd", "bnd_all",
                     "sparse", "harm", "ess", "top5", "seed", "sign_ok"]})
                rec["nn_pct"] += list(rank_pct[top, qi])
                rec["rho"] += [spearmanr(infl[:, j], -dist[:, j])[0] for j in qi]
                ys = ytr[rows]
                rec["labq"] += list(ys[top] != ylab_q)
                rec["labq_all"] += list((ys[:, None] != ylab_q[None, :]).mean(0))
                rec["atyp"] += list(p_lab[rows][top] < 0.5)
                rec["atyp_all"].append(np.mean(p_lab[rows] < 0.5))
                rec["bnd"] += list(np.abs(p_oof[rows][top] - 0.5))
                rec["bnd_all"].append(np.median(np.abs(p_oof[rows] - 0.5)))
                rec["sparse"] += list(sparse_pct[rows][top])
                rec["harm"] += list(signed[top, qi] > 0)
                # consistency of the signed (order-contaminated) response with the clean magnitude
                rec["sign_ok"] += list(np.abs(np.abs(D - base[None, :])[top, qi] - infl[top, qi])
                                       <= 0.25 * infl[top, qi])
                s1, s2 = infl.sum(0), (infl ** 2).sum(0)
                ess = np.where(s2 > 0, s1 ** 2 / np.maximum(s2, 1e-300), np.nan)
                rec["ess"].append((seed, float(np.nanmean(ess))))
                srt = -np.sort(-infl, axis=0)
                rec["top5"] += list(srt[:5].sum(0) / np.maximum(s1, 1e-300))
            # summarize
            ns = sorted(per_n)
            arm_out = {}
            print(f"\n{label}")
            print("   n  nn_pct rho_close lab_q(all) atyp(all)  bnd(all)   sparse harm  ess(n-frac) top5  signOK")
            for n in ns:
                r = per_n[n]
                ess_vals = [v for _, v in r["ess"]]
                row = dict(
                    n=n, nn_pct=float(np.median(r["nn_pct"])), rho=float(np.nanmean(r["rho"])),
                    labq=float(np.mean(r["labq"])), labq_all=float(np.mean(r["labq_all"])),
                    atyp=float(np.mean(r["atyp"])), atyp_all=float(np.mean(r["atyp_all"])),
                    bnd=float(np.median(r["bnd"])), bnd_all=float(np.mean(r["bnd_all"])),
                    sparse=float(np.median(r["sparse"])), harm=float(np.mean(r["harm"])),
                    ess=float(np.mean(ess_vals)), top5=float(np.mean(r["top5"])),
                    sign_ok=float(np.mean(r["sign_ok"])), seeds=len(r["ess"]))
                arm_out[n] = row
                print(f"{n:5d}  {row['nn_pct']:.3f}  {row['rho']:+.3f}   {row['labq']:.2f}({row['labq_all']:.2f})"
                      f"  {row['atyp']:.2f}({row['atyp_all']:.2f})  {row['bnd']:.3f}({row['bnd_all']:.3f})"
                      f"  {row['sparse']:.2f}  {row['harm']:.2f}  {row['ess']:7.1f}({row['ess']/n:.2f})"
                      f"  {row['top5']:.2f}  {row['sign_ok']:.2f}")
            # per-seed ESS slope
            seeds = sorted({s for n in ns for s, _ in per_n[n]["ess"]})
            slopes = []
            for s in seeds:
                pts = [(n, v) for n in ns for ss, v in per_n[n]["ess"] if ss == s]
                if len(pts) >= 3:
                    x, y = np.log([p[0] for p in pts]), np.log([p[1] for p in pts])
                    slopes.append(np.polyfit(x, y, 1)[0])
            if slopes:
                sl = np.array(slopes)
                se = sl.std(ddof=1) / np.sqrt(len(sl)) if len(sl) > 1 else float("nan")
                print(f"   ESS slope vs n: {sl.mean():+.3f} (SE {se:.3f}, {len(sl)} seeds)")
                arm_out["ess_slope"] = [float(sl.mean()), float(se), len(sl)]
            results[ds_name]["arms"][label] = arm_out
    with open(os.path.join(os.path.dirname(__file__), "influential_rows.json"), "w") as f:
        json.dump(results, f, indent=1, default=float)


if __name__ == "__main__":
    main()
