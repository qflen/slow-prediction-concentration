"""Figure (P3): locality of single-row influence by TabPFN v2.5 preprocessing arm, common-query
study (fixed first 50 unfiltered queries, k = 32 sampled deletions, six seeds, CUDA).
Locality = Spearman correlation, across the 32 sampled deleted rows, between the position-clean
margin response and closeness to the query (negative standardized Euclidean distance), averaged
over queries; mean and 95% t interval over the six seeds. Post hoc analysis of stored predictions.
Also writes the nearest-10% influence enrichment and top-row label atypicality to JSON."""
import glob, json, os, sys
import numpy as np
import matplotlib; matplotlib.use("pdf")
import matplotlib.pyplot as plt
from scipy import stats
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_predict

EV = os.environ.get("CQ_EVIDENCE", "<CQ_EVIDENCE>")
OUTFIG = sys.argv[1]
STYLE = "<CODE_ROOT>/scripts/exp/paper.mplstyle"
ARMS = [("0", "shipped", "#808080", "s", "--"), ("B", "salt pinned", "#B0B0B0", "x", ":"),
        ("A", "fingerprint off", "#0072B2", "o", "-"), ("D", "frozen preprocessing", "#D55E00", "D", "-")]
NS = [64, 128, 256, 512]
res = {}
for ds in ("higgs", "magic"):
    inp = np.load(f"{EV}/inputs/{ds}.npz"); Xtr, ytr = inp["X_train"], inp["y_train"]
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-12
    p = cross_val_predict(HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0),
                          Xtr, ytr, cv=5, method="predict_proba")[:, 1]
    plab = np.where(ytr == 1, p, 1 - p); rid = {r: i for i, r in enumerate(inp["train_row_ids"])}
    for arm, *_ in ARMS:
        for n in NS:
            rho_seed, enr_seed, aty, base = [], [], [], []
            for f in sorted(glob.glob(f"{EV}/gpu-runs/*/cells/{ds}/n{n}/seed*/{arm}/cell.npz")):
                z = np.load(f)
                Zs = (z["X_support"] - mu) / sd; Zq = (z["X_query"] - mu) / sd
                di = z["deletion_indices"]; a = np.abs(z["deletion_margins"] - z["reordered_base_margins"])
                dist = np.linalg.norm(Zs[:, None, :] - Zq[None, :, :], axis=2)
                rk = dist.argsort(0).argsort(0) / (n - 1); near = rk[di] < 0.10
                rho_seed.append(np.nanmean([spearmanr(a[:, q], -dist[di, q])[0] for q in range(a.shape[1])]))
                e = [(a[near[:, q], q].sum() / a[:, q].sum()) / near[:, q].mean()
                     for q in range(a.shape[1]) if a[:, q].sum() > 0 and near[:, q].any()]
                enr_seed.append(np.mean(e))
                pl = np.array([plab[rid[i]] for i in z["support_original_row_ids"]])
                aty += list(pl[di][a.argmax(0)] < 0.5); base.append(np.mean(pl < 0.5))
            r = np.array(rho_seed); q = stats.t.ppf(0.975, len(r) - 1)
            res[f"{ds}_{arm}_{n}"] = dict(rho=float(r.mean()), rho_half=float(q * r.std(ddof=1) / np.sqrt(len(r))),
                                         enrich=float(np.mean(enr_seed)), atyp_top=float(np.mean(aty)),
                                         atyp_base=float(np.mean(base)), seeds=len(r))
json.dump(res, open(OUTFIG.replace(".pdf", ".json"), "w"), indent=1)

plt.style.use(STYLE)
fig, axes = plt.subplots(1, 2, figsize=(5.5, 1.9), sharey=True)
for ax, ds in zip(axes, ("higgs", "magic")):
    ax.axhline(0, color="#8A8A8A", linewidth=0.6, zorder=1)
    for k, (arm, label, col, mk, ls) in enumerate(ARMS):
        x = np.array(NS) * (1 + 0.035 * (k - 1.5))
        y = [res[f"{ds}_{arm}_{n}"]["rho"] for n in NS]; e = [res[f"{ds}_{arm}_{n}"]["rho_half"] for n in NS]
        ax.errorbar(x, y, yerr=e, color=col, marker=mk, linestyle=ls, linewidth=0.9, markersize=3.6,
                    elinewidth=0.6, capsize=0, markerfacecolor=col if mk != "x" else col,
                    markeredgecolor="white" if mk != "x" else col, label=label, zorder=3)
    ax.set_xscale("log", base=2); ax.set_xticks(NS); ax.set_xticklabels([str(n) for n in NS])
    ax.minorticks_off()
    ax.set_title(ds); ax.set_xlabel("context size $n$")
    ax.grid(True, axis="y", color="#E1E0E0", linewidth=0.5, zorder=0)
axes[0].set_ylabel("locality of influence\n(Spearman, influence vs closeness)")
axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), handlelength=2.2)
fig.tight_layout(pad=0.3)
fig.savefig(OUTFIG)
print("wrote", OUTFIG)
