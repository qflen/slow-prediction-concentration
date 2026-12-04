"""Figures for P1/P2.
(a) fig_datasets.pdf: spread slope per dataset (14 datasets, initial windows) for TabPFN v2.5,
    TabICLv2, RF-MC, HGB-es and logistic regression, from results/r1_scored.json.
(b) fig_drift.pdf: per-octave drift/spread (x) against the local spread slope over the same octave
    (y) on disjoint higgs, 256-16,384 rows, for checkpoints and references (stored runs + R2 fits).
Usage: python fig_p1p2.py <figures_dir>"""
import json, os, sys
import numpy as np
import matplotlib; matplotlib.use("pdf")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze import run, spread_of, rf_spread, RES

FIG = sys.argv[1]
plt.style.use("<CODE_ROOT>/scripts/exp/paper.mplstyle")
BLUE, GREEN, VERM, GREY, BLACK = "#0072B2", "#009E73", "#D55E00", "#808080", "#000000"

# (a) datasets ---------------------------------------------------------------------------------
HAVE_R1 = os.path.exists(os.path.join(RES, "r1_scored.json"))
sc = json.load(open(os.path.join(RES, "r1_scored.json")))["rows"] if HAVE_R1 else {}
order = sorted(sc, key=lambda d: sc[d]["slope"]["v25"])
if not HAVE_R1:
    print("r1 not scored yet; skipping fig_datasets")
series = [("v25", "TabPFN v2.5", BLUE, "o", True), ("tabicl", "TabICLv2", GREEN, "P", True),
          ("rf", "random forest", VERM, "D", True),
          ("logreg", "logistic regression", BLACK, "s", False)]
if HAVE_R1:
  fig, ax = plt.subplots(figsize=(5.5, 2.5))
  y = np.arange(len(order))
  ax.axvline(-0.5, color="#404040", linestyle="--", linewidth=0.7, zorder=1)
  ax.text(-0.5, len(order) - 0.35, " $n^{-1/2}$", fontsize=7, color="#404040", va="bottom")
  for k, (key, lab, col, mk, filled) in enumerate(series):
      xs = [sc[d]["slope"][key] for d in order]
      ax.plot(xs, y + (k - 1.5) * 0.15, linestyle="none", marker=mk, markersize=3.6, color=col,
              markerfacecolor=col if filled else "white", markeredgecolor=col if not filled else "white",
              markeredgewidth=0.6, label=lab, zorder=3)
  ax.set_yticks(y); ax.set_yticklabels([d.replace("_", " ") for d in order])
  ax.set_xlabel("spread slope (probability scale; 64 to 512 rows, higgs and magic 64 to 1024)")
  ax.grid(True, axis="x", color="#E1E0E0", linewidth=0.5, zorder=0)
  ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
  fig.tight_layout(pad=0.3); fig.savefig(os.path.join(FIG, "fig_datasets.pdf")); plt.close(fig)

# (b) drift vs local slope -----------------------------------------------------------------------
rng = np.random.default_rng(5)
def octaves(P, ns, rf_v=None):
    R = min(P[n].shape[0] for n in ns); h = R // 2; pts = []
    for a, b in zip(ns[:-1], ns[1:]):
        A, B = P[a][:R], P[b][:R]; acc = 0.0
        for _ in range(200):
            s = rng.permutation(R); i1, i2 = s[:h], s[h:2 * h]
            acc += np.mean((B[i1].mean(0) - A[i1].mean(0)) * (B[i2].mean(0) - A[i2].mean(0)))
        if rf_v is None:
            sa, sb = spread_of(A), spread_of(B); va = A.var(0, ddof=1).mean()
        else:
            sa, sb = rf_spread(A, rf_v[a][:R]), rf_spread(B, rf_v[b][:R]); va = sa ** 2
        pts.append((np.sqrt(max(acc / 200, 0) / va), np.log(sb / sa) / np.log(2)))
    return pts
groups = [("TabPFN v2.5", "dh-v25-higgs", BLUE, "o"), ("TabPFN v3", "rh-v3-dh-higgs", BLUE, "^"),
          ("TabICLv2", "rh-tabicl-dh-higgs", GREEN, "P"), ("TabFM", "rh-tabfm-dh-higgs", "#CC79A7", "v"),
          ("TabPFN v1", "rh-v1-dh-higgs", "#56B4E9", "D"), ("Mitra", "dh-mitra-higgs", "#E69F00", "s"),
          ("logistic regression", "dh-logreg-higgs", BLACK, "s"), ("$\\sqrt{n}$-NN", "ap-knnsqrt-dh-higgs", GREY, "x")]
fig, ax = plt.subplots(figsize=(3.3, 2.3))
allpts = {}
for lab, tag, col, mk in groups:
    r = run(tag); ns = [n for n in sorted(r) if 256 <= n <= 16384]
    pts = octaves({n: np.array(r[n]["probs"], float) for n in ns}, ns); allpts[lab] = pts
    ax.plot([p[0] for p in pts], [p[1] for p in pts], linestyle="none", marker=mk, color=col, markersize=3.6,
            markerfacecolor=col if mk != "x" else col, markeredgecolor="white" if mk != "x" else col,
            markeredgewidth=0.5, label=lab, zorder=3)
z = np.load(os.path.join(RES, "r2_dh_higgs.npz")); ns = [int(n) for n in z["ns"]]
for lab, key, col, mk in [("random forest", "rf", VERM, "D"), ("boosting, early stop", "hgb", GREY, "^")]:
    P = {n: z[f"{key}_p_n{n}"] for n in ns}
    pts = octaves(P, ns, rf_v={n: z[f"rf_v_n{n}"] for n in ns} if key == "rf" else None); allpts[lab] = pts
    ax.plot([p[0] for p in pts], [p[1] for p in pts], linestyle="none", marker=mk, color=col, markersize=3.6,
            markerfacecolor="white", markeredgecolor=col, markeredgewidth=0.8, label=lab, zorder=3)
ax.axhline(-0.5, color="#404040", linestyle="--", linewidth=0.7, zorder=1)
ax.set_xlabel("drift / spread over the octave (256 to 16,384 rows)"); ax.set_ylabel("local spread slope")
ax.grid(True, color="#E1E0E0", linewidth=0.5, zorder=0)
ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.02), fontsize=6.5)
fig.tight_layout(pad=0.3); fig.savefig(os.path.join(FIG, "fig_drift.pdf")); plt.close(fig)
xs = np.array([p[0] for v in allpts.values() for p in v]); ys = np.array([p[1] for v in allpts.values() for p in v])
from scipy.stats import spearmanr
json.dump(dict(points={k: v for k, v in allpts.items()}, spearman=float(spearmanr(xs, ys)[0]), n_points=len(xs)),
          open(os.path.join(RES, "fig_drift_points.json"), "w"), indent=1, default=float)
print("Spearman(drift, local slope) over", len(xs), "octave points:", round(float(spearmanr(xs, ys)[0]), 3))
