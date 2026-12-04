#!/usr/bin/env python
r"""Spread and accuracy from stored disjoint HIGGS measurements.

Use reproduce.py figures to resolve inputs from the evidence bundle.
Accuracy intervals condition on the 2,000 fixed queries and use the
eight support-level accuracies. Floor-excluded spread cells are hollow.
"""
import argparse, json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from make_figures import FAMILY, GUIDE, MUTED, STYLE_FILE, log_ticks, style_axes, series_kw  # noqa: E402
from fig_check import check_text  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
EXP = os.path.join(ROOT, "scripts", "exp")
OUT = os.path.join(ROOT, "writeup", "paper", "figures")
X_LO, X_HI = 1024, 32768
# (label, spread artifact, accuracy artifact, style key, arm kind)
SERIES = [
    ("TabPFN v2.5", "dh_v25_higgs.json", "ap_acc_dh_v25.json", "TabPFN v2.5", "trained"),
    ("TabPFN v3", "rh_v3_dh_higgs.json", "ap_acc_dh_v3.json", "TabPFN v3", "trained"),
    ("TabICLv2", "rh_tabicl_dh_higgs.json", "ap_acc_dh_tabicl.json", "TabICLv2", "trained"),
    ("TabFM", "rh_tabfm_dh_higgs.json", "ap_acc_dh_tabfm.json", "TabFM", "trained"),
    ("logistic regression", "dh_logreg_higgs.json", "ap_acc_dh_logreg.json", "logreg (refit)", "classical"),
    ("XGBoost", "ap_xgb_dh_higgs.json", "ap_acc_dh_xgb.json", "XGBoost", "classical"),
]


def plot_style(key, arm):
    style = series_kw(key, arm)
    if key == "XGBoost":
        style.update(color="#303030", marker="D", markersize=3.2,
                     markerfacecolor="#303030", markeredgecolor="white")
    return style


def spread(path):
    rows = json.load(open(os.path.join(EXP, path)))
    cells = sorted((r["n"], r["sd_mean"], r.get("ratio", float("inf"))) for r in rows if X_LO <= r["n"] <= X_HI)
    conf = [n for n, _, ratio in cells if ratio < 3.0]
    if conf:
        print(f"[note] {path}: confounded cells {conf} drawn hollow")
    return np.array([c[0] for c in cells], float), np.array([c[1] for c in cells]), conf


def accuracy(path):
    from scipy.stats import t

    rows = json.load(open(os.path.join(EXP, path)))
    out = []
    for r in sorted(rows, key=lambda r: r["n"]):
        if not (X_LO <= r["n"] <= X_HI):
            continue
        N = int(r["n_query"])
        values = np.array([s["acc"] for s in r["per_support"]])
        acc = float(values.mean())
        half = t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
        lo, hi = acc - half, acc + half
        out.append((r["n"], acc, lo, hi, len(r["per_support"]), N))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=OUT)
    ap.add_argument("--stem", default="fig_spread_acc")
    ap.add_argument("--height", type=float, default=2.25, help="print height in inches")
    a = ap.parse_args()
    plt.style.use(STYLE_FILE)
    fig, (axl, axr) = plt.subplots(1, 2, figsize=(5.5, a.height))
    hpt = a.height * 72.0
    # margins in points: the two-line y labels (about 19 pt) plus the tick labels on the left of each panel; the tick
    # labels, the shared x label and the legend strip stacked under the panels without touching (fig_check.check_text)
    fig.subplots_adjust(left=46.0 / 396.0, right=0.985, top=1.0 - 13.0 / hpt, bottom=54.0 / hpt, wspace=0.34)
    xt = [1024, 4096, 16384, 32768]
    rows = []
    levels1024 = []
    for label, sp, acp, key, arm in SERIES:
        ns, sd, conf = spread(sp)
        kw = plot_style(key, arm)
        valid_sd = np.array([s if n not in conf else np.nan for n, s in zip(ns, sd)])
        axl.plot(ns, valid_sd, zorder=4 if arm == "trained" else 3, **kw)
        if conf:
            cn = np.array([n for n in ns if n in conf], float)
            cs = np.array([s for n, s in zip(ns, sd) if n in conf])
            axl.plot(cn, cs, linestyle="none", marker=kw["marker"], markerfacecolor="white",
                     markeredgecolor=kw["color"], zorder=5)
        if arm == "trained":
            levels1024.append(sd[0])
        accs = accuracy(acp)
        an = np.array([x[0] for x in accs], float); am = np.array([x[1] for x in accs])
        alo = np.array([x[2] for x in accs]); ahi = np.array([x[3] for x in accs])
        axr.fill_between(an, alo, ahi, color=kw["color"], alpha=0.18, linewidth=0, zorder=2)
        axr.plot(an, am, zorder=4 if arm == "trained" else 3, **kw)
        rows.append(f"{label:20s} spread 1024 {sd[0]:.4f} 16384 {sd[list(ns).index(16384)]:.4f} 32768 {sd[-1]:.4f}"
                    + (f" (conf. {conf})" if conf else "")
                    + f"; acc " + " ".join(f"{n}:{m:.3f}[{lo:.3f},{hi:.3f}]" for n, m, lo, hi, R, N in accs)
                    + f"; R {accs[0][4]} supports, N {accs[0][5]} queries")
    guide0 = float(np.exp(np.mean(np.log(levels1024))))
    xg = np.array([X_LO, X_HI], float)
    axl.plot(xg, guide0 * (xg / X_LO) ** -0.5, zorder=3.5, **series_kw(None, "rate"))
    # the guide's label sits above the guide past 11,000 rows, clear of the logistic-regression line below it and of the
    # checkpoints above (the earlier placement, on the refit's line, read as a collision at print size)
    axl.text(11000, guide0 * (11000 / X_LO) ** -0.5 * 1.15, "$n^{-1/2}$", fontsize=7, color=GUIDE, ha="left", va="bottom")
    axl.set_xscale("log"); axl.set_yscale("log")
    axl.set_xlim(X_LO / 1.12, X_HI * 1.12); axl.set_ylim(0.01, 0.18)
    log_ticks(axl, "x", xt)
    axl.set_yticks([0.01, 0.02, 0.05, 0.1]); axl.set_yticklabels(["0.01", "0.02", "0.05", "0.1"])
    axl.set_ylabel("spread of $p(y{=}1\\mid x)$\nacross supports", labelpad=2, linespacing=1.1)
    axl.set_title("support-draw spread, higgs, disjoint draws", pad=3)
    style_axes(axl)
    axr.set_xscale("log")
    axr.set_xlim(X_LO / 1.12, X_HI * 1.12); axr.set_ylim(0.58, 0.77)
    log_ticks(axr, "x", xt)
    axr.set_yticks([0.60, 0.65, 0.70, 0.75]); axr.set_yticklabels(["0.60", "0.65", "0.70", "0.75"])
    axr.set_ylabel("accuracy on\n2000 held-out queries", labelpad=2, linespacing=1.1)
    axr.set_title("accuracy, same draws", pad=3)
    style_axes(axr)
    fig.supxlabel("context size $n$ (rows in the support)", y=33.5 / hpt, va="center", fontsize=8)
    handles = [(Line2D([], [], **plot_style(key, arm)), label) for label, _, _, key, arm in SERIES]
    handles.append((Line2D([], [], **series_kw(None, "rate")), "$n^{-1/2}$ guide"))
    for row, y in [(handles[:4], 20.0), (handles[4:], 8.0)]:
        fig.legend([h for h, _ in row], [l for _, l in row], loc="center", bbox_to_anchor=(0.5, y / hpt),
                   bbox_transform=fig.transFigure, ncol=len(row), frameon=False, fontsize=7, handlelength=1.8,
                   handletextpad=0.5, columnspacing=1.1, borderaxespad=0)
    os.makedirs(a.outdir, exist_ok=True)
    pdf = os.path.join(a.outdir, a.stem + ".pdf"); png = os.path.join(a.outdir, a.stem + ".png")
    check_text(fig, a.stem)  # every label whole and apart, or the script fails
    fig.savefig(pdf); fig.savefig(png); plt.close(fig)
    print(f"[guide] n^-1/2 through the checkpoints' geometric-mean 1024-row level {guide0:.4f}")
    for r in rows:
        print("  " + r)
    print("wrote", pdf, "and", png)


if __name__ == "__main__":
    main()
