#!/usr/bin/env python
r"""Generate vector figures and PNG previews from stored experiment artifacts.

Use reproduce.py figures to generate the four figures in the current paper.
This module also retains earlier diagnostic plots. The style is defined in
paper.mplstyle; FAMILY fixes model colors and markers across figures.
Randomized copies use dashed lines and hollow markers. Reference-rate
guides do not assert asymptotic behavior of the measured checkpoints.

    python scripts/exp/make_figures.py --outdir DIR"""

import argparse
import json
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")  # savefig(*.pdf) still goes through the PDF backend
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fig_check import check_text  # noqa: E402

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RUNS = os.path.join(ROOT, "runs")
DEFAULT_OUT = os.path.join(ROOT, "writeup", "paper", "figures")

RUN_FILES = {
    ("higgs", "trained"): "2026-08-01T1657_k3b-tabicl",
    ("higgs", "shuffled"): "2026-08-01T1701_k3b-tabicl-shuf",
    ("magic", "trained"): "2026-08-01T1810_repl-magic-tabicl",
    ("magic", "shuffled"): "2026-08-01T1816_repl-magic-tabicl-shuf",
    ("spambase", "trained"): "2026-08-01T1823_repl-spambase-tabicl",
    ("spambase", "shuffled"): "2026-08-01T1831_repl-spambase-tabicl-shuf",
    ("adult", "trained"): "2026-08-01T1006_influence-adult",
    ("bank", "trained"): "2026-08-01T1025_influence-bank",
    ("credit_g", "trained"): "2026-08-01T1031_influence-credit-g",
}
NOISEFLOOR_RUN = "2026-08-01T1911_mitra-noisefloor-diag"

# F6: support-draw spread arms (variance instrument). Each entry maps a
# (panel, series) key to its production run directory; metrics.json is a list
# of per-n cells carrying sd_mean, sd_per_query, floor_mean, ratio. Cells
# failing the registered V >= 3F confounding rule (ratio < 3) are drawn but
# flagged in the console table; the registered fits exclude them.
SPREAD_RUNS = {
    ("higgs", "TabPFN v2.5", "trained"): "2026-08-04T1016_k10c-v25-higgs",
    ("higgs", "TabPFN v3", "trained"): "2026-08-04T1018_k10c-v3-higgs",
    ("higgs", "TabPFN v1", "trained"): "2026-08-09T1031_ask1-v1-var-higgs",
    ("higgs", "Mitra", "trained"): "2026-08-03T1444_k10-mitra",
    ("higgs", "Mitra", "shuffled"): "2026-08-03T1456_k10-mitra-shuf",
    ("higgs", "TabICLv2", "trained"): "2026-08-03T1353_k10-tabicl",
    ("higgs", "TabICLv2 (trunk)", "shuffled"): "2026-08-03T1354_k10-tabicl-shuf",
    ("higgs", "TabICLv2 (full)", "shuffled"): "2026-08-05T0621_g8-full-higgs",
    ("magic", "TabPFN v2.5", "trained"): "2026-08-04T1017_k10c-v25-magic",
    ("magic", "TabPFN v1", "trained"): "2026-08-09T1031_ask1-v1-var-magic",
    ("magic", "Mitra", "trained"): "2026-08-10T0320_ask3-mitra-magic-var",
    # The fourth family's spread arms (2026-08-18)
    ("higgs", "TabFM", "trained"): "2026-08-18T0133_tfs-tabfm-higgs",
    ("magic", "TabFM", "trained"): "2026-08-18T0136_tfs-tabfm-magic",
    # arm A (2026-08-18): TabICLv2's magic spread arm
    ("magic", "TabICLv2", "trained"): "2026-08-18T0545_c7-tabicl-magic-var",
    # arm CA (2026-08-22): the refit parametric reference on the same draws
    ("higgs", "logreg (refit)", "classical"): "2026-08-22T0514_ca-logreg-higgs",
    ("magic", "logreg (refit)", "classical"): "2026-08-22T0524_ca-logreg-magic",
    # arm DH (2026-08-22): disjoint supports from the full HIGGS pool; the
    # higgs panel of Figure 1 draws these four arms over 64-16384 in place of
    # the stored shipped-window arms of the same models (branch F mapping,
    # preregister_c9_disjoint_higgs_2026-08-22.md section 5)
    ("higgs", "TabPFN v2.5", "disjoint"): "2026-08-22T1837_dh-v25-higgs",
    ("higgs", "TabICLv2", "disjoint"): "2026-08-22T1655_dh-tabicl-higgs",
    ("higgs", "Mitra", "disjoint"): "2026-08-22T2129_dh-mitra-higgs",
    ("higgs", "logreg (refit)", "disjoint"): "2026-08-22T1648_dh-logreg-higgs",
}
DISJOINT_MODELS = {"TabPFN v2.5", "TabICLv2", "Mitra", "logreg (refit)"}
DH_X_MAX = 16384

# Quarantined-run signal levels for F3: Q_mean of the stochastic Mitra stack
# (AutoGluon 1.5.0 defaults, higgs, k = 32), the measurement Section 4.5 and
# Appendix G quarantine. Derived, not fixed, from the two quarantined artifacts
# supplement S9 names (scripts/exp/k3b_quarantine/ and
# scripts/exp/k3_v1_abandoned/; both ship in the code bundle):
#   n = 64:  mean Q_mean over the six seeds of the k3b Mitra run
#            (k3b_quarantine/k3b_mitra.json; the run stopped inside its first
#            n = 256 cell, so it has no n = 256 value)         -> 0.0819
#   n = 256: mean Q_mean over the two completed n = 256 cells of the abandoned
#            v1 run (k3_v1_abandoned/k3_mitra_higgs.json, seeds 0 and 1:
#            0.1502 and 0.1142; seed 2 unfinished)             -> 0.1322
# The same two seeds carry the quarantined +0.58 slope the paper prints. The
# recorded values below are the fallback when the artifacts are absent (a note
# is printed); with them present they are recomputed.
QUARANTINE_FILES = {
    64: (os.path.join(ROOT, "scripts", "exp", "k3b_quarantine", "k3b_mitra.json"), None),
    256: (os.path.join(ROOT, "scripts", "exp", "k3_v1_abandoned", "k3_mitra_higgs.json"), (0, 1)),
}
QUARANTINE_SIGNAL_RECORDED = {64: 0.0819, 256: 0.1322}


def load_quarantine_signal():
    """Mean quarantined Q_mean per n from the artifacts named in S9 (see above)."""
    out = {}
    for n, (path, seeds) in QUARANTINE_FILES.items():
        try:
            with open(path) as f:
                cells = json.load(f)
        except (OSError, ValueError):
            print(f"[note] quarantine artifact missing or unreadable ({path}); "
                  f"using the recorded value {QUARANTINE_SIGNAL_RECORDED[n]:.4f} for n={n}")
            out[n] = QUARANTINE_SIGNAL_RECORDED[n]
            continue
        vals = [c["Q_mean"] for c in cells
                if c.get("n") == n and (seeds is None or c.get("seed") in seeds)]
        if not vals:
            print(f"[note] no n={n} cells in {path}; using the recorded value")
            out[n] = QUARANTINE_SIGNAL_RECORDED[n]
            continue
        out[n] = sum(vals) / len(vals)
        print(f"[quarantine] n={n}: Q_mean mean over {len(vals)} cell(s) = {out[n]:.4f}"
              f" ({os.path.relpath(path, ROOT)}; cells {[round(v, 4) for v in vals]})")
    return out


QUARANTINE_SIGNAL = load_quarantine_signal()

# --------------------------------------------------------------------------
# Stored constants for F4 and F5 (final; nothing recomputed here)
# --------------------------------------------------------------------------
# F4: diminishing-sensitivity exponent alpha, mean +- SE. Fits are frozen
# from runs/ tags k7-higgs-* (foundation-model grids), k8-higgs-tabpfn25
# (TabPFN v2.5), and k7-refit-reference (classical refit baselines).
ALPHA_THRESHOLD = 0.5  # Nagler Thm 5.2 sufficient-condition boundary (variance)
ALPHA_ROWS = [
    # (model, alpha, se, family), ordered by alpha descending (top row first)
    ("logistic regression (refit)", 1.335, 0.010, "classical"),
    ("TabICLv2", 0.952, 0.052, "fm"),
    ("TabFM", 0.610, 0.084, "fm"),
    ("TabPFN v2.5", 0.381, 0.112, "fm"),
    ("Mitra", 0.292, 0.140, "fm"),
    ("XGBoost (refit)", 0.193, 0.030, "classical"),
    ("MLP (refit)", 0.130, 0.030, "classical"),
]

# F5: label-flip response, median |margin change|, trained vs randomized
# arms at n in {64, 256, 512}. Values from runs/*control-validity-*/metrics.json
# (all four models have all three n cells).
LABELFLIP_NS = [64, 256, 512]
LABELFLIP = [
    # (model, {n: trained}, {n: randomized})
    ("TabICLv2", {64: 1.066, 256: 1.455, 512: 1.359},
     {64: 0.274, 256: 0.119, 512: 0.100}),
    ("TabFM", {64: 0.649, 256: 1.100, 512: 1.432},
     {64: 0.045, 256: 0.033, 512: 0.052}),
    ("Mitra", {64: 0.772, 256: 0.826, 512: 1.184},
     {64: 0.021, 256: 0.036, 512: 0.056}),
    ("TabPFN v2.5", {64: 0.694, 256: 0.863, 512: 1.396},
     {64: 0.009, 256: 0.005, 512: 0.011}),
]

# --------------------------------------------------------------------------
# House style: scripts/exp/paper.mplstyle (type, spines, grid, fonts) plus
# the family palette below. Okabe-Ito (Okabe and Ito 2008), fixed per model
# across every figure; the marker is the secondary, per-model encoding.
# --------------------------------------------------------------------------
STYLE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "paper.mplstyle")

OI_BLACK = "#000000"
OI_ORANGE = "#E69F00"
OI_SKYBLUE = "#56B4E9"
OI_GREEN = "#009E73"
OI_YELLOW = "#F0E442"
OI_BLUE = "#0072B2"
OI_VERMILLION = "#D55E00"
OI_PURPLE = "#CC79A7"
BLUE_MID = "#3692CD"  # CIELAB midpoint of OI_BLUE (L* 46) and OI_SKYBLUE (L* 70): L* 58

INK = "#000000"       # text
INK2 = "#404040"      # direct labels and in-panel annotations
MUTED = "#808080"     # classical refits (grey), neutral series
LIGHT = "#B0B0B0"     # context series (hollow, dashed)
GUIDE = "#404040"     # the n^{-1/2} guide: thin dashed dark grey
GRID = "#E1E0E0"      # hairline grid (also in the style file)
BASELINE = "#8A8A8A"  # spines, tick marks, dumbbell stems

# Model family -> (colour, marker). Colour follows the family: the three
# TabPFN checkpoints are three blues by lightness (v2.5 darkest, v1 lightest).
FAMILY = {
    "TabPFN v2.5": (OI_BLUE, "o"),
    "TabPFN v3": (BLUE_MID, "^"),
    "TabPFN v1": (OI_SKYBLUE, "D"),
    "TabICLv2": (OI_GREEN, "P"),
    "Mitra": (OI_ORANGE, "s"),
    "TabFM": (OI_PURPLE, "v"),
    "refit": (MUTED, "."),
}
# Backwards-compatible names for the importers (make_n6_figure.py).
BLUE, ORANGE, GREEN, MAGENTA = OI_BLUE, OI_ORANGE, OI_GREEN, OI_PURPLE
AQUA, YELLOW = OI_GREEN, OI_VERMILLION

# Fixed dataset -> (colour, marker) assignment for the per-dataset figure
# (F1), the same palette; colour follows the entity, never cycled.
DATASET_STYLE = {
    "higgs": (OI_BLUE, "o"),
    "magic": (OI_ORANGE, "s"),
    "spambase": (OI_GREEN, "^"),   # flagged dataset: drawn hollow
    "adult": (OI_VERMILLION, "D"),
    "bank": (OI_PURPLE, "v"),
    "credit_g": (OI_SKYBLUE, "P"),
}
F1_ORDER = ["higgs", "magic", "spambase", "adult", "bank", "credit_g"]
FLAGGED = {"spambase"}

ANOMALIES = []


def note(msg):
    ANOMALIES.append(msg)


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------
def load_cells(run_name):
    path = os.path.join(RUNS, run_name, "metrics.json")
    with open(path) as f:
        cells = json.load(f)
    if not isinstance(cells, list):
        raise ValueError(f"{path}: expected a list of cells")
    check_cells(run_name, cells)
    return cells


def check_cells(run_name, cells):
    """Integrity scan. Nothing is dropped; oddities are reported."""
    seen = {}
    for c in cells:
        key = (c["n"], c["seed"])
        seen[key] = seen.get(key, 0) + 1
        for metric in ("Q_mean", "Q_max", "CV2", "n_eff"):
            v = c.get(metric)
            if not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
                note(f"{run_name}: non-finite or nonpositive {metric}={v!r} at (n={c['n']}, seed={c['seed']})")
        if c["n_eff"] > c["n"]:
            note(f"{run_name}: n_eff={c['n_eff']:.1f} exceeds n={c['n']} at seed={c['seed']}")
    dupes = [k for k, v in seen.items() if v > 1]
    if dupes:
        note(f"{run_name}: duplicate (n, seed) cells {dupes}")
    ns = sorted({n for n, _ in seen})
    seeds = sorted({s for _, s in seen})
    missing = [(n, s) for n in ns for s in seeds if (n, s) not in seen]
    if missing:
        note(f"{run_name}: missing (n, seed) cells {missing}")
    k_by_n = {}
    for c in cells:
        k_by_n.setdefault(c["n"], set()).add(c["k"])
    ks = sorted(set().union(*k_by_n.values()))
    if len(ks) > 1:
        note(f"{run_name}: mixed k within run, k(n) = "
             + ", ".join(f"{n}:{sorted(k_by_n[n])}" for n in sorted(k_by_n))
             + " (k capped at n; all cells kept)")


def aggregate(cells, metric):
    """Per-n mean and standard error over seeds. Uses every cell."""
    by_n = {}
    for c in cells:
        by_n.setdefault(c["n"], []).append(float(c[metric]))
    ns = np.array(sorted(by_n))
    mean = np.array([np.mean(by_n[n]) for n in ns])
    se = np.array([np.std(by_n[n], ddof=1) / math.sqrt(len(by_n[n]))
                   if len(by_n[n]) > 1 else 0.0 for n in ns])
    counts = [len(by_n[n]) for n in ns]
    return ns, mean, se, counts


def load_noisefloor():
    path = os.path.join(RUNS, NOISEFLOOR_RUN, "metrics.json")
    with open(path) as f:
        raw = json.load(f)
    recs = raw if isinstance(raw, list) else [raw]
    if len(recs) > 1:
        note(f"{NOISEFLOOR_RUN}: {len(recs)} records, using all")
    cells = {}
    for rec in recs:
        for c in rec["cells"]:
            if c["n"] in cells:
                note(f"{NOISEFLOOR_RUN}: duplicate diagnostic cell n={c['n']}")
            cells[c["n"]] = c
    if sorted(cells) != [64, 256]:
        note(f"{NOISEFLOOR_RUN}: expected n in {{64, 256}}, found {sorted(cells)}")
    if len(recs) == 1 and len({rec.get('seed') for rec in recs}) == 1:
        note(f"{NOISEFLOOR_RUN}: single seed (seed={recs[0].get('seed')}), no spread available")
    for n, c in cells.items():
        if c["D2_bf16"]["pair_max"] >= 0.99 * c["median_abs_margin"]:
            note(f"{NOISEFLOOR_RUN}: bf16 pair_max {c['D2_bf16']['pair_max']:.3f} reaches the "
                 f"median |margin| {c['median_abs_margin']:.3f} at n={n}")
    return cells


def load_spread(run_name):
    """Per-n spread cells: n, sd_mean, confounding ratio (inf if the run
    predates per-cell floors; those runs' floors were gated in-protocol).
    No per-query SEs here: the figure draws lines only, and the slope
    intervals are printed in the text from the registered fits."""
    path = os.path.join(RUNS, run_name, "metrics.json")
    with open(path) as f:
        cells = json.load(f)
    if not isinstance(cells, list):
        raise ValueError(f"{path}: expected a list of cells")
    out = []
    for c in sorted(cells, key=lambda c: c["n"]):
        ratio = float(c.get("ratio", float("inf")))
        if ratio < 3.0:
            note(f"{run_name}: n={c['n']} confounded (spread/floor ratio "
                 f"{ratio:.2f} < 3); plotted but excluded from registered fits")
        out.append((int(c["n"]), float(c["sd_mean"]), 0.0, ratio))
    return out


# --------------------------------------------------------------------------
# Styling helpers
# --------------------------------------------------------------------------
def set_rc():
    """The house style: everything type-, spine-, grid- and font-related is
    in scripts/exp/paper.mplstyle, so every figure (and make_n6_figure.py)
    shares one file."""
    plt.style.use(STYLE_FILE)


def style_axes(ax):
    """Per-axes part of the house style: major grid only, no minor ticks
    (log axes re-add them unless told), data above the grid."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, which="major", color=GRID, linewidth=0.5, zorder=0)
    ax.grid(False, which="minor")
    ax.minorticks_off()
    ax.set_axisbelow(True)


def series_kw(model, arm):
    """Line2D keyword arguments under the house rules. trained: solid line,
    filled family-colour marker with a hairline white ring (stacked markers
    stay separable); shuffled (weight-randomized copy): dashed line, hollow
    marker of the same colour; classical: grey; rate: the thin dashed dark
    grey n^{-1/2} guide."""
    if arm == "rate":
        return dict(color=GUIDE, linestyle=(0, (3.0, 1.8)), linewidth=0.6)
    if arm == "classical":
        color, marker = FAMILY["refit"]
        return dict(color=color, marker=marker, linestyle="-", linewidth=0.9,
                    markersize=3.4, markerfacecolor=color, markeredgecolor=color,
                    markeredgewidth=0.3)
    color, marker = SPREAD_MODEL_STYLE.get(model, FAMILY.get(model, (MUTED, "o")))
    if arm == "shuffled":
        return dict(color=color, marker=marker, linestyle=(0, (2.4, 1.3)),
                    linewidth=0.9, markersize=3, markerfacecolor="white",
                    markeredgecolor=color, markeredgewidth=0.7)
    return dict(color=color, marker=marker, linestyle="-", linewidth=0.9,
                markersize=3, markerfacecolor=color, markeredgecolor="white",
                markeredgewidth=0.4)


def _spread_labels(entries, y_min, y_max, min_gap_frac=1.30):
    """Greedy vertical separation of right-edge direct labels in log space.
    entries: list of (y_end, text, color); returns label y positions in the
    same order, each at least a factor min_gap_frac from its neighbor.
    (Used by make_n6_figure.py.)"""
    order = sorted(range(len(entries)), key=lambda i: entries[i][0])
    ys = [entries[i][0] for i in order]
    lo = y_min * min_gap_frac ** 0.4
    for j in range(len(ys)):  # push up from the bottom
        ys[j] = max(ys[j], lo if j == 0 else ys[j - 1] * min_gap_frac)
    hi = y_max / min_gap_frac ** 0.4
    for j in range(len(ys) - 1, -1, -1):  # then cap from the top
        ys[j] = min(ys[j], hi if j == len(ys) - 1 else ys[j + 1] / min_gap_frac)
    out = [None] * len(entries)
    for pos, i in enumerate(order):
        out[i] = ys[pos]
    return out


def boxed_text(ax, x, y, text, color=INK2, **kw):
    """In-panel annotation: 7 pt on a white box so it reads over the grid."""
    return ax.text(x, y, text, fontsize=7, color=color, zorder=6,
                   bbox=dict(boxstyle="square,pad=0.12", facecolor="white",
                             edgecolor="none"), **kw)


def log_ticks(ax, axis, ticks):
    fmt = lambda v: f"{v:g}"
    if axis == "x":
        ax.set_xticks(ticks)
        ax.set_xticklabels([fmt(t) for t in ticks])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    else:
        ax.set_yticks(ticks)
        ax.set_yticklabels([fmt(t) for t in ticks])
        ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())


def line_label(ax, p, q, x_at, y_at, text, above=True):
    """Place text rotated along the display-space direction of segment p -> q.
    Call only after tight_layout so the geometry is final."""
    (x0, y0), (x1, y1) = ax.transData.transform([p, q])
    angle = math.degrees(math.atan2(y1 - y0, x1 - x0))
    ax.text(x_at, y_at, text, rotation=angle, rotation_mode="anchor",
            ha="center", va="bottom" if above else "top",
            color=INK2, fontsize=7, zorder=2)


def errorbar_series(ax, ns, mean, se, color, marker, label, hollow=False,
                    linestyle="-", lw=0.9):
    mfc = "white" if hollow else color
    mec = color if hollow else "white"
    mew = 0.7 if hollow else 0.4
    ax.errorbar(ns, mean, yerr=se, color=color, marker=marker, label=label,
                linestyle=linestyle, linewidth=lw, markersize=3,
                markerfacecolor=mfc, markeredgecolor=mec, markeredgewidth=mew,
                elinewidth=0.6, capsize=1.5, capthick=0.6, zorder=3)


# --------------------------------------------------------------------------
# F1: Q_mean decay, six datasets
# --------------------------------------------------------------------------
def make_f1(data, outdir):
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    ax.set_xscale("log")
    ax.set_yscale("log")

    for ds in F1_ORDER:
        ns, mean, se, _ = data[ds]
        color, marker = DATASET_STYLE[ds]
        label = ds + " (flagged)" if ds in FLAGGED else ds
        errorbar_series(ax, ns, mean, se, color, marker, label,
                        hollow=ds in FLAGGED)

    # Dashed slope -1 reference, placed below the data bundle.
    c_ref = 0.09 * 64
    x_ref = np.array([52.0, 2500.0])
    ax.plot(x_ref, c_ref / x_ref, zorder=2, **series_kw(None, "rate"))

    ax.set_xlim(52, 2600)
    ax.set_ylim(0.002, 0.35)
    log_ticks(ax, "x", [64, 128, 256, 512, 1024, 2048])
    log_ticks(ax, "y", [0.003, 0.01, 0.03, 0.1, 0.3])
    ax.set_xlabel("context size $n$")
    ax.set_ylabel(r"$Q_{\mathrm{mean}}$")
    style_axes(ax)
    ax.legend(loc="upper right", handlelength=1.7, handletextpad=0.5,
              borderaxespad=0.2, labelspacing=0.30)

    fig.tight_layout(pad=0.3)
    x_lab = 300.0
    line_label(ax, (64, c_ref / 64), (2048, c_ref / 2048),
               x_lab, (c_ref / x_lab) * 0.80, "$1/n$ guide",
               above=False)
    save(fig, outdir, "fig_qmean_decay")


# --------------------------------------------------------------------------
# F2: n_eff vs n, trained vs shuffled trunk
# --------------------------------------------------------------------------
def make_f2(data, outdir):
    fig, ax = plt.subplots(figsize=(3.3, 2.6))
    ax.set_xscale("log")
    ax.set_yscale("log")

    for ds in ["higgs", "magic"]:
        color, marker = DATASET_STYLE[ds]
        for arm, ls, hollow in [("trained", "-", False),
                                ("shuffled", (0, (2.4, 1.3)), True)]:
            ns, mean, se, _ = data[(ds, arm)]
            label = f"{ds}, " + ("trained" if arm == "trained" else "shuffled trunk")
            errorbar_series(ax, ns, mean, se, color, marker, label,
                            hollow=hollow, linestyle=ls)

    # Dotted y = n reference: the ceiling n_eff cannot exceed.
    x_ref = np.array([56.0, 620.0])
    ax.plot(x_ref, x_ref, linestyle=(0, (1.0, 1.6)), linewidth=0.6,
            color=GUIDE, zorder=2)

    ax.set_xlim(56, 620)
    ax.set_ylim(26, 700)
    log_ticks(ax, "x", [64, 128, 256, 512])
    log_ticks(ax, "y", [32, 64, 128, 256, 512])
    ax.set_xlabel("context size $n$")
    ax.set_ylabel(r"$n_{\mathrm{eff}}$")
    style_axes(ax)
    ax.legend(loc="upper left", handlelength=1.9, handletextpad=0.5,
              borderaxespad=0.2, labelspacing=0.30)

    fig.tight_layout(pad=0.3)
    line_label(ax, (64, 64), (512, 512), 190, 190 * 1.10,
               r"$n_{\mathrm{eff}} = n$", above=True)
    save(fig, outdir, "fig_neff")


# --------------------------------------------------------------------------
# F3: Mitra noise floor vs reported signal
# --------------------------------------------------------------------------
def make_f3(cells, outdir):
    ns = [64, 256]
    # The signal is Mitra's (family orange); the two noise floors are not a
    # family and wear neutral inks; the median margin is context (light,
    # hollow, dashed).
    series = [
        # (name, tag, values at n=64/256, color, marker, linestyle, hollow)
        ("reported signal (stochastic stack)", "signal",
         [QUARANTINE_SIGNAL[n] for n in ns], FAMILY["Mitra"][0], "s", "-", False),
        ("refit call noise, bf16", "bf16",
         [cells[n]["D2_bf16"]["pair_mean"] for n in ns], OI_BLACK, "o", "-", False),
        ("refit call noise, fp32", "fp32",
         [cells[n]["D3_fp32"]["pair_mean"] for n in ns], MUTED, "^", "-", False),
        ("median |margin| (context)", "|margin|",
         [cells[n]["median_abs_margin"] for n in ns], LIGHT, "D",
         (0, (2.4, 1.3)), True),
    ]

    fig, ax = plt.subplots(figsize=(3.41, 2.11))  # = 0.62 \linewidth, the included width
    ax.set_yscale("log")
    x = np.array([0.0, 1.0])

    for xc in x:  # faint column guides grouping the two n conditions
        ax.axvline(xc, color=GRID, linewidth=0.5, zorder=0)

    for name, tag, vals, color, marker, ls, hollow in series:
        ax.plot(x, vals, color=color, marker=marker, linestyle=ls,
                linewidth=0.9, markersize=3.6,
                markerfacecolor="white" if hollow else color,
                markeredgecolor=color if hollow else "white",
                markeredgewidth=0.7 if hollow else 0.4,
                label=name, zorder=3)
        # Compact direct tag at the left end (identity is never color-alone;
        # full names live in the legend).
        ax.text(-0.07, vals[0], tag, ha="right", va="center",
                color=INK2, fontsize=7, zorder=4)

    # The point of the figure: at n=256 the refit noise reaches the signal.
    ax.annotate("refit noise reaches the\nreported signal at $n=256$",
                xy=(1.015, 0.121), xytext=(1.14, 0.215),
                fontsize=7, color=INK2, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=BASELINE, linewidth=0.6,
                                shrinkA=2, shrinkB=3))

    ax.set_xlim(-0.55, 1.80)
    ax.set_ylim(0.03, 0.80)
    ax.set_xticks(x)
    ax.set_xticklabels(["$n = 64$", "$n = 256$"])
    ax.tick_params(axis="x", length=0)
    log_ticks(ax, "y", [0.03, 0.05, 0.1, 0.2, 0.4, 0.8])
    ax.set_ylabel("magnitude (margin units)")
    style_axes(ax)
    ax.grid(False, axis="x")
    ax.legend(loc="center left", bbox_to_anchor=(0.005, 0.615),
              handlelength=1.9, handletextpad=0.5, labelspacing=0.25)

    fig.tight_layout(pad=0.3)
    save(fig, outdir, "fig_noisefloor")


# --------------------------------------------------------------------------
# F4: influence exponent per model (fig_alpha_main)
# --------------------------------------------------------------------------
def make_f4(outdir):
    fig, ax = plt.subplots(figsize=(5.0, 2.6))
    rows = list(reversed(ALPHA_ROWS))  # bottom-up so the top row is largest

    # Threshold first so every marker sits above it.
    ax.axvline(ALPHA_THRESHOLD, zorder=2, **series_kw(None, "rate"))

    for y, (name, a, se, fam) in enumerate(rows):
        if fam == "classical":
            # Classical refits: grey, hollow.
            ax.errorbar([a], [y], xerr=[se], color=MUTED, marker="s",
                        linestyle="none", markersize=3.4,
                        markerfacecolor="white", markeredgecolor=MUTED,
                        markeredgewidth=0.7, elinewidth=0.6, capsize=1.5,
                        capthick=0.6, zorder=3)
        else:
            # Foundation models in their family colour and marker.
            color, marker = FAMILY[name]
            ax.errorbar([a], [y], xerr=[se], color=color, marker=marker,
                        linestyle="none", markersize=4.0,
                        markerfacecolor=color, markeredgecolor="white",
                        markeredgewidth=0.4, elinewidth=0.8, capsize=1.8,
                        capthick=0.8, zorder=4)

    ax.set_xlim(0, 1.45)
    ax.set_ylim(-0.7, 7.05)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0, 1.25])
    ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1", "1.25"])
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([name for name, _, _, _ in rows])
    ax.tick_params(axis="y", length=0)
    for tick, (name, a, se, fam) in zip(ax.get_yticklabels(), rows):
        if fam == "fm" and a < ALPHA_THRESHOLD:
            tick.set_color(INK)
            tick.set_fontweight("bold")
        elif fam == "fm":
            tick.set_color(INK)
        else:
            tick.set_color(INK2)
    ax.set_xlabel(r"diminishing-sensitivity exponent $\alpha$")
    style_axes(ax)
    ax.grid(False, axis="y")

    boxed_text(ax, ALPHA_THRESHOLD + 0.035, 6.95,
               "$\\alpha = 1/2$: Nagler Thm 5.2\nsufficient condition (variance)",
               ha="left", va="top")

    handles = [
        Line2D([], [], marker="s", linestyle="none", color=MUTED,
               markerfacecolor="white", markeredgecolor=MUTED,
               markeredgewidth=0.7, markersize=3.4,
               label="classical (refit); colour = family"),
    ]
    ax.legend(handles=handles, loc="lower right", handlelength=1.0,
              handletextpad=0.5, borderaxespad=0.2, labelspacing=0.35)

    fig.tight_layout(pad=0.3)
    save(fig, outdir, "fig_alpha_main")


# --------------------------------------------------------------------------
# F5: label-flip response, trained vs randomized (fig_labelflip)
# --------------------------------------------------------------------------
def contiguous_runs(xs, ys):
    """Split (xs, ys) into runs of consecutive integer x positions, so a
    missing slot stays a visible gap instead of being bridged by a line."""
    segs = [([xs[0]], [ys[0]])]
    for x, y in zip(xs[1:], ys[1:]):
        if x == segs[-1][0][-1] + 1:
            segs[-1][0].append(x)
            segs[-1][1].append(y)
        else:
            segs.append(([x], [y]))
    return segs


def make_f5(outdir):
    fig, axes = plt.subplots(1, 4, figsize=(3.96, 1.86), sharey=True)  # = 0.72 \linewidth
    x_of = {n: i for i, n in enumerate(LABELFLIP_NS)}

    for ax, row in zip(axes, LABELFLIP):
        model = row[0]
        trained, randomized = row[1], row[2]
        # Dumbbell stems pairing the two arms at each shared n.
        for n in LABELFLIP_NS:
            if n in trained and n in randomized:
                ax.plot([x_of[n], x_of[n]], [randomized[n], trained[n]],
                        color=BASELINE, linewidth=0.6, zorder=1)
        # Trained solid filled, randomized copy dashed hollow, one family
        # colour per panel (house rule).
        for idx, arm in ((1, "trained"), (2, "shuffled")):
            vals = row[idx]
            xs = [x_of[n] for n in LABELFLIP_NS if n in vals]
            ys = [vals[n] for n in LABELFLIP_NS if n in vals]
            for seg_x, seg_y in contiguous_runs(xs, ys):
                ax.plot(seg_x, seg_y, zorder=3, **series_kw(model, arm))
        if any(n not in trained for n in LABELFLIP_NS):
            missing = [n for n in LABELFLIP_NS if n not in trained]
            for n in missing:
                ax.text(x_of[n], 0.045, "not run", ha="center", va="center",
                        color=MUTED, fontsize=7, zorder=2)
        ax.set_title(model, pad=3)
        ax.set_xlim(-0.45, 2.45)
        ax.set_xticks(list(x_of.values()))
        ax.set_xticklabels([str(n) for n in LABELFLIP_NS])
        ax.tick_params(axis="x", length=0)
        style_axes(ax)
        ax.grid(False, axis="x")

    axes[0].set_yscale("log")
    axes[0].set_ylim(0.0035, 2.2)  # floor below the 0.005 TabPFN datum
    log_ticks(axes[0], "y", [0.01, 0.03, 0.1, 0.3, 1])
    axes[0].set_ylabel("label-flip response\nmedian |margin change|")

    # Generic handles in ink: the colour in each panel is the family's.
    handles = [
        Line2D([], [], color=INK, marker="o", linestyle="-", linewidth=0.9,
               markersize=3, markerfacecolor=INK, markeredgecolor="white",
               markeredgewidth=0.4, label="trained"),
        Line2D([], [], color=INK, marker="o", linestyle=(0, (2.4, 1.3)),
               linewidth=0.9, markersize=3, markerfacecolor="white",
               markeredgecolor=INK, markeredgewidth=0.7,
               label="weight-randomized copy"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=2, fontsize=7,
               frameon=False, bbox_to_anchor=(0.5, 1.005), handlelength=2.2,
               columnspacing=1.4, handletextpad=0.5)
    # tight_layout reserves room for the supxlabel itself (mpl >= 3.6);
    # only the top band is reserved by hand, for the figure-level legend.
    fig.supxlabel("context size $n$", fontsize=8, color=INK, y=0.01)
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.89))
    save(fig, outdir, "fig_labelflip")


# --------------------------------------------------------------------------
# F6: support-draw spread, normalized, higgs and magic (fig_spread)
# --------------------------------------------------------------------------
# Model -> (family colour, marker); the two TabICLv2 copies differ by marker
# (x = trunk-scoped shuffle, plus = full-scope shuffle). Arm is carried by
# line style and fill (trained solid filled, copy dashed hollow), never by
# colour alone.
SPREAD_MODEL_STYLE = {
    "TabPFN v2.5": FAMILY["TabPFN v2.5"],
    "TabPFN v3": FAMILY["TabPFN v3"],
    "TabPFN v1": FAMILY["TabPFN v1"],
    "Mitra": FAMILY["Mitra"],
    "TabICLv2": FAMILY["TabICLv2"],
    "TabICLv2 (trunk)": (FAMILY["TabICLv2"][0], "X"),
    "TabICLv2 (full)": (FAMILY["TabICLv2"][0], "P"),
    "TabFM": FAMILY["TabFM"],
    "logreg (refit)": FAMILY["refit"],
}
# Trained checkpoints per relative panel (draw order: back to front) and the
# copies, which appear in the absolute panel only.
F6_TRAINED = {
    "higgs": ["Mitra", "TabPFN v1", "TabPFN v3", "TabPFN v2.5", "TabFM",
              "TabICLv2"],
    "magic": ["TabPFN v1", "Mitra", "TabPFN v2.5", "TabICLv2", "TabFM"],
}
F6_COPIES = [("TabICLv2 (trunk)", "shuffled"), ("TabICLv2 (full)", "shuffled"),
             ("Mitra", "shuffled")]
# Right panel (higgs, absolute): "anchors" (shipped) =
# v2.5 and logistic regression, the pair the caption's 16,384-row numbers
# refer to, beside TabICLv2 and Mitra with their three copies (seven series);
# "copies" = the three copies with their two trained parents only (five).
F6_RIGHT = {
    "copies": [("TabICLv2", "trained"), ("Mitra", "trained")] + F6_COPIES,
    "anchors": [("logreg (refit)", "classical"), ("TabPFN v2.5", "trained"),
                ("TabICLv2", "trained"), ("Mitra", "trained")] + F6_COPIES,
}
F6_LEGEND_MODELS = ["TabPFN v2.5", "TabPFN v3", "TabPFN v1", "TabICLv2",
                    "Mitra", "TabFM"]
# Canvas: 5.5 x 2.1 in, the printed size at \linewidth; the 1.8 in canvas is
# the fallback.
F6_WIDTH = 5.5
F6_HEIGHT = 2.1
F6_FALLBACK_HEIGHT = 1.8
F6_XTICKS_HIGGS = [64, 256, 1024, 4096, 16384]


def _f6_series(spread_data, panel, model, arm, x_max):
    # higgs: the four models with a disjoint arm are drawn on it over
    # 64-16384 (supports sharing no rows); every other arm, and the whole
    # magic panel, shows the stored shipped window to 1024.
    key = ((panel, model, "disjoint")
           if (panel == "higgs" and arm in ("trained", "classical")
               and model in DISJOINT_MODELS) else (panel, model, arm))
    cells = [c for c in spread_data[key] if c[0] <= x_max]
    ns = np.array([c[0] for c in cells], dtype=float)
    sd = np.array([c[1] for c in cells])
    return ns, sd


def make_f6(spread_data, outdir, height=F6_HEIGHT, right_panel="copies",
            stem="fig_spread"):
    """Three panels of equal width, a shared x label and a two-row legend
    strip under the panels. Left and middle: relative spread of the trained
    checkpoints and logistic regression against the n^{-1/2} guide. Right:
    higgs on the absolute scale, where the weight-randomized copies are the
    point (20-160x below the trained arms, tracking the guide)."""
    fig, axes = plt.subplots(1, 3, figsize=(F6_WIDTH, height))
    hpt = height * 72.0
    # Vertical budget from the bottom, in points: legend row 2, legend row
    # 1, the shared x label, then the tick labels under the axes.
    y_leg2, y_leg1, y_xlab = 5.0 / hpt, 15.0 / hpt, 27.0 / hpt
    bottom, top = 43.0 / hpt, 1.0 - 13.0 / hpt
    fig.subplots_adjust(left=0.078, right=0.975, top=top, bottom=bottom,
                        wspace=0.36)  # right: the 16384 tick label needs 0.14 in past the axes

    for ax, panel in zip(axes[:2], ["higgs", "magic"]):
        ax.set_xscale("log")
        ax.set_yscale("log")
        x_max = DH_X_MAX if panel == "higgs" else 1024
        x_ref = np.array([56.0, float(x_max)])
        ns, sd = _f6_series(spread_data, panel, "logreg (refit)", "classical", x_max)
        ax.plot(ns, sd / sd[0], zorder=3, **series_kw("logreg (refit)", "classical"))
        # The guide is drawn above the logistic-regression line, which runs
        # along it on higgs.
        ax.plot(x_ref, (x_ref / 64.0) ** -0.5, zorder=3.5, **series_kw(None, "rate"))
        for model in F6_TRAINED[panel]:
            ns, sd = _f6_series(spread_data, panel, model, "trained", x_max)
            ax.plot(ns, sd / sd[0], zorder=4, **series_kw(model, "trained"))
        ax.set_xlim(56, x_max * 1.08)
        if panel == "higgs":
            ax.set_ylim(0.05, 1.45)  # Mitra peaks at 1.3 (n = 256)
            log_ticks(ax, "x", F6_XTICKS_HIGGS)
            log_ticks(ax, "y", [0.05, 0.1, 0.2, 0.5, 1.0])
        else:
            ax.set_ylim(0.26, 1.12)
            log_ticks(ax, "x", [64, 128, 256, 512, 1024])
            log_ticks(ax, "y", [0.3, 0.5, 0.7, 1.0])
        ax.set_title(panel, pad=3)
        style_axes(ax)
    axes[0].set_ylabel("spread, relative to $n = 64$", labelpad=2)

    # Third panel: higgs arms, absolute level (no normalization).
    ax = axes[2]
    ax.set_xscale("log")
    ax.set_yscale("log")
    for model, arm in F6_RIGHT[right_panel]:
        ns, sd = _f6_series(spread_data, "higgs", model, arm, DH_X_MAX)
        ax.plot(ns, sd, zorder=4 if arm == "trained" else 3, **series_kw(model, arm))
    x_ref = np.array([56.0, float(DH_X_MAX)])
    ax.plot(x_ref, 0.022 * (x_ref / 64.0) ** -0.5, zorder=2, **series_kw(None, "rate"))
    # Annotations off the lines: the trained bundle starts below 0.35 at
    # n = 64, the copies end at n = 1024, the guide passes 0.0033 at 2800.
    boxed_text(ax, 118, 0.95, "trained", ha="left", va="top")  # right of the logistic-regression line's start at n = 64
    boxed_text(ax, DH_X_MAX * 1.02, 0.00022, "copies", ha="right", va="bottom")
    boxed_text(ax, 2800, 0.022 * (2800 / 64.0) ** -0.5 * 1.45, "$n^{-1/2}$",
               ha="left", va="bottom")
    ax.set_xlim(56, DH_X_MAX * 1.08)
    ax.set_ylim(0.0002, 1.0)
    log_ticks(ax, "x", F6_XTICKS_HIGGS)
    ax.set_yticks([0.001, 0.01, 0.1])
    ax.set_yticklabels(["0.001", "0.01", "0.1"])
    ax.set_title("higgs, absolute", pad=3)
    ax.set_ylabel("spread of $p(y{=}1\\mid x)$", labelpad=2)
    style_axes(ax)

    # Shared x label, then the legend strip: row 1 the six checkpoints, row 2
    # the refit anchor, the copies grouped by shuffle scope (trunk: TabICLv2
    # x and Mitra square; full: TabICLv2 plus) and the guide.
    fig.supxlabel("context size $n$", y=y_xlab, va="center", fontsize=8)
    row1 = [(Line2D([], [], **series_kw(m, "trained")), m) for m in F6_LEGEND_MODELS]
    row2 = [
        (Line2D([], [], **series_kw("logreg (refit)", "classical")), "logistic regression"),
        ((Line2D([], [], **series_kw("TabICLv2 (trunk)", "shuffled")),
          Line2D([], [], **series_kw("Mitra", "shuffled"))), "trunk-shuffled copies"),
        ((Line2D([], [], **series_kw("TabICLv2 (full)", "shuffled")),), "full-shuffled copy"),
        (Line2D([], [], **series_kw(None, "rate")), "$n^{-1/2}$ one-layer rate"),
    ]
    for row, y in ((row1, y_leg1), (row2, y_leg2)):
        fig.legend([h for h, _ in row], [l for _, l in row], loc="center",
                   bbox_to_anchor=(0.5, y), bbox_transform=fig.transFigure,
                   ncol=len(row), frameon=False, fontsize=7, handlelength=1.8,
                   handletextpad=0.5, columnspacing=1.3, borderaxespad=0,
                   handler_map={tuple: HandlerTuple(ndivide=None, pad=0.3)})
    save(fig, outdir, stem)


def f6_console(spread_data):
    """The numbers the Figure 1 caption quotes, from the plotted cells."""
    rows = []
    at64 = {}
    for model, arm in [("TabICLv2", "trained"), ("Mitra", "trained")] + F6_COPIES:
        ns, sd = _f6_series(spread_data, "higgs", model, arm, DH_X_MAX)
        at64[(model, arm)] = sd[0]
        rows.append(f"{model:18s} {arm:9s} sd(64)={sd[0]:.4f}  sd(max n={int(ns[-1])})={sd[-1]:.4f}")
    for parent, copy in (("Mitra", ("Mitra", "shuffled")),
                         ("TabICLv2", ("TabICLv2 (trunk)", "shuffled")),
                         ("TabICLv2", ("TabICLv2 (full)", "shuffled"))):
        rows.append(f"ratio at n=64, {parent} trained / {copy[0]} copy: "
                    f"{at64[(parent, 'trained')] / at64[copy]:.1f}x")
    for model, arm in (("TabPFN v2.5", "trained"), ("logreg (refit)", "classical")):
        ns, sd = _f6_series(spread_data, "higgs", model, arm, DH_X_MAX)
        rows.append(f"{model:18s} sd at n={int(ns[-1])}: {sd[-1]:.4f}")
    return rows


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------
GENERATED = []


def save(fig, outdir, stem):
    check_text(fig, stem, fail=False)  # the text-extent report per figure (fig_check.py): nothing cut off, nothing overlapping
    pdf = os.path.join(outdir, stem + ".pdf")
    png = os.path.join(outdir, stem + ".png")
    fig.savefig(pdf)
    fig.savefig(png)
    plt.close(fig)
    GENERATED.extend([pdf, png])


def print_table(title, rows):
    print(f"\n[table] {title}")
    for r in rows:
        print("  " + r)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--outdir", default=DEFAULT_OUT)
    ap.add_argument("--f6-height", type=float, default=F6_HEIGHT,
                    help="Figure 1 canvas height in inches (2.1 house; 1.8 fallback)")
    ap.add_argument("--f6-right", choices=sorted(F6_RIGHT), default="anchors",
                    help="Figure 1 right panel: anchors (seven series, shipped) or copies (five)")
    ap.add_argument("--f6-variants", action="store_true",
                    help="also write fig_spread_h180 (1.8 in) and fig_spread_copies (five series)")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)
    set_rc()

    # Load everything up front so anomaly notes cover all inputs.
    cells_by_arm = {key: load_cells(run) for key, run in RUN_FILES.items()}
    nf_cells = load_noisefloor()

    f1_data = {ds: aggregate(cells_by_arm[(ds, "trained")], "Q_mean")
               for ds in F1_ORDER}
    f2_data = {(ds, arm): aggregate(cells_by_arm[(ds, arm)], "n_eff")
               for ds in ["higgs", "magic"] for arm in ["trained", "shuffled"]}

    spread_data = {key: load_spread(run) for key, run in SPREAD_RUNS.items()}

    make_f1(f1_data, args.outdir)
    make_f2(f2_data, args.outdir)
    make_f3(nf_cells, args.outdir)
    make_f4(args.outdir)
    make_f5(args.outdir)
    make_f6(spread_data, args.outdir, height=args.f6_height,
            right_panel=args.f6_right)
    if args.f6_variants:
        make_f6(spread_data, args.outdir, height=F6_FALLBACK_HEIGHT,
                right_panel=args.f6_right, stem="fig_spread_h180")
        make_f6(spread_data, args.outdir, height=args.f6_height,
                right_panel="copies", stem="fig_spread_copies")

    # Verify outputs.
    print("[files]")
    ok = True
    for p in GENERATED:
        size = os.path.getsize(p) if os.path.exists(p) else 0
        print(f"  {p}  {size} bytes")
        if size == 0:
            ok = False
            print(f"  ERROR: {p} missing or empty")

    # Table view (relief channel for sub-3:1 series colors).
    rows = []
    for ds in F1_ORDER:
        ns, mean, se, counts = f1_data[ds]
        rows.append(f"{ds:9s} " + "  ".join(
            f"n={n}: {m:.4f}+-{s:.4f} ({c} seeds)"
            for n, m, s, c in zip(ns, mean, se, counts)))
    print_table("F1 Q_mean, mean +- SE over seeds", rows)
    rows = []
    for (ds, arm), (ns, mean, se, _) in f2_data.items():
        rows.append(f"{ds:6s} {arm:9s} " + "  ".join(
            f"n={n}: {m:.1f}" for n, m in zip(ns, mean)))
    print_table("F2 n_eff, mean over seeds", rows)
    rows = [f"n={n}: bf16 noise {nf_cells[n]['D2_bf16']['pair_mean']:.4f},"
            f" fp32 noise {nf_cells[n]['D3_fp32']['pair_mean']:.4f},"
            f" reported signal {QUARANTINE_SIGNAL[n]:.3f},"
            f" median |margin| {nf_cells[n]['median_abs_margin']:.3f}"
            for n in [64, 256]]
    print_table("F3 noise floor vs signal (higgs, seed 0)", rows)
    rows = [f"{name:27s} alpha={a:.3f}+-{se:.3f}  [{fam}]"
            for name, a, se, fam in ALPHA_ROWS]
    print_table("F4 alpha per model (hardcoded, final)", rows)
    rows = []
    for model, trained, randomized in LABELFLIP:
        fmt = lambda d: "/".join(f"{d[n]:.3f}" if n in d else "absent"
                                 for n in LABELFLIP_NS)
        rows.append(f"{model:12s} trained {fmt(trained)}  "
                    f"randomized {fmt(randomized)}")
    print_table("F5 median |margin change| at n=64/256/512 (hardcoded, final)",
                rows)

    rows = []
    for (panel, model, arm), cells in sorted(spread_data.items()):
        rows.append(f"{panel:6s} {model:18s} {arm:9s} " + "  ".join(
            f"n={n}: {sd:.4f}" + (" (confounded)" if ratio < 3 else "")
            for n, sd, _, ratio in cells))
    print_table("F6 support-draw spread sd_mean per n", rows)
    print_table("F6 caption numbers (absolute higgs panel)", f6_console(spread_data))

    if ANOMALIES:
        print("\n[anomalies] (nothing dropped; all cells plotted)")
        for a in ANOMALIES:
            print("  - " + a)
    else:
        print("\n[anomalies] none detected")

    print("\n[design]")
    print("F1: six fixed palette slots + distinct marker shapes (identity never "
          "color-alone), SE bars, muted dashed 1/n guide labeled along its slope; "
          "spambase flagged by hollow markers and '(flagged)' in the legend.")
    print("F2: color = dataset (blue higgs, orange magic), line style + fill = arm "
          "(solid filled trained, dashed hollow shuffled trunk), dotted muted y = n "
          "ceiling; trained sits below the shuffled-trunk architectural floor.")
    print("F3: slope chart on log y so the bf16/fp32 noise lines visibly close on "
          "the signal line at n = 256 (annotated); the signal in Mitra's family "
          "orange, the noise floors in neutral ink, median |margin| as light hollow "
          "dashed context; direct left-end labels + legend.")
    print("F4: dot plot, one row per model ordered by alpha, SE bars; foundation "
          "models in their family colour and marker, classical refits hollow grey; "
          "the dashed dark-grey guide marks the 1/2 boundary and is labeled in place.")
    print("F5: four small multiples on one shared log y, one family colour per "
          "panel, trained (solid, filled) vs weight-randomized copy (dashed, "
          "hollow) joined by hairline dumbbell stems; all four models carry all "
          "three n cells.")
    print("F6: 5.5 x %.1f in, three equal panels, shared x label, two-row legend "
          "strip; left and middle the trained checkpoints and logistic regression "
          "relative to n = 64 against the n^{-1/2} guide; right the absolute higgs "
          "scale, v2.5 and logistic regression beside TabICLv2 and Mitra with their "
          "copies (dashed hollow)." % args.f6_height)

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
