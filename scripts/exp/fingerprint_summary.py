"""Summaries of the stored single-estimator fingerprint intervention."""

from __future__ import annotations

import numpy as np
from scipy.stats import t

SIZES = (64, 128, 256, 512)
SEEDS = tuple(range(6))


def mean_se(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Need at least two finite observations")
    return float(values.mean()), float(values.std(ddof=1) / np.sqrt(len(values)))


def cell_map(rows):
    cells = {}
    for row in rows:
        if row["n"] not in SIZES:
            continue
        key = row["n"], row["seed"]
        if key in cells:
            raise ValueError(f"Duplicate paired cell {key}")
        cells[key] = row
    if set(cells) != {(n, s) for n in SIZES for s in SEEDS}:
        raise ValueError("Incomplete paired grid: expected four sizes and six seeds")
    return cells


def influence_exponents(rows, statistic):
    cells = cell_map(rows)
    if any(r["n_estimators"] != 1 for r in cells.values()):
        raise ValueError("Fingerprint summary requires one estimator")
    alphas = []
    for seed in SEEDS:
        values = np.array([cells[n, seed][statistic] for n in SIZES])
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError("Influence must be positive and finite")
        alphas.append(-float(np.polyfit(np.log(SIZES), np.log(values), 1)[0]))
    return np.array(alphas)


def paired_accuracy(shipped, off):
    a, b = cell_map(shipped), cell_map(off)
    if any(r["n_query"] != 200 for r in [*a.values(), *b.values()]):
        raise ValueError("Expected the 200 fixed-query accuracy protocol")
    keys = sorted(a)
    va, vb = [np.array([data[k]["acc"] for k in keys]) for data in (a, b)]
    if np.any((va < 0) | (va > 1) | (vb < 0) | (vb > 1)):
        raise ValueError("Accuracy outside [0,1]")
    delta, se = mean_se(vb - va)
    half = float(t.ppf(0.975, len(keys) - 1) * se)
    return dict(cells=len(keys), queries=200, delta=delta, SE=se,
                ci_low=delta - half, ci_high=delta + half,
                shipped_at_512=float(np.mean([a[512, s]["acc"] for s in SEEDS])),
                fingerprint_off_at_512=float(np.mean([b[512, s]["acc"] for s in SEEDS])))


def pooled_accuracy(datasets):
    if len(datasets) != 14 or len({r["dataset"] for r in datasets}) != 14:
        raise ValueError("Expected fourteen distinct datasets")
    mean, se = mean_se([r["delta"] for r in datasets])
    half = float(t.ppf(0.975, len(datasets) - 1) * se)
    return dict(delta=mean, SE=se, ci95=[mean - half, mean + half],
                datasets=len(datasets), cells=sum(r["cells"] for r in datasets),
                unit="accuracy fraction", uncertainty="t interval over dataset mean paired differences, df=13",
                configuration="TabPFN v2.5, one estimator; vendor-default ensemble not tested fingerprint-off",
                interpretation="No measured accuracy loss; no equivalence test")
