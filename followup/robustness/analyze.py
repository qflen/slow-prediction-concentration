#!/usr/bin/env python3
"""Post-hoc HIGGS spread checks from supplied probability matrices only.

Run from any working directory, without credentials or model calls:
  python analyze.py --bundle PATH/runref_bundle --source PATH/tabular_influence_audit
Output defaults to this script's directory. Requires only numpy.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np

SIZES = [1024, 2048, 4096, 8192, 16384]
ARMS = [
    ("TabPFN v2.5", "2026-08-22T1837_dh-v25-higgs", "2026-09-05T2317_ap-acc-dh-v25"),
    ("TabPFN v3", "2026-09-05T0809_rh-v3-dh-higgs", "2026-09-05T2315_ap-acc-dh-v3"),
    ("TabICLv2", "2026-09-05T0819_rh-tabicl-dh-higgs", "2026-09-05T2345_ap-acc-dh-tabicl"),
    ("TabFM", "2026-09-05T0832_rh-tabfm-dh-higgs", "2026-09-05T2357_ap-acc-dh-tabfm"),
    ("logistic regression", "2026-08-22T1648_dh-logreg-higgs", "2026-09-06T0023_ap-acc-dh-logreg"),
    ("exact-tree XGBoost", "2026-09-21T0127_xgb-exact-dh-higgs", "2026-09-21T0127_xgb-exact-dh-higgs"),
]
SOURCES = [
    "scripts/exp/_draws.py", "scripts/exp/k10b_tabpfn.py",
    "scripts/exp/variance_vs_n.py", "scripts/exp/disjoint_accuracy.py",
    "scripts/exp/xgb_exact_run.py", "scripts/exp/dh_score.py",
    "scripts/exp/spread_support_ci.py", "ticp/data/higgs_full.py",
    "registrations/preregister_c9_disjoint_higgs_2026-08-22.md",
    "registrations/preregister_ap2_disjoint_accuracy_2026-09-05.md",
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def coefficients(ns):
    x = np.log(np.asarray(ns, float))
    d = x - x.mean()
    return d / (d @ d)


def spread(m):
    return np.std(m, axis=0, ddof=1).mean()


def slope(mats, ns=SIZES):
    return float(np.log([spread(m) for m in mats]) @ coefficients(ns))


def validate_cells(rows, queries, require_floor):
    by_n = {r["n"]: r for r in rows}
    if len(by_n) != len(rows):
        raise ValueError("duplicate context size")
    out = []
    for n in SIZES:
        r = by_n[n]
        p = np.asarray(r["probs"], dtype=float)
        s = np.asarray(r["support_indices"], dtype=np.int64)
        if p.shape != (r["reps"], queries) or s.shape != (r["reps"], n):
            raise ValueError(f"shape mismatch at {n}")
        if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
            raise ValueError("invalid probabilities")
        if not r.get("disjoint") or len(np.unique(s)) != s.size:
            raise ValueError(f"non-disjoint support at {n}")
        if s.min() < 0 or s.max() >= r["pool_rows"]:
            raise ValueError("support outside pool")
        if r["support_seeds"] != list(range(10000, 10000 + len(p))):
            raise ValueError("unexpected support seeds")
        if "sd_mean" in r and not np.isclose(spread(p), r["sd_mean"], rtol=1e-9, atol=0):
            raise ValueError(f"SD summary mismatch at {n}")
        if require_floor and r["ratio"] < 3:
            raise ValueError(f"requested 50-query cell fails floor at {n}")
        out.append(r)
    return out


def support_counts(rng, counts, b, mode):
    """Keep the historical per-replicate RNG ordering when reproducing its rule."""
    paired = mode == "legacy_count_rule" and len(set(counts)) == 1
    out = [np.empty((b, r), dtype=float) for r in counts]
    for k in range(b):
        if paired:
            r = counts[0]
            w = np.bincount(rng.integers(r, size=r), minlength=r)
            for dest in out:
                dest[k] = w
        else:
            for r, dest in zip(counts, out):
                dest[k] = np.bincount(rng.integers(r, size=r), minlength=r)
    return out


def weighted_sd(m, counts):
    """Exact frequency-weight equivalent of repeated-row sample SD (ddof=1).

    Center first to avoid subtracting nearly equal moments of probabilities.
    Each resample still contains exactly R row draws, even with duplicates.
    """
    z = m - m.mean(axis=0)
    r = m.shape[0]
    v = (counts @ (z * z) - (counts @ z) ** 2 / r) / (r - 1)
    # All-identical row resamples have exactly zero variance, not roundoff SD.
    v[np.count_nonzero(counts, axis=1) == 1] = 0
    return np.sqrt(np.maximum(v, 0))


def bootstrap(mats, b, mode, seed=0, batch=128):
    """Joint bootstrap uses ONE shared query resample at every context size.

    The support-only and joint samples use identical support resamples. Query
    draws have their own stream (seed+1001), avoiding an accidental change of
    support resamples between these two uncertainty calculations.
    Degenerate replicates are discarded jointly and counted; B is accepted B.
    """
    counts = [len(m) for m in mats]
    q = mats[0].shape[1]
    if any(m.shape[1] != q for m in mats):
        raise ValueError("paired-query bootstrap requires same query count")
    srng = np.random.default_rng(seed)
    qrng = np.random.default_rng(seed + 1001)
    weights = coefficients(SIZES)
    sup, joint = [], []
    rejected = 0
    while sum(len(x) for x in sup) < b:
        size = min(batch, b - sum(len(x) for x in sup))
        wc = support_counts(srng, counts, size, mode)
        qi = qrng.integers(q, size=(size, q))
        vs, vj = [], []
        for m, w in zip(mats, wc):
            sd = weighted_sd(m, w)
            vs.append(sd.mean(axis=1))
            vj.append(np.take_along_axis(sd, qi, axis=1).mean(axis=1))
        vs, vj = np.asarray(vs).T, np.asarray(vj).T
        good = (vs > 0).all(axis=1) & (vj > 0).all(axis=1)
        rejected += int((~good).sum())
        sup.append(np.log(vs[good]) @ weights)
        joint.append(np.log(vj[good]) @ weights)
    return np.concatenate(sup), np.concatenate(joint), rejected


def interval(x):
    return np.quantile(x, [0.025, 0.975]).tolist()


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--b-main", type=int, default=10000)
    ap.add_argument("--b-accuracy", type=int, default=10000)
    a = ap.parse_args()
    if min(a.b_main, a.b_accuracy) < 1:
        ap.error("bootstrap counts must be positive")
    a.out.mkdir(parents=True, exist_ok=True)
    hashes, summaries, cells, pairing, cross_size, arrays = {}, [], [], [], [], {}
    all_data = {}

    def record(path, base, prefix):
        hashes[prefix + str(path.relative_to(base))] = {"sha256": sha(path), "bytes": path.stat().st_size}

    for rel in SOURCES:
        record(a.source / rel, a.source, "source/")
    record(Path(__file__).resolve(), Path(__file__).resolve().parent, "analysis/")
    for model, main_run, acc_run in ARMS:
        series = {}
        for role, run, name, q in [("main50", main_run, "metrics.json", 50),
                ("accuracy2000", acc_run, "accuracy.json" if "xgb-exact" in acc_run else "metrics.json", 2000)]:
            folder = a.bundle / "runs" / run
            for fname in [name, "config.json", "provenance.json", "log.txt"]:
                record(folder / fname, a.bundle, "bundle/")
            data = json.loads((folder / name).read_text())
            rs = validate_cells(data, q, role == "main50")
            mats = [np.asarray(r["probs"], float) for r in rs]
            series[role] = (rs, mats)
            point = slope(mats)
            reps = [len(m) for m in mats]
            for r, m in zip(rs, mats):
                cells.append({"model": model, "matrix_source": role, "n": r["n"], "R": len(m), "Q": q,
                    "sd_mean": spread(m), "floor_ratio_recorded": r.get("ratio", "not measured for 2000 queries"),
                    "path": f"runs/{run}/{name}", "support_indices_disjoint": True})
            for mode in ["legacy_count_rule", "independent_each_size"] if role == "main50" else ["independent_each_size"]:
                b = a.b_main if role == "main50" else a.b_accuracy
                bs, bj, rejected = bootstrap(mats, b, mode)
                for uncertainty, samples in [("support_only", bs), ("joint_query_support", bj)]:
                    lo, hi = interval(samples)
                    key = f"m{len(all_data)}_{role}_{mode}_{uncertainty}"
                    arrays[key] = samples
                    summaries.append({"model": model, "matrix_source": role, "Q": q,
                        "R_by_size": ";".join(map(str, reps)), "sizes": ";".join(map(str, SIZES)),
                        "slope": point, "support_resampling": mode, "uncertainty": uncertainty,
                        "ci95_low": lo, "ci95_high": hi, "B": b, "support_rng_seed": 0,
                        "query_rng_seed": 1001, "rejected_degenerate": rejected,
                        "bootstrap_fraction_le_minus_half": float(np.mean(samples <= -0.5)),
                        "draws_npz_key": key})
            print(f"{model}: {role} slope {point:.9f}, R={reps}, Q={q}", flush=True)
        all_data[model] = series
        main_rows, main_m = series["main50"]
        acc_rows, acc_m = series["accuracy2000"]
        for rm, ra, pm, pa in zip(main_rows, acc_rows, main_m, acc_m):
            equal = np.array_equal(np.asarray(rm["support_indices"])[:8], np.asarray(ra["support_indices"]))
            if not equal:
                raise ValueError(f"accuracy support mismatch {model} n={rm['n']}")
            pairing.append({"model": model, "n": rm["n"], "accuracy_supports_equal_first_8_main": equal,
                "max_abs_difference_first_8_supports_first_50_queries": float(np.max(np.abs(pm[:8] - pa[:, :50]))),
                "mean_abs_difference_first_8_supports_first_50_queries": float(np.mean(np.abs(pm[:8] - pa[:, :50])))})

    # Across-model identity at the same n is direct evidence of a matched design.
    common = []
    reference_rows = all_data["logistic regression"]["main50"][0]
    for model, series in all_data.items():
        for r, ref in zip(series["main50"][0], reference_rows):
            k = min(len(r["support_indices"]), len(ref["support_indices"]))
            eq = np.array_equal(np.asarray(r["support_indices"])[:k], np.asarray(ref["support_indices"])[:k])
            if not eq:
                raise ValueError(f"cross-model supports differ {model} n={r['n']}")
            common.append({"model": model, "n": r["n"], "reference": "logistic regression",
                           "compared_supports": k, "exact_indices_equal": eq})
    for ra, rb in zip(reference_rows[:-1], reference_rows[1:]):
        sa, sb = np.asarray(ra["support_indices"]), np.asarray(rb["support_indices"])
        overlaps = [len(np.intersect1d(x, y)) for x, y in zip(sa, sb)]
        cross_size.append({"n_small": ra["n"], "n_large": rb["n"], "R": len(overlaps),
            "same_index_overlap_min": min(overlaps), "same_index_overlap_max": max(overlaps),
            "same_index_overlap_mean": float(np.mean(overlaps)),
            "mean_fraction_small_support_retained": float(np.mean(overlaps) / ra["n"]),
            "nested_supports_count": sum(o == ra["n"] for o in overlaps),
            "union_overlap_rows": len(np.intersect1d(sa, sb)), "pool_rows": ra["pool_rows"]})
    decomposition = []
    for model, series in all_data.items():
        m, ac = series["main50"][1], series["accuracy2000"][1]
        decomposition.append({"model": model, "main50_full_supports": slope(m),
            "main50_first_8_supports": slope([p[:8] for p in m]),
            "accuracy_first50_queries_8_supports": slope([p[:, :50] for p in ac]),
            "accuracy2000_queries_8_supports": slope(ac)})

    xgb = a.bundle / "runs" / ARMS[-1][1]
    record(xgb / "queries.json", a.bundle, "bundle/")
    qmeta = json.loads((xgb / "queries.json").read_text())
    metadata = {
        "status": "Post-hoc sensitivity; no new model fits or data access",
        "statistic": "OLS log(query mean of per-query sample SD across supports) on log(n); ddof=1",
        "sizes": SIZES, "B_main50": a.b_main, "B_accuracy2000": a.b_accuracy,
        "uncertainty": "95% percentile bootstrap; empirical coverage not calibrated; no simultaneous-coverage claim",
        "randomness": "numpy.default_rng; support seed=0; independent query stream seed=1001",
        "legacy_rule": "Same support-index vector across sizes iff R equal; otherwise independent at every size. Reproduced, not changed.",
        "alternative": "Independent support resampling at every size, for every arm, even if R equal.",
        "joint_query_pairing": "One query-index vector shared across sizes. Supplied runners and run logs identify unfiltered first Q test rows; exact-XGBoost query metadata separately provided. Historical matrices lack per-run query-feature hashes, so physical identity is supported by the recorded design, not independently reverified from raw query features.",
        "sampling_caveat": "Supports disjoint within each n; adjacent sizes reuse seeds and share some rows but are not nested. Neither bootstrap is a proved design-exact interval for the finite-pool, without-replacement experiment.",
        "query_distribution_caveat": "Resampling rows treats the observed first Q held-out queries as exchangeable. It does not establish that they represent all deployment queries.",
        "accuracy_matrix_caveat": "Eight supports at all sizes; 2000 queries do not add support replicates. Historical accuracy models may run on different platforms/query batches from main spread models. No new 2000-query order-floor measurements exist. The 1024–16384 grid is specified before this rescore; original 50-query cells all pass the recorded floor criterion.",
        "accuracy_bootstrap_budget": f"{a.b_accuracy} accepted replicates, using every one of the 2000 queries per replicate. Exact frequency-weight moments and batches of 128 avoid copying a B-by-R-by-Q array and bound working memory. Each 2.5% tail contains approximately {a.b_accuracy * 0.025:g} replicates; endpoints have Monte Carlo error. No query subsampling or selection of favorable replicates.",
        "bootstrap_tail_fraction": "A descriptive fraction of bootstrap slopes, not a calibrated test p-value or posterior probability.",
        "exact_xgb_query_metadata": {k: v for k, v in qmeta.items() if k != "labels"},
        "python": platform.python_version(), "numpy": np.__version__,
        "analysis_sha256": sha(Path(__file__).resolve()),
    }
    write_csv(a.out / "spread_sensitivity.csv", summaries)
    write_csv(a.out / "cell_spreads.csv", cells)
    write_csv(a.out / "main_accuracy_pairing.csv", pairing)
    write_csv(a.out / "cross_model_support_identity.csv", common)
    write_csv(a.out / "cross_size_support_overlap.csv", cross_size)
    write_csv(a.out / "query_support_decomposition.csv", decomposition)
    (a.out / "results.json").write_text(json.dumps({"metadata": metadata, "results": summaries,
        "decomposition": decomposition}, indent=2) + "\n")
    (a.out / "input_hashes.json").write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n")
    np.savez_compressed(a.out / "bootstrap_slopes.npz", **arrays)
    rows = [r for r in summaries if r["support_resampling"] == "independent_each_size" and r["uncertainty"] == "joint_query_support"]
    tex = [r"\begin{table}[t]", r"\centering\small", r"\begin{tabular}{lrr}", r"\toprule",
        r"Model & 50 queries & 2,000 queries \\", r"\midrule"]
    for model, _, _ in ARMS:
        rr = [r for r in rows if r["model"] == model]
        s = [rf"${r['slope']:.3f}\;[{r['ci95_low']:.3f},{r['ci95_high']:.3f}]$" for r in rr]
        tex.append(model + " & " + " & ".join(s) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}",
        (r"\caption{Post-hoc disjoint-HIGGS probability-spread slopes over $1{,}024$--$16{,}384$ rows, with joint query-and-support percentile intervals. Supports are resampled independently at every size; a single query resample is shared across sizes. The 50-query analyses use the original 24--48 supports; the 2,000-query analyses use eight supports. The respective bootstrap counts are " + f"{a.b_main:,} and {a.b_accuracy:,}" + r"; coverage is uncalibrated. The latter reuse accuracy-run probabilities, not accuracy variances, and differ in support count and, for some models, execution platform/query batch.}"),
        r"\label{tab:posthoc-joint-spread}", r"\end{table}"]
    (a.out / "table.tex").write_text("\n".join(tex) + "\n")
    print("Wrote verified post-hoc outputs to", a.out)


if __name__ == "__main__":
    main()
