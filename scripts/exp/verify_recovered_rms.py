"""Independently check historical RMS cells from their original NPZ matrices."""
import argparse
import json
from pathlib import Path

import numpy as np


def close(actual, expected, *, tol=1e-11):
    if not np.isclose(actual, expected, rtol=tol, atol=tol):
        raise AssertionError((actual, expected))


def matrix_statistics(matrix):
    """Pair statistics without explicitly constructing a k by k pair tensor."""
    k = matrix.shape[0]
    ordered = np.sort(matrix, axis=0)
    weights = 2 * np.arange(k) - k + 1
    pair_mean = float((weights[:, None] * ordered).sum(axis=0).mean() * 2 / (k * (k - 1)))
    pair_max = float((ordered[-1] - ordered[0]).mean())
    pair_rms_by_query = np.sqrt(2 * matrix.var(axis=0, ddof=1))
    return pair_mean, pair_max, float(pair_rms_by_query.mean()), float(np.sqrt(np.mean(pair_rms_by_query**2)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--matrices", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    code = args.code
    cells = {}
    for dataset in ("higgs", "magic"):
        score = json.loads((code / "scripts/exp/rms_score.json").read_text())[dataset]
        recorded = {(int(row["n"]), int(row["seed"])): row
                    for row in json.loads((args.matrices / f"rms_tabicl_{dataset}.json").read_text())}
        inputs = code / f"followup/common_query/gpu/evidence/inputs/{dataset}.npz"
        with np.load(inputs, allow_pickle=False) as inp:
            n_train, n_test = len(inp["X_train"]), len(inp["X_test"])
            test_labels = inp["y_test"].copy()
        measured = []
        for n in (64, 128, 256, 512):
            for seed in range(6):
                path = args.matrices / f"rms_tabicl_{dataset}_mats/n{n}_s{seed}.npz"
                with np.load(path, allow_pickle=False) as archive:
                    assert set(archive.files) == {"D", "DP", "base", "basep", "si", "ki", "sel"}
                    arrays = {key: archive[key] for key in archive.files}
                assert all(np.isfinite(arr).all() for arr in arrays.values())
                assert arrays["D"].shape == arrays["DP"].shape == (n, 50)
                assert arrays["base"].shape == arrays["basep"].shape == (50,)
                generator = np.random.default_rng(seed)
                support = generator.choice(n_train, n, replace=False)
                pool = generator.choice(n_test, min(240, n_test), replace=False)
                deleted = generator.choice(n, n, replace=False)
                assert np.array_equal(arrays["si"], support)
                assert np.array_equal(arrays["ki"], deleted)
                selection = arrays["sel"]
                assert len(selection) == 50 and 0 <= selection.min() <= selection.max() < len(pool)
                assert np.all(np.diff(selection) > 0)
                query_indices = pool[selection]
                assert np.array_equal((arrays["base"] > 0).astype(int), test_labels[query_indices])
                expected_row = recorded[n, seed]
                score_row = next(row for row in score["cells"] if row["n"] == n and row["seed"] == seed)
                values = {key: value for suffix, matrix in (("", arrays["D"]), ("_p", arrays["DP"]))
                          for key, value in zip(
                              ("Q_pair" + suffix, "Q_pair_max" + suffix,
                               "Q_pair_rms" + suffix, "Q_pair_rms_global" + suffix),
                              matrix_statistics(matrix))}
                for key, value in values.items():
                    close(value, score_row[key])
                    if key in expected_row:
                        close(value, expected_row[key])
                measured.append((n, seed, values))
        fits = {}
        for key in ("Q_pair", "Q_pair_max", "Q_pair_rms", "Q_pair_rms_global",
                    "Q_pair_p", "Q_pair_max_p", "Q_pair_rms_p", "Q_pair_rms_global_p"):
            per_seed = []
            for seed in range(6):
                rows = sorted((row for row in measured if row[1] == seed), key=lambda row: row[0])
                per_seed.append(-float(np.polyfit(
                    np.log([row[0] for row in rows]),
                    np.log([row[2][key] for row in rows]), 1)[0]))
            result = float(np.mean(per_seed))
            close(result, score["fits"][key]["alpha"])
            fits[key] = result
        cells[dataset] = {"count": len(measured), "fits": fits}
    output = {"passed": True, "cells": cells, "source": "original recovered NPZ; no model inference"}
    args.out.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({dataset: {"count": values["count"],
                                "rms_margin": values["fits"]["Q_pair_rms"],
                                "rms_probability": values["fits"]["Q_pair_rms_p"]}
                      for dataset, values in cells.items()}, indent=2))


if __name__ == "__main__":
    main()
