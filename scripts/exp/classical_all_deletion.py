"""Registered all-deletion classical refits, preserving raw predictions."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import datetime as dt
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import shutil
import time
import warnings

import numpy as np

SIZES = (64, 128, 256, 512)
SEEDS = tuple(range(6))
MODELS = ("xgb", "mlp")
DATASETS = ("higgs", "magic")


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n")


def array_hash(a):
    a = np.ascontiguousarray(a)
    h = hashlib.sha256(str((a.shape, a.dtype.str)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def constructor_metadata(params):
    # XGBoost exposes NaN as its default missing-value sentinel.
    return {k: ('NaN (default missing-value sentinel)' if isinstance(v, float) and math.isnan(v) else v)
            for k, v in params.items()}


def draw_indices(n_train, n_test, n, seed):
    rng = np.random.default_rng(seed)
    support = rng.choice(n_train, n, replace=False)
    pool = rng.choice(n_test, min(240, n_test), replace=False)
    sampled = rng.choice(n, 32, replace=False)
    return support, pool, sampled


def pair_statistics(matrix, base):
    """Scalar pair statistics without materializing a quadratic pair tensor."""
    matrix = np.asarray(matrix, dtype=float)
    base = np.asarray(base, dtype=float)
    if matrix.ndim != 2 or len(matrix) < 2 or not np.isfinite(matrix).all():
        raise ValueError("Invalid deletion matrix")
    k = len(matrix)
    delta = np.abs(matrix - base)
    mean, maximum = delta.mean(axis=0), delta.max(axis=0)
    ordered = np.sort(matrix, axis=0)
    weights = 2 * np.arange(k) - k + 1
    pair_mean = (weights @ ordered) / (k * (k - 1) / 2)
    pair_max = ordered[-1] - ordered[0]
    pair_second = 2 * k / (k - 1) * matrix.var(axis=0)
    pair_var = np.maximum(0, pair_second - pair_mean ** 2)
    shift = np.abs((matrix - base).mean(axis=0))
    cv2 = delta.var(axis=0) / np.maximum(mean ** 2, 1e-30)
    return dict(Q_mean=float(mean.mean()), Q_max=float(maximum.mean()),
                Q_p99=float(np.percentile(delta, 99)), CV2=float(cv2.mean()),
                n_eff_val=float(cv2.mean()), Q_pair=float(pair_mean.mean()),
                Q_pair_max=float(pair_max.mean()),
                CV2_pair=float((pair_var / np.maximum(pair_mean ** 2, 1e-30)).mean()),
                common_shift=float(shift.mean()),
                shift_frac=float(shift.mean() / max(mean.mean(), 1e-30)))


def both_statistics(margins, base_margins, probabilities, base_probabilities):
    s = pair_statistics(margins, base_margins)
    s.update({k + "_p": v for k, v in pair_statistics(probabilities[..., 1], base_probabilities[..., 1]).items()})
    return s


_SPLITS = {}
_THREAD_LIMIT = None


def initialize(data_directory):
    global _THREAD_LIMIT
    from threadpoolctl import threadpool_limits
    _THREAD_LIMIT = threadpool_limits(limits=1)
    for dataset in DATASETS:
        with np.load(Path(data_directory) / (dataset + ".npz"), allow_pickle=False) as z:
            _SPLITS[dataset] = {k: z[k] for k in z.files}


def one_cell(job):
    from scripts.exp.influence_decay_refit import build
    dataset, model, n, seed, output = job
    started = time.monotonic()
    data = _SPLITS[dataset]
    x, y, xq, yq = [data[k] for k in ["X_train", "y_train", "X_test", "y_test"]]
    si, pool, ki = draw_indices(len(x), len(xq), n, seed)
    xs, ys = x[si], y[si]
    if len(np.unique(ys)) != 2:
        raise ValueError("Single-class support")
    caught_warnings = []
    iterations = []

    def predict(tx, ty, queries):
        estimator = build(model, seed)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            estimator.fit(tx, ty)
        caught_warnings.extend({"category": w.category.__name__, "message": str(w.message)} for w in caught)
        if model == "mlp":
            iterations.append(int(estimator[-1].n_iter_))
        p = np.clip(estimator.predict_proba(queries), 1e-12, 1.0)
        m = np.log(p[:, 1]) - np.log(p[:, 0])
        if not np.isfinite(p).all() or not np.isfinite(m).all():
            raise ValueError("Nonfinite predictions")
        return p, m, estimator

    base_pool_p, base_pool_m, estimator = predict(xs, ys, xq[pool])
    selected = np.flatnonzero((base_pool_m > 0).astype(int) == yq[pool])[:50]
    if not len(selected):
        raise ValueError("No correctly classified queries")
    base_p, base_m = base_pool_p[selected], base_pool_m[selected]
    queries = xq[pool[selected]]
    probability_matrices, margin_matrices = [], []
    for deleted in range(n):
        keep = np.setdiff1d(np.arange(n), [deleted])
        p, m, _ = predict(xs[keep], ys[keep], queries)
        probability_matrices.append(p)
        margin_matrices.append(m)
    probs = np.stack(probability_matrices)
    margins = np.stack(margin_matrices).astype(float)
    raw_name = f"raw/{model}-n{n}-s{seed}.npz"
    raw_path = Path(output) / raw_name
    raw_path.parent.mkdir(exist_ok=True)
    with raw_path.open("wb") as f:
        np.savez_compressed(f, support_indices=si, candidate_query_indices=pool,
                            selected_pool_positions=selected, query_indices=pool[selected],
                            query_labels=yq[pool[selected]], sampled_deletion_indices=ki,
                            deletion_indices=np.arange(n), base_probabilities=base_p,
                            base_margins=base_m, deletion_probabilities=probs,
                            deletion_margins=margins, base_candidate_probabilities=base_pool_p,
                            candidate_labels=yq[pool])
    stats = both_statistics(margins, base_m, probs, base_p)
    subset = both_statistics(margins[ki], base_m, probs[ki], base_p)
    warning_counts = {}
    for w in caught_warnings:
        key = w["category"] + ": " + w["message"]
        warning_counts[key] = warning_counts.get(key, 0) + 1
    result = dict(dataset=dataset, model=model, n=n, seed=seed, k=n,
                  n_query=len(selected), status="complete", **stats,
                  sampled_control=subset, raw_file=raw_name, raw_sha256=sha(raw_path),
                  support_sha256=array_hash(si), query_sha256=array_hash(pool[selected]),
                  probability_dtype=probs.dtype.str, warnings=warning_counts,
                  iterations=iterations, fits=n + 1,
                  elapsed_seconds=time.monotonic() - started)
    if model == "xgb":
        result["xgboost_base_configuration"] = json.loads(estimator.get_booster().save_config())
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--private-work", type=Path, required=True)
    ap.add_argument("--registration", type=Path, required=True)
    ap.add_argument("--stamp", required=True)
    ap.add_argument("--workers", type=int, default=4, choices=range(1, 5))
    a = ap.parse_args()
    from scripts.exp._loaders import get_loader
    from scripts.exp.influence_decay_refit import build
    import openml, scipy, sklearn, pandas, xgboost
    expected = {"numpy": "2.4.4", "scipy": "1.17.1", "scikit-learn": "1.8.0", "pandas": "3.0.2", "xgboost": "3.2.0"}
    for name, version in expected.items():
        assert importlib.metadata.version(name) == version, name
    receipt = json.loads(a.registration.with_suffix('.receipt.json').read_text())
    assert sha(a.registration) == receipt['sha256']
    started = dt.datetime.now(dt.timezone.utc).isoformat()
    assert dt.datetime.fromisoformat(receipt['filed_at_utc']) < dt.datetime.fromisoformat(started)
    cache = Path(os.environ['OPENML_CACHE_DIR'])
    openml.config.set_root_cache_directory(str(cache))
    private_data = a.private_work / "split_arrays"
    private_data.mkdir(parents=True, exist_ok=False)
    outputs, rows = {}, {d: [] for d in DATASETS}
    root = Path(__file__).resolve().parents[2]
    source_names = ["scripts/exp/classical_all_deletion.py", "scripts/exp/influence_decay_refit.py", "scripts/exp/_loaders.py", "scripts/exp/_pairstat.py", "ticp/data/loaders.py"]
    packages = dict(sorted((d.metadata['Name'], d.version) for d in importlib.metadata.distributions()))
    build_info = xgboost.build_info()
    if 'libxgboost' in build_info:
        lib = Path(build_info['libxgboost'])
        build_info['library_sha256'] = sha(lib)
        build_info['libxgboost'] = 'lib/' + lib.name
    environment = dict(python=platform.python_version(), system=platform.system(), release=platform.release(),
                       machine=platform.machine(), execution="local CPU; four independent processes; one native thread each",
                       packages=packages, xgboost_build=build_info,
                       library_path_note="Absolute library location replaced by relative library name; binary hash retained.")
    for dataset, did in [('higgs', '23512'), ('magic', '1120')]:
        tag = 'kn-classical-' + dataset
        output = a.bundle / 'runs' / (a.stamp + '_' + tag)
        output.mkdir(exist_ok=False)
        outputs[dataset] = output
        source_hashes = {}
        for name in source_names:
            dest = output / 'source' / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(root / name, dest)
            source_hashes[name] = sha(dest)
        shutil.copy2(a.registration, output / a.registration.name)
        dump(output / 'registration_receipt.json', receipt)
        dump(output / 'environment.json', environment)
        dump(output / 'provenance.json', dict(started_utc=started, completed=False, registration=receipt, sources=source_hashes,
             command="python -m scripts.exp.classical_all_deletion --bundle runref_bundle --private-work private-work --registration registrations/preregister_all_deletion_classical_2026-09-21.md --stamp <stamp> --workers 4"))
        cache_files = {p.name: sha(p) for p in sorted((cache / 'org/openml/www/datasets' / did).iterdir()) if p.is_file()}
        data = get_loader(dataset)()
        arrays = {k: getattr(data, k).values for k in ['X_train', 'y_train', 'X_test', 'y_test']}
        np.savez(private_data / (dataset + '.npz'), **arrays)
        dump(output / 'data_manifest.json', dict(openml_id=did, cache_sha256=cache_files,
             arrays={k: dict(shape=list(v.shape), dtype=v.dtype.str, sha256=array_hash(v)) for k, v in arrays.items()},
             columns=list(data.X_train.columns), classes=list(data.classes_)))
        dump(output / 'config.json', dict(tag=tag, dataset=dataset, n_values=SIZES, seeds=SEEDS, k='n', n_query=50,
             models={m: constructor_metadata(build(m, 0).get_params(deep=True)) for m in MODELS}, model_seed='support seed',
             workers=a.workers, native_threads=1, primary_family='four margin maximum tests; separate Holm family',
             reference_tag='k13-refit-' + dataset))
        dump(output / 'metrics.json', [])
        (output / 'log.txt').write_text(f"Registered {receipt['sha256']}; start {started}; local CPU\n")
    jobs = [(d, m, n, s, str(outputs[d])) for n in reversed(SIZES) for m in reversed(MODELS) for d in DATASETS for s in SEEDS]
    print(f"Registered {receipt['sha256']}; running {len(jobs)} cells on {a.workers} CPU workers", flush=True)
    with ProcessPoolExecutor(max_workers=a.workers, initializer=initialize, initargs=(str(private_data),)) as pool:
        futures = {pool.submit(one_cell, job): job for job in jobs}
        for future in as_completed(futures):
            d, m, n, s, _ = futures[future]
            try:
                row = future.result()
            except Exception as exc:
                row = dict(dataset=d, model=m, n=n, seed=s, status='failed', error=type(exc).__name__ + ': ' + str(exc))
            rows[d].append(row)
            rows[d].sort(key=lambda r: (r['model'], r['n'], r['seed']))
            dump(outputs[d] / 'metrics.json', rows[d])
            message = f"{sum(map(len, rows.values()))}/96 {d} {m} n={n} seed={s}: {row['status']} {row.get('elapsed_seconds', 0):.1f}s"
            print(message, flush=True)
            with (outputs[d] / 'log.txt').open('a') as f:
                f.write(message + '\n')
    for dataset, output in outputs.items():
        provenance = json.loads((output / 'provenance.json').read_text())
        provenance.update(completed=len(rows[dataset]) == 48 and all(r['status'] == 'complete' for r in rows[dataset]),
                          finished_utc=dt.datetime.now(dt.timezone.utc).isoformat(), cells=len(rows[dataset]))
        dump(output / 'provenance.json', provenance)
        files = sorted(p for p in output.rglob('*') if p.is_file() and p.name != 'SHA256SUMS')
        (output / 'SHA256SUMS').write_text(''.join(sha(p) + '  ' + p.relative_to(output).as_posix() + '\n' for p in files))
    if not all(r['status'] == 'complete' for cells in rows.values() for r in cells):
        raise SystemExit('One or more cells failed; retained all results and errors.')


if __name__ == '__main__':
    main()
