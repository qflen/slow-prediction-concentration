"""Execute the registered exact-tree arm; all gates precede any model fit.

Use --bundle for the immutable historical evidence and --out for a NEW run.
The first eight spread fits also predict the 2,000 accuracy queries: the
estimator and support are identical, and XGBoost prediction is query-separable.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.metadata
import json
import platform
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from scipy.stats import t

from scripts.exp._draws import draw_disjoint_supports

SCHEDULE = [(1024, 48), (2048, 48), (4096, 48), (8192, 48), (16384, 24), (32768, 16)]
PARAMS = dict(n_estimators=100, max_depth=4, learning_rate=0.1,
              random_state=0, verbosity=0, n_jobs=1, tree_method="exact")
REGISTRATION = "preregister_xgb_exact_disjoint_2026-09-21.md"
CHECKPOINTS = ["dh-mitra-higgs", "rh-tabicl-dh-higgs", "dh-v25-higgs",
               "rh-v3-dh-higgs", "rh-v1-dh-higgs", "rh-tabfm-dh-higgs"]


def utc():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def assert_supports(actual, reference, n, *, prefix=False):
    """Reject changed order, values, counts, or missing reference sizes."""
    rows = [r for r in reference if r["n"] == n]
    if len(rows) != 1:
        raise ValueError(f"Missing or duplicate reference cell n={n}")
    a, b = np.asarray(actual), np.asarray(rows[0]["support_indices"])
    if prefix:
        count = min(len(a), len(b))
        a, b = a[:count], b[:count]
    if a.shape != b.shape or not np.array_equal(a, b):
        raise ValueError(f"SAME_DRAWS_FAILED n={n}")


def summarize_spread(n, supports, probs, floor_probs, seconds):
    p, q = np.asarray(probs, float), np.asarray(floor_probs, float)
    sd, fl = p.std(axis=0, ddof=1), q.std(axis=0, ddof=1)
    v, f = float(sd.mean()), float(fl.mean())
    return dict(n=n, reps=len(p), n_query=p.shape[1], sd_mean=v,
                sd_median=float(np.median(sd)), mean_prob=float(p.mean()), sec=seconds,
                sd_per_query=sd.tolist(), order_reps=len(q), floor_mean=f,
                floor_median=float(np.median(fl)), floor_per_query=fl.tolist(),
                ratio=v / max(f, 1e-12), ratio_convention="V/max(F,1e-12); F=0 means infinite mathematical ratio",
                eligible=bool(v >= 3 * f), floor_probs=q.tolist(),
                floor_perm_seeds=list(range(77000, 77000 + len(q))),
                floor_support_indices=supports[0].tolist(), probs=p.tolist(),
                support_seeds=list(range(10000, 10000 + len(p))),
                support_indices=[s.tolist() for s in supports],
                disjoint=True, pool_rows=3440379, estimator=PARAMS)


def summarize_accuracy(n, supports, probs, labels):
    p, y = np.asarray(probs, float), np.asarray(labels, int)
    per = []
    for i, row in enumerate(p):
        clipped = np.clip(row, 1e-12, 1 - 1e-12)
        per.append(dict(draw=i, seed=10000+i, acc=float(((row > .5) == y).mean()),
                        logloss=float(-np.mean(y*np.log(clipped)+(1-y)*np.log(1-clipped))),
                        brier=float(np.mean((row-y)**2))))
    result = dict(model="xgb-exact", dataset="higgs_full", n=n, reps=len(p),
                  n_query=len(y), disjoint=True, pool_rows=3440379, config=PARAMS,
                  per_support=per, probs=p.tolist(), support_seeds=list(range(10000, 10000+len(p))),
                  support_indices=[s.tolist() for s in supports])
    for name in ["acc", "logloss", "brier"]:
        values = np.asarray([r[name] for r in per])
        mean, sd = float(values.mean()), float(values.std(ddof=1))
        delta = float(t.ppf(.975, len(values)-1) * sd / np.sqrt(len(values)))
        result.update({name+"_mean": mean, name+"_sd": sd, name+"_t95": [mean-delta, mean+delta]})
    return result


def main():
    from scripts.exp.variance_vs_n import make_classical_model
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--registration", type=Path, required=True)
    args = ap.parse_args()
    import xgboost
    from ticp.data.higgs_full import load_higgs_full, cache_paths, verify_against_base
    assert xgboost.__version__ == "3.2.0", xgboost.__version__
    receipt = json.loads(args.registration.with_suffix('.receipt.json').read_text())
    assert sha(args.registration) == receipt["sha256"]
    assert dt.datetime.fromisoformat(receipt["filed_at_utc"]) < dt.datetime.now(dt.timezone.utc)
    assert make_classical_model("xgb-exact", 0).get_params().items() >= PARAMS.items()
    args.out.mkdir(parents=True, exist_ok=False)
    def log(message):
        message = f"{utc()} {message}"
        print(message, flush=True)
        with (args.out/'log.txt').open('a') as f:
            f.write(message+'\n')
    log(f"registration SHA256={receipt['sha256']}; CPU; XGBoost 3.2.0; {PARAMS}")
    paths = cache_paths()
    manifest = json.loads(paths['manifest'].read_text())
    assert manifest['pool_sha256'] == '6aa2091bd2b4066abc8c2899ec3aa2a568136f5f9bb151c5a7947b66bd550614'
    assert sha(paths['zip']) == manifest['zip_sha256'] == 'eca8d41530af41bef24854c4eb0e3e315d41b2c837aaff67d1fde908a29dee0f'
    verify = verify_against_base()
    assert verify['ok'] and verify['pool_rows'] == 3440379
    verify['directory'] = 'data/higgs_full'
    dump(args.out/'cache_verification.json', verify)
    dump(args.out/'cache_manifest.json', manifest)
    data = load_higgs_full()
    x, y = data.X_train.values, data.y_train.values
    xq, yq = data.X_test.values[:2000], data.y_test.values[:2000].astype(int)
    assert len(x) == 3440379 and len(xq) == 2000
    dump(args.out/'queries.json', dict(labels=yq.tolist(), n_spread=50, n_accuracy=2000,
         columns=list(data.X_test.columns), dtype=str(xq.dtype), shape=list(xq.shape),
         features_sha256=hashlib.sha256(np.ascontiguousarray(xq).tobytes()).hexdigest(),
         labels_sha256=hashlib.sha256(np.ascontiguousarray(yq).tobytes()).hexdigest(),
         held_out_indices=list(map(int, data.X_test.index[:2000]))))
    refs, ref_hashes = {}, {}
    for tag in ["ap-xgb-dh-higgs", "ap-acc-dh-xgb", *CHECKPOINTS]:
        files = list((args.bundle/'runs').glob('*_'+tag+'/metrics.json'))
        assert len(files) == 1, tag
        refs[tag] = json.loads(files[0].read_text())
        ref_hashes[str(files[0].relative_to(args.bundle))] = sha(files[0])
    supports = {}
    for n, r in SCHEDULE:
        si = draw_disjoint_supports(y, n, r)
        for tag in ['ap-xgb-dh-higgs', 'dh-v25-higgs']:
            assert_supports(si, refs[tag], n)
        assert_supports(si[:8], refs['ap-acc-dh-xgb'], n)
        for tag in CHECKPOINTS:
            if any(row['n'] == n for row in refs[tag]):
                assert_supports(si, refs[tag], n, prefix=True)
        supports[n] = si
        log(f"gate PASS n={n}: all stored supports match, R={r}")
    root = Path(__file__).resolve().parents[2]
    source_names = ['scripts/exp/xgb_exact_run.py', 'scripts/exp/variance_vs_n.py',
                    'scripts/exp/_draws.py', 'scripts/exp/influence_decay_refit.py',
                    'ticp/data/higgs_full.py', 'ticp/data/loaders.py']
    source_hashes = {}
    for name in source_names:
        dest = args.out/'sources'/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes((root/name).read_bytes())
        source_hashes[name] = sha(dest)
    (args.out/args.registration.name).write_bytes(args.registration.read_bytes())
    dump(args.out/'registration_receipt.json', receipt)
    packages = {d.metadata['Name']: d.version for d in importlib.metadata.distributions()}
    dump(args.out/'environment.json', dict(python=platform.python_version(),
         system=platform.system(), release=platform.release(), machine=platform.machine(),
         processor=platform.processor(), cpu_model=subprocess.check_output(['sysctl','-n','machdep.cpu.brand_string'],text=True).strip(),
         execution='local laptop CPU', packages=dict(sorted(packages.items())),
         xgboost_build=xgboost.build_info()))
    config = dict(tag='xgb-exact-dh-higgs', estimator=PARAMS, xgboost='3.2.0',
                  execution='local laptop CPU', dataset='higgs_full', schedule=SCHEDULE,
                  order_reps=8, spread_queries=50, accuracy_queries=2000, accuracy_supports=8,
                  registration_sha256=receipt['sha256'])
    dump(args.out/'config.json', config)
    provenance = dict(started_utc=utc(), registration=receipt, sources=source_hashes,
                      reference_sha256=ref_hashes, completed=False,
                      command='python -m scripts.exp.xgb_exact_run --bundle runref_bundle --out runs/<stamp>_xgb-exact-dh-higgs --registration registrations/'+REGISTRATION)
    dump(args.out/'provenance.json', provenance)
    spread, accuracy = [], []
    for n, r in SCHEDULE:
        start = time.monotonic()
        si = supports[n]
        p, acc, floor = np.empty((r,50)), np.empty((8,2000)), np.empty((8,50))
        for i, indices in enumerate(si):
            clf = make_classical_model('xgb-exact', 0)
            clf.fit(x[indices], y[indices])
            if i < 8:
                acc[i] = clf.predict_proba(xq)[:,1]
                p[i] = clf.predict_proba(xq[:50])[:,1]
                assert np.array_equal(p[i],acc[i,:50]), 'query-batch prediction mismatch'
            else:
                p[i] = clf.predict_proba(xq[:50])[:,1]
        for j in range(8):
            perm = np.random.default_rng(77000+j).permutation(n)
            indices = si[0][perm]
            clf = make_classical_model('xgb-exact',0)
            clf.fit(x[indices],y[indices])
            floor[j] = clf.predict_proba(xq[:50])[:,1]
        row = summarize_spread(n, si, p, floor, time.monotonic()-start)
        ar = summarize_accuracy(n, si[:8], acc, yq)
        spread.append(row); accuracy.append(ar)
        dump(args.out/'metrics.json',spread)
        dump(args.out/'accuracy.json',accuracy)
        log(f"n={n} R={r} V={row['sd_mean']:.9f} F={row['floor_mean']:.9f} eligible={row['eligible']} accuracy={ar['acc_mean']:.6f} seconds={row['sec']:.1f}")
    provenance.update(completed=True, finished_utc=utc())
    dump(args.out/'provenance.json',provenance)
    log('complete: all six cells and all accuracy supports stored')


if __name__ == '__main__':
    main()
