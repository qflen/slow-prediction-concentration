#!/usr/bin/env python3
"""Prospective common-query TabPFN follow-up; explicit inputs, CUDA required.

No model call occurs during --check-inputs-only. Completed cells are immutable;
--resume verifies them and starts a NEW attempt for every incomplete/failed cell.
The runner never edits a manuscript, delivered supplement, checkpoint, or split.
See the root-recorded prospective protocol for the analysis plan.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
import sys
import time
import traceback
import warnings

SCHEMA_VERSION = 1
SIZES = (64, 128, 256, 512)
SEEDS = tuple(range(6))
ARMS = ('0', 'A', 'D', 'B')
CHECKPOINT_SHA256 = '5d7170e2d3af01f9c501bb09ec3bd12e9944f8604de18002c647873c6ec04a12'
EPS = 1e-12


def now():
    return datetime.now(timezone.utc).isoformat()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def array_sha(array):
    """Historical array hash: shape/dtype-string header, then contiguous bytes."""
    a = np.ascontiguousarray(array)
    h = hashlib.sha256(str((a.shape, a.dtype.str)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def dump(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + '.writing')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def save_npz(path, values):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    with path.open('xb') as f:
        np.savez_compressed(f, **values)


def read_validation(split, validation, dataset):
    """Validate a root-prepared explicit split before importing the model library.

    Full NPZ hash and every array hash must match the explicit validation record.
    Array hashes use the historical shape/dtype-string header plus raw bytes.
    """
    split, validation = Path(split), Path(validation)
    if not split.is_file() or not validation.is_file():
        raise FileNotFoundError(f'Missing explicit split/validation for {dataset}')
    record = json.loads(validation.read_text())
    if record.get('dataset') != dataset or record.get('status') != 'verified_against_historical_split_array_hashes':
        raise ValueError('Split validation must identify dataset and verify the historical array manifest')
    if file_sha(split) != record.get('npz_sha256'):
        raise ValueError(f'{dataset} split file hash mismatch')
    with np.load(split, allow_pickle=False) as z:
        data = {k: z[k].copy() for k in z.files}
    required = ('X_train', 'y_train', 'X_test', 'y_test', 'train_row_ids', 'test_row_ids')
    if not all(k in data and k in record['arrays'] for k in required):
        raise ValueError(f'{dataset} needs full splits plus original train/test row IDs and validation entries')
    if set(data) != set(record['arrays']):
        raise ValueError('Every saved input array must have exactly one validation entry')
    for k in data:
        v, expected = data[k], record['arrays'][k]
        if list(v.shape) != expected['shape'] or v.dtype.str != expected['dtype'] or array_sha(v) != expected['sha256']:
            raise ValueError(f'{dataset}/{k} does not match validation')
    expected_shapes = {'higgs': ((40000, 28), (10000, 28)), 'magic': ((15216, 10), (3804, 10))}
    if (data['X_train'].shape, data['X_test'].shape) != expected_shapes[dataset]:
        raise ValueError('Historical split shapes do not match')
    if len(record.get('columns', [])) != data['X_train'].shape[1]:
        raise ValueError('Feature column names must be recorded')
    for side in ('train', 'test'):
        X, y, ids = [data[k + '_' + side] for k in ('X', 'y')] + [data[side + '_row_ids']]
        if X.dtype.kind != 'f' or not np.isfinite(X).all() or y.shape != (len(X),) or ids.shape != (len(X),):
            raise ValueError('Invalid feature/label/identity shape, dtype or nonfinite input')
        if y.dtype.kind not in 'iu' or set(np.unique(y)) != {0, 1}:
            raise ValueError('Targets must be integer class labels 0 and 1')
        if len(np.unique(ids)) != len(ids):
            raise ValueError('Original row IDs must be unique within a split')
    if len(np.intersect1d(data['train_row_ids'], data['test_row_ids'])):
        raise ValueError('Training and held-out row identities overlap')
    return data, record


def design(data, n, seed):
    rng = np.random.default_rng(seed)
    support = rng.choice(len(data['X_train']), n, replace=False)
    # Preserve historical RNG consumption to match its deletion index subset.
    unused_pool = rng.choice(len(data['X_test']), min(240, len(data['X_test'])), replace=False)
    deleted = rng.choice(n, 32, replace=False)
    query = np.arange(50, dtype=np.int64)
    keep = np.stack([np.delete(np.arange(n, dtype=np.int64), i) for i in deleted])
    reorder = np.stack([np.concatenate([ks, [i]]) for ks, i in zip(keep, deleted)])
    values = dict(X_support=data['X_train'][support], y_support=data['y_train'][support],
                  support_indices=support, support_original_row_ids=data['train_row_ids'][support],
                  X_query=data['X_test'][query], y_query=data['y_test'][query],
                  query_indices=query, query_original_row_ids=data['test_row_ids'][query],
                  deletion_indices=deleted, keep_indices=keep, reordered_support_indices=reorder,
                  historical_unused_candidate_pool=unused_pool)
    for suffix in ('cleaned_row_ids', 'original_ID'):
        if 'train_' + suffix in data:
            values['support_' + suffix] = data['train_' + suffix][support]
            values['query_' + suffix] = data['test_' + suffix][query]
    if set(np.unique(values['y_support'])) != {0, 1} or any(len(np.unique(values['y_support'][ks])) != 2 for ks in keep):
        raise ValueError('One-class support/deletion; no redraw allowed without an amendment')
    return values


def diagnose(base, reordered, deleted, keep):
    result = {}
    for key in ('transformed_support',):
        expected, got = base[key][keep], deleted[key]
        result['retained_cpu_output_same_shape'] = expected.shape == got.shape
        result['retained_cpu_output_exact'] = bool(np.array_equal(expected, got))
        result['retained_cpu_output_max_abs_difference'] = float(np.max(np.abs(expected-got))) if expected.shape == got.shape else None
    result['query_cpu_output_exact'] = bool(np.array_equal(base['transformed_query'], deleted['transformed_query']))
    if base['fingerprints']:
        bf, rf, df = [r['fingerprints'][0]['fingerprint'][:, 0] for r in (base, reordered, deleted)]
        result.update(retained_fingerprint_equal_original=float(np.mean(bf[keep] == df)),
                      retained_fingerprint_equal_reordered_base=float(np.mean(rf[:-1] == df)),
                      query_fingerprint_exact_original=bool(np.array_equal(base['fingerprints'][1]['fingerprint'], deleted['fingerprints'][1]['fingerprint'])),
                      salt_original=base['fingerprints'][0]['salt'], salt_reordered=reordered['fingerprints'][0]['salt'], salt_deleted=deleted['fingerprints'][0]['salt'])
    else:
        result['fingerprint_feature_absent'] = not reordered['fingerprints'] and not deleted['fingerprints']
    return result


def call_model(clf, hooks, X, y, Xq, attempt, label, trace_arrays, mode, call_records):
    hooks.begin_call(mode)
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.cuda.synchronize()
    started, tic = now(), time.perf_counter()
    path = attempt / 'calls' / (label + '.npz')
    rec = dict(call=label, started_utc=started, n_support=len(X), n_query=len(Xq), mode=mode,
               clipped_values=0, call_status='in_progress')
    arrays, caught = {}, []
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            clf.fit(X, y)
            rec['fitted_devices'] = [str(d) for d in clf.devices_]
            if not clf.devices_ or any(torch.device(d).type != 'cuda' for d in clf.devices_):
                raise RuntimeError('CUDA required: classifier attempted a non-CUDA inference device')
            raw = np.asarray(clf.predict_proba(Xq))
            torch.cuda.synchronize()
        arrays['probabilities'] = raw.copy()
        rec['probability_dtype'] = raw.dtype.str
        rec['fitted_n_estimators'] = int(clf.n_estimators_)
        if clf.n_estimators_ != 1:
            raise ValueError('Exactly one fitted estimator is required')
        if raw.shape != (len(Xq), 2) or raw.dtype.kind != 'f' or not np.isfinite(raw).all():
            raise ValueError('Invalid predict_proba output')
        if not np.array_equal(np.asarray(clf.classes_), np.array([0, 1])):
            raise ValueError('Class order must be [0,1]')
        if (raw < 0).any() or (raw > 1).any() or not np.allclose(raw.sum(1), 1, atol=2e-6, rtol=0):
            raise ValueError('Probabilities outside simplex')
        clipped = np.clip(raw.astype(np.float64), EPS, 1-EPS)
        margin = np.log(clipped[:, 1]) - np.log(clipped[:, 0])
        arrays['margins'] = margin
        rec['clipped_values'] = int(np.count_nonzero(raw.astype(np.float64) != clipped))
        trace = hooks.finish_call(len(X), len(Xq))
        rec['call_status'] = 'complete'
    except BaseException as e:
        rec.update(call_status='failed', error_type=type(e).__name__, error=str(e))
        raise
    finally:
        # Preserve genuine returned probabilities even if a subsequent control
        # assertion fails; failed attempts never become completed analysis cells.
        if trace_arrays:
            for i, t in enumerate(hooks.pipeline_trace):
                arrays[f'cpu_pipeline_{t["kind"]}_{i}'] = t['output']
            for i, f in enumerate(hooks.trace):
                arrays[f'fingerprint_input_{i}'] = f['input']
                arrays[f'fingerprint_values_{i}'] = f['fingerprint']
        if arrays:
            save_npz(path, arrays)
            rec.update(prediction_file=str(path.relative_to(attempt)), sha256=file_sha(path))
        rec.update(seconds=time.perf_counter()-tic,
                   warnings=[dict(category=w.category.__name__, message=str(w.message), filename=Path(w.filename).name, lineno=w.lineno) for w in caught],
                   fingerprint_events=[dict(rows=len(f['fingerprint']), salt=f['salt'], is_test=f['is_test']) for f in hooks.trace])
        call_records.append(rec)
        with (attempt / 'calls.jsonl').open('a') as f:
            f.write(json.dumps(rec, allow_nan=False) + '\n'); f.flush()
    return raw.copy(), margin, trace


def run_cell(args, settings, data, dataset, n, seed, arm, root, log):
    values = design(data, n, seed)
    cell = root / 'cells' / dataset / f'n{n}' / f'seed{seed}' / arm
    signature = canonical_hash(dict(settings_sha256=canonical_hash(settings), dataset=dataset, n=n, seed=seed, arm=arm,
                                    design_arrays={k: array_sha(v) for k, v in values.items()}))
    if cell.exists() and (cell/'metadata.json').exists():
        if not args.resume:
            raise FileExistsError(f'Cell exists: {cell}; use --resume to verify and preserve prior attempts')
        prior = json.loads((cell/'metadata.json').read_text())
        if prior.get('cell_signature') != signature:
            raise ValueError(f'Resume configuration/input mismatch: {cell}')
        if prior.get('cell_status') == 'complete':
            if not args.resume:
                raise FileExistsError(f'Completed cell is immutable: {cell}; use --resume to verify and skip')
            if file_sha(cell/'cell.npz') != prior['cell_npz_sha256']:
                raise ValueError('Completed cell matrix hash mismatch')
            log(f'SKIP verified completed {dataset} n={n} seed={seed} arm={arm}')
            return
    elif cell.exists() and not args.resume:
        raise FileExistsError(cell)
    cell.mkdir(parents=True, exist_ok=True)
    attempt = cell / f'attempt-{len(list(cell.glob("attempt-*")))+1:04d}'
    attempt.mkdir(exist_ok=False); (attempt/'calls').mkdir()
    metadata = dict(schema_version=SCHEMA_VERSION, dataset=dataset, n=n, seed=seed, arm=arm, k=32, n_query=50,
                    cell_status='in_progress', cell_signature=signature, started_utc=now(),
                    protocol_sha256=settings['protocol_sha256'], settings_sha256=canonical_hash(settings),
                    probability_class_order=[0, 1], margin_rule='log(p1 clipped[1e-12,1-1e-12])-log(p0 clipped[1e-12,1-1e-12])',
                    constructor_random_state=0, support_seed=seed, precision='torch.float32', device=args.device,
                    checkpoint_sha256=settings['checkpoint_sha256'], native_threads=settings['native_threads'],
                    arm_scheme={'0':'shipped preprocessing', 'A':'only FINGERPRINT_FEATURE=False',
                                'D':'CPU PreprocessingPipeline and TorchSoftClipOutliersStep fitted once on original full support; fitted stages reused thereafter',
                                'B':'fingerprint n_cells_ pinned to first original-full-support value; other preprocessing refitted'}[arm],
                    frozen_scheme='capture original full support once; transform-only CPU pipeline and fixed torch soft-clip state thereafter' if arm=='D' else None,
                    salt_scheme='first original-full-support fingerprint n_cells_ pinned for every fit in cell' if arm=='B' else 'shipped' if arm in ('0','D') else 'feature absent',
                    attempt=attempt.name, diagnostic_trace_arrays=(n==256 and seed==0),
                    uncertainty_scope='Fixed first 50 unfiltered held-out rows; independent analysis is separate')
    dump(cell/'metadata.json', metadata)
    save_npz(attempt/'design.npz', values)
    records, diagnostics = [], []
    tic = time.perf_counter()
    try:
        from common_query_arms import ArmHooks
        kwargs = dict(model_path=str(args.checkpoint), device=args.device, n_estimators=1, random_state=0,
                      inference_precision=torch.float32, ignore_pretraining_limits=True, n_preprocessing_jobs=1)
        if arm=='A':
            kwargs['inference_config'] = {'FINGERPRINT_FEATURE': False}
        clf = TabPFNClassifier(**kwargs)
        constructor = clf.get_params(deep=False)
        constructor['model_path'] = {'checkpoint_sha256': settings['checkpoint_sha256']}
        constructor['inference_precision'] = str(constructor['inference_precision'])
        metadata['constructor'] = constructor
        dump(cell/'metadata.json', metadata)
        with ArmHooks(arm) as hooks:
            def predict(X, y, label, mode=None):
                return call_model(clf, hooks, X, y, values['X_query'], attempt, label,
                                  metadata['diagnostic_trace_arrays'], mode, records)
            X, y = values['X_support'], values['y_support']
            base, bm, bt = predict(X, y, 'base', 'capture' if arm=='D' else None)
            repeat, rm, rt = predict(X, y, 'base_repeat', 'frozen' if arm=='D' else None)
            metadata['base_repeat_max_abs_probability_difference'] = float(np.max(np.abs(base-repeat)))
            if not np.array_equal(base, repeat):
                raise RuntimeError('Exact full-support repeat/ D frozen identity failed; predictions retained')
            if arm=='D':
                shipped_path = root/'cells'/dataset/f'n{n}'/f'seed{seed}'/'0'/'cell.npz'
                if not shipped_path.exists():
                    raise RuntimeError('D requires completed shipped cell for original-base identity comparison')
                with np.load(shipped_path, allow_pickle=False) as z:
                    if not np.array_equal(base, z['base_probabilities']):
                        raise RuntimeError('D original base differs from shipped matched-support base')
                if not np.array_equal(bt['transformed_support'], rt['transformed_support']) or not np.array_equal(bt['transformed_query'], rt['transformed_query']):
                    raise RuntimeError('D frozen full-support preprocessing identity failed')
            dps, dms, rps, rms = [], [], [], []
            for j, (deleted, keep, reorder) in enumerate(zip(values['deletion_indices'], values['keep_indices'], values['reordered_support_indices'])):
                mode = 'frozen' if arm=='D' else None
                rp, rmargin, rtrace = predict(X[reorder], y[reorder], f'reordered_base_{j:02d}', mode)
                dp, dmargin, dtrace = predict(X[keep], y[keep], f'delete_{j:02d}', mode)
                diagnostic = dict(deletion_position=j, deleted_support_position=int(deleted), **diagnose(bt, rtrace, dtrace, keep))
                diagnostics.append(diagnostic)
                dump(attempt/'diagnostics.json', diagnostics)
                if arm=='D' and (diagnostic['retained_fingerprint_equal_original'] != 1.0 or not diagnostic['query_fingerprint_exact_original'] or not diagnostic['query_cpu_output_exact']):
                    raise RuntimeError('D retained fingerprint/query stability failed; saved outputs remain partial')
                if arm=='B' and (diagnostic['salt_original'] != diagnostic['salt_deleted'] or diagnostic['salt_original'] != diagnostic['salt_reordered']):
                    raise RuntimeError('B did not retain the base fingerprint salt')
                dps.append(dp); dms.append(dmargin); rps.append(rp); rms.append(rmargin)
                if (j+1)%8 == 0:
                    log(f'{dataset} n={n} seed={seed} arm={arm}: {j+1}/32 deletions')
            output = dict(values, base_probabilities=base, base_margins=bm,
                          base_repeat_probabilities=repeat, base_repeat_margins=rm,
                          reordered_base_probabilities=np.stack(rps), reordered_base_margins=np.stack(rms),
                          deletion_probabilities=np.stack(dps), deletion_margins=np.stack(dms))
            save_npz(cell/'cell.npz', output)
            metadata.update(cell_status='complete', completed_utc=now(), elapsed_seconds=time.perf_counter()-tic,
                            cell_npz_sha256=file_sha(cell/'cell.npz'), calls=len(records),
                            probability_dtype=base.dtype.str, clipped_values=sum(r['clipped_values'] for r in records),
                            warnings=dict(Counter(w['category']+': '+w['message'] for r in records for w in r['warnings'])),
                            diagnostics_file=str((attempt/'diagnostics.json').relative_to(cell)),
                            base_salt=hooks.pin if arm=='B' else None)
            dump(cell/'metadata.json', metadata)
            dump(attempt/'attempt_status.json', dict(status='complete', completed_utc=now(), cell_npz_sha256=metadata['cell_npz_sha256']))
            log(f'COMPLETE {dataset} n={n} seed={seed} arm={arm} seconds={metadata["elapsed_seconds"]:.2f}')
    except BaseException as e:
        metadata.update(cell_status='failed', completed_utc=now(), elapsed_seconds=time.perf_counter()-tic,
                        error_type=type(e).__name__, error=str(e), completed_calls=len(records))
        dump(cell/'metadata.json', metadata)
        dump(attempt/'attempt_status.json', metadata)
        (attempt/'traceback.txt').write_text(traceback.format_exc())
        log(f'FAILED {dataset} n={n} seed={seed} arm={arm}: {type(e).__name__}: {e}')
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--protocol', type=Path, required=True)
    p.add_argument('--protocol-sha256', required=True)
    for dataset in ('higgs','magic'):
        p.add_argument('--'+dataset+'-split', type=Path, required=True)
        p.add_argument('--'+dataset+'-validation', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--device', choices=('cuda',), required=True,
                   help='Explicit CUDA inference; CPU fallback and mixed CPU/GPU cells are forbidden')
    p.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS))
    p.add_argument('--datasets', nargs='+', choices=('higgs','magic'), default=['higgs','magic'])
    p.add_argument('--sizes', nargs='+', type=int, choices=SIZES, default=list(SIZES))
    p.add_argument('--seeds', nargs='+', type=int, choices=SEEDS, default=list(SEEDS))
    p.add_argument('--native-threads', type=int, default=1)
    p.add_argument('--expected-tabpfn-version', default='8.2.0')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--check-inputs-only', action='store_true')
    p.add_argument('--check-runtime-only', action='store_true',
                   help='Validate CUDA/runtime and print settings without constructing or calling a classifier')
    args = p.parse_args()
    if args.native_threads<1:
        p.error('native threads must be positive')
    for key in ('arms','datasets','sizes','seeds'):
        if len(getattr(args,key)) != len(set(getattr(args,key))):
            p.error('duplicate '+key)
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
        os.environ[key] = str(args.native_threads)
    os.environ['HF_HUB_OFFLINE']='1'; os.environ['TRANSFORMERS_OFFLINE']='1'; os.environ['TABPFN_DISABLE_TELEMETRY']='1'
    # Set before torch import/CUDA initialization for deterministic cuBLAS GEMMs.
    os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
    global np
    import numpy as np
    if not args.checkpoint.is_file() or file_sha(args.checkpoint) != CHECKPOINT_SHA256:
        raise ValueError('Explicit licensed checkpoint must match the recorded historical SHA256')
    if not args.protocol.is_file() or file_sha(args.protocol) != args.protocol_sha256:
        raise ValueError('Frozen protocol file/hash mismatch')
    datasets, validations = {}, {}
    for dataset in ('higgs','magic'):
        datasets[dataset], validations[dataset] = read_validation(getattr(args,dataset+'_split'),getattr(args,dataset+'_validation'),dataset)
        # Validate every intended support/deletion BEFORE any model call.
        for n in SIZES:
            for seed in SEEDS:
                design(datasets[dataset],n,seed)
    if args.check_inputs_only:
        print(json.dumps(dict(status='inputs_valid_no_model_import_or_call',checkpoint_sha256=CHECKPOINT_SHA256,
             protocol_sha256=args.protocol_sha256,validated_datasets=list(datasets),intended_designs=48),indent=2))
        return
    global torch, TabPFNClassifier
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        raise RuntimeError('CUDA is required and unavailable; no CPU fallback is permitted')
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision('highest')
    from tabpfn import TabPFNClassifier
    from common_query_arms import ArmHooks
    version = importlib.metadata.version('tabpfn')
    if version != args.expected_tabpfn_version:
        raise RuntimeError(f'Expected TabPFN {args.expected_tabpfn_version}, found {version}; amend protocol before proceeding')
    torch.set_num_threads(args.native_threads); torch.set_num_interop_threads(args.native_threads)
    torch.use_deterministic_algorithms(True)
    gpu = torch.cuda.get_device_properties(torch.cuda.current_device())
    # NVIDIA's installed driver is not the CUDA toolkit version linked to torch.
    driver_query = subprocess.run(
        ['nvidia-smi', '--query-gpu=index,name,driver_version,memory.total', '--format=csv,noheader,nounits'],
        check=True, capture_output=True, text=True, timeout=15)
    cuda_environment = dict(torch_version=torch.__version__, linked_cuda_version=torch.version.cuda,
                            cudnn_version=torch.backends.cudnn.version(),
                            selected_logical_device=torch.cuda.current_device(), visible_device_count=torch.cuda.device_count(),
                            gpu_name=gpu.name, total_memory_bytes=gpu.total_memory,
                            compute_capability=[gpu.major, gpu.minor], multiprocessor_count=gpu.multi_processor_count,
                            nvidia_smi_gpu_driver_rows=driver_query.stdout.strip().splitlines(),
                            cublas_workspace_config=os.environ['CUBLAS_WORKSPACE_CONFIG'],
                            matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                            cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                            float32_matmul_precision=torch.get_float32_matmul_precision(),
                            cudnn_benchmark=torch.backends.cudnn.benchmark,
                            cudnn_deterministic=torch.backends.cudnn.deterministic)
    code_dir = Path(__file__).resolve().parent
    sources = {name:file_sha(code_dir/name) for name in ('run_common_query.py','common_query_arms.py')}
    package_files = ArmHooks.runtime_source_files() + [inspect.getfile(TabPFNClassifier)]
    package_sources = {Path(f).name:file_sha(f) for f in package_files}
    settings = dict(schema_version=SCHEMA_VERSION,execution_variant='fresh_cuda_grid_no_cpu_cells',
                    protocol_sha256=args.protocol_sha256,checkpoint_sha256=CHECKPOINT_SHA256,
                    intended_sizes=list(SIZES),intended_seeds=list(SEEDS),intended_arms=list(ARMS),
                    primary_arms=['0','A'],datasets=['higgs','magic'],k=32,n_query=50,
                    query_rule='first 50 held-out rows without correctness filtering',
                    rng_rule='default_rng(support seed): support draw; unused historical 240-query candidate draw; 32 deletion indices',
                    classifier_random_state=0,global_random_seeds=0,precision='torch.float32',device=args.device,n_estimators=1,
                    n_preprocessing_jobs=1,native_threads=args.native_threads,ignore_pretraining_limits=True,
                    margin_clip=[EPS,1-EPS],source_hashes=sources,package_source_hashes=package_sources,
                    environment=dict(python=platform.python_version(),system=platform.system(),machine=platform.machine(),
                                     packages={name:importlib.metadata.version(name) for name in ('numpy','tabpfn','torch','scikit-learn','scipy')},
                                     torch_deterministic_algorithms=True,cuda=cuda_environment),
                    inputs={d:dict(npz_sha256=validations[d]['npz_sha256'],validation_sha256=file_sha(getattr(args,d+'_validation'))) for d in datasets},
                    control_scope='D freezes original CPU preprocessing and torch soft clip once; B pins base n_cells_; both differ from historical controls')
    if args.check_runtime_only:
        print(json.dumps(dict(status='cuda_runtime_valid_no_classifier_construction_or_call',
                              settings=settings, settings_sha256=canonical_hash(settings)), indent=2))
        return
    root = args.out
    if root.exists():
        if not args.resume:
            raise FileExistsError('Output directory exists; --resume verifies immutable settings and completed cells')
        if not (root/'config.json').exists() or json.loads((root/'config.json').read_text()) != settings:
            raise ValueError('Output configuration differs; use a new run and prospective amendment')
    else:
        root.mkdir(parents=True,exist_ok=False)
        dump(root/'config.json',settings)
        (root/'sources').mkdir();(root/'sources'/'runtime').mkdir();(root/'input_validation').mkdir();(root/'invocations').mkdir()
        shutil.copyfile(args.protocol,root/'PROTOCOL.md')
        for name in sources:
            shutil.copyfile(code_dir/name,root/'sources'/name)
        for f in package_files:
            shutil.copyfile(f,root/'sources'/'runtime'/Path(f).name)
        for d in datasets:
            shutil.copyfile(getattr(args,d+'_validation'),root/'input_validation'/(d+'.json'))
        dump(root/'registration_receipt.json',dict(recorded_utc=now(),protocol_sha256=args.protocol_sha256,
              source_hashes=sources,status='recorded before first model call in this run; local timestamp, not independent timestamp authority'))
        (root/'designs').mkdir()
        for d in datasets:
            (root/'designs'/d).mkdir()
            for n in SIZES:
                for s in SEEDS:
                    save_npz(root/'designs'/d/f'n{n}_s{s}.npz',design(datasets[d],n,s))
    invocation = dict(started_utc=now(),arms=args.arms,datasets=args.datasets,sizes=args.sizes,seeds=args.seeds,
                      settings_sha256=canonical_hash(settings),resume=args.resume)
    invpath=root/'invocations'/f'{len(list((root/"invocations").glob("*.json")))+1:04d}.json'
    dump(invpath,invocation)
    def log(message):
        line=now()+' '+message
        print(line,flush=True)
        with (root/'log.txt').open('a') as f:
            f.write(line+'\n');f.flush()
    try:
        for n in args.sizes:
            for seed in args.seeds:
                for dataset in args.datasets:
                    for arm in args.arms:
                        run_cell(args,settings,datasets[dataset],dataset,n,seed,arm,root,log)
        invocation.update(status='complete',completed_utc=now())
    except BaseException as e:
        invocation.update(status='failed',completed_utc=now(),error_type=type(e).__name__,error=str(e))
        raise
    finally:
        dump(invpath,invocation)
        files=sorted(f for f in root.rglob('*') if f.is_file() and f.name!='SHA256SUMS' and not f.name.endswith('.writing'))
        (root/'SHA256SUMS').write_text(''.join(file_sha(f)+'  '+str(f.relative_to(root))+'\n' for f in files))

if __name__=='__main__':
    main()
