#!/usr/bin/env python3
"""Analyze archived common-query predictions; never imports or calls a model.

Input layout: any directories beneath --input containing cell.npz and sibling
metadata.json. Output is a NEW directory, refused if already present.
Primary inference requires the full two-dataset, four-size, six-seed 0/A grid.
The requested GPU experiment has 192 new cells across all four arms; CPU pilot
cells are not eligible and never fill missing GPU cells.
Requires numpy and scipy. No expected-result files are read.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import scipy
from scipy import stats

DATASETS = ("higgs", "magic")
SIZES = (64, 128, 256, 512)
SEEDS = tuple(range(6))
ARMS = ("0", "A", "D", "B")
EPS = 1e-12
CHECKPOINT_SHA256 = "5d7170e2d3af01f9c501bb09ec3bd12e9944f8604de18002c647873c6ec04a12"
DEVICE = "cuda"
REQUIRED = ("X_support", "y_support", "support_indices", "X_query", "y_query",
            "query_indices", "deletion_indices", "keep_indices", "base_probabilities",
            "base_margins", "reordered_base_probabilities", "reordered_base_margins",
            "deletion_probabilities", "deletion_margins", "support_original_row_ids",
            "query_original_row_ids", "base_repeat_probabilities", "base_repeat_margins")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_protocol_digest(recorded, distributed):
    """Accept the original protocol or its documented public redaction."""
    original = "362051858a657701a1a85b307a4e81bf4359e1efcd54c7fe0e086591498fb6dd"
    cleaned = "f6ca993c40d60b1aea16170a56dabce1f1fcf2015a7b9c20af43763be03c3512"
    if recorded != distributed and (recorded, distributed) != (original, cleaned):
        raise ValueError("frozen protocol hash mismatch")


def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def validate_cuda(config):
    if config.get("execution_variant") != "fresh_cuda_grid_no_cpu_cells":
        raise ValueError("fresh CUDA execution marker absent; CPU pilot reuse is forbidden")
    env = config.get("environment", {})
    gpu = env.get("cuda", {})
    flags = dict(selected_logical_device=0, visible_device_count=1,
                 cublas_workspace_config=":4096:8", matmul_allow_tf32=False,
                 cudnn_allow_tf32=False, float32_matmul_precision="highest",
                 cudnn_benchmark=False, cudnn_deterministic=True)
    if env.get("torch_deterministic_algorithms") is not True:
        raise ValueError("deterministic torch algorithms not recorded as enabled")
    for name, value in flags.items():
        if gpu.get(name) != value:
            raise ValueError(f"CUDA execution setting mismatch: {name}")
    if "H100" not in str(gpu.get("gpu_name", "")):
        raise ValueError("GPU is not the protocol's H100 hardware family")
    for name in ("total_memory_bytes", "multiprocessor_count", "cudnn_version"):
        if not isinstance(gpu.get(name), int) or gpu[name] <= 0:
            raise ValueError(f"missing CUDA hardware/runtime field: {name}")
    if gpu.get("compute_capability") != [9, 0] or not gpu.get("torch_version") or not gpu.get("linked_cuda_version"):
        raise ValueError("missing or unexpected CUDA version/capability")
    rows = gpu.get("nvidia_smi_gpu_driver_rows", [])
    if not rows or any(len(str(r).split(",")) != 4 for r in rows):
        raise ValueError("NVIDIA driver/hardware rows absent or malformed")
    if any(str(r).split(",")[2].strip() != "580.126.09" for r in rows):
        raise ValueError("NVIDIA driver differs from frozen CUDA protocol")


def comparable_config(config):
    """Keep GPU model/runtime identical while allowing declared physical IDs."""
    result = json.loads(json.dumps(config))
    result.pop("inputs", None)
    for obj in (result, result.get("environment", {}), result.get("environment", {}).get("cuda", {})):
        for name in ("CUDA_VISIBLE_DEVICES", "cuda_visible_devices", "physical_gpu", "physical_gpu_index", "gpu_uuid"):
            obj.pop(name, None)
    # nvidia-smi may show one physical index or the entire pod. Compare SKUs,
    # driver and memory descriptions independently of the physical index.
    cuda = result.get("environment", {}).get("cuda", {})
    cuda["nvidia_smi_gpu_driver_rows"] = sorted({tuple(v.strip() for v in r.split(",")[1:]) for r in cuda.get("nvidia_smi_gpu_driver_rows", [])})
    return result


def log_odds(p):
    pc = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(pc[..., 1]) - np.log(pc[..., 0])


def mean_pair(predictions):
    """Mean over distinct deletion pairs, then over the fixed query set."""
    x = np.asarray(predictions, float)
    if x.ndim != 2 or x.shape[0] < 2:
        raise ValueError("pair statistic requires (deletions,queries), at least 2 deletions")
    sx = np.sort(x, axis=0)
    k = len(sx)
    weights = (2 * np.arange(k) - k + 1)[:, None]
    # Subtract a query-wise constant to improve cancellation near zero influence.
    value = ((sx - sx[0]) * weights).sum(axis=0) / (k * (k - 1) / 2)
    return float(value.mean())


def sampled_pair_max(predictions):
    x = np.asarray(predictions, float)
    return float(np.ptp(x, axis=0).mean())


def exponent(ns, values):
    """No pseudocount and no omission of zero/nonfinite cells is permitted."""
    if tuple(ns) != SIZES:
        raise ValueError("exponents require the complete fixed four-size window")
    v = np.asarray(values, float)
    if v.shape != (4,) or not np.isfinite(v).all() or (v <= 0).any():
        raise ValueError("log-exponent requires four strictly positive finite statistics")
    x = np.log(np.asarray(ns, float))
    x = x - x.mean()
    return float(-(x @ np.log(v)) / (x @ x))


def estimate(values, inference=True):
    """Ordinary seed-level t uncertainty, never query-level pseudo-replication."""
    x = np.asarray(values, float)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("finite one-dimensional observations required")
    n = len(x)
    out = {"n_seed": n, "mean": float(x.mean()) if n else None,
           "se": None, "t": None, "df": n - 1 if n else None,
           "ci95_low": None, "ci95_high": None, "p_two_sided": None}
    if n < 2:
        out["inference_status"] = "insufficient_seed_replicates"
        return out
    se = float(x.std(ddof=1) / np.sqrt(n))
    out["se"] = se
    if not inference:
        out["inference_status"] = "withheld_incomplete_primary_family"
        return out
    if se == 0:
        out["inference_status"] = "undefined_t_zero_seed_variance"
        return out
    t = float(x.mean() / se)
    critical = float(stats.t.ppf(0.975, n - 1))
    out.update(t=t, ci95_low=float(x.mean() - critical * se),
               ci95_high=float(x.mean() + critical * se),
               p_two_sided=float(2 * stats.t.sf(abs(t), n - 1)),
               inference_status="ordinary_unadjusted_seed_t")
    return out


def holm(pvalues):
    p = np.asarray(pvalues, float)
    if len(p) != 4 or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("the prespecified primary Holm family has exactly four finite p values")
    order = np.argsort(p, kind="stable")
    adj = np.minimum(1, np.maximum.accumulate((4 - np.arange(4)) * p[order]))
    out = np.empty(4)
    out[order] = adj
    return out.tolist()


def validate_cell(meta, arr):
    key = (str(meta["dataset"]).lower(), int(meta["n"]), int(meta["seed"]), str(meta["arm"]))
    data, n, seed, arm = key
    if data not in DATASETS or n not in SIZES or seed not in SEEDS or arm not in ARMS:
        raise ValueError(f"cell outside recorded grid: {key}")
    if meta.get("cell_status") != "complete":
        raise ValueError(f"cell not complete: {key}")
    if meta.get("probability_class_order") != [0, 1]:
        raise ValueError("class order must explicitly be [0,1]")
    if not meta.get("protocol_sha256"):
        raise ValueError("missing premeasurement protocol hash")
    if any(k not in arr for k in REQUIRED):
        raise ValueError("required prediction/design arrays absent")
    q, k = 50, 32
    shapes = {"y_support": (n,), "support_indices": (n,), "y_query": (q,),
        "query_indices": (q,), "deletion_indices": (k,), "keep_indices": (k, n - 1),
        "support_original_row_ids": (n,), "query_original_row_ids": (q,),
        "base_probabilities": (q, 2), "base_margins": (q,),
        "base_repeat_probabilities": (q, 2), "base_repeat_margins": (q,),
        "reordered_base_probabilities": (k, q, 2), "reordered_base_margins": (k, q),
        "deletion_probabilities": (k, q, 2), "deletion_margins": (k, q)}
    for name, shape in shapes.items():
        if arr[name].shape != shape:
            raise ValueError(f"wrong {name} shape: {arr[name].shape}, expected {shape}")
    if arr["X_support"].ndim != 2 or arr["X_query"].shape != (q, arr["X_support"].shape[1]) or len(arr["X_support"]) != n:
        raise ValueError("feature-array shape mismatch")
    for name in ("X_support", "X_query"):
        if not np.isfinite(arr[name]).all():
            raise ValueError(f"nonfinite {name}")
    for name in ("y_support", "y_query"):
        if not np.isin(arr[name], [0, 1]).all():
            raise ValueError("nonbinary labels")
    if len(np.unique(arr["support_indices"])) != n or len(np.unique(arr["query_indices"])) != q:
        raise ValueError("duplicate support/query identities")
    if not np.array_equal(arr["query_indices"], np.arange(q)):
        raise ValueError("queries are not the first 50 held-out positions")
    if len(np.intersect1d(arr["support_original_row_ids"], arr["query_original_row_ids"])):
        raise ValueError("support and held-out queries overlap in original row identities")
    if len(np.unique(arr["support_original_row_ids"])) != n or len(np.unique(arr["query_original_row_ids"])) != q:
        raise ValueError("duplicate original row identities")
    deletion = arr["deletion_indices"]
    if not np.issubdtype(deletion.dtype, np.integer) or len(np.unique(deletion)) != k or deletion.min() < 0 or deletion.max() >= n:
        raise ValueError("deletion positions invalid")
    for d, kept in zip(deletion, arr["keep_indices"]):
        if not np.array_equal(kept, np.delete(np.arange(n), d)):
            raise ValueError("retained positions are not original-order support minus deletion")
    for prefix in ("base", "base_repeat", "reordered_base", "deletion"):
        p = arr[prefix + "_probabilities"]
        if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any() or not np.allclose(p.sum(axis=-1), 1, atol=2e-6, rtol=0):
            raise ValueError(f"invalid {prefix} probabilities")
        if not np.allclose(arr[prefix + "_margins"], log_odds(p), atol=2e-10, rtol=2e-10):
            raise ValueError(f"saved {prefix} margins disagree with documented float64 log odds")
    if not np.array_equal(arr["base_probabilities"], arr["base_repeat_probabilities"]):
        raise ValueError("exact full-support repeat check failed")
    return key


def cell_statistics(key, meta, a):
    dataset, n, seed, arm = key
    common = {"dataset": dataset, "n": n, "seed": seed, "arm": arm}
    rows = []
    for scale in ("probability", "margin"):
        dp = a["deletion_probabilities"][..., 1].astype(float) if scale == "probability" else log_odds(a["deletion_probabilities"])
        bp = a["reordered_base_probabilities"][..., 1].astype(float) if scale == "probability" else log_odds(a["reordered_base_probabilities"])
        for statistic, value in [("mean_pair", mean_pair(dp)),
                ("sampled_pair_max", sampled_pair_max(dp)),
                ("position_clean_base_delete_mean", float(np.abs(dp - bp).mean()))]:
            rows.append(dict(common, scale=scale, statistic=statistic, value=value, k=32, n_query=50))
    p = a["base_probabilities"].astype(float)
    y = a["y_query"].astype(int)
    quality = dict(common, accuracy=float((np.argmax(p, axis=1) == y).mean()),
        log_loss=float(-np.log(np.clip(p[np.arange(50), y], EPS, 1 - EPS)).mean()),
        brier=float(((p[:, 1] - y) ** 2).mean()), n_query=50,
        base_clipped_values=int(((p < EPS) | (p > 1 - EPS)).sum()),
        deletion_clipped_values=int(((a["deletion_probabilities"] < EPS) | (a["deletion_probabilities"] > 1 - EPS)).sum()),
        reordered_base_clipped_values=int(((a["reordered_base_probabilities"] < EPS) | (a["reordered_base_probabilities"] > 1 - EPS)).sum()),
        probability_dtype=str(a["base_probabilities"].dtype),
        max_reorder_base_probability_change=float(np.max(np.abs(a["reordered_base_probabilities"] - p))))
    return rows, quality


def write_csv(path, rows):
    if not rows:
        path.write_text("")
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def analyze(input_dir):
    """Return auditable outputs without writing or modifying model artifacts."""
    input_dir = Path(input_dir).resolve()
    cells, hashes, issues, cell_rows, quality_rows, design_checks = {}, {}, [], [], [], []
    configs = {}
    run_for_cell = {}
    plan_path = input_dir / "SHARD_PLAN.json"
    if not plan_path.is_file():
        plan_path = input_dir.parent / "SHARD_PLAN.json"
    shard_plan = {}
    if plan_path.is_file():
        plan_label = "SHARD_PLAN.json" if plan_path.parent == input_dir else "../SHARD_PLAN.json"
        hashes[plan_label] = sha(plan_path)
        try:
            plan = json.loads(plan_path.read_text())
            shard_plan = {f"worker{r['worker']}": r for r in plan["workers"]}
            expected_shards = [("higgs", [0, 1, 2]), ("higgs", [3, 4, 5]), ("magic", [0, 1, 2]), ("magic", [3, 4, 5])]
            if len(shard_plan) != 4:
                raise ValueError("exactly four declared GPU workers required")
            for i, (d, seeds) in enumerate(expected_shards):
                row = shard_plan[f"worker{i}"]
                if (row["physical_gpu"], row["dataset"], row["support_seeds"], row["sizes"], row["arms"]) != (i, d, seeds, list(SIZES), list(ARMS)):
                    raise ValueError("GPU shard assignment differs from frozen protocol")
        except (ValueError, KeyError, TypeError) as e:
            issues.append({"scope": "primary", "issue": f"invalid SHARD_PLAN: {e}"})
    else:
        issues.append({"scope": "primary", "issue": "SHARD_PLAN.json missing; physical GPU cohort assignment is not evidenced"})

    def get_config(path):
        # Parallel dataset runs have separate immutable roots beneath --input.
        root = path.parent
        while root != input_dir.parent:
            if (root / "config.json").exists() or (root / "PROTOCOL.md").exists():
                break
            root = root.parent
        if root == input_dir.parent:
            raise ValueError("no ancestor run-level config.json / PROTOCOL.md within input")
        if root in configs:
            return root, configs[root]
        config_path, protocol_path = root / "config.json", root / "PROTOCOL.md"
        if not config_path.is_file() or not protocol_path.is_file():
            raise ValueError("run-level config.json or frozen PROTOCOL.md missing")
        hashes[str(config_path.relative_to(input_dir))] = sha(config_path)
        hashes[str(protocol_path.relative_to(input_dir))] = sha(protocol_path)
        try:
            config = json.loads(config_path.read_text())
            validate_protocol_digest(config["protocol_sha256"], sha(protocol_path))
            expected_config = dict(intended_sizes=list(SIZES), intended_seeds=list(SEEDS),
                primary_arms=["0", "A"], k=32, n_query=50, classifier_random_state=0,
                precision="torch.float32", device=DEVICE, n_estimators=1, margin_clip=[EPS, 1-EPS],
                checkpoint_sha256=CHECKPOINT_SHA256)
            for name, value in expected_config.items():
                if config.get(name) != value:
                    raise ValueError(f"run-level configuration differs from protocol: {name}")
            validate_cuda(config)
            for name, value in config.get("source_hashes", {}).items():
                source = root / "sources" / name
                if not source.is_file() or sha(source) != value:
                    raise ValueError(f"archived runner source hash mismatch: {name}")
                hashes[str(source.relative_to(input_dir))] = value
            for name, value in config.get("package_source_hashes", {}).items():
                source = root / "sources" / "runtime" / name
                if not source.is_file() or sha(source) != value:
                    raise ValueError(f"archived package source hash mismatch: {name}")
                hashes[str(source.relative_to(input_dir))] = value
        except (ValueError, KeyError, OSError, TypeError) as e:
            raise ValueError(f"{root.relative_to(input_dir)}: {e}") from e
        configs[root] = config
        return root, config
    for path in sorted(input_dir.rglob("cell.npz")):
        mp = path.with_name("metadata.json")
        hashes[str(path.relative_to(input_dir))] = sha(path)
        if not mp.exists():
            issues.append({"file": str(path.relative_to(input_dir)), "scope": "primary", "issue": "missing metadata.json"})
            continue
        hashes[str(mp.relative_to(input_dir))] = sha(mp)
        meta = {}
        try:
            meta = json.loads(mp.read_text())
            run_root, config = get_config(path)
            if meta.get("cell_npz_sha256") != hashes[str(path.relative_to(input_dir))]:
                raise ValueError("prediction archive hash differs from completion metadata")
            if config is not None and (meta.get("settings_sha256") != canonical_hash(config) or meta.get("protocol_sha256") != config.get("protocol_sha256")):
                raise ValueError("cell settings/protocol hash differs from run configuration")
            for name, value in {"constructor_random_state": 0, "support_seed": meta.get("seed"), "precision": "torch.float32", "device": DEVICE}.items():
                if meta.get(name) != value:
                    raise ValueError(f"cell execution metadata does not match protocol: {name}")
            if meta.get("checkpoint_sha256") != CHECKPOINT_SHA256 or meta.get("native_threads") != config.get("native_threads"):
                raise ValueError("cell checkpoint or thread count differs from shared run settings")
            constructor = meta.get("constructor")
            if not isinstance(constructor, dict):
                raise ValueError("actual classifier constructor is not recorded")
            expected_constructor = dict(device=DEVICE, n_estimators=1, random_state=0,
                inference_precision="torch.float32", ignore_pretraining_limits=True, n_preprocessing_jobs=1,
                model_path={"checkpoint_sha256": CHECKPOINT_SHA256})
            for name, value in expected_constructor.items():
                if constructor.get(name) != value:
                    raise ValueError(f"actual classifier constructor differs from protocol: {name}")
            expected_intervention = {"FINGERPRINT_FEATURE": False} if str(meta.get("arm")) == "A" else None
            if constructor.get("inference_config") != expected_intervention:
                raise ValueError("unexpected inference_config beyond the specified fingerprint intervention")
            shard = shard_plan.get(run_root.name)
            if shard is None or meta["dataset"] != shard["dataset"] or meta["seed"] not in shard["support_seeds"]:
                raise ValueError("cell is not in its declared GPU worker/seed cohort")
            attempt = path.parent / meta["attempt"]
            if not attempt.resolve().is_relative_to(path.parent.resolve()):
                raise ValueError("attempt path escapes cell directory")
            call_path = attempt / "calls.jsonl"
            hashes[str(call_path.relative_to(input_dir))] = sha(call_path)
            calls = [json.loads(line) for line in call_path.read_text().splitlines() if line.strip()]
            expected_names = {"base", "base_repeat"} | {f"{kind}_{j:02d}" for kind in ("reordered_base", "delete") for j in range(32)}
            if len(calls) != 66 or {c["call"] for c in calls} != expected_names or meta.get("calls") != 66:
                raise ValueError("complete unique 66-call GPU ledger required")
            for call in calls:
                if call.get("call_status") != "complete" or call.get("fitted_n_estimators") != 1:
                    raise ValueError("GPU call incomplete or fitted estimator count differs")
                devices = call.get("fitted_devices", [])
                if not devices or any(d not in ("cuda", "cuda:0") for d in devices):
                    raise ValueError("call used CPU or an undeclared logical GPU")
            with np.load(path, allow_pickle=False) as z:
                arrays = {k: z[k] for k in z.files}
            key = validate_cell(meta, arrays)
            if key in cells:
                raise ValueError("duplicate dataset/n/seed/arm; refusing favorable choice")
            cells[key] = (meta, arrays)
            run_for_cell[key] = run_root.name
            rows, quality = cell_statistics(key, meta, arrays)
            cell_rows.extend(rows)
            quality_rows.append(quality)
        except (ValueError, KeyError, OSError, TypeError) as e:
            issues.append({"file": str(path.relative_to(input_dir)),
                "scope": "exploratory" if str(meta.get("arm")) in ("D", "B") else "primary", "issue": str(e)})

    # Different inputs across datasets are expected; differing implementations
    # or execution settings are not part of this fixed common-query protocol.
    common_configs = [comparable_config(config) for config in configs.values()]
    if common_configs and any(c != common_configs[0] for c in common_configs[1:]):
        issues.append({"scope": "primary", "issue": "dataset run configurations differ beyond input dataset hashes"})
    for dataset in DATASETS:
        for seed in SEEDS:
            owners = {worker for key, worker in run_for_cell.items() if key[0] == dataset and key[2] == seed}
            if len(owners) > 1:
                issues.append({"scope": "primary", "issue": f"dataset/seed cohort spans multiple physical GPU workers: {dataset}/{seed}"})

    # Verify physical features, labels and identities, rather than relying on config labels.
    for data in DATASETS:
        members = [(key, value) for key, value in cells.items() if key[0] == data]
        if members:
            ref = next((value[1] for key, value in members if key[-1] == "0"), members[0][1][1])
            for key, (_, a) in members:
                for field in ("X_query", "y_query", "query_indices", "query_original_row_ids"):
                    if not np.array_equal(a[field], ref[field]):
                        issues.append({"cell": list(key), "scope": "primary" if key[-1] in ("0", "A") else "exploratory", "issue": f"common-query mismatch: {field}"})
    for data in DATASETS:
        for n in SIZES:
            for seed in SEEDS:
                reference = cells.get((data, n, seed, "0"))
                if reference is None:
                    continue
                for arm in ("A", "D", "B"):
                    key = (data, n, seed, arm)
                    if key not in cells:
                        continue
                    meta, a = cells[key]
                    rm, ra = reference
                    fields = ("X_support", "y_support", "support_indices", "support_original_row_ids", "X_query", "y_query", "query_indices", "query_original_row_ids", "deletion_indices", "keep_indices")
                    matched = all(np.array_equal(a[f], ra[f]) for f in fields)
                    design_checks.append(dict(dataset=data, n=n, seed=seed, arm=arm,
                        same_support_queries_deletions=matched,
                        protocol_hash_same=meta["protocol_sha256"] == rm["protocol_sha256"],
                        max_base_probability_difference=float(np.max(np.abs(a["base_probabilities"] - ra["base_probabilities"])))))
                    if not matched:
                        issues.append({"cell": list(key), "scope": "primary" if arm == "A" else "exploratory", "issue": "paired design arrays differ from arm0"})
                    if meta["protocol_sha256"] != rm["protocol_sha256"]:
                        issues.append({"cell": list(key), "scope": "primary" if arm == "A" else "exploratory", "issue": "paired arms carry differing protocol hashes"})
                    ca = {k: v for k, v in meta["constructor"].items() if k != "inference_config"}
                    c0 = {k: v for k, v in rm["constructor"].items() if k != "inference_config"}
                    if ca != c0:
                        issues.append({"cell": list(key), "scope": "primary" if arm == "A" else "exploratory", "issue": "paired constructors differ beyond the specified intervention"})
                    if arm == "D" and not np.array_equal(a["base_probabilities"], ra["base_probabilities"]):
                        issues.append({"cell": list(key), "scope": "exploratory", "issue": "armD full-support identity check failed"})

    expected = {(d, n, s, arm) for d in DATASETS for n in SIZES for s in SEEDS for arm in ("0", "A")}
    missing = sorted(expected.difference(cells))
    requested = {(d, n, s, arm) for d in DATASETS for n in SIZES for s in SEEDS for arm in ARMS}
    missing_requested = sorted(requested.difference(cells))
    primary_issues = [i for i in issues if i.get("scope", "primary") == "primary"]
    full_grid = not missing and not primary_issues
    look = {(r["dataset"], r["n"], r["seed"], r["arm"], r["scale"], r["statistic"]): r["value"] for r in cell_rows}
    exponent_rows = []
    expo = {}
    for d in DATASETS:
        for arm in ARMS:
            for seed in SEEDS:
                for scale in ("probability", "margin"):
                    for statistic in ("mean_pair", "sampled_pair_max", "position_clean_base_delete_mean"):
                        vals = [look.get((d, n, seed, arm, scale, statistic)) for n in SIZES]
                        row = dict(dataset=d, arm=arm, seed=seed, scale=scale, statistic=statistic,
                                   sizes="64;128;256;512", exponent=None)
                        if any(v is None for v in vals):
                            row["status"] = "incomplete_size_grid"
                        else:
                            try:
                                row["exponent"] = exponent(SIZES, vals)
                                row["status"] = "complete_fixed_window"
                                expo[d, arm, seed, scale, statistic] = row["exponent"]
                            except ValueError as e:
                                row["status"] = str(e)
                        exponent_rows.append(row)
    exp_summary = []
    for d in DATASETS:
        for arm in ARMS:
            for scale in ("probability", "margin"):
                for statistic in ("mean_pair", "sampled_pair_max", "position_clean_base_delete_mean"):
                    vals = [expo[d, arm, s, scale, statistic] for s in SEEDS if (d, arm, s, scale, statistic) in expo]
                    is_primary_endpoint = arm in ("0", "A") and statistic == "mean_pair"
                    permitted = len(vals) == 6 and (full_grid if is_primary_endpoint else not issues)
                    exp_summary.append(dict(dataset=d, arm=arm, scale=scale, statistic=statistic,
                        status="complete_six_seeds" if len(vals) == 6 else "incomplete_seed_grid",
                        **estimate(vals, inference=permitted)))
    primary, contrast_seeds, exploratory = [], [], []
    for d in DATASETS:
        for scale in ("probability", "margin"):
            for arm in ("A", "D", "B"):
                for statistic in ("mean_pair", "sampled_pair_max", "position_clean_base_delete_mean"):
                    pairs = [(s, expo[d, arm, s, scale, statistic] - expo[d, "0", s, scale, statistic])
                             for s in SEEDS if (d, arm, s, scale, statistic) in expo and (d, "0", s, scale, statistic) in expo]
                    is_primary = arm == "A" and statistic == "mean_pair"
                    for s, diff in pairs:
                        contrast_seeds.append(dict(dataset=d, scale=scale, arm_minus_0=arm,
                            statistic=statistic, seed=s, exponent_difference=diff,
                            role="primary" if is_primary else "exploratory"))
                    permitted = len(pairs) == 6 and (full_grid if is_primary else not issues)
                    row = dict(dataset=d, scale=scale, arm_minus_0=arm, statistic=statistic,
                        contrast="exponent_arm_minus_shipped", **estimate([v for _, v in pairs], permitted))
                    if is_primary:
                        row.update(p_holm=None, holm_reject_0_05=None)
                        primary.append(row)
                    else:
                        exploratory.append(row)
    primary_ready = full_grid and len(primary) == 4 and all(r["n_seed"] == 6 and r["p_two_sided"] is not None for r in primary)
    if primary_ready:
        adj = holm([r["p_two_sided"] for r in primary])
        for r, p in zip(primary, adj):
            r.update(p_holm=p, holm_reject_0_05=bool(p <= 0.05))
    else:
        # Never leave a partly executed four-test primary family looking complete.
        for r in primary:
            for field in ("p_two_sided", "t", "ci95_low", "ci95_high"):
                r[field] = None
            r["inference_status"] = "withheld_incomplete_or_invalid_primary_family"

    size_ratios = []
    for d in DATASETS:
        for arm in ("A", "D", "B"):
            for n in SIZES:
                for scale in ("probability", "margin"):
                    ratios = []
                    for s in SEEDS:
                        v = look.get((d, n, s, arm, scale, "mean_pair"))
                        b = look.get((d, n, s, "0", scale, "mean_pair"))
                        if v is not None and b is not None and min(v, b) > 0:
                            ratios.append(float(np.log(v / b)))
                    size_ratios.append(dict(dataset=d, arm_minus_0=arm, n=n, scale=scale,
                        statistic="log_mean_pair_ratio_arm_over_shipped", **estimate(ratios, inference=len(ratios) == 6 and not issues)))

    quality = {(r["dataset"], r["n"], r["seed"], r["arm"]): r for r in quality_rows}
    quality_seeds, quality_contrasts = [], []
    for d in DATASETS:
        for arm in ARMS:
            for s in SEEDS:
                rr = [quality.get((d, n, s, arm)) for n in SIZES]
                if any(r is None for r in rr):
                    continue
                quality_seeds.append(dict(dataset=d, arm=arm, seed=s,
                    **{metric: float(np.mean([r[metric] for r in rr])) for metric in ("accuracy", "log_loss", "brier")}))
        for arm in ("A", "D", "B"):
            for metric in ("accuracy", "log_loss", "brier"):
                indexed = {(r["arm"], r["seed"]): r[metric] for r in quality_seeds if r["dataset"] == d}
                vals = [indexed[arm, s] - indexed["0", s] for s in SEEDS if (arm, s) in indexed and ("0", s) in indexed]
                quality_contrasts.append(dict(dataset=d, arm_minus_0=arm, metric=metric,
                    contrast="per_seed_four_size_mean_arm_minus_shipped", **estimate(vals, inference=len(vals) == 6 and not issues)))

    all_requested_ready = primary_ready and not missing_requested and not issues
    status = ("complete_requested_gpu_grid" if all_requested_ready else
              "complete_primary_grid_incomplete_or_invalid_controls" if primary_ready else
              "incomplete_or_invalid_primary_inference_withheld")
    return dict(metadata={
        "analysis_status": status,
        "primary_inference_status": "complete_primary_grid" if primary_ready else "withheld_incomplete_or_invalid_primary_grid",
        "requested_gpu_cells": 192, "missing_requested_gpu_cells": [list(k) for k in missing_requested],
        "execution_scope": "Fresh CUDA GPU grid only; no CPU pilot prediction is eligible for these estimates",
        "physical_gpu_evidence": "SHARD_PLAN and launch assignment plus per-call logical cuda:0 on exactly one visible GPU; per-call physical GPU UUID telemetry was not recorded",
        "required_primary_cells": 96, "validated_cells_total": len(cells),
        "missing_primary_cells": [list(k) for k in missing], "integrity_issues": issues,
        "primary_integrity_issues": primary_issues,
        "protocol_hashes": sorted({m["protocol_sha256"] for m, _ in cells.values()}),
        "run_roots": [str(p.relative_to(input_dir)) for p in configs],
        "recorded_frozen_schemes": sorted({str(m.get("frozen_scheme")) for k, (m, _) in cells.items() if k[-1] == "D"}),
        "recorded_salt_schemes": sorted({str(m.get("salt_scheme")) for k, (m, _) in cells.items() if k[-1] == "B"}),
        "recorded_arm_schemes": {arm: sorted({str(m.get("arm_scheme")) for k, (m, _) in cells.items() if k[-1] == arm}) for arm in ARMS},
        "primary": "Four two-sided seed-paired A-minus-0 mean-pair exponent tests, two datasets by two scales, Holm FWER=.05",
        "exponent": "Minus OLS log(mean pair) on log(n), all four n=64,128,256,512, per support seed",
        "uncertainty": "Six support-seed exponents; ordinary t5 intervals are unadjusted, not simultaneous. Fixed 50 unfiltered queries are not population-wide coverage.",
        "exploratory": "D/B contrasts, sampled pair maxima, base/delete means, per-size log ratios, and quality contrasts; unadjusted seed-t uncertainty only",
        "maxima": "Secondary pair maximum covers only k=32 sampled deletions; not all-deletion maxima or global replacement suprema",
        "quality": "Each seed averages all four sizes; accuracy uses argmax with ties class0; log loss uses true-class probability clipped [1e-12,1-1e-12]. No equivalence claim.",
        "margin": "float64 log clip(p1) minus log clip(p0), clipping [1e-12,1-1e-12] separately for both columns",
        "degeneracy": "Zero influence forbids log fitting, without pseudocount or window deletion. Zero seed variance has no reported t inference.",
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "analysis_sha256": sha(__file__)},
        input_hashes=hashes, cell_statistics=cell_rows, cell_quality=quality_rows,
        pairing_checks=design_checks, per_seed_exponents=exponent_rows,
        exponent_summaries=exp_summary, per_seed_contrasts=contrast_seeds,
        primary_tests=primary, exploratory_contrasts=exploratory,
        exploratory_size_log_ratios=size_ratios, quality_per_seed=quality_seeds,
        exploratory_quality_contrasts=quality_contrasts)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if not args.input.is_dir():
        ap.error("input directory does not exist")
    if args.out.exists():
        ap.error("output directory exists; refusing overwrite")
    result = analyze(args.input)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "analysis.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (args.out / "input_hashes.json").write_text(json.dumps(result["input_hashes"], indent=2, sort_keys=True) + "\n")
    for key, rows in result.items():
        if isinstance(rows, list):
            write_csv(args.out / (key + ".csv"), rows)
    report = ["# Common-query follow-up analysis", "", result["metadata"]["analysis_status"], "",
        "This analysis reads archived predictions only. It fits the fixed four-size window",
        "without pseudocounts or selected omissions. All signed seed contrasts are retained.", "",
        f"Validated cells: {result['metadata']['validated_cells_total']}; required primary cells: 96.",
        f"Requested fresh GPU cells: 192; missing requested GPU cells: {len(result['metadata']['missing_requested_gpu_cells'])}.",
        f"Missing primary cells: {len(result['metadata']['missing_primary_cells'])}.",
        f"Integrity issues: {len(result['metadata']['integrity_issues'])}.", "",
        "## Primary A-minus-0 mean-pair exponent contrasts", "",
        "| Dataset | Scale | Seeds | Mean | SE | t5 95% interval | Raw p | Holm p |",
        "|---|---|---:|---:|---:|---|---:|---:|"]
    def fmt(v):
        return "unavailable" if v is None else f"{v:.6g}"
    for r in result["primary_tests"]:
        report.append(f"| {r['dataset']} | {r['scale']} | {r['n_seed']} | {fmt(r['mean'])} | {fmt(r['se'])} | [{fmt(r['ci95_low'])}, {fmt(r['ci95_high'])}] | {fmt(r['p_two_sided'])} | {fmt(r['p_holm'])} |")
    report += ["", "Intervals are unadjusted, not simultaneous. Queries are fixed and unfiltered.",
        "A positive exponent difference means a steeper decline (or slower increase) with n",
        "in this finite window, not a guarantee or necessarily a better predictor. D/B are",
        "exploratory. D freezes the CPU PreprocessingPipeline and fitted TorchSoftClip state,",
        "not all possible classifier state; this broad intervention does not isolate fingerprints.",
        "B pins the original full-support fingerprint salt. Sampled maxima are not exact maxima.",
        "An incomplete grid is feasibility evidence only; primary-family inference is withheld.",
        "Consult analysis.json and CSVs for every seed, cell, quality measure, pairing check,",
        "missing cell and integrity failure. No missing prediction is imputed."]
    (args.out / "REPORT.md").write_text("\n".join(report) + "\n")
    print(result["metadata"]["analysis_status"])
    print(json.dumps(result["primary_tests"], indent=2))


if __name__ == "__main__":
    main()
