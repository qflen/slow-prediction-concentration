"""Synthetic tests only; these fixtures are not model evidence."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy import stats

import analyze_common_query as a


def fixture(directory, data="higgs", n=64, seed=0, arm="0", shifted_query=False):
    q, k = 50, 32
    # Deliberately negative A-minus-0 probability exponents on HIGGS fixtures.
    alpha = 0.3 + 0.01 * seed
    if arm == "A":
        alpha += (-0.2 + 0.015 * seed) if data == "higgs" else (0.15 + 0.012 * seed)
    amplitude = 0.04 * (n / 64) ** (-alpha)
    p1 = 0.5 + amplitude * np.linspace(-1, 1, k)[:, None] * np.linspace(1, 1.2, q)
    dp = np.stack([1 - p1, p1], axis=-1)
    bp = np.tile([0.6, 0.4], (q, 1))
    rbp = np.repeat(bp[None], k, axis=0)
    fields = dict(X_support=np.arange(n * 2).reshape(n, 2).astype(float),
        y_support=np.arange(n) % 2, support_indices=np.arange(n), support_original_row_ids=np.arange(n),
        X_query=np.arange(q * 2).reshape(q, 2).astype(float) + int(shifted_query),
        y_query=np.arange(q) % 2, query_indices=np.arange(q), query_original_row_ids=np.arange(q) + 10000,
        deletion_indices=np.arange(k), keep_indices=np.array([np.delete(np.arange(n), d) for d in range(k)]),
        base_probabilities=bp, base_margins=a.log_odds(bp), base_repeat_probabilities=bp.copy(), base_repeat_margins=a.log_odds(bp),
        reordered_base_probabilities=rbp, reordered_base_margins=a.log_odds(rbp),
        deletion_probabilities=dp, deletion_margins=a.log_odds(dp))
    root = directory.parent
    root.mkdir(parents=True, exist_ok=True)
    workers = [("higgs", [0,1,2]), ("higgs", [3,4,5]), ("magic", [0,1,2]), ("magic", [3,4,5])]
    plan = {"workers": [dict(worker=i, physical_gpu=i, dataset=d, support_seeds=s,
                             sizes=list(a.SIZES), arms=list(a.ARMS)) for i,(d,s) in enumerate(workers)]}
    (root.parent / "SHARD_PLAN.json").write_text(json.dumps(plan))
    protocol = root / "PROTOCOL.md"
    if not protocol.exists():
        protocol.write_text("Synthetic test fixture, not a model experiment.\n")
    config = dict(protocol_sha256=a.sha(protocol), intended_sizes=list(a.SIZES), intended_seeds=list(a.SEEDS),
        primary_arms=["0", "A"], k=32, n_query=50, classifier_random_state=0,
        precision="torch.float32", device=a.DEVICE, n_estimators=1, margin_clip=[a.EPS,1-a.EPS],
        checkpoint_sha256=a.CHECKPOINT_SHA256, native_threads=1, source_hashes={},package_source_hashes={},
        execution_variant="fresh_cuda_grid_no_cpu_cells",
        environment=dict(torch_deterministic_algorithms=True, cuda=dict(
            selected_logical_device=0, visible_device_count=1, cublas_workspace_config=":4096:8",
            matmul_allow_tf32=False, cudnn_allow_tf32=False, float32_matmul_precision="highest",
            cudnn_benchmark=False, cudnn_deterministic=True, gpu_name="NVIDIA H100 80GB HBM3",
            total_memory_bytes=80000000000, multiprocessor_count=132, cudnn_version=91000,
            compute_capability=[9,0], torch_version="2.9.1+cu128", linked_cuda_version="12.8",
            cuda_visible_devices=root.name.removeprefix("worker"),
            nvidia_smi_gpu_driver_rows=[f"{root.name.removeprefix('worker')}, NVIDIA H100 80GB HBM3, 580.126.09, 81559"])))
    (root / "config.json").write_text(json.dumps(config))
    meta = dict(dataset=data, n=n, seed=seed, arm=arm, cell_status="complete",
                probability_class_order=[0, 1], protocol_sha256=a.sha(protocol),
                settings_sha256=a.canonical_hash(config), constructor_random_state=0,
                support_seed=seed, precision="torch.float32", device=a.DEVICE,
                checkpoint_sha256=a.CHECKPOINT_SHA256, native_threads=1, attempt="attempt-0001", calls=66,
                constructor=dict(device=a.DEVICE, n_estimators=1, random_state=0,
                    inference_precision="torch.float32", ignore_pretraining_limits=True, n_preprocessing_jobs=1,
                    model_path={"checkpoint_sha256": a.CHECKPOINT_SHA256},
                    inference_config={"FINGERPRINT_FEATURE":False} if arm=="A" else None))
    directory.mkdir(parents=True)
    attempt = directory / "attempt-0001"
    attempt.mkdir()
    names = ["base", "base_repeat"] + [f"{kind}_{j:02d}" for j in range(32) for kind in ("reordered_base", "delete")]
    (attempt / "calls.jsonl").write_text("\n".join(json.dumps(dict(call=name, call_status="complete", fitted_n_estimators=1, fitted_devices=["cuda:0"])) for name in names) + "\n")
    np.savez_compressed(directory / "cell.npz", **fields)
    meta["cell_npz_sha256"] = a.sha(directory / "cell.npz")
    (directory / "metadata.json").write_text(json.dumps(meta))
    return meta, fields


class CommonQueryTests(unittest.TestCase):
    def test_documented_public_protocol_pair(self):
        a.validate_protocol_digest("a" * 64, "a" * 64)
        a.validate_protocol_digest(
            "362051858a657701a1a85b307a4e81bf4359e1efcd54c7fe0e086591498fb6dd",
            "f6ca993c40d60b1aea16170a56dabce1f1fcf2015a7b9c20af43763be03c3512")

    def test_other_protocol_substitutions_rejected(self):
        original = "362051858a657701a1a85b307a4e81bf4359e1efcd54c7fe0e086591498fb6dd"
        cleaned = "f6ca993c40d60b1aea16170a56dabce1f1fcf2015a7b9c20af43763be03c3512"
        for recorded, distributed in [(original, "0" * 64), ("0" * 64, cleaned), (cleaned, original)]:
            with self.assertRaisesRegex(ValueError, "protocol hash mismatch"):
                a.validate_protocol_digest(recorded, distributed)

    def test_modified_protocol_file_withholds_cells(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root / "worker0" / "cell")
            (root / "worker0" / "PROTOCOL.md").write_text("Changed scientific protocol.\n")
            result = a.analyze(root)
            self.assertEqual(result["metadata"]["validated_cells_total"], 0)
            self.assertEqual(result["metadata"]["primary_inference_status"],
                             "withheld_incomplete_or_invalid_primary_grid")
            self.assertTrue(any("protocol hash mismatch" in str(x)
                                for x in result["metadata"]["integrity_issues"]))

    def test_sorted_pair_statistic_matches_all_distinct_pairs(self):
        x = np.random.default_rng(93).normal(size=(32, 50))
        direct = np.mean([np.abs(x[i] - x[j]).mean() for i in range(32) for j in range(i + 1, 32)])
        self.assertAlmostEqual(a.mean_pair(x), direct, places=14)
        self.assertAlmostEqual(a.sampled_pair_max(x), np.mean(x.max(axis=0) - x.min(axis=0)), places=14)

    def test_exponent_sign_and_no_selected_window_or_pseudocount(self):
        values = 3 * np.array(a.SIZES, float) ** 0.23
        self.assertAlmostEqual(a.exponent(a.SIZES, values), -0.23, places=14)
        with self.assertRaisesRegex(ValueError, "complete"):
            a.exponent([64, 128, 256], values[:3])
        values[-1] = 0
        with self.assertRaisesRegex(ValueError, "positive"):
            a.exponent(a.SIZES, values)

    def test_holm_is_four_test_family_and_order_invariant(self):
        np.testing.assert_allclose(a.holm([0.04, 0.001, 0.1, 0.02]), [0.08, 0.004, 0.1, 0.06])
        with self.assertRaises(ValueError):
            a.holm([0.001, 0.02])

    def test_seed_t_interval_uses_df5_and_preserves_negative_effect(self):
        x = np.array([-0.2, -0.19, -0.18, -0.17, -0.16, -0.15])
        r = a.estimate(x)
        self.assertEqual(r["df"], 5)
        self.assertLess(r["mean"], 0)
        self.assertAlmostEqual(r["t"], stats.ttest_1samp(x, 0).statistic, places=12)
        self.assertAlmostEqual(r["p_two_sided"], stats.ttest_1samp(x, 0).pvalue, places=14)
        expected = x.mean() + stats.t.ppf(0.975, 5) * x.std(ddof=1) / np.sqrt(6)
        self.assertAlmostEqual(r["ci95_high"], expected, places=14)

    def test_incomplete_archive_withholds_all_primary_tests(self):
        with tempfile.TemporaryDirectory(prefix="synthetic-common-query-") as tmp:
            p = Path(tmp)
            fixture(p / "worker0" / "only_shipped")
            fixture(p / "worker0" / "only_off", arm="A")
            result = a.analyze(p)
            self.assertEqual(len(result["metadata"]["missing_primary_cells"]), 94)
            self.assertEqual(len(result["primary_tests"]), 4)
            self.assertTrue(all(r["p_holm"] is None and r["p_two_sided"] is None for r in result["primary_tests"]))

    def test_changed_common_query_and_missing_deletion_are_rejected(self):
        with tempfile.TemporaryDirectory(prefix="synthetic-common-query-") as tmp:
            p = Path(tmp)
            fixture(p / "worker0" / "shipped")
            meta, arrays = fixture(p / "worker0" / "off", arm="A", shifted_query=True)
            result = a.analyze(p)
            self.assertTrue(any("query mismatch" in i["issue"] for i in result["metadata"]["integrity_issues"]))
            arrays["deletion_probabilities"] = arrays["deletion_probabilities"][:-1]
            with self.assertRaisesRegex(ValueError, "wrong deletion_probabilities shape"):
                a.validate_cell(meta, arrays)

    def test_full_archive_retains_all_six_signed_exponents_and_four_tests(self):
        with tempfile.TemporaryDirectory(prefix="synthetic-common-query-") as tmp:
            p = Path(tmp)
            for data in a.DATASETS:
                for n in a.SIZES:
                    for seed in a.SEEDS:
                        for arm in a.ARMS:
                            worker = (0 if data == "higgs" else 2) + (seed >= 3)
                            fixture(p / f"worker{worker}" / f"{n}_{seed}_{arm}", data, n, seed, arm)
            result = a.analyze(p)
            self.assertEqual(result["metadata"]["primary_inference_status"], "complete_primary_grid")
            self.assertEqual(result["metadata"]["analysis_status"], "complete_requested_gpu_grid")
            self.assertEqual(len(result["metadata"]["missing_requested_gpu_cells"]), 0)
            self.assertEqual(result["metadata"]["validated_cells_total"], 192)
            self.assertEqual(len(result["metadata"]["integrity_issues"]), 0)
            row = next(r for r in result["primary_tests"] if r["dataset"] == "higgs" and r["scale"] == "probability")
            self.assertAlmostEqual(row["mean"], -0.1625, places=12)
            self.assertLess(row["t"], 0)
            self.assertEqual(row["n_seed"], 6)
            self.assertTrue(all(r["p_holm"] is not None for r in result["primary_tests"]))
            vals = [r for r in result["per_seed_contrasts"] if r["role"] == "primary"]
            self.assertEqual(len(vals), 24)
            self.assertTrue(all(r["exponent_difference"] < 0 for r in vals if r["dataset"] == "higgs"))

    def test_prediction_hash_mismatch_is_not_silently_analyzed(self):
        with tempfile.TemporaryDirectory(prefix="synthetic-common-query-") as tmp:
            p = Path(tmp)
            fixture(p / "worker0" / "shipped")
            with (p / "worker0" / "shipped" / "cell.npz").open("ab") as f:
                f.write(b"corruption-test")
            result = a.analyze(p)
            self.assertEqual(result["metadata"]["validated_cells_total"], 0)
            self.assertTrue(any("archive hash" in i["issue"] for i in result["metadata"]["integrity_issues"]))
        with tempfile.TemporaryDirectory(prefix="synthetic-common-query-") as tmp:
            p = Path(tmp)
            fixture(p / "worker0" / "shipped")
            config = json.loads((p / "worker0" / "config.json").read_text())
            config["environment"]["cuda"]["matmul_allow_tf32"] = True
            with self.assertRaisesRegex(ValueError, "matmul_allow_tf32"):
                a.validate_cuda(config)
            ledger = p / "worker0" / "shipped" / "attempt-0001" / "calls.jsonl"
            rows = [json.loads(line) for line in ledger.read_text().splitlines()]
            rows[0]["fitted_devices"] = ["cpu"]
            ledger.write_text("\n".join(json.dumps(row) for row in rows)+"\n")
            result = a.analyze(p)
            self.assertEqual(result["metadata"]["validated_cells_total"], 0)
            self.assertTrue(any("CPU" in i["issue"] for i in result["metadata"]["integrity_issues"]))


if __name__ == "__main__":
    unittest.main()
