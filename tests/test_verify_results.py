"""Regression cases for scientific equality plus truthful, live provenance.

Fixtures are small synthetic evidence trees, not replacements for the archived
experiment. Full reproduction is separately run on the released evidence.
"""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import verify_results as verifier


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else data.encode())


def write_json(path, data):
    write(path, json.dumps(data, indent=2, allow_nan=False) + "\n")


def minimal_pdf(date):
    """A real one-page PDF with a rectangle and a conventional Info dictionary."""
    drawing = b"0 0 20 20 re f\n"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 100 100] /Contents 4 0 R >>",
        b"<< /Length " + str(len(drawing)).encode() + b" >>\nstream\n" + drawing + b"endstream",
        b"<< /Producer (Synthetic test fixture) /CreationDate (" + date + b") >>",
    ]
    data = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, 1):
        offsets.append(len(data))
        data += str(number).encode() + b" 0 obj\n" + body + b"\nendobj\n"
    xref = len(data)
    data += b"xref\n0 6\n0000000000 65535 f \n"
    data += b"".join(f"{offset:010d} 00000 n \n".encode() for offset in offsets)
    return data + b"trailer\n<< /Size 6 /Root 1 0 R /Info 5 0 R >>\nstartxref\n" + str(xref).encode() + b"\n%%EOF\n"


class RevisionVerificationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.root, self.out, self.bundle = (self.base / name for name in ("code", "out", "bundle"))
        self.gpu = self.root / "followup/common_query/gpu"
        self.evidence = self.gpu / "evidence"
        self.runtime = patch.object(verifier.platform, "python_version", return_value="3.12.14")
        self.runtime.start()
        self.addCleanup(self.runtime.stop)
        write(self.root / "expected_results/result.csv", "estimate\n0.25\n")
        write(self.out / "result.csv", "estimate\n0.25\n")
        for sub, names in verifier.FOLLOWUP_OUTPUTS.items():
            for name in names:
                baseline = self.root / "followup" / sub / ("outputs" if sub == "manuscript_assets" else "") / name
                write(baseline, "unchanged\n")
                write(self.out / sub / name, "unchanged\n")
        for name in verifier.COMMON_QUERY_OUTPUTS:
            write(self.gpu / "analysis" / name, "unchanged\n")
            write(self.out / "common_query" / name, "unchanged\n")
        for name in verifier.COMMON_QUERY_TABLES:
            write(self.root / "writeup/paper/tables" / name, "same scientific table\n")
            write(self.out / "common_query/tables" / name, "same scientific table\n")
        for name in verifier.HISTORICAL_PAPER_FIGURES:
            write(self.root / "writeup/paper/figures" / name, minimal_pdf(b"D:20260921013110+02'00'"))
            write(self.out / name, minimal_pdf(b"D:20260921060610+02'00'"))
        for name in ("fig_histogram_exclusions.pdf", "fig_histogram_exclusions.png"):
            write(self.root / "followup/manuscript_assets/outputs" / name, b"same asset")
            write(self.out / "manuscript_assets" / name, b"same asset")
            if name.endswith(".pdf"):
                write(self.root / "writeup/paper/figures" / name, b"same asset")
        for folder in (self.root / "followup/robustness", self.out / "robustness"):
            np.savez_compressed(folder / "bootstrap_slopes.npz", slopes=np.array([0.25, 0.5]))

        self.raw = self.bundle / "runs/input.json"
        self.call = self.evidence / "gpu-runs/worker0/prediction.npz"
        write(self.raw, "fixed historical evidence\n")
        write(self.call, b"raw prediction evidence")
        write(self.evidence / "SHARD_PLAN.json", "shard plan\n")
        write(self.root / "source.py", "# fixed source\n")
        for path in (self.root / "followup/robustness/analyze.py",
                     self.gpu / "code/analyze_common_query.py",
                     self.gpu / "code/verify_prediction_records.py",
                     self.gpu / "code/verify_gpu_evidence.py"):
            write(path, "# synthetic analysis source\n")

        self.robust_result = self.out / "robustness/results.json"
        self.common_result = self.out / "common_query/analysis.json"
        common_hashes = {
            "worker0/prediction.npz": verifier.sha256(self.call),
            "../SHARD_PLAN.json": verifier.sha256(self.evidence / "SHARD_PLAN.json"),
        }
        for fresh, baseline, source in (
            (self.robust_result, self.root / "followup/robustness/results.json",
             self.root / "followup/robustness/analyze.py"),
            (self.common_result, self.gpu / "analysis/analysis.json",
             self.gpu / "code/analyze_common_query.py"),
        ):
            data = {"metadata": {"python": "3.12.13", "numpy": "2.4.4", "analysis_sha256": verifier.sha256(source)},
                    "scientific_results": {"estimate": 0.25, "n": 6, "valid": True}}
            if fresh == self.common_result:
                data["input_hashes"] = common_hashes
            write_json(baseline, data)
            data = copy.deepcopy(data)
            data["metadata"]["python"] = "3.12.14"
            write_json(fresh, data)

        robust_hashes = {}
        for label, path in (
            ("bundle/runs/input.json", self.raw),
            ("source/source.py", self.root / "source.py"),
            ("analysis/analyze.py", self.root / "followup/robustness/analyze.py"),
        ):
            robust_hashes[label] = {"sha256": verifier.sha256(path), "bytes": path.stat().st_size}
        self.pair_json("robustness/input_hashes.json", robust_hashes)
        self.pair_json("common_query/input_hashes.json", common_hashes)
        self.pair_json("common_query/prediction_record_verification.json", {
            "status": "passed", "input_hashes": {"worker0/prediction.npz": verifier.sha256(self.call)},
            "script_sha256": verifier.sha256(self.gpu / "code/verify_prediction_records.py"),
        })
        self.pair_json("common_query/independent-verification.json", {
            "status": "passed", "input_hashes": {"SHARD_PLAN.json": verifier.sha256(self.evidence / "SHARD_PLAN.json")},
            "verifier_sha256": verifier.sha256(self.gpu / "code/verify_gpu_evidence.py"),
        })
        self.pair_json("evidence_audit/audit.json", {"inputs": [{"path": "runs/input.json", "sha256": verifier.sha256(self.raw)}]})
        self.pair_json("evidence_audit/headline_checks.json", {"inputs": {"runs/input.json": verifier.sha256(self.raw)}})
        self.pair_json("manuscript_assets/asset_provenance.json", {
            "source": "runs/input.json", "sha256": verifier.sha256(self.raw),
        })
        self.table_provenance(self.out / "common_query/tables", self.common_result)
        self.table_provenance(self.root / "writeup/paper/tables", self.gpu / "analysis/analysis.json")

    def pair_json(self, name, data):
        sub, relative = name.split("/", 1)
        baseline = (self.gpu / "analysis" if sub == "common_query" else
                    self.root / "followup" / sub / ("outputs" if sub == "manuscript_assets" else ""))
        write_json(baseline / relative, data)
        write_json(self.out / name, data)

    def table_provenance(self, folder, analysis):
        write_json(folder / verifier.TABLE_PROVENANCE, {
            "analysis_sha256": verifier.sha256(analysis),
            "source": "archived probability-derived analysis; no expected-output substitution",
            "tables": verifier.COMMON_QUERY_TABLES,
        })

    def verify(self):
        return verifier.verify(self.root, self.out, self.bundle)

    def mutate_json(self, path, mutate):
        data = json.loads(path.read_text())
        mutate(data)
        write_json(path, data)

    def test_supported_patch_difference_passes_without_rewriting_any_output(self):
        before = {p: p.read_bytes() for p in self.out.rglob("*") if p.is_file()}
        result = self.verify()
        self.assertEqual(result["runtime_metadata_validated"], "3.12.14")
        self.assertEqual(result["input_hashes_checked_against_actual_files"], 10)
        self.assertEqual(before, {p: p.read_bytes() for p in before})
        self.assertNotEqual(verifier.sha256(self.common_result), verifier.sha256(self.gpu / "analysis/analysis.json"))

    def test_same_patch_version_passes(self):
        with patch.object(verifier.platform, "python_version", return_value="3.12.13"):
            for path in (self.common_result, self.robust_result):
                self.mutate_json(path, lambda d: d["metadata"].update(python="3.12.13"))
            self.table_provenance(self.out / "common_query/tables", self.common_result)
            self.verify()

    def test_changed_scientific_values_fail_in_each_runtime_bearing_result(self):
        for path in (self.robust_result, self.common_result):
            with self.subTest(path=path.name):
                original = path.read_bytes()
                self.mutate_json(path, lambda d: d["scientific_results"].update(estimate=0.250000001))
                with self.assertRaisesRegex(ValueError, "Scientific result or metadata mismatch"):
                    self.verify()
                path.write_bytes(original)

    def test_boolean_to_number_scientific_change_fails(self):
        self.mutate_json(self.common_result, lambda d: d["scientific_results"].update(valid=1))
        with self.assertRaisesRegex(ValueError, "Scientific result or metadata mismatch"):
            self.verify()

    def test_other_environment_metadata_still_fails(self):
        self.mutate_json(self.common_result, lambda d: d["metadata"].update(numpy="99.0"))
        with self.assertRaisesRegex(ValueError, "Scientific result or metadata mismatch"):
            self.verify()

    def test_missing_runtime_field_fails(self):
        self.mutate_json(self.robust_result, lambda d: d["metadata"].pop("python"))
        with self.assertRaisesRegex(ValueError, "runtime provenance"):
            self.verify()

    def test_falsely_reported_runtime_fails(self):
        self.mutate_json(self.robust_result, lambda d: d["metadata"].update(python="3.12.13"))
        with self.assertRaisesRegex(ValueError, "must match the verifier interpreter"):
            self.verify()

    def test_unsupported_or_malformed_runtime_fails(self):
        for version in ("3.13.0", "3.12.14-custom", 31214, None):
            with self.subTest(version=version):
                self.mutate_json(self.robust_result, lambda d: d["metadata"].update(python=version))
                with self.assertRaisesRegex(ValueError, "runtime provenance"):
                    self.verify()

    def test_missing_prediction_evidence_fails_even_with_matching_reports(self):
        self.call.unlink()
        with self.assertRaisesRegex(ValueError, "Missing required file"):
            self.verify()

    def test_corrupt_same_length_input_fails_even_with_matching_reports(self):
        content = self.raw.read_bytes()
        self.raw.write_bytes(b"X" + content[1:])
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            self.verify()

    def test_corrupt_prediction_evidence_fails(self):
        self.call.write_bytes(b"corrupt prediction")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            self.verify()

    def test_rehashing_corrupt_evidence_in_fresh_reports_does_not_bypass_reference(self):
        self.call.write_bytes(b"corrupt prediction")
        forged = verifier.sha256(self.call)
        self.mutate_json(self.common_result, lambda d: d["input_hashes"].update({"worker0/prediction.npz": forged}))
        self.mutate_json(self.out / "common_query/input_hashes.json",
                         lambda d: d.update({"worker0/prediction.npz": forged}))
        self.mutate_json(self.out / "common_query/prediction_record_verification.json",
                         lambda d: d["input_hashes"].update({"worker0/prediction.npz": forged}))
        self.table_provenance(self.out / "common_query/tables", self.common_result)
        with self.assertRaisesRegex(ValueError, "Scientific result or metadata mismatch"):
            self.verify()

    def test_omitting_missing_evidence_from_fresh_hash_maps_does_not_bypass_reference(self):
        self.call.unlink()
        self.mutate_json(self.common_result, lambda d: d["input_hashes"].pop("worker0/prediction.npz"))
        self.mutate_json(self.out / "common_query/input_hashes.json",
                         lambda d: d.pop("worker0/prediction.npz"))
        self.mutate_json(self.out / "common_query/prediction_record_verification.json",
                         lambda d: d["input_hashes"].pop("worker0/prediction.npz"))
        self.table_provenance(self.out / "common_query/tables", self.common_result)
        with self.assertRaisesRegex(ValueError, "Scientific result or metadata mismatch"):
            self.verify()

    def test_missing_reproduced_output_fails(self):
        (self.out / "common_query/primary_tests.csv").unlink()
        with self.assertRaisesRegex(ValueError, "Missing required file"):
            self.verify()

    def test_corrupt_analysis_source_fails(self):
        write(self.gpu / "code/analyze_common_query.py", "# changed source\n")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            self.verify()

    def test_stale_table_provenance_from_other_python_patch_fails(self):
        stale = self.root / "writeup/paper/tables" / verifier.TABLE_PROVENANCE
        (self.out / "common_query/tables" / verifier.TABLE_PROVENANCE).write_bytes(stale.read_bytes())
        with self.assertRaisesRegex(ValueError, "Scientific result or metadata mismatch"):
            self.verify()

    def test_invalid_delivered_table_provenance_fails(self):
        path = self.root / "writeup/paper/tables" / verifier.TABLE_PROVENANCE
        self.mutate_json(path, lambda d: d.update(analysis_sha256="0" * 64))
        with self.assertRaisesRegex(ValueError, "Scientific result or metadata mismatch"):
            self.verify()

    def test_extra_table_provenance_field_is_not_ignored(self):
        path = self.out / "common_query/tables" / verifier.TABLE_PROVENANCE
        self.mutate_json(path, lambda d: d.update(unexpected="ignored?"))
        with self.assertRaisesRegex(ValueError, "Scientific result or metadata mismatch"):
            self.verify()

    def test_changed_historical_science_still_fails(self):
        write(self.out / "result.csv", "estimate\n0.5\n")
        with self.assertRaisesRegex(ValueError, "Output byte mismatch"):
            self.verify()

    def test_changed_bootstrap_array_fails(self):
        np.savez_compressed(self.out / "robustness/bootstrap_slopes.npz", slopes=np.array([0.25, 0.6]))
        with self.assertRaises(AssertionError):
            self.verify()

    def test_figure_timestamp_difference_passes_without_rewriting(self):
        path = self.out / verifier.HISTORICAL_PAPER_FIGURES[0]
        original = path.read_bytes()
        result = self.verify()
        self.assertTrue(result["current_generated_manuscript_figures_match"])
        self.assertEqual(path.read_bytes(), original)

    def test_changed_drawing_in_each_paper_figure_fails(self):
        for name in verifier.HISTORICAL_PAPER_FIGURES:
            with self.subTest(figure=name):
                path = self.out / name
                original = path.read_bytes()
                path.write_bytes(original.replace(b"20 20 re f", b"21 20 re f"))
                with self.assertRaisesRegex(ValueError, "figure mismatch beyond CreationDate"):
                    self.verify()
                path.write_bytes(original)

    def test_missing_paper_figure_fails(self):
        (self.out / verifier.HISTORICAL_PAPER_FIGURES[0]).unlink()
        with self.assertRaisesRegex(ValueError, "Missing required file"):
            self.verify()

    def test_other_figure_metadata_change_fails(self):
        path = self.out / verifier.HISTORICAL_PAPER_FIGURES[0]
        path.write_bytes(path.read_bytes().replace(b"Synthetic test fixture", b"Different test fixture"))
        with self.assertRaisesRegex(ValueError, "figure mismatch beyond CreationDate"):
            self.verify()

    def test_invalid_figure_creation_date_is_rejected(self):
        path = self.out / verifier.HISTORICAL_PAPER_FIGURES[0]
        path.write_bytes(path.read_bytes().replace(b"20260921060610", b"20260931060610"))
        with self.assertRaisesRegex(ValueError, "Invalid figure PDF CreationDate value"):
            self.verify()

    def test_figure_date_outside_referenced_info_is_not_ignored(self):
        path = self.out / verifier.HISTORICAL_PAPER_FIGURES[0]
        path.write_bytes(path.read_bytes().replace(b"/Info 5 0 R", b"/Info 3 0 R"))
        with self.assertRaisesRegex(ValueError, "Invalid figure PDF CreationDate format"):
            self.verify()

    def test_input_path_escape_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "escapes its evidence root"):
            verifier.validate_input_hashes({"../elsewhere": "0" * 64}, self.bundle)

    def test_invalid_input_hash_shape_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Invalid input-hash provenance fields"):
            verifier.validate_input_hashes({"runs/input.json": {"sha256": verifier.sha256(self.raw)}}, self.bundle)

    def test_duplicate_json_metadata_key_is_rejected(self):
        write(self.robust_result, '{"metadata":{},"metadata":{}}')
        with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
            self.verify()


if __name__ == "__main__":
    unittest.main()
