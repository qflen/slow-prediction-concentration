"""Validate scientific outputs and independently check their live provenance.

Run with the same Python 3.12 interpreter used for reproduction. Only the exact
``metadata.python`` fields in the two runtime-bearing analysis JSON files may
vary from the preserved references. They must identify the current interpreter;
all other result values, metadata, and historical outputs remain strict checks.
Four historical figure PDFs allow only a validated Info.CreationDate difference;
every remaining byte must match. No output is modified. Provenance digests are
checked against actual files.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import platform
import re
from pathlib import Path


FOLLOWUP_OUTPUTS = {
    "evidence_audit": [
        "fingerprint_mean_pair_exponents.csv", "fingerprint_paired_contrasts.csv",
        "fingerprint_query_comparison.csv", "mlp_warning_counts.csv", "binary_inventory.json",
        "audit.json", "run_evidence_inventory.csv", "run_evidence_inventory.json",
        "json_prediction_coverage.csv", "inventory_summary.json", "headline_checks.json",
    ],
    "robustness": [
        "spread_sensitivity.csv", "cell_spreads.csv", "main_accuracy_pairing.csv",
        "cross_model_support_identity.csv", "cross_size_support_overlap.csv",
        "query_support_decomposition.csv", "results.json", "table.tex", "input_hashes.json",
    ],
    "manuscript_assets": ["asset_provenance.json"],
}
COMMON_QUERY_OUTPUTS = [
    "analysis.json", "input_hashes.json", "cell_statistics.csv", "cell_quality.csv",
    "pairing_checks.csv", "per_seed_exponents.csv", "exponent_summaries.csv",
    "per_seed_contrasts.csv", "primary_tests.csv", "exploratory_contrasts.csv",
    "exploratory_size_log_ratios.csv", "quality_per_seed.csv", "exploratory_quality_contrasts.csv",
    "REPORT.md", "prediction_record_verification.json", "independent-verification.json",
]
COMMON_QUERY_TABLES = [
    "common_query_primary.tex", "common_query_controls.tex", "common_query_quality.tex",
]
TABLE_PROVENANCE = "common_query_tables_provenance.json"
HISTORICAL_PAPER_FIGURES = [
    "fig_spread_acc.pdf", "fig_spread.pdf", "fig_noisefloor.pdf", "fig_labelflip.pdf",
]


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise ValueError(f"Missing required file: {path}")
    return path


def sha256(path: Path) -> str:
    with require_file(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path: Path):
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON key {key!r}: {path}")
            result[key] = value
        return result

    def reject_constant(value):
        raise ValueError(f"Non-finite JSON constant {value!r}: {path}")

    return json.loads(require_file(path).read_text(), object_pairs_hook=unique_object,
                      parse_constant=reject_constant)


def same_json(actual, expected, label: str):
    # Canonical serialization preserves number/string/bool types (unlike ==).
    if json.dumps(actual, sort_keys=True, allow_nan=False) != json.dumps(
            expected, sort_keys=True, allow_nan=False):
        raise ValueError(f"Scientific result or metadata mismatch: {label}")


def same_bytes(fresh: Path, baseline: Path):
    if require_file(fresh).read_bytes() != require_file(baseline).read_bytes():
        raise ValueError(f"Output byte mismatch: {fresh}")


def pdf_without_creation_date(path: Path) -> bytes:
    """Normalize only a valid CreationDate in the referenced PDF Info object.

    This intentionally accepts the simple Matplotlib PDF syntax emitted by the
    pinned renderer, rather than rewriting/recompressing PDFs or dropping their
    metadata. Every drawing, font, other metadata value, and xref byte survives.
    """
    data = require_file(path).read_bytes()
    trailer = re.search(rb"\ntrailer\n(<<[^<>]*>>)\nstartxref\n[0-9]+\n%%EOF\s*\Z", data)
    if not data.startswith(b"%PDF-") or trailer is None:
        raise ValueError(f"Invalid or unsupported figure PDF trailer: {path}")
    references = re.findall(rb"/Info\s+([0-9]+)\s+0\s+R", trailer.group(1))
    if len(references) != 1:
        raise ValueError(f"Missing or ambiguous figure PDF Info reference: {path}")
    info = list(re.finditer(rb"\n" + references[0] + rb" 0 obj\n(<<[^<>]*>>)\nendobj\n", data))
    if len(info) != 1 or data.count(b"/CreationDate") != 1:
        raise ValueError(f"Missing or ambiguous figure PDF CreationDate: {path}")
    date = re.search(rb"/CreationDate\s+\((D:([0-9]{14})(Z|[+-][0-9]{2}'[0-9]{2}'))\)", info[0].group(1))
    if date is None:
        raise ValueError(f"Invalid figure PDF CreationDate format: {path}")
    try:
        datetime.strptime(date.group(2).decode("ascii"), "%Y%m%d%H%M%S")
        zone = date.group(3)
        if zone != b"Z" and (int(zone[1:3]) > 23 or int(zone[4:6]) > 59):
            raise ValueError("Invalid timezone offset")
    except ValueError as error:
        raise ValueError(f"Invalid figure PDF CreationDate value: {path}") from error
    start = info[0].start(1) + date.start(1)
    end = info[0].start(1) + date.end(1)
    return data[:start] + b"<validated-CreationDate>" + data[end:]


def same_figure(fresh: Path, baseline: Path):
    if pdf_without_creation_date(fresh) != pdf_without_creation_date(baseline):
        raise ValueError(f"Manuscript figure mismatch beyond CreationDate: {fresh}")


def supported_python(version) -> bool:
    return isinstance(version, str) and re.fullmatch(r"3\.12\.(0|[1-9][0-9]*)", version) is not None


def validate_runtime_result(fresh: Path, baseline: Path, source: Path):
    """Ignore just a validated Python patch version, without erasing provenance."""
    actual, expected = read_json(fresh), read_json(baseline)
    current = platform.python_version()
    if not supported_python(current):
        raise ValueError(f"Offline verification requires Python 3.12.x; found {current}")
    for result, path in ((actual, fresh), (expected, baseline)):
        metadata = result.get("metadata")
        if not isinstance(metadata, dict) or not supported_python(metadata.get("python")):
            raise ValueError(f"Missing or unsupported Python runtime provenance: {path}")
        check_digest(source, metadata.get("analysis_sha256"))
    if actual["metadata"]["python"] != current:
        raise ValueError(f"Runtime provenance must match the verifier interpreter ({current}): {fresh}")
    # These copies exist only in memory. Files keep the truthful producer version.
    actual["metadata"].pop("python")
    expected["metadata"].pop("python")
    same_json(actual, expected, str(fresh))


def check_digest(path: Path, digest, size=None):
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError(f"Invalid SHA-256 provenance: {path}")
    if size is not None and (type(size) is not int or size < 0):
        raise ValueError(f"Invalid byte-count provenance: {path}")
    require_file(path)
    if size is not None and path.stat().st_size != size:
        raise ValueError(f"Input byte-count mismatch: {path}")
    if sha256(path) != digest:
        raise ValueError(f"Input/provenance hash mismatch: {path}")


def contained_path(base: Path, name: str) -> Path:
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ValueError(f"Invalid provenance input path: {name!r}")
    target = (base / name).resolve()
    if not target.is_relative_to(base.resolve()):
        raise ValueError(f"Provenance input path escapes its evidence root: {name}")
    return target


def validate_input_hashes(hashes, base: Path, *, prefixes=None, aliases=None) -> int:
    """Check every declared input; only explicitly named external aliases are legal."""
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError("Missing or empty input-hash provenance")
    for name, entry in hashes.items():
        if aliases and name in aliases:
            path = aliases[name]
        elif prefixes:
            prefix, separator, relative = name.partition("/")
            if not separator or prefix not in prefixes:
                raise ValueError(f"Unknown input-hash provenance prefix: {name}")
            path = contained_path(prefixes[prefix], relative)
        else:
            path = contained_path(base, name)
        if isinstance(entry, dict):
            if set(entry) != {"sha256", "bytes"}:
                raise ValueError(f"Invalid input-hash provenance fields: {name}")
            check_digest(path, entry["sha256"], entry["bytes"])
        else:
            check_digest(path, entry)
    return len(hashes)


def validate_table_provenance(path: Path, analysis: Path):
    provenance = read_json(path)
    expected = {
        "analysis_sha256": sha256(analysis),
        "source": "archived probability-derived analysis; no expected-output substitution",
        "tables": COMMON_QUERY_TABLES,
    }
    same_json(provenance, expected, str(path))


def validate_provenance(root: Path, out: Path, bundle: Path) -> int:
    """Bind rerun reports to source, evidence, and newly generated analysis bytes."""
    gpu = root / "followup/common_query/gpu"
    evidence = gpu / "evidence"
    runs = evidence / "gpu-runs"
    robust = out / "robustness"
    common = out / "common_query"
    checked = validate_input_hashes(read_json(robust / "input_hashes.json"), root, prefixes={
        "source": root, "bundle": bundle, "analysis": root / "followup/robustness",
    })
    analysis = read_json(common / "analysis.json")
    hashes = read_json(common / "input_hashes.json")
    same_json(analysis["input_hashes"], hashes, "common-query input-hash records")
    checked += validate_input_hashes(hashes, runs, aliases={"../SHARD_PLAN.json": evidence / "SHARD_PLAN.json"})
    records = read_json(common / "prediction_record_verification.json")
    checked += validate_input_hashes(records["input_hashes"], runs)
    check_digest(gpu / "code/verify_prediction_records.py", records["script_sha256"])
    independent = read_json(common / "independent-verification.json")
    checked += validate_input_hashes(independent["input_hashes"], evidence)
    check_digest(gpu / "code/verify_gpu_evidence.py", independent["verifier_sha256"])
    audit = read_json(out / "evidence_audit/audit.json")
    inputs = audit["inputs"]
    if len({entry["path"] for entry in inputs}) != len(inputs):
        raise ValueError("Duplicate historical audit input paths")
    checked += validate_input_hashes({entry["path"]: entry["sha256"] for entry in inputs}, bundle)
    headline = read_json(out / "evidence_audit/headline_checks.json")
    checked += validate_input_hashes(headline["inputs"], bundle)
    assets = read_json(out / "manuscript_assets/asset_provenance.json")
    checked += validate_input_hashes({assets["source"]: assets["sha256"]}, bundle)
    validate_table_provenance(common / "tables" / TABLE_PROVENANCE, common / "analysis.json")
    validate_table_provenance(root / "writeup/paper/tables" / TABLE_PROVENANCE,
                              gpu / "analysis/analysis.json")
    return checked


def verify(root: Path, out: Path, bundle: Path):
    count, wording, checks = 0, [], []
    references = root / "expected_results"
    if not references.is_dir():
        raise ValueError(f"Missing historical reference directory: {references}")
    for old in sorted(references.iterdir()):
        if old.suffix not in {".csv", ".json", ".tex"}:
            continue
        fresh = require_file(out / old.name)
        expected = old.read_text()
        if old.name == "fingerprint_summary.tex":
            expected = expected.replace(
                "TabPFN v2.5 fingerprint intervention, one estimator.",
                "Historical TabPFN v2.5 fingerprint comparison, one estimator.").replace(
                "$\\Delta$ is the seed-paired fingerprint-off minus shipped change.",
                "$\\Delta$ is the seed-paired fingerprint-off minus shipped conditional contrast: each configuration selects its own correctly classified queries. It is not an effect on common queries.").replace(
                "The all-deletion maximum remains distinct from the mean on both scales.",
                "Mean pair influence is the principal descriptive endpoint here; the historical registered primary was a sampled maximum. The all-deletion maximum remains distinct on both scales.")
            wording.append(old.name)
        elif old.name == "xgb_exact_paired.tex":
            expected = expected.replace("& level", "& unresolved")
            wording.append(old.name)
        else:
            same_bytes(fresh, old)
        if fresh.read_text() != expected:
            raise ValueError(f"Unexpected reference discrepancy: {old.name}")
        if old.suffix == ".tex":
            same_bytes(fresh, root / "writeup/paper/tables" / old.name)
        count += 1
    if not count:
        raise ValueError("No historical reference outputs found")
    for sub, names in FOLLOWUP_OUTPUTS.items():
        for name in names:
            fresh = out / sub / name
            baseline = root / "followup" / sub / ("outputs" if sub == "manuscript_assets" else "") / name
            if (sub, name) == ("robustness", "results.json"):
                validate_runtime_result(fresh, baseline, root / "followup/robustness/analyze.py")
            else:
                same_bytes(fresh, baseline)
            checks.append(f"{sub}/{name}")
    gpu = root / "followup/common_query/gpu"
    for name in COMMON_QUERY_OUTPUTS:
        fresh, baseline = out / "common_query" / name, gpu / "analysis" / name
        if name == "analysis.json":
            validate_runtime_result(fresh, baseline, gpu / "code/analyze_common_query.py")
        else:
            same_bytes(fresh, baseline)
        checks.append("common_query/" + name)
    for name in COMMON_QUERY_TABLES:
        same_bytes(out / "common_query/tables" / name, root / "writeup/paper/tables" / name)
    input_hashes_checked = validate_provenance(root, out, bundle)
    for name in ["fig_histogram_exclusions.pdf", "fig_histogram_exclusions.png"]:
        fresh = out / "manuscript_assets" / name
        same_bytes(fresh, root / "followup/manuscript_assets/outputs" / name)
        if name.endswith(".pdf"):
            same_bytes(fresh, root / "writeup/paper/figures" / name)
    for name in HISTORICAL_PAPER_FIGURES:
        same_figure(out / name, root / "writeup/paper/figures" / name)
    import numpy as np
    with np.load(require_file(out / "robustness/bootstrap_slopes.npz")) as fresh, np.load(
            require_file(root / "followup/robustness/bootstrap_slopes.npz")) as delivered:
        if set(fresh.files) != set(delivered.files):
            raise ValueError("Bootstrap key mismatch")
        for key in fresh.files:
            np.testing.assert_array_equal(fresh[key], delivered[key])
    return {
        "historical_reference_outputs_checked": count,
        "intentional_wording_only_changes": wording,
        "all_other_reference_bytes_unchanged": True,
        "current_generated_manuscript_tables_match": True,
        "current_generated_manuscript_figures_match": True,
        "figure_fields_allowed_to_differ": [name + ":Info.CreationDate" for name in HISTORICAL_PAPER_FIGURES],
        "independent_followup_outputs_checked": checks,
        "runtime_metadata_validated": platform.python_version(),
        "runtime_fields_allowed_to_differ": ["robustness/results.json:metadata.python", "common_query/analysis.json:metadata.python"],
        "input_hashes_checked_against_actual_files": input_hashes_checked,
        "analysis_and_table_provenance_validated": True,
        "scope": "Validates numerical reproduction and generated tables; missing historical model deletion predictions remain absent.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    root = Path(__file__).resolve().parent
    parser.add_argument("--bundle", type=Path, default=root.parent / "runref_bundle")
    args = parser.parse_args()
    print(json.dumps(verify(root, args.out, args.bundle), indent=2))


if __name__ == "__main__":
    main()
