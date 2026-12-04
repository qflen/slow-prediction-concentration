#!/usr/bin/env python3
"""Independent record-level checks after completion; no model calls/imports.

Checks actual per-call archives against assembled cells and verifies diagnostic
fingerprint/CPU-transform equalities directly from retained arrays, not only
the runner's summary. Does not import the main analysis implementation.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    total_calls, cell_count, diagnostic_rows = 0, 0, []
    hashes = {}
    for path in sorted(a.runs.rglob("cell.npz")):
        meta = json.loads(path.with_name("metadata.json").read_text())
        assert meta["cell_status"] == "complete"
        assert sha(path) == meta["cell_npz_sha256"]
        attempt = path.parent / meta["attempt"]
        calls_file = attempt / "calls.jsonl"
        diagnostics_file = attempt / "diagnostics.json"
        for f in (path, path.with_name("metadata.json"), calls_file, diagnostics_file):
            hashes[str(f.relative_to(a.runs))] = sha(f)
        ledger = [json.loads(line) for line in calls_file.read_text().splitlines()]
        diagnostics = json.loads(diagnostics_file.read_text())
        assert len(ledger) == 66 and len(diagnostics) == 32
        with np.load(path, allow_pickle=False) as z:
            cell = {k: z[k] for k in z.files}
        diag = meta["n"] == 256 and meta["seed"] == 0
        call_arrays = {}
        for call in ledger:
            cp = attempt / call["prediction_file"]
            assert call["call_status"] == "complete" and sha(cp) == call["sha256"]
            hashes[str(cp.relative_to(a.runs))] = sha(cp)
            with np.load(cp, allow_pickle=False) as z:
                v = {k: z[k] for k in z.files}
            label = call["call"]
            if label in ("base", "base_repeat"):
                probabilities = cell[label + "_probabilities"]
                margins = cell[label + "_margins"]
            else:
                prefix, j = label.rsplit("_", 1)
                prefix = "deletion" if prefix == "delete" else prefix
                probabilities = cell[prefix + "_probabilities"][int(j)]
                margins = cell[prefix + "_margins"][int(j)]
            assert np.array_equal(probabilities, v["probabilities"])
            assert np.array_equal(margins, v["margins"])
            clipped = np.clip(probabilities.astype(float), 1e-12, 1-1e-12)
            assert int(np.count_nonzero(probabilities.astype(float) != clipped)) == call["clipped_values"]
            assert np.allclose(margins, np.log(clipped[:, 1])-np.log(clipped[:, 0]), atol=2e-10, rtol=2e-10)
            if diag:
                call_arrays[label] = v
            total_calls += 1
        if diag:
            base = call_arrays["base"]
            retained_fraction, query_equal, cpu_equal = [], [], []
            for j, keep in enumerate(cell["keep_indices"]):
                deleted = call_arrays[f"delete_{j:02d}"]
                d = diagnostics[j]
                got_cpu = np.array_equal(base["cpu_pipeline_support_0"][keep], deleted["cpu_pipeline_support_0"])
                got_query_cpu = np.array_equal(base["cpu_pipeline_transform_1"], deleted["cpu_pipeline_transform_1"])
                assert got_cpu == d["retained_cpu_output_exact"]
                assert got_query_cpu == d["query_cpu_output_exact"]
                cpu_equal.append(bool(got_cpu))
                if meta["arm"] == "A":
                    assert not any(k.startswith("fingerprint_values_") for k in deleted)
                    assert d["fingerprint_feature_absent"]
                else:
                    frac = float(np.mean(np.all(base["fingerprint_values_0"][keep] == deleted["fingerprint_values_0"], axis=1)))
                    qe = np.array_equal(base["fingerprint_values_1"], deleted["fingerprint_values_1"])
                    assert frac == d["retained_fingerprint_equal_original"]
                    assert qe == d["query_fingerprint_exact_original"]
                    retained_fraction.append(frac)
                    query_equal.append(bool(qe))
                    if meta["arm"] == "D":
                        assert frac == 1 and qe and got_cpu and got_query_cpu
                    if meta["arm"] == "B":
                        assert d["salt_original"] == d["salt_deleted"] == d["salt_reordered"]
            diagnostic_rows.append(dict(dataset=meta["dataset"], arm=meta["arm"], n=256, seed=0,
                deletions=32, feature_absent=meta["arm"] == "A",
                retained_fingerprint_equal_fraction_min=min(retained_fraction) if retained_fraction else None,
                retained_fingerprint_equal_fraction_max=max(retained_fraction) if retained_fraction else None,
                query_fingerprint_equal_deletions=sum(query_equal), retained_cpu_exact_deletions=sum(cpu_equal)))
        cell_count += 1
    assert cell_count == 192 and total_calls == 12672 and len(diagnostic_rows) == 8
    out = dict(status="pass", cells=cell_count, verified_call_archives=total_calls,
               diagnostic_cells=diagnostic_rows, input_hashes=hashes,
               script_sha256=sha(Path(__file__)))
    a.out.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k:v for k,v in out.items() if k != "input_hashes"}, indent=2))


if __name__ == "__main__":
    main()
