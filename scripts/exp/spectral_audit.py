r"""Compare spectra of trained and shuffled Mitra tensors under layers.*.

For each 2D floating tensor, records its Frobenius norm, largest singular
value, stable rank, and largest-singular-value ratio to the iid matrix
reference (sqrt(m)+sqrt(n))*Fro/sqrt(m*n). Within-tensor shuffling preserves
the value multiset; the script checks Frobenius norms within 1e-4 and
measures the changes in spectra."""
from __future__ import annotations
import argparse, json
import numpy as np


def audit_pair(sd_tr, sd_sh, prefix="layers."):
    rows = []
    for k in sorted(sd_tr):
        v = sd_tr[k]
        if not k.startswith(prefix) or v.ndim != 2 or v.dtype.kind != "f":
            continue
        a, b = np.asarray(v, dtype=np.float64), np.asarray(sd_sh[k], dtype=np.float64)
        fro_a, fro_b = np.linalg.norm(a), np.linalg.norm(b)
        assert abs(fro_a - fro_b) <= 1e-4 * max(fro_a, 1e-12), k
        m, n = a.shape
        edge = (np.sqrt(m) + np.sqrt(n)) * fro_a / np.sqrt(m * n)
        sa = float(np.linalg.svd(a, compute_uv=False)[0])
        sb = float(np.linalg.svd(b, compute_uv=False)[0])
        rows.append(dict(name=k, shape=[m, n], fro=float(fro_a),
                         smax_trained=sa, smax_shuffled=sb,
                         ratio=sa / sb, r_trained=sa / edge, r_shuffled=sb / edge,
                         srank_trained=float((fro_a / sa) ** 2),
                         srank_shuffled=float((fro_b / sb) ** 2)))
    return rows


def _load_tabicl(path):
    import glob, os, torch
    if path == "PRETRAINED":
        path = glob.glob(os.path.expanduser(
            "<HF_CACHE>/hub/models--jingang--TabICL/snapshots/*/"
            "tabicl-classifier-v2-20260212.ckpt"))[0]
    obj = torch.load(path, map_location="cpu", weights_only=False)
    return {k: v.numpy() for k, v in obj["state_dict"].items()
            if hasattr(v, "numpy") and v.dtype.is_floating_point}, path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mitra", "tabicl"], default="mitra")
    ap.add_argument("--shuffled", default=None)
    ap.add_argument("--prefix", default=None,
                    help="tensor-name prefix filter; default: layers. for "
                         "mitra, empty (all 2D floats) for tabicl")
    ap.add_argument("--out", default=None)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    if a.model == "mitra":
        a.shuffled = a.shuffled or "scripts/exp/mitra_shuffled_trunk.safetensors"
        a.prefix = a.prefix if a.prefix is not None else "layers."
        a.out = a.out or "scripts/exp/spectral_audit_mitra.json"
        a.tag = a.tag or "spectral-audit-mitra"
        from huggingface_hub import hf_hub_download
        from safetensors.numpy import load_file
        src = hf_hub_download(repo_id="autogluon/mitra-classifier",
                              filename="model.safetensors")
        sd_tr = load_file(src)
        sd_sh = load_file(a.shuffled)
    else:
        a.shuffled = a.shuffled or "scripts/exp/tabicl_v2_shuffled_full.ckpt"
        a.prefix = a.prefix if a.prefix is not None else ""
        a.out = a.out or "scripts/exp/spectral_audit_tabicl.json"
        a.tag = a.tag or "spectral-audit-tabicl"
        sd_tr, src = _load_tabicl("PRETRAINED")
        sd_sh, _ = _load_tabicl(a.shuffled)
    rows = audit_pair(sd_tr, sd_sh, a.prefix)
    ratios = np.array([r["ratio"] for r in rows])
    summary = dict(
        n_matrices=len(rows),
        frac_trained_above=float((ratios > 1).mean()),
        median_ratio=float(np.median(ratios)),
        ratio_range=[float(ratios.min()), float(ratios.max())],
        median_r_trained=float(np.median([r["r_trained"] for r in rows])),
        median_r_shuffled=float(np.median([r["r_shuffled"] for r in rows])),
        median_srank_trained=float(np.median([r["srank_trained"] for r in rows])),
        median_srank_shuffled=float(np.median([r["srank_shuffled"] for r in rows])),
        sum_log_smax_gap_nats=float(sum(np.log(r["smax_trained"]) - np.log(r["smax_shuffled"]) for r in rows)),
        source=src, shuffled=a.shuffled, prefix=a.prefix)
    out = dict(summary=summary, rows=rows)
    json.dump(out, open(a.out, "w"), indent=1)
    with open(a.out.replace(".json", ".log"), "a") as lf:
        lf.write(f"[{a.tag}] {json.dumps(summary)}\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
