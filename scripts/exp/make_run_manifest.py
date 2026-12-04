r"""Collect experiment outputs in runs/<stamp>_<tag>/ directories.

Copies configurations, seed lists, per-cell metrics, and available logs,
and records the producing script and git revision. Repeated calls with
the same JSON hash and tag refresh the same directory.

    make_run_manifest.py --json RESULT.json --tag TAG --script RUNNER.py"""
from __future__ import annotations
import argparse, datetime, hashlib, json, os, pathlib, shutil, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]

def sha256(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--script", required=True, help="runner that produced the JSON")
    ap.add_argument("--note", default="")
    ap.add_argument("--extra", nargs="*", default=[], help="k=v config extras")
    a = ap.parse_args()

    jp = pathlib.Path(a.json).resolve()
    sp = pathlib.Path(a.script).resolve()
    rows = json.load(open(jp))
    lp = jp.with_suffix(".log")

    mtime = datetime.datetime.fromtimestamp(jp.stat().st_mtime)
    stamp = mtime.strftime("%Y-%m-%dT%H%M")
    run_dir = ROOT / "runs" / f"{stamp}_{a.tag}"
    run_dir.mkdir(parents=True, exist_ok=True)

    git_sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT,
                           capture_output=True, text=True).stdout.strip().splitlines()
    if not git_sha and os.environ.get("TICP_GIT_SHA"):
        # On the cloud platform instance the code is a
        # git archive of a checkout commit, not a checkout, so the queue exports the
        # archived commit's SHA and the manifest records that provenance explicitly.
        git_sha = os.environ["TICP_GIT_SHA"]
        dirty = [f"git archive of {git_sha[:12]} (no working tree; the cloud platform instance, the 2026-09 registrations)"]

    cells = rows if isinstance(rows, list) else [rows]
    cfg = {
        "tag": a.tag,
        "dataset": sorted({c.get("dataset", "?") for c in cells if isinstance(c, dict)}),
        "n_values": sorted({c["n"] for c in cells if isinstance(c, dict) and "n" in c}),
        "seeds": sorted({c["seed"] for c in cells if isinstance(c, dict) and "seed" in c}),
        "k": sorted({c["k"] for c in cells if isinstance(c, dict) and "k" in c}),
        "n_query": sorted({c["n_query"] for c in cells if isinstance(c, dict) and "n_query" in c}),
        "note": a.note,
    }
    for kv in a.extra:
        k, _, v = kv.partition("=")
        cfg[k] = v

    prov = {
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "result_mtime": mtime.isoformat(timespec="seconds"),
        "git_sha": git_sha,
        "git_dirty": dirty,
        "source_json": str(jp.relative_to(ROOT)),
        "source_json_sha256": sha256(jp),
        "runner_script": str(sp.relative_to(ROOT)),
        "runner_script_sha256": sha256(sp),
    }

    json.dump(cfg, open(run_dir / "config.json", "w"), indent=2)
    json.dump(cells, open(run_dir / "metrics.json", "w"), indent=2)
    json.dump(prov, open(run_dir / "provenance.json", "w"), indent=2)
    if lp.exists():
        shutil.copy(lp, run_dir / "log.txt")
    print(f"{run_dir.relative_to(ROOT)}  cells={len(cells)}  sha={git_sha[:8]}")

if __name__ == "__main__":
    main()
