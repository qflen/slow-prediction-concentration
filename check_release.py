#!/usr/bin/env python3
"""Check release hashes and, with private terms supplied, scan review anonymity."""

from __future__ import annotations
import argparse, hashlib, json, re, subprocess, tempfile, zipfile
from pathlib import Path

TEXT_SUFFIXES = {
    ".txt",
    ".md",
    ".py",
    ".sh",
    ".json",
    ".toml",
    ".csv",
    ".tex",
    ".bib",
    ".sty",
    ".bst",
    ".log",
    ".out",
    ".yaml",
    ".yml",
    ".cfg",
    ".ini",
    ".mplstyle",
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def identity_pattern(path):
    terms = [
        s.strip()
        for s in Path(path).read_text().splitlines()
        if s.strip() and not s.lstrip().startswith("#")
    ]
    if not terms:
        raise ValueError("The private identity list is empty; anonymity cannot be checked.")
    return re.compile("|".join(re.escape(s) for s in terms), re.I)


def hash_check(root):
    root = Path(root).resolve()
    manifest = root / "SHA256SUMS"
    if not manifest.is_file():
        raise ValueError(f"Missing SHA256SUMS: {root}")
    count = 0
    for line in manifest.read_text().splitlines():
        expected, name = line.split("  ", 1)
        p = (root / name).resolve()
        if root not in p.parents:
            raise ValueError("Hash manifest path escapes release")
        if not p.is_file() or digest(p) != expected:
            raise ValueError(f"Hash mismatch or missing file: {name}")
        count += 1
    return count


def scan(target, pattern):
    hits = []
    count = 0

    def check_text(name, data):
        nonlocal count
        if pattern.search(name):
            hits.append(name + " [filename]")
        p = Path(name)
        if p.suffix.lower() == ".pdf":
            with tempfile.TemporaryDirectory() as td:
                q = Path(td) / "document.pdf"
                q.write_bytes(data)
                text = subprocess.run(
                    ["pdftotext", str(q), "-"], check=True, capture_output=True
                ).stdout.decode("utf8", "replace")
                text += "\n" + subprocess.run(
                    ["pdfinfo", str(q)], check=True, capture_output=True
                ).stdout.decode("utf8", "replace")
                if pattern.search(text):
                    hits.append(name + " [PDF text or metadata]")
                count += 1
        elif p.suffix.lower() in TEXT_SUFFIXES or p.name in ["LICENSE", "SHA256SUMS", ".gitignore"]:
            text = data.decode("utf8", "replace")
            count += 1
            if pattern.search(text):
                hits.append(name + " [text]")
            if re.search(r"/(?:Users|home)/[A-Za-z0-9_.-]+", text):
                hits.append(name + " [personal absolute path]")

    target = Path(target)
    if target.suffix == ".zip":
        with zipfile.ZipFile(target) as z:
            for info in z.infolist():
                if info.is_dir():
                    continue
                if Path(info.filename).is_absolute() or ".." in Path(info.filename).parts:
                    raise ValueError("Unsafe archive path")
                check_text(info.filename, z.read(info))
    elif target.is_dir():
        for p in sorted(target.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                check_text(str(p.relative_to(target)), p.read_bytes())
    else:
        check_text(target.name, target.read_bytes())
    return {
        "target": target.name,
        "text_or_pdf_files_checked": count,
        "identity_hits": sorted(set(hits)),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hashes", type=Path)
    ap.add_argument(
        "--identities",
        type=Path,
        help="Private newline-separated identity strings; never include this file in the release",
    )
    ap.add_argument("--target", type=Path, action="append", default=[])
    a = ap.parse_args()
    if not a.hashes and not a.target:
        ap.error("Supply --hashes or --target")
    if a.target and not a.identities:
        ap.error("--target requires a nonempty --identities file")
    report = {}
    if a.hashes:
        report["verified_files"] = hash_check(a.hashes)
    if a.target:
        pattern = identity_pattern(a.identities)
        report["scans"] = [scan(p, pattern) for p in a.target]
    print(json.dumps(report, indent=2))
    if any(s["identity_hits"] for s in report.get("scans", [])):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
