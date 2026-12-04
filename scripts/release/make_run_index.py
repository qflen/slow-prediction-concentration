#!/usr/bin/env python3
"""Regenerate RUN_INDEX.md (the run-tag index) from runs/<stamp>_<tag>/provenance.json:
title, derivation note, directory count, four-column table
(tag, stamp, producing script, git SHA of the source at run time) sorted by tag then stamp. Tag cells
annotated by hand in the existing index (the T1845 row) are preserved by stamp.

    python3 scripts/release/make_run_index.py --existing <current RUN_INDEX.md> --out <path>
"""
import argparse, json, os, re, sys, glob

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default="runs")
ap.add_argument("--existing", default=None, help="current index whose annotated tag cells are kept")
ap.add_argument("--out", required=True)
a = ap.parse_args()

annot = {}
if a.existing and os.path.exists(a.existing):
    for line in open(a.existing):
        m = re.match(r"\| (.+?) \| (\S+) \| (\S+) \| (\S*) \|$", line.strip())
        if m and ("(" in m.group(1) or ";" in m.group(1)):
            annot[m.group(2)] = m.group(1)   # stamp -> annotated tag cell
rows = []
for d in sorted(glob.glob(os.path.join(a.runs, "*_*"))):
    p = os.path.join(d, "provenance.json")
    base = os.path.basename(d); stamp, _, tag = base.partition("_")
    if not os.path.isdir(d) or not re.match(r"\d{4}-\d{2}-\d{2}T\d{4}$", stamp):
        continue
    if not os.path.isfile(p):   # a directory without a manifest keeps its row with empty cells, as before
        rows.append((tag, stamp + "_", "", "")); continue
    m = json.load(open(p))
    sha = (m.get("git_sha") or "")[:12]
    rows.append((tag, stamp + "_", m.get("runner_script", ""), sha))
rows.sort(key=lambda r: (r[0], r[1]))
multi = {}
for t, *_ in rows:
    multi[t] = multi.get(t, 0) + 1
dups = sorted(t for t, c in multi.items() if c > 1)
out = ["# Run index: every run tag the paper cites, with the script that produced it", "",
       "Derived from `runs/<stamp>_<tag>/provenance.json` of the authors' run directories",
       "(the run directories are in this bundle under runs/).",
       f"{len(rows)} directories; columns: tag, stamp, producing script, git SHA of the source at run time."
       + (f" Tags naming more than one directory: {', '.join(dups)} (annotations in the tag cell where the index carries them)." if dups else ""),
       "| tag | stamp | producing script | git SHA |", "|---|---|---|---|"]
for tag, stamp, script, sha in rows:
    out.append(f"| {annot.get(stamp, tag)} | {stamp} | {script} | {sha} |")
open(a.out, "w").write("\n".join(out) + "\n")
print(f"wrote {a.out}: {len(rows)} directories; {len(annot)} annotated tag cells preserved; duplicate tags: {dups}")
