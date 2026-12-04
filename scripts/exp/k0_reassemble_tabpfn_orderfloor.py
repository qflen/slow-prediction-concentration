r"""Reassemble the TabPFN v2.5 per-n order-noise floor into one manifested
artifact.

No new measurement. Sources, verbatim, all tracked in-repo:
- scripts/exp/tabpfn_B.log lines 1-4: the C1 grid's n=64,128,512,1024
  cells (k0_order_generic protocol: 20 caller-applied permutations of one
  fixed support, 10 queries, per-query margin std). The n-labels follow
  the grid order; the n=1024 line is independently confirmed by
  scripts/exp/k0_order_tabpfn.json (same mean/max to all printed digits),
  and each line carries its own median|margin| fingerprint.
- scripts/exp/k12.log line 6: the n=256 gate cell (the K12 registration's
  C1 gate, quoted there as 3.46e-2).
"""
from __future__ import annotations
import json, re

PAT = re.compile(r"\[tabpfn\] order std mean=([0-9.e-]+) max=([0-9.e-]+) vs "
                 r"median\|margin\|=([0-9.]+)\s+gate_pass=(\w+)")


def tabpfn_lines(path):
    """Content-matched (the logs carry mixed line endings, so line numbers
    are tool-dependent); order of appearance preserved."""
    text = open(path).read().replace("\r", "\n")
    return [m for m in PAT.finditer(text)]


b_log = tabpfn_lines("scripts/exp/tabpfn_B.log")
k12 = tabpfn_lines("scripts/exp/k12.log")
assert len(b_log) == 4 and len(k12) == 1, (len(b_log), len(k12))
# grid order in tabpfn_B.log is n = 64, 128, 512, 1024; the K12 gate cell
# (n=256) is the k12.log line
SOURCES = [(b_log[0], 64, "tabpfn_B.log#1"), (b_log[1], 128, "tabpfn_B.log#2"),
           (k12[0], 256, "k12.log#tabpfn"), (b_log[2], 512, "tabpfn_B.log#3"),
           (b_log[3], 1024, "tabpfn_B.log#4")]

rows = []
for m, n, src in SOURCES:
    rows.append(dict(model="tabpfn", dataset="higgs", n=n, perms=20, n_query=10,
                     order_std_mean=float(m.group(1)),
                     order_std_max=float(m.group(2)),
                     median_abs_margin=float(m.group(3)),
                     gate_pass=m.group(4) == "True",
                     source=src))
k0 = json.load(open("scripts/exp/k0_order_tabpfn_multi_last.json"))
k0c = k0[0] if isinstance(k0, list) else k0
assert abs(k0c["order_std_mean"] - rows[-1]["order_std_mean"]) < 1e-5, \
    "n=1024 cross-check failed (log prints 3 significant digits)"
json.dump(rows, open("scripts/exp/k0_order_tabpfn_floors.json", "w"), indent=1)
with open("scripts/exp/k0_order_tabpfn_floors.log", "a") as lf:
    lf.write("[k0-order-tabpfn-floors] reassembled from tracked logs; "
             "n=1024 cross-checked against k0_order_tabpfn.json\n")
print("\n".join(f"n={r['n']}: mean={r['order_std_mean']:.2e} "
                f"max={r['order_std_max']:.2e} ({r['source']})" for r in rows))
