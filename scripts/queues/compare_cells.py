#!/usr/bin/env python3
r"""Platform gate comparer.

Compares the cells of a rerun spread-arm JSON (k10b_tabpfn.py / variance_vs_n.py
output) against reference cells, field by field, printing every scalar with
full repr so the report can quote the digits, and two verdicts per cell:

- digit-identical: every compared field bit-identical (tier 1);
- z: the paper's cross-device statistic (t9_score.py: |a - b| over the
  root sum of squared SEs), applied at the cell level to sd_mean and
  floor_mean with the SE taken over the 50 per-query values (std, ddof 1,
  over root 50); tier 2 is z <= 0.01 on both gate cells and repeat-stable.

Also compares two reruns against each other (repeat stability).

Usage:
  compare_cells.py --ref REF.json --new NEW.json [--repeat NEW2.json] [--n 1024]
Exit code 0 when digit-identical, 1 otherwise (the report records either)."""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

SCALARS = ["sd_mean", "sd_median", "floor_mean", "floor_median", "ratio", "mean_prob"]
VECTORS = ["sd_per_query", "floor_per_query"]
MATRICES = ["probs", "floor_probs"]
INDICES = ["support_indices", "floor_support_indices", "support_seeds", "floor_perm_seeds"]
Z_TOL = 0.01


def rows_by_n(path):
    d = json.load(open(path))
    return {r["n"]: r for r in d}


def zstat(ref, new, key_mean, key_vec):
    a, b = ref[key_mean], new[key_mean]
    va, vb = np.asarray(ref[key_vec], float), np.asarray(new[key_vec], float)
    se_a = va.std(ddof=1) / np.sqrt(va.size)
    se_b = vb.std(ddof=1) / np.sqrt(vb.size)
    return abs(a - b) / np.sqrt(se_a ** 2 + se_b ** 2), se_a, se_b


def cmp(ref, new, label):
    ident = True
    print(f"--- {label}: n={ref['n']} reps ref={ref.get('reps')} new={new.get('reps')} order_reps ref={ref.get('order_reps')} new={new.get('order_reps')}")
    for k in SCALARS:
        if k in ref and k in new:
            a, b = ref[k], new[k]
            same = (a == b)
            ident &= same
            rel = abs(a - b) / max(abs(a), 1e-30)
            print(f"  {k:13s} ref {a!r:<24} new {b!r:<24} {'IDENTICAL' if same else f'diff {b - a:+.3e} rel {rel:.2e}'}")
    for k in VECTORS + MATRICES:
        if k in ref and k in new:
            a, b = np.asarray(ref[k], dtype=float), np.asarray(new[k], dtype=float)
            if a.shape != b.shape:
                ident = False
                print(f"  {k:13s} shape ref {a.shape} new {b.shape}: NOT COMPARABLE")
                continue
            same = bool(np.array_equal(a, b))
            ident &= same
            d = np.abs(a - b)
            print(f"  {k:13s} shape {a.shape} {'IDENTICAL' if same else f'max|diff| {d.max():.3e} mean|diff| {d.mean():.3e} max rel {(d / np.maximum(np.abs(a), 1e-30)).max():.2e}; identical entries {int((d == 0).sum())}/{d.size}'}")
    for k in INDICES:
        if k in ref and k in new:
            same = ref[k] == new[k]
            ident &= same
            print(f"  {k:13s} {'IDENTICAL' if same else 'DIFFER'} (the draws must match; a difference here is a protocol error, not a platform effect)")
    zs = {}
    for km, kv in (("sd_mean", "sd_per_query"), ("floor_mean", "floor_per_query")):
        if km in ref and km in new and kv in ref and kv in new:
            z, sa, sb = zstat(ref, new, km, kv)
            zs[km] = float(z)
            print(f"  z({km}) = {z:.5f}  (SE ref {sa:.3e}, SE new {sb:.3e}; tier 2 needs z <= {Z_TOL})")
    zmax = max(zs.values()) if zs else float("nan")
    tier = "TIER 1: digit-identical" if ident else ("TIER 2: within z <= 0.01" if zmax <= Z_TOL else "TIER 3: outside z <= 0.01")
    print(f"  => {tier} (max z {zmax:.5f})")
    return ident, zmax


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--repeat", default=None)
    ap.add_argument("--n", type=int, nargs="*", default=None)
    a = ap.parse_args()
    ref, new = rows_by_n(a.ref), rows_by_n(a.new)
    ns = a.n or sorted(set(ref) & set(new))
    ident_all, zmax_all, repeat_ok = True, 0.0, True
    for n in ns:
        if n not in ref or n not in new:
            print(f"n={n} missing in ref or new"); ident_all = False; continue
        i, z = cmp(ref[n], new[n], "reference (laptop) vs instance")
        ident_all &= i; zmax_all = max(zmax_all, z)
    if a.repeat:
        rep = rows_by_n(a.repeat)
        for n in ns:
            if n in rep and n in new:
                i, _ = cmp(new[n], rep[n], "instance run 1 vs instance run 2 (repeat stability)")
                repeat_ok &= i
    print(f"\nOVERALL: {'digit-identical' if ident_all else 'not digit-identical'}; max z {zmax_all:.5f}; repeat {'stable (bit-identical)' if repeat_ok else 'NOT bit-identical'}")
    if ident_all and repeat_ok:
        print("TIER 1")
    elif zmax_all <= Z_TOL and repeat_ok:
        print("TIER 2")
    else:
        print("TIER 3")
    sys.exit(0 if ident_all and repeat_ok else 1)


if __name__ == "__main__":
    main()
