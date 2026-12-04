"""Score the 8.5.0 currency-stamp cells against registrations/currency_850_2026-09-01.md.

Statistics mirror scripts/exp/t9_score.py verbatim (per_seed_alpha, mean_se,
paired per-cell log level ratios), restricted to the PROD window the note
declares; cell-count and arm-tag gates kept. Run from the repository root, or
set TICP_ROOT; result JSONs and the runs/ directories are expected under it.
"""
import json, os, sys
from pathlib import Path
import numpy as np

ROOT = os.environ.get("TICP_ROOT", str(Path(__file__).resolve().parents[2]))
PROD = [64, 128, 256, 512]
EXPECT = 24  # 4 n-values x 6 seeds, per the prediction note


def load(path, arm):
    rows = json.load(open(os.path.join(ROOT, path)))
    if len(rows) != EXPECT:
        sys.exit(f"{path}: {len(rows)} cells != declared {EXPECT}; no scoring")
    tags = {r.get("t9_arm", "0" if arm == "0" else None) for r in rows}
    if tags != {arm}:
        sys.exit(f"{path}: t9_arm tags {tags} != expected {arm!r}")
    return rows


def per_seed_alpha(rows, stat, window):
    out = {}
    for s in sorted({r["seed"] for r in rows}):
        d = sorted([r for r in rows if r["seed"] == s and r["n"] in window],
                   key=lambda r: r["n"])
        if len(d) >= 3:
            out[s] = float(-np.polyfit(np.log([r["n"] for r in d]),
                                       np.log([max(r[stat], 1e-30) for r in d]), 1)[0])
    return out


def mean_se(vals):
    v = np.array(list(vals), float)
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))


r0 = load("scripts/exp/t9l850_arm0_inf_magic.json", "0")
rA = load("scripts/exp/t9l850_armA_inf_magic.json", "A")

# P1: diagnostic record
d = json.load(open(os.path.join(ROOT, "scripts/exp/t9_p2_diagnosis_850.json")))[0]
p1_ok = (d["repeat_identical"] == 1.0 and d["arm0_delete_vs_full"] == 0.0
         and d["arm0_pair_i_vs_j"] == 0.0 and d["armB_delete_vs_full"] == 0.0
         and d["armB_pair_i_vs_j"] == 0.0 and d["armB_same_n_permutation"] < 1.0)
print(f"P1 diagnostic: repeat={d['repeat_identical']:.3f} "
      f"arm0(del,pair)=({d['arm0_delete_vs_full']:.3f},{d['arm0_pair_i_vs_j']:.3f}) "
      f"armB(del,pair,perm)=({d['armB_delete_vs_full']:.3f},"
      f"{d['armB_pair_i_vs_j']:.3f},{d['armB_same_n_permutation']:.4f}) "
      f"-> {'HIT' if p1_ok else 'MISS'}   [8.2.0: 1.0/0.0/0.0/0.0/0.0/0.9375]")

# P2: paired per-seed alpha(Q_mean) delta, arm A - arm 0, PROD window
a0 = per_seed_alpha(r0, "Q_mean", PROD)
aA = per_seed_alpha(rA, "Q_mean", PROD)
assert a0.keys() == aA.keys() and len(a0) == 6
dm, dse = mean_se([aA[s] - a0[s] for s in a0])
m0, se0 = mean_se(a0.values())
mA, seA = mean_se(aA.values())
p2_ok = dm > 0 and dm / dse >= 3.0
print(f"P2 alpha(Q_mean) magic PROD: arm0={m0:.3f}+-{se0:.3f} armA={mA:.3f}+-{seA:.3f} "
      f"paired delta={dm:+.3f}+-{dse:.3f} ({dm/dse:.1f} SE) "
      f"-> {'HIT' if p2_ok else 'MISS'}   [8.2.0: 0.36 -> 0.87]")

# P3: geometric-mean paired Q_mean level ratio, arm A / arm 0, PROD window
c0 = {(r["n"], r["seed"]): r["Q_mean"] for r in r0 if r["n"] in PROD}
cA = {(r["n"], r["seed"]): r["Q_mean"] for r in rA if r["n"] in PROD}
assert c0.keys() == cA.keys() and len(c0) == EXPECT
dl = [np.log(max(cA[k], 1e-30)) - np.log(max(c0[k], 1e-30)) for k in sorted(c0)]
ratio = float(np.exp(np.mean(dl)))
p3_ok = ratio < 1.0
per_n = {n: float(np.exp(np.mean([np.log(cA[(n, s)] / c0[(n, s)]) for s in range(6)])))
         for n in PROD}
print(f"P3 level ratio armA/arm0 (Q_mean, geo mean): {ratio:.3f} "
      f"per-n {per_n} -> {'HIT' if p3_ok else 'MISS'}   [8.2.0: 0.21x]")

# context lines: Q_max exponents, same method (informative, unscored)
q0 = mean_se(per_seed_alpha(r0, "Q_max", PROD).values())
qA = mean_se(per_seed_alpha(rA, "Q_max", PROD).values())
print(f"context alpha(Q_max): arm0={q0[0]:.3f}+-{q0[1]:.3f} armA={qA[0]:.3f}+-{qA[1]:.3f} (unscored)")
print(f"SCORE: {sum([p1_ok, p2_ok, p3_ok])}/3 HIT")
