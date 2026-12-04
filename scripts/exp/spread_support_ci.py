r"""Ask-4 scoring: support-resampled bootstrap CIs for spread slopes.

Registered statistic (preregister_asks_1_4_2026-08-09.md, ask 4): for a
spread-arm JSON carrying stored per-support probability matrices, resample
the R support-draw indices with replacement ONCE per bootstrap replicate
and apply the same index vector to every n cell (the draws share the rng
10_000+r seed structure across cells, so paired resampling respects it);
recompute the per-query SD (ddof=1), its mean over queries, and the OLS
slope of log sd_mean on log n over the FIXED unconfounded cell set
(V >= 3F on the point data, recorded in the output; all cells if the file
has no floors). B = 10_000 replicates, numpy default_rng(0), percentile
95 percent CI, and P(slope <= -0.5).

Consistency gate (halts): the point sd_mean recomputed from the stored
matrix must match the runner's stored sd_mean to 1e-9 relative per cell.
Degenerate-replicate rule, decided in advance: a resample whose SD is zero
in any cell (all duplicate draws) is discarded and redrawn; the count is
reported (expected ~0 at R >= 24).

Secondary, descriptive only: independent per-cell resampling.
"""
from __future__ import annotations
import argparse, json
import numpy as np


def slope_from_P(mats, ns, idx=None):
    v = []
    for P in mats:
        M = P if idx is None else P[idx]
        v.append(M.std(axis=0, ddof=1).mean())
    v = np.array(v)
    if (v <= 0).any():
        return None
    return np.polyfit(np.log(ns), np.log(v), 1)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json_path")
    ap.add_argument("--b", type=int, default=10_000)
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    rows = json.load(open(a.json_path))
    rows = [r for r in rows if "probs" in r]
    if not rows:
        raise SystemExit("no stored probability matrices in this file")
    reps = {r["reps"] for r in rows}
    assert len(reps) == 1, f"mixed reps across cells: {reps}"
    R = reps.pop()

    # consistency gate
    for r in rows:
        P = np.asarray(r["probs"])
        got = P.std(axis=0, ddof=1).mean()
        rel = abs(got - r["sd_mean"]) / max(abs(r["sd_mean"]), 1e-30)
        if rel > 1e-9:
            raise SystemExit(f"HALT: stored sd_mean mismatch at n={r['n']} "
                             f"(rel {rel:.2e}); matrix does not reproduce "
                             f"the runner statistic")

    unconf = [r for r in rows
              if "ratio" not in r or r["ratio"] >= 3.0]
    if len(unconf) < 3:
        raise SystemExit(f"only {len(unconf)} unconfounded cells; "
                         f"inconclusive per registration")
    ns = [r["n"] for r in unconf]
    mats = [np.asarray(r["probs"]) for r in unconf]
    point = slope_from_P(mats, ns)

    rng = np.random.default_rng(0)
    paired, redrawn = [], 0
    while len(paired) < a.b:
        idx = rng.integers(0, R, R)
        s = slope_from_P(mats, ns, idx)
        if s is None:
            redrawn += 1
            continue
        paired.append(s)
    paired = np.array(paired)

    indep, redrawn_i = [], 0
    while len(indep) < a.b:
        v, bad = [], False
        for P in mats:
            sd = P[rng.integers(0, R, R)].std(axis=0, ddof=1).mean()
            if sd <= 0:
                bad = True
                break
            v.append(sd)
        if bad:
            redrawn_i += 1
            continue
        indep.append(np.polyfit(np.log(ns), np.log(v), 1)[0])
    indep = np.array(indep)

    out = dict(
        source=a.json_path, cells=ns, reps=R, b=a.b,
        point_slope=float(point),
        paired_ci95=[float(np.percentile(paired, 2.5)),
                     float(np.percentile(paired, 97.5))],
        paired_p_attain=float((paired <= -0.5).mean()),
        paired_redrawn=redrawn,
        indep_ci95=[float(np.percentile(indep, 2.5)),
                    float(np.percentile(indep, 97.5))],
        indep_p_attain=float((indep <= -0.5).mean()),
        indep_redrawn=redrawn_i)
    tag = a.tag or a.json_path
    print(json.dumps(out, indent=1))
    op = a.json_path.replace(".json", "_supportci.json")
    json.dump(out, open(op, "w"), indent=1)
    with open(op.replace(".json", ".log"), "a") as lf:
        lf.write(f"[{tag}] {json.dumps(out)}\n")


if __name__ == "__main__":
    main()
