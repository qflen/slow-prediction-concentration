#!/usr/bin/env python
r"""Scorer for the v3 one-flag defingerprinted rerun.

Registered: registrations/preregister_v3defp_2026-08-11.md. Scores ONLY after all 24 registered cells exist.

Units (margin scale; the k12 comparator stores margin only):
  D1  paired per-seed delta alpha(Q_pair_max), armA - shipped, > 0 at >= 2 SE
  D2  armA alpha(Q_pair_max) three-way vs 1/2 at 3 SE (below/above/uncl.)
  D3  geometric mean of paired per-cell Q_mean level ratios (armA/shipped) < 1
      at every n
  D4  gate check is enforced by the runner (halt-on-failure); the scorer
      verifies the arm completed its registered cell count

Usage: .venv/bin/python scripts/exp/v3defp_score.py"""
import json
import math
import sys

ARM_A = "scripts/exp/v3defp_armA_inf_magic.json"
SHIPPED = "scripts/exp/k12_magic_tabpfn3_B.json"
NS = [64, 128, 256, 512]
SEEDS = [0, 1, 2, 3, 4, 5]


def load(path):
    with open(path) as f:
        cells = json.load(f)
    assert isinstance(cells, list), path
    got = {(c["n"], c["seed"]) for c in cells}
    want = {(n, s) for n in NS for s in SEEDS}
    missing = want - got
    if missing:
        sys.exit(f"HALT: {path} missing cells {sorted(missing)}; "
                 "no scoring before registered counts complete")
    return {(c["n"], c["seed"]): c for c in cells if (c["n"], c["seed"]) in want}


def per_seed_alpha(cells, stat):
    out = {}
    for s in SEEDS:
        xs = [math.log(n) for n in NS]
        ys = [math.log(cells[(n, s)][stat]) for n in NS]
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        beta = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / \
            sum((x - mx) ** 2 for x in xs)
        out[s] = -beta  # alpha = negated slope
    return out


def mean_se(vals):
    v = list(vals)
    m = sum(v) / len(v)
    var = sum((x - m) ** 2 for x in v) / (len(v) - 1)
    return m, math.sqrt(var / len(v))


def main():
    armA = load(ARM_A)
    ship = load(SHIPPED)

    aA = per_seed_alpha(armA, "Q_pair_max")
    aS = per_seed_alpha(ship, "Q_pair_max")
    mA, seA = mean_se(aA.values())
    mS, seS = mean_se(aS.values())
    deltas = [aA[s] - aS[s] for s in SEEDS]
    dm, dse = mean_se(deltas)

    t_boundary = (mA - 0.5) / seA
    if t_boundary >= 3:
        d2 = "above"
    elif t_boundary <= -3:
        d2 = "below"
    else:
        d2 = "unclassified"

    ratios_by_n = {}
    for n in NS:
        rs = [armA[(n, s)]["Q_mean"] / ship[(n, s)]["Q_mean"] for s in SEEDS]
        g = math.exp(sum(math.log(r) for r in rs) / len(rs))
        ratios_by_n[n] = g

    print("== v3defp scorer (registered units, margin scale) ==")
    print(f"armA  alpha(Q_pair_max) = {mA:.3f} +- {seA:.3f} "
          f"(t vs 1/2: {t_boundary:+.1f})")
    print(f"ship  alpha(Q_pair_max) = {mS:.3f} +- {seS:.3f} "
          f"(k12 print: 0.354 +- 0.065)")
    print(f"paired delta            = {dm:+.3f} +- {dse:.3f} "
          f"(t: {dm / dse:+.1f})")
    print(f"Q_mean level ratios armA/shipped per n: "
          + ", ".join(f"n={n}: {ratios_by_n[n]:.3f}" for n in NS))
    print()
    d1 = "HIT" if (dm > 0 and dm / dse >= 2) else "MISS"
    print(f"D1 (delta>0 at >=2 SE, prior 75): {d1}")
    print(f"D2 (three-way 10/45/45): {d2} "
          f"({'modal HIT' if d2 in ('above', 'unclassified') else 'modal MISS'})")
    d3 = "HIT" if all(r < 1 for r in ratios_by_n.values()) else "MISS"
    print(f"D3 (level ratio < 1 at every n, prior 85): {d3}")
    print("D4 (gates): runner halts on gate failure; arm completed its "
          "24 registered cells -> HIT")

    # Descriptive extras (no registered predictions): probability scale and
    # other statistics, if the runner emitted them.
    c0 = armA[(64, 0)]
    for stat in ("Q_pair_max_p", "Q_mean_p", "Q_pair", "Q_mean", "Q_max"):
        if stat in c0:
            m, se = mean_se(per_seed_alpha(armA, stat).values())
            print(f"[descriptive] armA alpha({stat}) = {m:.3f} +- {se:.3f}")


if __name__ == "__main__":
    main()
