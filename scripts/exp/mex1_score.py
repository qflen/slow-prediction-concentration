r"""Scorer: Mitra-magic all-deletion maximum (k = n) vs sampled k = 32.

Registered statistics (preregister_c5_mitra_exact_2026-08-11.md), the
ask2_score.py conventions verbatim: alpha = negated per-seed OLS slope of
log stat on log n over the MATCHED window (exactly the ns the exact arm
completed, both arms); SE = std(ddof=1)/sqrt(seeds); t = (alpha - 1/2)/SE;
classification at |t| >= 3; paired per-seed deltas (exact - sampled).
Sampled comparator: scripts/exp/k11_magic_mitra.json (k = 32,
deterministic production arm)."""
from __future__ import annotations
import argparse, json, sys
import numpy as np

SEEDS = [0, 1, 2, 3, 4, 5]
STATS = ["Q_pair_max", "Q_max", "Q_pair", "Q_mean"]
EXACT = "scripts/exp/mex1_mitra_magic.json"
SAMPLED = "scripts/exp/k11_magic_mitra.json"
HALTS = []


def halt(msg):
    HALTS.append(msg)
    print(f"  HALT: {msg}")


def per_seed_alphas(rows, stat, ns):
    out = []
    for s in SEEDS:
        sub = sorted([r for r in rows if r["seed"] == s and r["n"] in ns],
                     key=lambda r: r["n"])
        if len(sub) < 3 or stat not in sub[0]:
            return None
        x = np.log([r["n"] for r in sub])
        y = np.log([np.maximum(r[stat], 1e-30) for r in sub])
        out.append(-np.polyfit(x, y, 1)[0])
    return np.array(out)


def summarize(a):
    m = float(a.mean())
    se = float(a.std(ddof=1) / np.sqrt(len(a)))
    t = (m - 0.5) / se if se > 0 else float("inf")
    cls = "below" if (t <= -3) else ("above" if t >= 3 else "unclassified")
    return m, se, float(t), cls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-report", action="store_true")
    a = ap.parse_args()

    ex = json.load(open(EXACT))
    pr = json.load(open(SAMPLED))
    ns = sorted({r["n"] for r in ex})
    if ns not in ([64, 128, 256], [64, 128, 256, 512]):
        halt(f"exact grid {ns} matches neither the full nor the descoped window")
    for r in ex:
        if r.get("k") != r["n"]:
            halt(f"exact row n={r['n']} seed={r['seed']} has k={r.get('k')}")
    have = {(r["n"], r["seed"]) for r in ex}
    want = {(n, s) for n in ns for s in SEEDS}
    if have != want:
        halt(f"exact cell set incomplete: missing {sorted(want - have)}")
    for r in pr:
        if r["n"] in ns and r.get("k") != 32:
            halt(f"sampled row n={r['n']} seed={r['seed']} has k={r.get('k')}")

    descoped = ns == [64, 128, 256]
    report = {"window": ns, "descoped": descoped, "stats": {}}
    print(f"== mex1: Mitra-magic exact sup (k = n) vs sampled (k = 32), "
          f"matched window {ns}{' [DESCOPED]' if descoped else ''} ==")
    for stat in STATS:
        for suffix, scale in (("", "margin"), ("_p", "prob")):
            key = stat + suffix
            ae = per_seed_alphas(ex, key, ns)
            ap_ = per_seed_alphas(pr, key, ns)
            if ae is None or ap_ is None:
                continue
            me, see, te, ce = summarize(ae)
            mp, sep, tp, cp = summarize(ap_)
            d = ae - ap_
            report["stats"][key] = dict(
                scale=scale, exact=[me, see, te, ce], sampled=[mp, sep, tp, cp],
                paired_delta=[float(d.mean()),
                              float(d.std(ddof=1) / np.sqrt(len(d)))])
            print(f"   {key:14s} ({scale:6s}) exact {me:6.3f} +/- {see:5.3f} "
                  f"t={te:+6.1f} {ce:12s} | sampled {mp:6.3f} +/- {sep:5.3f} "
                  f"t={tp:+6.1f} {cp:12s} | delta {d.mean():+.3f} +/- "
                  f"{d.std(ddof=1)/np.sqrt(len(d)):.3f}")

    print("\n== registered units ==")
    preds = {}
    e = report["stats"]["Q_pair_max"]
    branch = e["exact"][3]
    preds["M1"] = dict(text="exact-sup alpha(Q_pair_max) margin three-way "
                            "(20 above / 35 below / 45 unclassified)",
                       exact=e["exact"], sampled=e["sampled"], branch=branch,
                       outcome="HIT" if branch == "unclassified" else "MISS")
    print(f"  M1: branch {branch} (modal registered: unclassified) -> "
          f"{preds['M1']['outcome']} (exact {e['exact'][0]:.3f} +/- "
          f"{e['exact'][1]:.3f}, t {e['exact'][2]:+.1f}; sampled "
          f"{e['sampled'][0]:.3f}, t {e['sampled'][2]:+.1f})")

    ok2 = all(abs(report["stats"][s]["paired_delta"][0]) <= 0.05
              for s in ("Q_mean", "Q_pair"))
    preds["M2"] = dict(text="|paired delta| <= 0.05 for Q_mean and Q_pair (margin)",
                       deltas={s: report["stats"][s]["paired_delta"]
                               for s in ("Q_mean", "Q_pair")},
                       outcome="HIT" if ok2 else "MISS")
    print(f"  M2: deltas Q_mean {report['stats']['Q_mean']['paired_delta'][0]:+.3f}, "
          f"Q_pair {report['stats']['Q_pair']['paired_delta'][0]:+.3f} -> "
          f"{preds['M2']['outcome']}")

    ok3 = all(report["stats"][s]["paired_delta"][0]
              <= 2 * report["stats"][s]["paired_delta"][1]
              for s in ("Q_max", "Q_pair_max"))
    preds["M3"] = dict(text="paired delta <= +2 SE for Q_max and Q_pair_max (margin)",
                       outcome="HIT" if ok3 else "MISS")
    print(f"  M3: -> {preds['M3']['outcome']}")

    try:
        g1 = json.load(open("scripts/exp/mex1_gate1.json"))
        g2 = json.load(open("scripts/exp/mex1_gate2.json"))
        rels = [abs(g1[0][k] - g2[0][k]) / max(abs(g1[0][k]), 1e-30)
                for k in ("Q_pair_max", "Q_max", "Q_pair", "Q_mean",
                          "Q_pair_max_p", "Q_mean_p")]
        preds["M4"] = dict(text="determinism gate exact", max_rel=float(max(rels)),
                           outcome="HIT" if max(rels) == 0.0 else "MISS")
        print(f"  M4: max rel {max(rels):.2e} -> {preds['M4']['outcome']}")
    except FileNotFoundError:
        halt("gate cells missing")
        preds["M4"] = dict(text="determinism gate", outcome="UNEVALUABLE")

    e5 = report["stats"]["Q_pair"]
    preds["M5"] = dict(text="alpha(Q_pair) margin exact sup above at >= 3 SE",
                       exact=e5["exact"],
                       outcome="HIT" if e5["exact"][3] == "above" else "MISS")
    print(f"  M5: exact {e5['exact'][0]:.3f} t {e5['exact'][2]:+.1f} "
          f"({e5['exact'][3]}) -> {preds['M5']['outcome']}")

    report["predictions"] = preds
    report["halts"] = HALTS
    json.dump(report, open("scripts/exp/mex1_score.json", "w"), indent=1)
    hit = sum(1 for p in preds.values() if p["outcome"] == "HIT")
    miss = sum(1 for p in preds.values() if p["outcome"] == "MISS")
    print(f"\n  ledger: {hit} HIT / {miss} MISS -> scripts/exp/mex1_score.json")
    if HALTS and not a.force_report:
        sys.exit(1)


if __name__ == "__main__":
    main()
