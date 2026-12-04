r"""Score A4(c): TabPFN v2.5, fingerprint off, at the all-deletion maximum on higgs.

Registered: registrations/preregister_a4c_v25A_exact_higgs_2026-09-04.md.
Conventions verbatim from ask2_score.py
(per-seed OLS over n in {64, 128, 256, 512}; SE over six seeds; t against
1/2; classification at |t| >= 3; paired exact-minus-sampled deltas against
the matched k = 32 arm, runs/*t9l-armA-inf-higgs). Units C1-C4."""
from __future__ import annotations
import argparse, glob, json, os, sys
import numpy as np

NS = [64, 128, 256, 512]
SEEDS = [0, 1, 2, 3, 4, 5]
STATS = ["Q_pair_max", "Q_pair", "Q_max", "Q_mean"]
EXACT = "scripts/exp/a4c_exact_v25A_higgs.json"
LOG = "scripts/exp/a4c_exact_v25A_higgs.log"
REF = "runs/*t9l-armA-inf-higgs/metrics.json"
HALTS = []


def halt(m):
    HALTS.append(m); print(f"  HALT: {m}")


def per_seed_alphas(rows, stat):
    out = []
    for s in SEEDS:
        sub = sorted([r for r in rows if r["seed"] == s], key=lambda r: r["n"])
        if len(sub) < 3 or stat not in sub[0]:
            return None
        out.append(-np.polyfit(np.log([r["n"] for r in sub]), np.log([max(r[stat], 1e-30) for r in sub]), 1)[0])
    return np.array(out)


def summarize(a):
    m = float(a.mean()); se = float(a.std(ddof=1) / np.sqrt(len(a)))
    t = (m - 0.5) / se if se > 0 else float("inf")
    return m, se, float(t), ("below" if t <= -3 else "above" if t >= 3 else "unclassified")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-report", action="store_true")
    ap.add_argument("--out", default="scripts/exp/a4c_score.json")
    a = ap.parse_args()
    if not os.path.exists(EXACT):
        halt(f"missing artifact {EXACT}"); sys.exit(1)
    ex = [r for r in json.load(open(EXACT)) if r["n"] in NS and r["seed"] in SEEDS]
    for r in ex:
        if r.get("k") != r["n"]:
            halt(f"n={r['n']} seed={r['seed']} has k={r.get('k')} (exact arm requires k = n)")
    have = {(r["n"], r["seed"]) for r in ex}
    want = {(n, s) for n in NS for s in SEEDS}
    window = NS
    if have != want:
        missing = sorted(want - have)
        halt(f"cell set incomplete, missing {missing}")
        done_ns = [n for n in NS if all((n, s) in have for s in SEEDS)]
        if len(done_ns) >= 3:
            window = done_ns
            print(f"  scoring on the completed window {window} (registered cap clause)")
    g = glob.glob(REF)
    if not g:
        halt(f"missing reference {REF}"); sys.exit(1)
    rf = [r for r in json.load(open(g[0])) if r["n"] in window and r["seed"] in SEEDS and r.get("k") == 32]
    ex = [r for r in ex if r["n"] in window]
    if HALTS and not a.force_report and window == NS:
        print(f"{len(HALTS)} halt(s); not scoring."); sys.exit(1)
    entry = {}
    print(f"== A4(c): v2.5 fingerprint off, higgs, k = n against k = 32 (window {window}) ==")
    for stat in STATS:
        for suffix, scale in (("", "margin"), ("_p", "prob")):
            key = stat + suffix
            ae, ar = per_seed_alphas(ex, key), per_seed_alphas(rf, key)
            if ae is None or ar is None:
                continue
            me, see, te, ce = summarize(ae); mr, ser, tr, cr = summarize(ar)
            d = ae - ar; pd = [float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))]
            entry[key] = dict(scale=scale, exact=[me, see, te, ce], sampled=[mr, ser, tr, cr], paired_delta=pd)
            print(f"   {key:14s} ({scale:6s}) exact {me:6.3f} +/- {see:5.3f} t={te:+6.1f} {ce:12s} "
                  f"| sampled {mr:6.3f} +/- {ser:5.3f} t={tr:+6.1f} {cr:12s} | paired delta {pd[0]:+.3f} +/- {pd[1]:.3f}")
    gl = [l for l in open(LOG).read().splitlines() if "t9 arm A" in l] if os.path.exists(LOG) else []
    gate = bool(gl) and ("max|dm|=0.00e+00" in gl[-1]) and ("effect vs unmodified max|dm|=0.0000" not in gl[-1])
    U = {}
    e = entry.get("Q_pair_max")
    U["C1"] = dict(pred="alpha(Q_pair_max) at k = n on higgs classifies below 1/2",
                   value=e["exact"][:3] if e else None, outcome="UNEVALUABLE" if not e else ("HIT" if e["exact"][3] == "below" else "MISS"))
    e = entry.get("Q_pair")
    U["C2"] = dict(pred="|alpha_exact - alpha_sampled| <= 0.05 on Q_pair", value=e["paired_delta"] if e else None,
                   outcome="UNEVALUABLE" if not e else ("HIT" if abs(e["paired_delta"][0]) <= 0.05 else "MISS"))
    U["C3"] = dict(pred="alpha(Q_pair) at k = n on higgs point estimate >= 1/2", value=e["exact"][:3] if e else None,
                   outcome="UNEVALUABLE" if not e else ("HIT" if e["exact"][0] >= 0.5 else "MISS"))
    U["C4"] = dict(pred="arm-A gates pass (exact repeat determinism, nonzero effect)", value=gl[-1] if gl else None,
                   outcome="HIT" if gate else "MISS")
    for k, u in U.items():
        print(f"  {k}: {u['pred']} -> {u['outcome']} ({u['value']})")
    json.dump(dict(window=window, arm=entry, units=U, halts=HALTS), open(a.out, "w"), indent=1)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
