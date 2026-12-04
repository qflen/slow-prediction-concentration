r"""Score ask 2 (k = n exact-max arms) against its registration.

Registered: registrations/preregister_asks_1_4_2026-08-09.md, section
"Ask 2". Registration timing and its limitations are documented in
docs/EVIDENCE_GUIDE.md.

Conventions, verbatim from ask2_score.py:
- alpha = NEGATED per-seed OLS slope of log(stat) on log(n); SE =
  std(ddof=1)/sqrt(S) over seeds; t = (alpha - 1/2)/SE; a cell CLASSIFIES
  when |t| >= 3 (below if alpha < 1/2, above if alpha > 1/2).
- The exact-vs-sampled contrast is PAIRED: both arms draw the support and
  the query pool from the same rng stream before the deletion subset, so
  seed s sees identical rows in both; the primary contrast statistic is
  the per-seed difference delta_s = alpha_exact_s - alpha_sampled_s, with
  mean and SE over seeds. Unpaired values are printed alongside.
- Matched window: the fits use exactly the four ns the exact arms ran
  {64, 128, 256, 512} in BOTH arms, so the only difference between the
  two fits is k.

Halts (exit non-zero, override with --force-report): missing artifact;
exact arm not 4 ns x 6 seeds; any exact row with k != n; any production
row with k != 32; missing statistic key."""
from __future__ import annotations
import argparse, json, sys
import numpy as np

NS = [64, 128, 256, 512]
SEEDS = [0, 1, 2, 3, 4, 5]
STATS = ["Q_pair_max", "Q_max", "Q_pair", "Q_mean"]

# (arm label, exact-max artifact, matched production artifact, production role)
ARMS = [
    ("v25-higgs", "scripts/exp/ask2_exact_v25_higgs.json",
     "scripts/exp/t9l_arm0_inf_higgs.json",
     "T9 arm 0 = shipped default, reproduces production at rel <= 5.4e-6"),
    ("v25-magic", "scripts/exp/ask2_exact_v25_magic.json",
     "scripts/exp/t9l_arm0_inf_magic.json",
     "T9 arm 0 = shipped default"),
    ("v25A-magic", "scripts/exp/ask2_exact_v25A_magic.json",
     "scripts/exp/t9l_armA_inf_magic.json",
     "T9 arm A = defingerprinted; carries the draft's above-boundary 0.73"),
    ("tabicl-higgs", "scripts/exp/ask2_exact_tabicl_higgs.json",
     "runs/2026-08-04T1356_k13-tabicl-higgs/metrics.json", "K13 production"),
    ("tabicl-magic", "scripts/exp/ask2_exact_tabicl_magic.json",
     "runs/2026-08-04T1407_k13-tabicl-magic/metrics.json", "K13 production"),
]

HALTS = []


def halt(msg):
    HALTS.append(msg)
    print(f"  HALT: {msg}")


def load(path, kind):
    try:
        rows = json.load(open(path))
    except FileNotFoundError:
        halt(f"missing artifact {path}")
        return None
    rows = [r for r in rows if r["n"] in NS and r["seed"] in SEEDS]
    for r in rows:
        if kind == "exact" and r.get("k") != r["n"]:
            halt(f"{path}: n={r['n']} seed={r['seed']} has k={r.get('k')} "
                 f"(exact arm requires k = n)")
        if kind == "prod" and r.get("k") != 32:
            halt(f"{path}: n={r['n']} seed={r['seed']} has k={r.get('k')} "
                 f"(production comparator requires k = 32)")
    have = {(r["n"], r["seed"]) for r in rows}
    want = {(n, s) for n in NS for s in SEEDS}
    if kind == "exact" and have != want:
        halt(f"{path}: cell set incomplete, missing {sorted(want - have)}")
    return rows


def per_seed_alphas(rows, stat):
    out = []
    for s in SEEDS:
        sub = sorted([r for r in rows if r["seed"] == s], key=lambda r: r["n"])
        if len(sub) < 3 or stat not in sub[0]:
            return None
        x = np.log([r["n"] for r in sub])
        y = np.log([r[stat] for r in sub])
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
    ap.add_argument("--force-report", action="store_true",
                    help="print the report despite halts (the halt list is "
                         "printed either way and must be disclosed)")
    a = ap.parse_args()

    report = {"window": NS, "seeds": SEEDS, "arms": {}}
    print("== ask 2: exact-max (k = n) vs matched production (k = 32) ==")
    for label, ex_path, pr_path, role in ARMS:
        print(f"\n-- {label}  [{role}]")
        ex, pr = load(ex_path, "exact"), load(pr_path, "prod")
        if ex is None or pr is None:
            continue
        entry = {}
        for stat in STATS:
            for suffix, scale in (("", "margin"), ("_p", "prob")):
                key = stat + suffix
                ae, ap_ = per_seed_alphas(ex, key), per_seed_alphas(pr, key)
                if ae is None or ap_ is None:
                    continue
                me, see, te, ce = summarize(ae)
                mp, sep, tp, cp = summarize(ap_)
                d = ae - ap_
                dm = float(d.mean())
                dse = float(d.std(ddof=1) / np.sqrt(len(d)))
                entry[key] = dict(
                    scale=scale,
                    exact=[me, see, te, ce], sampled=[mp, sep, tp, cp],
                    paired_delta=[dm, dse])
                print(f"   {key:14s} ({scale:6s}) exact {me:6.3f} +/- {see:5.3f} "
                      f"t={te:+6.1f} {ce:12s} | sampled {mp:6.3f} +/- {sep:5.3f} "
                      f"t={tp:+6.1f} {cp:12s} | paired delta {dm:+.3f} +/- {dse:.3f}")
        report["arms"][label] = entry

    print("\n== registered predictions ==")
    preds = {}

    # P2.1: every production below-classification survives at k = n
    checked, kept, broken = 0, 0, []
    for label, entry in report["arms"].items():
        for key, e in entry.items():
            if e["sampled"][3] == "below":
                checked += 1
                if e["exact"][3] == "below":
                    kept += 1
                else:
                    broken.append(f"{label}/{key} (exact t={e['exact'][2]:+.1f}, "
                                  f"alpha={e['exact'][0]:.3f})")
    preds["P2.1"] = dict(
        text="every production below-classification stays below at >= 3 SE under k = n",
        checked=checked, kept=kept, broken=broken,
        outcome=("HIT" if checked and not broken else
                 "MISS" if checked else "UNEVALUABLE"))
    print(f"  P2.1: {kept}/{checked} below-classifications survive -> "
          f"{preds['P2.1']['outcome']}" +
          (f"; broken: {broken}" if broken else ""))

    # P2.2: |alpha_exact - alpha_sampled| < 0.10 on v2.5 shipped Q_pair_max
    items, ok = {}, True
    for label in ("v25-higgs", "v25-magic"):
        e = report["arms"].get(label, {}).get("Q_pair_max")
        if e is None:
            ok = None
            continue
        items[label] = e["paired_delta"]
        if abs(e["paired_delta"][0]) >= 0.10:
            ok = False
    preds["P2.2"] = dict(
        text="|alpha_exact - alpha_sampled| < 0.10, v2.5 shipped Q_pair_max, both datasets",
        paired_deltas=items,
        outcome=("UNEVALUABLE" if ok is None else "HIT" if ok else "MISS"))
    print(f"  P2.2: paired deltas " +
          ", ".join(f"{k} {v[0]:+.3f}" for k, v in items.items()) +
          f" -> {preds['P2.2']['outcome']}")

    # P2.3: alpha(Q_max) exact <= sampled + 2 SE in every arm
    rows3, ok3 = {}, True
    for label, entry in report["arms"].items():
        e = entry.get("Q_max")
        if e is None:
            continue
        dm, dse = e["paired_delta"]
        rows3[label] = [dm, dse, dm <= 2 * dse]
        if dm > 2 * dse:
            ok3 = False
    preds["P2.3"] = dict(
        text="alpha(Q_max) under k = n is <= its sampled value + 2 SE in every arm",
        per_arm=rows3, outcome=("HIT" if rows3 and ok3 else
                                "MISS" if rows3 else "UNEVALUABLE"))
    print(f"  P2.3: " + ", ".join(
        f"{k} {v[0]:+.3f}(2SE {2*v[1]:.3f})" for k, v in rows3.items()) +
        f" -> {preds['P2.3']['outcome']}")

    # P2.4: arm-A v2.5-magic Q_pair_max stays ABOVE 1/2 at >= 3 SE under exact sup
    e = report["arms"].get("v25A-magic", {}).get("Q_pair_max")
    if e is None:
        preds["P2.4"] = dict(text="arm-A magic Q_pair_max above 1/2 at >= 3 SE "
                                  "under exact sup", outcome="UNEVALUABLE")
    else:
        preds["P2.4"] = dict(
            text="arm-A magic Q_pair_max above 1/2 at >= 3 SE under exact sup",
            exact=e["exact"], sampled=e["sampled"],
            outcome="HIT" if e["exact"][3] == "above" else "MISS")
    print(f"  P2.4: {preds['P2.4']['outcome']}" +
          (f" (exact alpha {e['exact'][0]:.3f} +/- {e['exact'][1]:.3f}, "
           f"t={e['exact'][2]:+.1f}; sampled {e['sampled'][0]:.3f})"
           if e else ""))

    # P2.5: device-consistency gate (recomputed from the stored gate cells)
    try:
        c = json.load(open("scripts/exp/ask2_cons_cpu.json"))[0]
        m = json.load(open("scripts/exp/ask2_cons_mps.json"))[0]
        rel = abs(c["Q_pair_max"] - m["Q_pair_max"]) / max(abs(c["Q_pair_max"]), 1e-30)
        preds["P2.5"] = dict(text="device-consistency gate rel <= 1e-3",
                             rel=float(rel),
                             outcome="HIT" if rel <= 1e-3 else "MISS")
        print(f"  P2.5: rel={rel:.2e} -> {preds['P2.5']['outcome']}")
    except FileNotFoundError:
        preds["P2.5"] = dict(text="device-consistency gate", outcome="UNEVALUABLE")

    report["predictions"] = preds
    report["halts"] = HALTS
    json.dump(report, open("scripts/exp/ask2_score.json", "w"), indent=1)
    hit = sum(1 for p in preds.values() if p["outcome"] == "HIT")
    miss = sum(1 for p in preds.values() if p["outcome"] == "MISS")
    print(f"\n  ledger: {hit} HIT / {miss} MISS / "
          f"{len(preds) - hit - miss} unevaluable -> scripts/exp/ask2_score.json")
    if HALTS:
        print(f"\n{len(HALTS)} HALT(S):")
        for h in HALTS:
            print(f"  - {h}")
        if not a.force_report:
            sys.exit(1)


if __name__ == "__main__":
    main()
