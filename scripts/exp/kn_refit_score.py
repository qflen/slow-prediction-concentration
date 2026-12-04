r"""Score A4(a): the all-deletion (k = n) classical calibration.

Registered: registrations/preregister_a4a_kn_refit_2026-09-04.md.
Conventions verbatim from ask2_score.py:
alpha = negated per-seed OLS slope of log(stat) on log(n) over n in
{64, 128, 256, 512}; SE = std(ddof=1)/sqrt(S); t = (alpha - 1/2)/SE; a cut
classifies at |t| >= 3. The exact-versus-sampled contrast is paired per
seed (identical supports and queries by the runner's rng stream).

Arms: scripts/exp/kn_refit_{higgs,magic}.json (models logreg, knn at k = n)
against the k = 32 reference rows in the existing run directories.

Halts (exit non-zero, override with --force-report): missing artifact; any
exact row with k != n; cell set incomplete (4 ns x 6 seeds per model)."""
from __future__ import annotations
import argparse, glob, json, os, sys
import numpy as np

NS = [64, 128, 256, 512]
SEEDS = [0, 1, 2, 3, 4, 5]
STATS = ["Q_pair_max", "Q_pair", "Q_max", "Q_mean"]
EXACT = {"higgs": "scripts/exp/kn_refit_higgs.json", "magic": "scripts/exp/kn_refit_magic.json"}
REF = {
    ("logreg", "higgs"): "runs/*k7-refit-reference/metrics.json",
    ("logreg", "magic"): "runs/*k11-magic-refit/metrics.json",
    ("knn", "higgs"): "runs/*r1b-refit-knn-rf/metrics.json",
    ("knn", "magic"): "runs/*r1b-refit-knn-rf/metrics.json",
}
HALTS = []


def halt(msg):
    HALTS.append(msg)
    print(f"  HALT: {msg}")


def load_exact(ds, model):
    p = EXACT[ds]
    if not os.path.exists(p):
        halt(f"missing artifact {p}")
        return None
    rows = [r for r in json.load(open(p)) if r.get("model") == model and r["n"] in NS and r["seed"] in SEEDS]
    for r in rows:
        if r.get("k") != r["n"]:
            halt(f"{p}: {model} n={r['n']} seed={r['seed']} has k={r.get('k')} (exact arm requires k = n)")
    have = {(r["n"], r["seed"]) for r in rows}
    want = {(n, s) for n in NS for s in SEEDS}
    if have != want:
        halt(f"{p}: {model} cell set incomplete, missing {sorted(want - have)}")
    return rows


def load_ref(ds, model):
    g = glob.glob(REF[(model, ds)])
    if not g:
        halt(f"missing reference for {model}/{ds}")
        return None
    rows = [r for r in json.load(open(g[0])) if r.get("model") == model and r.get("dataset", ds) == ds
            and r["n"] in NS and r["seed"] in SEEDS and r.get("k") == 32]
    if len(rows) != len(NS) * len(SEEDS):
        halt(f"{g[0]}: {model}/{ds} reference has {len(rows)} rows, expected {len(NS) * len(SEEDS)}")
    return rows


def per_seed_alphas(rows, stat):
    out = []
    for s in SEEDS:
        sub = sorted([r for r in rows if r["seed"] == s], key=lambda r: r["n"])
        if len(sub) < 3 or stat not in sub[0]:
            return None
        out.append(-np.polyfit(np.log([r["n"] for r in sub]),
                               np.log([max(r[stat], 1e-30) for r in sub]), 1)[0])
    return np.array(out)


def summarize(a):
    m = float(a.mean()); se = float(a.std(ddof=1) / np.sqrt(len(a)))
    t = (m - 0.5) / se if se > 0 else float("inf")
    cls = "below" if t <= -3 else ("above" if t >= 3 else "unclassified")
    return m, se, float(t), cls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-report", action="store_true")
    ap.add_argument("--out", default="scripts/exp/kn_refit_score.json")
    a = ap.parse_args()
    report = {"window": NS, "seeds": SEEDS, "arms": {}}
    print("== A4(a): classical refits at k = n against their k = 32 reference arms ==")
    for model in ("logreg", "knn"):
        for ds in ("higgs", "magic"):
            ex, rf = load_exact(ds, model), load_ref(ds, model)
            if ex is None or rf is None:
                continue
            label = f"{model}-{ds}"
            print(f"\n-- {label}")
            entry = {}
            for stat in STATS:
                for suffix, scale in (("", "margin"), ("_p", "prob")):
                    key = stat + suffix
                    ae, ar = per_seed_alphas(ex, key), per_seed_alphas(rf, key)
                    if ae is None:
                        continue
                    me, see, te, ce = summarize(ae)
                    if ar is not None:
                        mr, ser, tr, cr = summarize(ar)
                        d = ae - ar
                        pd = [float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))]
                    else:
                        mr, ser, tr, cr, pd = None, None, None, "n/a", None
                    entry[key] = dict(scale=scale, exact=[me, see, te, ce],
                                      sampled=[mr, ser, tr, cr], paired_delta=pd)
                    ref_txt = (f"| sampled {mr:6.3f} +/- {ser:5.3f} t={tr:+6.1f} {cr:12s} "
                               f"| paired delta {pd[0]:+.3f} +/- {pd[1]:.3f}" if ar is not None else "| no reference on this scale")
                    print(f"   {key:14s} ({scale:6s}) exact {me:6.3f} +/- {see:5.3f} t={te:+6.1f} {ce:12s} {ref_txt}")
            report["arms"][label] = entry
    if HALTS and not a.force_report:
        print(f"\n{len(HALTS)} halt(s); not scoring. Use --force-report to print anyway (disclose).")
        sys.exit(1)

    print("\n== registered predictions ==")
    U = {}
    A = report["arms"]

    def get(label, key, field):
        return A.get(label, {}).get(key, {}).get(field)

    # A1: logreg alpha(Q_pair_max) at k = n in [0.85, 1.35] on both datasets
    v = {ds: get(f"logreg-{ds}", "Q_pair_max", "exact") for ds in ("higgs", "magic")}
    ok = all(x is not None and 0.85 <= x[0] <= 1.35 for x in v.values())
    U["A1"] = dict(pred="logreg alpha(Q_pair_max) at k = n in [0.85, 1.35] on both datasets",
                   value={k: (x[0] if x else None) for k, x in v.items()},
                   outcome="UNEVALUABLE" if any(x is None for x in v.values()) else ("HIT" if ok else "MISS"))
    # A2: knn alpha(Q_pair_max) at k = n below 1/2 at >= 3 SE on both datasets
    v = {ds: get(f"knn-{ds}", "Q_pair_max", "exact") for ds in ("higgs", "magic")}
    ok = all(x is not None and x[3] == "below" for x in v.values())
    U["A2"] = dict(pred="5-NN alpha(Q_pair_max) at k = n classifies below 1/2 on both datasets",
                   value={k: (x[:3] if x else None) for k, x in v.items()},
                   outcome="UNEVALUABLE" if any(x is None for x in v.values()) else ("HIT" if ok else "MISS"))
    # A3: mean-type k-invariance |delta| <= 0.05 on all four cells
    v = {lab: get(lab, "Q_pair", "paired_delta") for lab in ("logreg-higgs", "logreg-magic", "knn-higgs", "knn-magic")}
    ok = all(x is not None and abs(x[0]) <= 0.05 for x in v.values())
    U["A3"] = dict(pred="|alpha_exact - alpha_sampled| <= 0.05 on Q_pair, all four cells", value=v,
                   outcome="UNEVALUABLE" if any(x is None for x in v.values()) else ("HIT" if ok else "MISS"))
    # A4: knn alpha(Q_pair) at k = n in [0.80, 1.20] on both datasets
    v = {ds: get(f"knn-{ds}", "Q_pair", "exact") for ds in ("higgs", "magic")}
    ok = all(x is not None and 0.80 <= x[0] <= 1.20 for x in v.values())
    U["A4"] = dict(pred="5-NN alpha(Q_pair) at k = n in [0.80, 1.20] on both datasets",
                   value={k: (x[0] if x else None) for k, x in v.items()},
                   outcome="UNEVALUABLE" if any(x is None for x in v.values()) else ("HIT" if ok else "MISS"))
    for k, u in U.items():
        print(f"  {k}: {u['pred']} -> {u['outcome']} ({u['value']})")
    report["units"] = U
    report["halts"] = HALTS
    json.dump(report, open(a.out, "w"), indent=1)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
