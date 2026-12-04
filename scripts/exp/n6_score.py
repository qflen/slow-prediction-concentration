r"""Score N6 (attack-cost figure) against its registration.

Registered: registrations/preregister_n6_attack_cost_2026-08-09.md.
Comparator artifacts, windows, and thresholds follow the registration.

Comparator alphas (registration section 2: "the SAME artifacts the paper
already cites for each model's Q_mean influence exponent on higgs,
restricted to the matching ns {64...512}"), fixed here pre-data:
- tabpfn: scripts/exp/t9l_arm0_inf_higgs.json (T9 arm 0 = shipped
  default v2.5, scheme-B position-clean Q_mean; reproduces production at
  rel <= 5.4e-6)
- tabicl: runs/2026-08-03T0932_k7-higgs-tabicl/metrics.json
- mitra:  runs/2026-08-03T0234_k7-higgs-mitra/metrics.json
- tabfm:  runs/2026-08-03T0144_k7-higgs-tabfm/metrics.json
alpha convention: negated per-seed OLS slope of log Q_mean on log n over
the ns present in {64,128,256,512}, mean and SE over that artifact's
seeds. beta convention: per-seed OLS slope of log b* on log n (NOT
negated; cost grows), censored cells excluded, mean and SE over seeds.

Predictions scored (registration section 3): N6.1 |beta - alpha| < 0.20
per model (4 units); N6.2 rank order of beta matches rank order of alpha
across the 4 models (Spearman rho = 1.0); N6.3 every beta positive at
>= 2 SE (1 unit); N6.4 at most one censored cell (1 unit); N6.5
descriptive b*/n. Kill rule (section 4) evaluated and printed verbatim.

Halts (exit non-zero unless --force-report): missing artifact; a model
with != 12 rows (4 ns x 3 seeds) net of logged single-class skips; a
comparator with < 3 usable ns; any b* below 1 or above its cell's n."""
from __future__ import annotations
import argparse, json, sys
import numpy as np

MODELS = ["tabpfn", "tabicl", "mitra", "tabfm"]
NS = [64, 128, 256, 512]
SEEDS = [0, 1, 2]
COMPARATOR = {
    "tabpfn": "scripts/exp/t9l_arm0_inf_higgs.json",
    "tabicl": "runs/2026-08-03T0932_k7-higgs-tabicl/metrics.json",
    "mitra": "runs/2026-08-03T0234_k7-higgs-mitra/metrics.json",
    "tabfm": "runs/2026-08-03T0144_k7-higgs-tabfm/metrics.json",
}
HALTS = []


def halt(m):
    HALTS.append(m)
    print(f"  HALT: {m}")


def alpha_qmean(path):
    try:
        rows = json.load(open(path))
    except FileNotFoundError:
        halt(f"missing comparator {path}")
        return None, None
    rows = [r for r in rows if r["n"] in NS]
    seeds = sorted({r["seed"] for r in rows})
    sl = []
    for s in seeds:
        sub = sorted([r for r in rows if r["seed"] == s], key=lambda r: r["n"])
        if len(sub) < 3:
            halt(f"{path}: seed {s} has {len(sub)} usable ns (< 3)")
            return None, None
        x = np.log([r["n"] for r in sub])
        sl.append(-np.polyfit(x, np.log([r["Q_mean"] for r in sub]), 1)[0])
    sl = np.array(sl)
    return float(sl.mean()), float(sl.std(ddof=1) / np.sqrt(len(sl)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-report", action="store_true")
    a = ap.parse_args()
    out = {"models": {}}
    print("== N6: budget exponent beta vs sensitivity exponent alpha ==")
    for m in MODELS:
        path = f"scripts/exp/n6_{m}_higgs.json"
        try:
            rows = json.load(open(path))
        except FileNotFoundError:
            halt(f"missing artifact {path}")
            continue
        if len(rows) != len(NS) * len(SEEDS):
            halt(f"{path}: {len(rows)} rows, registered {len(NS)*len(SEEDS)} "
                 f"(single-class skips must be logged and disclosed)")
        cens = [r for r in rows if r["censored"]]
        for r in rows:
            if r["b_star"] is not None and not (1.0 <= r["b_star"] <= r["n"]):
                halt(f"{path}: b*={r['b_star']} outside [1, n] at "
                     f"n={r['n']} seed={r['seed']}")
        sl = []
        for s in SEEDS:
            sub = sorted([r for r in rows if r["seed"] == s and r["b_star"]],
                         key=lambda r: r["n"])
            if len(sub) >= 3:
                x = np.log([r["n"] for r in sub])
                sl.append(float(np.polyfit(x, np.log([r["b_star"] for r in sub]), 1)[0]))
        if not sl:
            halt(f"{path}: no seed has >= 3 uncensored cells; beta unevaluable")
            continue
        arr = np.array(sl)
        beta = float(arr.mean())
        bse = float(arr.std(ddof=1) / np.sqrt(len(arr))) if len(arr) > 1 else 0.0
        al, ase = alpha_qmean(COMPARATOR[m])
        frac = {n: float(np.mean([r["b_star"] / r["n"] for r in rows
                                  if r["n"] == n and r["b_star"]] or [np.nan]))
                for n in NS}
        out["models"][m] = dict(beta=beta, beta_se=bse, beta_seeds=len(arr),
                                alpha=al, alpha_se=ase,
                                censored=len(cens), b_frac_by_n=frac)
        print(f"  {m:7s} beta {beta:+.3f} +/- {bse:.3f} ({len(arr)} seeds, "
              f"{len(cens)} censored) | alpha(Q_mean) "
              f"{al if al is None else round(al, 3)} +/- "
              f"{ase if ase is None else round(ase, 3)} | "
              f"|beta-alpha| {'-' if al is None else round(abs(beta-al), 3)}")

    preds = {}
    ms = out["models"]
    # N6.1 per model
    for m in MODELS:
        e = ms.get(m)
        if e is None or e["alpha"] is None:
            preds[f"N6.1-{m}"] = dict(text=f"|beta - alpha| < 0.20 ({m})",
                                      outcome="UNEVALUABLE")
            continue
        d = abs(e["beta"] - e["alpha"])
        preds[f"N6.1-{m}"] = dict(text=f"|beta - alpha| < 0.20 ({m})",
                                  diff=float(d),
                                  outcome="HIT" if d < 0.20 else "MISS")
    # N6.2 rank order
    have = [m for m in MODELS if ms.get(m) and ms[m]["alpha"] is not None]
    if len(have) == len(MODELS):
        b = np.array([ms[m]["beta"] for m in MODELS])
        al = np.array([ms[m]["alpha"] for m in MODELS])
        rb, ra = np.argsort(np.argsort(b)), np.argsort(np.argsort(al))
        rho = float(np.corrcoef(rb, ra)[0, 1])
        preds["N6.2"] = dict(text="rank order of beta matches rank order of "
                                  "alpha (rho = 1.0 over 4 models)",
                             rho=rho, beta_ranks=rb.tolist(),
                             alpha_ranks=ra.tolist(),
                             outcome="HIT" if rho == 1.0 else "MISS")
    else:
        preds["N6.2"] = dict(text="rank order match", outcome="UNEVALUABLE")
    # N6.3 all betas positive at >= 2 SE
    if len(ms) == len(MODELS):
        ok = all(v["beta"] > 0 and (v["beta_se"] == 0 or
                                    v["beta"] / v["beta_se"] >= 2)
                 for v in ms.values())
        preds["N6.3"] = dict(text="every beta positive at >= 2 SE",
                             outcome="HIT" if ok else "MISS")
    else:
        preds["N6.3"] = dict(text="every beta positive at >= 2 SE",
                             outcome="UNEVALUABLE")
    # N6.4 censoring
    if len(ms) == len(MODELS):
        nc = sum(v["censored"] for v in ms.values())
        preds["N6.4"] = dict(text="at most one censored cell", censored=nc,
                             outcome="HIT" if nc <= 1 else "MISS")
    else:
        preds["N6.4"] = dict(text="censoring", outcome="UNEVALUABLE")

    print("\n== registered predictions ==")
    for k in sorted(preds):
        p = preds[k]
        extra = {kk: vv for kk, vv in p.items() if kk not in ("text", "outcome")}
        print(f"  {k}: {p['outcome']}" + (f" {extra}" if extra else ""))

    # kill rule, verbatim from section 4
    n61_miss = sum(1 for m in MODELS
                   if preds[f"N6.1-{m}"]["outcome"] == "MISS")
    evaluable = all(preds[f"N6.1-{m}"]["outcome"] != "UNEVALUABLE"
                    for m in MODELS) and preds["N6.2"]["outcome"] != "UNEVALUABLE"
    if evaluable:
        if n61_miss >= 3 and preds["N6.2"]["outcome"] == "MISS":
            verdict = ("KILL FIRES: identity unsupported -> " +
                       ("publish as explicit negative (N6.3 holds)"
                        if preds["N6.3"]["outcome"] == "HIT"
                        else "DROP the figure (N6.3 also fails)"))
        elif n61_miss <= 1 and preds["N6.2"]["outcome"] == "HIT":
            verdict = "IDENTITY SUPPORTED: figure enters the draft (W2 fences binding)"
        else:
            verdict = ("INTERMEDIATE (registration maps only the two ends): "
                       "report per-model outcomes verbatim; figure decision "
                       "documented at integration with this line quoted")
    else:
        verdict = "UNEVALUABLE"
    print(f"\n  kill-rule verdict: {verdict}")
    out["predictions"] = preds
    out["verdict"] = verdict
    out["halts"] = HALTS
    json.dump(out, open("scripts/exp/n6_score.json", "w"), indent=1)
    hit = sum(1 for p in preds.values() if p["outcome"] == "HIT")
    miss = sum(1 for p in preds.values() if p["outcome"] == "MISS")
    print(f"  ledger: {hit} HIT / {miss} MISS / {len(preds)-hit-miss} "
          f"unevaluable -> scripts/exp/n6_score.json")
    if HALTS:
        print(f"\n{len(HALTS)} HALT(S):")
        for h in HALTS:
            print(f"  - {h}")
        if not a.force_report:
            sys.exit(1)


if __name__ == "__main__":
    main()
