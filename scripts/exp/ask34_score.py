r"""Score asks 3 and 4 against their registration.

Registered: registrations/preregister_asks_1_4_2026-08-09.md,
sections "Ask 3" and "Ask 4". 

Ask 3 (Mitra-magic spread): P3.1 slope over unconfounded cells > -0.5;
P3.2 all 5 cells unconfounded (V >= 3F); P3.3 |slope_magic -
slope_higgs| < 0.25 against the production Mitra-higgs slope, refit here
from that run's artifact under the identical rule rather than quoted.

Ask 4 (support-resampled CIs): P4.1 every rerun cell reproduces its
production sd_mean within 1e-3 relative (HALT on failure); P4.2-P4.5 the
paired support-resampled 95 percent CI from spread_support_ci.py (which
carries the bootstrap convention); P4.6 the ask-A artifact contract
(raw per-support probabilities, seeds and indices per draw, >= 24 draws
in every reported cell).

Slope convention, verbatim from K10: OLS of log(sd_mean) on log(n) over
cells with V/F >= 3 (all cells when a file carries no floors)."""
from __future__ import annotations
import argparse, json, os, sys
import numpy as np

# ask 4: (label, rerun artifact, production comparator, expected reps)
ASK4 = [
    ("v25-higgs", "scripts/exp/ask4_v25_higgs_var.json",
     "runs/2026-08-04T1016_k10c-v25-higgs/metrics.json", 48),
    ("v25-magic", "scripts/exp/ask4_v25_magic_var.json",
     "runs/2026-08-04T1017_k10c-v25-magic/metrics.json", 48),
    ("v3-higgs", "scripts/exp/ask4_v3_higgs_var.json",
     "runs/2026-08-04T1018_k10c-v3-higgs/metrics.json", 24),
    ("mitra-higgs", "scripts/exp/ask4_mitra_higgs_var.json",
     "runs/2026-08-03T1444_k10-mitra/metrics.json", 24),
    ("tabicl-higgs", "scripts/exp/ask4_tabicl_higgs_var.json",
     "runs/2026-08-03T1353_k10-tabicl/metrics.json", 24),
    ("g8full-higgs", "scripts/exp/ask4_g8full_higgs_var.json",
     "runs/2026-08-05T0621_g8-full-higgs/metrics.json", 24),
]
FLAGSHIP = {"v25-higgs", "v25-magic", "mitra-higgs"}
# P4.2-P4.5 map arm -> (prediction id, requirement)
CI_PRED = {"v25-magic": ("P4.2", "above"), "v25-higgs": ("P4.3a", "above"),
           "mitra-higgs": ("P4.3b", "above"), "tabicl-higgs": ("P4.3c", "above"),
           "v3-higgs": ("P4.4", "above"), "g8full-higgs": ("P4.5", "contains")}

HALTS = []


def halt(m):
    HALTS.append(m)
    print(f"  HALT: {m}")


def load(path):
    try:
        return json.load(open(path))
    except FileNotFoundError:
        halt(f"missing artifact {path}")
        return None


def slope(rows):
    ok = [r for r in rows if r.get("ratio", 1e9) >= 3.0]
    if len(ok) < 3:
        return None, ok
    x = np.log([r["n"] for r in ok])
    y = np.log([r["sd_mean"] for r in ok])
    return float(np.polyfit(x, y, 1)[0]), ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force-report", action="store_true")
    a = ap.parse_args()
    preds, out = {}, {}

    print("== ask 3: Mitra-magic spread ==")
    m3 = load("scripts/exp/ask3_mitra_magic_var.json")
    if m3 is not None:
        if len(m3) != 5:
            halt(f"ask 3 has {len(m3)} cells, registered 5")
        s3, ok3 = slope(m3)
        print("  V(n) = " + " ".join(f"{r['sd_mean']:.5f}" for r in m3))
        print("  V/F  = " + " ".join(f"{r['ratio']:.0f}" for r in m3))
        preds["P3.1"] = dict(text="Mitra-magic slope > -0.5 (non-attainment)",
                             slope=s3, cells=len(ok3),
                             outcome=("UNEVALUABLE" if s3 is None else
                                      "HIT" if s3 > -0.5 else "MISS"))
        preds["P3.2"] = dict(text="all 5 cells unconfounded (V >= 3F)",
                             unconfounded=len(ok3),
                             outcome="HIT" if len(ok3) == 5 else "MISS")
        print(f"  P3.1: slope {s3 if s3 is None else round(s3, 3)} over "
              f"{len(ok3)} cells -> {preds['P3.1']['outcome']}")
        print(f"  P3.2: {len(ok3)}/5 unconfounded -> {preds['P3.2']['outcome']}")
        hg = load("runs/2026-08-03T1444_k10-mitra/metrics.json")
        if hg is not None and s3 is not None:
            sh, _ = slope(hg)
            d = abs(s3 - sh)
            preds["P3.3"] = dict(
                text="|slope_magic - slope_higgs| < 0.25",
                slope_magic=s3, slope_higgs=sh, diff=float(d),
                outcome="HIT" if d < 0.25 else "MISS")
            print(f"  P3.3: |{s3:.3f} - {sh:.3f}| = {d:.3f} -> "
                  f"{preds['P3.3']['outcome']}")
        out["ask3"] = dict(slope=s3, cells=[r["n"] for r in (ok3 or [])])

    print("\n== ask 4: reproduction + support-resampled CIs ==")
    repro, ci_rows, artifact_ok = {}, {}, {}
    for label, path, prod_path, reps in ASK4:
        rows = load(path)
        prod = load(prod_path)
        if rows is None or prod is None:
            continue
        if rows and rows[0].get("reps") != reps:
            halt(f"{label}: reps={rows[0].get('reps')}, registered {reps}")
        # P4.1 reproduction, per matched n
        worst, per_n = 0.0, {}
        pmap = {r["n"]: r for r in prod}
        for r in rows:
            p = pmap.get(r["n"])
            if p is None:
                continue
            rel = abs(r["sd_mean"] - p["sd_mean"]) / max(abs(p["sd_mean"]), 1e-30)
            per_n[r["n"]] = float(rel)
            worst = max(worst, rel)
        repro[label] = dict(worst=float(worst), per_n=per_n,
                            ok=bool(worst <= 1e-3))
        print(f"  {label:13s} reproduction worst rel = {worst:.2e} "
              f"{'OK' if worst <= 1e-3 else 'FAIL'}")
        if worst > 1e-3:
            halt(f"{label}: production reproduction {worst:.2e} > 1e-3 "
                 f"(registered halt, diagnosis required before scoring)")
        # P4.6 artifact contract
        need = ("probs", "support_seeds", "support_indices")
        has = all(all(k in r for k in need) for r in rows)
        draws = min((len(r.get("probs", [])) for r in rows), default=0)
        artifact_ok[label] = dict(fields=has, min_draws=draws,
                                  flagship=label in FLAGSHIP)
        # CI, from the committed scorer's output
        ci_path = path.replace(".json", "_supportci.json")
        if os.path.exists(ci_path):
            ci_rows[label] = json.load(open(ci_path))
    preds["P4.1"] = dict(
        text="every rerun cell reproduces production sd_mean within 1e-3 relative",
        per_arm=repro,
        outcome=("UNEVALUABLE" if not repro else
                 "HIT" if all(v["ok"] for v in repro.values()) else "MISS"))
    print(f"  P4.1 -> {preds['P4.1']['outcome']}")

    for label, (pid, req) in CI_PRED.items():
        ci = ci_rows.get(label)
        if ci is None:
            preds[pid] = dict(text=f"{label} support CI {req} -0.5",
                              outcome="UNEVALUABLE")
            continue
        lo, hi = ci["paired_ci95"]
        if req == "above":
            ok = lo > -0.5 and hi > -0.5
        else:
            ok = lo <= -0.5 <= hi
        preds[pid] = dict(text=f"{label} paired support CI {req} -0.5",
                          ci=[lo, hi], point=ci["point_slope"],
                          p_attain=ci["paired_p_attain"],
                          outcome="HIT" if ok else "MISS")
        print(f"  {pid} {label:13s} point {ci['point_slope']:+.3f} "
              f"CI [{lo:+.3f}, {hi:+.3f}] P(attain)={ci['paired_p_attain']:.3f}"
              f" -> {preds[pid]['outcome']}")

    fl = {k: v for k, v in artifact_ok.items() if v["flagship"]}
    preds["P4.6"] = dict(
        text="ask-A contract: raw per-support probabilities with seeds and "
             "indices, >= 24 draws in every flagship cell",
        per_arm=artifact_ok,
        outcome=("UNEVALUABLE" if not fl else
                 "HIT" if all(v["fields"] and v["min_draws"] >= 24
                              for v in fl.values()) else "MISS"))
    print(f"  P4.6 -> {preds['P4.6']['outcome']} "
          f"(flagship min draws: " +
          ", ".join(f"{k} {v['min_draws']}" for k, v in fl.items()) + ")")

    out["predictions"] = preds
    out["halts"] = HALTS
    json.dump(out, open("scripts/exp/ask34_score.json", "w"), indent=1)
    hit = sum(1 for p in preds.values() if p["outcome"] == "HIT")
    miss = sum(1 for p in preds.values() if p["outcome"] == "MISS")
    print(f"\n  ledger: {hit} HIT / {miss} MISS / "
          f"{len(preds)-hit-miss} unevaluable -> scripts/exp/ask34_score.json")
    if HALTS:
        print(f"\n{len(HALTS)} HALT(S):")
        for h in HALTS:
            print(f"  - {h}")
        if not a.force_report:
            sys.exit(1)


if __name__ == "__main__":
    main()
