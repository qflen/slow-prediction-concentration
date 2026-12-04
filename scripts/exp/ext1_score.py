r"""Scorer: extended-window spread arms.

Registered statistics (preregister_c5_extwindow_2026-08-11.md), verbatim:
per arm, (a) consistency gate: sd_mean recomputed from the stored
probability matrix must match the runner's value to 1e-9 relative per
cell (halt); (b) reproduction gate: base cells (n <= 1024) must match
the ask-4 artifact's sd_mean at relative difference <= 1e-3 per cell
(halt -> diagnosis before scoring); (c) extended-window slope: OLS of
log sd_mean on log n over the UNCONFOUNDED (V >= 3F) cells with
n >= 1024 (v2.5: {1024,2048,4096,8192}; tier: {1024,2048,4096});
(d) support-resampled 95 percent CI for that slope: paired-by-rep-index
resampling, B = 10_000, default_rng(0), degenerate-redraw rule, exactly
the spread_support_ci.py statistic restricted to the extended-window
unconfounded cells; (e) full-grid slope and CI over all unconfounded
cells, descriptive. Units E1-E8 scored against the registered
thresholds; tier arms score only if run.
"""
from __future__ import annotations
import argparse, json, os
import numpy as np

ARMS = {
    "v25-higgs": dict(new="scripts/exp/ext1_v25_higgs.json",
                      base="scripts/exp/ask4_v25_higgs_var.json", ext_min=2048),
    "v25-magic": dict(new="scripts/exp/ext1_v25_magic.json",
                      base="scripts/exp/ask4_v25_magic_var.json", ext_min=2048),
    "tabicl-higgs": dict(new="scripts/exp/ext1_tabicl_higgs.json",
                         base="scripts/exp/ask4_tabicl_higgs_var.json",
                         ext_min=2048, tier=True),
    "mitra-higgs": dict(new="scripts/exp/ext1_mitra_higgs.json",
                        base="scripts/exp/ask4_mitra_higgs_var.json",
                        ext_min=2048, tier=True),
}
B = 10_000


def sdmean_from_P(P, idx=None):
    M = P if idx is None else P[idx]
    return M.std(axis=0, ddof=1).mean()


def slope_and_ci(rows, rng_seed=0):
    ns = [r["n"] for r in rows]
    mats = [np.asarray(r["probs"]) for r in rows]
    v = [sdmean_from_P(P) for P in mats]
    point = float(np.polyfit(np.log(ns), np.log(v), 1)[0])
    R = rows[0]["reps"]
    rng = np.random.default_rng(rng_seed)
    sl, redrawn = [], 0
    while len(sl) < B:
        idx = rng.integers(0, R, R)
        vv = [sdmean_from_P(P, idx) for P in mats]
        if any(x <= 0 for x in vv):
            redrawn += 1
            continue
        sl.append(np.polyfit(np.log(ns), np.log(vv), 1)[0])
    sl = np.array(sl)
    return point, [float(np.percentile(sl, 2.5)), float(np.percentile(sl, 97.5))], \
        float((sl <= -0.5).mean()), redrawn


def score_arm(name, cfg):
    if not os.path.exists(cfg["new"]):
        return None
    rows = json.load(open(cfg["new"]))
    base = json.load(open(cfg["base"]))
    base_by_n = {r["n"]: r for r in base}
    out = dict(arm=name, cells=[r["n"] for r in rows],
               reps=sorted({r["reps"] for r in rows}))
    assert len(out["reps"]) == 1, f"{name}: mixed reps {out['reps']}"

    # (a) consistency gate
    for r in rows:
        P = np.asarray(r["probs"])
        rel = abs(sdmean_from_P(P) - r["sd_mean"]) / max(abs(r["sd_mean"]), 1e-30)
        if rel > 1e-9:
            raise SystemExit(f"HALT {name}: stored sd_mean mismatch at n={r['n']} "
                             f"(rel {rel:.2e})")

    # (b) reproduction gate on base cells (same R only; R differences are a
    # registered R=24 descope and are compared per-rep below instead)
    repro = []
    for r in rows:
        if r["n"] in base_by_n:
            b = base_by_n[r["n"]]
            if r["reps"] == b["reps"]:
                rel = abs(r["sd_mean"] - b["sd_mean"]) / max(abs(b["sd_mean"]), 1e-30)
            else:
                Pn = np.asarray(r["probs"])
                Pb = np.asarray(b["probs"])[:r["reps"]]
                num = np.abs(Pn - Pb).max()
                rel = float(num)  # max abs prob difference, stricter axis
            repro.append((r["n"], rel))
    out["repro_max_rel"] = float(max(rel for _, rel in repro)) if repro else None
    out["repro_per_cell"] = [[int(n), float(rel)] for n, rel in repro]
    out["repro_pass"] = bool(out["repro_max_rel"] is not None
                             and out["repro_max_rel"] <= 1e-3)
    if not out["repro_pass"]:
        raise SystemExit(f"HALT {name}: reproduction gate failed "
                         f"{out['repro_per_cell']}")

    # confounding
    unconf = [r for r in rows if "ratio" not in r or r["ratio"] >= 3.0]
    out["n_unconf"] = len(unconf)
    out["confounded_cells"] = [r["n"] for r in rows if r not in unconf]
    ext_cells_all = [r for r in rows if r["n"] >= cfg["ext_min"]]
    out["ext_cells_unconf"] = [r["n"] for r in ext_cells_all
                               if "ratio" not in r or r["ratio"] >= 3.0]
    out["ext_all_unconf"] = len(out["ext_cells_unconf"]) == len(ext_cells_all)

    # (c)+(d) extended-window fit (n >= 1024, unconfounded)
    extw = [r for r in unconf if r["n"] >= 1024]
    if len(extw) >= 3:
        p, ci, pat, rd = slope_and_ci(extw)
        out.update(ext_slope=p, ext_ci95=ci, ext_p_attain=pat,
                   ext_cells_fit=[r["n"] for r in extw], ext_redrawn=rd)
    else:
        out.update(ext_slope=None, note="fewer than 3 unconfounded extended-"
                                        "window cells: INCONCLUSIVE per registration")
    # (e) full-grid, descriptive
    if len(unconf) >= 3:
        p, ci, pat, rd = slope_and_ci(unconf)
        out.update(full_slope=p, full_ci95=ci, full_p_attain=pat)
    out["V_by_n"] = [[r["n"], round(r["sd_mean"], 5)] for r in rows]
    out["minVF"] = float(min(r["ratio"] for r in rows if "ratio" in r))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="scripts/exp/ext1_score.json")
    a = ap.parse_args()
    res = {}
    for name, cfg in ARMS.items():
        r = score_arm(name, cfg)
        if r is None:
            print(f"[{name}] artifact absent "
                  f"({'tier NOT-RUN' if cfg.get('tier') else 'MISSING'})")
            continue
        res[name] = r
        if r.get("ext_slope") is not None:
            print(f"[{name}] ext window {r.get('ext_cells_fit')}: "
                  f"slope {r.get('ext_slope'):+.4f} CI {r.get('ext_ci95')} "
                  f"P(attain) {r.get('ext_p_attain'):.3f} | full "
                  f"{r.get('full_slope'):+.4f} {r.get('full_ci95')} | "
                  f"repro max rel {r['repro_max_rel']:.2e} | minVF {r['minVF']:.0f}")
        else:
            print(f"[{name}] {r.get('note')} | full {r.get('full_slope'):+.4f} "
                  f"{r.get('full_ci95')} | repro max rel {r['repro_max_rel']:.2e} "
                  f"| minVF {r['minVF']:.0f}")

    units = []
    def unit(uid, desc, cond):
        units.append((uid, desc, "HIT" if cond else "MISS"))

    if "v25-higgs" in res and res["v25-higgs"].get("ext_slope") is not None:
        unit("E1", "v25-higgs ext slope > -0.5",
             res["v25-higgs"]["ext_slope"] > -0.5)
        unit("E3", "v25-higgs ext CI entirely above -0.5",
             res["v25-higgs"]["ext_ci95"][0] > -0.5)
    if "v25-magic" in res and res["v25-magic"].get("ext_slope") is not None:
        unit("E2", "v25-magic ext slope > -0.5",
             res["v25-magic"]["ext_slope"] > -0.5)
        unit("E4", "v25-magic ext CI entirely above -0.5",
             res["v25-magic"]["ext_ci95"][0] > -0.5)
    if "v25-higgs" in res and "v25-magic" in res:
        unit("E5", "every v2.5 extension cell (n>=2048) unconfounded",
             res["v25-higgs"]["ext_all_unconf"] and res["v25-magic"]["ext_all_unconf"])
        unit("E6", "both v2.5 reproduction gates <= 1e-3",
             res["v25-higgs"]["repro_pass"] and res["v25-magic"]["repro_pass"])
    if "tabicl-higgs" in res and res["tabicl-higgs"].get("ext_slope") is not None:
        unit("E7", "tabicl-higgs ext slope > -0.5",
             res["tabicl-higgs"]["ext_slope"] > -0.5)
    if "mitra-higgs" in res and res["mitra-higgs"].get("ext_slope") is not None:
        unit("E8", "mitra-higgs ext slope > -0.5",
             res["mitra-higgs"]["ext_slope"] > -0.5)

    print("\n=== registered units ===")
    hits = sum(1 for *_ , o in units if o == "HIT")
    for uid, desc, o in units:
        print(f"  {uid}: {desc}: {o}")
    print(f"  ledger: {hits} HIT + {len(units) - hits} MISS")
    res["_units"] = [dict(id=u, desc=d, outcome=o) for u, d, o in units]
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
