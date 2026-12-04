r"""Score the additional validation arms (preregister_c7_closures_2026-08-18.md).

A. TabICLv2 magic spread: K10 row (slope over unconfounded cells; 10^4
   query bootstrap; paired support-resampling CI + P(attain); 1e-9 gate).
B. Defingerprinted extension spread (k10b arm A) vs the stored ext1 arm 0:
   per-n level ratios (paired seeds), shipped-window and extension-window
   slopes of both, delta with paired draw-index resampling CI.
D. TabFM-magic all-deletion maximum: per-seed OLS over 64-512, sampled (K11 k=32)
   vs exact (k=n), both scales where present; t vs 1/2; paired deltas.
E. Mitra-higgs 4096: merge with ext1 part1; full-grid and 1024-4096
   slopes with support CIs; local slope 2048->4096.
Units A1-A3, B1-B4, D1-D2, E1-E3."""
from __future__ import annotations
import argparse, json, os
import numpy as np

B = 10_000
NS4 = [64, 128, 256, 512]


def sdmean(P, idx=None):
    M = P if idx is None else P[idx]
    return M.std(axis=0, ddof=1).mean()


def slope(ns, v):
    return float(np.polyfit(np.log(ns), np.log(v), 1)[0])


def k10_row(rows, unconf_only=True):
    for r in rows:
        P = np.asarray(r["probs"])
        rel = abs(sdmean(P) - r["sd_mean"]) / max(abs(r["sd_mean"]), 1e-30)
        if rel > 1e-9:
            raise SystemExit(f"HALT: sd_mean mismatch n={r['n']} rel {rel:.2e}")
    use = [r for r in rows if (not unconf_only) or r.get("ratio", 1e9) >= 3.0]
    ns = [r["n"] for r in use]; mats = [np.asarray(r["probs"]) for r in use]
    if len(ns) < 3:
        return dict(inconclusive=True, cells=[r["n"] for r in rows])
    pt = slope(ns, [sdmean(M) for M in mats])
    R = rows[0]["reps"]; rng = np.random.default_rng(0)
    Sq = np.array([r["sd_per_query"] for r in use]); Q = Sq.shape[1]
    qs = np.array([slope(ns, Sq[:, rng.integers(0, Q, Q)].mean(axis=1)) for _ in range(B)])
    rng = np.random.default_rng(0); ss = []
    while len(ss) < B:
        idx = rng.integers(0, R, R)
        vv = [sdmean(M, idx) for M in mats]
        if any(x <= 0 for x in vv):
            continue
        ss.append(slope(ns, vv))
    ss = np.array(ss)
    return dict(cells=ns, reps=R, slope=pt,
                query_ci95=[float(np.percentile(qs, 2.5)), float(np.percentile(qs, 97.5))],
                support_ci95=[float(np.percentile(ss, 2.5)), float(np.percentile(ss, 97.5))],
                p_attain=float((ss <= -0.5).mean()),
                ratios={str(r["n"]): r.get("ratio") for r in rows},
                levels={str(r["n"]): r["sd_mean"] for r in rows})


def per_seed_alphas(rows, stat, ns=NS4):
    out = []
    for s in range(6):
        sub = sorted([r for r in rows if r["seed"] == s and r["n"] in ns], key=lambda r: r["n"])
        if len(sub) < 3 or stat not in sub[0]:
            return None
        out.append(-np.polyfit(np.log([r["n"] for r in sub]), np.log([r[stat] for r in sub]), 1)[0])
    return np.array(out)


def summarize(a):
    m = float(a.mean()); se = float(a.std(ddof=1) / np.sqrt(len(a)))
    t = (m - 0.5) / se
    return dict(alpha=m, se=se, t=float(t), cls="below" if t <= -3 else ("above" if t >= 3 else "unclassified"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="scripts/exp/c7_score.json")
    a = ap.parse_args()
    out = {"units": {}}
    U = out["units"]

    # ---- A -----------------------------------------------------------------
    pA = "scripts/exp/c7_tabicl_magic_var.json"
    if os.path.exists(pA):
        rows = json.load(open(pA)); res = k10_row(rows); out["A"] = res
        if not res.get("inconclusive"):
            U["A1"] = dict(pred="tabicl-magic slope > -0.5", value=res["slope"], outcome="HIT" if res["slope"] > -0.5 else "MISS")
            U["A2"] = dict(pred="support CI above -0.5", value=res["support_ci95"], outcome="HIT" if res["support_ci95"][0] > -0.5 else "MISS")
        U["A3"] = dict(pred="all cells unconfounded", value=res.get("ratios"),
                       outcome="HIT" if all((v or 0) >= 3 for v in res.get("ratios", {}).values()) else "MISS")
        print(f"[A] tabicl-magic: {json.dumps({k: v for k, v in res.items() if k != 'levels'})}")

    # ---- B -----------------------------------------------------------------
    for ds, unit_ratio, unit_delta in [("magic", "B1", "B2"), ("higgs", None, "B3")]:
        pB = f"scripts/exp/c7_v25A_{ds}_var.json"; p0 = f"scripts/exp/ext1_v25_{ds}.json"
        if not os.path.exists(pB):
            continue
        rA = {r["n"]: r for r in json.load(open(pB))}; r0 = {r["n"]: r for r in json.load(open(p0))}
        for r in rA.values():
            P = np.asarray(r["probs"]); rel = abs(sdmean(P) - r["sd_mean"]) / max(abs(r["sd_mean"]), 1e-30)
            if rel > 1e-9:
                raise SystemExit(f"HALT B {ds}: sd_mean mismatch n={r['n']}")
        ns = sorted(set(rA) & set(r0))
        ratios = {n: rA[n]["sd_mean"] / r0[n]["sd_mean"] for n in ns}
        ext = [n for n in ns if n >= 1024]; ship = [n for n in ns if n <= 1024]
        R = 48; rng = np.random.default_rng(0)
        def slopes(cells, idx=None):
            return (slope(cells, [sdmean(np.asarray(rA[n]["probs"]), idx) for n in cells]),
                    slope(cells, [sdmean(np.asarray(r0[n]["probs"]), idx) for n in cells]))
        sA_ext, s0_ext = slopes(ext); sA_sh, s0_sh = slopes(ship)
        d_ext = np.array([np.subtract(*slopes(ext, rng.integers(0, R, R))) for _ in range(B)])
        entry = dict(cells=ns, level_ratios={str(n): float(v) for n, v in ratios.items()},
                     ext_slope_A=sA_ext, ext_slope_0=s0_ext, ext_delta=sA_ext - s0_ext,
                     ext_delta_ci95=[float(np.percentile(d_ext, 2.5)), float(np.percentile(d_ext, 97.5))],
                     shipped_slope_A=sA_sh, shipped_slope_0=s0_sh)
        out[f"B_{ds}"] = entry
        if unit_ratio:
            U[unit_ratio] = dict(pred=f"{ds} level ratios in [0.95,1.05] at every n", value=entry["level_ratios"],
                                 outcome="HIT" if all(0.95 <= v <= 1.05 for v in ratios.values()) else "MISS")
        U[unit_delta] = dict(pred=f"{ds} extension-window slope delta within +/-0.05", value=entry["ext_delta"],
                             outcome="HIT" if abs(entry["ext_delta"]) <= 0.05 else "MISS")
        print(f"[B] {ds}: ratios {[round(v, 3) for v in ratios.values()]}; ext slope A {sA_ext:+.3f} vs 0 {s0_ext:+.3f} "
              f"(delta {entry['ext_delta']:+.3f} [{entry['ext_delta_ci95'][0]:+.3f}, {entry['ext_delta_ci95'][1]:+.3f}]); "
              f"shipped {sA_sh:+.3f} vs {s0_sh:+.3f}")
    # B4 gates from logs
    g = []
    for ds in ["magic", "higgs"]:
        lp = f"scripts/exp/c7_v25A_{ds}_var.log"
        if os.path.exists(lp):
            lines = [l for l in open(lp) if "t9 arm A" in l]
            g.append(bool(lines) and "max|dp|=0.00e+00" in lines[-1] and "max|dp|=0.0000" not in lines[-1].split("effect")[-1])
    if g:
        U["B4"] = dict(pred="t9 gates pass on both datasets", value=g, outcome="HIT" if len(g) == 2 and all(g) else "MISS")

    # ---- D -----------------------------------------------------------------
    pD = "scripts/exp/c7_exact_tabfm_magic.json"; pK = "scripts/exp/k11_magic_tabfm.json"
    if os.path.exists(pD):
        ex = json.load(open(pD)); pr = json.load(open(pK))
        for r in ex:
            if r["n"] in NS4 and r.get("k") != r["n"]:
                raise SystemExit(f"HALT D: n={r['n']} seed={r['seed']} k={r.get('k')} != n")
        have = {(r["n"], r["seed"]) for r in ex if r["n"] in NS4}
        if have != {(n, s) for n in NS4 for s in range(6)}:
            raise SystemExit(f"HALT D: incomplete cells {sorted({(n, s) for n in NS4 for s in range(6)} - have)}")
        entry = {}
        for stat in ["Q_pair_max", "Q_max", "Q_pair", "Q_mean"]:
            for suf in ["", "_p"]:
                key = stat + suf
                ae, ap_ = per_seed_alphas(ex, key), per_seed_alphas(pr, key)
                if ae is None or ap_ is None:
                    continue
                d = ae - ap_
                entry[key] = dict(exact=summarize(ae), sampled=summarize(ap_),
                                  paired_delta=[float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))])
                print(f"[D] {key:13s} sampled {ap_.mean():.3f} ({ap_.std(ddof=1)/np.sqrt(6):.3f}) -> exact {ae.mean():.3f} "
                      f"({ae.std(ddof=1)/np.sqrt(6):.3f}) t {entry[key]['exact']['t']:+.2f} {entry[key]['exact']['cls']}; delta {d.mean():+.3f}")
        out["D"] = entry
        U["D1"] = dict(pred="exact-sup alpha(Q_pair_max) magic not above at 3 SE", value=entry["Q_pair_max"]["exact"],
                       outcome="HIT" if entry["Q_pair_max"]["exact"]["cls"] != "above" else "MISS")
        dd = [abs(entry[k]["paired_delta"][0]) for k in ["Q_pair", "Q_mean"] if k in entry]
        U["D2"] = dict(pred="mean-type paired deltas within +/-0.05", value=dd, outcome="HIT" if all(x <= 0.05 for x in dd) else "MISS")

    # ---- E -----------------------------------------------------------------
    pE = "scripts/exp/c7_mitra_higgs_4096.json"; p1 = "scripts/exp/ext1_mitra_higgs_part1.json"
    if os.path.exists(pE):
        rows = json.load(open(p1)) + json.load(open(pE)); rows.sort(key=lambda r: r["n"])
        json.dump(rows, open("scripts/exp/c7_mitra_higgs_merged.json", "w"))
        full = k10_row(rows); ext_rows = [r for r in rows if r["n"] >= 1024]
        ext = k10_row(ext_rows)
        sd = {r["n"]: r["sd_mean"] for r in rows}
        loc = float(np.log(sd[4096] / sd[2048]) / np.log(2)) if 4096 in sd else None
        out["E"] = dict(full=full, ext=ext, local_2048_4096=loc, cells=[r["n"] for r in rows])
        U["E1"] = dict(pred="mitra-higgs full-grid slope > -0.5", value=full.get("slope"), outcome="HIT" if full.get("slope", -1) > -0.5 else "MISS")
        U["E2"] = dict(pred="local slope 2048->4096 > -0.5", value=loc, outcome="HIT" if (loc is not None and loc > -0.5) else "MISS")
        if not ext.get("inconclusive"):
            U["E3"] = dict(pred="ext-window (1024-4096) slope > -0.5 with support CI above", value=[ext["slope"], ext["support_ci95"]],
                           outcome="HIT" if (ext["slope"] > -0.5 and ext["support_ci95"][0] > -0.5) else "MISS")
        print(f"[E] mitra-higgs full {full.get('slope')}, ext {ext.get('slope')} {ext.get('support_ci95')}, local {loc}")

    for k, u in U.items():
        print(f"[unit] {k}: {u['pred']} -> {u['outcome']} ({u['value']})")
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
