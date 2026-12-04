r"""Scorer: overlap-robust extension crossings.

Registered statistics (preregister_c6_overlap_2026-08-18.md), verbatim.

Stage a (analysis-only, from the stored matrices of amd1-v1-var-* and
ext1-v25-*): per n, mean pairwise shared fraction f_bar; the rho(f)
regression c_rs = a + beta (f_rs - f_bar) over all C(48,2) pairs, c_rs the
query-averaged product of draw-centred predictions; lambda = beta /
V_meas; kappa_a = log(1 + lambda f_bar) / (-log(1 - f_bar)); delete-one-
draw jackknife SEs; pooled kappa_a over the extension cells by inverse
jackknife variance. Consistency gates: sd_mean to 1e-9 relative; f_bar at
the extension cells within 0.05 pp of the App D printed values.

Stage b (disjoint arms, ovl_disjoint.py outputs): per n, V_ovl (stored,
48 draws), V_disj (query-mean over partitions of the within-partition
ddof=1 variance across the m disjoint blocks), V_all (all P m blocks,
divided by the linear-model within-partition factor); SD ratio
sqrt(V_disj/V_ovl) vs (1 - f_bar)^(-1/2); kappa_b(n) = log(V_disj/V_ovl)
/ (-log(1 - f_bar)); B = 10^4 replicates (default_rng(0)) resampling
stored draw indices (paired across cells and with the slope replicates)
and partition indices independently; percentile 95%; pooled kappa_b =
WLS slope through the origin of log(V_disj/V_ovl) on -log(1 - f_bar)
over the primary cells (weights = inverse replicate variance), with the
n = 4096 cell alone as sensitivity.

Correction: slope_corr = slope_meas + kappa_hat Delta_lin, Delta_lin the
OLS slope of -(1/2) log(1 - f_bar(n)) on log n over the four extension
cells; interval from slope_meas^(b) + kappa_b,pool^(b) Delta_lin;
P(attain) = fraction <= -1/2; classification RESOLVED-ATTAIN / AT-THE-BAR
/ SHORT. Units O1-O9 scored against the registered thresholds.
"""
from __future__ import annotations
import argparse, itertools, json, os
import numpy as np

B = 10_000
STORED = {
    ("v25", "magic"): "scripts/exp/ext1_v25_magic.json",
    ("v1", "magic"): "scripts/exp/amd1_v1_var_magic.json",
    ("v25", "higgs"): "scripts/exp/ext1_v25_higgs.json",
    ("v1", "higgs"): "scripts/exp/amd1_v1_var_higgs.json",
}
DISJ = {k: f"scripts/exp/ovl_{k[0]}_{k[1]}.json" for k in STORED}
POOL = {"magic": 15216, "higgs": 40000}
EXT = [1024, 2048, 4096, 8192]
PRINTED_FBAR = {("magic", 1024): 6.78, ("magic", 2048): 13.49,
                ("magic", 4096): 26.93, ("magic", 8192): 53.84,
                ("higgs", 1024): 2.56, ("higgs", 8192): 20.48}


def fbar_and_pairs(si):
    """Mean pairwise shared fraction and per-pair fractions (upper triangle)."""
    S = [set(int(v) for v in s) for s in si]
    n = len(si[0]); R = len(S)
    f = np.empty(R * (R - 1) // 2)
    for t, (r, s) in enumerate(itertools.combinations(range(R), 2)):
        f[t] = len(S[r] & S[s]) / n
    return float(f.mean()), f


def stage_a_cell(P, f_pairs, R):
    """beta (OLS slope of c_rs on f_rs), lambda, kappa_a with jackknife SEs."""
    def est(P, f_pairs, keep):
        M = P[keep]
        Rk = len(keep)
        pbar = M.mean(axis=0)
        E = M - pbar
        pairs = list(itertools.combinations(range(Rk), 2))
        c = np.array([(E[r] * E[s]).mean() for r, s in pairs])
        # map kept-draw pairs to the stored pair fractions
        # (f_pairs indexed by combinations over the FULL R draws)
        idx_full = {pr: t for t, pr in enumerate(itertools.combinations(range(R), 2))}
        f = np.array([f_pairs[idx_full[(keep[r], keep[s])]] for r, s in pairs])
        fb = f.mean()
        X = np.column_stack([np.ones_like(f), f - fb])
        coef = np.linalg.lstsq(X, c, rcond=None)[0]
        beta = coef[1]
        V = M.var(axis=0, ddof=1).mean()
        lam = beta / V
        arg = 1.0 + lam * fb
        kap = np.log(arg) / (-np.log(1.0 - fb)) if arg > 0 else np.nan
        return beta, lam, kap, V, fb
    full = list(range(R))
    b0, l0, k0, V0, fb0 = est(P, f_pairs, full)
    jb, jk = [], []
    for d in range(R):
        keep = [r for r in full if r != d]
        b, l, k, _, _ = est(P, f_pairs, keep)
        jb.append(b); jk.append(k)
    jb, jk = np.array(jb), np.array(jk)
    se_b = np.sqrt((R - 1) / R * ((jb - jb.mean()) ** 2).sum())
    okk = np.isfinite(jk)
    se_k = np.sqrt((R - 1) / R * ((jk[okk] - jk[okk].mean()) ** 2).sum()) if okk.sum() > 2 else np.nan
    return dict(beta=float(b0), beta_se=float(se_b), lam=float(l0),
                kappa_a=float(k0), kappa_a_se=float(se_k), V_meas=float(V0),
                f_bar_pairs=float(fb0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["a", "b", "all"], default="all")
    ap.add_argument("--b", type=int, default=B)
    ap.add_argument("--out", default="scripts/exp/ovl_score.json")
    a = ap.parse_args()
    out = {"stage_a": {}, "stage_b": {}, "corrections": {}, "units": {}}
    rng = np.random.default_rng(0)

    stored = {}
    for key, path in STORED.items():
        rows = json.load(open(path))
        for r in rows:
            P = np.asarray(r["probs"])
            rel = abs(P.std(axis=0, ddof=1).mean() - r["sd_mean"]) / max(abs(r["sd_mean"]), 1e-30)
            if rel > 1e-9:
                raise SystemExit(f"HALT {key}: stored sd_mean mismatch at n={r['n']} rel {rel:.2e}")
        stored[key] = {r["n"]: r for r in rows}

    # ---- f_bar and stage a ------------------------------------------------
    fbar = {}
    for key, cells in stored.items():
        model, ds = key
        res = {}
        for n, r in sorted(cells.items()):
            fb, fp = fbar_and_pairs(r["support_indices"])
            fbar[(key, n)] = (fb, fp)
            if (ds, n) in PRINTED_FBAR:
                if abs(100 * fb - PRINTED_FBAR[(ds, n)]) > 0.05:
                    raise SystemExit(f"HALT {key} n={n}: f_bar {100*fb:.3f} vs printed "
                                     f"{PRINTED_FBAR[(ds, n)]}")
            if a.stage in ("a", "all"):
                P = np.asarray(r["probs"])
                cell = stage_a_cell(P, fp, P.shape[0])
                cell["f_bar"] = fb
                res[n] = cell
        if a.stage in ("a", "all"):
            ext = [res[n] for n in EXT if n in res and np.isfinite(res[n]["kappa_a"])
                   and np.isfinite(res[n]["kappa_a_se"]) and res[n]["kappa_a_se"] > 0]
            if ext:
                w = np.array([1 / c["kappa_a_se"] ** 2 for c in ext])
                k = np.array([c["kappa_a"] for c in ext])
                pooled = float((w * k).sum() / w.sum()); pse = float(np.sqrt(1 / w.sum()))
            else:
                pooled, pse = np.nan, np.nan
            out["stage_a"][f"{model}-{ds}"] = dict(
                per_n={str(n): c for n, c in res.items()},
                kappa_a_pool=pooled, kappa_a_pool_se=pse,
                kappa_a_8192=res.get(8192, {}).get("kappa_a", np.nan),
                kappa_a_8192_se=res.get(8192, {}).get("kappa_a_se", np.nan))
            print(f"[stage a] {model}-{ds}: pooled kappa_a = {pooled:.3f} +/- {pse:.3f}; "
                  + "; ".join(f"n={n}: kappa_a {c['kappa_a']:+.2f} ({c['kappa_a_se']:.2f}), "
                              f"lam {c['lam']:+.2f}" for n, c in res.items()))
    if a.stage == "a":
        json.dump(out, open(a.out, "w"), indent=1, default=float)
        return

    # ---- stage b ------------------------------------------------------------
    # paired draw-index replicate stream (one idx per replicate, applied to
    # every stored cell of an arm: the spread_support_ci.py convention)
    kappa_pool = {}
    for key in STORED:
        model, ds = key
        path = DISJ[key]
        if not os.path.exists(path):
            print(f"[stage b] {model}-{ds}: no disjoint artifact, skipped")
            continue
        drows = json.load(open(path))
        S = stored[key]
        R = 48
        idx_stream = rng.integers(0, R, (a.b, R))
        per_n = {}
        logs_pt, logs_rep, xs = [], [], []
        for d in drows:
            n = d["n"]; N = d["N"]; m = d["m"]; P = d["P"]
            fb = fbar[(key, n)][0]
            x = -np.log(1.0 - fb)
            Pr = np.asarray(d["probs"])          # P x m x Q
            Po = np.asarray(S[n]["probs"])       # R x Q
            v_ovl = Po.var(axis=0, ddof=1).mean()
            v_disj = np.nanmean(np.nanvar(Pr, axis=1, ddof=1), axis=0).mean()
            fac = 1.0 + (m - 1) / (P * m - 1) * n / (N - n)
            v_all = Pr.reshape(P * m, -1).var(axis=0, ddof=1).mean() / fac
            # replicates
            pidx = rng.integers(0, P, (a.b, P))
            lr = np.empty(a.b); lr2 = np.empty(a.b); redrawn = 0
            for b in range(a.b):
                vo = Po[idx_stream[b]].var(axis=0, ddof=1).mean()
                vd = np.nanmean(np.nanvar(Pr[pidx[b]], axis=1, ddof=1), axis=0).mean()
                va = Pr[pidx[b]].reshape(P * m, -1).var(axis=0, ddof=1).mean() / fac
                if vo <= 0 or vd <= 0:
                    redrawn += 1
                    # redraw both streams for this replicate
                    while True:
                        idx_stream[b] = rng.integers(0, R, R)
                        pidx[b] = rng.integers(0, P, P)
                        vo = Po[idx_stream[b]].var(axis=0, ddof=1).mean()
                        vd = np.nanmean(np.nanvar(Pr[pidx[b]], axis=1, ddof=1), axis=0).mean()
                        va = Pr[pidx[b]].reshape(P * m, -1).var(axis=0, ddof=1).mean() / fac
                        if vo > 0 and vd > 0:
                            break
                lr[b] = np.log(vd / vo); lr2[b] = np.log(vd / va)
            k_pt = np.log(v_disj / v_ovl) / x
            k_rep = lr / x
            per_n[n] = dict(
                n=n, m=m, P=P, fits=P * m, f_bar=fb, x=float(x),
                v_ovl=float(v_ovl), v_disj=float(v_disj), v_all=float(v_all),
                lin_factor_within=float(fac),
                sd_ratio=float(np.sqrt(v_disj / v_ovl)),
                sd_ratio_ci=[float(np.exp(np.percentile(lr, 2.5) / 2)),
                             float(np.exp(np.percentile(lr, 97.5) / 2))],
                sd_ratio_lin_extreme=float((1 - fb) ** -0.5),
                kappa_b=float(k_pt),
                kappa_b_ci=[float(np.percentile(k_rep, 2.5)), float(np.percentile(k_rep, 97.5))],
                kappa_b_se=float(k_rep.std(ddof=1)),
                kappa_b_within=float(np.log(v_disj / v_all) / x),
                kappa_b_within_ci=[float(np.percentile(lr2 / x, 2.5)),
                                   float(np.percentile(lr2 / x, 97.5))],
                v_all_over_v_ovl=float(v_all / v_ovl),
                gate_max_dp=d["gate_max_dp"], redrawn=redrawn)
            logs_pt.append(np.log(v_disj / v_ovl)); logs_rep.append(lr); xs.append(x)
            print(f"[stage b] {model}-{ds} n={n}: SD ratio {per_n[n]['sd_ratio']:.4f} "
                  f"[{per_n[n]['sd_ratio_ci'][0]:.4f}, {per_n[n]['sd_ratio_ci'][1]:.4f}] "
                  f"(lin-extreme {per_n[n]['sd_ratio_lin_extreme']:.4f}); kappa_b {k_pt:+.3f} "
                  f"[{per_n[n]['kappa_b_ci'][0]:+.2f}, {per_n[n]['kappa_b_ci'][1]:+.2f}]; "
                  f"within-arm kappa {per_n[n]['kappa_b_within']:+.3f}; V_all/V_ovl "
                  f"{per_n[n]['v_all_over_v_ovl']:.3f}; gate {d['gate_max_dp']:.1e}")
        # pooled: WLS through the origin, weights = inverse replicate variance
        xs = np.array(xs); y = np.array(logs_pt); Y = np.array(logs_rep)  # cells x B
        w = 1.0 / Y.var(axis=1, ddof=1)
        def pool(yv):
            return (w * xs * yv).sum() / (w * xs * xs).sum()
        k_pool = float(pool(y))
        k_pool_rep = np.array([pool(Y[:, b]) for b in range(a.b)])
        ns = [d["n"] for d in drows]
        sens = per_n[max(ns)] if ds == "magic" else None
        entry = dict(per_n={str(n): c for n, c in per_n.items()},
                     kappa_b_pool=k_pool,
                     kappa_b_pool_ci=[float(np.percentile(k_pool_rep, 2.5)),
                                      float(np.percentile(k_pool_rep, 97.5))],
                     kappa_b_pool_se=float(k_pool_rep.std(ddof=1)),
                     pooled_cells=ns)
        if ds == "magic":
            entry["sensitivity_4096"] = dict(kappa_b=per_n[4096]["kappa_b"],
                                             ci=per_n[4096]["kappa_b_ci"])
        else:
            # O8: pooled over 2048/4096 vs the 8192 cell
            sel = [i for i, n in enumerate(ns) if n in (2048, 4096)]
            w2 = w[sel]; x2 = xs[sel]
            def pool2(yv):
                return (w2 * x2 * yv).sum() / (w2 * x2 * x2).sum()
            kp2 = float(pool2(y[sel])); kp2_rep = np.array([pool2(Y[sel, b]) for b in range(a.b)])
            i8 = ns.index(8192)
            diff_rep = Y[i8] / xs[i8] - kp2_rep
            entry["o8"] = dict(kappa_pool_2048_4096=kp2, se=float(kp2_rep.std(ddof=1)),
                               kappa_8192=per_n[8192]["kappa_b"], se_8192=per_n[8192]["kappa_b_se"],
                               diff=float(per_n[8192]["kappa_b"] - kp2),
                               diff_se=float(diff_rep.std(ddof=1)))
            entry["o8"]["pass"] = bool(abs(entry["o8"]["diff"]) <= 2 * entry["o8"]["diff_se"])
        kappa_pool[key] = (k_pool, k_pool_rep, idx_stream)
        out["stage_b"][f"{model}-{ds}"] = entry
        print(f"[stage b] {model}-{ds}: POOLED kappa_b = {k_pool:+.3f} "
              f"[{entry['kappa_b_pool_ci'][0]:+.2f}, {entry['kappa_b_pool_ci'][1]:+.2f}] over {ns}"
              + (f"; O8 diff {entry['o8']['diff']:+.2f} +/- {entry['o8']['diff_se']:.2f} "
                 f"({'PASS' if entry['o8']['pass'] else 'FAIL'})" if ds == "higgs" else ""))

    # ---- corrections ------------------------------------------------------
    for key in STORED:
        model, ds = key
        S = stored[key]
        cells = [S[n] for n in EXT]
        mats = [np.asarray(r["probs"]) for r in cells]
        lnn = np.log(EXT)
        fbs = np.array([fbar[(key, n)][0] for n in EXT])
        delta_lin = float(np.polyfit(lnn, -0.5 * np.log(1 - fbs), 1)[0])
        def slope(idx=None):
            v = [(M if idx is None else M[idx]).std(axis=0, ddof=1).mean() for M in mats]
            return float(np.polyfit(lnn, np.log(v), 1)[0])
        s_pt = slope()
        if key not in kappa_pool:
            out["corrections"][f"{model}-{ds}"] = dict(slope_meas=s_pt, delta_lin=delta_lin,
                                                        note="no stage-b arm; fallback kappa_a")
            continue
        k_pool, k_rep, idx_stream = kappa_pool[key]
        s_rep = np.array([slope(idx_stream[b]) for b in range(a.b)])
        corr_rep = s_rep + k_rep * delta_lin
        lo, hi = float(np.percentile(corr_rep, 2.5)), float(np.percentile(corr_rep, 97.5))
        cls = "RESOLVED-ATTAIN" if hi <= -0.5 else ("SHORT" if lo > -0.5 else "AT-THE-BAR")
        entry = dict(slope_meas=s_pt,
                     slope_meas_ci=[float(np.percentile(s_rep, 2.5)), float(np.percentile(s_rep, 97.5))],
                     delta_lin=delta_lin, kappa_hat=k_pool,
                     slope_corr=float(s_pt + k_pool * delta_lin), slope_corr_ci=[lo, hi],
                     p_attain=float((corr_rep <= -0.5).mean()), classification=cls,
                     slope_corr_kappa1=float(s_pt + delta_lin), slope_corr_kappa0=s_pt)
        out["corrections"][f"{model}-{ds}"] = entry
        print(f"[correction] {model}-{ds}: measured {s_pt:+.3f} "
              f"[{entry['slope_meas_ci'][0]:+.3f}, {entry['slope_meas_ci'][1]:+.3f}]; "
              f"Delta_lin {delta_lin:.4f}; kappa {k_pool:+.3f}; corrected {entry['slope_corr']:+.3f} "
              f"[{lo:+.3f}, {hi:+.3f}] P(attain) {entry['p_attain']:.3f} -> {cls}; "
              f"kappa=1: {entry['slope_corr_kappa1']:+.3f}")

    # ---- units ------------------------------------------------------------
    U = {}
    sb = out["stage_b"]; sa = out["stage_a"]; co = out["corrections"]
    def has(k): return k in sb
    if has("v25-magic"):
        U["O1"] = dict(pred="v25-magic pooled kappa_b CI excludes 0",
                       value=sb["v25-magic"]["kappa_b_pool_ci"],
                       outcome="HIT" if sb["v25-magic"]["kappa_b_pool_ci"][0] > 0 else "MISS")
        U["O3"] = dict(pred="v25-magic pooled kappa_b >= 0.5", value=sb["v25-magic"]["kappa_b_pool"],
                       outcome="HIT" if sb["v25-magic"]["kappa_b_pool"] >= 0.5 else "MISS")
    if has("v1-magic"):
        U["O2"] = dict(pred="v1-magic pooled kappa_b CI excludes 0",
                       value=sb["v1-magic"]["kappa_b_pool_ci"],
                       outcome="HIT" if sb["v1-magic"]["kappa_b_pool_ci"][0] > 0 else "MISS")
        U["O4"] = dict(pred="v1-magic pooled kappa_b >= 0.5", value=sb["v1-magic"]["kappa_b_pool"],
                       outcome="HIT" if sb["v1-magic"]["kappa_b_pool"] >= 0.5 else "MISS")
    if "v1-magic" in co and "classification" in co["v1-magic"]:
        U["O5"] = dict(pred="v1-magic corrected: AT-THE-BAR", value=co["v1-magic"]["classification"],
                       outcome="HIT" if co["v1-magic"]["classification"] == "AT-THE-BAR" else "MISS")
    if "v25-magic" in co and "classification" in co["v25-magic"]:
        U["O6"] = dict(pred="v25-magic corrected: SHORT", value=co["v25-magic"]["classification"],
                       outcome="HIT" if co["v25-magic"]["classification"] == "SHORT" else "MISS")
    gates = [c["gate_max_dp"] for e in sb.values() for c in e["per_n"].values()]
    if gates:
        U["O7"] = dict(pred="all reproduction gates <= 1e-5", value=max(gates),
                       outcome="HIT" if max(gates) <= 1e-5 else "MISS")
    if has("v25-higgs") and has("v1-higgs"):
        ok = sb["v25-higgs"]["o8"]["pass"] and sb["v1-higgs"]["o8"]["pass"]
        U["O8"] = dict(pred="higgs kappa(8192) within 2 SE of pooled(2048,4096), both models",
                       value=[sb["v25-higgs"]["o8"], sb["v1-higgs"]["o8"]],
                       outcome="HIT" if ok else "MISS")
    if sa and has("v25-magic") and has("v1-magic"):
        res = {}
        for m in ("v25", "v1"):
            ka, kse = sa[f"{m}-magic"]["kappa_a_pool"], sa[f"{m}-magic"]["kappa_a_pool_se"]
            kb, bse = sb[f"{m}-magic"]["kappa_b_pool"], sb[f"{m}-magic"]["kappa_b_pool_se"]
            d = ka - kb; se = float(np.sqrt(kse ** 2 + bse ** 2))
            res[m] = dict(kappa_a=ka, kappa_a_se=kse, kappa_b=kb, kappa_b_se=bse, diff=d,
                          diff_se=se, pass_=bool(np.isfinite(d) and abs(d) <= 2 * se))
        U["O9"] = dict(pred="stage-a pooled kappa within 2 SE of stage-b pooled, both models",
                       value=res, outcome="HIT" if all(r["pass_"] for r in res.values()) else "MISS")
    out["units"] = U
    for k, u in U.items():
        print(f"[unit] {k}: {u['pred']} -> {u['outcome']} ({u['value']})")
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
