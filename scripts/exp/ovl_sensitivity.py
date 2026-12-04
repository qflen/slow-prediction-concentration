r"""Compute the post hoc within-arm finite-pool sensitivity analysis.

Uses ovl_score.py's calculation with factor-corrected V_all in place of
stored V_ovl, then pools kappa by model and reports adjusted slopes.
This analysis was specified after inspecting the registered results.
The linear-model coverage simulation found narrower intervals but lower
coverage for this estimator; it does not replace the registered primary."""
from __future__ import annotations
import json, itertools
import numpy as np
from ovl_score import STORED, DISJ, EXT, fbar_and_pairs

B = 10_000


def main():
    rng = np.random.default_rng(0)
    out = {}
    for key in STORED:
        model, ds = key
        S = {r["n"]: r for r in json.load(open(STORED[key]))}
        drows = json.load(open(DISJ[key]))
        xs, y, Y = [], [], []
        for d in drows:
            n, N, m, P = d["n"], d["N"], d["m"], d["P"]
            fb, _ = fbar_and_pairs(S[n]["support_indices"])
            x = -np.log(1 - fb)
            Pr = np.asarray(d["probs"])
            fac = 1.0 + (m - 1) / (P * m - 1) * n / (N - n)
            v_disj = np.nanmean(np.nanvar(Pr, axis=1, ddof=1), axis=0).mean()
            v_all = Pr.reshape(P * m, -1).var(axis=0, ddof=1).mean() / fac
            pidx = rng.integers(0, P, (B, P))
            lr = np.empty(B)
            for b in range(B):
                vd = np.nanmean(np.nanvar(Pr[pidx[b]], axis=1, ddof=1), axis=0).mean()
                va = Pr[pidx[b]].reshape(P * m, -1).var(axis=0, ddof=1).mean() / fac
                lr[b] = np.log(vd / va)
            xs.append(x); y.append(np.log(v_disj / v_all)); Y.append(lr)
        xs = np.array(xs); y = np.array(y); Y = np.array(Y)
        w = 1.0 / Y.var(axis=1, ddof=1)
        pool = lambda yv: (w * xs * yv).sum() / (w * xs * xs).sum()
        k = float(pool(y)); k_rep = np.array([pool(Y[:, b]) for b in range(B)])
        # corrected extension slope under kappa_within (paired draw-index
        # replicates for the measured slope, as the scorer)
        cells = [S[n] for n in EXT]
        mats = [np.asarray(r["probs"]) for r in cells]
        lnn = np.log(EXT)
        fbs = np.array([fbar_and_pairs(S[n]["support_indices"])[0] for n in EXT])
        delta_lin = float(np.polyfit(lnn, -0.5 * np.log(1 - fbs), 1)[0])
        def slope(idx=None):
            v = [(M if idx is None else M[idx]).std(axis=0, ddof=1).mean() for M in mats]
            return float(np.polyfit(lnn, np.log(v), 1)[0])
        s_pt = slope()
        R = 48
        s_rep = np.array([slope(rng.integers(0, R, R)) for _ in range(B)])
        corr = s_rep + k_rep * delta_lin
        lo, hi = float(np.percentile(corr, 2.5)), float(np.percentile(corr, 97.5))
        cls = "RESOLVED-ATTAIN" if hi <= -0.5 else ("SHORT" if lo > -0.5 else "AT-THE-BAR")
        out[f"{model}-{ds}"] = dict(
            kappa_within_pool=k, kappa_within_pool_ci=[float(np.percentile(k_rep, 2.5)),
                                                        float(np.percentile(k_rep, 97.5))],
            cells=[d["n"] for d in drows], slope_meas=s_pt, delta_lin=delta_lin,
            slope_corr_within=float(s_pt + k * delta_lin), slope_corr_within_ci=[lo, hi],
            p_attain_within=float((corr <= -0.5).mean()), classification_within=cls)
        print(f"[within-arm] {model}-{ds}: pooled kappa {k:+.3f} "
              f"[{out[f'{model}-{ds}']['kappa_within_pool_ci'][0]:+.2f}, "
              f"{out[f'{model}-{ds}']['kappa_within_pool_ci'][1]:+.2f}]; corrected slope "
              f"{s_pt + k * delta_lin:+.3f} [{lo:+.3f}, {hi:+.3f}] P(attain) "
              f"{(corr <= -0.5).mean():.3f} -> {cls}")
    # DIRECT disjoint-arm slope (post-hoc descriptive):
    # OLS of log sd_disj on log n over the disjoint arm's own cells that lie
    # inside the extension window (magic 1024/2048/4096; higgs 2048/4096/8192),
    # sd_disj(n) = query-mean of sqrt(mean over partitions of the within-
    # partition ddof=1 variance); no overlap correction is needed because the
    # blocks are disjoint; interval by resampling partitions per cell
    # independently (B = 10^4, default_rng(1)); compared with the STORED
    # overlapping arm's slope over the same cells.
    rng = np.random.default_rng(1)
    for key in STORED:
        model, ds = key
        S = {r["n"]: r for r in json.load(open(STORED[key]))}
        drows = {d["n"]: d for d in json.load(open(DISJ[key]))}
        cells = [n for n in ([1024, 2048, 4096] if ds == "magic" else [2048, 4096, 8192]) if n in drows]
        lnn = np.log(cells)
        def sd_disj(n, pidx=None):
            Pr = np.asarray(drows[n]["probs"])
            M = Pr if pidx is None else Pr[pidx]
            return np.sqrt(np.nanmean(np.nanvar(M, axis=1, ddof=1), axis=0)).mean()
        pt = float(np.polyfit(lnn, np.log([sd_disj(n) for n in cells]), 1)[0])
        rep = np.empty(B)
        for b in range(B):
            v = [sd_disj(n, rng.integers(0, drows[n]["P"], drows[n]["P"])) for n in cells]
            rep[b] = np.polyfit(lnn, np.log(v), 1)[0]
        stored = float(np.polyfit(lnn, np.log([np.asarray(S[n]["probs"]).std(axis=0, ddof=1).mean() for n in cells]), 1)[0])
        out[f"{model}-{ds}"]["direct_disjoint"] = dict(
            cells=cells, slope=pt, ci95=[float(np.percentile(rep, 2.5)), float(np.percentile(rep, 97.5))],
            p_attain=float((rep <= -0.5).mean()), stored_overlapping_slope_same_cells=stored)
        print(f"[direct disjoint] {model}-{ds} over {cells}: slope {pt:+.3f} "
              f"[{np.percentile(rep, 2.5):+.3f}, {np.percentile(rep, 97.5):+.3f}] P(attain) {(rep <= -0.5).mean():.3f}; "
              f"stored overlapping arm over the same cells {stored:+.3f}")
    json.dump(out, open("scripts/exp/ovl_sensitivity.json", "w"), indent=1)
    print("-> scripts/exp/ovl_sensitivity.json")


if __name__ == "__main__":
    main()
