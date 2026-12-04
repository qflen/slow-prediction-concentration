#!/usr/bin/env python3
r"""Scorer for arm MA, the magic logreg anchor at controlled regularization.

Registered: registrations/preregister_c10_magic_anchor_2026-08-23.md.

Inputs (run by run_ma.sh: variance_vs_n.py --model classical --classical
logreg --logreg-c {1e6, n} --dataset magic --ns 64..4096, R = 48,
--store-probs): scripts/exp/ma_c1e6_magic.json and ma_cn_magic.json, plus
the STORED ca_logreg_magic.json for the same-draws check.

SAME-DRAWS CHECK (halting): per n the stored support_indices must EQUAL
ca_logreg_magic.json's same-n cell (sb_score.py's np.array_equal comparison
via rs_score.same_draws_failures); any inequality prints SAME_DRAWS_FAILED
and the scorer exits non-zero -- the arm HALTS unscored.

Statistics per configuration -- score_window below is sa_score.score with
the 64-512 bounds generalized to a parameterized window (numerics otherwise
identical: unconfounded-cell filter, OLS slope of log(query-mean SD) on
log n, paired draw-index support-resampling 95 percent interval with the
degenerate-replicate redraw, B = 10^4, default_rng(0), P(attain), fbar and
delta_lin with the kappa = 1 sensitivity adjustment past fbar 0.05):
  in_window 64-1024    the governing window for unit MA1 (measured interval)
  extension 1024-4096  descriptive: measured, at the kappa = 1 sensitivity setting, and
  full      64-4096    at the pooled within-arm kappa

The pooled within-arm kappa reuses ovl_sensitivity.py's estimator (copied
below as kappa_within_arm with attribution): each magic arm
(ext1_v25_magic/ovl_v25_magic, then amd1_v1_var_magic/ovl_v1_magic --
ovl_sensitivity's stored iteration order over one shared default_rng(0), so
the per-arm values reproduce ovl_sensitivity.json at the same B), then
pooled across both magic arms by the same inverse-replicate-variance WLS-
through-origin formula. Fallbacks when the disjoint inputs are absent: the
stored ovl_sensitivity.json magic values (their mean), else the constant
0.8 (ca_score.py KAPPAS["within"]). --kappa-within <float> overrides.

Unit MA1: at least one configuration's IN-WINDOW (64-1024) measured support
interval lies entirely at or below -0.5 (resolved attainment). With a
configuration missing or inconclusive, MA1 still resolves HIT when a present
configuration hits; otherwise it is unevaluable (the missing configuration
could still hit).

Usage: python scripts/exp/ma_score.py --out scripts/exp/ma_score.json"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rs_score import load_prob_rows, same_draws_failures  # noqa: E402
from sa_score import fbar, slope_from_P  # noqa: E402

WINDOWS = {"in_window": (64, 1024), "extension": (1024, 4096), "full": (64, 4096)}
DESCRIPTIVE = ("extension", "full")  # windows that also get the within-kappa correction

# ovl_sensitivity.py's magic arms in its stored iteration order (v25 first):
# (name, stored overlapping file, disjoint file).
KAPPA_ARMS = (("v25-magic", "scripts/exp/ext1_v25_magic.json", "scripts/exp/ovl_v25_magic.json"),
              ("v1-magic", "scripts/exp/amd1_v1_var_magic.json", "scripts/exp/ovl_v1_magic.json"))
OVL_SENSITIVITY_JSON = "scripts/exp/ovl_sensitivity.json"
C8_WITHIN_CONST = 0.8  # ca_score.py KAPPAS["within"], the within-arm value


def score_window(rows, lo, hi, B, kappa_within=None):
    r"""sa_score.score with the 64-512 window parameterized to [lo, hi].
    
        Copied from scripts/exp/sa_score.py score(); numeric behavior identical
        (same cell filter, resampling rng and redraw, percentiles, and the
        fbar > 0.05 gate for the kappa = 1 sensitivity adjustment). kappa_within, when given,
        adds a corrected_within entry at that kappa over the same delta_lin."""
    cells = [r for r in rows if lo <= r["n"] <= hi and ("ratio" not in r or r["ratio"] >= 3.0)]
    if len(cells) < 3:
        return {"n_cells": len(cells), "inconclusive": True}
    ns = [r["n"] for r in cells]
    mats = [np.asarray(r["probs"]) for r in cells]
    R = mats[0].shape[0]
    point = slope_from_P(mats, ns)
    rng = np.random.default_rng(0)
    reps, redrawn = [], 0
    while len(reps) < B:
        idx = rng.integers(0, R, R)
        s = slope_from_P(mats, ns, idx)
        if s is None:
            redrawn += 1
            continue
        reps.append(s)
    reps = np.array(reps)
    out = {"n_cells": len(cells), "ns": ns, "R": int(R), "point": point,
           "ci": [float(np.percentile(reps, 2.5)), float(np.percentile(reps, 97.5))],
           "p_attain": float(np.mean(reps <= -0.5)), "redrawn": redrawn}
    out["attains"] = point <= -0.5
    out["resolved_attain"] = out["ci"][1] <= -0.5
    out["status"] = ("attains, resolved" if (point <= -0.5 and out["ci"][1] <= -0.5) else
                     "short, resolved" if (point > -0.5 and out["ci"][0] > -0.5) else
                     "attains at the point, at the bar" if point <= -0.5
                     else "short at the point, at the bar")
    if all("support_indices" in r for r in cells):
        fbs = np.array([fbar(r["support_indices"]) for r in cells])
        out["fbar"] = [float(x) for x in fbs]
        if fbs.max() > 0.05:
            delta_lin = float(np.polyfit(np.log(ns), -0.5 * np.log(1 - fbs), 1)[0])
            out["delta_lin"] = delta_lin
            out["corrected_ceiling"] = {"kappa": 1.0, "point": point + delta_lin,
                                        "ci": [out["ci"][0] + delta_lin,
                                               out["ci"][1] + delta_lin],
                                        "p_attain": float(np.mean(reps + delta_lin <= -0.5))}
            if kappa_within is not None:
                k = float(kappa_within)
                out["corrected_within"] = {"kappa": k, "point": point + k * delta_lin,
                                           "ci": [out["ci"][0] + k * delta_lin,
                                                  out["ci"][1] + k * delta_lin],
                                           "p_attain": float(np.mean(reps + k * delta_lin <= -0.5))}
    return out


def pool_kappa(xs, y, Y):
    """ovl_sensitivity.py's pooled kappa: WLS through the origin of y on x
    with inverse-replicate-variance weights; percentile CI over the replicate
    columns. (Copied with attribution; numerics unchanged.)"""
    w = 1.0 / Y.var(axis=1, ddof=1)

    def pool(yv):
        return float((w * xs * yv).sum() / (w * xs * xs).sum())

    k = pool(y)
    k_rep = np.array([pool(Y[:, b]) for b in range(Y.shape[1])])
    return k, [float(np.percentile(k_rep, 2.5)), float(np.percentile(k_rep, 97.5))]


def kappa_within_arm(stored_rows, disj_rows, B, rng):
    """Within-arm kappa pieces for one (model, dataset) arm.

    Copied from scripts/exp/ovl_sensitivity.py main() (the within-arm
    estimator), numerics unchanged: per disjoint cell, x = -log(1 - fbar)
    with fbar from the STORED overlapping arm's support indices at that n;
    y = log(V_disj / V_all), V_disj the query-mean over partitions of the
    within-partition ddof=1 block variance, V_all the pooled variance over
    the linear-model factor fac; B partition-resampled replicate log-ratios
    from the SHARED sequential rng (create default_rng(0) once and pass it
    through the arms in KAPPA_ARMS order to reproduce ovl_sensitivity.json).
    Returns (kappa, ci, xs, y, Y); pool_kappa over concatenated pieces gives
    the across-arm pooled value."""
    S = {r["n"]: r for r in stored_rows}
    xs, y, Y = [], [], []
    for d in disj_rows:
        n, N, m, P = d["n"], d["N"], d["m"], d["P"]
        fb = fbar(S[n]["support_indices"])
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
        xs.append(x)
        y.append(np.log(v_disj / v_all))
        Y.append(lr)
    xs, y, Y = np.array(xs), np.array(y), np.array(Y)
    k, ci = pool_kappa(xs, y, Y)
    return k, ci, xs, y, Y


def resolve_kappa_within(arg, kappa_b):
    """The kappa for the corrected_within entries, with provenance.

    Order: an explicit --kappa-within float; else recompute per magic arm via
    kappa_within_arm over one shared default_rng(0) (KAPPA_ARMS order) and
    pool across both arms with the same WLS formula; else the stored
    ovl_sensitivity.json magic values (their mean); else the ca_score.py constant."""
    if arg != "auto":
        return {"value": float(arg), "source": "cli"}
    paths = [p for _, sp, dp in KAPPA_ARMS for p in (sp, dp)]
    if all(os.path.exists(p) for p in paths):
        rng = np.random.default_rng(0)
        per, parts = {}, []
        for name, sp, dp in KAPPA_ARMS:
            k, ci, xs, y, Y = kappa_within_arm(json.load(open(sp)), json.load(open(dp)),
                                               kappa_b, rng)
            per[name] = {"kappa": k, "ci": ci}
            parts.append((xs, y, Y))
            # ovl_sensitivity.py consumes B corrected-extension-slope draw-
            # index replicates (rng.integers(0, R, R), R = 48 there) from the
            # same stream after each arm's kappa cells; consume them here too
            # so the SECOND arm's replicate stream -- hence its kappa and CI
            # -- reproduces ovl_sensitivity.json exactly at the same B.
            for _ in range(kappa_b):
                rng.integers(0, 48, 48)
        k, ci = pool_kappa(np.concatenate([p[0] for p in parts]),
                           np.concatenate([p[1] for p in parts]),
                           np.concatenate([p[2] for p in parts]))
        return {"value": k, "ci": ci, "per_arm": per, "b": kappa_b,
                "source": "recomputed (ovl_sensitivity estimator, both magic arms pooled)"}
    if os.path.exists(OVL_SENSITIVITY_JSON):
        d = json.load(open(OVL_SENSITIVITY_JSON))
        per = {k: d[k]["kappa_within_pool"] for k in ("v25-magic", "v1-magic") if k in d}
        if per:
            return {"value": float(np.mean(list(per.values()))), "per_arm_stored": per,
                    "source": "stored ovl_sensitivity.json (mean of the magic arms)"}
    return {"value": C8_WITHIN_CONST,
            "source": "constant (ca_score.py KAPPAS['within'], the within-arm value)"}


def unit_ma1(in_windows):
    """MA1 verdict from the per-configuration in-window results (None entries
    are missing/gated configurations): True when any present configuration's
    measured interval lies entirely at or below -0.5; False only when BOTH
    configurations are present, conclusive, and neither hits; else None."""
    present = {cfg: w for cfg, w in in_windows.items()
               if w is not None and not w.get("inconclusive")}
    hits = [cfg for cfg, w in present.items() if w["ci"][1] <= -0.5]
    if hits:
        return True, hits
    if len(present) == len(in_windows) and len(in_windows) >= 2:
        return False, hits
    return None, hits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--c1e6", default="scripts/exp/ma_c1e6_magic.json")
    ap.add_argument("--cn", default="scripts/exp/ma_cn_magic.json")
    ap.add_argument("--ca", default="scripts/exp/ca_logreg_magic.json",
                    help="stored arm-CA run whose support draws MA must equal")
    ap.add_argument("--b", type=int, default=10_000,
                    help="paired draw-index support-resampling replicates")
    ap.add_argument("--kappa-b", type=int, default=10_000,
                    help="partition-resampling replicates for the within-arm kappa")
    ap.add_argument("--kappa-within", default="auto",
                    help="'auto' (recompute, else stored, else the constant) or a float")
    ap.add_argument("--out", default="scripts/exp/ma_score.json")
    a = ap.parse_args()

    if not os.path.exists(a.ca):
        raise SystemExit(f"HALT: same-draws reference {a.ca} missing")
    ca_cells = {int(r["n"]): r for r in load_prob_rows(a.ca)}

    cfg_paths = {"c1e6": a.c1e6, "cn": a.cn}
    raw, failures = {}, []
    for cfg, path in cfg_paths.items():
        if not os.path.exists(path):
            print(f"[ma] {cfg}: {path} missing (gated); skipped")
            continue
        rows = load_prob_rows(path)
        bad = same_draws_failures(rows, ca_cells)
        if bad:
            failures.append((cfg, bad))
            continue
        raw[cfg] = rows
    if failures:
        for cfg, bad in failures:
            print(f"SAME_DRAWS_FAILED ma {cfg}: support_indices differ from {a.ca} at n={bad}")
        print("SAME_DRAWS_FAILED: the MA support draws are not arm CA's; the arm HALTS unscored")
        return 1

    kw = resolve_kappa_within(a.kappa_within, a.kappa_b)
    kv = kw["value"]
    print(f"[ma] within-arm kappa {kv:+.3f} ({kw['source']})"
          + (f"; ci [{kw['ci'][0]:+.3f}, {kw['ci'][1]:+.3f}]" if "ci" in kw else ""))
    for name, v in kw.get("per_arm", {}).items():
        print(f"      {name}: kappa {v['kappa']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]")

    configs = {}
    for cfg, rows in raw.items():
        ws = {wname: score_window(rows, lo, hi, a.b,
                                  kappa_within=(kv if wname in DESCRIPTIVE else None))
              for wname, (lo, hi) in WINDOWS.items()}
        lv = {int(r["n"]): float(r["sd_mean"]) for r in rows}
        configs[cfg] = {"file": cfg_paths[cfg], "logreg_c": rows[0].get("logreg_c"),
                        "levels": lv, "same_draws_as_ca": True,
                        "cells": [{"n": r["n"], "sd_mean": r["sd_mean"],
                                   "logreg_c_value": r.get("logreg_c_value"),
                                   "ratio": r.get("ratio")} for r in rows],
                        "windows": ws}
        print(f"[ma] {cfg} (logreg_c={configs[cfg]['logreg_c']}): " + "; ".join(
            f"{wname} {w['point']:+.3f} [{w['ci'][0]:+.2f}, {w['ci'][1]:+.2f}] "
            f"P={w['p_attain']:.2f} ({w['status']})"
            if not w.get("inconclusive") else f"{wname} inconclusive ({w['n_cells']} cells)"
            for wname, w in ws.items()))
        for wname, w in ws.items():
            if "corrected_ceiling" in w:
                line = (f"      {wname} corrected: ceiling {w['corrected_ceiling']['point']:+.3f} "
                        f"[{w['corrected_ceiling']['ci'][0]:+.2f}, "
                        f"{w['corrected_ceiling']['ci'][1]:+.2f}]")
                if "corrected_within" in w:
                    line += (f"; within(kappa {kv:+.2f}) {w['corrected_within']['point']:+.3f} "
                             f"[{w['corrected_within']['ci'][0]:+.2f}, "
                             f"{w['corrected_within']['ci'][1]:+.2f}]")
                print(line + f"; delta_lin {w['delta_lin']:+.3f}")

    in_windows = {cfg: configs.get(cfg, {}).get("windows", {}).get("in_window")
                  for cfg in cfg_paths}
    cond, hits = unit_ma1(in_windows)
    unit = {"prediction": "at least one configuration's in-window (64-1024) support "
                          "interval lies entirely at or below -0.5 (resolved attainment)",
            "outcome": None if cond is None else ("HIT" if cond else "MISS"),
            "hitting_configs": hits,
            "in_window": {cfg: (None if w is None or w.get("inconclusive")
                                else {"point": w["point"], "ci": w["ci"]})
                          for cfg, w in in_windows.items()}}
    detail = "; ".join(f"{cfg} {w['point']:+.3f} [{w['ci'][0]:+.3f}, {w['ci'][1]:+.3f}]"
                       for cfg, w in in_windows.items()
                       if w is not None and not w.get("inconclusive")) or "no conclusive config"
    print(f"  MA1: {unit['prediction']}: {unit['outcome']} ({detail})")

    json.dump({"configs": configs, "windows_def": WINDOWS, "kappa_within": kw,
               "units": {"MA1": unit}}, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
