#!/usr/bin/env python3
r"""Score classical refits on the twelve additional datasets (arm RS).

Registered: registrations/preregister_c10_refit_strip_2026-08-23.md.

Inputs (run by run_rs.sh: variance_vs_n.py --model classical --classical
{logreg,knnsqrt,xgb} --store-probs, ns 64-512, R = 24):
scripts/exp/rs_<learner>_<dataset>.json for the twelve strip datasets, plus
the STORED trained-family runs sa_<dataset>.json (v2.5) / sb_<dataset>.json
(TabICLv2) and the stored scorer outputs sa_score.json / sb_score.json
(reproduction check) and ca_score.json (knnsqrt higgs/magic slopes).

SAME-DRAWS CHECK (halting): for every (learner, dataset) cell the stored
support_indices must EQUAL arm SA's for the same n -- exactly the comparison
sb_score.py makes (np.array_equal per same-n cell). Any inequality prints
SAME_DRAWS_FAILED and the scorer exits non-zero: the arm HALTS unscored.

Window statistic per (learner, dataset): exactly sa_score.score (imported):
OLS slope of log(query-mean SD) on log n over the unconfounded 64-512 cells,
paired draw-index support-resampling 95 percent interval (B = 2000,
default_rng(0)), P(attain), and the kappa = 1 sensitivity adjustment printed
where the 512-row draws share more than 5 percent (fbar > 0.05), with the
sd_mean consistency gate (1e-9 relative, registered halt).

Trained-family tracking: the twelve v2.5 and twelve TabICLv2 window slopes
are RECOMPUTED here from sa_<ds>.json / sb_<ds>.json with the same scorer
and asserted against sa_score.json / sb_score.json within 1e-9 (halting).
The fourteen-dataset rank vectors append the shipped-window (64-1024) higgs
and magic slopes (constants and ca_score.json reads; see TRAINED_HM /
KNNSQRT_HM_FALLBACK below).

Units (per-unit HIT/MISS printed with the values; xgb pol/wilt printed as
descriptives):
  RS1a  Spearman (average ranks, scipy.stats.rankdata via sa_score.spearman)
        between v2.5's fourteen slopes and knnsqrt's fourteen >= +0.5
  RS1b  the same for TabICLv2 vs knnsqrt
  RS2   knnsqrt point slope <= -0.5 on BOTH pol and wilt
  RS3   logreg point slope <= -0.5 on at least 9 of 12
  RS4   xgb point slope > -0.5 on at least 9 of 12

Gated (missing) datasets are scored conservatively on what completed:
RS1a/RS1b compute the Spearman on the completed strip subset (plus the two
higgs/magic members) but are unevaluable with fewer than nine of the twelve
strip members; RS2 needs both pol and wilt; RS3/RS4 stay evaluable exactly
when the completed count can no longer change the verdict (attaining count
already >= 9, or attaining count plus every missing dataset still < 9), else
unevaluable. Inconclusive windows count as missing.

Usage: python scripts/exp/rs_score.py --out scripts/exp/rs_score.json"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sa_score import STRIP_D, score, spearman  # noqa: E402

LEARNERS = ("logreg", "knnsqrt", "xgb")
DATASETS = ("electricity", "jm1", "phoneme", "numerai", "churn", "wilt",
            "credit_gmsc", "covertype_b", "pol", "house_16h", "miniboone",
            "eye_movements")

# Fourteen-dataset rank vectors append the shipped-window (64-1024) higgs and
# magic slopes of the trained families as REGISTERED CONSTANTS (source: Table
# tab:spread of the paper; runref k10-* for the v2.5 cells, k10b/c for the
# TabICLv2 cells): v2.5 -0.12 (higgs) / -0.34 (magic); TabICLv2 -0.28 (higgs)
# / -0.37 (magic).
TRAINED_HM = {"v25": {"higgs": -0.12, "magic": -0.34},
              "tabicl": {"higgs": -0.28, "magic": -0.37}}

# knnsqrt higgs/magic: read programmatically from ca_score.json (arm CA,
# preregister_c8_classical_spread_2026-08-22.md; key path
# arms.knnsqrt-<ds>.windows.shipped.point, the 64-1024 shipped window) when
# present; else these constants, the rounded shipped-window slopes scored
# there (source: Table tab:spread of the paper, runref arm CA): -0.273
# (higgs) / -0.294 (magic).
KNNSQRT_HM_FALLBACK = {"higgs": -0.273, "magic": -0.294}


def load_prob_rows(path):
    """Stored-probs rows of a variance_vs_n/k10b result JSON, after the
    sd_mean consistency gate (sa_score.py's registered halt, 1e-9 relative)."""
    rows = [r for r in json.load(open(path)) if "probs" in r]
    for r in rows:
        P = np.asarray(r["probs"])
        rel = abs(P.std(axis=0, ddof=1).mean() - r["sd_mean"]) / max(abs(r["sd_mean"]), 1e-30)
        if rel > 1e-9:
            raise SystemExit(f"HALT: {path} n={r['n']} stored sd_mean mismatch (rel {rel:.2e})")
    return rows


def same_draws_failures(rows, ref_cells):
    """Cells whose stored support draws differ from the reference arm's.

    Exactly sb_score.py's comparison: for every stored-probs row, the
    reference must hold the same n with np.array_equal support_indices.
    Returns the list of offending n (a missing reference cell offends)."""
    bad = []
    for r in rows:
        n = int(r["n"])
        ref = ref_cells.get(n)
        if ref is None or not np.array_equal(np.asarray(r["support_indices"]),
                                             np.asarray(ref["support_indices"])):
            bad.append(n)
    return bad


def count_unit(points, pred, need=9, total=12):
    """Conservative count-unit verdict under gated (missing) datasets: True
    (HIT) as soon as the completed count satisfies `need` no matter how the
    missing datasets would come out, False (MISS) as soon as it no longer
    can, else None (unevaluable)."""
    n_done = len(points)
    n_yes = sum(1 for v in points.values() if pred(v))
    if n_yes >= need:
        return True, n_yes, n_done
    if n_yes + (total - n_done) < need:
        return False, n_yes, n_done
    return None, n_yes, n_done


def _fmt(v):
    return "n/a" if v is None else f"{v:+.3f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="scripts/exp",
                    help="directory holding the rs_/sa_/sb_ result JSONs")
    ap.add_argument("--b", type=int, default=2000,
                    help="paired draw-index support-resampling replicates")
    ap.add_argument("--sa-score", default="scripts/exp/sa_score.json")
    ap.add_argument("--sb-score", default="scripts/exp/sb_score.json")
    ap.add_argument("--ca-score", default="scripts/exp/ca_score.json")
    ap.add_argument("--out", default="scripts/exp/rs_score.json")
    a = ap.parse_args()

    # ---- load RS cells; the halting same-draws check ---------------------
    sa_cells = {}    # dataset -> {n: stored SA row}
    failures = []    # (learner, dataset, detail)
    raw = {L: {} for L in LEARNERS}
    for L in LEARNERS:
        for ds in DATASETS:
            path = os.path.join(a.dir, f"rs_{L}_{ds}.json")
            if not os.path.exists(path):
                print(f"[rs] {L} {ds}: {path} missing (gated); skipped")
                continue
            rows = load_prob_rows(path)
            if not rows:
                print(f"[rs] WARNING {path}: no stored-probs rows; treated as missing (gated)")
                continue
            if ds not in sa_cells:
                sa_path = os.path.join(a.dir, f"sa_{ds}.json")
                if not os.path.exists(sa_path):
                    failures.append((L, ds, f"reference {sa_path} missing; cannot verify draws"))
                    continue
                sa_cells[ds] = {int(r["n"]): r for r in load_prob_rows(sa_path)}
            bad = same_draws_failures(rows, sa_cells[ds])
            if bad:
                failures.append((L, ds, f"support_indices differ from arm SA at n={bad}"))
                continue
            raw[L][ds] = rows
    if failures:
        for L, ds, detail in failures:
            print(f"SAME_DRAWS_FAILED rs_{L}_{ds}: {detail}")
        print("SAME_DRAWS_FAILED: the RS support draws are not arm SA's; the arm HALTS unscored")
        return 1

    # ---- window statistics ----------------------------------------------
    arms = {L: {} for L in LEARNERS}
    pts = {L: {} for L in LEARNERS}
    for L in LEARNERS:
        for ds in DATASETS:
            if ds not in raw[L]:
                continue
            rows = raw[L][ds]
            w = score(rows, a.b)
            lv = {int(r["n"]): float(r["sd_mean"]) for r in rows}
            arms[L][ds] = {"file": os.path.join(a.dir, f"rs_{L}_{ds}.json"),
                           "d": STRIP_D[ds], "levels": lv, "same_draws_as_sa": True,
                           "cells": [{"n": r["n"], "sd_mean": r["sd_mean"],
                                      "floor_mean": r.get("floor_mean"),
                                      "ratio": r.get("ratio")} for r in rows],
                           "window": w}
            if w.get("inconclusive"):
                print(f"[rs] {L} {ds} (d={STRIP_D[ds]}): inconclusive ({w['n_cells']} cells)")
                continue
            pts[L][ds] = w["point"]
            print(f"[rs] {L} {ds} (d={STRIP_D[ds]}): 64-512 {w['point']:+.3f} "
                  f"[{w['ci'][0]:+.2f}, {w['ci'][1]:+.2f}] P={w['p_attain']:.2f} ({w['status']})"
                  + (f"; ceiling-corrected {w['corrected_ceiling']['point']:+.3f}"
                     if "corrected_ceiling" in w else "")
                  + f"; level 64 {lv.get(64, float('nan')):.4f}, 512 {lv.get(512, float('nan')):.4f}")

    # ---- trained-family slopes: recompute and check reproduction ---------
    trained = {}
    repro = {}
    for fam, prefix, spath in (("v25", "sa", a.sa_score), ("tabicl", "sb", a.sb_score)):
        if not os.path.exists(spath):
            raise SystemExit(f"HALT: stored scorer output {spath} missing; cannot check the "
                             f"{fam} slope reproduction")
        stored_arms = json.load(open(spath))["arms"]
        slopes, n_checked = {}, 0
        for ds in DATASETS:
            fp = os.path.join(a.dir, f"{prefix}_{ds}.json")
            if not os.path.exists(fp):
                print(f"[rs] WARNING stored {fp} missing; the {fam} vector drops {ds}")
                continue
            w = score(load_prob_rows(fp), a.b)
            if w.get("inconclusive"):
                print(f"[rs] WARNING stored {fp} window inconclusive; the {fam} vector drops {ds}")
                continue
            slopes[ds] = w["point"]
            sw = stored_arms.get(ds, {}).get("window", {})
            if "point" in sw and not sw.get("inconclusive"):
                dv = abs(w["point"] - sw["point"])
                if dv > 1e-9:
                    raise SystemExit(f"HALT: recomputed {fam} {ds} window slope {w['point']:+.9f} "
                                     f"differs from {spath} by {dv:.2e} (> 1e-9)")
                n_checked += 1
        trained[fam] = slopes
        repro[fam] = n_checked
        print(f"[rs] {fam} window slopes reproduce {spath} within 1e-9 "
              f"on {n_checked}/{len(slopes)} recomputed datasets")

    # ---- knnsqrt higgs/magic shipped-window slopes -----------------------
    ca = json.load(open(a.ca_score)).get("arms", {}) if os.path.exists(a.ca_score) else None
    knn_hm, knn_hm_src = {}, {}
    for ds in ("higgs", "magic"):
        v = None
        if ca is not None:
            wsh = ca.get(f"knnsqrt-{ds}", {}).get("windows", {}).get("shipped", {})
            if "point" in wsh and not wsh.get("inconclusive"):
                v = float(wsh["point"])
        if v is not None:
            knn_hm[ds] = v
            knn_hm_src[ds] = f"{a.ca_score}: arms.knnsqrt-{ds}.windows.shipped.point"
        else:
            knn_hm[ds] = KNNSQRT_HM_FALLBACK[ds]
            knn_hm_src[ds] = "registered constant (arm CA shipped-window slope)"
    print(f"[rs] knnsqrt higgs/magic shipped-window slopes: {knn_hm['higgs']:+.3f} / "
          f"{knn_hm['magic']:+.3f} ({'; '.join(sorted(set(knn_hm_src.values())))})")

    # ---- units -----------------------------------------------------------
    units = {}

    def unit(name, pred_text, cond, **vals):
        units[name] = {"prediction": pred_text,
                       "outcome": None if cond is None else ("HIT" if cond else "MISS"),
                       **vals}

    vectors = {}
    for name, fam in (("RS1a", "v25"), ("RS1b", "tabicl")):
        common = [ds for ds in DATASETS if ds in pts["knnsqrt"] and ds in trained[fam]]
        tv = [trained[fam][ds] for ds in common] + [TRAINED_HM[fam]["higgs"],
                                                    TRAINED_HM[fam]["magic"]]
        kv = [pts["knnsqrt"][ds] for ds in common] + [knn_hm["higgs"], knn_hm["magic"]]
        rho = spearman(tv, kv) if len(common) >= 3 else None
        vectors[fam] = {"datasets": common + ["higgs", "magic"], "trained": tv,
                        "knnsqrt": kv, "spearman": rho, "n_strip_members": len(common)}
        cond = None if (rho is None or len(common) < 9) else rho >= 0.5
        unit(name, f"Spearman (average ranks) between {fam}'s fourteen slopes "
                   f"and knnsqrt's fourteen >= +0.5", cond,
             rho=rho, n_strip_members=len(common))

    have_pw = all(ds in pts["knnsqrt"] for ds in ("pol", "wilt"))
    unit("RS2", "knnsqrt point slope <= -0.5 on BOTH pol and wilt",
         None if not have_pw else (pts["knnsqrt"]["pol"] <= -0.5
                                   and pts["knnsqrt"]["wilt"] <= -0.5),
         pol=pts["knnsqrt"].get("pol"), wilt=pts["knnsqrt"].get("wilt"))

    cond, n_yes, n_done = count_unit(pts["logreg"], lambda v: v <= -0.5)
    unit("RS3", "logreg point slope <= -0.5 on at least 9 of 12", cond,
         n_attaining=n_yes, n_completed=n_done)
    cond, n_yes, n_done = count_unit(pts["xgb"], lambda v: v > -0.5)
    unit("RS4", "xgb point slope > -0.5 on at least 9 of 12", cond,
         n_short=n_yes, n_completed=n_done)

    for k, v in units.items():
        detail = ", ".join(f"{kk}={_fmt(vv) if isinstance(vv, float) or vv is None else vv}"
                           for kk, vv in v.items() if kk not in ("prediction", "outcome"))
        print(f"  {k}: {v['prediction']}: {v['outcome']} ({detail})")
    print(f"  descriptive: xgb pol {_fmt(pts['xgb'].get('pol'))}, "
          f"wilt {_fmt(pts['xgb'].get('wilt'))}")
    n_hit = sum(1 for v in units.values() if v["outcome"] == "HIT")
    n_miss = sum(1 for v in units.values() if v["outcome"] == "MISS")
    n_un = sum(1 for v in units.values() if v["outcome"] is None)
    print(f"  units: {n_hit} HIT, {n_miss} MISS, {n_un} unevaluable; datasets completed "
          + ", ".join(f"{L} {len(pts[L])}/12" for L in LEARNERS))
    for L in LEARNERS:
        if pts[L]:
            print(f"  slopes {L}: " + ", ".join(f"{ds} {pts[L][ds]:+.2f}"
                  for ds in sorted(pts[L], key=lambda d: pts[L][d])))

    json.dump({"arms": arms, "trained_recomputed": trained,
               "reproduction_checked": repro, "reproduction_tolerance": 1e-9,
               "trained_higgs_magic_constants": TRAINED_HM,
               "knnsqrt_higgs_magic": {"values": knn_hm, "source": knn_hm_src},
               "vectors": vectors, "units": units, "n_hit": n_hit, "n_miss": n_miss,
               "datasets_completed": {L: sorted(pts[L]) for L in LEARNERS}},
              open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
