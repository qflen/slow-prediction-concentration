"""Ledger recount: per registration, the scored units and their
outcomes, from the committed scorers' JSON outputs (units are scored prediction lines; a
three-way unit landing on its modal branch is a hit and off it a miss; halt gates and descriptives are
not units). Totals print as increments over the baseline 47 / 255 / 77 / 8 / 1 (registrations with
scored units / units / misses / unevaluable / scoped).

    PYTHONPATH=. python scripts/exp/rh_ledger.py
"""
import json, os, re, sys
E = "scripts/exp"
REG = {  # registration -> (spread arms, deletion batches)
    "RH1 preregister_rh1_v3_magic_spread": (["rh-v3-magic-var"], []),
    "RH2 preregister_rh2_v3_disjoint_higgs": (["rh-v3-dh-higgs", "rh-tabicl-dh-higgs"], []),
    "RH3 preregister_rh3_v3_deletion": ([], ["rh3"]),
    "RH4 preregister_rh4_tabfm_mitra": (["rh-tabfm-dh-higgs"], ["rh4"]),
    "RH5 preregister_rh5_logreg_c1e6_higgs": (["rh-logreg-c1e6-higgs", "rh-logreg-c1e6-dh-higgs"], []),
    "RH7 preregister_rh7_rms": ([], ["rh7"]),
    "RH8 preregister_rh8_controls_magic_spread": (["rh-mitra-shuf-magic-var", "rh-tabicl-fullshuf-magic-var"], []),
    "RH9 preregister_rh9_v1_disjoint": (["rh-v1-dh-higgs"], []),
    "RH10 preregister_rh10_controls_disjoint": (["rh-mitra-shuf-dh-higgs", "rh-tabicl-fullshuf-dh-higgs"], []),
    "RH11 preregister_rh11_v3_exact_higgs": ([], ["rh11"]),
    "RH4b preregister_rh4b_mitra_exact_higgs_laptop (conditional)": ([], ["rh4b"]),
    # 2026-09-05/06: the AP registrations
    "AP1 preregister_ap1_vendor_default": (["ap-tabicl-vd-higgs-var", "ap-tabicl-vd-magic-var", "ap-tabfm-vd-higgs-var",
                                            "ap-tabfm-vd-magic-var", "ap-tabicl-vd-dh-higgs", "ap-tabfm-vd-dh-higgs",
                                            "ap-mitra-vs-higgs-var"], ["ap1"]),
    "AP2 preregister_ap2_disjoint_accuracy": ([], []),
    "AP3 preregister_ap3_descriptives (analysis only)": ([], []),
    "AP4 preregister_ap4_last_cells": (["ap-mitra-dh-higgs", "ap-mitra-shuf-dh-higgs"], ["ap4"]),
    "AP5 preregister_ap5_remainder (conditional)": ([], []),
    # 2026-09-07: the local refits on the disjoint draws
    "AP6 preregister_ap6_local_refits_disjoint": (["ap-knnsqrt-dh-higgs", "ap-xgb-dh-higgs", "ap-knn5-dh-higgs"], []),
    # 2026-09-10: the synthetic-only TabPFN-2.5 classifier twin of the shipped v2.5 cells (scored by twin_score.py)
    "TW preregister_v25_synthetic_twin": ([], []),
}
# units scored by other scorers (JSON with a "units" list), by registration and id prefix
AP_JSON = {
    "AP1 preregister_ap1_vendor_default": [(f"{E}/ap_acc_score.json", ("V7", "V8", "V11"))],
    "AP2 preregister_ap2_disjoint_accuracy": [(f"{E}/ap_acc_score.json", ("A",))],
    "AP5 preregister_ap5_remainder (conditional)": [(f"{E}/ap_remainder_score.json", ("R",))],
    "TW preregister_v25_synthetic_twin": [(f"{E}/twin_score.json", ("P",))],
}
BASE = dict(regs=47, units=255, misses=77, unevaluable=8, scoped=1)
# units scored outside the two scorers' JSON (registration, id, outcome, source)
EXTRA = {"RH2 preregister_rh2_v3_disjoint_higgs": [("T3", "MISS", "TabICLv2 instance cells reproduce the MPS cells at 1e-3 (compare_cells.py; 2.5e-3 to 2.9e-3 from 1024 rows; the 2026-09-05 record 10:10 entry)")],
         # AP4 L1 and L2 (preregister_ap4_last_cells_2026-09-05.md): the 16,384 Mitra cells cannot run under the
         # deterministic harness because Mitra's shipped inference stack caps the support at 8192 rows (max_samples_support =
         # 8192, autogluon sklearn_interface.py); found 2026-09-06 00:26 when the macOS system's L1 cell raised at its first fit.
         # Unevaluable with the cause named.
         "AP4 preregister_ap4_last_cells": [(u, "UNEVALUABLE (Mitra max_samples_support = 8192; a 16,384-row support cannot be measured under the harness)", "AP4 " + u + ": the 16,384 Mitra cell, not runnable (support cap)")
                                            for u in ("L1a", "L1b", "L1c", "L2a", "L2b", "L2c")]}

def classify(outcome):
    o = str(outcome)
    if o.startswith("HIT"): return "hit"
    if o.startswith("MISS"): return "miss"
    if "modal HIT" in o: return "hit"
    if "non-modal" in o: return "miss"
    if o.startswith("UNEVALUABLE"): return "unevaluable"
    if o.startswith("SCOPED"): return "scoped"
    return "other:" + o[:30]

spread = json.load(open(f"{E}/rh_spread_score.json")) if os.path.exists(f"{E}/rh_spread_score.json") else {}
inf = {}
for b in ("rh3", "rh4", "rh7", "rh11", "rh4b", "ap1", "ap4"):
    for cand in (f"{E}/rh_inf_score_{b}_partial.json", f"{E}/rh_inf_score_{b}.json"):
        if os.path.exists(cand):
            inf[b] = json.load(open(cand)); break
tot = dict(regs=0, units=0, misses=0, unevaluable=0, scoped=0)
print(f"{'registration':46s} {'units':>5s} {'hit':>4s} {'miss':>4s} {'unev':>4s} {'other':>5s}")
for reg, (arms, batches) in REG.items():
    counts = dict(hit=0, miss=0, unevaluable=0, scoped=0, other=0); lines = []
    for a in arms:
        for u in spread.get(a, {}).get("units", []):
            c = classify(u["outcome"]); lines.append((u["id"], c, u["text"][:60]))
            counts[c if not c.startswith("other") else "other"] += 1
    for b in batches:
        for u in inf.get(b, {}).get("units", []):
            c = classify(u["outcome"]); lines.append((u["id"], c, u["text"][:60]))
            counts[c if not c.startswith("other") else "other"] += 1
    for uid, outcome, src in EXTRA.get(reg, []):
        c = classify(outcome); lines.append((uid, c, src[:60] + " [hand-scored]"))
        counts[c if not c.startswith("other") else "other"] += 1
    for path, prefixes in AP_JSON.get(reg, []):
        if os.path.exists(path):
            for u in json.load(open(path)).get("units", []):
                if str(u["id"]).startswith(prefixes):
                    c = classify(u["outcome"]); lines.append((u["id"], c, u["text"][:60]))
                    counts[c if not c.startswith("other") else "other"] += 1
    scored = counts["hit"] + counts["miss"]
    units = scored + counts["unevaluable"] + counts["scoped"]   # unevaluable and scoped units count in the total
    if units == 0:
        print(f"{reg:46s}  " + ("(analysis only, 0 units)" if "analysis only" in reg else "(no scorer output yet)")); continue
    print(f"{reg:46s} {units:5d} {counts['hit']:4d} {counts['miss']:4d} {counts['unevaluable']:4d} {counts['other']:5d}")
    if "-v" in sys.argv:
        for l in lines: print("      ", *l)
    if scored: tot["regs"] += 1
    tot["units"] += units; tot["misses"] += counts["miss"]; tot["unevaluable"] += counts["unevaluable"]; tot["scoped"] += counts["scoped"]
print("\nincrements:", tot)
print("ledger totals = the standing baseline + increments:",
      {k: BASE[k] + tot[k] for k in BASE})
print("units = hit + miss + unevaluable + scoped (the standing convention); UNEVALUABLE includes units whose arm has not finished until the close.")
