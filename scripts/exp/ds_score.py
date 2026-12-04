#!/usr/bin/env python3
"""Scorer for arm DS (dimension grid on Nagler's design, TabPFN v1).

Registered: registrations/preregister_c8_classical_spread_2026-08-22.md
section 5. Windows: shipped 64-1024, bend 1024-4096 (the registered DS1/DS2
window), extension 1024-8192; the registered spread statistic (OLS slope of
log sd_mean on log n over unconfounded cells, V >= 3F) with the paired
support-resampled 95 percent interval (B = 10^4, default_rng(0)) and P(attain).
Reference: the d = 5 amd1 arm (amd1_v1_var_synthetic.json, R = 200) over the
same windows. Units: DS1 (d = 10 attains over 1024-4096), DS2 (d = 28 does NOT
attain over 1024-4096), DS3 (64-1024 slope flatter at d = 28 than at d = 5).
"""
import json, sys
import numpy as np
sys.path.insert(0, "scripts/exp")
from ca_score import score_window  # identical statistic and resampling convention

WINDOWS = {"shipped": (64, 1024), "bend": (1024, 4096), "extension": (1024, 8192)}
FILES = {5: "scripts/exp/amd1_v1_var_synthetic.json", 10: "scripts/exp/ds_v1_var_synthetic_d10.json", 28: "scripts/exp/ds_v1_var_synthetic_d28.json"}
out = {}
for d, f in FILES.items():
    rows = [r for r in json.load(open(f)) if "probs" in r]
    out[d] = {w: score_window(rows, lo, hi, 10_000, "synthetic") for w, (lo, hi) in WINDOWS.items()}
    print(f"[ds] d={d}: " + "; ".join(f"{w} {v['point']:+.3f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}] P={v['p_attain']:.2f} ({v['status']})" for w, v in out[d].items()))
units = {
    "DS1": ("d=10 attains over 1024-4096", out[10]["bend"]["point"] <= -0.5, 0.65),
    "DS2": ("d=28 does not attain over 1024-4096", out[28]["bend"]["point"] > -0.5, 0.55),
    "DS3": ("64-1024 slope flatter at d=28 than at d=5", out[28]["shipped"]["point"] > out[5]["shipped"]["point"], 0.70),
}
res = {k: {"prediction": p, "outcome": "HIT" if c else "MISS", "prior": pr} for k, (p, c, pr) in units.items()}
for k, v in res.items():
    print(f"  {k}: {v['prediction']}: {v['outcome']} (prior {v['prior']:.2f})")
json.dump({"windows": {str(k): v for k, v in out.items()}, "units": res}, open("scripts/exp/ds_score.json", "w"), indent=1)
