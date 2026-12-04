#!/usr/bin/env python3
r"""AP3 addendum 1 (preregister_ap3_descriptives_2026-09-05_addendum_0044.md): post hoc descriptives
(c) to (i), recomputed from the artifacts with the paper's
conventions. No model call. No unit.

  (c) the paired fingerprint deltas (supported minus shipped) per block and dataset, one machine per pair;
  (d) the Mitra matched-window harness slope over 64-256 with the levels (notes to Table 4);
  (e) the duplicate-feature-row shares per strip dataset;
  (f) the four probability-scale twin t values of the notes to Table 11;
  (g) the 5-NN mean-type SEs and the eight pair gaps of Appendix F;
  (h) the pins of Appendix B.3: macOS system torch versions, the v3 checkpoint's state-dict count;
  (i) the absolute levels of the notes to Table 5.

Usage: PYTHONPATH=.:scripts/exp python scripts/exp/ap3_addendum.py [--out scripts/exp/ap3_descriptives_addendum.json] [--skip-e]"""
from __future__ import annotations
import argparse, glob, json, os, subprocess, sys
import numpy as np

E = "scripts/exp"
NS_FULL = (64, 128, 256, 512)


def rows_of(path):
    p = path if os.path.exists(path) else None
    if p is None:
        return None
    return [r for r in json.load(open(p)) if isinstance(r, dict)]


def find_run(tag):
    ds = sorted(glob.glob(f"runs/*_{tag}"))
    return ds[-1] + "/metrics.json" if ds else None


def per_seed_alphas(rows, stat, ns=NS_FULL):
    out = {}
    for s in sorted({r["seed"] for r in rows if "seed" in r}):
        sub = sorted([r for r in rows if r["seed"] == s and r["n"] in ns and stat in r], key=lambda r: r["n"])
        if len(sub) == len(ns):
            out[s] = -np.polyfit(np.log([r["n"] for r in sub]), np.log([max(r[stat], 1e-30) for r in sub]), 1)[0]
    return out


def fit(rows, stat, ns=NS_FULL):
    a = np.array(list(per_seed_alphas(rows, stat, ns).values()))
    if len(a) < 3:
        return None
    m, se = float(a.mean()), float(a.std(ddof=1) / np.sqrt(len(a)))
    return dict(alpha=m, se=se, t=(m - 0.5) / se, seeds=len(a))


def paired(rows_a, rows_b, stat, ns=NS_FULL):
    """per-seed alpha(a) - alpha(b), same seeds; mean, SE, t against zero"""
    A, B = per_seed_alphas(rows_a, stat, ns), per_seed_alphas(rows_b, stat, ns)
    seeds = sorted(set(A) & set(B))
    if len(seeds) < 3:
        return None
    d = np.array([A[s] - B[s] for s in seeds])
    return dict(delta=float(d.mean()), se=float(d.std(ddof=1) / np.sqrt(len(d))), t0=float(d.mean() / max(d.std(ddof=1) / np.sqrt(len(d)), 1e-30)),
                seeds=len(seeds), a_alpha=float(np.mean([A[s] for s in seeds])), b_alpha=float(np.mean([B[s] for s in seeds])))


def part_c():
    """Table 2's two delta rows: v2.5 and v3, fp off minus shipped, per block and dataset, one machine per pair."""
    pairs = {
        ("v2.5", "higgs", "mean-type margin (k=32)"):        ("runs/2026-08-05T0523_t9l-armA-inf-higgs/metrics.json", "runs/2026-08-05T0429_t9l-arm0-inf-higgs/metrics.json", "Q_pair", "laptop"),
        ("v2.5", "magic", "mean-type margin (k=32)"):        ("runs/2026-08-05T0537_t9l-armA-inf-magic/metrics.json", "runs/2026-08-05T0452_t9l-arm0-inf-magic/metrics.json", "Q_pair", "laptop"),
        ("v2.5", "higgs", "exact supremum (k=n)"):           (f"{E}/a4c_exact_v25A_higgs.json", "runs/2026-08-09T1744_ask2-exact-v25-higgs/metrics.json", "Q_pair_max", "laptop"),
        ("v2.5", "magic", "exact supremum (k=n)"):           ("runs/2026-08-10T0155_ask2-exact-v25A-magic/metrics.json", "runs/2026-08-09T1826_ask2-exact-v25-magic/metrics.json", "Q_pair_max", "laptop"),
        ("v2.5", "higgs", "mean-type probability (k=32)"):   ("runs/2026-08-05T0523_t9l-armA-inf-higgs/metrics.json", "runs/2026-08-05T0429_t9l-arm0-inf-higgs/metrics.json", "Q_pair_p", "laptop"),
        ("v2.5", "magic", "mean-type probability (k=32)"):   ("runs/2026-08-05T0537_t9l-armA-inf-magic/metrics.json", "runs/2026-08-05T0452_t9l-arm0-inf-magic/metrics.json", "Q_pair_p", "laptop"),
        ("v3", "higgs", "mean-type margin (k=32)"):          (f"{E}/rh_v3A_inf_higgs.json", f"{E}/rh_v3_inf_higgs.json", "Q_pair", "platform"),
        ("v3", "magic", "mean-type margin (k=32)"):          ("runs/2026-08-11T0615_v3defp-armA-inf-magic/metrics.json", "runs/2026-08-04T0644_k12-magic-tabpfn3-B/metrics.json", "Q_pair", "laptop"),
        ("v3", "higgs", "exact supremum (k=n)"):             (f"{E}/rh_v3A_exact_higgs.json", f"{E}/rh_v3_exact_higgs.json", "Q_pair_max", "platform"),
        ("v3", "magic", "exact supremum (k=n)"):             (f"{E}/rh_v3A_exact_magic.json", f"{E}/rh_v3_exact_magic.json", "Q_pair_max", "platform"),
        ("v3", "higgs", "mean-type probability (k=32)"):     (f"{E}/rh_v3A_inf_higgs.json", f"{E}/rh_v3_inf_higgs.json", "Q_pair_p", "platform"),
        ("v3", "magic", "mean-type probability (k=32)"):     ("runs/2026-08-11T0615_v3defp-armA-inf-magic/metrics.json", "runs/2026-08-04T0644_k12-magic-tabpfn3-B/metrics.json", "Q_pair_p", "laptop, if both arms store the probability twin; else a dash"),
    }
    out = {}
    print("== (c) paired fingerprint deltas, fp off minus shipped (per-seed alpha over 64-512; t against zero)")
    for (model, ds, block), (pa, pb, stat, machine) in pairs.items():
        ra, rb = rows_of(pa), rows_of(pb)
        key = f"{model} | {ds} | {block}"
        if ra is None or rb is None:
            out[key] = dict(missing=[p for p, r in ((pa, ra), (pb, rb)) if r is None]); print(f"  {key}: MISSING {out[key]['missing']}"); continue
        if not any(stat in r for r in ra) or not any(stat in r for r in rb):
            out[key] = dict(dash="one arm lacks the statistic", stat=stat, a=pa, b=pb); print(f"  {key}: dash (statistic {stat} not stored in both arms)"); continue
        d = paired(ra, rb, stat)
        out[key] = dict(stat=stat, a=pa, b=pb, machine=machine, **(d or {}))
        if d:
            print(f"  {key:52s} delta {d['delta']:+.3f} (SE {d['se']:.3f}, t0 {d['t0']:+.1f}) fp-off {d['a_alpha']:.3f} shipped {d['b_alpha']:.3f} [{machine}]")
        else:
            print(f"  {key}: fewer than three shared seeds")
    return out


def part_d():
    print("== (d) Mitra matched-window harness slope (notes to Table 4, M46)")
    h = rows_of("runs/2026-08-10T0344_ask4-mitra-higgs-var/metrics.json")
    v = rows_of("runs/2026-08-22T2218_ve-mitravs-higgs/metrics.json")
    out = {}
    if h and v:
        hh = {r["n"]: r for r in h}; vv = {r["n"]: r for r in v}
        ns = [64, 128, 256]
        unconf = [n for n in ns if hh[n].get("ratio", 1e9) >= 3.0]
        sl = float(np.polyfit(np.log(unconf), np.log([hh[n]["sd_mean"] for n in unconf]), 1)[0]) if len(unconf) >= 2 else None
        full_ns = [r["n"] for r in h if r.get("ratio", 1e9) >= 3.0]
        sl_full = float(np.polyfit(np.log(full_ns), np.log([hh[n]["sd_mean"] for n in full_ns]), 1)[0])
        out = dict(harness_arm="runs/2026-08-10T0344_ask4-mitra-higgs-var", harness_levels_64_256={str(n): hh[n]["sd_mean"] for n in ns},
                   harness_slope_64_256=sl, harness_unconfounded_cells=unconf, harness_slope_full=sl_full, harness_full_cells=full_ns,
                   stack_levels_64_256={str(n): vv[n]["sd_mean"] for n in ns if n in vv},
                   stack_slope_64_256=float(np.polyfit(np.log(ns), np.log([vv[n]["sd_mean"] for n in ns]), 1)[0]))
        print(f"  harness 64-256 slope {sl:+.3f} on cells {unconf}; levels " + ", ".join(f"{n}: {hh[n]['sd_mean']:.4f}" for n in ns)
              + f"; full-window slope {sl_full:+.3f} on {full_ns}; stack levels " + ", ".join(f"{n}: {vv[n]['sd_mean']:.4f}" for n in ns if n in vv) + f"; stack slope {out['stack_slope_64_256']:+.3f}")
    return out


def part_e():
    print("== (e) duplicate feature rows per strip dataset (the pipeline's loaded frames)")
    sys.path.insert(0, "."); sys.path.insert(0, E)
    from scripts.exp._loaders import STRIP, get_loader
    out = {}
    for name in sorted(STRIP):
        try:
            ds = get_loader(name)()
        except Exception as e:  # report, never hide
            out[name] = dict(error=str(e)[:200]); print(f"  {name}: load failed: {e}"); continue
        import pandas as pd
        X = pd.concat([ds.X_train, ds.X_test], ignore_index=True); y = pd.concat([ds.y_train, ds.y_test], ignore_index=True)
        key = pd.util.hash_pandas_object(X, index=False)
        counts = key.map(key.value_counts())
        dup_rows = int((counts > 1).sum()); n = int(len(X))
        grp = pd.DataFrame({"k": key, "y": y.values})
        conflicting_groups = grp.groupby("k")["y"].nunique()
        conflicting_keys = set(conflicting_groups[conflicting_groups > 1].index)
        rows_in_conflict = int(grp["k"].isin(conflicting_keys).sum())
        out[name] = dict(rows=n, duplicate_rows=dup_rows, duplicate_share=dup_rows / n, duplicate_groups=int((key.value_counts() > 1).sum()),
                         conflicting_groups=len(conflicting_keys), rows_in_conflicting_groups=rows_in_conflict, conflicting_share=rows_in_conflict / n)
        print(f"  {name:14s} rows {n:7d}  duplicate rows {dup_rows:6d} ({100 * dup_rows / n:5.2f}%) in {out[name]['duplicate_groups']} groups; label-conflicting groups {len(conflicting_keys)} covering {rows_in_conflict} rows ({100 * rows_in_conflict / n:.2f}%)")
    return out


def part_f():
    print("== (f) probability-scale twins, k=32 -> k=n, v2.5 shipped (notes to Table 11, M26)")
    out = {}
    for ds, k32, kn in (("higgs", "runs/2026-08-05T0429_t9l-arm0-inf-higgs/metrics.json", "runs/2026-08-09T1744_ask2-exact-v25-higgs/metrics.json"),
                        ("magic", "runs/2026-08-05T0452_t9l-arm0-inf-magic/metrics.json", "runs/2026-08-09T1826_ask2-exact-v25-magic/metrics.json")):
        for st in ("Q_pair_max_p", "Q_pair_p"):
            for lab, path in (("k=32", k32), ("k=n", kn)):
                r = rows_of(path); f = fit(r, st) if r else None
                out[f"{ds} {st} {lab}"] = f
                if f:
                    print(f"  {ds:5s} {st:13s} {lab:4s} alpha {f['alpha']:.3f} (SE {f['se']:.3f}) t {f['t']:+.1f}")
    return out


def part_g():
    print("== (g) 5-NN mean-type SEs at k=n and the pair gaps to v2.5's k=n cells (Appendix F, M41)")
    out = {}
    knn = {}
    for ds, path in (("higgs", f"{E}/kn_refit_higgs.json"), ("magic", f"{E}/kn_refit_magic.json")):
        rows = [r for r in (rows_of(path) or []) if r.get("model") == "knn"]
        knn[ds] = {st: fit(rows, st) for st in ("Q_pair", "Q_pair_max")}
        out[f"5-NN {ds}"] = knn[ds]
        for st, f in knn[ds].items():
            if f:
                print(f"  5-NN {ds} {st:10s} alpha {f['alpha']:.3f} (SE {f['se']:.3f})")
    v25 = {"higgs": {"shipped": "runs/2026-08-09T1744_ask2-exact-v25-higgs/metrics.json", "supported": f"{E}/a4c_exact_v25A_higgs.json"},
           "magic": {"shipped": "runs/2026-08-09T1826_ask2-exact-v25-magic/metrics.json", "supported": "runs/2026-08-10T0155_ask2-exact-v25A-magic/metrics.json"}}
    gaps = {}
    for ds in ("higgs", "magic"):
        for cfg, path in v25[ds].items():
            rows = rows_of(path)
            for st in ("Q_pair_max", "Q_pair"):
                f = fit(rows, st) if rows else None; k = knn[ds].get(st)
                if f and k:
                    pooled = float(np.sqrt(f["se"] ** 2 + k["se"] ** 2)); gap = abs(f["alpha"] - k["alpha"]) / pooled
                    gaps[f"{ds} {cfg} {st}"] = dict(v25=f["alpha"], v25_se=f["se"], knn=k["alpha"], knn_se=k["se"], gap_pooled_se=gap)
                    print(f"  {ds:5s} v2.5 {cfg:9s} {st:10s} {f['alpha']:.3f} ({f['se']:.3f}) vs 5-NN {k['alpha']:.3f} ({k['se']:.3f}): {gap:.1f} pooled SE")
    out["gaps"] = gaps
    return out


def part_h():
    print("== (h) pins (Appendix B.3, M50)")
    out = {}
    for venv in (".venv", ".venv-tabpfn", ".venv-tabfm", ".venv-mitra", ".venv-tabpfn-v1"):
        py = f"{venv}/bin/python"
        if os.path.exists(py):
            v = subprocess.run([py, "-c", "import torch; print(torch.__version__)"], capture_output=True, text=True).stdout.strip()
            out[venv] = v; print(f"  {venv}: torch {v}")
    ck = os.path.expanduser("~/.cache/tabpfn/tabpfn-v3-classifier-v3_default.ckpt")
    for cand in (ck, os.environ.get("TICP_TABPFN_CACHE", "")):
        if os.path.exists(cand):
            r = subprocess.run([".venv-tabpfn/bin/python", "-c", f"import torch; d=torch.load('{cand}', map_location='cpu', weights_only=False); sd=d.get('state_dict', d) if isinstance(d, dict) else d; sd=sd if isinstance(sd, dict) else {{}}; import itertools; n=sum(v.numel() for v in sd.values() if hasattr(v,'numel')); print(n, len(sd), list(d.keys())[:6] if isinstance(d, dict) else type(d))"], capture_output=True, text=True)
            out["v3_state_dict_count"] = r.stdout.strip() or r.stderr.strip()[-300:]; print(f"  v3 checkpoint state-dict count: {out['v3_state_dict_count']}"); break
    return out


def part_i():
    print("== (i) absolute levels, disjoint higgs (notes to Table 5, M58)")
    out = {}
    for lab, path in (("v2.5", "runs/2026-08-22T1837_dh-v25-higgs/metrics.json"), ("logreg", "runs/2026-08-22T1648_dh-logreg-higgs/metrics.json")):
        rows = rows_of(path); lv = {r["n"]: r["sd_mean"] for r in rows}
        out[lab] = {str(n): lv.get(n) for n in (1024, 8192, 16384, 32768)}
        print(f"  {lab:6s} " + ", ".join(f"{n}: {lv[n]:.3f} ({lv[n]:.5f})" for n in (1024, 8192, 16384, 32768) if n in lv))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{E}/ap3_descriptives_addendum.json")
    ap.add_argument("--skip-e", action="store_true")
    a = ap.parse_args()
    R = dict(registration="registrations/preregister_ap3_descriptives_2026-09-05_addendum_0044.md",
             c_paired_fingerprint_deltas=part_c(), d_mitra_matched_window=part_d(),
             e_duplicate_rows=(None if a.skip_e else part_e()), f_prob_twins=part_f(), g_knn_gaps=part_g(), h_pins=part_h(), i_levels=part_i())
    json.dump(R, open(a.out, "w"), indent=1, default=float)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
