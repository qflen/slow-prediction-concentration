#!/usr/bin/env python3
r"""Family-wise multiplicity analysis over the paper's threshold classifications.

Registered: the 2026-08-22 presentation registration,
item F. Family: every cut for which the paper prints a signed t against 1/2,
re-fitted here from the stored per-cell artifacts by the paper's convention
(per-seed OLS slope of log Q on log n over the cut's window; alpha = negated
slope; mean and SE over seeds; t = (alpha - 1/2)/SE; two-sided p on df = seeds - 1).
Correction: Holm at family-wise 0.05 over the whole family (primary) and within
each table (secondary). Output: family size, survivors, and the status of the
paper's claimed classifications (|t| >= 3).

Groups (artifact files -> cuts):
  table1      k7/k8/k11/k12 production arms, n in {64..512}, Q_pair_max and Q_pair (margin)
  table1p     the same arms on the probability scale where stored (Q_pair_max_p, Q_pair_p)
  exactsup    k = n reruns (ask2 v25 higgs/magic, v25A magic, tabicl higgs/magic, mex1 mitra
              magic, c7 tabfm magic), both statistics, margin (+ probability where stored)
  strip       strip_*_inf.json, twelve datasets, Q_pair_max and Q_pair_max_p (Table 12)
  dstrip      dstrip_*_inf.json, twelve datasets, Q_pair_max and Q_pair (Table 14 twin)
  ens         ens_tabpfn_default_*.json if present (App G ensemble cuts)
Cuts with fewer than 3 seeds are skipped and listed.


Flag semantics (2026-09-05):
  default        the printed family: the groups plus the 2026-09-05 registrations k = 32 and all-deletion
                 cuts (RH_TABLE1, RH_TABLE1P, RH_EXACT, the rule-d rerun rows included), which sit
                 inside the registered groups table1, table1p and exactsup.
  --c8-baseline  the family printed before the program (106 cuts, 22 survivors), for the record.
  --with-rms     adds the Q_pair_rms cuts as an "rms" group; they stay OUTSIDE the printed family,
                 disclosed by name with the fully enlarged count and the
                 survivors that drop or join."""
from __future__ import annotations

import glob
import json
import os
import re

import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
E = os.path.join(ROOT, "scripts", "exp")


def fit(rows, key, ns):
    seeds = sorted(set(r["seed"] for r in rows))
    sl = []
    for s in seeds:
        d = sorted([r for r in rows if r["seed"] == s and r["n"] in ns and key in r], key=lambda r: r["n"])
        if len(d) < 3:
            continue
        sl.append(-np.polyfit(np.log([r["n"] for r in d]), np.log([max(r[key], 1e-30) for r in d]), 1)[0])
    if len(sl) < 3:
        return None
    sl = np.array(sl)
    m, se = sl.mean(), sl.std(ddof=1) / np.sqrt(len(sl))
    t = (m - 0.5) / se
    df = len(sl) - 1
    p = 2 * stats.t.sf(abs(t), df)
    return {"alpha": float(m), "se": float(se), "t": float(t), "df": int(df), "p": float(p), "seeds": len(sl)}


def load(path):
    d = json.load(open(path))
    return [r for r in d if isinstance(r, dict) and "seed" in r and "n" in r]


TABLE1 = {
    "TabICLv2-higgs": "k7_higgs_tabicl.json", "TabICLv2-magic": "k11_magic_tabicl.json",
    "TabFM-higgs": "k7_higgs_tabfm.json", "TabFM-magic": "k11_magic_tabfm.json",
    "Mitra-higgs": "k7_higgs_mitra.json", "Mitra-magic": "k11_magic_mitra.json",
    "TabPFNv2.5-higgs": "k8_higgs_tabpfn25.json", "TabPFNv2.5-magic": "k11_magic_tabpfn25_B.json",
    "TabPFNv3-magic": "k12_magic_tabpfn3_B.json",
}
EXACT = {
    "v2.5-higgs k=n": "ask2_exact_v25_higgs.json", "v2.5-magic k=n": "ask2_exact_v25_magic.json",
    "v2.5-defp-magic k=n": "ask2_exact_v25A_magic.json", "TabICLv2-higgs k=n": "ask2_exact_tabicl_higgs.json",
    "TabICLv2-magic k=n": "ask2_exact_tabicl_magic.json", "Mitra-magic k=n": "mex1_mitra_magic.json",
    "TabFM-magic k=n": "c7_exact_tabfm_magic.json",
}


# the 2026-09-05 registrations (2026-09): registered arms whose cuts print a
# signed t enter the family when their artifacts exist; before they land the family is the
# 106 cuts of the 2026-08-22 registration, unchanged. The shipped v3 higgs k = 32 arm joins table1;
# the TabFM k = 32 reruns supply TabFM's probability-scale twins (their margin cuts stay the
# K7/K11 files'); the new all-deletion arms join exactsup. The supported k = 32 cuts stay
# outside the family, as Appendix E's not-mapped sentence discloses for their v2.5 siblings.
RH_TABLE1 = {"TabPFNv3-higgs": "rh_v3_inf_higgs.json"}
RH_TABLE1P = {"TabFM-higgs": "rh_tabfm_inf_higgs.json", "TabFM-magic": "rh_tabfm_inf_magic.json"}
RH_EXACT = {"v3-magic k=n": "rh_v3_exact_magic.json", "v3-defp-magic k=n": "rh_v3A_exact_magic.json",
            "TabFM-higgs k=n": "rh_tabfm_exact_higgs.json", "Mitra-higgs k=n": "rh_mitra_exact_higgs.json",
            # the two shipped v2.5 reruns print as their own Table 11 rows (rule d), so their k = n cuts are cuts
            "v2.5-higgs rerun k=n": "rh_v25_exact_higgs_rms.json", "v2.5-magic rerun k=n": "rh_v25_exact_magic_rms.json",
            # RH11 (registered 2026-09-05 14:05): v3 at the all-deletion maximum on higgs, both configurations
            "v3-higgs k=n": "rh_v3_exact_higgs.json", "v3-defp-higgs k=n": "rh_v3A_exact_higgs.json"}
# Q_pair_rms cuts (Table 11's RMS column and its probability twins in the notes) are printed with a
# signed t but were never mapped into the family (a pre-existing gap: the two TabICLv2 cuts of arm
# RMS). --with-rms adds an "rms" group: TabICLv2's stored matrices plus every the 2026-09-05 registrations rerun whose
# matrices exist. Off by default so the baseline (106 cuts) stays reproducible.
# RH4b (2026-09-05): the Mitra all-deletion higgs arm completed on the macOS system over
# 64 to 256 replaces the capped platform attempt (64 to 128) in the family once its run directory exists.
def _mitra_higgs_kn():
    lap = "rh_mitra_exact_higgs_laptop.json"
    return lap if os.path.exists(os.path.join(E, lap)) and finished(lap) else "rh_mitra_exact_higgs.json"


# the 2026-09-06 registrations (2026-09-06; the AP1 addendum, section 1): every new
# cut with a printed signed t against 1/2 enters the family through these groups, the count recomputed once at
# the program's close. AP1's two vendor-default deletion arms on magic (k = 32, both scales stored) join table1
# and table1p; AP4's L3 arm (the Mitra magic all-deletion maximum completed to 512 on the macOS system, k = n on every row)
# replaces the 64 to 256 mex1 arm in exactsup, as Table 11's Mitra magic row now prints the 64 to 512 window.
AP_TABLE1 = {"TabICLv2-vd-magic": "ap_tabicl_vd_inf_magic.json", "TabFM-vd-magic": "ap_tabfm_vd_inf_magic.json"}


def _mitra_magic_kn():
    ap = "ap_mitra_exact_magic.json"
    return ap if os.path.exists(os.path.join(E, ap)) and glob.glob(os.path.join(ROOT, "runs", "*_ap-mitra-exact-magic")) else "mex1_mitra_magic.json"


RMS_ARMS = {"TabICLv2-higgs": ("rms_tabicl_higgs.json", "rms_tabicl_higgs_mats", None),
            "TabICLv2-magic": ("rms_tabicl_magic.json", "rms_tabicl_magic_mats", None),
            "v2.5-higgs": ("rh_v25_exact_higgs_rms.json", "rh_v25_exact_higgs_rms_mats", None),
            "v2.5-magic": ("rh_v25_exact_magic_rms.json", "rh_v25_exact_magic_rms_mats", None),
            "v2.5-defp-magic": ("rh_v25A_exact_magic_rms.json", "rh_v25A_exact_magic_rms_mats", None),
            "v2.5-defp-higgs": ("rh_v25A_exact_higgs_rms.json", "rh_v25A_exact_higgs_rms_mats", None),
            "TabFM-magic": ("rh_tabfm_exact_magic_rms.json", "rh_tabfm_exact_magic_rms_mats", None),
            "Mitra-magic": ("rh_mitra_exact_magic_rms.json", "rh_mitra_exact_magic_rms_mats", None),
            "v3-magic": ("rh_v3_exact_magic.json", "rh_v3_exact_magic_mats", None),
            "v3-higgs": ("rh_v3_exact_higgs.json", "rh_v3_exact_higgs_mats", None),
            "v3-defp-higgs": ("rh_v3A_exact_higgs.json", "rh_v3A_exact_higgs_mats", None),
            "v3-defp-magic": ("rh_v3A_exact_magic.json", "rh_v3A_exact_magic_mats", None),
            "TabFM-higgs": ("rh_tabfm_exact_higgs.json", "rh_tabfm_exact_higgs_mats", None),
            "Mitra-higgs": ("rh_mitra_exact_higgs.json", "rh_mitra_exact_higgs_mats", None),   # resolved at use time: the macOS system completion once finished
            "logreg-higgs": ("rh_refit_kn_higgs_rms.json", "rh_refit_kn_higgs_rms_mats", "logreg"),
            "logreg-magic": ("rh_refit_kn_magic_rms.json", "rh_refit_kn_magic_rms_mats", "logreg"),
            "knn-higgs": ("rh_refit_kn_higgs_rms.json", "rh_refit_kn_higgs_rms_mats", "knn"),
            "knn-magic": ("rh_refit_kn_magic_rms.json", "rh_refit_kn_magic_rms_mats", "knn"),
            # the 2026-09-06 registrations (2026-09-06): the two vendor-default deletion arms on magic store their matrices
            "TabICLv2-vd-magic": ("ap_tabicl_vd_inf_magic.json", "ap_tabicl_vd_inf_magic_mats", None),
            "TabFM-vd-magic": ("ap_tabfm_vd_inf_magic.json", "ap_tabfm_vd_inf_magic_mats", None)}


def finished(json_path):
    """A the 2026-09-05 registrations artifact counts once its run directory (the manifest, written after the runner exits)
    exists; until then its cuts are withheld (never score mid-run)."""
    tag = os.path.basename(json_path).replace(".json", "").replace("_", "-")
    if not tag.startswith("rh-"):
        return True
    return bool(glob.glob(os.path.join(ROOT, "runs", f"*_{tag}")))


def rms_rows(json_path, mats_dir, model=None):
    """Rows with Q_pair_rms and Q_pair_rms_p attached from the stored matrices (rms_score.py's
    cell_stats, verbatim: query mean of the per-query RMS over pairs of deleted-row margins)."""
    rows = [r for r in load(json_path) if model is None or r.get("model") == model]
    out = []
    for r in rows:
        prefix = f"{model}_" if model else ""
        p = os.path.join(mats_dir, f"{prefix}n{r['n']}_s{r['seed']}.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p)
        rr = dict(r)
        for tag, M in (("", z["D"]), ("_p", z["DP"])):
            k = M.shape[0]
            iu = np.triu_indices(k, 1)
            P = M[:, None, :] - M[None, :, :]
            rr["Q_pair_rms" + tag] = float(np.sqrt((P[iu] ** 2).mean(axis=0)).mean())
        out.append(rr)
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-rms", action="store_true", help="add the Q_pair_rms cuts as an 'rms' group (see RMS_ARMS)")
    ap.add_argument("--with-rh", action="store_true", default=True, help="(default since 2026-09-05 12:45, addendum 2: the 2026-09-05 registrations k = 32 and exact-supremum cuts, the rerun rows' cuts included, sit inside the registered groups and are part of the printed family)")
    ap.add_argument("--c8-baseline", dest="with_rh", action="store_false", help="reproduce the family printed before the 2026-09-05 registrations (106 cuts, 22 survivors)")
    ap.add_argument("--without-ap", dest="with_ap", action="store_false", default=True, help="reproduce the family printed before the 2026-09-06 registrations (146 cuts, 22 survivors; the revision state)")
    args = ap.parse_args()
    if not args.with_rh:
        args.with_ap = False
    cuts = []
    skipped = []

    def add(group, name, rows, key, ns, label):
        f = fit(rows, key, ns)
        if f is None:
            skipped.append(f"{group}:{name}:{key}")
            return
        cuts.append({"group": group, "cut": f"{name} {label}", **f})

    for name, fn in TABLE1.items():
        rows = load(os.path.join(E, fn))
        ns = (64, 128, 256, 512)
        add("table1", name, rows, "Q_pair_max", ns, "pair-max margin")
        add("table1", name, rows, "Q_pair", ns, "pair-mean margin")
        if any("Q_pair_max_p" in r for r in rows):
            add("table1p", name, rows, "Q_pair_max_p", ns, "pair-max prob")
            add("table1p", name, rows, "Q_pair_p", ns, "pair-mean prob")
        elif args.with_rh and name in RH_TABLE1P and os.path.exists(os.path.join(E, RH_TABLE1P[name])) and finished(RH_TABLE1P[name]):
            rows_p = load(os.path.join(E, RH_TABLE1P[name]))   # the 2026-09-05 registrations probability-scale twins
            add("table1p", name, rows_p, "Q_pair_max_p", ns, "pair-max prob (2026-09 rerun)")
            add("table1p", name, rows_p, "Q_pair_p", ns, "pair-mean prob (2026-09 rerun)")
    for name, fn in RH_TABLE1.items():
        p = os.path.join(E, fn)
        if not (args.with_rh and os.path.exists(p) and finished(fn)):
            continue
        rows = load(p)
        ns = (64, 128, 256, 512)
        add("table1", name, rows, "Q_pair_max", ns, "pair-max margin")
        add("table1", name, rows, "Q_pair", ns, "pair-mean margin")
        if any("Q_pair_max_p" in r for r in rows):
            add("table1p", name, rows, "Q_pair_max_p", ns, "pair-max prob")
            add("table1p", name, rows, "Q_pair_p", ns, "pair-mean prob")
    for name, fn in AP_TABLE1.items():   # the 2026-09-06 registrations: the vendor-default deletion arms on magic (AP1, V10)
        p = os.path.join(E, fn)
        if not (args.with_ap and os.path.exists(p) and glob.glob(os.path.join(ROOT, "runs", "*_" + fn.replace(".json", "").replace("_", "-")))):
            continue
        rows = load(p)
        ns = (64, 128, 256, 512)
        add("table1", name, rows, "Q_pair_max", ns, "pair-max margin (vendor default)")
        add("table1", name, rows, "Q_pair", ns, "pair-mean margin (vendor default)")
        add("table1p", name, rows, "Q_pair_max_p", ns, "pair-max prob (vendor default)")
        add("table1p", name, rows, "Q_pair_p", ns, "pair-mean prob (vendor default)")
    # classical anchors in Table 1
    for ds, fn in (("higgs", "k7_refit_reference.json"), ("magic", "k11_magic_refit.json")):
        rows = load(os.path.join(E, fn))
        for model in sorted(set(r.get("model") for r in rows)):
            rr = [r for r in rows if r.get("model") == model]
            add("table1", f"{model}-{ds}", rr, "Q_pair_max", (64, 128, 256, 512), "pair-max margin")
            add("table1", f"{model}-{ds}", rr, "Q_pair", (64, 128, 256, 512), "pair-mean margin")
    RH_EXACT["Mitra-higgs k=n"] = _mitra_higgs_kn()
    if args.with_ap:
        EXACT["Mitra-magic k=n"] = _mitra_magic_kn()   # the 2026-09-06 registrations: the 64 to 512 completion (AP4, L3)
    for name, fn in {**EXACT, **({k: v for k, v in RH_EXACT.items() if os.path.exists(os.path.join(E, v)) and finished(v)} if args.with_rh else {})}.items():
        p = os.path.join(E, fn)
        if not os.path.exists(p):
            skipped.append(f"exactsup:{name}:missing")
            continue
        rows = load(p)
        ns = tuple(sorted(set(r["n"] for r in rows)))
        add("exactsup", name, rows, "Q_pair_max", ns, "pair-max margin")
        add("exactsup", name, rows, "Q_pair", ns, "pair-mean margin")
        if any("Q_pair_max_p" in r for r in rows):
            add("exactsup", name, rows, "Q_pair_max_p", ns, "pair-max prob")
            add("exactsup", name, rows, "Q_pair_p", ns, "pair-mean prob")
    for group, pat, keys in (("strip", "strip_*_inf.json", ("Q_pair_max", "Q_pair_max_p")), ("strip", "pilot_electricity_inf.json", ("Q_pair_max", "Q_pair_max_p")),
                             ("dstrip", "dstrip_*_inf.json", ("Q_pair_max", "Q_pair"))):
        for p in sorted(glob.glob(os.path.join(E, pat))):
            ds = re.sub(r"^(?:d?strip|pilot)_(.*)_inf\.json$", r"\1", os.path.basename(p))
            rows = load(p)
            ns = tuple(sorted(set(r["n"] for r in rows)))
            for k in keys:
                add(group, f"{group}:{ds}", rows, k, ns, k)
    for p in sorted(glob.glob(os.path.join(E, "ens_tabpfn_default_*.json"))):
        rows = load(p)
        if not rows:
            continue
        name = os.path.basename(p).replace(".json", "")
        ns = tuple(sorted(set(r["n"] for r in rows)))
        add("ens", name, rows, "Q_pair_max", ns, "pair-max margin")
        add("ens", name, rows, "Q_pair", ns, "pair-mean margin")

    if args.with_rms:
        for name, (fn, md, model) in RMS_ARMS.items():
            if name == "Mitra-higgs":   # RH4b: the macOS system completion replaces the capped platform attempt once finished
                fn = _mitra_higgs_kn(); md = fn.replace(".json", "_mats")
            p, d = os.path.join(E, fn), os.path.join(E, md)
            if not (os.path.exists(p) and os.path.isdir(d) and finished(fn)):
                continue
            rows = rms_rows(p, d, model)
            if not rows:
                continue
            ns = tuple(sorted(set(r["n"] for r in rows)))
            add("rms", name, rows, "Q_pair_rms", ns, "pair-rms margin")
            add("rms", name, rows, "Q_pair_rms_p", ns, "pair-rms prob")

    m = len(cuts)
    order = sorted(range(m), key=lambda i: cuts[i]["p"])
    # Holm over the whole family
    surv = set()
    for rank, i in enumerate(order):
        thr = 0.05 / (m - rank)
        if cuts[i]["p"] <= thr:
            surv.add(i)
        else:
            break
    for i, c in enumerate(cuts):
        c["holm_family"] = i in surv
        c["claimed"] = abs(c["t"]) >= 3
    # per-table Holm
    for g in sorted(set(c["group"] for c in cuts)):
        idx = [i for i, c in enumerate(cuts) if c["group"] == g]
        mg = len(idx)
        og = sorted(idx, key=lambda i: cuts[i]["p"])
        for rank, i in enumerate(og):
            ok = cuts[i]["p"] <= 0.05 / (mg - rank)
            cuts[i]["holm_table"] = ok
            if not ok:
                for j in og[rank + 1:]:
                    cuts[j]["holm_table"] = False
                break
        else:
            pass
        for i in idx:
            cuts[i].setdefault("holm_table", True)

    claimed = [c for c in cuts if c["claimed"]]
    print(f"family size m = {m} cuts ({len(skipped)} skipped: {skipped})")
    print(f"claimed classifications (|t| >= 3): {len(claimed)}; survive Holm over the family: {sum(c['holm_family'] for c in claimed)}; survive Holm within table: {sum(c['holm_table'] for c in claimed)}")
    print(f"Bonferroni threshold p = {0.05 / m:.2e}; at df 5 that is |t| >= {stats.t.isf(0.05 / m / 2, 5):.1f}; at df 2 |t| >= {stats.t.isf(0.05 / m / 2, 2):.1f}")
    for c in sorted(cuts, key=lambda c: c["p"]):
        flag = ("CLAIMED" if c["claimed"] else "       ")
        print(f"  {flag} {c['group']:8s} {c['cut']:42s} alpha {c['alpha']:+.3f} ({c['se']:.3f}) t {c['t']:+6.1f} df {c['df']} p {c['p']:.2e} holm-family {'Y' if c['holm_family'] else 'n'} holm-table {'Y' if c['holm_table'] else 'n'}")
    out = os.path.join(E, "mult_score_with_rms.json" if args.with_rms else "mult_score.json")
    json.dump({"m": m, "cuts": cuts, "skipped": skipped}, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
