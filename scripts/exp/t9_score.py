r"""T9 ladder scoring: the registered statistics, verbatim.

Registration: registrations/preregister_t9_ladder_2026-08-05.md
(section 5 statistics, section 6 predictions, section 7 kills). Refuses
to score any (arm, instrument, dataset) whose registered cell count is
incomplete. Emits t9_ladder_results.json plus printed lines matching the
registration's skeleton tables."""
from __future__ import annotations
import argparse, json, os
import numpy as np

ARMS = ["0", "A", "B", "C", "D"]
DATASETS = ["higgs", "magic"]
PROD = [64, 128, 256, 512]
EXT = [64, 128, 256, 512, 1024, 2048]
STATS = ["Q_mean", "Q_max", "Q_pair_max", "Q_mean_p", "Q_pair_max_p"]
EXPECT_INF = {"0": 36, "A": 36, "B": 24, "C": 24, "D": 24}
EXPECT_VAR = 5
EXPECT_PROBE = 2
# MPS production baselines (registration section 2, recomputed 2026-08-05)
MPS = {
    ("higgs", "Q_mean"): (0.305, 0.127), ("higgs", "Q_max"): (0.343, 0.104),
    ("higgs", "Q_pair_max"): (0.381, 0.112),
    ("magic", "Q_mean"): (0.361, 0.094), ("magic", "Q_max"): (0.339, 0.042),
    ("magic", "Q_pair_max"): (0.301, 0.040),
}
MPS_VSLOPE = {"higgs": -0.119, "magic": -0.338}


def load(path, expect, what, arm=None):
    if not os.path.exists(path):
        raise SystemExit(f"missing {path}")
    rows = json.load(open(path))
    if len(rows) != expect:
        raise SystemExit(f"{what}: {len(rows)} cells != registered {expect}; "
                         "no scoring before counts complete")
    if arm is not None:
        tags = {r.get("t9_arm", "0" if arm == "0" else None) for r in rows}
        if tags != {arm}:
            raise SystemExit(f"{what}: t9_arm tags {tags} != expected {arm!r}; "
                             "misnamed or mixed file")
    return rows


def per_seed_alpha(rows, stat, window):
    out = {}
    for s in sorted({r["seed"] for r in rows}):
        d = sorted([r for r in rows if r["seed"] == s and r["n"] in window],
                   key=lambda r: r["n"])
        if len(d) >= 3:
            out[s] = float(-np.polyfit(np.log([r["n"] for r in d]),
                                       np.log([max(r[stat], 1e-30) for r in d]), 1)[0])
    return out


def mean_se(vals):
    v = np.array(list(vals), float)
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))


def var_slope(rows, sd_key="sd_per_query", idx=None):
    """Slope over the arm's unconfounded cells (fixed at point estimate)."""
    ok = [r for r in rows if r["ratio"] >= 3.0]
    if len(ok) < 3:
        return None, [r["n"] for r in ok]
    ns = [r["n"] for r in ok]
    if idx is None:
        V = [float(np.mean(r[sd_key])) for r in ok]
    else:
        V = [float(np.mean(np.array(r[sd_key])[idx])) for r in ok]
    return float(np.polyfit(np.log(ns), np.log(V), 1)[0]), ns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="scripts/exp/t9l")
    ap.add_argument("--boot", type=int, default=10_000)
    ap.add_argument("--force-report", action="store_true",
                    help="diagnosis only: print full output past a registered "
                         "halt (consistency >2 SE or P2 runner-bug flag). "
                         "Never a scoring mode.")
    ap.add_argument("--out", default="scripts/exp/t9_ladder_results.json")
    a = ap.parse_args()

    inf, var, probe = {}, {}, {}
    for arm in ARMS:
        for ds in DATASETS:
            inf[arm, ds] = load(f"{a.prefix}_arm{arm}_inf_{ds}.json",
                                EXPECT_INF[arm], f"inf arm {arm} {ds}", arm)
            var[arm, ds] = load(f"{a.prefix}_arm{arm}_var_{ds}.json",
                                EXPECT_VAR, f"var arm {arm} {ds}", arm)
            probe[arm, ds] = load(f"{a.prefix}_arm{arm}_probe_{ds}.json",
                                  EXPECT_PROBE, f"probe arm {arm} {ds}", arm)

    R = {"alphas": {}, "deltas": {}, "levels": {}, "variance": {}, "probe": {},
         "gates": {}, "consistency": {}, "ledger": {}}

    # gates: d_ident; confounded cells (d_ident > 1e-6) are EXCLUDED from
    # every statistic and reported (registration section 3).
    excluded = []
    for ds in DATASETS:
        keep = []
        for r in inf["D", ds]:
            if r.get("d_ident", 0.0) > 1e-6:
                excluded.append(("inf", ds, r["n"], r["seed"], r["d_ident"]))
            else:
                keep.append(r)
        inf["D", ds] = keep
        keep_v = []
        for r in var["D", ds]:
            if r.get("d_ident", 0.0) > 1e-6:
                excluded.append(("var", ds, r["n"], None, r["d_ident"]))
            else:
                keep_v.append(r)
        var["D", ds] = keep_v
    worst = max((e[4] for e in excluded), default=0.0)
    R["gates"]["d_ident_excluded_cells"] = excluded
    R["gates"]["d_ident_max_excluded"] = worst
    R["gates"]["d_ident_max_inf"] = max(
        max((r.get("d_ident", 0.0) for r in inf["D", ds]), default=0.0)
        for ds in DATASETS)
    R["gates"]["d_ident_max_var"] = max(
        max((r.get("d_ident", 0.0) for r in var["D", ds]), default=0.0)
        for ds in DATASETS)
    R["gates"]["d_ident_pass"] = not excluded

    # exponents + paired deltas
    for ds in DATASETS:
        for arm in ARMS:
            win = PROD
            for stat in STATS:
                al = per_seed_alpha(inf[arm, ds], stat, win)
                R["alphas"][f"{arm}|{ds}|prod|{stat}"] = mean_se(al.values()) + (al,)
            if arm in ("0", "A"):
                for stat in STATS:
                    al = per_seed_alpha(inf[arm, ds], stat, EXT)
                    R["alphas"][f"{arm}|{ds}|ext|{stat}"] = mean_se(al.values()) + (al,)
        for arm in ARMS[1:]:
            for winname, win in (("prod", PROD),) + ((("ext", EXT),) if arm == "A" else ()):
                for stat in STATS:
                    a0 = per_seed_alpha(inf["0", ds], stat, win)
                    ax = per_seed_alpha(inf[arm, ds], stat, win)
                    dl = [ax[s] - a0[s] for s in sorted(a0) if s in ax]
                    R["deltas"][f"{arm}|{ds}|{winname}|{stat}"] = mean_se(dl)
            # levels (prod window, Q_mean and Q_max, log scale, paired by cell)
            for stat in ("Q_mean", "Q_max"):
                cells0 = {(r["n"], r["seed"]): r[stat] for r in inf["0", ds]
                          if r["n"] in PROD}
                cellsx = {(r["n"], r["seed"]): r[stat] for r in inf[arm, ds]
                          if r["n"] in PROD}
                dl = [np.log(max(cellsx[k], 1e-30)) - np.log(max(cells0[k], 1e-30))
                      for k in sorted(cells0) if k in cellsx]
                R["levels"][f"{arm}|{ds}|{stat}"] = mean_se(dl)

    # variance slopes + paired query bootstrap vs arm 0
    rng = np.random.default_rng(0)
    nq = len(var["0", "higgs"][0]["sd_per_query"])
    boot_idx = rng.integers(0, nq, size=(a.boot, nq))
    for ds in DATASETS:
        s0, ns0 = var_slope(var["0", ds])
        R["variance"][f"0|{ds}"] = dict(slope=s0, cells=ns0,
                                        min_ratio=min(r["ratio"] for r in var["0", ds]))
        for arm in ARMS[1:]:
            sx, nsx = var_slope(var[arm, ds])
            ent = dict(slope=sx, cells=nsx,
                       min_ratio=min(r["ratio"] for r in var[arm, ds]))
            if s0 is not None and sx is not None:
                d = np.empty(a.boot)
                for b in range(a.boot):
                    idx = boot_idx[b]
                    sb0, _ = var_slope(var["0", ds], idx=idx)
                    sbx, _ = var_slope(var[arm, ds], idx=idx)
                    d[b] = sbx - sb0
                ent["delta"] = float(sx - s0)
                ent["delta_ci95"] = [float(np.percentile(d, 2.5)),
                                     float(np.percentile(d, 97.5))]
            R["variance"][f"{arm}|{ds}"] = ent

    # probe ratios (margin scale primary; p scale secondary, registered
    # "both scales")
    for ds in DATASETS:
        base = {r["n"]: r["order_std_mean"] for r in probe["0", ds]}
        base_p = {r["n"]: r["order_std_mean_p"] for r in probe["0", ds]}
        R["probe"][f"0|{ds}"] = base
        for arm in ARMS[1:]:
            R["probe"][f"{arm}|{ds}"] = {
                r["n"]: dict(val=r["order_std_mean"],
                             ratio=r["order_std_mean"] / max(base[r["n"]], 1e-30),
                             ratio_p=r["order_std_mean_p"] / max(base_p[r["n"]], 1e-30))
                for r in probe[arm, ds]}
    # variance-grid floors (P4 secondary): ratio arm/arm0 per n
    R["var_floors"] = {}
    for ds in DATASETS:
        f0 = {r["n"]: r["floor_mean"] for r in var["0", ds]}
        for arm in ARMS[1:]:
            R["var_floors"][f"{arm}|{ds}"] = {
                r["n"]: r["floor_mean"] / max(f0.get(r["n"], 0.0), 1e-30)
                for r in var[arm, ds] if r["n"] in f0}

    # consistency vs MPS
    for (ds, stat), (m_a, m_se) in MPS.items():
        c_a, c_se, _ = R["alphas"][f"0|{ds}|prod|{stat}"]
        z = abs(c_a - m_a) / np.sqrt(c_se ** 2 + m_se ** 2)
        R["consistency"][f"{ds}|{stat}"] = dict(cpu=c_a, cpu_se=c_se, mps=m_a,
                                                mps_se=m_se, z=float(z),
                                                within_2se=bool(z <= 2.0))
    for ds in DATASETS:
        R["consistency"][f"{ds}|vslope"] = dict(
            cpu=R["variance"][f"0|{ds}"]["slope"], mps=MPS_VSLOPE[ds])

    # registered halts (hard stops)
    bad = [k for k, v in R["consistency"].items()
           if "vslope" not in k and not v["within_2se"]]
    if bad and not a.force_report:
        json.dump(R, open(a.out, "w"), indent=1, default=str)
        raise SystemExit(
            f"HALT (registration section 2): arm-0 vs MPS beyond 2 SE on "
            f"{bad}; diagnose device dependence before scoring. Partial "
            f"results written to {a.out}; rerun with --force-report only "
            f"for diagnosis output.")

    # prediction ledger
    L = {}
    for ds in DATASETS:
        d_a, d_se = R["deltas"][f"A|{ds}|prod|Q_mean"]
        L[f"P1a {ds}"] = "HIT" if (d_a > 0 and abs(d_a) > d_se) else "MISS"
        lv, lv_se = R["levels"][f"A|{ds}|Q_mean"]
        lv2, lv2_se = R["levels"][f"A|{ds}|Q_max"]
        L[f"P1b {ds}"] = "HIT" if (lv < 0 and abs(lv) > lv_se and
                                   lv2 < 0 and abs(lv2) > lv2_se) else "MISS"
    p2 = all(abs(R["deltas"][f"A|{ds}|prod|Q_pair_max"][0]) <
             R["deltas"][f"A|{ds}|prod|Q_pair_max"][1] for ds in DATASETS)
    L["P2 both"] = "HIT" if p2 else "MISS (RUNNER-BUG FLAG: halt scoring)"
    if not p2 and not a.force_report:
        R["ledger"] = L
        json.dump(R, open(a.out, "w"), indent=1, default=str)
        raise SystemExit(
            "HALT (registration P2/outcome-mapping 5): Q_pair_max moved >= 1 "
            "SE under arm A on a dataset; salt-clean-by-construction violated, "
            "runner bug suspected. No mechanism scoring. Partial results "
            f"written to {a.out}; --force-report for diagnosis output only.")
    vh = R["variance"]["A|higgs"]
    if vh.get("delta") is not None:
        ci = vh["delta_ci95"]
        L["P3 higgs"] = "HIT" if (vh["delta"] < 0 and ci[1] < 0) else "MISS"
    else:
        L["P3 higgs"] = "INCONCLUSIVE (variance slope unevaluable)"
    # P4 registered as one conjunctive unit (<=0.1 at BOTH probed n); per-n
    # detail reported alongside (registration amendment 2026-08-05).
    p4_cells = R["probe"]["C|higgs"]
    L["P4 higgs"] = ("HIT" if all(e["ratio"] <= 0.1 for e in p4_cells.values())
                     else "MISS")
    for n_, e in p4_cells.items():
        L[f"  P4 detail n={n_}"] = f"ratio={e['ratio']:.3f}"
    # P5a: per dataset where P1a hit.
    for ds in DATASETS:
        if L[f"P1a {ds}"] == "HIT":
            dA = R["deltas"][f"A|{ds}|prod|Q_mean"][0]
            dB = R["deltas"][f"B|{ds}|prod|Q_mean"][0]
            L[f"P5a {ds}"] = "HIT" if (dA != 0 and dB / dA >= 0.5) else "MISS"
        else:
            L[f"P5a {ds}"] = "N/A (P1a missed here)"
    vb = R["variance"]["B|higgs"]
    if vb.get("delta") is not None:
        ci = vb["delta_ci95"]
        L["P5b"] = "HIT" if (ci[0] <= 0 <= ci[1]) else "MISS"
    else:
        L["P5b"] = "INCONCLUSIVE (variance slope unevaluable)"
    dD = abs(R["deltas"]["D|higgs|prod|Q_mean"][0])
    dmax = max(abs(R["deltas"][f"{x}|higgs|prod|Q_mean"][0]) for x in "ABC")
    L["P6"] = "HIT" if dD >= dmax else "MISS"
    # kills (two-sided "unchanged" nulls, never MISS-derived;
    # an unevaluable variance leg cannot license a kill)
    dA, seA = R["deltas"]["A|higgs|prod|Q_mean"]
    dD_, seD = R["deltas"]["D|higgs|prod|Q_mean"]
    va, vd = R["variance"]["A|higgs"], R["variance"]["D|higgs"]
    if va.get("delta") is None or vd.get("delta") is None:
        L["K-track"] = "INCONCLUSIVE (variance leg unevaluable)"
    else:
        a_null = (abs(dA) <= 2 * seA and
                  va["delta_ci95"][0] <= 0 <= va["delta_ci95"][1])
        d_null = (abs(dD_) <= 2 * seD and
                  vd["delta_ci95"][0] <= 0 <= vd["delta_ci95"][1])
        L["K-track"] = "FIRED (track dead)" if (a_null and d_null) else "not fired"
    p1_alpha_null = all(
        abs(R["deltas"][f"A|{ds}|prod|Q_mean"][0]) <
        R["deltas"][f"A|{ds}|prod|Q_mean"][1] for ds in DATASETS)
    p1_level_null = all(
        abs(R["levels"][f"A|{ds}|Q_mean"][0]) < R["levels"][f"A|{ds}|Q_mean"][1]
        and abs(R["levels"][f"A|{ds}|Q_max"][0]) < R["levels"][f"A|{ds}|Q_max"][1]
        for ds in DATASETS)
    # "floors unchanged" band [0.5, 2.0] declared by registration amendment
    # 2026-08-05, before any arm-C cell existed.
    c_floor_null = all(0.5 <= e["ratio"] <= 2.0 for e in p4_cells.values())
    L["K-plan"] = "FIRED (track dead)" if (p1_alpha_null and p1_level_null
                                            and c_floor_null) else "not fired"
    R["ledger"] = L

    json.dump(R, open(a.out, "w"), indent=1, default=str)
    print("== gates ==")
    print(f"  d_ident max inf={R['gates']['d_ident_max_inf']:.2e} "
          f"var={R['gates']['d_ident_max_var']:.2e} pass={R['gates']['d_ident_pass']}")
    if R["gates"]["d_ident_excluded_cells"]:
        print(f"  EXCLUDED confounded arm-D cells: "
              f"{R['gates']['d_ident_excluded_cells']}")
    print("== influence, prod window, alpha(Q_mean) [alpha (SE); delta vs 0 (SE)] ==")
    for arm in ARMS:
        line = f"  {arm}:"
        for ds in DATASETS:
            al, se, _ = R["alphas"][f"{arm}|{ds}|prod|Q_mean"]
            if arm == "0":
                line += f"  {ds} {al:+.3f} ({se:.3f})"
            else:
                d, dse = R["deltas"][f"{arm}|{ds}|prod|Q_mean"]
                line += f"  {ds} {al:+.3f} ({se:.3f}) d={d:+.3f} ({dse:.3f})"
        print(line)
    print("== extended window, arms 0/A, alpha(Q_mean)/alpha(Q_mean_p) ==")
    for arm in ("0", "A"):
        for ds in DATASETS:
            am, ase, _ = R["alphas"][f"{arm}|{ds}|ext|Q_mean"]
            ap_, apse, _ = R["alphas"][f"{arm}|{ds}|ext|Q_mean_p"]
            print(f"  {arm} {ds}: {am:+.3f} ({ase:.3f}) / {ap_:+.3f} ({apse:.3f})")
    print("== variance slopes ==")
    for ds in DATASETS:
        for arm in ARMS:
            e = R["variance"][f"{arm}|{ds}"]
            extra = ""
            if arm != "0" and e.get("delta") is not None:
                extra = f" d={e['delta']:+.3f} CI[{e['delta_ci95'][0]:+.3f},{e['delta_ci95'][1]:+.3f}]"
            print(f"  {arm} {ds}: {e['slope']} minV/F={e['min_ratio']:.1f}{extra}")
    print("== probe (margin-scale mean std; ratios vs arm 0, margin / p) ==")
    for ds in DATASETS:
        for arm in ARMS[1:]:
            for n_, e in R["probe"][f"{arm}|{ds}"].items():
                print(f"  {arm} {ds} n={n_}: {e['val']:.2e} "
                      f"ratio={e['ratio']:.3f} ratio_p={e['ratio_p']:.3f}")
    print("== variance-grid floor ratios vs arm 0 (P4 secondary) ==")
    for key, d in R["var_floors"].items():
        print(f"  {key}: " + " ".join(f"n={n_}:{v:.3f}" for n_, v in d.items()))
    print("== consistency vs MPS production ==")
    for k, v in R["consistency"].items():
        if "vslope" in k:
            print(f"  {k}: cpu={v['cpu']} mps={v['mps']}")
        else:
            print(f"  {k}: cpu {v['cpu']:+.3f} ({v['cpu_se']:.3f}) vs mps "
                  f"{v['mps']:+.3f} ({v['mps_se']:.3f}) z={v['z']:.2f} "
                  f"within2SE={v['within_2se']}")
    print("== prediction ledger ==")
    for k, v in L.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
