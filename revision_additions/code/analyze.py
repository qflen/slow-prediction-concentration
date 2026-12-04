"""Scoring for R1-R4 exactly as registered (preregister_rebuttal_2026-11-06.md + addendum 1).
Usage: python analyze.py r1|r2|r3|r4   -> prints a report and writes ../results/<part>_scored.json"""
import glob, json, os, sys
import numpy as np

ROOT = "<CODE_ROOT>"
RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
DATASETS12 = ["electricity", "jm1", "phoneme", "numerai", "churn", "wilt", "credit_gmsc",
              "covertype_b", "pol", "house_16h", "miniboone", "eye_movements"]


def run(tag):
    fs = sorted(glob.glob(f"{ROOT}/runs/*_{tag}/metrics.json"))
    assert len(fs) == 1, (tag, fs)
    return {r["n"]: r for r in json.load(open(fs[0])) if isinstance(r, dict) and "probs" in r}


def slope(ns, spreads):
    return float(np.polyfit(np.log(ns), np.log(spreads), 1)[0])


def spread_of(P):                          # P: draws x queries
    return float(P.std(0, ddof=1).mean())


def rf_spread(P, V, B=1000):
    tot = P.var(0, ddof=1); mc = V.mean(0) / B
    return float(np.sqrt(np.maximum(tot - mc, 0)).mean())


def drift_ratio(Pn, rng, nsplit=200, qidx=None, sidx=None):
    """Pn: dict n -> draws x queries (same draw count at every n). Split-half unbiased drift."""
    ns = sorted(Pn); R = Pn[ns[0]].shape[0]; h = R // 2
    d2s, vs = [], []
    splits = [rng.permutation(R) for _ in range(nsplit)]
    for a, b in zip(ns[:-1], ns[1:]):
        A, Bm = Pn[a], Pn[b]
        if qidx is not None:
            A, Bm = A[:, qidx], Bm[:, qidx]
        acc = 0.0
        for s in splits:
            i1, i2 = s[:h], s[h:2 * h]
            if sidx is not None:
                i1, i2 = i1[sidx[a][0] % h], i2[sidx[a][1] % h]
            acc += np.mean((Bm[i1].mean(0) - A[i1].mean(0)) * (Bm[i2].mean(0) - A[i2].mean(0)))
        d2s.append(acc / len(splits)); vs.append(A.var(0, ddof=1).mean())
    return float(np.sqrt(max(np.mean(d2s), 0) / np.mean(vs)))


def r1():
    rng = np.random.default_rng(0)
    rows = {}
    spec = {"higgs": ("ask4-v25-higgs-var", "ask4-tabicl-higgs-var", "ca-logreg-higgs", "r1_higgs.npz"),
            "magic": ("ask4-v25-magic-var", "c7-tabicl-magic-var", "ca-logreg-magic", "r1_magic.npz")}
    for d in DATASETS12:
        spec[d] = (f"sa-{d}", f"sb-{d}", f"rs-logreg-{d}", f"r1_{d}.npz")
    for d, (tv, ti, tl, f) in spec.items():
        p = os.path.join(RES, f)
        if not os.path.exists(p):
            print(f"{d}: missing {f}"); continue
        z = np.load(p); ns = [int(n) for n in z["ns"]]
        if f"rf_p_n{ns[-1]}" not in z.files:
            print(f"{d}: incomplete"); continue
        V, I, Lg = run(tv), run(ti), run(tl)
        P = {"v25": {n: np.array(V[n]["probs"], float) for n in ns},
             "tabicl": {n: np.array(I[n]["probs"], float) for n in ns},
             "logreg": {n: np.array(Lg[n]["probs"], float)[: len(V[n]["probs"])] for n in ns},
             "hgb": {n: z[f"hgb_p_n{n}"] for n in ns}}
        s = {k: slope(ns, [spread_of(P[k][n]) for n in ns]) for k in P}
        s["rf"] = slope(ns, [rf_spread(z[f"rf_p_n{n}"], z[f"rf_v_n{n}"]) for n in ns])
        Prf = {n: z[f"rf_p_n{n}"] for n in ns}
        dr = {k: drift_ratio(P[k], rng) for k in ("v25", "tabicl", "logreg", "hgb")}
        dr["rf"] = drift_ratio(Prf, rng)
        flags = int(sum(z[f"hgb_flag_n{n}"].sum() for n in ns))
        rows[d] = dict(ns=ns, slope=s, drift=dr, hgb_flagged=flags)
        print(f"{d:14s} " + " ".join(f"{k}={v:+.3f}" for k, v in s.items())
              + "  drift " + " ".join(f"{k}={v:.2f}" for k, v in dr.items()) + f"  flagged={flags}")
    def score(sub):
        out = {}
        for t in ("v25", "tabicl"):
            out[f"P1a_{t}"] = sum(abs(r["slope"][t] - r["slope"]["rf"]) <
                                  min(abs(r["slope"][t] - r["slope"]["logreg"]), abs(r["slope"][t] - r["slope"]["hgb"]))
                                  for r in sub.values())
            out[f"P1c_{t}"] = sum(r["drift"][t] > r["drift"]["logreg"] for r in sub.values())
        out["P1b"] = sum(r["slope"]["v25"] > r["slope"]["hgb"] and r["slope"]["tabicl"] > r["slope"]["hgb"]
                         for r in sub.values())
        out["n_datasets"] = len(sub)
        return out
    sc = score(rows); sens = score({d: r for d, r in rows.items() if r["hgb_flagged"] == 0})
    print("registered:", sc); print("sensitivity (no flagged supports):", sens)
    json.dump(dict(rows=rows, registered=sc, sensitivity=sens), open(os.path.join(RES, "r1_scored.json"), "w"), indent=1)


def r2():
    rng = np.random.default_rng(1)
    z = np.load(os.path.join(RES, "r2_dh_higgs.npz")); ns = [int(n) for n in z["ns"]]
    tags = {"v25": "dh-v25-higgs", "v3": "rh-v3-dh-higgs", "tabicl": "rh-tabicl-dh-higgs",
            "tabfm": "rh-tabfm-dh-higgs", "logreg": "dh-logreg-higgs", "knnsqrt": "ap-knnsqrt-dh-higgs"}
    P, floors = {}, {}
    for k, t in tags.items():
        r = run(t)
        for n in ns:
            si = r[n]["support_indices"][:24]
            assert [list(x) for x in si] == [list(x) for x in z[f"si_n{n}"]], (k, n)
        P[k] = {n: np.array(r[n]["probs"], float)[:24] for n in ns}
        floors[k] = {n: r[n].get("floor_mean") for n in ns}
    P["hgb"] = {n: z[f"hgb_p_n{n}"] for n in ns}
    Prf, Vrf = {n: z[f"rf_p_n{n}"] for n in ns}, {n: z[f"rf_v_n{n}"] for n in ns}
    nq = P["v25"][ns[0]].shape[1]
    def all_slopes(qi, si):
        out = {k: slope(ns, [spread_of(P[k][n][si[n]][:, qi]) for n in ns]) for k in P}
        out["rf"] = slope(ns, [rf_spread(Prf[n][si[n]][:, qi], Vrf[n][si[n]][:, qi]) for n in ns])
        return out
    full = all_slopes(np.arange(nq), {n: np.arange(24) for n in ns})
    boots = [all_slopes(rng.integers(0, nq, nq), {n: rng.integers(0, 24, 24) for n in ns}) for _ in range(1000)]
    ci = {k: np.percentile([b[k] for b in boots], [2.5, 97.5]).tolist() for k in full}
    diff_hgb = {t: np.percentile([b["hgb"] - b[t] for b in boots], [2.5, 97.5]).tolist() for t in ("v25", "v3", "tabicl", "tabfm")}
    dr = {k: drift_ratio(P[k], rng) for k in P}; dr["rf"] = drift_ratio(Prf, rng)
    def dboot(Pd):
        vals = []
        for _ in range(300):
            qi = rng.integers(0, nq, nq); si = {n: (rng.integers(0, 24, 12), rng.integers(0, 24, 12)) for n in ns}
            vals.append(drift_ratio(Pd, rng, nsplit=20, qidx=qi, sidx=si))
        return np.percentile(vals, [2.5, 97.5]).tolist()
    dci = {k: dboot(P[k]) for k in P}; dci["rf"] = dboot(Prf)
    for k in full:
        print(f"{k:8s} slope {full[k]:+.3f} [{ci[k][0]:+.3f},{ci[k][1]:+.3f}]  drift/spread {dr[k]:.2f} [{dci[k][0]:.2f},{dci[k][1]:.2f}]")
    sc = dict(
        P2a=all(dr[t] >= 0.20 for t in ("v25", "v3", "tabicl", "tabfm", "rf")) and all(dr[t] <= 0.15 for t in ("logreg", "hgb")),
        P2b=sum(abs(full[t] - full["rf"]) <= 0.10 for t in ("v25", "v3", "tabicl", "tabfm")),
        P2c=sum(full["hgb"] < full[t] and diff_hgb[t][1] < 0 for t in ("v25", "v3", "tabicl", "tabfm")),
        diff_hgb_minus_tfm_ci=diff_hgb)
    print("scored:", sc)
    json.dump(dict(slope=full, slope_ci=ci, drift=dr, drift_ci=dci, scored=sc), open(os.path.join(RES, "r2_scored.json"), "w"), indent=1)


def r3():
    sys.path[:0] = [ROOT, f"{ROOT}/scripts/exp"]
    from _loaders import get_loader
    out = {}
    for d in ("magic", "pol"):
        ds = get_loader(d)(); Xtr = ds.X_train.values.astype(float); Xte = ds.X_test.values.astype(float)
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-12
        for m in ("v25A", "tabicl", "v25", "logreg"):
            p = os.path.join(RES, f"r3_infl_{m}.npz")
            if not os.path.exists(p):
                continue
            z = np.load(p); near_f, far_f, unf = [], [], []
            for r in range(6):
                if f"{d}_r{r}_D" not in z.files:
                    continue
                D, Bm, si, dele, fl = (z[f"{d}_r{r}_{k}"] for k in ("D", "B", "si", "del", "flip"))
                resp = np.abs(D - Bm)                                        # 52 x 50
                Zs = (Xtr[si] - mu) / sd; Zq = (Xte[:50] - mu) / sd
                dist = np.linalg.norm(Zs[:, None, :] - Zq[None, :, :], axis=2)
                near = dist.argsort(0).argsort(0) < int(0.10 * len(si))     # n x 50
                isf = np.isin(dele, fl)
                nr = near[dele]                                              # 52 x 50
                near_f += list(resp[isf][nr[isf]]); far_f += list(resp[isf][~nr[isf]]); unf += list(resp[~isf].ravel())
            if not near_f:
                continue
            L = np.mean(near_f) / np.mean(far_f); Rr = np.mean(np.r_[near_f, far_f]) / np.mean(unf)
            out[f"{d}_{m}"] = dict(L=float(L), R=float(Rr), n_near=len(near_f), n_far=len(far_f))
            print(f"{d:6s} {m:7s} L(near/far flipped)={L:.2f}  R(flipped/unflipped)={Rr:.2f}  [{len(near_f)} near, {len(far_f)} far]")
    # spread part
    sp = {}
    for m in ("v25", "v25A", "tabicl", "logreg", "rf"):
        p = os.path.join(RES, f"r3_spread_{m}.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p)
        for d in ("magic", "pol", "wilt", "higgs"):
            if f"{d}_n1024_p" not in z.files:
                continue
            lev = {}; sl = {}
            for k, rho in enumerate((0.0, 0.1, 0.2)):
                vals = []
                for n in (128, 256, 512, 1024):
                    Pm = z[f"{d}_n{n}_p"][k]; ok = ~np.isnan(Pm).any(1); Pm = Pm[ok]
                    if m == "rf":
                        Vm = z[f"{d}_n{n}_v"][k][ok]; vals.append(rf_spread(Pm, Vm))
                    else:
                        vals.append(spread_of(Pm))
                lev[rho] = vals[2]; sl[rho] = slope([128, 256, 512, 1024], vals)
            sp[f"{d}_{m}"] = dict(level512=lev, slope=sl, monotone=bool(lev[0.0] <= lev[0.1] <= lev[0.2]))
            print(f"{d:6s} {m:7s} spread@512 " + " ".join(f"{lev[r]:.4f}" for r in lev) + "  slopes " + " ".join(f"{sl[r]:+.3f}" for r in sl))
    sc = dict(
        P3a_tfm=[(k, v["L"]) for k, v in out.items() if k.split("_")[1] in ("v25A", "tabicl")],
        P3a_ctrl=[(k, v["L"]) for k, v in out.items() if k.split("_")[1] in ("v25", "logreg")],
        P3b=[(k, v["R"]) for k, v in out.items() if k.split("_")[1] in ("v25A", "tabicl")],
        P3c=sum(v["monotone"] for v in sp.values()), P3c_cases=len(sp))
    print("scored:", sc)
    json.dump(dict(influence=out, spread=sp, scored=sc), open(os.path.join(RES, "r3_scored.json"), "w"), indent=1, default=float)


def r4():
    from scipy import stats
    res = {}
    for m in ("v25", "v25A", "tabicl", "logreg"):
        p = os.path.join(RES, f"r4_{m}.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p)
        for d in ("higgs", "magic"):
            for mm in (5, 26):
                diffs = []
                for s in range(6):
                    k = f"{d}_s{s}_m{mm}_top"
                    if k not in z.files:
                        continue
                    top = z[k]; rnd = np.mean([z[f"{d}_s{s}_m{mm}_rand{j}"] for j in range(5)], axis=0)
                    diffs.append(top - rnd)
                if len(diffs) < 2:
                    continue
                diffs = np.array(diffs); mean = diffs.mean(0); se = diffs.std(0, ddof=1) / np.sqrt(len(diffs))
                q = stats.t.ppf(0.975, len(diffs) - 1)
                res[f"{d}_{m}_m{mm}"] = dict(mean=mean.tolist(), lo=(mean - q * se).tolist(), hi=(mean + q * se).tolist(), seeds=len(diffs))
                print(f"{d:6s} {m:7s} m={mm:2d}  d_acc={mean[0]:+.4f} [{mean[0]-q*se[0]:+.4f},{mean[0]+q*se[0]:+.4f}]  "
                      f"d_logloss={mean[1]:+.4f} [{mean[1]-q*se[1]:+.4f},{mean[1]+q*se[1]:+.4f}]")
    json.dump(res, open(os.path.join(RES, "r4_scored.json"), "w"), indent=1)


if __name__ == "__main__":
    {"r1": r1, "r2": r2, "r3": r3, "r4": r4}[sys.argv[1]]()
