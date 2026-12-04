r"""Scorer: vendor-default ensemble on higgs.

Registered statistics (preregister_c6_ensemble_higgs_2026-08-18.md):
per-seed OLS of log stat on log n over 64-512 (six seeds; mean, SE), both
scales, for Q_pair_max, Q_pair, Q_mean, Q_max; t from unrounded fits;
paired deltas vs the single-estimator k13-tabpfn-higgs 64-512 fits with
pooled SE. Units N1-N6.
"""
from __future__ import annotations
import argparse, json, os
import numpy as np

ENS = "scripts/exp/ens_tabpfn_default_higgs.json"
SINGLE = "runs/2026-08-04T1329_k13-tabpfn-higgs/metrics.json"
STATS = ["Q_pair_max", "Q_pair", "Q_mean", "Q_max",
         "Q_pair_max_p", "Q_pair_p", "Q_mean_p", "Q_max_p"]


def fits(rows, key, nmax=512):
    sl = []
    for s in sorted({r["seed"] for r in rows}):
        sub = [r for r in rows if r["seed"] == s and r["n"] <= nmax]
        if len(sub) >= 3:
            x = np.log([r["n"] for r in sub])
            sl.append(np.polyfit(x, np.log([r[key] for r in sub]), 1)[0])
    sl = -np.array(sl)
    return float(sl.mean()), float(sl.std(ddof=1) / np.sqrt(len(sl))), len(sl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="scripts/exp/ens_score.json")
    a = ap.parse_args()
    if not os.path.exists(ENS):
        raise SystemExit("ensemble artifact missing")
    ens = json.load(open(ENS)); single = json.load(open(SINGLE))
    assert all(r.get("n_estimators") == 8 for r in ens), "not the 8-member ensemble"
    assert all(r.get("Q_clean") for r in ens), "not scheme B"
    out = dict(cells=len(ens), ns=sorted({r["n"] for r in ens}),
               seeds=sorted({r["seed"] for r in ens}), stats={})
    for key in STATS:
        ae, se_e, k = fits(ens, key)
        as_, se_s, _ = fits(single, key)
        pooled = float(np.sqrt(se_e ** 2 + se_s ** 2))
        out["stats"][key] = dict(ens=ae, ens_se=se_e, t_half=(ae - 0.5) / se_e,
                                 single=as_, single_se=se_s, delta=ae - as_,
                                 pooled_se=pooled, delta_t=(ae - as_) / pooled, seeds=k)
        print(f"{key:14s} ens {ae:.4f} ({se_e:.4f}) t_1/2 {(ae-0.5)/se_e:+.2f} | single {as_:.4f} "
              f"({se_s:.4f}) | delta {ae-as_:+.4f} = {(ae-as_)/pooled:+.2f} pooled SE")
    S = out["stats"]
    U = {}
    for name, key, tgt in [("N1", "Q_pair_max", 0.381), ("N2", "Q_pair", 0.374),
                           ("N3", "Q_pair_max_p", 0.409), ("N4", "Q_pair_p", 0.406)]:
        U[name] = dict(pred=f"{key} within 2 pooled SE of single-estimator {tgt}",
                       value=[S[key]["ens"], S[key]["delta_t"]],
                       outcome="HIT" if abs(S[key]["delta_t"]) <= 2 else "MISS")
    U["N5"] = dict(pred="ensemble higgs alpha(Q_pair_max) < 0.5 at the point estimate",
                   value=S["Q_pair_max"]["ens"],
                   outcome="HIT" if S["Q_pair_max"]["ens"] < 0.5 else "MISS")
    U["N6"] = dict(pred="ensemble higgs alpha(Q_pair_max) not above 1/2 at 3 SE",
                   value=S["Q_pair_max"]["t_half"],
                   outcome="HIT" if S["Q_pair_max"]["t_half"] < 3 else "MISS")
    out["units"] = U
    for k, u in U.items():
        print(f"[unit] {k}: {u['pred']} -> {u['outcome']} ({u['value']})")
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
