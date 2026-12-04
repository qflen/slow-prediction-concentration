r"""pol link-term accounting, analysis-only.

Registered statistic (preregister_c5_smallclosures_2026-08-11.md): the
t6-0 0a identity check VERBATIM on the stored strip-pol influence
artifact. Per seed: gamma = -dlogJ/dlogn, J = mean_q p_q(1-p_q) over the
stored base_p; delta = alpha(Q_mean_p) - alpha(Q_mean) (per-seed OLS
alphas, negated slopes); r = delta - gamma. Identity iff |mean r| <
2 SE(r). Share = gamma_mean / delta_mean. Zero model calls.
"""
from __future__ import annotations
import argparse, json
import numpy as np


def per_seed_alpha(rows, stat):
    out = {}
    for s in sorted({r["seed"] for r in rows}):
        d = sorted([r for r in rows if r["seed"] == s], key=lambda r: r["n"])
        if len(d) >= 3:
            out[s] = -np.polyfit(np.log([r["n"] for r in d]),
                                 np.log([max(r[stat], 1e-30) for r in d]), 1)[0]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default="scripts/exp/strip_pol_inf.json")
    ap.add_argument("--out", default="scripts/exp/pol_link_score.json")
    a = ap.parse_args()
    rows = json.load(open(a.path))
    gam = []
    seeds = sorted({r["seed"] for r in rows})
    for s in seeds:
        d = sorted([r for r in rows if r["seed"] == s], key=lambda r: r["n"])
        J = [float(np.mean([p * (1 - p) for p in r["base_p"]])) for r in d]
        gam.append(-np.polyfit(np.log([r["n"] for r in d]), np.log(J), 1)[0])
    a_m = per_seed_alpha(rows, "Q_mean")
    a_p = per_seed_alpha(rows, "Q_mean_p")
    dl = np.array([a_p[s] - a_m[s] for s in seeds])
    gam = np.array(gam)
    r_ = dl - gam
    out = dict(
        source=a.path, seeds=len(seeds), cells=len(rows),
        alpha_margin=[float(np.mean(list(a_m.values()))),
                      float(np.std(list(a_m.values()), ddof=1) / np.sqrt(len(a_m)))],
        alpha_prob=[float(np.mean(list(a_p.values()))),
                    float(np.std(list(a_p.values()), ddof=1) / np.sqrt(len(a_p)))],
        gamma_mean=float(gam.mean()), delta_mean=float(dl.mean()),
        r_mean=float(r_.mean()), r_se=float(r_.std(ddof=1) / np.sqrt(len(r_))),
        share=float(gam.mean() / dl.mean()) if dl.mean() != 0 else None,
        identity=bool(abs(r_.mean()) < 2 * (r_.std(ddof=1) / np.sqrt(len(r_)))))
    out["S4"] = dict(text="link identity does NOT close pol's gap "
                          "(|mean r| >= 2 SE)",
                     outcome="HIT" if not out["identity"] else "MISS")
    print(f"pol: alpha_margin {out['alpha_margin'][0]:.3f} "
          f"({out['alpha_margin'][1]:.3f}), alpha_prob {out['alpha_prob'][0]:.3f} "
          f"({out['alpha_prob'][1]:.3f})")
    print(f"gamma {out['gamma_mean']:+.3f}  delta {out['delta_mean']:+.3f}  "
          f"share {out['share']:.2f}  r {out['r_mean']:+.4f} +/- {out['r_se']:.4f} "
          f"-> identity {'HOLDS' if out['identity'] else 'FAILS'}; "
          f"S4 {out['S4']['outcome']}")
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
