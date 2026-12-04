r"""Synthetic coverage check of the two stage-b interval
constructions (disclosed in preregister_c6_overlap_2026-08-18.md, RESULTS,
"post-hoc descriptive sensitivity"; no project data anywhere in this file).

Linear model, kappa = 1 by construction: pool of N rows with per-query
values A[i, q] = 0.8 z_i + 0.6 eps_iq (a shared latent so the Q queries are
correlated, as the real spread cells are); a "prediction" on a support is
the block mean. Design as the magic n = 4096 cell: N = 15216, n = 4096,
m = 3 disjoint blocks per partition, P = 32 partitions, R = 48 stored
overlapping draws, Q = 50 queries. Per replication: the primary estimator
kappa_p = log(V_disj / V_ovl) / (-log(1 - f)) (V_ovl from the R independent
draws), the within-arm estimator kappa_w = log(V_disj / (V_all / fac)) /
(-log(1 - f)) with fac = 1 + (m-1)/(Pm-1) * n/(N-n), and for each a
percentile bootstrap interval (B replicates; draws and partitions resampled
independently). Reports the across-replication SD of each estimator, the
95% interval coverage of kappa = 1, and the mean interval width.
Reproduces the numbers printed in App D of the paper (120 replications,
B = 400, seeds 1000 + rep): primary SD 0.567 / coverage 0.93 / width 2.11;
within-arm SD 0.059 / coverage 0.87 / width 0.20.
"""
from __future__ import annotations
import argparse, json
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=120)
    ap.add_argument("--b", type=int, default=400)
    ap.add_argument("--out", default="scripts/exp/ovl_coverage_sim.json")
    a = ap.parse_args()
    N, n, m, P, R, Q = 15216, 4096, 3, 32, 48, 50
    f = n / N; x = -np.log(1 - f)
    fac = 1 + (m - 1) / (P * m - 1) * n / (N - n)
    kp, kw, cover_p, cover_w, wid_p, wid_w = [], [], 0, 0, [], []
    for rep in range(a.reps):
        rng = np.random.default_rng(1000 + rep)
        z = rng.standard_normal(N)
        A = 0.8 * z[:, None] + 0.6 * rng.standard_normal((N, Q))
        Po = np.array([A[rng.choice(N, n, replace=False)].mean(axis=0) for _ in range(R)])
        Pr = np.empty((P, m, Q))
        for p in range(P):
            perm = rng.permutation(N)
            for j in range(m):
                Pr[p, j] = A[perm[j * n:(j + 1) * n]].mean(axis=0)
        v_ovl = Po.var(axis=0, ddof=1).mean()
        v_disj = np.nanvar(Pr, axis=1, ddof=1).mean()
        v_all = Pr.reshape(P * m, -1).var(axis=0, ddof=1).mean() / fac
        k_p = np.log(v_disj / v_ovl) / x; k_w = np.log(v_disj / v_all) / x
        kp.append(k_p); kw.append(k_w)
        lp = np.empty(a.b); lw = np.empty(a.b)
        for b in range(a.b):
            io = rng.integers(0, R, R); ip = rng.integers(0, P, P)
            vo = Po[io].var(axis=0, ddof=1).mean()
            vd = np.nanvar(Pr[ip], axis=1, ddof=1).mean()
            va = Pr[ip].reshape(P * m, -1).var(axis=0, ddof=1).mean() / fac
            lp[b] = np.log(vd / vo) / x; lw[b] = np.log(vd / va) / x
        cp = np.percentile(lp, [2.5, 97.5]); cw = np.percentile(lw, [2.5, 97.5])
        cover_p += cp[0] <= 1 <= cp[1]; cover_w += cw[0] <= 1 <= cw[1]
        wid_p.append(cp[1] - cp[0]); wid_w.append(cw[1] - cw[0])
    out = dict(design=dict(N=N, n=n, m=m, P=P, R=R, Q=Q, reps=a.reps, b=a.b),
               primary=dict(mean=float(np.mean(kp)), sd=float(np.std(kp)),
                            coverage=cover_p / a.reps, mean_width=float(np.mean(wid_p))),
               within=dict(mean=float(np.mean(kw)), sd=float(np.std(kw)),
                           coverage=cover_w / a.reps, mean_width=float(np.mean(wid_w))))
    print(json.dumps(out, indent=1))
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
