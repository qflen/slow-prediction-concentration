r"""T6-0 diagnostics: link-function audit (0a) + extremity Spearman (0b).

Registration: registrations/preregister_t6_0_diagnostics_2026-08-05.md.
Analysis of the T9 ladder's arm-0 influence artifacts; no model
calls. Runs only after arm-0's registered cell counts complete on both
datasets.

0a: is the p-minus-margin exponent gap the sigmoid link identity?
    Per cell J = mean_q p_q(1-p_q) over stored base_p; per seed
    gamma = -dlogJ/dlogn; delta = alpha(Q_mean_p) - alpha(Q_mean);
    r = delta - gamma. Identity iff |mean r| < 2 SE(r) on both datasets.
0b: per-deleted-row influence vs marginal extremity. Support rows are
    reconstructed exactly from the stored rng chain (si is the first draw
    of default_rng(seed); a cell's existence certifies the runner's
    two-class check passed on the same draw). extremity_i = max_f |z_if|
    with per-feature z on the cell's own support (ddof=1). Spearman rho
    per cell over the k=32 deleted rows; mean and SE over cells."""
from __future__ import annotations
import argparse, json
import numpy as np
from scripts.exp._loaders import get_loader


def _ranks(x):
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    sx = x[order]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and sx[j + 1] == sx[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def spearman(a, b):
    ra, rb = _ranks(np.asarray(a, float)), _ranks(np.asarray(b, float))
    ra, rb = ra - ra.mean(), rb - rb.mean()
    d = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / d) if d > 0 else 0.0


def per_seed_alpha(rows, stat):
    out = {}
    for s in sorted({r["seed"] for r in rows}):
        d = sorted([r for r in rows if r["seed"] == s], key=lambda r: r["n"])
        if len(d) >= 3:
            out[s] = -np.polyfit(np.log([r["n"] for r in d]),
                                 np.log([max(r[stat], 1e-30) for r in d]), 1)[0]
    return out


def audit_dataset(path, dataset):
    rows = json.load(open(path))
    res = {"dataset": dataset, "cells": len(rows)}
    # 0a
    gam, dl = [], []
    for s in sorted({r["seed"] for r in rows}):
        d = sorted([r for r in rows if r["seed"] == s], key=lambda r: r["n"])
        J = [float(np.mean([p * (1 - p) for p in r["base_p"]])) for r in d]
        gam.append(-np.polyfit(np.log([r["n"] for r in d]), np.log(J), 1)[0])
    a_m = per_seed_alpha(rows, "Q_mean")
    a_p = per_seed_alpha(rows, "Q_mean_p")
    dl = [a_p[s] - a_m[s] for s in a_m]
    r_ = np.array(dl) - np.array(gam)
    res["a0_gamma_mean"] = float(np.mean(gam))
    res["a0_delta_mean"] = float(np.mean(dl))
    res["a0_r_mean"] = float(r_.mean())
    res["a0_r_se"] = float(r_.std(ddof=1) / np.sqrt(len(r_)))
    res["a0_identity"] = bool(abs(res["a0_r_mean"]) < 2 * res["a0_r_se"])
    # secondary: per-cell regression of log ratio on log J
    lr = [np.log(max(r["Q_mean_p"], 1e-30) / max(r["Q_mean"], 1e-30)) for r in rows]
    lJ = [np.log(max(np.mean([p * (1 - p) for p in r["base_p"]]), 1e-30)) for r in rows]
    res["a0_percell_slope"] = float(np.polyfit(lJ, lr, 1)[0])
    # 0b
    ds = get_loader(dataset)()
    Xtr = ds.X_train.reset_index(drop=True).values
    rhos, rhos_p = [], []
    for r in rows:
        # Reconstruct run_cell's exact rng chain and VERIFY it against the
        # stored deletion indices before use (registration section 2): si is
        # the first draw, the query pool the second, ki the third; a chain
        # mismatch would desynchronize ki from row_indices and abort here.
        rng = np.random.default_rng(r["seed"])
        si = rng.choice(len(Xtr), r["n"], replace=False)
        n_test = len(ds.X_test)
        # 4*50+40: the runner's --n-query ARGUMENT (50 for every registered
        # cell), not the stored per-cell n_query (= clean-correct count)
        rng.choice(n_test, min(4 * 50 + 40, n_test), replace=False)
        ki = rng.choice(r["n"], min(32, r["n"]), replace=False)
        if [int(v) for v in ki] != list(r["row_indices"]):
            raise SystemExit(
                f"{dataset} n={r['n']} seed={r['seed']}: reconstructed ki "
                "does not match stored row_indices; rng chain mismatch")
        Xs = Xtr[si]
        mu, sd = Xs.mean(axis=0), Xs.std(axis=0, ddof=1)
        sd[sd == 0] = 1.0
        Z = np.abs((Xs - mu) / sd)
        ext = Z.max(axis=1)[np.array(r["row_indices"], int)]
        rhos.append(spearman(ext, r["row_influence"]))
        rhos_p.append(spearman(ext, r["row_influence_p"]))
    for key, v in (("b_rho", rhos), ("b_rho_p", rhos_p)):
        v = np.array(v)
        res[key + "_mean"] = float(v.mean())
        res[key + "_se"] = float(v.std(ddof=1) / np.sqrt(len(v)))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--higgs", default="scripts/exp/t9l_arm0_inf_higgs.json")
    ap.add_argument("--magic", default="scripts/exp/t9l_arm0_inf_magic.json")
    ap.add_argument("--expected-cells", type=int, default=36)
    ap.add_argument("--out", default="scripts/exp/t6_0_results.json")
    ap.add_argument("--tag", default="t6-0")
    a = ap.parse_args()
    out = []
    for path, dsname in ((a.higgs, "higgs"), (a.magic, "magic")):
        rows = json.load(open(path))
        if len(rows) != a.expected_cells:
            raise SystemExit(f"{dsname}: {len(rows)} cells != registered "
                             f"{a.expected_cells}; no scoring before counts complete")
        out.append(audit_dataset(path, dsname))
    json.dump(out, open(a.out, "w"), indent=1)
    with open(a.out.replace(".json", ".log"), "a") as lf:
        for r in out:
            line = (f"[{a.tag}] {r['dataset']}: 0a r={r['a0_r_mean']:+.3f} "
                    f"(SE {r['a0_r_se']:.3f}) identity={r['a0_identity']} "
                    f"gamma={r['a0_gamma_mean']:+.3f} delta={r['a0_delta_mean']:+.3f} "
                    f"percell_slope={r['a0_percell_slope']:+.2f} | "
                    f"0b rho={r['b_rho_mean']:+.3f} (SE {r['b_rho_se']:.3f}) "
                    f"rho_p={r['b_rho_p_mean']:+.3f} (SE {r['b_rho_p_se']:.3f})")
            print(line)
            lf.write(line + "\n")


if __name__ == "__main__":
    main()
