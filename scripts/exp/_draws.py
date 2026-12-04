r"""Support sampling shared by the spread runners.

The disjoint-support convention follows
registrations/preregister_c9_disjoint_higgs_2026-08-22.md. Both
variance_vs_n.py and k10b_tabpfn.py use this implementation. The larger
HIGGS pool changes the index space, so these are new draws rather than
reproductions of the earlier overlapping supports."""
from __future__ import annotations

import numpy as np

SUPPORT_SEED_BASE = 10_000


def draw_overlapping_supports(ytr_v, n, reps, seed_base=SUPPORT_SEED_BASE):
    """Reference copy of the original K10 convention: R independent draws that
    may overlap. Draw r uses np.random.default_rng(seed_base + r).choice(pool,
    n, replace=False), redrawn once with the same rng if it has fewer than two
    classes. The runners keep their own inline copy of these lines so the
    default (non-disjoint) path stays byte-identical; this copy exists for the
    tests and for readers comparing the two conventions."""
    pool = len(ytr_v)
    out = []
    for r in range(reps):
        rng = np.random.default_rng(seed_base + r)
        si = rng.choice(pool, n, replace=False)
        if len(np.unique(ytr_v[si])) < 2:
            si = rng.choice(pool, n, replace=False)
        out.append(si)
    return out


def check_disjoint_capacity(pool_rows, ns, reps):
    """Fail fast: raise SystemExit before any fitting if some n in ns (that
    fits in the pool on its own) cannot host reps pairwise-disjoint supports."""
    bad = [n for n in ns if n <= pool_rows and reps * n > pool_rows]
    if bad:
        raise SystemExit(
            f"--disjoint: reps * n exceeds the pool of {pool_rows} rows for n in {bad} "
            f"(reps={reps}); use --dataset higgs_full (ticp/data/higgs_full.py), fewer "
            f"reps, or smaller n")


def draw_disjoint_supports(ytr_v, n, reps, seed_base=SUPPORT_SEED_BASE):
    """R pairwise-disjoint supports of size n over a pool of len(ytr_v) rows.

    Draw r uses rng = np.random.default_rng(seed_base + r) and chooses n rows
    without replacement from the rows not used by draws 0..r-1: a boolean
    `available` mask over the pool, cand = np.flatnonzero(available),
    si = cand[rng.choice(len(cand), n, replace=False)]. If the draw has fewer
    than two classes it is redrawn ONCE with the same rng from the same
    candidates (the existing single-redraw convention); then available[si] is
    cleared. Draw 0 therefore coincides with the overlapping convention's draw
    0 over the same pool; later draws differ. Returns a list of reps int index
    arrays, each of length n. Raises SystemExit when reps * n exceeds the pool.
    """
    pool = int(len(ytr_v))
    if reps * n > pool:
        raise SystemExit(
            f"--disjoint: reps * n = {reps} * {n} = {reps * n} exceeds the pool of "
            f"{pool} rows; use --dataset higgs_full (ticp/data/higgs_full.py) or fewer reps")
    available = np.ones(pool, dtype=bool)
    out = []
    for r in range(reps):
        rng = np.random.default_rng(seed_base + r)
        cand = np.flatnonzero(available)
        si = cand[rng.choice(len(cand), n, replace=False)]
        if len(np.unique(ytr_v[si])) < 2:
            si = cand[rng.choice(len(cand), n, replace=False)]
        available[si] = False
        out.append(si)
    return out
