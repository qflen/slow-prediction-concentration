def pair_stats(M, base):
    """Length-matched statistics from the raw deletion-margin matrix.

    M[j, q] = margin of query q with sampled row i_j deleted (n-1 rows).
    base[q] = margin with the full support (n rows).

    Q_mean compares n-1 against n and so inherits any global length-dependent
    margin shift; Q_pair compares n-1 against n-1, cancelling it exactly.
    See preregister_k7_lengthmatched_2026-08-03.md.
    """
    import numpy as _np
    D = _np.abs(M - base[None, :])
    mi, mx = D.mean(axis=0), D.max(axis=0)
    cv2 = D.var(axis=0) / _np.maximum(mi ** 2, 1e-30)
    k = M.shape[0]
    iu = _np.triu_indices(k, 1)
    P = _np.abs(M[:, None, :] - M[None, :, :])[iu]        # (pairs, queries)
    pm, pmx = P.mean(axis=0), P.max(axis=0)
    pcv2 = P.var(axis=0) / _np.maximum(pm ** 2, 1e-30)
    shift = _np.abs((M - base[None, :]).mean(axis=0))     # common-shift estimate
    return dict(Q_mean=float(mi.mean()), Q_max=float(mx.mean()),
                Q_p99=float(_np.percentile(D, 99)),
                CV2=float(cv2.mean()), n_eff_val=float(cv2.mean()),
                Q_pair=float(pm.mean()), Q_pair_max=float(pmx.mean()),
                CV2_pair=float(pcv2.mean()),
                common_shift=float(shift.mean()),
                shift_frac=float(shift.mean() / max(mi.mean(), 1e-30)))
