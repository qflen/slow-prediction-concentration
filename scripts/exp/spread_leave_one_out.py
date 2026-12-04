"""Post-hoc context-size sensitivity using the published disjoint-spread fit.

This module only refits stored probabilities. It does not resample queries,
alter floor exclusions, or score new registered predictions.
"""

from __future__ import annotations

import numpy as np


def leave_one_size_out(cells, lo, hi, replicates, scorer):
    """Return the full fit and one refit per measured size, including exclusions.

    The caller validates the complete input grid and disjoint supports first.
    Each fit delegates to the published scorer: query-mean sample SD, log-log
    OLS, ratio >= 3, RNG seed 0, percentile intervals and degenerate redraws.
    Equal retained draw counts use shared indices across sizes; any unequal
    counts make *all* retained sizes independent, as in the published code.
    """
    if not isinstance(replicates, int) or replicates < 1:
        raise ValueError("replicates must be a positive integer")
    cells = sorted((r for r in cells if lo <= r["n"] <= hi), key=lambda r: r["n"])
    ns = [r["n"] for r in cells]
    if len(ns) != len(set(ns)) or len(ns) < 3:
        raise ValueError("Need at least three distinct context sizes")
    for r in cells:
        p = np.asarray(r["probs"], dtype=float)
        if p.ndim != 2 or min(p.shape) < 1 or p.shape[0] < 2 or not np.isfinite(p).all():
            raise ValueError("Invalid probability matrix")
        if np.any((p < 0) | (p > 1)):
            raise ValueError("Probabilities outside [0,1]")
        if np.isnan(r.get("ratio", np.inf)):
            raise ValueError("NaN spread-to-floor ratio")
        if r.get("ratio", np.inf) >= 3 and p.std(axis=0, ddof=1).mean() <= 0:
            raise ValueError("Zero spread cannot be fitted on a log scale")
    if len({np.asarray(r["probs"]).shape[1] for r in cells}) != 1:
        raise ValueError("The query count must agree across context sizes")

    results = []
    for omitted in [None, *ns]:
        retained = [r for r in cells if r["n"] != omitted]
        usable = [r for r in retained if r.get("ratio", np.inf) >= 3]
        fit = scorer.score_window(retained, lo, hi, replicates)
        results.append(dict(
            omitted_n=omitted,
            omitted_was_floor_excluded=next(
                (r.get("ratio", np.inf) < 3 for r in cells if r["n"] == omitted), False
            ),
            included_sizes=[r["n"] for r in usable],
            excluded_sizes=[r["n"] for r in retained if r.get("ratio", np.inf) < 3],
            draw_counts=[len(r["probs"]) for r in usable],
            query_count=np.asarray(cells[0]["probs"]).shape[1],
            **fit,
        ))
    full_point = results[0].get("point")
    for fit in results:
        fit["difference_from_full"] = (
            fit["point"] - full_point if full_point is not None and "point" in fit else None
        )
    return results
