"""Subprocess runner that fits XGBoost in isolation from torch's libomp.

XGBoost 3.x and torch ship private copies of libomp on macOS Apple
Silicon; loading both into the same Python process segfaults whichever
was imported second. ``XGBoostWrapper.predict_proba`` therefore spawns
this module via ``python -m`` so xgboost runs in a fresh interpreter
that never imports torch.

Wire format (pickle, protocol 5):

- stdin: ``(X_sup_enc, y_sup, X_query_enc, classifier_kwargs)`` where
  the two feature arrays are dense ``float32`` and ``y_sup`` is any
  array-like of binary labels.
- stdout: ``(proba, classes_)`` where ``proba`` has shape
  ``(n_query, n_classes)`` and ``classes_`` is the fit's class array.

A non-zero return code or any traceback on stderr surfaces in the
parent as ``RuntimeError`` from ``XGBoostWrapper.predict_proba``.
"""

from __future__ import annotations

import pickle
import sys

import numpy as np


def main() -> None:
    payload = pickle.load(sys.stdin.buffer)
    X_sup, y_sup, X_query, kwargs = payload

    # Lazy import keeps the parent process torch-clean.
    from xgboost import XGBClassifier

    clf = XGBClassifier(**kwargs)
    clf.fit(X_sup, np.asarray(y_sup))
    proba = np.asarray(clf.predict_proba(X_query))
    classes_ = np.asarray(clf.classes_)
    pickle.dump(
        (proba, classes_),
        sys.stdout.buffer,
        protocol=pickle.HIGHEST_PROTOCOL,
    )


if __name__ == "__main__":
    main()
