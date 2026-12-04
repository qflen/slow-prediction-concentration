"""Baseline classifier wrappers exposing the ``TabICLWrapper`` contract.

Each baseline wraps a non-TabICL classifier behind the same minimal
surface so the attack and defense modules can run unchanged against
it:

- ``predict_proba(X_sup, y_sup, X_query) -> np.ndarray`` with shape
  ``(n_query, 2)`` ordered as ``[P(y=0), P(y=1)]``.
- ``predict_logits(X_sup, y_sup, X_query, eps=1e-12) -> np.ndarray``
  returning ``log(clip(predict_proba, eps, 1.0))``.
- ``device``: a ``torch.device`` (always ``cpu`` here) so the runner's
  device-printing code does not special-case the type.
- ``classes_``: forwarded from the most recent fit when available.

Each wrapper is stateless from the caller's perspective: every call
to ``predict_proba`` refits the underlying classifier on the provided
support. This matches the threat model where the support changes many
times per query.

Wrapped classifiers:

- ``LogisticRegressionWrapper`` (scikit-learn)
- ``MLPClassifierWrapper`` (scikit-learn, single hidden layer)
- ``RandomForestWrapper`` (scikit-learn)
- ``CatBoostWrapper`` (CatBoost, native categorical handling)
- ``XGBoostWrapper`` (XGBoost, run in a subprocess to dodge the
  libomp clash with torch on macOS Apple Silicon; categoricals
  one-hot encoded by the shared sklearn preprocessor)

GAM / spline is deferred (no listed dependency satisfies it).

Preprocessing policy. Scikit-learn classifiers require numeric input;
the wrappers fit a per-call ``ColumnTransformer`` with one-hot encoding
on categorical columns and standardisation on numeric columns. CatBoost
handles categoricals natively. XGBoost would also accept categoricals
natively in principle, but the wrapper one-hot encodes via the same
sklearn preprocessor so the subprocess payload stays as plain numpy
arrays.
"""

from __future__ import annotations

import os
import pickle
import subprocess
import sys
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def _categorical_columns(X: pd.DataFrame) -> list[str]:
    return list(X.select_dtypes(include=["category", "object"]).columns)


def _make_sklearn_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    cat_cols = _categorical_columns(X)
    num_cols = [c for c in X.columns if c not in cat_cols]
    transformers = []
    if num_cols:
        transformers.append(("num", StandardScaler(), num_cols))
    if cat_cols:
        transformers.append(
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            )
        )
    if not transformers:
        raise ValueError("X has no usable feature columns")
    return ColumnTransformer(transformers, remainder="drop")


def _normalise_binary_proba(proba: np.ndarray, classes_: np.ndarray) -> np.ndarray:
    """Pad / reorder a classifier's ``predict_proba`` to shape ``(n, 2)``.

    Output is ordered as ``[P(y=0), P(y=1)]``. When the fit saw only one
    class (rare; happens when a caller passes a single-class support),
    the missing column stays at zero so the row still sums to 1.0.
    """
    classes_arr = np.asarray(classes_)
    proba = np.asarray(proba, dtype=float)
    if proba.ndim != 2:
        raise ValueError(f"expected a 2d predict_proba output, got shape {proba.shape}")
    if proba.shape[1] == 2 and list(classes_arr) == [0, 1]:
        return proba
    out = np.zeros((proba.shape[0], 2), dtype=float)
    for c_idx, c in enumerate(classes_arr):
        try:
            c_int = int(c)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"binary baseline saw a non-binary class label {c!r}") from exc
        if c_int not in (0, 1):
            raise ValueError(f"binary baseline saw a non-binary class label {c!r}")
        out[:, c_int] = proba[:, c_idx]
    return out


class _BaseSklearnWrapper:
    """Common scaffolding for scikit-learn-style binary classifiers.

    Subclasses override :meth:`_make_classifier` to return a fresh
    instance per call.
    """

    name: str = "sklearn_classifier"

    def __init__(self, **classifier_kwargs: Any) -> None:
        self._build_kwargs = classifier_kwargs
        self._last_classes_: np.ndarray | None = None
        self.device: torch.device = torch.device("cpu")

    def _make_classifier(self) -> BaseEstimator:  # pragma: no cover - abstract
        raise NotImplementedError

    def predict_proba(
        self, X_sup: pd.DataFrame, y_sup: np.ndarray, X_query: pd.DataFrame
    ) -> np.ndarray:
        preprocessor = _make_sklearn_preprocessor(X_sup)
        X_sup_enc = preprocessor.fit_transform(X_sup)
        X_query_enc = preprocessor.transform(X_query)
        clf = self._make_classifier()
        clf.fit(X_sup_enc, np.asarray(y_sup))
        self._last_classes_ = np.asarray(clf.classes_)
        proba = clf.predict_proba(X_query_enc)
        return _normalise_binary_proba(proba, clf.classes_)

    def predict_logits(
        self,
        X_sup: pd.DataFrame,
        y_sup: np.ndarray,
        X_query: pd.DataFrame,
        eps: float = 1e-12,
    ) -> np.ndarray:
        proba = self.predict_proba(X_sup, y_sup, X_query)
        return np.log(np.clip(proba, eps, 1.0))

    @property
    def classes_(self) -> np.ndarray | None:
        return self._last_classes_


class LogisticRegressionWrapper(_BaseSklearnWrapper):
    """Logistic regression baseline."""

    name = "logistic_regression"

    def _make_classifier(self) -> LogisticRegression:
        kwargs: dict[str, Any] = dict(max_iter=1000, solver="liblinear", random_state=0)
        kwargs.update(self._build_kwargs)
        return LogisticRegression(**kwargs)


class MLPClassifierWrapper(_BaseSklearnWrapper):
    """Small MLP baseline; single hidden layer of 64 by default."""

    name = "mlp"

    def _make_classifier(self) -> MLPClassifier:
        kwargs: dict[str, Any] = dict(
            hidden_layer_sizes=(64,),
            max_iter=500,
            random_state=0,
        )
        kwargs.update(self._build_kwargs)
        return MLPClassifier(**kwargs)


class RandomForestWrapper(_BaseSklearnWrapper):
    """Random forest baseline."""

    name = "random_forest"

    def _make_classifier(self) -> RandomForestClassifier:
        kwargs: dict[str, Any] = dict(n_estimators=100, random_state=0)
        kwargs.update(self._build_kwargs)
        return RandomForestClassifier(**kwargs)


class CatBoostWrapper:
    """CatBoost baseline with native categorical handling."""

    name = "catboost"

    def __init__(self, **classifier_kwargs: Any) -> None:
        self._build_kwargs = classifier_kwargs
        self._last_classes_: np.ndarray | None = None
        self.device: torch.device = torch.device("cpu")

    def predict_proba(
        self, X_sup: pd.DataFrame, y_sup: np.ndarray, X_query: pd.DataFrame
    ) -> np.ndarray:
        from catboost import CatBoostClassifier

        cat_cols = _categorical_columns(X_sup)
        cat_idx = [X_sup.columns.get_loc(c) for c in cat_cols]
        # CatBoost requires string categorical columns to be of type str/object;
        # category dtype is also accepted.
        kwargs: dict[str, Any] = dict(
            iterations=100,
            verbose=False,
            random_state=0,
            cat_features=cat_idx,
            allow_writing_files=False,
        )
        kwargs.update(self._build_kwargs)
        clf = CatBoostClassifier(**kwargs)
        clf.fit(X_sup, np.asarray(y_sup))
        self._last_classes_ = np.asarray(clf.classes_)
        proba = np.asarray(clf.predict_proba(X_query))
        return _normalise_binary_proba(proba, clf.classes_)

    def predict_logits(
        self,
        X_sup: pd.DataFrame,
        y_sup: np.ndarray,
        X_query: pd.DataFrame,
        eps: float = 1e-12,
    ) -> np.ndarray:
        proba = self.predict_proba(X_sup, y_sup, X_query)
        return np.log(np.clip(proba, eps, 1.0))

    @property
    def classes_(self) -> np.ndarray | None:
        return self._last_classes_


class XGBoostWrapper:
    """XGBoost baseline, run in a subprocess.

    XGBoost 3.x and torch ship private copies of libomp on macOS Apple
    Silicon; loading both into the same Python process segfaults
    whichever was imported second. Workarounds tried (preloading
    xgboost in ``ticp/__init__.py``, ``KMP_DUPLICATE_LIB_OK=true``,
    ``n_jobs=1``, import re-ordering) did not stop the crash. Resolution:
    spawn ``ticp.models._baseline_runner_xgb`` via
    ``subprocess.run([sys.executable, "-m", ...])`` so xgboost runs in
    a fresh interpreter that never imports torch.

    Per-call overhead from process spawn + pickle round-trip is roughly
    100 ms on this machine, dominated by the python interpreter startup.
    The actual ``XGBClassifier.fit`` cost is unaffected. Acceptable for
    every call site in this codebase (attack inner loops use cheap
    surrogates, not xgboost).

    Categoricals are one-hot encoded by the shared sklearn preprocessor
    so the subprocess payload is plain ``float32`` numpy. The native
    ``enable_categorical=True`` path is not used because some xgboost
    versions segfault on it independently of the libomp issue and
    because keeping the payload as numpy keeps the wire format simple.
    """

    name = "xgboost"

    def __init__(self, **classifier_kwargs: Any) -> None:
        self._build_kwargs = classifier_kwargs
        self._last_classes_: np.ndarray | None = None
        self.device: torch.device = torch.device("cpu")

    def predict_proba(
        self, X_sup: pd.DataFrame, y_sup: np.ndarray, X_query: pd.DataFrame
    ) -> np.ndarray:
        preprocessor = _make_sklearn_preprocessor(X_sup)
        X_sup_enc = np.asarray(preprocessor.fit_transform(X_sup), dtype=np.float32)
        X_query_enc = np.asarray(preprocessor.transform(X_query), dtype=np.float32)
        kwargs: dict[str, Any] = dict(
            n_estimators=100,
            random_state=0,
            tree_method="hist",
            verbosity=0,
        )
        kwargs.update(self._build_kwargs)
        proba, classes_ = _run_xgb_subprocess(X_sup_enc, np.asarray(y_sup), X_query_enc, kwargs)
        self._last_classes_ = classes_
        return _normalise_binary_proba(proba, classes_)

    def predict_logits(
        self,
        X_sup: pd.DataFrame,
        y_sup: np.ndarray,
        X_query: pd.DataFrame,
        eps: float = 1e-12,
    ) -> np.ndarray:
        proba = self.predict_proba(X_sup, y_sup, X_query)
        return np.log(np.clip(proba, eps, 1.0))

    @property
    def classes_(self) -> np.ndarray | None:
        return self._last_classes_


_XGB_SUBPROCESS_TIMEOUT_S = 300.0
"""Default deadlock guard on the xgboost child process. Generous; the
fits in this codebase are sub-second on Adult-shaped data."""


def _run_xgb_subprocess(
    X_sup: np.ndarray,
    y_sup: np.ndarray,
    X_query: np.ndarray,
    kwargs: dict[str, Any],
    *,
    timeout: float = _XGB_SUBPROCESS_TIMEOUT_S,
) -> tuple[np.ndarray, np.ndarray]:
    """Spawn ``ticp.models._baseline_runner_xgb`` and return its output.

    The runner reads ``(X_sup, y_sup, X_query, kwargs)`` from stdin and
    writes ``(proba, classes_)`` to stdout, both pickled. A non-zero
    exit, empty stdout, unparseable stdout, or a timeout becomes a
    :class:`RuntimeError` so failures surface synchronously.
    """
    payload = pickle.dumps(
        (X_sup, y_sup, X_query, kwargs),
        protocol=pickle.HIGHEST_PROTOCOL,
    )
    env = os.environ.copy()
    # Block user site-packages so a stray torch install on the user's
    # PYTHONPATH cannot poison the child interpreter.
    env["PYTHONNOUSERSITE"] = "1"
    try:
        proc = subprocess.run(
            [sys.executable, "-m", "ticp.models._baseline_runner_xgb"],
            input=payload,
            capture_output=True,
            env=env,
            check=False,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"XGBoost subprocess timed out after {timeout:.1f}s") from exc
    if proc.returncode != 0:
        stderr_text = proc.stderr.decode("utf-8", errors="replace")
        # SIGKILL / SIGSEGV often produce empty stderr; surface the
        # signal anyway so the caller is not left guessing.
        signal_hint = " (no stderr; likely signal kill)" if not stderr_text.strip() else ""
        raise RuntimeError(
            "XGBoost subprocess failed with returncode "
            f"{proc.returncode}{signal_hint}: {stderr_text}"
        )
    if not proc.stdout:
        raise RuntimeError(
            "XGBoost subprocess returned no stdout; "
            f"stderr={proc.stderr.decode('utf-8', errors='replace')}"
        )
    try:
        proba, classes_ = pickle.loads(proc.stdout)
    except (pickle.UnpicklingError, EOFError, ValueError) as exc:
        raise RuntimeError(
            "XGBoost subprocess produced unparseable stdout: "
            f"{exc!r}; stderr={proc.stderr.decode('utf-8', errors='replace')}"
        ) from exc
    return np.asarray(proba), np.asarray(classes_)


BASELINE_WRAPPERS: dict[str, type] = {
    "logistic_regression": LogisticRegressionWrapper,
    "mlp": MLPClassifierWrapper,
    "random_forest": RandomForestWrapper,
    "catboost": CatBoostWrapper,
    "xgboost": XGBoostWrapper,
}


__all__ = [
    "BASELINE_WRAPPERS",
    "CatBoostWrapper",
    "LogisticRegressionWrapper",
    "MLPClassifierWrapper",
    "RandomForestWrapper",
    "XGBoostWrapper",
]
