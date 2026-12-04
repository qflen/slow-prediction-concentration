"""TabICL inference wrapper with CUDA, MPS, then CPU device selection."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import torch
from tabicl import TabICLClassifier


def get_default_device() -> torch.device:
    """Return the preferred torch device on this machine.

    Priority: ``cuda``, then ``mps``, then ``cpu``.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


ArrayLike = np.ndarray | pd.DataFrame
LabelLike = np.ndarray | pd.Series | Sequence


class TabICLWrapper:
    """Thin wrapper around :class:`tabicl.TabICLClassifier`.

    The wrapper exposes a stateless ``(X_sup, y_sup, X_query) -> array`` surface:
    each call refits the underlying classifier on the provided support set
    and predicts the queries. The underlying classifier instance
    is reused across calls so the checkpoint stays resident in memory; the
    wrapper is therefore not thread-safe.

    Parameters
    ----------
    device:
        Torch device for the underlying model. Accepts a :class:`torch.device`
        or a string (``"cpu"``, ``"cuda"``, ``"mps"``). ``None`` selects via
        :func:`get_default_device`.
    n_estimators:
        Number of ensemble members in TabICL. Default 8 (upstream default).
    random_state:
        Reproducibility seed forwarded to the classifier.
    checkpoint_version:
        Checkpoint version string forwarded to :class:`TabICLClassifier`.
        ``None`` means use the upstream default (v2 at the time of writing).
    verbose:
        Forwarded to the underlying classifier.
    **classifier_kwargs:
        Extra keyword arguments forwarded to :class:`TabICLClassifier`.
    """

    def __init__(
        self,
        device: torch.device | str | None = None,
        n_estimators: int = 8,
        random_state: int = 42,
        checkpoint_version: str | None = None,
        verbose: bool = False,
        **classifier_kwargs: Any,
    ) -> None:
        if device is None:
            device = get_default_device()
        self.device: torch.device = (
            device if isinstance(device, torch.device) else torch.device(device)
        )
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.checkpoint_version = checkpoint_version
        self.verbose = verbose
        self._extra_kwargs = classifier_kwargs
        self._clf: TabICLClassifier = self._build_classifier()

    def _build_classifier(self) -> TabICLClassifier:
        kwargs: dict[str, Any] = dict(
            n_estimators=self.n_estimators,
            device=self.device.type,
            random_state=self.random_state,
            verbose=self.verbose,
        )
        if self.checkpoint_version is not None:
            kwargs["checkpoint_version"] = self.checkpoint_version
        kwargs.update(self._extra_kwargs)
        return TabICLClassifier(**kwargs)

    def predict_proba(
        self,
        X_sup: ArrayLike,
        y_sup: LabelLike,
        X_query: ArrayLike,
    ) -> np.ndarray:
        """Return class probabilities of ``X_query`` given ``(X_sup, y_sup)``.

        Shape ``(n_query, n_classes)``; rows sum to 1.
        """
        self._clf.fit(X_sup, y_sup)
        return self._clf.predict_proba(X_query)

    def predict_logits(
        self,
        X_sup: ArrayLike,
        y_sup: LabelLike,
        X_query: ArrayLike,
        eps: float = 1e-12,
    ) -> np.ndarray:
        """Return per-class log-probabilities (a logit-equivalent).

        Returns ``log(clip(p, eps, 1.0))``. For binary classification, the
        signed log-odds margin is
        ``logits[:, 1] - logits[:, 0]``. TabICL does not expose raw
        pre-softmax logits through its public sklearn-style API; the
        rationale and consequences for attack-direction calculations are
        recorded in ``notes/thinking.md``.
        """
        proba = self.predict_proba(X_sup, y_sup, X_query)
        return np.log(np.clip(proba, eps, 1.0))

    @property
    def classes_(self) -> np.ndarray | None:
        """Class labels seen at the most recent ``predict_proba`` call."""
        return getattr(self._clf, "classes_", None)
