"""OpenML-backed loaders for binary classification datasets.

The package ships dedicated loaders for ten datasets and a generic
:func:`load_openml_binary` helper for one-off use:

| Loader                      | OpenML id | Notes                                  |
|-----------------------------|-----------|----------------------------------------|
| ``load_adult``              | 1590      |                                        |
| ``load_bank_marketing``     | 1461      |                                        |
| ``load_credit_g``           | 31        |                                        |
| ``load_phishing``           | 4534      |                                        |
| ``load_breast_cancer``      | 1510      |                                        |
| ``load_heart_disease``      | 53        |                                        |
| ``load_telco_churn``        | 42178     |                                        |
| ``load_diabetes``           | 37        |                                        |
| ``load_covertype_binary``   | 1596      | binarized to spruce/fir vs lodgepole   |
| ``load_higgs_binary``       | 23512     | subsampled to first 50000 rows         |
| ``load_higgs_full``         | 23512     | higgs_binary + cached full-UCI pool    |

A :data:`LOADERS` dict maps each short name to its loader callable so
runners and the sweep driver can resolve datasets by string id.
``higgs_full`` (the C9 disjoint-support pool, :mod:`ticp.data.higgs_full`)
needs a locally built cache and is therefore left out of the sweep
driver's default dataset list.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import openml
import pandas as pd
from sklearn.model_selection import train_test_split

ADULT_OPENML_ID = 1590
BANK_MARKETING_OPENML_ID = 1461
CREDIT_G_OPENML_ID = 31
PHISHING_OPENML_ID = 4534
BREAST_CANCER_OPENML_ID = 1510
HEART_DISEASE_OPENML_ID = 53
TELCO_CHURN_OPENML_ID = 42178
DIABETES_OPENML_ID = 37
COVERTYPE_OPENML_ID = 1596
HIGGS_OPENML_ID = 23512

# Higgs is 11M rows; large fits dominate sweep time. Subsample to the
# first 50000 rows after drop_na for a manageable benchmark slice.
HIGGS_DEFAULT_MAX_ROWS = 50_000

# Covertype has 7 classes; the "binarized covertype" framing in the
# tabular foundation-model literature picks the two largest classes
# (spruce/fir = 1 vs lodgepole pine = 2) to form a binary task. The
# loader applies this filter before encoding.
COVERTYPE_BINARY_CLASSES: tuple[Any, Any] = ("1", "2")


@dataclass(frozen=True)
class DatasetSplit:
    """A train/test split of a tabular binary-classification dataset.

    Attributes
    ----------
    name:
        Human-readable dataset name.
    openml_id:
        Source OpenML dataset id.
    X_train, X_test:
        Feature frames. Categorical columns keep pandas ``category`` dtype.
    y_train, y_test:
        Targets encoded as ``int64`` in :math:`\\{0, 1\\}`.
    categorical:
        Column names that are categorical (subset of ``X_train.columns``).
    feature_ranges:
        ``(min, max)`` per numerical column, computed on ``X_train`` only
        so test-time hold-outs do not leak into attack feasibility checks.
    classes_:
        Tuple of the original label strings for class 0 and class 1, in the
        order the encoder used (lexicographically sorted as strings).
    """

    name: str
    openml_id: int
    X_train: pd.DataFrame
    y_train: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    categorical: list[str]
    feature_ranges: dict[str, tuple[float, float]]
    classes_: tuple[str, str]

    def __repr__(self) -> str:
        return (
            f"DatasetSplit(name={self.name!r}, openml_id={self.openml_id}, "
            f"n_train={len(self.X_train)}, n_test={len(self.X_test)}, "
            f"n_features={self.X_train.shape[1]}, "
            f"n_categorical={len(self.categorical)}, "
            f"classes_={self.classes_})"
        )


def _encode_binary(y_raw: pd.Series) -> tuple[pd.Series, tuple[str, str]]:
    """Encode a binary target to int64 ``{0, 1}`` via lexicographic sort.

    Returns the encoded series and the ``(class_0_label, class_1_label)``
    tuple of original label strings.
    """
    s = pd.Series(y_raw).astype("string").reset_index(drop=True)
    if s.isna().any():
        raise ValueError("Target has missing values; call with drop_na=True or pre-filter.")
    labels = sorted(s.unique().tolist())
    if len(labels) != 2:
        raise ValueError(f"Expected binary target; got {len(labels)} classes: {labels}")
    cls0, cls1 = labels
    encoded = s.map({cls0: 0, cls1: 1}).astype("int64")
    return encoded, (cls0, cls1)


def _augment_categoricals(X: pd.DataFrame, categorical: Iterable[str]) -> list[str]:
    """Return the union of OpenML's categorical bitmask and dtype-inferred string columns.

    OpenML's ``categorical_indicator`` is not always complete; e.g.
    Telco churn (id 42178) marks columns like ``gender`` (Male/Female)
    as numeric (every column shows up bitmask=False). Augment with any
    column whose pandas dtype is string-like or category so the rest
    of the pipeline does not try to coerce strings to floats.
    """
    from pandas.api.types import is_string_dtype

    cat_set = set(categorical)
    for col in X.columns:
        if col in cat_set:
            continue
        dtype = X[col].dtype
        if isinstance(dtype, pd.CategoricalDtype) or is_string_dtype(dtype) or dtype == "object":
            cat_set.add(col)
    # Preserve column order.
    return [c for c in X.columns if c in cat_set]


def _feature_ranges(X: pd.DataFrame, categorical: Iterable[str]) -> dict[str, tuple[float, float]]:
    cat_set = set(categorical)
    out: dict[str, tuple[float, float]] = {}
    for col in X.columns:
        if col in cat_set:
            continue
        vals = pd.to_numeric(X[col], errors="raise").astype(float)
        out[col] = (float(vals.min()), float(vals.max()))
    return out


def load_openml_binary(
    openml_id: int,
    *,
    test_size: float = 0.2,
    random_state: int = 0,
    drop_na: bool = True,
    target: str | None = None,
    name: str | None = None,
    class_filter: tuple[Any, Any] | None = None,
    max_rows: int | None = None,
) -> DatasetSplit:
    """Load a binary-classification dataset from OpenML and split it.

    Parameters
    ----------
    openml_id:
        OpenML dataset id.
    test_size, random_state:
        Forwarded to :func:`sklearn.model_selection.train_test_split`.
    drop_na:
        If True, rows with any missing value are dropped before encoding.
    target:
        Column to use as the target. Defaults to the dataset's
        ``default_target_attribute``.
    name:
        Friendly name to record on the returned :class:`DatasetSplit`.
        Defaults to the OpenML dataset name.
    class_filter:
        For multi-class OpenML datasets, the two original-string label
        values that select the binary subset to keep. Rows whose target
        is not in ``class_filter`` are dropped before encoding. The two
        labels become classes 0 and 1 in lexicographic order.
    max_rows:
        Cap on the number of rows kept after ``drop_na`` and
        ``class_filter``. Useful for huge datasets like Higgs. Rows are
        kept in their original order; pair with ``random_state``-based
        downsampling at the runner level if a uniform sample is needed.
    """
    ds = openml.datasets.get_dataset(
        openml_id,
        download_data=True,
        download_qualities=False,
        download_features_meta_data=False,
    )
    target_col = target or ds.default_target_attribute
    X, y, categorical_indicator, attribute_names = ds.get_data(
        dataset_format="dataframe", target=target_col
    )
    X = X.reset_index(drop=True)
    y = pd.Series(y).reset_index(drop=True)

    if drop_na:
        keep = ~X.isna().any(axis=1) & ~y.isna()
        X = X.loc[keep].reset_index(drop=True)
        y = y.loc[keep].reset_index(drop=True)

    if class_filter is not None:
        y_str = y.astype("string")
        wanted = {str(c) for c in class_filter}
        mask = y_str.isin(wanted)
        X = X.loc[mask].reset_index(drop=True)
        y = y.loc[mask].reset_index(drop=True)

    if max_rows is not None and len(X) > max_rows:
        X = X.iloc[:max_rows].reset_index(drop=True)
        y = y.iloc[:max_rows].reset_index(drop=True)

    y_enc, classes_ = _encode_binary(y)
    bitmask_cat = [
        col for col, is_cat in zip(attribute_names, categorical_indicator, strict=True) if is_cat
    ]
    cat_cols = _augment_categoricals(X, bitmask_cat)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_enc,
        test_size=test_size,
        random_state=random_state,
        stratify=y_enc,
    )

    X_train = X_train.reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True).astype("int64")
    y_test = y_test.reset_index(drop=True).astype("int64")

    feature_ranges = _feature_ranges(X_train, cat_cols)

    return DatasetSplit(
        name=name or ds.name,
        openml_id=openml_id,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        categorical=cat_cols,
        feature_ranges=feature_ranges,
        classes_=classes_,
    )


def load_adult(**kwargs: Any) -> DatasetSplit:
    """Load the Adult census income dataset (OpenML 1590, binary target)."""
    return load_openml_binary(ADULT_OPENML_ID, name="adult", **kwargs)


def load_bank_marketing(**kwargs: Any) -> DatasetSplit:
    """Load the Bank Marketing dataset (OpenML 1461, binary target)."""
    return load_openml_binary(BANK_MARKETING_OPENML_ID, name="bank_marketing", **kwargs)


def load_credit_g(**kwargs: Any) -> DatasetSplit:
    """Load the German Credit (credit-g) dataset (OpenML 31, binary target)."""
    return load_openml_binary(CREDIT_G_OPENML_ID, name="credit_g", **kwargs)


def load_phishing(**kwargs: Any) -> DatasetSplit:
    """Load the Phishing Websites dataset (OpenML 4534, binary target)."""
    return load_openml_binary(PHISHING_OPENML_ID, name="phishing", **kwargs)


def load_breast_cancer(**kwargs: Any) -> DatasetSplit:
    """Load the Wisconsin Diagnostic Breast Cancer dataset (OpenML 1510)."""
    return load_openml_binary(BREAST_CANCER_OPENML_ID, name="breast_cancer", **kwargs)


def load_heart_disease(**kwargs: Any) -> DatasetSplit:
    """Load the Statlog Heart dataset (OpenML 53, binary target).

    Targets are encoded as ``"1"`` (absent) / ``"2"`` (present) on
    OpenML; the loader's lexicographic encoder maps them to 0 and 1
    respectively.
    """
    return load_openml_binary(HEART_DISEASE_OPENML_ID, name="heart_disease", **kwargs)


def load_telco_churn(**kwargs: Any) -> DatasetSplit:
    """Load the Telco Customer Churn dataset (OpenML 42178, binary target)."""
    return load_openml_binary(TELCO_CHURN_OPENML_ID, name="telco_churn", **kwargs)


def load_diabetes(**kwargs: Any) -> DatasetSplit:
    """Load the Pima Indians Diabetes dataset (OpenML 37, binary target)."""
    return load_openml_binary(DIABETES_OPENML_ID, name="diabetes", **kwargs)


def load_covertype_binary(**kwargs: Any) -> DatasetSplit:
    """Load Forest Covertype (OpenML 1596) binarized to spruce/fir vs lodgepole.

    Covertype's seven classes are reduced to the two largest cover
    types (1 = spruce/fir, 2 = lodgepole pine), matching the
    "binarized covertype" framing in the tabular foundation-model
    literature. Pass ``class_filter=...`` to override the binarization.
    """
    kwargs.setdefault("class_filter", COVERTYPE_BINARY_CLASSES)
    return load_openml_binary(COVERTYPE_OPENML_ID, name="covertype_binary", **kwargs)


def load_higgs_binary(**kwargs: Any) -> DatasetSplit:
    """Load the Higgs dataset (OpenML 23512), capped at the first 50000 rows.

    The full Higgs dataset is 11M rows; sweeps would be MPS-bound for
    weeks. The loader caps at :data:`HIGGS_DEFAULT_MAX_ROWS` rows by
    default. Override via ``max_rows=`` for production runs.

    WARNING: rows are kept in OpenML's original order (the
    ``load_openml_binary`` ``max_rows`` cap uses ``iloc[:max_rows]``,
    not a uniform random sample). For Higgs this is fine because the
    OpenML row order is already a Monte Carlo simulation order, but
    callers who care about uniform sampling should pre-shuffle.
    """
    kwargs.setdefault("max_rows", HIGGS_DEFAULT_MAX_ROWS)
    return load_openml_binary(HIGGS_OPENML_ID, name="higgs_binary", **kwargs)


def load_higgs_full(**kwargs: Any) -> DatasetSplit:
    """Load the C9 full-UCI Higgs pool (see :mod:`ticp.data.higgs_full`).

    The :func:`load_higgs_binary` split with the cached extra UCI HIGGS rows
    appended to the train side; the test side is the base split's own. Serves
    the disjoint-support registration
    ``preregister_c9_disjoint_higgs_2026-08-22.md`` and needs the cache built
    by ``python -m ticp.data.higgs_full --build``. Imported lazily because
    :mod:`ticp.data.higgs_full` builds on this module.
    """
    from ticp.data.higgs_full import load_higgs_full as _load_higgs_full

    return _load_higgs_full(**kwargs)


LOADERS: dict[str, Callable[..., DatasetSplit]] = {
    "adult": load_adult,
    "bank_marketing": load_bank_marketing,
    "credit_g": load_credit_g,
    "phishing": load_phishing,
    "breast_cancer": load_breast_cancer,
    "heart_disease": load_heart_disease,
    "telco_churn": load_telco_churn,
    "diabetes": load_diabetes,
    "covertype_binary": load_covertype_binary,
    "higgs_binary": load_higgs_binary,
    "higgs_full": load_higgs_full,
}

# Register all loader names as the canonical "dataset name" string used
# by runners and the sweep driver.
DATASET_NAMES: tuple[str, ...] = tuple(LOADERS)


__all__ = [
    "DatasetSplit",
    "LOADERS",
    "DATASET_NAMES",
    "load_openml_binary",
    "load_adult",
    "load_bank_marketing",
    "load_credit_g",
    "load_phishing",
    "load_breast_cancer",
    "load_heart_disease",
    "load_telco_churn",
    "load_diabetes",
    "load_covertype_binary",
    "load_higgs_binary",
    "load_higgs_full",
    "ADULT_OPENML_ID",
    "BANK_MARKETING_OPENML_ID",
    "CREDIT_G_OPENML_ID",
    "PHISHING_OPENML_ID",
    "BREAST_CANCER_OPENML_ID",
    "HEART_DISEASE_OPENML_ID",
    "TELCO_CHURN_OPENML_ID",
    "DIABETES_OPENML_ID",
    "COVERTYPE_OPENML_ID",
    "HIGGS_OPENML_ID",
    "HIGGS_DEFAULT_MAX_ROWS",
    "COVERTYPE_BINARY_CLASSES",
]
