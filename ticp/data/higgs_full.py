"""Full-UCI HIGGS support pool for the disjoint-support arm.

Registration served: ``preregister_c9_disjoint_higgs_2026-08-22.md``.
The arm redraws supports WITHOUT overlap across reps
(``--disjoint`` in ``scripts/exp/variance_vs_n.py`` and
``scripts/exp/k10b_tabpfn.py``), which at the larger n needs a pool far bigger
than the 40,000 training rows of :func:`ticp.data.loaders.load_higgs_binary`.
This module supplies that pool from the full UCI HIGGS file (11,000,000 rows)
while keeping the held-out queries exactly what they were:

* ``load_higgs_full()`` returns the base split of ``load_higgs_binary()``
  (OpenML 23512, first 50,000 rows, the frozen 40,000 / 10,000 split) with the
  cached extra UCI rows appended to the TRAIN side only. ``X_test`` and
  ``y_test`` are the base split's own objects, so the first ``--n-query`` test
  rows the runners use as queries are unchanged.
* Every row of the OpenML upload (all 98,049 rows after the loader's
  ``drop_na``, not only the 50,000 the loader keeps) is excluded from the extra
  pool by matching the 28 feature values cast to float32, so no held-out query
  can appear in the pool. OpenML prints the UCI float32 values to 15 significant
  digits (parsed as float64); casting back to float32 recovers the UCI value
  exactly, and the UCI text values are exact float32 decimal expansions, so the
  float32 byte key is exact on both sides.
* The cache (``pool_extra.parquet`` + ``cache_manifest.json`` +
  ``higgs.zip.sha256``) is built once, by streaming ``HIGGS.csv.gz`` out of the
  UCI zip in chunks; the 11M-row file is never held in memory.

Disjoint draws over this pool are a NEW draw (a larger pool changes the index
space), not a reproduction of the earlier overlapping draws.

Command line::

    python -m ticp.data.higgs_full --build --zip data/higgs_full/higgs.zip --out data/higgs_full
    python -m ticp.data.higgs_full --verify

The cache directory defaults to ``<repo root>/data/higgs_full`` and can be
overridden with the ``TICP_HIGGS_FULL_DIR`` environment variable.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import platform
import sys
import time
import zipfile
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ticp.data.loaders import (
    HIGGS_OPENML_ID,
    DatasetSplit,
    _feature_ranges,
    load_higgs_binary,
)

REGISTRATION = "preregister_c9_disjoint_higgs_2026-08-22.md"
UCI_URL = "https://archive.ics.uci.edu/static/public/280/higgs.zip"

HIGGS_FULL_ENV = "TICP_HIGGS_FULL_DIR"
REPO_ROOT = Path(__file__).resolve().parents[2]
HIGGS_FULL_DIR = REPO_ROOT / "data" / "higgs_full"
"""Default cache directory; :func:`higgs_full_dir` applies the env override."""

ZIP_NAME = "higgs.zip"
ZIP_SHA256_NAME = "higgs.zip.sha256"
CSV_MEMBER = "HIGGS.csv.gz"
POOL_NAME = "pool_extra.parquet"
MANIFEST_NAME = "cache_manifest.json"

DEFAULT_MIN_ROWS = 3_000_000
DEFAULT_CHUNKSIZE = 500_000

TARGET_COL = "class"
"""OpenML target column of dataset 23512 (categories ``'0' < '1'``)."""
LABEL_COL = "label"
"""Label column of ``pool_extra.parquet`` (int64 in {0, 1}; UCI 1.0 -> 1)."""

HIGGS_FEATURES: tuple[str, ...] = (
    "lepton_pT",
    "lepton_eta",
    "lepton_phi",
    "missing_energy_magnitude",
    "missing_energy_phi",
    "jet1pt",
    "jet1eta",
    "jet1phi",
    "jet1b-tag",
    "jet2pt",
    "jet2eta",
    "jet2phi",
    "jet2b-tag",
    "jet3pt",
    "jet3eta",
    "jet3phi",
    "jet3b-tag",
    "jet4pt",
    "jet4eta",
    "jet4phi",
    "jet4b-tag",
    "m_jj",
    "m_jjj",
    "m_lv",
    "m_jlv",
    "m_bb",
    "m_wbb",
    "m_wwbb",
)
"""The 28 HIGGS features, OpenML column names, in UCI column order (UCI
columns 1..28; UCI column 0 is the label)."""

UCI_COLUMNS: tuple[str, ...] = (LABEL_COL, *HIGGS_FEATURES)
"""Column layout of the UCI csv (label first)."""
POOL_COLUMNS: tuple[str, ...] = (*HIGGS_FEATURES, LABEL_COL)
"""Column layout of ``pool_extra.parquet`` (features in OpenML order, then label)."""


# ---------------------------------------------------------------------------
# paths


def higgs_full_dir() -> Path:
    """Cache directory: ``$TICP_HIGGS_FULL_DIR`` if set, else :data:`HIGGS_FULL_DIR`."""
    override = os.environ.get(HIGGS_FULL_ENV)
    return Path(override).expanduser() if override else HIGGS_FULL_DIR


def cache_paths(directory: str | Path | None = None) -> dict[str, Path]:
    """The cache file locations under ``directory`` (default :func:`higgs_full_dir`)."""
    d = Path(directory) if directory is not None else higgs_full_dir()
    return {
        "dir": d,
        "zip": d / ZIP_NAME,
        "zip_sha256": d / ZIP_SHA256_NAME,
        "pool": d / POOL_NAME,
        "manifest": d / MANIFEST_NAME,
    }


def require_cache(directory: str | Path | None = None) -> Path:
    """Return the cache directory, raising a clear error if the pool is missing."""
    paths = cache_paths(directory)
    if not paths["pool"].is_file():
        raise FileNotFoundError(
            f"higgs_full cache not found: {paths['pool']} does not exist. Build it with "
            f"`python -m ticp.data.higgs_full --build --zip {paths['zip']} --out {paths['dir']}` "
            f"after downloading the UCI HIGGS zip ({UCI_URL}) to {paths['zip']}, or point "
            f"{HIGGS_FULL_ENV} at a directory that holds {POOL_NAME}."
        )
    return paths["dir"]


def openml_parquet_path() -> Path:
    """The cached OpenML parquet the ``openml`` package loads dataset 23512 from."""
    import openml

    cache = Path(openml.config.get_cache_directory())
    return cache / "datasets" / str(HIGGS_OPENML_ID) / f"dataset_{HIGGS_OPENML_ID}.pq"


# ---------------------------------------------------------------------------
# row keys


def row_keys(X: Any) -> list[bytes]:
    """Float32 row keys: the raw bytes of each row's feature vector cast to float32.

    ``X`` is a 2-D array-like (DataFrame or ndarray) of the 28 features in
    :data:`HIGGS_FEATURES` order. float64 inputs are rounded to the nearest
    float32, so the OpenML 15-digit decimals and the UCI exact float32 text
    values produce identical keys, and any float64 perturbation below float32
    resolution maps to the same key.
    """
    arr = np.asarray(X)
    if arr.ndim != 2:
        raise ValueError(f"row_keys expects a 2-D array, got shape {arr.shape}")
    arr = np.ascontiguousarray(arr.astype(np.float32, copy=False))
    width = arr.shape[1] * arr.dtype.itemsize
    return arr.view(np.dtype((np.void, width))).ravel().tolist()


def load_openml_frame() -> pd.DataFrame:
    """All OpenML 23512 rows after the loader's ``drop_na`` (98,049 rows).

    Reads the cached parquet directly (the same file the ``openml`` package
    derives its pickle cache from, so the values are exactly the loader's) and
    applies the loader's ``drop_na`` rule: drop rows with any NA feature or NA
    target. Columns: ``class`` then :data:`HIGGS_FEATURES`.
    """
    path = openml_parquet_path()
    if not path.is_file():
        import openml

        ds = openml.datasets.get_dataset(
            HIGGS_OPENML_ID,
            download_data=True,
            download_qualities=False,
            download_features_meta_data=False,
        )
        pf = getattr(ds, "parquet_file", None)
        if not pf or not Path(pf).is_file():
            raise FileNotFoundError(
                f"OpenML parquet for dataset {HIGGS_OPENML_ID} not found at {path} and the "
                "openml package did not provide one; load the dataset once through "
                "ticp.data.loaders.load_higgs_binary() first."
            )
        path = Path(pf)
    df = pd.read_parquet(path)
    missing = [c for c in (TARGET_COL, *HIGGS_FEATURES) if c not in df.columns]
    if missing:
        raise ValueError(f"OpenML parquet {path} lacks expected columns {missing}")
    X = df[list(HIGGS_FEATURES)]
    y = df[TARGET_COL]
    keep = ~X.isna().any(axis=1) & ~y.isna()
    return df.loc[keep, [TARGET_COL, *HIGGS_FEATURES]].reset_index(drop=True)


def openml_keys(frame: pd.DataFrame | None = None) -> set[bytes]:
    """The float32 row-key set of every OpenML row (after ``drop_na``)."""
    if frame is None:
        frame = load_openml_frame()
    return set(row_keys(frame[list(HIGGS_FEATURES)]))


# ---------------------------------------------------------------------------
# cache build


def sha256_file(path: str | Path, block: int = 1 << 24) -> str:
    """Hex sha256 of a file, streamed in ``block``-byte reads."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_member(zf: zipfile.ZipFile) -> str:
    names = zf.namelist()
    if CSV_MEMBER in names:
        return CSV_MEMBER
    for suffix in (CSV_MEMBER.lower(), ".csv.gz", ".csv"):
        for name in names:
            if name.lower().endswith(suffix):
                return name
    raise ValueError(f"no HIGGS csv member found in the zip; members: {names[:10]}")


def _log_stderr(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def build_cache(
    zip_path: str | Path,
    out_dir: str | Path,
    min_rows: int = DEFAULT_MIN_ROWS,
    chunksize: int = DEFAULT_CHUNKSIZE,
    *,
    expected_sha256: str | None = None,
    openml_key_set: Iterable[bytes] | None = None,
    allow_short: bool = False,
    log: Callable[[str], None] = _log_stderr,
) -> dict[str, Any]:
    """Build ``pool_extra.parquet`` and ``cache_manifest.json`` from the UCI zip.

    Steps (memory stays at roughly one chunk; the 11M-row file is never held):

    1. sha256 the zip; compare against ``expected_sha256`` or an existing
       ``higgs.zip.sha256`` sidecar if either is present (the sidecar pins the
       zip identity for the registration; delete it or pass the new digest to
       accept a different download); write the sidecar.
    2. Build the float32 row-key set of ALL OpenML 23512 rows after ``drop_na``
       (98,049 rows; every OpenML row is excluded so no test query can appear
       in the pool). ``openml_key_set`` overrides this for tests.
    3. Stream ``HIGGS.csv.gz`` out of the zip (zipfile + gzip + pandas chunks,
       float64, no header; column 0 is the label, 1..28 the features in
       OpenML order). Per chunk, drop rows whose key is in the OpenML set,
       count them and the distinct OpenML keys hit, and append the rest, in
       file order, to the parquet. Whole chunks are processed; the scan stops
       after the chunk that brings the kept count to at least ``min_rows``.
    4. Write the manifest (zip sha256, rows scanned / excluded / kept,
       distinct OpenML keys matched, chunksize, build time, library versions,
       parquet sha256).

    The parquet stores the 28 features as float64 holding the exact UCI
    float32 values (parsed text widened through float32, so the stored value
    is independent of the CSV parser's last-ulp behaviour) plus ``label``
    int64 in {0, 1} with UCI 1.0 -> 1.
    """
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as e:  # pragma: no cover - pyarrow ships with the env
        raise ImportError("building the higgs_full cache needs pyarrow") from e

    zip_path = Path(zip_path)
    out_dir = Path(out_dir)
    if not zip_path.is_file():
        raise FileNotFoundError(f"UCI HIGGS zip not found at {zip_path} (source: {UCI_URL})")
    if min_rows <= 0 or chunksize <= 0:
        raise ValueError("min_rows and chunksize must be positive")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = cache_paths(out_dir)
    t_start = time.time()

    log(f"[higgs_full] sha256 {zip_path} ({zip_path.stat().st_size} bytes) ...")
    zip_sha = sha256_file(zip_path)
    if expected_sha256 is None and paths["zip_sha256"].is_file():
        expected_sha256 = paths["zip_sha256"].read_text().split()[0]
    if expected_sha256 is not None and zip_sha != expected_sha256.strip().lower():
        raise ValueError(
            f"sha256 mismatch for {zip_path}: computed {zip_sha}, expected {expected_sha256}"
        )
    paths["zip_sha256"].write_text(f"{zip_sha}  {zip_path.name}\n")
    log(f"[higgs_full] zip sha256 {zip_sha}")

    openml_rows: int | None
    if openml_key_set is None:
        frame = load_openml_frame()
        openml_rows = int(len(frame))
        key_set = openml_keys(frame)
        del frame
    else:
        openml_rows = None
        key_set = set(openml_key_set)
    log(f"[higgs_full] {len(key_set)} distinct OpenML keys over {openml_rows} rows")

    pool_path = paths["pool"]
    tmp_path = pool_path.with_name(pool_path.name + ".tmp")
    rows_scanned = rows_kept = rows_excluded = chunks = 0
    n_pos = 0
    matched: set[bytes] = set()
    writer = None
    member = None
    try:
        with zipfile.ZipFile(zip_path) as zf:
            member = _find_member(zf)
            with zf.open(member) as raw:
                stream: Any = (
                    gzip.GzipFile(fileobj=raw, mode="rb") if member.lower().endswith(".gz") else raw
                )
                with stream:
                    reader = pd.read_csv(
                        stream,
                        header=None,
                        names=list(UCI_COLUMNS),
                        dtype=np.float64,
                        chunksize=chunksize,
                        compression=None,
                        engine="c",
                    )
                    with reader:
                        for chunk in reader:
                            chunks += 1
                            if chunk.shape[1] != len(UCI_COLUMNS):
                                raise ValueError(
                                    f"expected {len(UCI_COLUMNS)} columns, got {chunk.shape[1]}"
                                )
                            arr = chunk.to_numpy(dtype=np.float64)
                            lab = arr[:, 0]
                            if not np.all((lab == 0.0) | (lab == 1.0)):
                                raise ValueError("UCI label column has values outside {0.0, 1.0}")
                            f32 = np.ascontiguousarray(arr[:, 1:], dtype=np.float32)
                            if not np.isfinite(f32).all():
                                raise ValueError("non-finite feature value in the UCI stream")
                            keys = row_keys(f32)
                            hit = np.fromiter(
                                (k in key_set for k in keys), dtype=bool, count=len(keys)
                            )
                            if hit.any():
                                matched.update(k for k, h in zip(keys, hit, strict=True) if h)
                            keep = ~hit
                            kept_X = f32[keep].astype(np.float64)
                            kept_y = lab[keep].astype(np.int64)
                            table = pa.table(
                                {
                                    **{name: kept_X[:, j] for j, name in enumerate(HIGGS_FEATURES)},
                                    LABEL_COL: kept_y,
                                }
                            )
                            if writer is None:
                                writer = pq.ParquetWriter(tmp_path, table.schema)
                            writer.write_table(table)
                            rows_scanned += int(len(arr))
                            rows_excluded += int(hit.sum())
                            rows_kept += int(keep.sum())
                            n_pos += int(kept_y.sum())
                            log(
                                f"[higgs_full] chunk {chunks}: scanned {rows_scanned} "
                                f"excluded {rows_excluded} kept {rows_kept} "
                                f"(openml keys matched {len(matched)}) "
                                f"{time.time() - t_start:.0f}s"
                            )
                            if rows_kept >= min_rows:
                                break
    finally:
        if writer is not None:
            writer.close()
    if writer is None:
        raise ValueError(f"no rows read from {zip_path}:{member}")
    if rows_kept < min_rows and not allow_short:
        tmp_path.unlink(missing_ok=True)
        raise ValueError(
            f"only {rows_kept} rows kept after scanning the whole file; min_rows={min_rows} "
            "(pass allow_short=True to keep a short pool)"
        )
    tmp_path.replace(pool_path)
    pool_sha = sha256_file(pool_path)

    manifest: dict[str, Any] = {
        "registration": REGISTRATION,
        "source_url": UCI_URL,
        "zip_path": str(zip_path),
        "zip_size_bytes": int(zip_path.stat().st_size),
        "zip_sha256": zip_sha,
        "csv_member": member,
        "openml_id": HIGGS_OPENML_ID,
        "openml_rows_after_drop_na": openml_rows,
        "openml_keys": int(len(key_set)),
        "key": "bytes of the 28 features cast to float32 (UCI column order = OpenML order)",
        "values": "UCI float32 values widened to float64; label int64 with UCI 1.0 -> 1",
        "min_rows": int(min_rows),
        "chunksize": int(chunksize),
        "chunks_processed": chunks,
        "rows_scanned": rows_scanned,
        "rows_excluded_openml": rows_excluded,
        "openml_keys_matched": int(len(matched)),
        "rows_kept": rows_kept,
        "min_rows_reached": bool(rows_kept >= min_rows),
        "label_counts": {"0": rows_kept - n_pos, "1": n_pos},
        "pool_file": POOL_NAME,
        "pool_rows": rows_kept,
        "pool_size_bytes": int(pool_path.stat().st_size),
        "pool_sha256": pool_sha,
        "built_at": time.time(),
        "built_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "build_seconds": float(time.time() - t_start),
        "python_version": platform.python_version(),
        "pandas_version": pd.__version__,
        "numpy_version": np.__version__,
        "pyarrow_version": pa.__version__,
    }
    paths["manifest"].write_text(json.dumps(manifest, indent=2) + "\n")
    log(
        f"[higgs_full] wrote {pool_path} ({rows_kept} rows) and {paths['manifest']} "
        f"in {manifest['build_seconds']:.0f}s"
    )
    return manifest


# ---------------------------------------------------------------------------
# loading


def read_manifest(directory: str | Path | None = None) -> dict[str, Any]:
    """The ``cache_manifest.json`` written by :func:`build_cache`."""
    paths = cache_paths(directory)
    if not paths["manifest"].is_file():
        raise FileNotFoundError(f"higgs_full manifest not found: {paths['manifest']}")
    return json.loads(paths["manifest"].read_text())


def read_pool_extra(directory: str | Path | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """The cached extra rows as ``(X, y)``: float64 features in OpenML order, int64 labels."""
    d = require_cache(directory)
    df = pd.read_parquet(d / POOL_NAME)
    expected = list(POOL_COLUMNS)
    if list(df.columns) != expected:
        raise ValueError(f"{d / POOL_NAME} has columns {list(df.columns)}; expected {expected}")
    X = df[list(HIGGS_FEATURES)].astype(np.float64).reset_index(drop=True)
    y = df[LABEL_COL].astype("int64").reset_index(drop=True)
    if not set(y.unique().tolist()) <= {0, 1}:
        raise ValueError(f"{d / POOL_NAME} labels are not in {{0, 1}}")
    return X, y


def load_higgs_full(*, directory: str | Path | None = None, **kwargs: Any) -> DatasetSplit:
    """Base ``load_higgs_binary`` split with the cached extra UCI rows appended to train.

    ``kwargs`` go to :func:`ticp.data.loaders.load_higgs_binary` (default cap,
    default split). ``X_train`` / ``y_train`` are the base train side followed by
    the extra rows (``pd.concat(..., ignore_index=True)``); ``X_test`` / ``y_test``
    are the base split's own objects; ``feature_ranges`` are recomputed on the
    combined train side; ``classes_`` are the base encoder's. Raises
    ``FileNotFoundError`` with build instructions when the cache is absent
    (checked before the OpenML load so the failure is immediate).
    """
    d = require_cache(directory)
    base = load_higgs_binary(**kwargs)
    extra_X, extra_y = read_pool_extra(d)
    if list(extra_X.columns) != list(base.X_train.columns):
        raise ValueError(
            f"cached pool columns {list(extra_X.columns)} differ from the base loader's "
            f"{list(base.X_train.columns)}"
        )
    X_train = pd.concat([base.X_train, extra_X], ignore_index=True)
    y_train = pd.concat([base.y_train, extra_y], ignore_index=True).astype("int64")
    y_train.name = base.y_train.name
    return DatasetSplit(
        name="higgs_full",
        openml_id=HIGGS_OPENML_ID,
        X_train=X_train,
        y_train=y_train,
        X_test=base.X_test,
        y_test=base.y_test,
        categorical=[],
        feature_ranges=_feature_ranges(X_train, []),
        classes_=base.classes_,
    )


def verify_against_base(
    directory: str | Path | None = None, *, strict: bool = True
) -> dict[str, Any]:
    """Load both loaders and check the full pool against the base split.

    Checks: the first ``len(base.X_train)`` train rows equal the base train side
    (frame and labels), the test side equals the base test side, column names
    and dtypes are identical, the extra rows' float32 keys have zero
    intersection with the OpenML keys (recomputed here, not read from the
    manifest) and in particular with the test rows, and the parquet's sha256
    matches the manifest. Also reports the extra rows' label balance and the
    total pool size. With ``strict`` (default) an ``AssertionError`` names the
    failing checks; the returned dict carries everything either way.
    """
    d = require_cache(directory)
    base = load_higgs_binary()
    full = load_higgs_full(directory=d)
    nb = len(base.X_train)
    extra_X = full.X_train.iloc[nb:]
    extra_y = full.y_train.iloc[nb:]

    # overlap counts, chunked so the millions of extra-row keys are never
    # materialised at once (rows, not distinct keys)
    keys_openml = openml_keys()
    test_keys = set(row_keys(base.X_test))
    overlap_openml = overlap_test = 0
    for start in range(0, len(extra_X), DEFAULT_CHUNKSIZE):
        keys = row_keys(extra_X.iloc[start : start + DEFAULT_CHUNKSIZE])
        overlap_openml += sum(k in keys_openml for k in keys)
        overlap_test += sum(k in test_keys for k in keys)

    manifest: dict[str, Any] | None
    try:
        manifest = read_manifest(d)
    except FileNotFoundError:
        manifest = None
    pool_sha = sha256_file(cache_paths(d)["pool"])

    checks = {
        "x_train_prefix_equals_base": bool(full.X_train.iloc[:nb].equals(base.X_train)),
        "y_train_prefix_equals_base": bool(full.y_train.iloc[:nb].equals(base.y_train)),
        "x_test_equals_base": bool(full.X_test.equals(base.X_test)),
        "y_test_equals_base": bool(full.y_test.equals(base.y_test)),
        "columns_identical": list(full.X_train.columns)
        == list(base.X_train.columns)
        == list(full.X_test.columns)
        == list(HIGGS_FEATURES),
        "dtypes_identical": bool(full.X_train.dtypes.equals(base.X_train.dtypes))
        and full.y_train.dtype == base.y_train.dtype == np.dtype("int64")
        and full.y_test.dtype == base.y_test.dtype,
        "classes_identical": full.classes_ == base.classes_,
        "extra_rows_present": len(extra_X) > 0,
        "extra_disjoint_from_openml": overlap_openml == 0,
        "extra_disjoint_from_test": overlap_test == 0,
        "extra_labels_binary": set(extra_y.unique().tolist()) <= {0, 1},
        "pool_sha256_matches_manifest": manifest is not None
        and manifest.get("pool_sha256") == pool_sha,
        "pool_rows_match_manifest": manifest is not None
        and manifest.get("rows_kept") == len(extra_X),
    }
    counts = extra_y.value_counts().to_dict()
    n0, n1 = int(counts.get(0, 0)), int(counts.get(1, 0))
    result: dict[str, Any] = {
        "ok": all(checks.values()),
        "checks": checks,
        "directory": str(d),
        "base_train_rows": int(nb),
        "extra_rows": int(len(extra_X)),
        "pool_rows": int(len(full.X_train)),
        "test_rows": int(len(full.X_test)),
        "extra_label_counts": {"0": n0, "1": n1},
        "extra_frac_positive": float(n1 / max(n0 + n1, 1)),
        "extra_openml_overlap": int(overlap_openml),
        "extra_test_overlap": int(overlap_test),
        "openml_keys": int(len(keys_openml)),
        "pool_sha256": pool_sha,
        "manifest_zip_sha256": None if manifest is None else manifest.get("zip_sha256"),
        "manifest_rows_scanned": None if manifest is None else manifest.get("rows_scanned"),
        "manifest_openml_keys_matched": (
            None if manifest is None else manifest.get("openml_keys_matched")
        ),
    }
    if strict and not result["ok"]:
        failing = [k for k, v in checks.items() if not v]
        raise AssertionError(f"higgs_full verification failed: {failing}")
    return result


# ---------------------------------------------------------------------------
# command line


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m ticp.data.higgs_full",
        description=(
            "Build or verify the full-UCI HIGGS support pool cache for the "
            f"disjoint-support arm ({REGISTRATION})."
        ),
    )
    ap.add_argument("--build", action="store_true", help="build the cache from --zip into --out")
    ap.add_argument(
        "--verify", action="store_true", help="verify the cache in --out against the base loader"
    )
    ap.add_argument("--zip", default=None, help=f"UCI zip (default: <out>/{ZIP_NAME})")
    ap.add_argument(
        "--out",
        default=None,
        help=f"cache directory (default: ${HIGGS_FULL_ENV} or {HIGGS_FULL_DIR})",
    )
    ap.add_argument("--min-rows", type=int, default=DEFAULT_MIN_ROWS)
    ap.add_argument("--chunksize", type=int, default=DEFAULT_CHUNKSIZE)
    ap.add_argument(
        "--expected-sha256",
        default=None,
        help=f"abort if the zip's sha256 differs (an existing {ZIP_SHA256_NAME} sidecar "
        "is checked the same way)",
    )
    ap.add_argument(
        "--allow-short",
        action="store_true",
        help="keep a pool smaller than --min-rows if the file runs out",
    )
    a = ap.parse_args(argv)
    if not (a.build or a.verify):
        ap.error("pass --build and/or --verify")

    out_dir = Path(a.out) if a.out else higgs_full_dir()
    try:
        if a.build:
            zip_path = Path(a.zip) if a.zip else out_dir / ZIP_NAME
            manifest = build_cache(
                zip_path,
                out_dir,
                min_rows=a.min_rows,
                chunksize=a.chunksize,
                expected_sha256=a.expected_sha256,
                allow_short=a.allow_short,
            )
            print(json.dumps(manifest, indent=2))
        if a.verify:
            result = verify_against_base(out_dir, strict=False)
            print(json.dumps(result, indent=2))
            return 0 if result["ok"] else 1
    except (FileNotFoundError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


__all__ = [
    "REGISTRATION",
    "UCI_URL",
    "HIGGS_FULL_ENV",
    "HIGGS_FULL_DIR",
    "HIGGS_FEATURES",
    "UCI_COLUMNS",
    "POOL_COLUMNS",
    "ZIP_NAME",
    "ZIP_SHA256_NAME",
    "CSV_MEMBER",
    "POOL_NAME",
    "MANIFEST_NAME",
    "LABEL_COL",
    "TARGET_COL",
    "DEFAULT_MIN_ROWS",
    "DEFAULT_CHUNKSIZE",
    "higgs_full_dir",
    "cache_paths",
    "require_cache",
    "openml_parquet_path",
    "row_keys",
    "load_openml_frame",
    "openml_keys",
    "sha256_file",
    "build_cache",
    "read_manifest",
    "read_pool_extra",
    "load_higgs_full",
    "verify_against_base",
    "main",
]


if __name__ == "__main__":
    sys.exit(main())
