r"""Export the production higgs/magic splits verbatim for the TabPFN v1 arm.

Ask 1 (preregister_asks_1_4_2026-08-09.md): the v1 runner lives in its own
venv (.venv-tabpfn-v1, tabpfn 0.1.8 pins) without the ticp package, so the
exact production train/test splits are exported here from the main env as
float64 npz. sha256 of each npz is printed and recorded in the run
manifest; the npz files themselves stay untracked (recoverable by rerunning
this committed script against the committed loaders).
"""
from __future__ import annotations
import hashlib
import sys
import numpy as np
from scripts.exp._loaders import get_loader

# `--higgs-full` exports the
# disjoint-arm pool instead (ticp/data/higgs_full.py: the 40,000 production training
# rows followed by the UCI rows that match no OpenML row, 3,440,379 rows in all, with
# the unchanged 10,000-row test split), as float64, so the v1 venv can draw the DH
# protocol's pairwise-disjoint supports over exactly the pool the other arms used.
if "--higgs-full" in sys.argv:
    ds = get_loader("higgs_full")()
    Xtr = ds.X_train.reset_index(drop=True); ytr = ds.y_train.reset_index(drop=True)
    Xte = ds.X_test.reset_index(drop=True); yte = ds.y_test.reset_index(drop=True)
    out = "scripts/exp/v1_data_higgs_full.npz"
    np.savez_compressed(out, X_train=Xtr.values.astype(np.float64), y_train=ytr.values.astype(np.int64),
                        X_test=Xte.values.astype(np.float64), y_test=yte.values.astype(np.int64))
    h = hashlib.sha256(open(out, "rb").read()).hexdigest()
    print(f"higgs_full: pool {Xtr.shape} test {Xte.shape} -> {out} sha256={h}")
    sys.exit(0)

for name in ("higgs", "magic"):
    ds = get_loader(name)()
    Xtr = ds.X_train.reset_index(drop=True)
    ytr = ds.y_train.reset_index(drop=True)
    Xte = ds.X_test.reset_index(drop=True)
    yte = ds.y_test.reset_index(drop=True)
    out = f"scripts/exp/v1_data_{name}.npz"
    np.savez_compressed(out,
                        X_train=Xtr.values.astype(np.float64),
                        y_train=ytr.values.astype(np.int64),
                        X_test=Xte.values.astype(np.float64),
                        y_test=yte.values.astype(np.int64))
    h = hashlib.sha256(open(out, "rb").read()).hexdigest()
    print(f"{name}: train {Xtr.shape} test {Xte.shape} -> {out} sha256={h}")
