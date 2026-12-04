"""Shared dataset resolution for experiment scripts."""
from functools import partial
from ticp.data.loaders import (load_adult, load_bank_marketing, load_credit_g,
                               load_higgs_binary, load_diabetes, load_openml_binary)
from ticp.data.higgs_full import load_higgs_full


def _floatcast(loader):
    """Strip datasets (preregister_strip_pilot_2026-08-05.md): cast every
    feature column to float64. Category columns cast by value when their
    labels are numeric, else by category code (train/test share one category
    mapping because the split happens after encoding). TabPFN's vendor
    categorical inference then applies downstream as usual."""
    def wrapped():
        ds = loader()
        for df in (ds.X_train, ds.X_test):
            for c in df.columns:
                if str(df[c].dtype) == "category":
                    try:
                        df[c] = df[c].astype("float64")
                    except (ValueError, TypeError):
                        df[c] = df[c].cat.codes.astype("float64")
                else:
                    df[c] = df[c].astype("float64")
        return ds
    return wrapped


# The 12 strip qualifiers (ascending OpenML id, mechanical selection rule;
# pool and exclusions in registrations/strip_pool_2026-08-05.json).
STRIP = {
    "electricity": 151, "jm1": 1053, "phoneme": 1489, "numerai": 23517,
    "churn": 40701, "wilt": 40983, "credit_gmsc": 44089, "covertype_b": 44121,
    "pol": 44122, "house_16h": 44123, "miniboone": 44128, "eye_movements": 44130,
}

LOADERS = {
    "adult": load_adult, "bank": load_bank_marketing, "credit_g": load_credit_g,
    "higgs": load_higgs_binary, "diabetes": load_diabetes,
    # preregister_c9_disjoint_higgs_2026-08-22.md: the higgs split with the
    # cached full-UCI pool appended to train; queries (X_test) unchanged.
    "higgs_full": load_higgs_full,
    "magic": partial(load_openml_binary, 1120, name="magic_telescope"),
    "spambase": partial(load_openml_binary, 44, name="spambase"),
    **{name: _floatcast(partial(load_openml_binary, did, name=name))
       for name, did in STRIP.items()},
}

def get_loader(name):
    return LOADERS[name]
