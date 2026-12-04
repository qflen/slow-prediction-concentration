r"""T9 preprocessing-channel ladder: arm plumbing for TabPFN v2.5.

Registration: registrations/preregister_t9_ladder_2026-08-05.md.

Arms:
  0  unmodified config on the ladder's own device and grid. The production
     cells are MPS; the ladder is CPU-first, so every arm contrast is scored
     against this same-device baseline, paired by seed.
  A  FINGERPRINT_FEATURE=False (supported config flag, tabpfn 8.2.0).
  B  fingerprint kept, hash salt pinned to a constant across fits, so base
     and deleted fits share the salt: separates fingerprint-exists from
     re-salts-under-deletion. PIN value is arbitrary; only constancy matters.
  C  global_transformer_name=None on preprocessor config[0]: drops the
     support-fit TruncatedSVD feature block (the order-keyed carrier
     candidate for the higgs floors).
  D  freeze-all: CPU preprocessing pipelines and the torch soft-clip outlier
     step are fitted once on a designated base call ("capture") and reused
     transform-only for subsequent calls ("frozen"). With n_estimators=1 and
     n_preprocessing_jobs=1 (defaults) everything stays in-process and there
     is exactly one CPU pipeline fit per predict call.

A and C are constructor-level inference_config overrides (dataclasses.replace
merge). B and D are class-level monkeypatches; install() is idempotent per
process and uninstall() restores the originals (used by the probe runner
between arms; the grid runners run one arm per process)."""
from __future__ import annotations
import copy
import dataclasses

ARMS = ("0", "A", "B", "C", "D")
PIN = 2 ** 20  # arm B fixed salt; any constant works, constancy is the point

_STATE = {"arm": None, "mode": None, "cpu": [], "gpu": None, "i": 0,
          "orig_pfit": None, "orig_sfit": None, "orig_ffit": None}


def classifier_kwargs(arm: str) -> dict:
    """Extra TabPFNClassifier kwargs for constructor-level arms."""
    if arm == "A":
        return {"inference_config": {"FINGERPRINT_FEATURE": False}}
    if arm == "C":
        from tabpfn.preprocessing import v2_5_classifier_preprocessor_configs
        cfgs = v2_5_classifier_preprocessor_configs()
        cfgs[0] = dataclasses.replace(cfgs[0], global_transformer_name=None)
        return {"inference_config": {"PREPROCESS_TRANSFORMS": cfgs}}
    return {}


def install(arm: str) -> None:
    if arm not in ARMS:
        raise SystemExit(f"unknown T9 arm {arm!r}")
    _STATE["arm"] = arm
    if arm == "B":
        from tabpfn.preprocessing.steps.add_fingerprint_features_step import (
            AddFingerprintFeaturesStep)
        if _STATE["orig_ffit"] is None:
            _STATE["orig_ffit"] = AddFingerprintFeaturesStep._fit

            def _pinned_fit(self, X, feature_schema):
                res = _STATE["orig_ffit"](self, X, feature_schema)
                self.n_cells_ = PIN
                return res

            AddFingerprintFeaturesStep._fit = _pinned_fit
    if arm == "D":
        from tabpfn.preprocessing.pipeline_interface import PreprocessingPipeline
        from tabpfn.preprocessing.torch.steps import TorchSoftClipOutliersStep
        if _STATE["orig_pfit"] is None:
            _STATE["orig_pfit"] = PreprocessingPipeline.fit_transform

            def _pfit(self, X, feature_schema):
                mode = _STATE["mode"]
                if mode == "capture":
                    res = _STATE["orig_pfit"](self, X, feature_schema)
                    if _STATE["i"] < len(_STATE["cpu"]):
                        _STATE["cpu"][_STATE["i"]] = copy.deepcopy(self)
                    else:
                        _STATE["cpu"].append(copy.deepcopy(self))
                    _STATE["i"] += 1
                    return res
                if mode == "frozen":
                    if _STATE["i"] >= len(_STATE["cpu"]):
                        raise SystemExit("T9 arm D: frozen call without capture")
                    src = _STATE["cpu"][_STATE["i"]]
                    self.__dict__.update(copy.deepcopy(src).__dict__)
                    _STATE["i"] += 1
                    return self.transform(X)
                return _STATE["orig_pfit"](self, X, feature_schema)

            PreprocessingPipeline.fit_transform = _pfit
            _STATE["orig_sfit"] = TorchSoftClipOutliersStep._fit

            def _sfit(self, x):
                mode = _STATE["mode"]
                if mode == "capture":
                    res = _STATE["orig_sfit"](self, x)
                    _STATE["gpu"] = {k: v.clone() for k, v in res.items()}
                    return res
                if mode == "frozen":
                    if _STATE["gpu"] is None:
                        raise SystemExit("T9 arm D: frozen clip without capture")
                    return {k: v.clone() for k, v in _STATE["gpu"].items()}
                return _STATE["orig_sfit"](self, x)

            TorchSoftClipOutliersStep._fit = _sfit


def uninstall() -> None:
    if _STATE["orig_ffit"] is not None:
        from tabpfn.preprocessing.steps.add_fingerprint_features_step import (
            AddFingerprintFeaturesStep)
        AddFingerprintFeaturesStep._fit = _STATE["orig_ffit"]
        _STATE["orig_ffit"] = None
    if _STATE["orig_pfit"] is not None:
        from tabpfn.preprocessing.pipeline_interface import PreprocessingPipeline
        from tabpfn.preprocessing.torch.steps import TorchSoftClipOutliersStep
        PreprocessingPipeline.fit_transform = _STATE["orig_pfit"]
        TorchSoftClipOutliersStep._fit = _STATE["orig_sfit"]
        _STATE["orig_pfit"] = _STATE["orig_sfit"] = None
    _STATE.update(arm=None, mode=None, cpu=[], gpu=None, i=0)


def set_mode(mode: str | None) -> None:
    """Arm D call-mode switch. None: passthrough. "capture": next pipeline
    fit is stored. "frozen": next pipeline fit reuses the stored state,
    transform-only. Resets the per-predict pipeline counter."""
    if _STATE["arm"] != "D":
        return
    _STATE["mode"] = mode
    _STATE["i"] = 0
    if mode == "capture":
        _STATE["cpu"] = []
        _STATE["gpu"] = None
