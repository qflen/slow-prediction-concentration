"""Prospective 0/A/B/D hooks derived from the supplied _t9_arms.py.

B pins the first full-support n_cells_, not the historical arbitrary 2**20.
D captures the ORIGINAL full support ONCE, not a new reordered base per deletion.
The controlled fitted stages are PreprocessingPipeline and TorchSoftClipOutliersStep.
All hooks are restored after each cell. True fingerprint outputs are traced from
AddFingerprintFeaturesStep._transform's documented three-tuple in TabPFN 8.2.0.
"""
from __future__ import annotations
import copy
import hashlib
import inspect
import numpy as np


def as_numpy(x):
    return x.detach().cpu().numpy().copy() if hasattr(x, 'detach') else np.asarray(x).copy()


class ArmHooks:
    def __init__(self, arm):
        if arm not in ('0', 'A', 'B', 'D'):
            raise ValueError(arm)
        self.arm, self.mode, self.pin = arm, None, None
        self.cpu, self.gpu, self.cpu_index = [], None, 0
        self.trace, self.pipeline_trace = [], []
        self.capture_cpu_count = self.capture_gpu_count = 0
        self.originals = {}

    def __enter__(self):
        from tabpfn.preprocessing.steps.add_fingerprint_features_step import AddFingerprintFeaturesStep as Fingerprint
        from tabpfn.preprocessing.pipeline_interface import PreprocessingPipeline as Pipeline
        from tabpfn.preprocessing.torch.steps import TorchSoftClipOutliersStep as SoftClip
        self.Fingerprint, self.Pipeline, self.SoftClip = Fingerprint, Pipeline, SoftClip
        self.originals = dict(ffit=Fingerprint._fit, ftransform=Fingerprint._transform,
                              pfit=Pipeline.fit_transform, ptransform=Pipeline.transform,
                              sfit=SoftClip._fit)
        hooks = self

        def ffit(step, X, feature_schema):
            result = hooks.originals['ffit'](step, X, feature_schema)
            if hooks.arm == 'B':
                if hooks.pin is None:
                    hooks.pin = int(step.n_cells_)
                step.n_cells_ = hooks.pin
            return result

        def ftransform(step, X, *, is_test=False):
            result = hooks.originals['ftransform'](step, X, is_test=is_test)
            if not isinstance(result, tuple) or len(result) != 3:
                raise RuntimeError('Unsupported fingerprint output schema; stop, inspect, amend before calls')
            fingerprint = as_numpy(result[1])
            if fingerprint.shape != (len(X), 1):
                raise RuntimeError('Fingerprint trace is not one feature per row')
            hooks.trace.append(dict(input=as_numpy(X), fingerprint=fingerprint,
                                    is_test=bool(is_test), salt=int(step.n_cells_)))
            return result

        def pfit(pipeline, X, feature_schema):
            if hooks.arm == 'D' and hooks.mode == 'frozen':
                if hooks.cpu_index >= len(hooks.cpu):
                    raise RuntimeError('Frozen pipeline requested without original full-support capture')
                pipeline.__dict__.update(copy.deepcopy(hooks.cpu[hooks.cpu_index]).__dict__)
                hooks.cpu_index += 1
                result = hooks.originals['ptransform'](pipeline, X)
            else:
                result = hooks.originals['pfit'](pipeline, X, feature_schema)
                if hooks.arm == 'D' and hooks.mode == 'capture':
                    hooks.cpu.append(copy.deepcopy(pipeline))
                    hooks.capture_cpu_count += 1
            hooks.pipeline_trace.append(dict(kind='support', output=as_numpy(result.X)))
            return result

        def ptransform(pipeline, X):
            result = hooks.originals['ptransform'](pipeline, X)
            hooks.pipeline_trace.append(dict(kind='transform', output=as_numpy(result.X)))
            return result

        def sfit(step, x):
            if hooks.arm == 'D' and hooks.mode == 'frozen':
                if hooks.gpu is None:
                    raise RuntimeError('Frozen soft clipping requested without full-support capture')
                return {k: v.clone() for k, v in hooks.gpu.items()}
            result = hooks.originals['sfit'](step, x)
            if hooks.arm == 'D' and hooks.mode == 'capture':
                if hooks.gpu is not None:
                    raise RuntimeError('Multiple soft clipping fits in one-estimator capture; unsupported')
                hooks.gpu = {k: v.clone() for k, v in result.items()}
                hooks.capture_gpu_count += 1
            return result

        Fingerprint._fit, Fingerprint._transform = ffit, ftransform
        Pipeline.fit_transform, Pipeline.transform, SoftClip._fit = pfit, ptransform, sfit
        return self

    def __exit__(self, exc_type, exc, tb):
        self.Fingerprint._fit = self.originals['ffit']
        self.Fingerprint._transform = self.originals['ftransform']
        self.Pipeline.fit_transform = self.originals['pfit']
        self.Pipeline.transform = self.originals['ptransform']
        self.SoftClip._fit = self.originals['sfit']

    def begin_call(self, mode=None):
        if mode == 'capture' and (self.cpu or self.gpu is not None):
            raise RuntimeError('D capture may occur only once in each cell')
        self.mode, self.cpu_index = mode, 0
        self.trace, self.pipeline_trace = [], []

    def finish_call(self, n_support, n_query):
        if self.arm == 'A':
            if self.trace:
                raise RuntimeError('Fingerprint-off arm still executed a fingerprint transform')
        else:
            if len(self.trace) != 2 or [len(r['fingerprint']) for r in self.trace] != [n_support, n_query]:
                raise RuntimeError('Expected one support and one query fingerprint trace; inspect data flow')
        support = [r['output'] for r in self.pipeline_trace if r['kind'] == 'support']
        query = [r['output'] for r in self.pipeline_trace if r['kind'] == 'transform']
        if len(support) != 1 or len(query) != 1 or len(support[0]) != n_support or len(query[0]) != n_query:
            raise RuntimeError('Expected exactly one CPU support/query pipeline; inspect actual package flow')
        if self.arm == 'D':
            if self.capture_cpu_count != 1 or self.capture_gpu_count != 1:
                raise RuntimeError('D requires exactly one captured CPU pipeline and one soft-clipping fit')
            if self.mode == 'frozen' and self.cpu_index != 1:
                raise RuntimeError('D failed to consume the captured CPU pipeline')
        return dict(fingerprints=self.trace, transformed_support=support[0], transformed_query=query[0],
                    salt=self.pin if self.arm == 'B' else (self.trace[0]['salt'] if self.trace else None))

    @staticmethod
    def runtime_source_files():
        from tabpfn.preprocessing.steps.add_fingerprint_features_step import AddFingerprintFeaturesStep
        from tabpfn.preprocessing.pipeline_interface import PreprocessingPipeline
        from tabpfn.preprocessing.torch.steps import TorchSoftClipOutliersStep
        return [inspect.getfile(c) for c in (AddFingerprintFeaturesStep, PreprocessingPipeline, TorchSoftClipOutliersStep)]
