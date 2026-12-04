"""Numerics pins for the instance.

Installed as sitecustomize.py in each instance venv by scripts/queues/bootstrap_instance.sh.
Active only when TICP_PIN_NUMERICS=1 is in the environment (the queue scripts
set it), so pip and the scorers are untouched. Every flag is printed once to
stderr so each arm's queue log records the numerics it ran under.

Pins: TF32 off for matmul and cuDNN (the cuDNN default is on); cudnn.benchmark
off and cudnn.deterministic on; deterministic algorithms with warn_only, so an
op without a deterministic kernel warns in the log instead of aborting the
arm; the runners themselves already request fp32 inference.
"""
import os
import sys

if os.environ.get("TICP_PIN_NUMERICS") == "1":
    try:
        import torch
    except Exception:  # pragma: no cover
        torch = None
    if torch is not None:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        try:  # torch >= 2.9 precision API
            torch.backends.cuda.matmul.fp32_precision = "ieee"
            torch.backends.cudnn.conv.fp32_precision = "ieee"
        except Exception:
            pass
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception as e:  # pragma: no cover
            print(f"[ticp numerics] use_deterministic_algorithms failed: {e}", file=sys.stderr)
        print(
            "[ticp numerics] torch {} cuda {} cudnn {} | tf32 matmul={} cudnn={} | cudnn.deterministic={} benchmark={} | "
            "deterministic_algorithms={} (warn_only) | CUBLAS_WORKSPACE_CONFIG={}".format(
                torch.__version__, torch.version.cuda, torch.backends.cudnn.version(),
                torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
                torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark,
                torch.are_deterministic_algorithms_enabled(), os.environ.get("CUBLAS_WORKSPACE_CONFIG")),
            file=sys.stderr, flush=True)
