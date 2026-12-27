"""
Purpose: Precision helpers. Published pilots stay float32.
Inputs: Config runtime.precision.
Outputs: Autocast context and optimizer kwargs.
"""

from __future__ import annotations

from contextlib import nullcontext

import torch


def precision_name(cfg=None, device=None):
    runtime = (cfg or {}).get("runtime") or {}
    requested = str(runtime.get("precision", "float32")).lower()
    if requested in ("bf16", "bfloat16"):
        return "bfloat16_unaccepted"
    return "float32"


def autocast_context(device, cfg=None):
    """Autocast BF16 when requested. Optimizer masters stay FP32.

    Default remains FP32. BF16 is wired for the comparison harness and later GPU
    measurement; it is not an accepted training dtype yet.
    """
    runtime = (cfg or {}).get("runtime") or {}
    requested = str(runtime.get("precision", "float32")).lower()
    if requested not in ("bf16", "bfloat16"):
        return nullcontext()
    device_type = "cuda" if str(device).startswith("cuda") else "cpu"
    return torch.autocast(device_type=device_type, dtype=torch.bfloat16)


def maybe_fused_adamw_kwargs(device):
    if str(device).startswith("cuda") and torch.cuda.is_available():
        return {"fused": True}
    return {}
