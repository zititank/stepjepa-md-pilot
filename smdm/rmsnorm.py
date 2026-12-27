"""
Purpose: Eager RMSNorm. Official fused kernels are optional.
Inputs: Hidden states.
Outputs: Normalized hidden states.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, size: int, dim: int = -1, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig = x.dtype
        x_f = x.float()
        norm_x = torch.mean(x_f * x_f, dim=self.dim, keepdim=True)
        x_normed = x_f * torch.rsqrt(norm_x + self.eps)
        out = self.weight.float() * x_normed
        return out.to(dtype=orig)
