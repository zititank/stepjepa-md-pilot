"""
Purpose: Matched-budget MD fuse. Built only when md.mode is concat or duplicate_final.
Inputs: Two [B, K, 384] depth tensors.
Outputs: One [B, K, 384] fused tensor after shared Linear(384, 192) squeeze-concat.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MDFuse(nn.Module):
    def __init__(self, d):
        super().__init__()
        d = int(d)
        if d % 2:
            raise ValueError(f"MD fuse needs even width, got {d}")
        self.d = d
        self.half = d // 2
        self.squeeze = nn.Linear(d, self.half, bias=False)

    def forward(self, left, right):
        if left.shape != right.shape:
            raise ValueError(f"MD halves differ: {tuple(left.shape)} vs {tuple(right.shape)}")
        if left.shape[-1] != self.d:
            raise ValueError(f"MD half width {left.shape[-1]} != {self.d}")
        return torch.cat([self.squeeze(left), self.squeeze(right)], dim=-1)
