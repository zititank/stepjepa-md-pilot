"""
Purpose: Encoder E. Pools one gold or predicted step into K latent slots. Dropout stays off.
Inputs: Token canvas and optional MD layer taps.
Outputs: K slots of width 384.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from model.modules import cached_arange, encoder_mask


class Encoder:
    def __init__(self, backbone, heads):
        self.backbone = backbone
        self.heads = heads

    def _pool(self, hidden, step_mask):
        """Shared P_phi: same queries and parameter-free 384-d LN on each tap."""
        batch, length, dim = hidden.shape
        queries = self.heads.pool_queries
        scores = torch.matmul(hidden, queries.transpose(0, 1)) / math.sqrt(dim)
        scores = scores.transpose(1, 2)
        scores = scores.masked_fill(step_mask[:, None, :] == 0, -1e9)
        weights = F.softmax(scores, dim=-1)
        pooled = torch.matmul(weights, hidden)
        return F.layer_norm(pooled, (dim,), eps=self.heads.pool_ln_eps)

    def forward(self, step_ids, step_mask):
        embeds = self.backbone.embed_tokens(step_ids) + self.heads.roles.step
        batch, length, dim = embeds.shape
        position_ids = cached_arange(length, embeds.device).unsqueeze(0).expand(batch, -1)
        mask = encoder_mask(batch, length, step_mask, embeds.device, embeds.dtype)
        mode = self.heads.md_mode
        if mode == "off":
            # Live StepJEPA: final residual after ln_f, then shared pool + LN.
            hidden = self.backbone.forward_hidden(
                embeds, mask, position_ids, disable_dropout=True
            )
            return self._pool(hidden, step_mask)
        if self.heads.md_fuse is None:
            raise RuntimeError("MD mode requires heads.md_fuse")
        ell, last = self.heads.md_layers
        if mode == "duplicate_final":
            hidden = self.backbone.forward_hidden(
                embeds, mask, position_ids, disable_dropout=True
            )
            z_last = self._pool(hidden, step_mask)
            return self.heads.md_fuse(z_last, z_last)
        if mode != "concat":
            raise ValueError(f"unknown md.mode {mode}")
        # 1-based: ell is raw residual after block ell, before ln_f.
        # last is n_layer and is returned after ln_f, matching today's tap.
        _final, taps = self.backbone.forward_hidden(
            embeds, mask, position_ids, disable_dropout=True, tap_layers=(ell, last)
        )
        z_ell = self._pool(taps[ell], step_mask)
        z_last = self._pool(taps[last], step_mask)
        return self.heads.md_fuse(z_ell, z_last)
