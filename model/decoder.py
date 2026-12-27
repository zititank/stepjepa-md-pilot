"""
Purpose: Decoder D. Compact RoPE: K latent slots, then canvas tokens.
Inputs: Latent slots and a token canvas.
Outputs: Token logits for one step.
"""

from __future__ import annotations

import torch

from model.modules import cached_arange, decoder_mask, row_delta


class Decoder:
    def __init__(self, backbone, heads):
        self.backbone = backbone
        self.heads = heads

    def forward(self, slots, step_ids, step_mask, delta):
        batch, length = step_ids.shape
        k = self.heads.K
        lat = self.heads.project_in(self.heads.downstream_slots(slots), self.heads.roles.lat)
        text = self.backbone.embed_tokens(step_ids) + self.heads.roles.canv
        seq = torch.cat([lat, text], dim=1)
        dlt = row_delta(delta, batch, seq.device).view(batch, 1)
        lat_off = cached_arange(k, seq.device).unsqueeze(0).expand(batch, -1)
        lat_pos = dlt + lat_off
        text_pos = cached_arange(length, seq.device).unsqueeze(0).expand(batch, -1)
        text_pos = text_pos + dlt + k
        pos = torch.cat([lat_pos, text_pos], dim=1)
        mask = decoder_mask(batch, k, length, step_mask, seq.device, seq.dtype)
        hidden = self.backbone.forward_hidden(seq, mask, pos)
        pred_hidden = torch.cat([hidden[:, k - 1 : k, :], hidden[:, k:-1, :]], dim=1)
        return self.backbone.logits(pred_hidden)
