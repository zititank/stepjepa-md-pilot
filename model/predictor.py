"""
Purpose: Predictor P. Compact RoPE over problem tokens and consecutive latent slots.
Inputs: Problem ids and previous latent chain.
Outputs: Next K slots and halt logit.
"""

from __future__ import annotations

import torch

from model.modules import cached_arange, predictor_mask, row_delta, unpadded_lengths


class Predictor:
    def __init__(self, backbone, heads, m_passes):
        self.backbone = backbone
        self.heads = heads
        self.m_passes = m_passes

    def _positions(self, batch, n_x, n_latent, delta, device, x_mask):
        """Compact RoPE. Slot (t, k), 1-based, sits at |x| + δ + (t-1)K + (k-1).

        Live code packs those slots as consecutive offsets after unpadded |x|.
        There are no learned absolute step-index embeddings.
        """
        x_pos = cached_arange(n_x, device).unsqueeze(0).expand(batch, -1)
        dlt = row_delta(delta, batch, device).view(batch, 1)
        x_len = unpadded_lengths(x_mask).to(device=device).view(batch, 1)
        lat_off = cached_arange(n_latent, device).unsqueeze(0).expand(batch, -1)
        lat_pos = x_len + dlt + lat_off
        return torch.cat([x_pos, lat_pos], dim=1)

    def forward_step(self, x_ids, x_mask, committed, delta):
        batch, n_x = x_ids.shape
        k = self.heads.K
        n_blocks = committed.shape[1]
        x_emb = self.backbone.embed_tokens(x_ids) + self.heads.roles.prob
        lat_emb = self.heads.project_in(committed, self.heads.roles.lat)
        lat_emb = lat_emb.reshape(batch, n_blocks * k, -1)
        draft = self.heads.draft_vectors.unsqueeze(0).expand(batch, -1, -1)
        z_hat = None
        draft_hidden = None
        for pass_i in range(self.m_passes):
            if pass_i > 0:
                draft = self.heads.project_in(z_hat, self.heads.roles.draft)
            seq = torch.cat([x_emb, lat_emb, draft], dim=1)
            n_latent = n_blocks * k + k
            pos = self._positions(batch, n_x, n_latent, delta, seq.device, x_mask)
            mask = predictor_mask(
                batch, n_x, n_blocks, k, x_mask, seq.device, seq.dtype, include_draft=True
            )
            hidden = self.backbone.forward_hidden(seq, mask, pos)
            draft_hidden = hidden[:, -k:, :]
            z_hat = self.heads.project_out(draft_hidden)
        p_done = self.heads.pool_halt(draft_hidden)
        return z_hat, p_done
