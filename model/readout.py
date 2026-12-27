"""
Purpose: Readout R. Compact RoPE over problem, latent chain, and answer tokens.
Inputs: Problem ids, latent chain, answer canvas.
Outputs: Answer token logits.
"""

from __future__ import annotations

import torch

from model.modules import (
    NEG_INF,
    cached_arange,
    readout_mask,
    readout_mask_varlen,
    row_delta,
    unpadded_lengths,
)


class Readout:
    def __init__(self, backbone, heads):
        self.backbone = backbone
        self.heads = heads

    def forward(
        self,
        x_ids,
        x_mask,
        chain,
        answer_ids,
        answer_mask,
        delta,
        p_drop=0.0,
        drop_prompt=False,
        trace_length=None,
    ):
        batch, n_x = x_ids.shape
        t, k = chain.shape[1], chain.shape[2]
        n_latent = t * k
        n_ans = answer_ids.shape[1]
        x_emb = self.backbone.embed_tokens(x_ids) + self.heads.roles.prob
        lat = self.heads.project_in(
            self.heads.downstream_slots(chain), self.heads.roles.lat
        ).reshape(batch, n_latent, -1)
        ans = self.backbone.embed_tokens(answer_ids) + self.heads.roles.ans
        seq = torch.cat([x_emb, lat, ans], dim=1)
        dlt = row_delta(delta, batch, seq.device).view(batch, 1)
        x_len = unpadded_lengths(x_mask).to(device=seq.device).view(batch, 1)
        x_pos = cached_arange(n_x, seq.device).unsqueeze(0).expand(batch, -1)
        lat_off = cached_arange(n_latent, seq.device).unsqueeze(0).expand(batch, -1)
        varlen = trace_length is not None
        if varlen:
            n_lat = trace_length.to(device=seq.device, dtype=torch.long).view(batch, 1) * k
            lat_pos = x_len + dlt + lat_off
            ans_pos = cached_arange(n_ans, seq.device).unsqueeze(0).expand(batch, -1)
            ans_pos = ans_pos + x_len + dlt + n_lat
        else:
            n_lat = None
            lat_pos = x_len + dlt + lat_off
            ans_pos = cached_arange(n_ans, seq.device).unsqueeze(0).expand(batch, -1)
            ans_pos = ans_pos + x_len + dlt + n_latent
        pos = torch.cat([x_pos, lat_pos, ans_pos], dim=1)
        if varlen:
            mask = readout_mask_varlen(
                batch,
                n_x,
                n_latent,
                n_ans,
                x_mask,
                answer_mask,
                n_lat.view(batch),
                seq.device,
                seq.dtype,
            )
        else:
            mask = readout_mask(
                batch, n_x, n_latent, n_ans, x_mask, answer_mask, seq.device, seq.dtype
            )
        if drop_prompt and p_drop > 0:
            dropped = torch.rand(batch, n_x, device=seq.device) < float(p_drop)
            blocked = dropped[:, None, None, :]
            mask[:, :, n_x:, :n_x] = mask[:, :, n_x:, :n_x].masked_fill(blocked, NEG_INF)
        hidden = self.backbone.forward_hidden(seq, mask, pos)
        if varlen:
            last_ctx = n_x + n_lat.view(batch) - 1
            first = hidden[torch.arange(batch, device=hidden.device), last_ctx]
            rest = hidden[:, n_x + n_latent : -1, :]
            pred_hidden = torch.cat([first.unsqueeze(1), rest], dim=1)
        else:
            last_ctx = n_x + n_latent - 1
            pred_hidden = torch.cat(
                [hidden[:, last_ctx : last_ctx + 1, :], hidden[:, n_x + n_latent : -1, :]],
                dim=1,
            )
        return self.backbone.logits(pred_hidden)

    def greedy(self, x_ids, x_mask, chain, delta, max_len, eos_id, pad_id):
        """Greedy answer decode. Stops at EOS or canvas end. Never uses pad id 32000."""
        if pad_id == 32000 or eos_id == 32000:
            raise ValueError("pad/eos id 32000 is forbidden")
        batch = x_ids.shape[0]
        device = x_ids.device
        t, k = chain.shape[1], chain.shape[2]
        n_x = x_ids.shape[1]
        n_latent = t * k
        x_emb = self.backbone.embed_tokens(x_ids) + self.heads.roles.prob
        lat = self.heads.project_in(
            self.heads.downstream_slots(chain), self.heads.roles.lat
        ).reshape(batch, n_latent, -1)
        seq = torch.cat([x_emb, lat], dim=1)
        dlt = row_delta(delta, batch, seq.device).view(batch, 1)
        x_len = unpadded_lengths(x_mask).to(device=seq.device).view(batch, 1)
        x_pos = cached_arange(n_x, seq.device).unsqueeze(0).expand(batch, -1)
        lat_off = cached_arange(n_latent, seq.device).unsqueeze(0).expand(batch, -1)
        pos = torch.cat([x_pos, x_len + dlt + lat_off], dim=1)
        empty_ans = torch.zeros(batch, 0, device=device, dtype=torch.long)
        mask = readout_mask(
            batch, n_x, n_latent, 0, x_mask, empty_ans, seq.device, seq.dtype
        )
        hidden, past = self.backbone.forward_hidden(
            seq, mask, pos, use_cache=True
        )
        logits = self.backbone.logits(hidden[:, -1, :])
        key_keep = torch.ones(batch, n_x + n_latent, device=device, dtype=torch.long)
        key_keep[:, :n_x] = x_mask
        finished = torch.zeros(batch, device=device, dtype=torch.bool)
        outs = [[] for _ in range(batch)]
        next_pos = (x_len + dlt + n_latent).view(batch, 1)
        for _j in range(max_len):
            next_id = logits.argmax(dim=-1)
            step_tokens = []
            for b in range(batch):
                if finished[b]:
                    step_tokens.append(pad_id)
                    continue
                token = int(next_id[b].item())
                if token == eos_id:
                    finished[b] = True
                    step_tokens.append(pad_id)
                    continue
                outs[b].append(token)
                step_tokens.append(token)
            if bool(finished.all()) or _j + 1 == max_len:
                break
            tok = torch.tensor(step_tokens, device=device, dtype=torch.long).view(batch, 1)
            ans = self.backbone.embed_tokens(tok) + self.heads.roles.ans
            key_keep = torch.cat(
                [key_keep, torch.ones(batch, 1, device=device, dtype=torch.long)], dim=1
            )
            step_mask = torch.zeros(
                batch, 1, 1, key_keep.shape[1], device=device, dtype=seq.dtype
            )
            step_mask = step_mask.masked_fill(key_keep[:, None, None, :] == 0, NEG_INF)
            hidden, past = self.backbone.forward_hidden(
                ans,
                step_mask,
                next_pos,
                past_key_values=past,
                use_cache=True,
            )
            logits = self.backbone.logits(hidden[:, -1, :])
            next_pos = next_pos + 1
        return outs
