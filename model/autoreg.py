"""
Purpose: Greedy canvas decode helpers used by readout and decoder.
Inputs: Logits and token ids.
Outputs: Decoded token sequences.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from model.backbone import SMDMBackbone
from model.modules import causal_mask, pad_key_mask
from training.losses import next_token_targets, token_ce


class AutoregModel(nn.Module):
    def __init__(self, cfg, arm, load_pretrained=False, root=None):
        super().__init__()
        if arm not in ("C", "DirectAnswer"):
            raise ValueError("Autoreg arms are C and DirectAnswer")
        self.cfg = cfg
        self.arm = arm
        self.backbone = SMDMBackbone(cfg, load_pretrained=load_pretrained, root=root)

    def pack(self, records):
        pad = self.cfg["checkpoint"]["pad_token_id"]
        eos = self.cfg["checkpoint"]["eos_token_id"]
        if pad == 32000 or eos == 32000:
            raise ValueError("pad/eos id 32000 is forbidden")
        cap = (
            self.cfg["canvases"]["cot_token_cap"]
            if self.arm == "C"
            else self.cfg["canvases"]["L_a"] + 64
        )
        rows = []
        x_lens = []
        for rec in records:
            x_ids = self.backbone.tokenize(rec["x"])
            if self.arm == "C":
                tail = self.backbone.tokenize(
                    " ".join(rec["gold_steps"] + [rec["y"]])
                ) + [eos]
            else:
                tail = self.backbone.tokenize(rec["y"]) + [eos]
            ids = x_ids + tail
            if self.arm == "C" and len(tail) > self.cfg["canvases"]["cot_token_cap"]:
                raise ValueError("cot trace exceeds cap")
            if len(ids) > cap + len(x_ids):
                raise ValueError("autoreg sequence exceeds cap")
            rows.append(ids)
            x_lens.append(len(x_ids))
        max_len = max(len(ids) for ids in rows)
        packed = []
        keep = []
        for ids in rows:
            packed.append(ids + [pad] * (max_len - len(ids)))
            keep.append([1] * len(ids) + [0] * (max_len - len(ids)))
        return packed, keep, x_lens

    def forward_loss(self, input_ids, keep, x_lens):
        embeds = self.backbone.embed_tokens(input_ids)
        batch, length, _ = embeds.shape
        pos = torch.arange(length, device=input_ids.device).unsqueeze(0).expand(batch, -1)
        mask = causal_mask(length, input_ids.device, embeds.dtype)
        mask = mask.view(1, 1, length, length).expand(batch, 1, length, length).clone()
        mask = pad_key_mask(mask, keep)
        hidden = self.backbone.forward_hidden(embeds, mask, pos)
        logits = self.backbone.logits(hidden[:, :-1])
        labels = next_token_targets(input_ids, keep, x_lens)
        return token_ce(logits, labels)

    def greedy(self, rec, max_new):
        eos = self.backbone.eos_id
        ids = self.backbone.tokenize(rec["x"])
        generated = []
        device = next(self.parameters()).device
        self.eval()
        with torch.no_grad():
            for _ in range(max_new):
                tokens = torch.tensor([ids], device=device)
                keep = torch.ones_like(tokens)
                embeds = self.backbone.embed_tokens(tokens)
                length = tokens.shape[1]
                pos = torch.arange(length, device=device).unsqueeze(0)
                mask = causal_mask(length, device, embeds.dtype)
                mask = mask.view(1, 1, length, length).clone()
                mask = pad_key_mask(mask, keep)
                hidden = self.backbone.forward_hidden(
                    embeds, mask, pos, disable_dropout=True
                )
                next_id = int(self.backbone.logits(hidden[:, -1]).argmax(dim=-1).item())
                if next_id == eos:
                    break
                generated.append(next_id)
                ids.append(next_id)
        return generated
