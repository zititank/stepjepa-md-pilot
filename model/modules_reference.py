"""
Purpose: Reference copies of StepJEPA modules for equivalence tests.
Inputs: Same tensors as model/modules.py.
Outputs: Reference masks and reductions.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

NEG_INF = -1e9


class RoleEmbeddings(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.prob = nn.Parameter(torch.zeros(d))
        self.step = nn.Parameter(torch.zeros(d))
        self.lat = nn.Parameter(torch.zeros(d))
        self.draft = nn.Parameter(torch.zeros(d))
        self.canv = nn.Parameter(torch.zeros(d))
        self.ans = nn.Parameter(torch.zeros(d))
        for p in self.parameters():
            nn.init.normal_(p, std=0.02)


class StepJEPAModules(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d = cfg["stepjepa"]["d"]
        k = cfg["stepjepa"]["K"]
        self.d = d
        self.K = k
        self.W_in = nn.Linear(d, d, bias=False)
        self.W_out = nn.Linear(d, d, bias=False)
        self.roles = RoleEmbeddings(d)
        self.pool_queries = nn.Parameter(torch.randn(k, d) * 0.02)
        self.draft_vectors = nn.Parameter(torch.randn(k, d) * 0.02)
        self.halt = nn.Linear(d, 1)
        self.pool_ln_eps = cfg["stepjepa"]["pool_ln_epsilon"]

    def project_in(self, slots, role):
        return self.W_in(slots) + role

    def project_out(self, hidden):
        mapped = self.W_out(hidden)
        return F.layer_norm(mapped, (self.d,), eps=self.pool_ln_eps)

    def pool_halt(self, draft_hidden):
        pooled = draft_hidden.mean(dim=-2)
        return torch.sigmoid(self.halt(pooled)).squeeze(-1)


def causal_mask(length, device, dtype):
    mask = torch.zeros(length, length, device=device, dtype=dtype)
    blocked = torch.triu(torch.ones(length, length, device=device, dtype=torch.bool), diagonal=1)
    return mask.masked_fill(blocked, NEG_INF)


def pad_key_mask(additive, key_keep):
    blocked = key_keep[:, None, None, :] == 0
    return additive.masked_fill(blocked, NEG_INF)


def encoder_mask(batch, length, key_keep, device, dtype):
    base = causal_mask(length, device, dtype)
    additive = base.view(1, 1, length, length).expand(batch, 1, length, length).clone()
    return pad_key_mask(additive, key_keep)


def predictor_mask(batch, n_x, n_steps, k, x_keep, device, dtype, include_draft=True):
    n_committed = n_steps * k
    n_draft = k if include_draft else 0
    length = n_x + n_committed + n_draft
    allow = torch.zeros(length, length, device=device, dtype=torch.bool)
    for i in range(n_x):
        allow[i, : i + 1] = True
    for s in range(n_steps):
        for slot in range(k):
            q = n_x + s * k + slot
            allow[q, :n_x] = True
            allow[q, n_x : n_x + s * k] = True
            allow[q, n_x + s * k : n_x + s * k + slot + 1] = True
    draft0 = n_x + n_committed
    for slot in range(n_draft):
        q = draft0 + slot
        allow[q, :n_x] = True
        allow[q, n_x:draft0] = True
        allow[q, draft0 : draft0 + slot + 1] = True
    additive = torch.zeros(length, length, device=device, dtype=dtype)
    additive = additive.masked_fill(~allow, NEG_INF)
    additive = additive.view(1, 1, length, length).expand(batch, 1, length, length).clone()
    if x_keep is not None:
        key_keep = torch.ones(batch, length, device=device, dtype=x_keep.dtype)
        key_keep[:, :n_x] = x_keep
        additive = pad_key_mask(additive, key_keep)
    return additive


def decoder_mask(batch, k, n_text, text_keep, device, dtype):
    length = k + n_text
    allow = torch.zeros(length, length, device=device, dtype=torch.bool)
    for slot in range(k):
        allow[slot, : slot + 1] = True
    for i in range(n_text):
        q = k + i
        allow[q, :k] = True
        allow[q, k : k + i + 1] = True
    additive = torch.zeros(length, length, device=device, dtype=dtype)
    additive = additive.masked_fill(~allow, NEG_INF)
    additive = additive.view(1, 1, length, length).expand(batch, 1, length, length).clone()
    if text_keep is not None:
        key_keep = torch.ones(batch, length, device=device, dtype=text_keep.dtype)
        key_keep[:, k:] = text_keep
        additive = pad_key_mask(additive, key_keep)
    return additive


def readout_mask(batch, n_x, n_latent, n_ans, x_keep, ans_keep, device, dtype):
    length = n_x + n_latent + n_ans
    allow = torch.zeros(length, length, device=device, dtype=torch.bool)
    for i in range(n_x):
        allow[i, : i + 1] = True
    for j in range(n_latent):
        q = n_x + j
        allow[q, :n_x] = True
        allow[q, n_x : n_x + j + 1] = True
    for i in range(n_ans):
        q = n_x + n_latent + i
        allow[q, : n_x + n_latent] = True
        allow[q, n_x + n_latent : n_x + n_latent + i + 1] = True
    additive = torch.zeros(length, length, device=device, dtype=dtype)
    additive = additive.masked_fill(~allow, NEG_INF)
    additive = additive.view(1, 1, length, length).expand(batch, 1, length, length).clone()
    key_keep = torch.ones(batch, length, device=device, dtype=torch.long)
    if x_keep is not None:
        key_keep[:, :n_x] = x_keep
    if ans_keep is not None:
        key_keep[:, n_x + n_latent :] = ans_keep
    return pad_key_mask(additive, key_keep)


def row_delta(delta, batch, device):
    if not torch.is_tensor(delta):
        raise TypeError("delta must be a [B] tensor")
    out = delta.to(device=device, dtype=torch.long).reshape(-1)
    if out.numel() != batch:
        raise ValueError(f"delta has {out.numel()} values for batch {batch}")
    return out


def unpadded_lengths(mask):
    """Per-example unpadded |x| from a right-padded keep mask. Not batch width."""
    if mask is None:
        raise ValueError("keep mask is required for unpadded length")
    return mask.long().sum(dim=-1)
