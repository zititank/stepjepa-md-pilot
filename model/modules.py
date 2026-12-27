"""
Purpose: StepJEPA pieces beside the shared backbone: pool, halt, masks, role embeddings. MD fuse init restores torch RNG so same-seed later heads match vanilla.
Inputs: Hidden states and config.
Outputs: Pooled slots, halt scores, and attention masks.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from load_config import md_mode
from model.md_jepa import MDFuse

NEG_INF = -1e9
_MASK_CACHE = {}
_POS_CACHE = {}


def _device_key(device):
    device = torch.device(device)
    return (device.type, device.index)


def cached_arange(length, device):
    key = (int(length), _device_key(device))
    hit = _POS_CACHE.get(key)
    if hit is None:
        hit = torch.arange(length, device=device)
        _POS_CACHE[key] = hit
    return hit


def _cached(key, builder):
    hit = _MASK_CACHE.get(key)
    if hit is None:
        hit = builder()
        _MASK_CACHE[key] = hit
    return hit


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
        self.md_mode = md_mode(cfg)
        self.md_layers = list((cfg.get("md") or {}).get("layers") or [3, 8])
        self.latent_d = d
        # Vanilla and MD both keep a 384-d JEPA slot. MD fuse lives only off the off path.
        self.W_in = nn.Linear(d, d, bias=False)
        self.W_out = nn.Linear(d, d, bias=False)
        # Isolate fuse init so shared later heads keep the vanilla RNG stream.
        if self.md_mode == "off":
            self.md_fuse = None
        else:
            rng_state = torch.get_rng_state()
            self.md_fuse = MDFuse(d)
            torch.set_rng_state(rng_state)
        self.roles = RoleEmbeddings(d)
        self.pool_queries = nn.Parameter(torch.randn(k, d) * 0.02)
        self.draft_vectors = nn.Parameter(torch.randn(k, d) * 0.02)
        self.halt = nn.Linear(d, 1)
        self.pool_ln_eps = cfg["stepjepa"]["pool_ln_epsilon"]

    def downstream_slots(self, slots):
        """Decoder/readout slots. Width stays 384 for vanilla and matched-budget MD."""
        if slots.shape[-1] != self.d:
            raise ValueError(f"slot width {slots.shape[-1]} != d={self.d}")
        return slots

    def project_in(self, slots, role):
        if slots.shape[-1] != self.d:
            raise ValueError(f"project_in width {slots.shape[-1]} != {self.d}")
        return self.W_in(slots) + role

    def project_out(self, hidden):
        mapped = self.W_out(hidden)
        return F.layer_norm(mapped, (self.d,), eps=self.pool_ln_eps)

    def pool_halt(self, draft_hidden):
        pooled = draft_hidden.mean(dim=-2)
        return torch.sigmoid(self.halt(pooled)).squeeze(-1)


def causal_mask(length, device, dtype):
    def build():
        mask = torch.zeros(length, length, device=device, dtype=dtype)
        blocked = torch.triu(
            torch.ones(length, length, device=device, dtype=torch.bool), diagonal=1
        )
        return mask.masked_fill(blocked, NEG_INF)

    return _cached(("causal", int(length), _device_key(device), str(dtype)), build)


def pad_key_mask(additive, key_keep):
    blocked = key_keep[:, None, None, :] == 0
    return additive.masked_fill(blocked, NEG_INF)


def encoder_mask(batch, length, key_keep, device, dtype):
    base = causal_mask(length, device, dtype)
    additive = base.view(1, 1, length, length).expand(batch, 1, length, length)
    return pad_key_mask(additive, key_keep)


def _additive_from_allow(allow, batch, dtype):
    additive = torch.zeros(allow.shape, device=allow.device, dtype=dtype)
    additive = additive.masked_fill(~allow, NEG_INF)
    if additive.dim() == 2:
        length = additive.shape[0]
        return additive.view(1, 1, length, length).expand(batch, 1, length, length)
    return additive.unsqueeze(1)


def _expand_cached(base, batch):
    length = base.shape[-1]
    return base.view(1, 1, length, length).expand(batch, 1, length, length)


def predictor_mask(batch, n_x, n_steps, k, x_keep, device, dtype, include_draft=True):
    n_committed = n_steps * k
    n_draft = k if include_draft else 0
    length = n_x + n_committed + n_draft

    def build():
        q = cached_arange(length, device)[:, None]
        key = cached_arange(length, device)[None, :]
        allow = (q < n_x) & (key <= q) & (key < n_x)
        if n_committed:
            lat_q = (q >= n_x) & (q < n_x + n_committed)
            lat_rel = (q - n_x).clamp(min=0)
            step = torch.div(lat_rel, k, rounding_mode="floor")
            slot = lat_rel.remainder(k)
            allow = allow | (lat_q & (key < n_x))
            allow = allow | (lat_q & (key >= n_x) & (key < n_x + step * k))
            cur0 = n_x + step * k
            allow = allow | (lat_q & (key >= cur0) & (key <= cur0 + slot))
        if n_draft:
            draft0 = n_x + n_committed
            d_q = q >= draft0
            d_slot = q - draft0
            allow = allow | (d_q & (key < n_x))
            allow = allow | (d_q & (key >= n_x) & (key < draft0))
            allow = allow | (d_q & (key >= draft0) & (key <= draft0 + d_slot))
        additive = torch.zeros(length, length, device=device, dtype=dtype)
        return additive.masked_fill(~allow, NEG_INF)

    base = _cached(
        (
            "predictor",
            int(n_x),
            int(n_steps),
            int(k),
            bool(include_draft),
            _device_key(device),
            str(dtype),
        ),
        build,
    )
    additive = _expand_cached(base, batch)
    if x_keep is not None:
        key_keep = torch.ones(batch, length, device=device, dtype=x_keep.dtype)
        key_keep[:, :n_x] = x_keep
        additive = pad_key_mask(additive, key_keep)
    return additive


def decoder_mask(batch, k, n_text, text_keep, device, dtype):
    length = k + n_text

    def build():
        q = cached_arange(length, device)[:, None]
        key = cached_arange(length, device)[None, :]
        allow = (q < k) & (key <= q) & (key < k)
        text_q = q >= k
        allow = allow | (text_q & (key < k))
        allow = allow | (text_q & (key >= k) & (key <= q))
        additive = torch.zeros(length, length, device=device, dtype=dtype)
        return additive.masked_fill(~allow, NEG_INF)

    base = _cached(
        ("decoder", int(k), int(n_text), _device_key(device), str(dtype)),
        build,
    )
    additive = _expand_cached(base, batch)
    if text_keep is not None:
        key_keep = torch.ones(batch, length, device=device, dtype=text_keep.dtype)
        key_keep[:, k:] = text_keep
        additive = pad_key_mask(additive, key_keep)
    return additive


def readout_mask(batch, n_x, n_latent, n_ans, x_keep, ans_keep, device, dtype):
    length = n_x + n_latent + n_ans

    def build():
        q = cached_arange(length, device)[:, None]
        key = cached_arange(length, device)[None, :]
        allow = (q < n_x) & (key <= q) & (key < n_x)
        lat_end = n_x + n_latent
        lat_q = (q >= n_x) & (q < lat_end)
        allow = allow | (lat_q & (key < n_x))
        allow = allow | (lat_q & (key >= n_x) & (key <= q))
        ans_q = q >= lat_end
        allow = allow | (ans_q & (key < lat_end))
        allow = allow | (ans_q & (key >= lat_end) & (key <= q))
        additive = torch.zeros(length, length, device=device, dtype=dtype)
        return additive.masked_fill(~allow, NEG_INF)

    base = _cached(
        (
            "readout",
            int(n_x),
            int(n_latent),
            int(n_ans),
            _device_key(device),
            str(dtype),
        ),
        build,
    )
    additive = _expand_cached(base, batch)
    key_keep = torch.ones(batch, length, device=device, dtype=torch.long)
    if x_keep is not None:
        key_keep[:, :n_x] = x_keep
    lat_end = n_x + n_latent
    if ans_keep is not None:
        key_keep[:, lat_end:] = ans_keep
    return pad_key_mask(additive, key_keep)


def readout_mask_varlen(
    batch, n_x, n_latent_pad, n_ans, x_keep, ans_keep, n_lat, device, dtype
):
    """Readout mask with per-example latent length. Padded latent keys stay blocked.

    n_lat: [B] actual latent slot count (trace_length * K). Answer tokens attend
    only to the unpadded prefix, matching a per-example chain slice.
    """
    length = n_x + n_latent_pad + n_ans
    q = cached_arange(length, device)[None, :, None]
    key = cached_arange(length, device)[None, None, :]
    n_lat = n_lat.to(device=device, dtype=torch.long).view(batch, 1, 1)
    lat_end = n_x + n_lat
    allow = (q < n_x) & (key <= q) & (key < n_x)
    lat_q = (q >= n_x) & (q < n_x + n_latent_pad)
    live_lat_q = lat_q & (q < lat_end)
    pad_lat_q = lat_q & (q >= lat_end)
    allow = allow | (live_lat_q & (key < n_x))
    allow = allow | (live_lat_q & (key >= n_x) & (key <= q))
    allow = allow | (pad_lat_q & (key == q))
    ans0 = n_x + n_latent_pad
    ans_q = q >= ans0
    allow = allow | (ans_q & (key < n_x))
    allow = allow | (ans_q & (key >= n_x) & (key < lat_end))
    allow = allow | (ans_q & (key >= ans0) & (key <= q))
    additive = torch.zeros(batch, length, length, device=device, dtype=dtype)
    additive = additive.masked_fill(~allow, NEG_INF).unsqueeze(1)
    key_keep = torch.ones(batch, length, device=device, dtype=torch.long)
    if x_keep is not None:
        key_keep[:, :n_x] = x_keep
    lat_idx = cached_arange(n_latent_pad, device).view(1, -1)
    key_keep[:, n_x : n_x + n_latent_pad] = (lat_idx < n_lat.view(batch, 1)).to(
        dtype=key_keep.dtype
    )
    if ans_keep is not None:
        key_keep[:, ans0:] = ans_keep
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
