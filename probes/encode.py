"""
Purpose: Concat tap extract and counterfactual fuse. Does not edit Encoder.forward.
Inputs: A loaded concat model and token canvases.
Outputs: Layer-3, layer-8, and fused slot tensors.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch

from model.modules import cached_arange, encoder_mask


def _require_concat_fuse(model):
    if model.heads.md_fuse is None:
        raise RuntimeError("concat taps require heads.md_fuse")
    if model.heads.md_mode not in ("concat", "duplicate_final"):
        raise RuntimeError(f"concat taps need md.mode concat, got {model.heads.md_mode}")


def concat_taps(model, step_ids, step_mask):
    """Pool layer ell (raw residual) and L (after ln_f), squeeze, fuse.

    Same tap pattern as training.md_probe.record_encoder_stats.
    """
    _require_concat_fuse(model)
    embeds = model.backbone.embed_tokens(step_ids) + model.heads.roles.step
    length = step_ids.shape[1]
    pos = cached_arange(length, step_ids.device).unsqueeze(0).expand(step_ids.shape[0], -1)
    add = encoder_mask(step_ids.shape[0], length, step_mask, step_ids.device, embeds.dtype)
    ell, last = model.heads.md_layers
    _final, taps = model.backbone.forward_hidden(
        embeds, add, pos, disable_dropout=True, tap_layers=(ell, last)
    )
    z_ell = model.encoder._pool(taps[ell], step_mask)
    z_last = model.encoder._pool(taps[last], step_mask)
    squeeze_ell = model.heads.md_fuse.squeeze(z_ell)
    squeeze_last = model.heads.md_fuse.squeeze(z_last)
    fused = model.heads.md_fuse(z_ell, z_last)
    return {
        "z_ell": z_ell,
        "z_last": z_last,
        "squeeze_ell": squeeze_ell,
        "squeeze_L": squeeze_last,
        "fused": fused,
    }


def fuse_pooled(model, left, right):
    _require_concat_fuse(model)
    return model.heads.md_fuse(left, right)


@contextmanager
def duplicate_final_mode(model):
    """Temporarily use the existing Encoder.forward duplicate_final branch."""
    prev = model.heads.md_mode
    model.heads.md_mode = "duplicate_final"
    try:
        yield model
    finally:
        model.heads.md_mode = prev


def duplicate_final_forward(model, step_ids, step_mask):
    with duplicate_final_mode(model):
        return model.encoder.forward(step_ids, step_mask)


def shuffled_fuse(model, z_ell_donor, z_last_host):
    """Pair donor intermediate pooled states with host final pooled states."""
    return fuse_pooled(model, z_ell_donor, z_last_host)


def _gather_valid_encode(model, s0_ids, s0_mask, step_ids, step_mask, trace_length, encode_fn):
    """Mirror StepJEPA.encode_steps gather, but call encode_fn(ids, mask)."""
    batch, max_t, length = step_ids.shape
    z0 = encode_fn(s0_ids, s0_mask)
    gold = z0.new_zeros(batch, max_t + 1, model.K, z0.shape[-1])
    gold[:, 0] = z0
    if max_t == 0:
        return gold
    step_idx = torch.arange(max_t, device=step_ids.device).view(1, max_t)
    valid = step_idx < trace_length.view(batch, 1)
    flat_valid = valid.reshape(-1)
    idx = flat_valid.nonzero(as_tuple=False).view(-1)
    if idx.numel() == 0:
        return gold
    flat_ids = step_ids.reshape(batch * max_t, length)
    flat_mask = step_mask.reshape(batch * max_t, length)
    zt = encode_fn(flat_ids.index_select(0, idx), flat_mask.index_select(0, idx))
    packed = gold.new_zeros(batch * max_t, model.K, z0.shape[-1])
    packed = packed.index_copy(0, idx, zt)
    gold[:, 1:] = packed.view(batch, max_t, model.K, -1)
    return gold


def encode_steps_fused(model, batch):
    return _gather_valid_encode(
        model,
        batch["s0_ids"],
        batch["s0_mask"],
        batch["step_ids"],
        batch["step_mask"],
        batch["trace_length"],
        model.encoder.forward,
    )


def encode_steps_duplicate_final(model, batch):
    with duplicate_final_mode(model):
        return encode_steps_fused(model, batch)


def encode_steps_taps(model, batch):
    """Gold concat taps [B, T+1, K, *] including s0. Padded steps stay zero."""
    _require_concat_fuse(model)
    s0_ids, s0_mask = batch["s0_ids"], batch["s0_mask"]
    step_ids, step_mask = batch["step_ids"], batch["step_mask"]
    trace_length = batch["trace_length"]
    batch_n, max_t, length = step_ids.shape
    s0 = concat_taps(model, s0_ids, s0_mask)
    half = s0["squeeze_ell"].shape[-1]
    width = s0["fused"].shape[-1]
    pooled = s0["z_ell"].shape[-1]

    def zeros_like_gold(dim):
        return s0["fused"].new_zeros(batch_n, max_t + 1, model.K, dim)

    out = {
        "z_ell": zeros_like_gold(pooled),
        "z_last": zeros_like_gold(pooled),
        "squeeze_ell": zeros_like_gold(half),
        "squeeze_L": zeros_like_gold(half),
        "fused": zeros_like_gold(width),
    }
    for key in out:
        out[key][:, 0] = s0[key]
    if max_t == 0:
        return out
    step_idx = torch.arange(max_t, device=step_ids.device).view(1, max_t)
    valid = step_idx < trace_length.view(batch_n, 1)
    idx = valid.reshape(-1).nonzero(as_tuple=False).view(-1)
    if idx.numel() == 0:
        return out
    flat_ids = step_ids.reshape(batch_n * max_t, length)
    flat_mask = step_mask.reshape(batch_n * max_t, length)
    taps = concat_taps(model, flat_ids.index_select(0, idx), flat_mask.index_select(0, idx))
    for key in out:
        packed = out[key].new_zeros(batch_n * max_t, model.K, out[key].shape[-1])
        packed = packed.index_copy(0, idx, taps[key])
        out[key][:, 1:] = packed.view(batch_n, max_t, model.K, -1)
    return out


@contextmanager
def patched_s0_encoder(model, z0):
    """Force encoder.forward to return a prepared z0. Used by C EM."""
    orig = model.encoder.forward

    def wrapped(step_ids, step_mask):
        if z0.shape[0] != step_ids.shape[0]:
            return orig(step_ids, step_mask)
        return z0.to(device=step_ids.device, dtype=z0.dtype)

    model.encoder.forward = wrapped
    try:
        yield model
    finally:
        model.encoder.forward = orig
