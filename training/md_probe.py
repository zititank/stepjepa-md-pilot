"""
Purpose: Start-of-job encoder activation stats for concat and vanilla K=4.
Inputs: A freshly built model and one batch.
Outputs: activation_stats.json.
"""

from __future__ import annotations

import torch

from load_config import md_mode
from training.trainer import collate_stepjepa, to_device_batch


def tensor_stats(tensor):
    x = tensor.detach().float().reshape(-1)
    return {
        "shape": [int(v) for v in tensor.shape],
        "mean": float(x.mean()),
        "std": float(x.std(unbiased=False)),
        "min": float(x.min()),
        "max": float(x.max()),
    }


def record_encoder_stats(model, cfg, records, device, n=32):
    """One no-grad probe. Concat records per-depth LN and squeeze stats."""
    if len(records) < 1:
        raise RuntimeError("encoder probe needs at least one pretok row")
    probe = records[: min(int(n), len(records))]
    raw = collate_stepjepa(probe, model, cfg)
    batch = to_device_batch(raw, device)
    ids, mask = batch["s0_ids"], batch["s0_mask"]
    was_training = model.training
    model.eval()
    payload = {
        "K": int(model.K),
        "md_mode": md_mode(cfg),
        "md_layers": list(cfg["md"]["layers"]),
        "md_fuse_present": model.heads.md_fuse is not None,
        "probe_batch": int(ids.shape[0]),
        "note": (
            "One-shot encoder probe at job start. Not a training curve. "
            "Short 3000-update pilot, not a finished full training run. Gate shapes did not include these stats."
        ),
    }
    try:
        with torch.no_grad():
            fused = model.encoder.forward(ids, mask)
            payload["encoder_out"] = tensor_stats(fused)
            if md_mode(cfg) == "concat":
                from model.modules import cached_arange, encoder_mask

                embeds = model.backbone.embed_tokens(ids) + model.heads.roles.step
                length = ids.shape[1]
                pos = cached_arange(length, ids.device).unsqueeze(0).expand(ids.shape[0], -1)
                add = encoder_mask(ids.shape[0], length, mask, ids.device, embeds.dtype)
                ell, last = model.heads.md_layers
                _final, taps = model.backbone.forward_hidden(
                    embeds, add, pos, disable_dropout=True, tap_layers=(ell, last)
                )
                z_ell = model.encoder._pool(taps[ell], mask)
                z_last = model.encoder._pool(taps[last], mask)
                squeeze_ell = model.heads.md_fuse.squeeze(z_ell)
                squeeze_last = model.heads.md_fuse.squeeze(z_last)
                payload["Z_ell_ln"] = tensor_stats(z_ell)
                payload["Z_last_ln"] = tensor_stats(z_last)
                payload["squeeze_ell"] = tensor_stats(squeeze_ell)
                payload["squeeze_L"] = tensor_stats(squeeze_last)
                payload["fused_384"] = tensor_stats(fused)
                payload["per_depth_ln"] = True
            else:
                payload["final_pool_384"] = tensor_stats(fused)
                payload["per_depth_ln"] = False
    finally:
        model.train(was_training)
    return payload
