"""
Purpose: Frozen concat fusion-scale diagnostic. Does not retrain. Not Table 14.
Inputs: Local concat 3K checkpoint and pretok val. CPU is enough. Does not download.
Outputs: runs/k4_3k_fusion_scale/summary.json with token RMS, pooling entropy, and ell-norm sensitivity.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_CFG = "configs/concat_k4_3k.yaml"
DEFAULT_CKPT = "runs/md_concat_k4_3k/A/0/checkpoint_last.pt"
DEFAULT_OUT = "runs/k4_3k_fusion_scale"
PANEL_N = 16


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def token_rms(hidden, mask):
    valid = mask.bool()
    vals = hidden.float().pow(2).mean(dim=-1).sqrt()
    picked = vals[valid]
    return [float(v) for v in picked.reshape(-1).tolist()]


def pool_with_weights(encoder, hidden, step_mask):
    import torch
    import torch.nn.functional as F

    batch, length, dim = hidden.shape
    queries = encoder.heads.pool_queries
    scores = torch.matmul(hidden, queries.transpose(0, 1)) / math.sqrt(dim)
    scores = scores.transpose(1, 2)
    scores = scores.masked_fill(step_mask[:, None, :] == 0, -1e9)
    weights = F.softmax(scores, dim=-1)
    pooled = torch.matmul(weights, hidden)
    normed = F.layer_norm(pooled, (dim,), eps=encoder.heads.pool_ln_eps)
    return normed, weights


def attention_entropy(weights, mask):
    valid = mask.bool()
    ents = []
    norms = []
    for b in range(weights.shape[0]):
        n = int(valid[b].sum().item())
        if n <= 1:
            continue
        p = weights[b, :, valid[b]].clamp_min(1e-12)
        h = -(p * p.log()).sum(dim=-1)
        ents.extend(float(v) for v in h.tolist())
        norms.extend(float(v) / math.log(n) for v in h.tolist())
    return ents, norms


def token_layernorm(hidden, eps):
    import torch.nn.functional as F

    return F.layer_norm(hidden, (hidden.shape[-1],), eps=eps)


def summarize_pair(a, b):
    import torch

    delta = (a.float() - b.float()).reshape(a.shape[0], -1)
    cosine = torch.nn.functional.cosine_similarity(
        a.float().reshape(a.shape[0], -1),
        b.float().reshape(b.shape[0], -1),
        dim=-1,
    )
    return {
        "mean_l2": float(delta.norm(dim=-1).mean().item()),
        "mean_cosine": float(cosine.mean().item()),
        "mean_abs": float((a.float() - b.float()).abs().mean().item()),
    }


def canvas_batch(row, model, cfg, device):
    from training.trainer import collate_stepjepa, to_device_batch

    raw = collate_stepjepa([row], model, cfg)
    batch = to_device_batch(raw, device)
    canvases = [(batch["s0_ids"], batch["s0_mask"])]
    t_len = int(batch["trace_length"][0].item())
    for t in range(t_len):
        canvases.append((batch["step_ids"][:, t], batch["step_mask"][:, t]))
    return canvases


def tap_hidden(model, step_ids, step_mask):
    from model.modules import cached_arange, encoder_mask

    embeds = model.backbone.embed_tokens(step_ids) + model.heads.roles.step
    length = step_ids.shape[1]
    pos = cached_arange(length, step_ids.device).unsqueeze(0).expand(step_ids.shape[0], -1)
    add = encoder_mask(step_ids.shape[0], length, step_mask, step_ids.device, embeds.dtype)
    ell, last = model.heads.md_layers
    _final, taps = model.backbone.forward_hidden(
        embeds, add, pos, disable_dropout=True, tap_layers=(ell, last)
    )
    return taps[ell], taps[last]


def run_panel(model, cfg, rows, device):
    import torch

    ln_f = model.backbone.gpt.transformer.ln_f
    eps = float(model.heads.pool_ln_eps)
    ell_rms, last_rms = [], []
    ell_h, last_h, ell_hn, last_hn = [], [], [], []
    rms_slot, ln_slot, rms_fuse, ln_fuse = [], [], [], []
    n_canvas = 0
    model.eval()
    with torch.no_grad():
        for row in rows:
            for ids, mask in canvas_batch(row, model, cfg, device):
                h_ell, h_last = tap_hidden(model, ids, mask)
                z_ell, w_ell = pool_with_weights(model.encoder, h_ell, mask)
                z_last, w_last = pool_with_weights(model.encoder, h_last, mask)
                fused = model.heads.md_fuse(z_ell, z_last)
                ell_rms.extend(token_rms(h_ell, mask))
                last_rms.extend(token_rms(h_last, mask))
                e, en = attention_entropy(w_ell, mask)
                f, fn = attention_entropy(w_last, mask)
                ell_h.extend(e)
                last_h.extend(f)
                ell_hn.extend(en)
                last_hn.extend(fn)
                h_ell_rms = ln_f(h_ell)
                h_ell_ln = token_layernorm(h_ell, eps)
                z_ell_rms, _ = pool_with_weights(model.encoder, h_ell_rms, mask)
                z_ell_ln, _ = pool_with_weights(model.encoder, h_ell_ln, mask)
                fused_rms = model.heads.md_fuse(z_ell_rms, z_last)
                fused_ln = model.heads.md_fuse(z_ell_ln, z_last)
                rms_slot.append(summarize_pair(z_ell, z_ell_rms))
                ln_slot.append(summarize_pair(z_ell, z_ell_ln))
                rms_fuse.append(summarize_pair(fused, fused_rms))
                ln_fuse.append(summarize_pair(fused, fused_ln))
                n_canvas += 1

    def pack(pairs, key):
        return mean([p[key] for p in pairs])

    return {
        "n_examples": len(rows),
        "n_canvases": n_canvas,
        "n_tokens_ell": len(ell_rms),
        "ell_token_rms_mean": mean(ell_rms),
        "ell_token_rms_median": sorted(ell_rms)[len(ell_rms) // 2] if ell_rms else None,
        "last_token_rms_mean": mean(last_rms),
        "last_token_rms_median": sorted(last_rms)[len(last_rms) // 2] if last_rms else None,
        "ell_attn_entropy_mean": mean(ell_h),
        "last_attn_entropy_mean": mean(last_h),
        "ell_attn_entropy_norm_mean": mean(ell_hn),
        "last_attn_entropy_norm_mean": mean(last_hn),
        "ell_rms_norm_slot_mean_l2": pack(rms_slot, "mean_l2"),
        "ell_rms_norm_slot_mean_cosine": pack(rms_slot, "mean_cosine"),
        "ell_ln_slot_mean_l2": pack(ln_slot, "mean_l2"),
        "ell_ln_slot_mean_cosine": pack(ln_slot, "mean_cosine"),
        "ell_rms_norm_fuse_mean_l2": pack(rms_fuse, "mean_l2"),
        "ell_rms_norm_fuse_mean_cosine": pack(rms_fuse, "mean_cosine"),
        "ell_ln_fuse_mean_l2": pack(ln_fuse, "mean_l2"),
        "ell_ln_fuse_mean_cosine": pack(ln_fuse, "mean_cosine"),
    }


def main():
    parser = argparse.ArgumentParser(description="Frozen concat fusion-scale diagnostic")
    parser.add_argument("--config", default=DEFAULT_CFG)
    parser.add_argument("--ckpt", default=DEFAULT_CKPT)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--n", type=int, default=PANEL_N)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    import torch

    from data.pretokenize import load_cache
    from load_config import load_config
    from probes.k4_3k import build_loaded_model

    cfg_path = Path(args.config)
    if not cfg_path.is_file():
        cfg_path = ROOT / args.config
    ckpt = Path(args.ckpt)
    if not ckpt.is_file():
        ckpt = ROOT / args.ckpt
    cache = ROOT / "data" / "cache" / "validation.jsonl"
    if not ckpt.is_file():
        raise SystemExit(f"checkpoint is not local: {ckpt}. Do not download for this diagnostic.")
    if not cache.is_file():
        raise SystemExit(f"pretok val is not local: {cache}")

    cfg = load_config(cfg_path)
    cfg["runtime"] = dict(cfg.get("runtime") or {})
    cfg["runtime"]["activation_checkpoint"] = False
    device = torch.device(args.device)
    model, _opt, _payload = build_loaded_model(cfg, ckpt, device, weights_only=True)
    rows = load_cache(cache)[: max(1, int(args.n))]
    summary = run_panel(model, cfg, rows, device)
    summary.update(
        {
            "status": "ok",
            "not_table_14": True,
            "diagnostic": True,
            "device": str(device),
            "ckpt": str(ckpt),
            "note": (
                "Frozen concat 3K encoder. Layer 3 is the residual before ln_f. "
                "Layer 8 is after ln_f. Pooling scores use those raw taps. "
                "Post-pool LN does not change the attention distribution. "
                "Sensitivity applies token-level ln_f RMSNorm or parameter-free LN "
                "to the ell tap before pooling. Architecture is unchanged."
            ),
        }
    )
    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    path = out / "summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
