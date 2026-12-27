"""
Purpose: Shared train helpers: seed, model build, param groups, tiny CPU smoke.
Inputs: Config, records, arm, seed.
Outputs: A StepJEPA model and optional smoke metrics.
"""

from __future__ import annotations

import math
import random
import time
from pathlib import Path

import torch
from torch.optim import AdamW

from data.collator import collate_records
from model.autoreg import AutoregModel
from model.stepjepa import StepJEPA
from training.cadence import should_latent_stats, should_tier1, should_validate
from training.collect import append_train_csv, model_hash, reset_vram
from training.precision import autocast_context, maybe_fused_adamw_kwargs

HEAD_PREFIXES = {
    "W_in": "heads.W_in",
    "W_out": "heads.W_out",
    "role_embeddings": "heads.roles.",
    "pool_queries": "heads.pool_queries",
    "draft_vectors": "heads.draft_vectors",
    "halt_head": "heads.halt.",
    "md_fuse": "heads.md_fuse.",
}


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)


def to_device_batch(raw, device):
    batch = {}
    cuda = str(device).startswith("cuda")
    for key, value in raw.items():
        if key in ("answers", "ids"):
            batch[key] = value
            continue
        tensor = value if torch.is_tensor(value) else torch.as_tensor(value)
        if not tensor.is_contiguous():
            tensor = tensor.contiguous()
        if cuda and tensor.device.type == "cpu":
            if not tensor.is_pinned():
                tensor = tensor.pin_memory()
            batch[key] = tensor.to(device=device, non_blocking=True)
        else:
            batch[key] = tensor.to(device=device)
    return batch


def collate_stepjepa(records, model, cfg):
    return collate_records(
        records,
        model.backbone.tokenize,
        cfg["checkpoint"]["pad_token_id"],
        cfg["canvases"]["L_s"],
        cfg["canvases"]["L_a"],
        cfg["canvases"]["cot_token_cap"],
        eos_id=cfg["checkpoint"]["eos_token_id"],
    )


def _is_head_param(name, cfg):
    for key in cfg["stepjepa"]["head_lr_parameters"]:
        prefix = HEAD_PREFIXES[key]
        if name == prefix or name.startswith(prefix):
            return True
    return False


def param_groups(model, cfg, arm):
    lr = cfg["optimizer"]["lr"]
    wd = cfg["optimizer"]["weight_decay"]
    lora, heads, rest = [], [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "lora_A" in name or "lora_B" in name:
            lora.append(param)
        elif arm in ("A", "B") and _is_head_param(name, cfg):
            heads.append(param)
        else:
            rest.append(param)
    groups = []
    if lora:
        groups.append({"params": lora, "lr": lr, "base_lr": lr, "weight_decay": wd})
    if heads:
        head_lr = lr * cfg["stepjepa"]["head_lr_multiplier"]
        groups.append(
            {"params": heads, "lr": head_lr, "base_lr": head_lr, "weight_decay": wd}
        )
    if rest:
        groups.append({"params": rest, "lr": lr, "base_lr": lr, "weight_decay": wd})
    if not groups:
        raise RuntimeError("no trainable parameters")
    return groups


def cosine_lr(step, warmup, total):
    if step < warmup:
        return (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1.0 + math.cos(progress * math.pi))


def _scalar(value):
    if hasattr(value, "detach"):
        return float(value.detach().cpu())
    return float(value)


def _scalars(values):
    """Copy logged tensors to host in one transfer."""
    keys = []
    tensors = []
    out = {}
    for key, value in values.items():
        if hasattr(value, "detach"):
            keys.append(key)
            tensors.append(value.detach().reshape(()))
        elif isinstance(value, (int, float)):
            out[key] = float(value)
        else:
            out[key] = value
    if tensors:
        host = torch.stack(tensors).cpu().tolist()
        for key, value in zip(keys, host):
            out[key] = float(value)
    return out


def build_model(cfg, arm, load_pretrained, root):
    if arm in ("A", "B"):
        return StepJEPA(cfg, arm=arm, load_pretrained=load_pretrained, root=root)
    if arm in ("C", "DirectAnswer"):
        return AutoregModel(cfg, arm=arm, load_pretrained=load_pretrained, root=root)
    raise ValueError(f"unknown arm {arm}")


def after_epoch(epoch, model, records, cfg, arm, seed, run_dir, device, split):
    """Normal val + lightweight latent stats every epoch. Full Tier 1 on 1,3,5,7,10."""
    from evaluate import run_tier1, score_records, write_eval_outputs
    from training.cadence import PANEL_N

    result = {"epoch": int(epoch)}
    if should_validate(epoch):
        rows, latent_stats = score_records(
            model, records, cfg, arm, device, split=split, collect_latents=True
        )
        write_eval_outputs(
            run_dir, rows, arm, seed, split, latent_stats if should_latent_stats(epoch) else None
        )
        result["n"] = len(rows)
        result["latent_stats"] = latent_stats
    if should_tier1(epoch):
        panel = records[:PANEL_N]
        result["tier1"] = run_tier1(
            model, panel, cfg, arm, device, run_dir, split=split, panel_target=PANEL_N
        )
    return result


def train_epochs(cfg, seed=0, run_dir=None, root=None, arm="A"):
    if arm != "A":
        raise RuntimeError("epoch training currently launches arm A only")
    from training.epoch_train import run_arm_a_epochs

    return run_arm_a_epochs(cfg, seed=seed, run_dir=run_dir, root=root)


def train_smoke(
    cfg,
    records,
    arm="A",
    seed=0,
    max_steps=2,
    run_dir=None,
    load_pretrained=False,
    root=None,
    device=None,
):
    if max_steps > 2:
        raise ValueError("this MVP trainer smoke allows at most 2 steps")
    set_seed(seed)
    device = device or torch.device("cpu")
    root = Path(root) if root else Path(__file__).resolve().parents[1]
    run_dir = Path(run_dir) if run_dir else root / "runs" / arm / str(seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    csv_path = run_dir / "train_metrics.csv"
    if csv_path.exists():
        csv_path.unlink()

    reset_vram()
    t0 = time.perf_counter()
    model = build_model(cfg, arm, load_pretrained, root).to(device)
    init_hash = model_hash(model)
    model.train()
    optimizer = AdamW(
        param_groups(model, cfg, arm),
        betas=(cfg["optimizer"]["beta1"], cfg["optimizer"]["beta2"]),
        eps=cfg["optimizer"]["epsilon"],
        **maybe_fused_adamw_kwargs(device),
    )
    clip_limit = float(cfg["optimizer"]["grad_clip"])
    from training.schedule import production_total_updates

    recipe_steps = production_total_updates(cfg)
    logged_rows = []
    n_examples = 0
    for step in range(max_steps):
        optimizer.zero_grad()
        if arm in ("A", "B"):
            raw = collate_stepjepa(records, model, cfg)
            batch = to_device_batch(raw, device)
            with autocast_context(device, cfg):
                parts = model.forward_train(batch, step, total_steps=recipe_steps)
            loss = parts["total"]
            logged = _scalars(
                {
                    "total": parts["total"],
                    "jepa": parts["jepa"],
                    "sigreg": parts["sigreg"],
                    "rec": parts["rec"],
                    "pdec": parts["pdec"],
                    "done": parts["done"],
                    "ans": parts["ans"],
                    "cot": parts["cot"],
                    "lambda_j": parts["lambda_j"],
                    "p_ro": parts["p_ro"],
                    "p_ro_realized": parts["p_ro_realized"],
                }
            )
            row = {"step": step + 1, "arm": arm, **logged}
        else:
            packed, keep, x_lens = model.pack(records)
            ids = torch.tensor(packed, device=device)
            keep_t = torch.tensor(keep, device=device)
            with autocast_context(device, cfg):
                raw_loss = model.forward_loss(ids, keep_t, x_lens)
            loss = raw_loss
            row = {
                "step": step + 1,
                "arm": arm,
                "total": _scalar(raw_loss),
                "cot": _scalar(raw_loss) if arm == "C" else "unavailable",
                "ans": _scalar(raw_loss) if arm == "DirectAnswer" else "unavailable",
                "lambda_j": 0.0,
                "p_ro": 0.0,
                "p_ro_realized": 0.0,
            }
        loss.backward()
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                clip_limit,
            )
        )
        lr_scale = cosine_lr(step, cfg["schedule"]["warmup_steps"], max(max_steps, 1))
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * lr_scale
        optimizer.step()
        n_examples += len(records)
        row["lr"] = optimizer.param_groups[0]["lr"]
        row["grad_norm"] = grad_norm
        row["clip_event"] = int(grad_norm > clip_limit)
        row["effective_batch"] = len(records)
        append_train_csv(csv_path, row)
        logged_rows.append(row)
        print(
            "step",
            row["step"],
            "arm",
            arm,
            "total",
            f"{row['total']:.6f}",
            "lambda_j",
            row["lambda_j"],
            "grad_norm",
            f"{grad_norm:.4f}",
            flush=True,
        )
    elapsed = time.perf_counter() - t0
    info = {
        "init_hash": init_hash,
        "elapsed_s": elapsed,
        "throughput": (n_examples / elapsed) if elapsed else 0.0,
        "n_examples": n_examples,
        "csv_path": str(csv_path),
        "device": str(device),
    }
    return model, logged_rows, info
