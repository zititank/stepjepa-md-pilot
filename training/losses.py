"""
Purpose: StepJEPA losses: JEPA, SIGReg, reconstruction, decode, halt, answer, CoT.
Inputs: Predictions, gold slots, and config weights.
Outputs: Scalar losses. MD halves are logs; live JEPA stays 384-d.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


IGNORE_INDEX = -100


def canvas_ce(logits, labels):
    """Mean CE over every canvas position, including trailing pad."""
    vocab = logits.shape[-1]
    return F.cross_entropy(logits.float().reshape(-1, vocab), labels.reshape(-1))


def canvas_ce_rows(logits, labels):
    """Per-example canvas CE. logits [N, L, V], labels [N, L]."""
    vocab = logits.shape[-1]
    n, length, _ = logits.shape
    flat = F.cross_entropy(
        logits.float().reshape(-1, vocab),
        labels.reshape(-1),
        reduction="none",
    )
    return flat.view(n, length).mean(dim=-1)


def next_token_targets(ids, keep, x_lens, ignore_index=IGNORE_INDEX):
    """Shifted CE labels. Prompt tokens and padding are ignore_index.

    ids/keep: [B, T] packed as unpadded prompt x then the scored tail.
    x_lens: per-example prompt length. The first scored label is the first
    tail token, predicted from the last prompt position.
    """
    labels = ids[:, 1:].clone()
    valid = keep[:, 1:].bool()
    labels = labels.masked_fill(~valid, ignore_index)
    if not torch.is_tensor(x_lens):
        x_lens = torch.as_tensor(x_lens, device=ids.device)
    x_lens = x_lens.to(device=ids.device, dtype=torch.long).reshape(-1)
    cut = (x_lens - 1).clamp_min(0)
    pos = torch.arange(labels.shape[1], device=ids.device).unsqueeze(0)
    labels = labels.masked_fill(pos < cut.unsqueeze(1), ignore_index)
    return labels


def token_ce(logits, labels, ignore_index=IGNORE_INDEX):
    """Next-token CE. Positions with ignore_index are not scored."""
    vocab = logits.shape[-1]
    return F.cross_entropy(
        logits.float().reshape(-1, vocab),
        labels.reshape(-1),
        ignore_index=ignore_index,
    )


def jepa_loss(pred, gold):
    """Slot k matches slot k. Gold targets are detached."""
    return F.mse_loss(pred.float(), gold.detach().float())


def jepa_loss_batch(pred, gold, trace_length):
    """Mean over examples of slot MSE on the gold prefix. Gold is detached."""
    pred = pred.float()
    gold = gold.detach().float()
    batch, steps, k, dim = pred.shape
    idx = torch.arange(steps, device=pred.device).view(1, steps)
    valid = idx < trace_length.view(batch, 1)
    sq = (pred - gold).pow(2)
    denom = (trace_length.clamp_min(1) * k * dim).to(dtype=sq.dtype)
    per = (sq * valid[:, :, None, None]).sum(dim=(1, 2, 3)) / denom
    per = torch.where(trace_length > 0, per, torch.zeros_like(per))
    keep = (trace_length > 0).to(dtype=per.dtype)
    n = keep.sum()
    return (per * keep).sum() / n.clamp_min(1.0) * (n > 0).to(dtype=per.dtype)


def sigreg_loss(slots, n_dirs=256, n_grid=17, interval=(-4.0, 4.0)):
    """Epps-Pulley SIGReg on pooled slot vectors. slots [N, d]."""
    if slots.numel() == 0:
        return slots.new_zeros(())
    slots = slots.float()
    n, d = slots.shape
    dirs = torch.randn(d, n_dirs, device=slots.device, dtype=slots.dtype)
    dirs = dirs / dirs.norm(dim=0, keepdim=True).clamp_min(1e-8)
    proj = slots @ dirs  # [N, n_dirs]
    lo, hi = interval
    grid = torch.linspace(lo, hi, n_grid, device=slots.device, dtype=slots.dtype)
    step = (hi - lo) / (n_grid - 1)
    weights = torch.full((n_grid,), step, device=slots.device, dtype=slots.dtype)
    weights[0] *= 0.5
    weights[-1] *= 0.5
    angle = proj[:, :, None] * grid[None, None, :]  # [N, n_dirs, G]
    emp_real = torch.cos(angle).mean(dim=0)
    emp_imag = torch.sin(angle).mean(dim=0)
    gauss = torch.exp(-0.5 * grid * grid)  # [G]
    err = (emp_real - gauss[None, :]) ** 2 + emp_imag ** 2
    weighted = err * gauss[None, :] * weights[None, :]
    return weighted.sum(dim=-1).mean()


def halt_loss(p_done, trace_length):
    """p_done [B, T], trace_length [B]. Label 1 only on the last gold step."""
    p_done = p_done.float()
    batch, steps = p_done.shape
    idx = torch.arange(steps, device=p_done.device).view(1, steps)
    t_len = trace_length.view(batch, 1)
    valid = idx < t_len
    target = (idx == (t_len - 1)).to(dtype=p_done.dtype)
    pred = p_done.clamp(1e-6, 1 - 1e-6)
    bce = F.binary_cross_entropy(pred, target, reduction="none")
    denom = t_len.clamp_min(1).to(dtype=p_done.dtype).view(batch)
    per = (bce * valid.to(dtype=p_done.dtype)).sum(dim=-1) / denom
    keep = (trace_length > 0).to(dtype=p_done.dtype)
    n = keep.sum()
    return (per * keep).sum() / n.clamp_min(1.0) * (n > 0).to(dtype=p_done.dtype)


def lambda_j_at(step, peak, ramp_steps, arm, lambda_j_B=0.0):
    if arm == "B":
        return float(lambda_j_B)
    if ramp_steps <= 0:
        return float(peak)
    return float(peak) * min(1.0, step / float(ramp_steps))
