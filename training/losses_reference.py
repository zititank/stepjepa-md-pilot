"""
Purpose: Reference loss reductions for equivalence tests.
Inputs: Same tensors as training/losses.py.
Outputs: Reference scalar losses.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


IGNORE_INDEX = -100


def canvas_ce(logits, labels):
    """Mean CE over every canvas position, including trailing pad."""
    vocab = logits.shape[-1]
    return F.cross_entropy(logits.reshape(-1, vocab), labels.reshape(-1))


def next_token_targets(ids, keep, x_lens, ignore_index=IGNORE_INDEX):
    """Shifted CE labels. Prompt tokens and padding are ignore_index.

    ids/keep: [B, T] packed as unpadded prompt x then the scored tail.
    x_lens: per-example prompt length. The first scored label is the first
    tail token, predicted from the last prompt position.
    """
    labels = ids[:, 1:].clone()
    valid = keep[:, 1:].bool()
    labels = labels.masked_fill(~valid, ignore_index)
    for b, x_len in enumerate(x_lens):
        cut = max(int(x_len) - 1, 0)
        if cut:
            labels[b, :cut] = ignore_index
    return labels


def token_ce(logits, labels, ignore_index=IGNORE_INDEX):
    """Next-token CE. Positions with ignore_index are not scored."""
    vocab = logits.shape[-1]
    return F.cross_entropy(
        logits.reshape(-1, vocab),
        labels.reshape(-1),
        ignore_index=ignore_index,
    )


def jepa_loss(pred, gold):
    """Slot k matches slot k. Gold targets are detached."""
    return F.mse_loss(pred, gold.detach())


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
    batch, steps = p_done.shape
    losses = []
    for b in range(batch):
        t_len = int(trace_length[b].item())
        if t_len <= 0:
            continue
        target = torch.zeros(t_len, device=p_done.device, dtype=p_done.dtype)
        target[-1] = 1.0
        pred = p_done[b, :t_len].clamp(1e-6, 1 - 1e-6)
        losses.append(F.binary_cross_entropy(pred, target))
    if not losses:
        return p_done.new_zeros(())
    return torch.stack(losses).mean()


def lambda_j_at(step, peak, ramp_steps, arm, lambda_j_B=0.0):
    if arm == "B":
        return float(lambda_j_B)
    if ramp_steps <= 0:
        return float(peak)
    return float(peak) * min(1.0, step / float(ramp_steps))
