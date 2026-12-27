"""
Purpose: Shared probe reductions. Covariance rank, not evaluate.effective_rank.
Inputs: Feature matrices.
Outputs: MSE, NMSE, rank, CKA, CCA.
"""

from __future__ import annotations

import math
import random

import torch

EPS = 1e-8


def pack_valid_steps(tensor, trace_length):
    """Pack [B, T, K, d] gold-step slots. Skip t >= trace_length. Example-major."""
    tensor = tensor.float()
    batch, steps, k, dim = tensor.shape
    idx = torch.arange(steps, device=tensor.device).view(1, steps)
    valid = idx < trace_length.view(batch, 1)
    keep = valid.unsqueeze(-1).expand(batch, steps, k).reshape(-1)
    return tensor.reshape(-1, dim)[keep]


def pack_with_s0(gold, trace_length):
    """Pack [B, T+1, K, d] including s0. gold_index 0 is always kept."""
    gold = gold.float()
    batch, t1, k, dim = gold.shape
    steps = t1 - 1
    idx = torch.arange(steps, device=gold.device).view(1, steps)
    step_valid = idx < trace_length.view(batch, 1)
    s0_keep = torch.ones(batch, 1, k, device=gold.device, dtype=torch.bool)
    step_keep = step_valid.unsqueeze(-1).expand(batch, steps, k)
    keep = torch.cat([s0_keep, step_keep], dim=1).reshape(-1)
    return gold.reshape(-1, dim)[keep]


def mean_mse_batch(pred, gold, trace_length):
    """Mean over examples of slot MSE on the gold prefix. Matches jepa_loss_batch."""
    from training.losses import jepa_loss_batch

    return jepa_loss_batch(pred, gold, trace_length)


def mean_mse_packed(pred, target):
    pred = pred.float()
    target = target.float()
    if pred.numel() == 0:
        return pred.new_zeros(())
    return (pred - target).pow(2).mean()


def feature_variance(rows):
    rows = rows.float()
    if rows.shape[0] == 0:
        return rows.new_zeros(rows.shape[-1])
    return rows.var(dim=0, unbiased=False)


def target_variance(rows):
    """Mean of per-feature variances. unbiased=False. Matches mean-MSE."""
    return feature_variance(rows).mean()


def example_feature_variance_sum(steps, trace_length):
    """Sum over examples of per-example per-feature variance on the gold prefix.

    `jepa_loss_batch` is a mean over examples of within-example MSE. Pair NMSE
    with the same reduction: mean over examples of within-example feature variance.
    """
    steps = steps.float()
    dim = int(steps.shape[-1])
    total = steps.new_zeros(dim)
    n = 0
    for b in range(steps.shape[0]):
        t_len = int(trace_length[b].item())
        if t_len <= 0:
            continue
        rows = steps[b, :t_len].reshape(-1, dim)
        total = total + rows.var(dim=0, unbiased=False)
        n += 1
    return total, n


def nmse(mse, variance, eps=EPS):
    return mse / (variance + eps)


def rms(rows):
    rows = rows.float()
    if rows.numel() == 0:
        return rows.new_zeros(())
    return rows.pow(2).mean().sqrt()


def slot_cosine_mean(pred, target):
    pred = pred.float()
    target = target.float()
    if pred.shape[0] == 0:
        return pred.new_zeros(())
    return torch.nn.functional.cosine_similarity(pred, target, dim=-1).mean()


def global_cosine(pred, target):
    pred = pred.float().reshape(-1)
    target = target.float().reshape(-1)
    if pred.numel() == 0:
        return pred.new_zeros(())
    return torch.nn.functional.cosine_similarity(pred.unsqueeze(0), target.unsqueeze(0)).squeeze(0)


def covariance_eigh(rows):
    """Column-centered covariance eigenvalues, clamped at 0. Plan B contract."""
    rows = rows.float()
    m, dim = rows.shape
    if m == 0:
        return rows.new_zeros(dim)
    centered = rows - rows.mean(dim=0, keepdim=True)
    cov = (centered.T @ centered) / max(m - 1, 1)
    evals = torch.linalg.eigvalsh(cov)
    return evals.clamp_min(0)


def effective_rank_from_eigs(evals):
    """r_eff = exp(-sum p log p) with p_i = lambda_i / sum lambda. Skip p=0."""
    evals = evals.float().clamp_min(0)
    total = float(evals.sum().item())
    if total <= 0:
        return 0.0
    probs = evals / evals.sum()
    entropy = 0.0
    for p in probs.tolist():
        if p > 0:
            entropy -= p * math.log(p)
    return math.exp(entropy)


def participation_ratio(evals):
    evals = evals.float().clamp_min(0)
    denom = float((evals * evals).sum().item())
    if denom <= 0:
        return 0.0
    total = float(evals.sum().item())
    return (total * total) / denom


def svd_spectrum_uncentered(rows):
    rows = rows.float()
    if rows.numel() == 0:
        return rows.new_zeros(0)
    return torch.linalg.svdvals(rows)


def linear_cka(x, y, eps=EPS):
    """Linear CKA on column-centered features."""
    x = x.float()
    y = y.float()
    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)
    xtx = x.T @ x
    yty = y.T @ y
    ytx = y.T @ x
    hsic = (ytx * ytx).sum()
    denom = (xtx * xtx).sum().sqrt() * (yty * yty).sum().sqrt()
    return hsic / denom.clamp_min(eps)


def _invsqrt_psd(cov, eps=EPS):
    evals, evecs = torch.linalg.eigh(cov)
    evals = evals.clamp_min(eps)
    return (evecs * evals.rsqrt()) @ evecs.T


def canonical_correlations(x, y, eps=EPS):
    """Canonical correlations of column-centered X and Y. Returns the vector."""
    x = x.float()
    y = y.float()
    n = x.shape[0]
    x = x - x.mean(dim=0, keepdim=True)
    y = y - y.mean(dim=0, keepdim=True)
    denom = max(n - 1, 1)
    cxx = (x.T @ x) / denom
    cyy = (y.T @ y) / denom
    cxy = (x.T @ y) / denom
    eye_x = torch.eye(cxx.shape[0], device=cxx.device, dtype=cxx.dtype)
    eye_y = torch.eye(cyy.shape[0], device=cyy.device, dtype=cyy.dtype)
    wx = _invsqrt_psd(cxx + eps * eye_x, eps=eps)
    wy = _invsqrt_psd(cyy + eps * eye_y, eps=eps)
    mapped = wx @ cxy @ wy
    corr = torch.linalg.svdvals(mapped)
    return corr.clamp(0, 1)


def length_bucketed_derangement(ids, lengths, seed=0):
    """Example-level shuffle inside each trace_length bucket. No fixed points.

    Plan: permute IDs with random.Random(seed + trace_length), rotate by 1 if
    any fixed point remains. If a rotate still leaves a fixed point, keep
    rotating; a cycle of the original order is the last fallback for n>=2.
    """
    buckets = {}
    for idx, (example_id, length) in enumerate(zip(ids, lengths)):
        buckets.setdefault(int(length), []).append((idx, example_id))
    mapping = {}
    per_length = {}
    n_skipped = 0
    for length, items in sorted(buckets.items()):
        if len(items) < 2:
            n_skipped += len(items)
            per_length[str(length)] = {
                "ids": [item[1] for item in items],
                "perm_ids": [item[1] for item in items],
                "skipped": True,
            }
            continue
        src_ids = [item[1] for item in items]
        order = list(range(len(items)))
        rng = random.Random(int(seed) + int(length))
        rng.shuffle(order)
        if any(order[i] == i for i in range(len(order))):
            order = order[1:] + order[:1]
        if any(order[i] == i for i in range(len(order))):
            for _ in range(len(order)):
                order = order[1:] + order[:1]
                if not any(order[i] == i for i in range(len(order))):
                    break
        if any(order[i] == i for i in range(len(order))):
            order = list(range(1, len(order))) + [0]
        if any(order[i] == i for i in range(len(order))):
            raise RuntimeError(f"derangement failed for trace_length {length}")
        perm_ids = [src_ids[j] for j in order]
        for src, dst in zip(src_ids, perm_ids):
            mapping[src] = dst
        per_length[str(length)] = {
            "ids": src_ids,
            "perm_ids": perm_ids,
            "skipped": False,
        }
    return {
        "seed": int(seed),
        "mapping": mapping,
        "per_trace_length": per_length,
        "n_skipped": int(n_skipped),
        "no_fixed_points": all(
            mapping.get(example_id, example_id) != example_id for example_id in mapping
        ),
    }


def branch_metrics(pred_rows, target_rows, half_width, eps=EPS):
    """A reductions on packed valid gold-step rows."""
    pred_rows = pred_rows.float()
    target_rows = target_rows.float()
    mse = mean_mse_packed(pred_rows, target_rows)
    var = target_variance(target_rows)
    pred_eigs = covariance_eigh(pred_rows)
    tgt_eigs = covariance_eigh(target_rows)
    return {
        "mse": float(mse.item()) if torch.is_tensor(mse) else float(mse),
        "target_variance": float(var.item()) if torch.is_tensor(var) else float(var),
        "nmse": float(nmse(mse, var, eps=eps).item()),
        "target_rms": float(rms(target_rows).item()),
        "pred_rms": float(rms(pred_rows).item()),
        "pred_target_cosine_slot_mean": float(slot_cosine_mean(pred_rows, target_rows).item()),
        "pred_target_cosine_global": float(global_cosine(pred_rows, target_rows).item()),
        "target_feature_variance": [float(v) for v in feature_variance(target_rows).tolist()],
        "pred_feature_variance": [float(v) for v in feature_variance(pred_rows).tolist()],
        "target_effective_rank": effective_rank_from_eigs(tgt_eigs),
        "pred_effective_rank": effective_rank_from_eigs(pred_eigs),
        "target_participation_ratio": participation_ratio(tgt_eigs),
        "pred_participation_ratio": participation_ratio(pred_eigs),
        "n_slots": int(pred_rows.shape[0]),
        "half_width": int(half_width),
    }


def geometry_block(rows):
    rows = rows.float()
    evals = covariance_eigh(rows)
    spectrum = svd_spectrum_uncentered(rows)
    return {
        "covariance_eigenvalues": [float(v) for v in evals.tolist()],
        "effective_rank": effective_rank_from_eigs(evals),
        "participation_ratio": participation_ratio(evals),
        "svd_spectrum_uncentered": [float(v) for v in spectrum.tolist()],
        "n": int(rows.shape[0]),
        "width": int(rows.shape[-1]) if rows.ndim == 2 else 0,
    }


def nmse_invariance(pred, target, eps=EPS):
    """Mean and sum reductions give the same NMSE when V uses the same reduction."""
    pred = pred.float()
    target = target.float()
    err2 = (pred - target).pow(2)
    var = target.var(dim=0, unbiased=False)
    mse_mean = err2.mean()
    v_mean = var.mean()
    nmse_mean = mse_mean / (v_mean + eps)
    mse_sum = err2.sum()
    v_sum = var.sum() * target.shape[0]
    nmse_sum = mse_sum / (v_sum + eps)
    return float(nmse_mean.item()), float(nmse_sum.item())
