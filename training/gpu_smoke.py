"""
Purpose: GPU helpers shared with the 3K pilot: assets, batch plan, VRAM, encoder stats.
Inputs: Config and local weights/tokenizer/parquet.
Outputs: Asset hashes and smoke diagnostics.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import subprocess
import time
from pathlib import Path

import torch
from torch.optim import AdamW

from data.buckets import window_bucket_batches
from data.gsm8k_aug import HUB_ID, HUB_REVISION, load_split
from data.pretokenize import ensure_pretokenized
from training.precision import autocast_context, maybe_fused_adamw_kwargs
from evaluate import run_tier1, score_records, write_eval_outputs
from training.collect import (
    append_train_csv,
    model_hash,
    reset_vram,
    sha256_file,
    vram_fields,
    write_json,
    write_jsonl,
)
from training.schedule import milestone_report, schedule_from_config
from training.trainer import (
    build_model,
    collate_stepjepa,
    cosine_lr,
    param_groups,
    set_seed,
    to_device_batch,
)


def _scalar(value):
    if hasattr(value, "detach"):
        return float(value.detach().cpu())
    return float(value)


def gpu_query():
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return {"status": "unavailable"}
    parts = [p.strip() for p in out.split(",")]
    if len(parts) < 5:
        return {"status": "unavailable", "raw": out}
    payload = {
        "status": "ok",
        "name": parts[0],
        "utilization_gpu": _maybe_float(parts[1]),
        "utilization_memory": _maybe_float(parts[2]),
        "memory_used_mb": _maybe_float(parts[3]),
        "memory_total_mb": _maybe_float(parts[4]),
    }
    if len(parts) > 5:
        payload["power_w"] = _maybe_float(parts[5])
    return payload


def _maybe_float(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return text


def param_counts(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    return {"total": total, "trainable": trainable, "frozen": frozen}


def finite_grads(model):
    bad = []
    n = 0
    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        n += 1
        if not torch.isfinite(param.grad).all():
            bad.append(name)
    return {"n_with_grad": n, "nonfinite": bad, "ok": n > 0 and not bad}


def snapshot_trainable(model):
    packed = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            packed.append((name, param.detach().cpu().clone()))
    return packed


def trainable_changed(before, model):
    after = {name: param.detach().cpu() for name, param in model.named_parameters()}
    changed = 0
    max_delta = 0.0
    for name, tensor in before:
        delta = (after[name] - tensor).abs().max().item()
        if delta > 0:
            changed += 1
            max_delta = max(max_delta, float(delta))
    return {"n_changed": changed, "max_abs_delta": max_delta, "ok": changed > 0}


WEIGHTS_SHA256 = "1d5f22894bd086f1ce7d3d837ecddc15f2a103cae1827f683a7556312aca1808"
TOKENIZER_SHA256 = "bcd04f0eadf90287bd26e1a183ac487d8a141b09b06aecb7725bbdd343640f2e"
DATASET_SHA256 = {
    "train": "3b3e56a4412ec4edf1ac3efe75be5b911428744506529cb97c7f057d0a560e2b",
    "validation": "b1d4694cbc7c4b8cd58d09f1454588dfb9e8565584df27d4d22f16c01efde7ff",
    "test": "53fc5a1bd92fd316a6d7b02a598b2872499c48aa0f32c76eefafe02dc13682ff",
}


def ensure_assets(root, cfg):
    """Require locally staged weights, tokenizer, and parquet. No network."""
    root = Path(root)
    weight_path = root / cfg["paths"]["weights"]
    if not weight_path.is_file():
        raise FileNotFoundError(
            f"weights missing at {weight_path}; stage them from Hugging Face before training"
        )
    weights_sha = sha256_file(weight_path)
    if weights_sha != WEIGHTS_SHA256:
        raise RuntimeError(f"weights SHA256 {weights_sha} != {WEIGHTS_SHA256}")
    data_root = root / "data" / "gsm8k-aug"
    dataset_hashes = {}
    for split in ("train", "validation", "test"):
        path = data_root / "data" / f"{split}-00000-of-00001.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"dataset split missing at {path}")
        digest = sha256_file(path)
        if digest != DATASET_SHA256[split]:
            raise RuntimeError(f"{split} parquet SHA256 {digest} != {DATASET_SHA256[split]}")
        dataset_hashes[split] = digest
    tok = root / cfg["paths"]["tokenizer_dir"] / "tokenizer.json"
    if not tok.is_file():
        raise FileNotFoundError(f"official tokenizer missing at {tok}")
    tok_sha = sha256_file(tok)
    if tok_sha != TOKENIZER_SHA256:
        raise RuntimeError(f"tokenizer SHA256 {tok_sha} != {TOKENIZER_SHA256}")
    return {
        "weights": str(weight_path),
        "weights_sha256": weights_sha,
        "dataset_hub": HUB_ID,
        "dataset_revision": HUB_REVISION,
        "dataset_sha256": dataset_hashes,
        "tokenizer": str(tok),
        "tokenizer_sha256": tok_sha,
        "network": "disabled_during_training",
    }


def shuffled_indices(n, seed):
    order = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(order)
    return order


def take_fitting(records, order, start, count, tokenize, cfg):
    picked = []
    skipped = 0
    idx = start
    while len(picked) < count:
        if idx >= len(order):
            raise RuntimeError("ran out of fitting GSM8k-Aug rows during smoke")
        rec = records[order[idx]]
        idx += 1
        if record_fits(rec, tokenize, cfg):
            picked.append(rec)
        else:
            skipped += 1
    return picked, idx, skipped


def first_fitting(records, count, tokenize, cfg):
    picked = []
    skipped = 0
    for rec in records:
        if record_fits(rec, tokenize, cfg):
            picked.append(rec)
            if len(picked) >= count:
                break
        else:
            skipped += 1
    return picked, skipped


def microbatch_loss(model, records, cfg, arm, device, step, total_steps, p_ro_override=None):
    if arm in ("A", "B"):
        raw = collate_stepjepa(records, model, cfg)
        batch = to_device_batch(raw, device)
        with autocast_context(device, cfg):
            parts = model.forward_train(
                batch, step, total_steps, p_ro_override=p_ro_override
            )
        from training.trainer import _scalars

        logged = {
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
        # MD half diagnostics exist only when md_fuse is present. Vanilla CSV
        # writers ignore extra keys, so the default train contract stays the same.
        for key in ("jepa_ell", "jepa_L", "sigreg_ell", "sigreg_L"):
            if key in parts:
                logged[key] = parts[key]
        row = _scalars(logged)
        return parts["total"], row
    packed, keep, x_lens = model.pack(records)
    ids = torch.tensor(packed, device=device)
    keep_t = torch.tensor(keep, device=device)
    with autocast_context(device, cfg):
        loss = model.forward_loss(ids, keep_t, x_lens)
    row = {
        "total": _scalar(loss),
        "cot": _scalar(loss) if arm == "C" else "unavailable",
        "ans": _scalar(loss) if arm == "DirectAnswer" else "unavailable",
        "lambda_j": 0.0,
        "p_ro": 0.0,
        "p_ro_realized": 0.0,
    }
    return loss, row


def average_rows(rows):
    keys = [
        "total",
        "jepa",
        "sigreg",
        "rec",
        "pdec",
        "done",
        "ans",
        "cot",
        "lambda_j",
        "p_ro",
        "p_ro_realized",
    ]
    out = {}
    for key in keys:
        vals = [row[key] for row in rows if isinstance(row.get(key), (int, float))]
        out[key] = (sum(vals) / len(vals)) if vals else "unavailable"
    return out


def smoke_batch_plan(cfg, arm):
    """Keep effective batch 128. Cap physical microbatch at 32 for SIGReg."""
    effective = int(cfg["optimizer"]["effective_batch"])
    micro = int(cfg["optimizer"]["microbatch"])
    accum = int(cfg["optimizer"]["grad_accumulation"])
    cap = int((cfg.get("runtime") or {}).get("microbatch_cap", 32))
    if micro > cap:
        raise RuntimeError(
            f"microbatch {micro} exceeds cap {cap}; SIGReg statistics are physical-batch-dependent"
        )
    if micro * accum != effective:
        raise RuntimeError("microbatch * accum must equal effective batch 128")
    note = (
        f"config microbatch {micro} x accum {accum} = {effective}; "
        "GPU fit at 32 was measured on later CUDA runs, including the concat "
        "K=4 50-update gate on RTX 5090 (peak reserved 21.132 GiB)"
    )
    del arm
    return micro, accum, effective, note


def bringup(model, records, cfg, arm, device, run_dir, total_steps):
    model.train()
    optimizer = AdamW(
        param_groups(model, cfg, arm),
        betas=(cfg["optimizer"]["beta1"], cfg["optimizer"]["beta2"]),
        eps=cfg["optimizer"]["epsilon"],
        **maybe_fused_adamw_kwargs(device),
    )
    micro = records
    reset_vram()
    before = snapshot_trainable(model)
    optimizer.zero_grad()
    loss, row = microbatch_loss(model, micro, cfg, arm, device, 0, total_steps)
    if not torch.isfinite(loss):
        raise RuntimeError(f"non-finite bring-up loss {loss}")
    loss.backward()
    grads = finite_grads(model)
    if not grads["ok"]:
        raise RuntimeError(f"non-finite or missing gradients: {grads}")
    torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad],
        float(cfg["optimizer"]["grad_clip"]),
    )
    optimizer.step()
    changed = trainable_changed(before, model)
    if not changed["ok"]:
        raise RuntimeError("optimizer step did not change trainable weights")
    payload = {
        "loss": row,
        "grads": grads,
        "optimizer_update": changed,
        "vram": vram_fields(),
        "gpu": gpu_query(),
        "microbatch": len(micro),
    }
    write_json(Path(run_dir) / "bringup.json", payload)
    print(
        "bringup",
        arm,
        "loss",
        f"{row['total']:.6f}",
        "grads",
        grads["n_with_grad"],
        "vram",
        payload["vram"],
        flush=True,
    )
    return payload, optimizer


def train_steps(
    model,
    optimizer,
    train_records,
    cfg,
    arm,
    seed,
    max_steps,
    device,
    run_dir,
    total_steps,
):
    micro_n, accum, effective, batch_note = smoke_batch_plan(cfg, arm)
    print("batch", arm, "micro", micro_n, "accum", accum, "effective", effective, batch_note, flush=True)
    runtime = cfg.get("runtime") or {}
    flush_every = int(runtime.get("csv_flush_every", 20))
    skipped = 0
    if runtime.get("length_bucket", False):
        microbatches = window_bucket_batches(train_records, micro_n, seed)
    else:
        order = shuffled_indices(len(train_records), seed)
        microbatches = [
            [train_records[i] for i in order[j : j + micro_n]]
            for j in range(0, len(order) - micro_n + 1, micro_n)
        ]
    need = max_steps * accum
    if len(microbatches) < need:
        raise RuntimeError(
            f"need {need} microbatches, have {len(microbatches)} after length bucketing"
        )
    csv_path = Path(run_dir) / "train_metrics.csv"
    if csv_path.exists():
        csv_path.unlink()
    gpu_path = Path(run_dir) / "gpu_util.jsonl"
    if gpu_path.exists():
        gpu_path.unlink()
    gpu_rows = []
    example_ids = []
    clip_limit = float(cfg["optimizer"]["grad_clip"])
    warmup = int(cfg["schedule"]["warmup_steps"])
    p_ro_peak = float(cfg["losses"]["p_ro"]) if arm in ("A", "B") else 0.0
    t0 = time.perf_counter()
    n_examples = 0
    cursor = 0
    model.train()
    for step in range(max_steps):
        step_t0 = time.perf_counter()
        optimizer.zero_grad()
        micro_rows = []
        for _accum_i in range(accum):
            batch_recs = microbatches[cursor]
            cursor += 1
            example_ids.extend(rec["id"] for rec in batch_recs)
            loss, row = microbatch_loss(
                model, batch_recs, cfg, arm, device, step, total_steps
            )
            (loss / accum).backward()
            micro_rows.append(row)
            n_examples += len(batch_recs)
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                clip_limit,
            )
        )
        lr_scale = cosine_lr(step, warmup, total_steps)
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * lr_scale
        optimizer.step()
        merged = average_rows(micro_rows)
        merged.update(
            {
                "step": step + 1,
                "arm": arm,
                "lr": optimizer.param_groups[0]["lr"],
                "grad_norm": grad_norm,
                "clip_event": int(grad_norm > clip_limit),
                "effective_batch": effective,
            }
        )
        append_train_csv(csv_path, merged, flush=((step + 1) % flush_every == 0))
        # Host step time stays. In-loop nvidia-smi and cadence VRAM queries are off.
        gpu_rows.append(
            {
                "step": step + 1,
                "seconds": time.perf_counter() - step_t0,
                "gpu": {"status": "skipped"},
                "vram": {"status": "skipped"},
            }
        )
        if (step + 1) % flush_every == 0 or step + 1 == max_steps:
            write_jsonl(gpu_path, gpu_rows)
        if (step + 1) % 10 == 0 or step == 0 or step + 1 == max_steps:
            print(
                "step",
                step + 1,
                "arm",
                arm,
                "total",
                f"{merged['total']:.6f}",
                "lambda_j",
                merged["lambda_j"],
                "grad_norm",
                f"{grad_norm:.4f}",
                "sec",
                f"{gpu_rows[-1]['seconds']:.3f}",
                flush=True,
            )
    elapsed = time.perf_counter() - t0
    write_jsonl(gpu_path, gpu_rows)
    write_json(
        Path(run_dir) / "example_order.json",
        {
            "seed": seed,
            "n_ids": len(example_ids),
            "first_32": example_ids[:32],
            "sha256_ids": hashlib.sha256(json.dumps(example_ids).encode()).hexdigest(),
            "skipped_overflow": skipped,
            "n_train_loaded": len(train_records),
        },
    )
    seconds = [row["seconds"] for row in gpu_rows]
    utils = [
        row["gpu"].get("utilization_gpu")
        for row in gpu_rows
        if isinstance(row["gpu"].get("utilization_gpu"), (int, float))
    ]
    summary = {
        "steps": max_steps,
        "elapsed_s": elapsed,
        "seconds_per_update": (sum(seconds) / len(seconds)) if seconds else None,
        "examples_per_sec": (n_examples / elapsed) if elapsed else 0.0,
        "n_examples": n_examples,
        "skipped_overflow": skipped,
        "mean_gpu_util": (sum(utils) / len(utils)) if utils else "unavailable",
        "vram": vram_fields(),
        "microbatch": micro_n,
        "grad_accumulation": accum,
        "effective_batch": effective,
        "batch_note": batch_note,
        "production_p_ro": p_ro_peak,
    }
    write_json(Path(run_dir) / "train_summary.json", summary)
    return summary


def eval_smoke(model, val_records, cfg, arm, seed, device, run_dir, n_eval=128):
    picked = val_records[:n_eval]
    skipped = 0
    model.eval()
    t0 = time.perf_counter()
    rows, latent = score_records(
        model, picked, cfg, arm, device, split="validation", collect_latents=True
    )
    write_eval_outputs(run_dir, rows, arm, seed, "validation", latent)
    halt_hist = {}
    stop_hist = {}
    latencies = []
    forwards = []
    tokens = []
    for row in rows:
        stop_hist[str(row.get("stop_reason"))] = stop_hist.get(str(row.get("stop_reason")), 0) + 1
        halt_hist[str(row.get("halt_step"))] = halt_hist.get(str(row.get("halt_step")), 0) + 1
        if isinstance(row.get("latency_s"), (int, float)):
            latencies.append(float(row["latency_s"]))
        if isinstance(row.get("forward_calls"), (int, float)):
            forwards.append(float(row["forward_calls"]))
        if isinstance(row.get("output_tokens"), (int, float)):
            tokens.append(float(row["output_tokens"]))
    n = len(rows)
    n_correct = sum(1 for row in rows if row.get("exact_match") is True)
    n_valid = sum(1 for row in rows if row.get("format_valid") is True)
    payload = {
        "n": n,
        "n_requested": n_eval,
        "skipped_overflow": skipped,
        "exact_match_accuracy_not_a_performance_claim": (n_correct / n) if n else 0.0,
        "format_valid_rate": (n_valid / n) if n else 0.0,
        "stop_reason_hist": stop_hist,
        "halt_step_hist": halt_hist,
        "mean_latency_s": (sum(latencies) / len(latencies)) if latencies else "unavailable",
        "mean_forward_calls": (sum(forwards) / len(forwards)) if forwards else "unavailable",
        "mean_output_tokens": (sum(tokens) / len(tokens)) if tokens else "unavailable",
        "elapsed_s": time.perf_counter() - t0,
        "note": "Smoke accuracy is not model performance and is not a finished full-training score.",
        "example_ids": [rec["id"] for rec in picked],
    }
    write_json(Path(run_dir) / "eval_diagnostic.json", payload)
    if arm in ("A", "B"):
        panel = picked[: min(32, len(picked))]
        run_tier1(
            model,
            panel,
            cfg,
            arm,
            device,
            run_dir,
            split="validation",
            panel_target=len(panel),
        )
    print(
        "eval",
        arm,
        "n",
        n,
        "format_valid",
        payload["format_valid_rate"],
        "halt",
        halt_hist,
        flush=True,
    )
    return payload, picked


def reload_compare(cfg, arm, device, run_dir, root, probe_records, before_texts):
    clone = build_model(cfg, arm, load_pretrained=True, root=root).to(device)
    payload = torch.load(
        Path(run_dir) / "checkpoint.pt", map_location=device, weights_only=False
    )
    clone.load_state_dict(payload["state_dict"])
    clone.eval()
    after = []
    with torch.no_grad():
        for rec in probe_records[:8]:
            if arm in ("A", "B"):
                raw = collate_stepjepa([rec], clone, cfg)
                batch = to_device_batch(raw, device)
                out = clone.infer_answer(
                    batch["x_ids"], batch["x_mask"], batch["s0_ids"], batch["s0_mask"]
                )
                after.append(out["texts"][0])
            else:
                max_new = (
                    cfg["canvases"]["cot_token_cap"]
                    if arm == "C"
                    else cfg["canvases"]["L_a"] + 64
                )
                after.append(clone.backbone.decode(clone.greedy(rec, max_new)).strip())
    match = before_texts == after
    result = {
        "n": len(before_texts),
        "predictions_match": match,
        "before": before_texts,
        "after": after,
        "checkpoint": str(Path(run_dir) / "checkpoint.pt"),
        "checkpoint_bytes": (Path(run_dir) / "checkpoint.pt").stat().st_size,
    }
    write_json(Path(run_dir) / "reload.json", result)
    if not match:
        raise RuntimeError("reloaded checkpoint predictions differ")
    return result


def probe_predictions(model, cfg, arm, device, probe_records):
    model.eval()
    texts = []
    with torch.no_grad():
        for rec in probe_records[:8]:
            if arm in ("A", "B"):
                raw = collate_stepjepa([rec], model, cfg)
                batch = to_device_batch(raw, device)
                out = model.infer_answer(
                    batch["x_ids"], batch["x_mask"], batch["s0_ids"], batch["s0_mask"]
                )
                texts.append(out["texts"][0])
            else:
                max_new = (
                    cfg["canvases"]["cot_token_cap"]
                    if arm == "C"
                    else cfg["canvases"]["L_a"] + 64
                )
                texts.append(model.backbone.decode(model.greedy(rec, max_new)).strip())
    return texts


def p_ro_diagnostic(model, records, cfg, arm, device, run_dir, total_steps):
    if arm not in ("A", "B"):
        payload = {"status": "unavailable", "reason": "scheduled sampling is A/B only"}
        write_json(Path(run_dir) / "p_ro_diagnostic.json", payload)
        return payload
    from training.schedule import p_ro_at, p_ro_ramp_steps

    production = float(cfg["losses"]["p_ro"])
    ramp_steps = p_ro_ramp_steps(cfg)
    # Probe the production clock at the end of the ramp, not a 450-step smoke cap.
    probe_step = ramp_steps
    ramped = p_ro_at(probe_step, production, ramp_steps)
    batch_recs = records
    model.train()
    raw = collate_stepjepa(batch_recs, model, cfg)
    batch = to_device_batch(raw, device)
    parts = model.forward_train(batch, probe_step, total_steps)
    payload = {
        "status": "ok",
        "production_p_ro": production,
        "ramped_p_ro": _scalar(parts["p_ro"]),
        "probe_step": probe_step,
        "p_ro_ramp_steps": ramp_steps,
        "p_ro_realized": _scalar(parts["p_ro_realized"]),
        "loss_total": _scalar(parts["total"]),
        "finite": bool(torch.isfinite(parts["total"]).item()),
        "note": (
            "Diagnostic batch at the production ramp endpoint. "
            f"Configured p_ro={production}, ramped p_ro={ramped}."
        ),
    }
    write_json(Path(run_dir) / "p_ro_diagnostic.json", payload)
    print("p_ro diagnostic", arm, payload["p_ro_realized"], flush=True)
    return payload


def run_gpu_smoke(
    cfg,
    arm="A",
    seed=0,
    max_steps=450,
    run_dir=None,
    root=None,
    n_eval=128,
):
    if not torch.cuda.is_available():
        raise SystemExit("GPU smoke requires CUDA")
    if arm == "D":
        arm = "DirectAnswer"
    if max_steps < 1 or max_steps > 450:
        raise SystemExit("gpu smoke max-steps must be 1..450")
    root = Path(root) if root else Path(__file__).resolve().parents[1]
    run_dir = Path(run_dir) if run_dir else root / "runs" / "v1_smoke" / arm
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)
    assets = ensure_assets(root, cfg)
    schedule = schedule_from_config(cfg)
    milestones = milestone_report(cfg)
    write_json(run_dir / "schedule_milestones.json", milestones)
    total_steps = int(schedule["total_updates"])
    set_seed(seed)
    train_records = load_split("train", data_dir=root / "data" / "gsm8k-aug", download=False)
    val_records = load_split("validation", data_dir=root / "data" / "gsm8k-aug", download=False)
    if len(train_records) != 385620:
        raise RuntimeError(f"train loader returned {len(train_records)} rows, not 385620")
    model = build_model(cfg, arm, load_pretrained=True, root=root).to(device)
    train_records, train_cache, skipped_train = ensure_pretokenized(
        train_records, model.backbone.tokenize, cfg, "train"
    )
    val_records, val_cache, skipped_val = ensure_pretokenized(
        val_records, model.backbone.tokenize, cfg, "validation"
    )
    print(
        "pretokenized",
        "train",
        len(train_records),
        "skipped",
        skipped_train,
        "val",
        len(val_records),
        "cache",
        train_cache,
        val_cache,
        flush=True,
    )
    if not str(model.backbone.weight_status).startswith("loaded"):
        raise RuntimeError(f"pretrained load failed: {model.backbone.weight_status}")
    if not str(model.backbone.tokenizer_status).startswith("official:"):
        raise RuntimeError(f"official tokenizer missing: {model.backbone.tokenizer_status}")
    init_hash = model_hash(model)
    counts = param_counts(model)
    arch = {
        "n_layer": model.backbone.n_layer,
        "n_head": model.backbone.n_head,
        "n_embd": model.backbone.n_embd,
        "weight_status": model.backbone.weight_status,
        "tokenizer_status": model.backbone.tokenizer_status,
        "params": counts,
        "init_hash": init_hash,
        "checkpoint_sha256": assets["weights_sha256"],
        "gpu": gpu_query(),
        "cuda_name": torch.cuda.get_device_name(0),
    }
    write_json(run_dir / "bringup_arch.json", arch)
    print("arch", json.dumps(arch, default=str), flush=True)
    smoke_micro, smoke_accum, _effective, batch_note = smoke_batch_plan(cfg, arm)
    print("batch_plan", batch_note, "micro", smoke_micro, "accum", smoke_accum, flush=True)
    bringup_recs = train_records[:smoke_micro]
    if len(bringup_recs) < smoke_micro:
        raise RuntimeError("not enough pretokenized fitting rows for bring-up")
    bringup_payload, optimizer = bringup(
        model, bringup_recs, cfg, arm, device, run_dir, total_steps
    )
    # Recreate the model so the 450-step run starts from the pretrained init, not the bring-up update.
    del model
    del optimizer
    set_seed(seed)
    model = build_model(cfg, arm, load_pretrained=True, root=root).to(device)
    init_hash_train = model_hash(model)
    if init_hash_train != init_hash:
        raise RuntimeError("A/B or rebuild init hash drifted after bring-up")
    optimizer = AdamW(
        param_groups(model, cfg, arm),
        betas=(cfg["optimizer"]["beta1"], cfg["optimizer"]["beta2"]),
        eps=cfg["optimizer"]["epsilon"],
        **maybe_fused_adamw_kwargs(device),
    )
    reset_vram()
    train_summary = train_steps(
        model,
        optimizer,
        train_records,
        cfg,
        arm,
        seed,
        max_steps,
        device,
        run_dir,
        total_steps,
    )
    eval_payload, eval_recs = eval_smoke(
        model, val_records, cfg, arm, seed, device, run_dir, n_eval=n_eval
    )
    ckpt = Path(run_dir) / "checkpoint.pt"
    torch.save({"arm": arm, "seed": seed, "state_dict": model.state_dict()}, ckpt)
    before = probe_predictions(model, cfg, arm, device, eval_recs)
    reload_payload = reload_compare(cfg, arm, device, run_dir, root, eval_recs, before)
    p_ro_recs = train_records[:smoke_micro]
    p_ro_payload = p_ro_diagnostic(
        model, p_ro_recs, cfg, arm, device, run_dir, total_steps
    )
    manifest = {
        "label": "gpu_smoke",
        "arm": arm,
        "seed": seed,
        "max_steps": max_steps,
        "init_hash": init_hash,
        "assets": assets,
        "arch": arch,
        "bringup": bringup_payload,
        "train": train_summary,
        "eval": eval_payload,
        "reload": reload_payload,
        "p_ro_diagnostic": p_ro_payload,
        "schedule": milestones,
        "production_p_ro": float(cfg["losses"]["p_ro"]),
        "batch_plan": {
            "microbatch": smoke_micro,
            "grad_accumulation": smoke_accum,
            "effective_batch": int(cfg["optimizer"]["effective_batch"]),
            "note": batch_note,
        },
        "n_train_loaded": len(train_records),
        "n_val_loaded": len(val_records),
        "note": "Diagnostic smoke. Accuracy is not a performance claim.",
    }
    write_json(run_dir / "manifest.json", manifest)
    print("wrote", run_dir, flush=True)
    return 0
