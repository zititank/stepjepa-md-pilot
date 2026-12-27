"""
Purpose: Optional 50-update concat K=4 GPU gate. Not the published default path.
Inputs: configs/concat_k4_gate.yaml and CUDA.
Outputs: Gate checkpoint and shape logs.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
import time
from pathlib import Path

import torch
from torch.optim import AdamW

from data.gsm8k_aug import load_split
from data.pretokenize import ensure_pretokenized
from evaluate import score_records, write_eval_outputs
from load_config import md_mode
from training.collect import model_hash, reset_vram, vram_fields, write_json, write_jsonl
from training.epoch_train import PRETOK_N_TRAIN, PRETOK_N_VAL, live_schedule
from training.gpu_smoke import (
    ensure_assets,
    gpu_query,
    microbatch_loss,
    param_counts,
    shuffled_indices,
    smoke_batch_plan,
)
from training.precision import maybe_fused_adamw_kwargs
from training.trainer import (
    build_model,
    collate_stepjepa,
    cosine_lr,
    param_groups,
    set_seed,
    to_device_batch,
)

GATE_STEPS = 50
GATE_FIELDS = (
    "step",
    "arm",
    "total",
    "jepa",
    "sigreg",
    "rec",
    "pdec",
    "done",
    "ans",
    "cot",
    "jepa_ell",
    "jepa_L",
    "sigreg_ell",
    "sigreg_L",
    "grad_norm",
    "clip_event",
    "lr",
    "lambda_j",
    "p_ro",
    "p_ro_realized",
    "effective_batch",
    "step_seconds",
    "allocated_vram",
    "reserved_vram",
)
MD_DIAG_KEYS = ("jepa_ell", "jepa_L", "sigreg_ell", "sigreg_L")
VANILLA_LOSS_KEYS = (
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
)
UNAVAILABLE = "unavailable"
TERAFLOPS_NOTE = (
    "Light 50-update path has no torch.profiler FLOP table. Previous light runs "
    "also declined to invent TFLOPS. This gate does not attach a nested CUDA-event "
    "profiler, profiler traces, or NVML sampler loops."
)


def _shape(tensor_or_param):
    return [int(x) for x in tensor_or_param.shape]


def _require_job_cfg(cfg):
    if int(cfg["stepjepa"]["K"]) != 4:
        raise SystemExit("this gate requires stepjepa.K=4")
    if md_mode(cfg) != "concat":
        raise SystemExit("this gate requires md.mode=concat")
    if list(cfg["md"]["layers"]) != [3, 8]:
        raise SystemExit("this gate requires md.layers [3, 8]")
    if float(cfg["losses"]["p_ro"]) != 0.35:
        raise SystemExit("production p_ro must be 0.35")
    runtime = cfg.get("runtime") or {}
    precision = str(runtime.get("precision", "float32")).lower()
    if precision not in ("float32", "fp32"):
        raise SystemExit("gate stays FP32")
    if int(cfg["optimizer"]["microbatch"]) != 32 or int(cfg["optimizer"]["grad_accumulation"]) != 4:
        raise SystemExit("gate requires microbatch 32 and accumulation 4")
    if int(cfg["optimizer"]["effective_batch"]) != 128:
        raise SystemExit("gate requires effective batch 128")
    if not bool(runtime.get("activation_checkpoint", True)):
        raise SystemExit("gate requires activation_checkpoint true")
    if not bool(runtime.get("skip_padded_predictor", True)):
        raise SystemExit("gate requires skip_padded_predictor true")
    if bool(runtime.get("length_bucket", False)):
        raise SystemExit("gate requires length_bucket false")
    if float(cfg["lora"]["dropout"]) != 0.1:
        raise SystemExit("LoRA dropout must be 0.1")
    if int(cfg["schedule"]["warmup_steps"]) != 900:
        raise SystemExit("warmup must stay 900")
    if int(cfg["losses"]["lambda_j_ramp_steps"]) != 3000:
        raise SystemExit("lambda_j ramp must stay 3000")


def _append_csv(path, row):
    path = Path(path)
    new = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(GATE_FIELDS), extrasaction="ignore")
        if new:
            writer.writeheader()
        writer.writerow({key: row.get(key, UNAVAILABLE) for key in GATE_FIELDS})
        f.flush()


def _average_gate_rows(rows):
    keys = list(VANILLA_LOSS_KEYS) + list(MD_DIAG_KEYS)
    out = {}
    for key in keys:
        vals = [row[key] for row in rows if isinstance(row.get(key), (int, float))]
        out[key] = (sum(vals) / len(vals)) if vals else UNAVAILABLE
    return out


def record_concat_shapes(model, cfg, records, device):
    """Log concat K=4 shapes. Hooks only; math stays the encoder/predictor path."""
    if len(records) < 1:
        raise RuntimeError("shape probe needs at least one pretok row")
    probe = records[: min(32, len(records))]
    raw = collate_stepjepa(probe, model, cfg)
    batch = to_device_batch(raw, device)
    pooled = []
    win_widths = []
    orig_pool = model.encoder._pool

    def hooked_pool(hidden, step_mask):
        out = orig_pool(hidden, step_mask)
        pooled.append(_shape(out))
        return out

    def _win_hook(module, inputs, output):
        del module, output
        win_widths.append(int(inputs[0].shape[-1]))

    handle = model.heads.W_in.register_forward_hook(_win_hook)
    model.encoder._pool = hooked_pool
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            fused = model.encoder.forward(batch["s0_ids"], batch["s0_mask"])
            gold = model.encode_steps(
                batch["s0_ids"],
                batch["s0_mask"],
                batch["step_ids"],
                batch["step_mask"],
                batch["trace_length"],
            )
            z_hat, _p_done = model.predictor.forward_step(
                batch["x_ids"],
                batch["x_mask"],
                gold[:, :1],
                model.resolve_delta(batch["x_ids"].shape[0], device, eval_delta0=True),
            )
            model.decoder.forward(
                gold[:, 0],
                batch["step_ids"][:, 0],
                batch["step_mask"][:, 0],
                model.resolve_delta(batch["x_ids"].shape[0], device, eval_delta0=True),
            )
            model.readout.forward(
                batch["x_ids"],
                batch["x_mask"],
                gold,
                batch["answer_ids"],
                batch["answer_mask"],
                model.resolve_delta(batch["x_ids"].shape[0], device, eval_delta0=True),
                trace_length=batch["trace_length"],
            )
    finally:
        model.encoder._pool = orig_pool
        handle.remove()
        model.train(was_training)

    batch_n = int(batch["s0_ids"].shape[0])
    payload = {
        "K": int(model.K),
        "md_mode": md_mode(cfg),
        "md_layers": list(cfg["md"]["layers"]),
        "md_fuse_present": model.heads.md_fuse is not None,
        "pool_queries": _shape(model.heads.pool_queries),
        "draft_vectors": _shape(model.heads.draft_vectors),
        "squeeze_weight": (
            _shape(model.heads.md_fuse.squeeze.weight)
            if model.heads.md_fuse is not None
            else UNAVAILABLE
        ),
        "Z3_pooled": pooled[0] if len(pooled) >= 1 else UNAVAILABLE,
        "Z8_pooled": pooled[1] if len(pooled) >= 2 else UNAVAILABLE,
        "n_pool_calls_on_s0": len(pooled),
        "fused_encoder": _shape(fused),
        "gold": _shape(gold),
        "gold_last_dim": int(gold.shape[-1]),
        "z_hat": _shape(z_hat),
        "z_hat_last_dim": int(z_hat.shape[-1]),
        "W_in": _shape(model.heads.W_in.weight),
        "W_out": _shape(model.heads.W_out.weight),
        "decoder_readout_win_widths": win_widths,
        "decoder_readout_consume_384": bool(win_widths) and all(w == 384 for w in win_widths),
        "probe_batch": batch_n,
        "n_embd": int(model.backbone.n_embd),
    }
    expected = {
        "K": 4,
        "md_fuse_present": True,
        "pool_queries": [4, 384],
        "draft_vectors": [4, 384],
        "squeeze_weight": [192, 384],
        "Z3_pooled": [batch_n, 4, 384],
        "Z8_pooled": [batch_n, 4, 384],
        "fused_encoder": [batch_n, 4, 384],
        "gold_last_dim": 384,
        "z_hat_last_dim": 384,
        "W_in": [384, 384],
        "W_out": [384, 384],
        "decoder_readout_consume_384": True,
        "n_embd": 384,
    }
    mismatches = {
        key: {"got": payload.get(key), "want": want}
        for key, want in expected.items()
        if payload.get(key) != want
    }
    payload["ok"] = not mismatches
    payload["mismatches"] = mismatches
    if mismatches:
        raise RuntimeError(f"concat K=4 shape check failed: {mismatches}")
    return payload


def _eval_diag(model, val_records, cfg, arm, seed, device, run_dir, n_eval):
    picked = val_records[:n_eval]
    model.eval()
    t0 = time.perf_counter()
    rows, latent = score_records(
        model, picked, cfg, arm, device, split="validation", collect_latents=True
    )
    write_eval_outputs(run_dir, rows, arm, seed, "validation", latent)
    n = len(rows)
    n_correct = sum(1 for row in rows if row.get("exact_match") is True)
    n_valid = sum(1 for row in rows if row.get("format_valid") is True)
    payload = {
        "n": n,
        "n_requested": n_eval,
        "exact_match_accuracy_not_a_performance_claim": (n_correct / n) if n else 0.0,
        "format_valid_rate": (n_valid / n) if n else 0.0,
        "elapsed_s": time.perf_counter() - t0,
        "note": (
            "Diagnostic val panel after 50 updates. Accuracy is not model "
            "performance and is not a finished full-training score."
        ),
        "example_ids": [rec["id"] for rec in picked],
    }
    write_json(Path(run_dir) / "eval_diagnostic.json", payload)
    print("eval diagnostic n", n, "format_valid", payload["format_valid_rate"], flush=True)
    return payload


def run_md_gate(
    cfg,
    arm="A",
    seed=0,
    max_steps=GATE_STEPS,
    run_dir=None,
    root=None,
    n_eval=128,
    config_path=None,
):
    if not torch.cuda.is_available():
        raise SystemExit("concat K=4 gate requires CUDA")
    if arm != "A":
        raise SystemExit("this gate launches arm A only")
    if int(max_steps) != GATE_STEPS:
        raise SystemExit("this gate runs 50 optimizer updates, not epochs")
    _require_job_cfg(cfg)
    root = Path(root) if root else Path(__file__).resolve().parents[1]
    run_dir = Path(run_dir) if run_dir else root / "runs" / "md_concat_k4_gate" / "A" / str(seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)

    assets = ensure_assets(root, cfg)
    micro, accum, effective, batch_note = smoke_batch_plan(cfg, arm)
    set_seed(seed)
    train_loaded = load_split("train", data_dir=root / "data" / "gsm8k-aug", download=False)
    val_loaded = load_split("validation", data_dir=root / "data" / "gsm8k-aug", download=False)
    if len(train_loaded) != 385620:
        raise RuntimeError(f"train loader returned {len(train_loaded)} rows, not 385620")

    model = build_model(cfg, arm, load_pretrained=True, root=root).to(device)
    train_records, train_cache, skipped_train = ensure_pretokenized(
        train_loaded, model.backbone.tokenize, cfg, "train"
    )
    val_records, val_cache, skipped_val = ensure_pretokenized(
        val_loaded, model.backbone.tokenize, cfg, "validation"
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
    if len(train_records) != PRETOK_N_TRAIN:
        raise RuntimeError(f"pretok train rows {len(train_records)} != {PRETOK_N_TRAIN}")
    if len(val_records) != PRETOK_N_VAL:
        raise RuntimeError(f"pretok val rows {len(val_records)} != {PRETOK_N_VAL}")
    if not str(model.backbone.weight_status).startswith("loaded"):
        raise RuntimeError(f"pretrained load failed: {model.backbone.weight_status}")
    if not str(model.backbone.tokenizer_status).startswith("official:"):
        raise RuntimeError(f"official tokenizer missing: {model.backbone.tokenizer_status}")

    live = live_schedule(cfg, len(train_records))
    write_json(run_dir / "schedule_live.json", live)
    total_steps = int(live["total_updates"])
    if total_steps != 30090:
        raise RuntimeError(f"live pretok clock {total_steps} != 30090")
    if int(live["p_ro_ramp_steps"]) != 15045:
        raise RuntimeError(f"p_ro ramp {live['p_ro_ramp_steps']} != 15045")
    warmup = int(live["warmup_steps"])
    clip_limit = float(cfg["optimizer"]["grad_clip"])

    init_hash = model_hash(model)
    gpu = gpu_query()
    arch = {
        "n_layer": model.backbone.n_layer,
        "n_head": model.backbone.n_head,
        "n_embd": model.backbone.n_embd,
        "weight_status": model.backbone.weight_status,
        "tokenizer_status": model.backbone.tokenizer_status,
        "params": param_counts(model),
        "init_hash": init_hash,
        "checkpoint_sha256": assets["weights_sha256"],
        "gpu": gpu,
        "cuda_name": torch.cuda.get_device_name(0),
        "K": int(model.K),
        "md_mode": md_mode(cfg),
        "md_layers": list(cfg["md"]["layers"]),
        "md_fuse_present": model.heads.md_fuse is not None,
    }
    write_json(run_dir / "bringup_arch.json", arch)
    print("arch", json.dumps(arch, default=str), flush=True)

    shapes = record_concat_shapes(model, cfg, train_records, device)
    write_json(run_dir / "shapes.json", shapes)
    print("shapes", json.dumps({k: shapes[k] for k in shapes if k != "mismatches"}), flush=True)

    optimizer = AdamW(
        param_groups(model, cfg, arm),
        betas=(cfg["optimizer"]["beta1"], cfg["optimizer"]["beta2"]),
        eps=cfg["optimizer"]["epsilon"],
        **maybe_fused_adamw_kwargs(device),
    )
    order = shuffled_indices(len(train_records), seed)
    microbatches = [
        [train_records[i] for i in order[j : j + micro]]
        for j in range(0, len(order) - micro + 1, micro)
    ]
    need = GATE_STEPS * accum
    if len(microbatches) < need:
        raise RuntimeError(f"need {need} microbatches, have {len(microbatches)}")

    csv_path = run_dir / "train_metrics.csv"
    if csv_path.exists():
        csv_path.unlink()
    step_rows = []
    finite_ok = True
    reset_vram()
    t0 = time.perf_counter()
    cursor = 0
    model.train()
    last_merged = None
    for step in range(GATE_STEPS):
        step_t0 = time.perf_counter()
        optimizer.zero_grad()
        micro_rows = []
        for _accum_i in range(accum):
            batch_recs = microbatches[cursor]
            cursor += 1
            loss, row = microbatch_loss(
                model, batch_recs, cfg, arm, device, step, total_steps
            )
            if not torch.isfinite(loss):
                finite_ok = False
                raise RuntimeError(f"non-finite loss at step {step + 1}: {loss}")
            (loss / accum).backward()
            micro_rows.append(row)
        grad_norm = float(
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                clip_limit,
            )
        )
        if not math.isfinite(grad_norm):
            finite_ok = False
            raise RuntimeError(f"non-finite grad_norm at step {step + 1}")
        lr_scale = cosine_lr(step, warmup, total_steps)
        for group in optimizer.param_groups:
            group["lr"] = group["base_lr"] * lr_scale
        optimizer.step()
        merged = _average_gate_rows(micro_rows)
        seconds = time.perf_counter() - step_t0
        merged.update(
            {
                "step": step + 1,
                "arm": arm,
                "lr": optimizer.param_groups[0]["lr"],
                "grad_norm": grad_norm,
                "clip_event": int(grad_norm > clip_limit),
                "effective_batch": effective,
                "step_seconds": seconds,
                "allocated_vram": int(torch.cuda.memory_allocated()),
                "reserved_vram": int(torch.cuda.memory_reserved()),
            }
        )
        _append_csv(csv_path, merged)
        step_rows.append(merged)
        last_merged = merged
        print(
            "step",
            step + 1,
            "total",
            f"{merged['total']:.6f}",
            "lambda_j",
            merged["lambda_j"],
            "grad_norm",
            f"{grad_norm:.4f}",
            "sec",
            f"{seconds:.3f}",
            flush=True,
        )

    elapsed = time.perf_counter() - t0
    seconds = [row["step_seconds"] for row in step_rows]
    vram = vram_fields()
    ckpt = run_dir / "checkpoint.pt"
    torch.save(
        {
            "arm": arm,
            "seed": seed,
            "step": GATE_STEPS,
            "state_dict": model.state_dict(),
            "label": "md_concat_k4_50update_gate",
        },
        ckpt,
    )
    eval_payload = _eval_diag(model, val_records, cfg, arm, seed, device, run_dir, n_eval)
    first = step_rows[0]
    last = step_rows[-1]
    summary = {
        "label": "md_concat_k4_50update_gate",
        "pilot_diagnostic": True,
        "not_a_finished_seed": True,
        "arm": arm,
        "seed": seed,
        "updates": GATE_STEPS,
        "config_path": str(config_path) if config_path else UNAVAILABLE,
        "K": 4,
        "md_mode": "concat",
        "md_layers": [3, 8],
        "elapsed_s": elapsed,
        "first_loss": first["total"],
        "last_loss": last["total"],
        "finite": finite_ok,
        "median_step_seconds": statistics.median(seconds),
        "mean_step_seconds": (sum(seconds) / len(seconds)) if seconds else UNAVAILABLE,
        "median_teraflops": UNAVAILABLE,
        "teraflops_note": TERAFLOPS_NOTE,
        "vram": vram,
        "gpu_name": torch.cuda.get_device_name(0),
        "gpu": gpu,
        "microbatch": micro,
        "grad_accumulation": accum,
        "effective_batch": effective,
        "batch_note": batch_note,
        "schedule": live,
        "shapes": shapes,
        "eval": eval_payload,
        "checkpoint": str(ckpt),
        "checkpoint_bytes": ckpt.stat().st_size,
        "n_train_pretok": len(train_records),
        "n_val_pretok": len(val_records),
        "assets": assets,
        "init_hash": init_hash,
        "last_row": last_merged,
    }
    write_json(run_dir / "summary.json", summary)
    write_jsonl(run_dir / "step_times.jsonl", [{"step": r["step"], "seconds": r["step_seconds"]} for r in step_rows])
    print("wrote", run_dir, flush=True)
    return 0
