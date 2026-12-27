"""
Purpose: Capped Arm A K=4 pilot on production ramps. 3000 updates. Short 3000-update pilot, not a finished full training run.
Inputs: Job config, seed, pretok cache, CUDA.
Outputs: checkpoint_last.pt, train_metrics.csv, val and train-eval diagnostics.
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import torch
from torch.optim import AdamW

from data.gsm8k_aug import load_split
from data.pretokenize import ensure_pretokenized
from evaluate import score_records
from load_config import md_mode
from training.collect import (
    UNAVAILABLE,
    model_hash,
    reset_vram,
    vram_fields,
    write_json,
    write_jsonl,
)
from training.epoch_train import (
    PRETOK_N_TRAIN,
    PRETOK_N_VAL,
    live_schedule,
    load_train_checkpoint,
    plan_microbatches,
    save_train_checkpoint,
)
from training.gpu_smoke import (
    average_rows,
    ensure_assets,
    gpu_query,
    microbatch_loss,
    param_counts,
    shuffled_indices,
    smoke_batch_plan,
)
from training.md_probe import record_encoder_stats
from training.precision import maybe_fused_adamw_kwargs
from training.trainer import (
    build_model,
    cosine_lr,
    param_groups,
    set_seed,
)

PAPER_N_TRAIN = 385620
PILOT_UPDATES = 3000
TRAIN_EVAL_N = 128
CKPT_EVERY = 500
MD_KEYS = ("jepa_ell", "jepa_L", "sigreg_ell", "sigreg_L")
# 3K CSV keeps the gate columns: loss components, MD 192-d halves, step time, VRAM.
# Default TRAIN_FIELDS stay unchanged for the epoch/smoke writers.
PILOT_FIELDS = (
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


def _require_pilot_cfg(cfg):
    if int(cfg["stepjepa"]["K"]) != 4:
        raise SystemExit("3K pilot requires stepjepa.K=4")
    mode = md_mode(cfg)
    if mode not in ("concat", "off"):
        raise SystemExit("3K pilot is concat K=4 or md.mode off K=4")
    if mode == "concat" and list(cfg["md"]["layers"]) != [3, 8]:
        raise SystemExit("concat 3K pilot requires md.layers [3, 8]")
    if float(cfg["losses"]["p_ro"]) != 0.35:
        raise SystemExit("production p_ro must be 0.35")
    runtime = cfg.get("runtime") or {}
    precision = str(runtime.get("precision", "float32")).lower()
    if precision not in ("float32", "fp32"):
        raise SystemExit("3K pilot stays FP32")
    if int(cfg["optimizer"]["microbatch"]) != 32 or int(cfg["optimizer"]["grad_accumulation"]) != 4:
        raise SystemExit("3K pilot requires microbatch 32 and accumulation 4")
    if int(cfg["optimizer"]["effective_batch"]) != 128:
        raise SystemExit("3K pilot requires effective batch 128")
    if not bool(runtime.get("activation_checkpoint", True)):
        raise SystemExit("3K pilot requires activation_checkpoint true")
    if not bool(runtime.get("skip_padded_predictor", True)):
        raise SystemExit("3K pilot requires skip_padded_predictor true")
    if bool(runtime.get("length_bucket", False)):
        raise SystemExit("3K pilot requires length_bucket false")
    if float(cfg["lora"]["dropout"]) != 0.1:
        raise SystemExit("LoRA dropout must be 0.1")
    if int(cfg["schedule"]["warmup_steps"]) != 900:
        raise SystemExit("warmup must stay 900")
    if int(cfg["losses"]["lambda_j_ramp_steps"]) != 3000:
        raise SystemExit("lambda_j ramp must stay 3000")
    if int(cfg["schedule"]["epochs"]) != 10:
        raise SystemExit("production clock stays the 10-epoch pretok schedule")
    if float(cfg["optimizer"]["weight_decay"]) != 0.1:
        raise SystemExit("weight decay must stay 0.1")


def pick_train_panel(records, n, seed):
    """Fixed train panel: shuffle pretok train with seed, take the first n IDs."""
    n = min(int(n), len(records))
    order = shuffled_indices(len(records), int(seed))
    return [records[i] for i in order[:n]]


def _halt_hists(rows):
    halt_hist = {}
    stop_hist = {}
    for row in rows:
        stop_hist[str(row.get("stop_reason"))] = stop_hist.get(str(row.get("stop_reason")), 0) + 1
        halt_hist[str(row.get("halt_step"))] = halt_hist.get(str(row.get("halt_step")), 0) + 1
    return stop_hist, halt_hist


def _score_panel(model, records, cfg, arm, seed, device, split, n_requested, panel_seed, note):
    model.eval()
    t0 = time.perf_counter()
    rows, latent = score_records(
        model, records, cfg, arm, device, split=split, collect_latents=True
    )
    stop_hist, halt_hist = _halt_hists(rows)
    n = len(rows)
    n_correct = sum(1 for row in rows if row.get("exact_match") is True)
    n_valid = sum(1 for row in rows if row.get("format_valid") is True)
    payload = {
        "label": "train-split diagnostic" if split == "train" else "val-split diagnostic",
        "pilot_diagnostic": True,
        "split": split,
        "n": n,
        "n_requested": n_requested,
        "panel_seed": panel_seed,
        "exact_match": (n_correct / n) if n else 0.0,
        "format_valid_rate": (n_valid / n) if n else 0.0,
        "stop_reason_hist": stop_hist,
        "halt_step_hist": halt_hist,
        "elapsed_s": time.perf_counter() - t0,
        "latent_stats": latent,
        "example_ids": [rec["id"] for rec in records],
        "note": note,
        "arm": arm,
        "seed": seed,
    }
    return rows, payload


def _average_pilot_rows(rows):
    merged = average_rows(rows)
    for key in MD_KEYS:
        vals = [row[key] for row in rows if isinstance(row.get(key), (int, float))]
        # Vanilla 384-d path has no 192/192 split. Do not invent halves.
        merged[key] = (sum(vals) / len(vals)) if vals else UNAVAILABLE
    return merged


def append_pilot_csv(path, row, flush=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(PILOT_FIELDS), extrasaction="ignore")
        if new:
            writer.writeheader()
        writer.writerow({key: row.get(key, UNAVAILABLE) for key in PILOT_FIELDS})
        if flush:
            f.flush()


def run_k4_pilot(
    cfg,
    arm="A",
    seed=0,
    max_updates=PILOT_UPDATES,
    run_dir=None,
    root=None,
    config_path=None,
    resume=True,
    train_eval_n=TRAIN_EVAL_N,
):
    if not torch.cuda.is_available():
        raise SystemExit("3K K=4 pilot requires CUDA")
    if arm != "A":
        raise SystemExit("3K pilot currently launches arm A only")
    if int(max_updates) != PILOT_UPDATES:
        raise SystemExit("3K pilot runs 3000 optimizer updates")
    _require_pilot_cfg(cfg)
    root = Path(root) if root else Path(__file__).resolve().parents[1]
    mode = md_mode(cfg)
    default_name = "md_concat_k4_3k" if mode == "concat" else "k4_off_3k"
    run_dir = Path(run_dir) if run_dir else root / "runs" / default_name / "A" / str(seed)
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
    if len(train_loaded) != PAPER_N_TRAIN:
        raise RuntimeError(f"train loader returned {len(train_loaded)} rows, not {PAPER_N_TRAIN}")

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
    updates_per_epoch = int(live["updates_per_epoch"])
    flush_every = int((cfg.get("runtime") or {}).get("csv_flush_every", 20))
    clip_limit = float(cfg["optimizer"]["grad_clip"])
    label = "md_concat_k4_3k" if mode == "concat" else "k4_off_3k"

    init_hash = model_hash(model)
    write_json(
        run_dir / "bringup_arch.json",
        {
            "n_layer": model.backbone.n_layer,
            "n_head": model.backbone.n_head,
            "n_embd": model.backbone.n_embd,
            "weight_status": model.backbone.weight_status,
            "tokenizer_status": model.backbone.tokenizer_status,
            "params": param_counts(model),
            "init_hash": init_hash,
            "checkpoint_sha256": assets["weights_sha256"],
            "gpu": gpu_query(),
            "cuda_name": torch.cuda.get_device_name(0),
            "K": int(model.K),
            "md_mode": mode,
            "md_layers": list(cfg["md"]["layers"]),
            "md_fuse_present": model.heads.md_fuse is not None,
            "pilot_updates": PILOT_UPDATES,
            "pilot_diagnostic": True,
        },
    )

    optimizer = AdamW(
        param_groups(model, cfg, arm),
        betas=(cfg["optimizer"]["beta1"], cfg["optimizer"]["beta2"]),
        eps=cfg["optimizer"]["epsilon"],
        **maybe_fused_adamw_kwargs(device),
    )
    ckpt_path = run_dir / "checkpoint_last.pt"
    csv_path = run_dir / "train_metrics.csv"
    global_step = 0
    start_epoch = 1
    resume_cursor = 0
    resumed = False
    if resume and ckpt_path.is_file():
        payload = load_train_checkpoint(ckpt_path, model, optimizer, restore_rng=True)
        if int(payload.get("K", -1)) != 4 or payload.get("md", {}).get("mode") != mode:
            raise RuntimeError("resume checkpoint K/md.mode does not match this job")
        global_step = int(payload["step"])
        start_epoch = int(payload["epoch"])
        resume_cursor = int(payload.get("cursor") or 0)
        for state in optimizer.state.values():
            for key, value in list(state.items()):
                if torch.is_tensor(value):
                    state[key] = value.to(device)
        resumed = True
        print("resumed", ckpt_path, "step", global_step, "epoch", start_epoch, flush=True)
    elif csv_path.exists():
        csv_path.unlink()

    if not resumed:
        stats = record_encoder_stats(model, cfg, train_records, device, n=32)
        write_json(run_dir / "activation_stats.json", stats)
        print("activation_stats", json.dumps({k: stats[k] for k in stats if k != "note"}), flush=True)

    reset_vram()
    t0 = time.perf_counter()
    model.train()
    last_merged = None
    step_seconds = []
    hit_cap = False
    for epoch in range(start_epoch, int(live["epochs"]) + 1):
        microbatches = plan_microbatches(
            train_records, micro, seed, epoch, length_bucket=False
        )
        need = updates_per_epoch * accum
        if len(microbatches) < need:
            raise RuntimeError(
                f"epoch {epoch}: need {need} microbatches, have {len(microbatches)}"
            )
        cursor = resume_cursor if epoch == start_epoch else 0
        done_updates = cursor // accum
        for _update in range(done_updates, updates_per_epoch):
            if global_step >= PILOT_UPDATES:
                hit_cap = True
                break
            step_t0 = time.perf_counter()
            optimizer.zero_grad()
            micro_rows = []
            for _accum_i in range(accum):
                batch_recs = microbatches[cursor]
                cursor += 1
                loss, row = microbatch_loss(
                    model, batch_recs, cfg, arm, device, global_step, total_steps
                )
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite loss at step {global_step + 1}: {loss}")
                (loss / accum).backward()
                micro_rows.append(row)
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    clip_limit,
                )
            )
            lr_scale = cosine_lr(global_step, warmup, total_steps)
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * lr_scale
            optimizer.step()
            merged = _average_pilot_rows(micro_rows)
            seconds = time.perf_counter() - step_t0
            merged.update(
                {
                    "step": global_step + 1,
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
            append_pilot_csv(
                csv_path, merged, flush=((global_step + 1) % flush_every == 0)
            )
            last_merged = merged
            step_seconds.append(seconds)
            global_step += 1
            if global_step % CKPT_EVERY == 0 or global_step == PILOT_UPDATES:
                save_train_checkpoint(
                    ckpt_path,
                    model,
                    optimizer,
                    arm,
                    seed,
                    epoch,
                    global_step,
                    cursor,
                    None,
                    cfg,
                )
            if global_step % 50 == 0 or global_step == 1:
                print(
                    "step",
                    global_step,
                    "epoch",
                    epoch,
                    "total",
                    f"{merged['total']:.6f}",
                    "lambda_j",
                    merged["lambda_j"],
                    "p_ro",
                    merged["p_ro"],
                    "sec",
                    f"{seconds:.3f}",
                    flush=True,
                )
        resume_cursor = 0
        if hit_cap or global_step >= PILOT_UPDATES:
            hit_cap = True
            break

    if global_step != PILOT_UPDATES:
        raise RuntimeError(f"pilot stopped at {global_step}, expected {PILOT_UPDATES}")
    save_train_checkpoint(
        ckpt_path, model, optimizer, arm, seed, epoch, global_step, cursor, None, cfg
    )

    val_rows, val_payload = _score_panel(
        model,
        val_records,
        cfg,
        arm,
        seed,
        device,
        split="val",
        n_requested=len(val_records),
        panel_seed=None,
        note=(
            "Val diagnostic after the 3000-update cap. Existing score_records path. "
            "Short 3000-update pilot, not a finished full training run. Cap stops 9 updates before epoch-1 of 3009."
        ),
    )
    write_jsonl(run_dir / "val_examples.jsonl", val_rows)
    write_json(run_dir / "val_diagnostic.json", val_payload)

    train_panel = pick_train_panel(train_records, train_eval_n, seed)
    train_rows, train_payload = _score_panel(
        model,
        train_panel,
        cfg,
        arm,
        seed,
        device,
        split="train",
        n_requested=train_eval_n,
        panel_seed=seed,
        note=(
            "Train-split diagnostic after the 3000-update cap. Same 128-example "
            "protocol on both K=4 jobs. Existing score_records path. Short 3000-update pilot, not a finished full training run "
            "and not a test-set claim. Full 385246 pretok train rows are not scored."
        ),
    )
    write_jsonl(run_dir / "train_eval_examples.jsonl", train_rows)
    write_json(run_dir / "train_eval_diagnostic.json", train_payload)
    print(
        "train-eval n",
        train_payload["n"],
        "exact_match",
        train_payload["exact_match"],
        "format_valid",
        train_payload["format_valid_rate"],
        flush=True,
    )

    elapsed = time.perf_counter() - t0
    summary = {
        "label": label,
        "pilot_diagnostic": True,
        "not_a_finished_seed": True,
        "pilot_cap_updates": PILOT_UPDATES,
        "arm": arm,
        "seed": seed,
        "updates": global_step,
        "config_path": str(config_path) if config_path else "unavailable",
        "K": 4,
        "md_mode": mode,
        "md_layers": list(cfg["md"]["layers"]),
        "elapsed_s": elapsed,
        "mean_step_seconds": (sum(step_seconds) / len(step_seconds)) if step_seconds else UNAVAILABLE,
        "resumed": resumed,
        "schedule": live,
        "length_bucket": False,
        "skip_padded_predictor": True,
        "activation_checkpoint": True,
        "lora_dropout": 0.1,
        "n_train_pretok": len(train_records),
        "n_val_pretok": len(val_records),
        "init_hash": init_hash,
        "vram": vram_fields(),
        "gpu": gpu_query(),
        "batch_note": batch_note,
        "checkpoint_last": str(ckpt_path),
        "val": val_payload,
        "train_eval": train_payload,
        "last_row": last_merged,
        "note": (
            "3000-update capped pilot on production ramps 30090 / 15045 / warmup 900 / "
            "lambda_j 3000. Not 10 epochs. Short 3000-update pilot, not a finished full training run. Train-eval is a 128-example "
            "train-split diagnostic, not a test score."
        ),
    }
    write_json(run_dir / "summary.json", summary)
    write_json(
        run_dir / "manifest.json",
        {"label": label, "assets": assets, "schedule": live, "summary": summary},
    )
    print("wrote", run_dir, json.dumps({"updates": global_step, "md_mode": mode}), flush=True)
    return 0
