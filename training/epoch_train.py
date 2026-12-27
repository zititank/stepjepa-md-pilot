"""
Purpose: Arm A 10-epoch trainer. CUDA only. Included for the full recipe. Not a finished full training run.
Inputs: Default config, pretok cache, CUDA.
Outputs: Epoch checkpoints and cadence metrics.
"""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import torch
from torch.optim import AdamW

from data.buckets import window_bucket_batches
from data.gsm8k_aug import load_split
from data.pretokenize import ensure_pretokenized
from evaluate import run_cadence, run_final_test
from training.collect import (
    append_train_csv,
    model_hash,
    reset_vram,
    vram_fields,
    write_json,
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
from training.precision import maybe_fused_adamw_kwargs
from training.schedule import schedule_from_config, updates_per_epoch
from training.trainer import (
    build_model,
    cosine_lr,
    param_groups,
    set_seed,
)

PAPER_N_TRAIN = 385620
PRETOK_N_TRAIN = 385246
PRETOK_N_VAL = 494


def live_schedule(cfg, n_train_live):
    """Clock from the rows the trainer actually iterates. Paper yaml n_train stays 385620."""
    paper = schedule_from_config(cfg)
    effective = int(cfg["optimizer"]["effective_batch"])
    micro = int(cfg["optimizer"]["microbatch"])
    accum = int(cfg["optimizer"]["grad_accumulation"])
    drop_last = bool(cfg["schedule"]["drop_last"])
    n_micro = int(n_train_live) // micro
    updates = n_micro // accum
    if drop_last:
        updates = min(updates, updates_per_epoch(n_train_live, effective, drop_last=True))
    epochs = int(cfg["schedule"]["epochs"])
    total = updates * epochs
    return {
        "paper_n_train": int(paper["n_train"]),
        "paper_updates_per_epoch": int(paper["updates_per_epoch"]),
        "paper_total_updates": int(paper["total_updates"]),
        "paper_p_ro_ramp_steps": int(paper["p_ro_ramp_steps"]),
        "n_train_live": int(n_train_live),
        "effective_batch": effective,
        "microbatch": micro,
        "grad_accumulation": accum,
        "drop_last": drop_last,
        "remainder_live": int(n_train_live) % effective,
        "updates_per_epoch": updates,
        "warmup_steps": int(cfg["schedule"]["warmup_steps"]),
        "lambda_j_ramp_steps": int(cfg["losses"]["lambda_j_ramp_steps"]),
        "epochs": epochs,
        "total_updates": total,
        "p_ro_peak": float(cfg["losses"]["p_ro"]),
        "p_ro_ramp_steps": total // 2,
        "rule": (
            f"live pretok rows {n_train_live}: {n_micro} micros of {micro}, "
            f"{updates} updates/epoch with drop_last; remainder "
            f"{int(n_train_live) - updates * effective} unused rows per epoch"
        ),
    }


def plan_microbatches(records, micro, seed, epoch, length_bucket):
    epoch_seed = int(seed) + int(epoch) - 1
    if length_bucket:
        return window_bucket_batches(records, micro, epoch_seed)
    order = shuffled_indices(len(records), epoch_seed)
    return [
        [records[i] for i in order[j : j + micro]]
        for j in range(0, len(order) - micro + 1, micro)
    ]


def save_checkpoint(path, model, arm, seed, epoch, step, val_accuracy):
    path = Path(path)
    torch.save(
        {
            "arm": arm,
            "seed": seed,
            "epoch": int(epoch),
            "step": int(step),
            "val_accuracy": val_accuracy,
            "state_dict": model.state_dict(),
        },
        path,
    )
    return str(path)


def load_state(path, model, device):
    payload = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(payload["state_dict"])
    return payload


def rng_state():
    payload = {
        "python": random.getstate(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        payload["cuda"] = torch.cuda.get_rng_state_all()
    return payload


def restore_rng_state(payload):
    random.setstate(payload["python"])
    rng = payload["torch"]
    if not torch.is_tensor(rng):
        rng = torch.as_tensor(rng, dtype=torch.uint8)
    torch.set_rng_state(rng.cpu())
    if torch.cuda.is_available() and payload.get("cuda") is not None:
        torch.cuda.set_rng_state_all(payload["cuda"])


def save_train_checkpoint(
    path,
    model,
    optimizer,
    arm,
    seed,
    epoch,
    step,
    cursor,
    val_accuracy,
    cfg,
):
    """3K/pilot checkpoint. Restores step, model, optimizer, and RNG."""
    from load_config import md_mode
    from training.trainer import cosine_lr

    path = Path(path)
    warmup = int(cfg["schedule"]["warmup_steps"])
    torch.save(
        {
            "arm": arm,
            "seed": seed,
            "epoch": int(epoch),
            "step": int(step),
            "cursor": int(cursor),
            "val_accuracy": val_accuracy,
            "state_dict": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "rng": rng_state(),
            "md": {"mode": md_mode(cfg), "layers": list(cfg["md"]["layers"])},
            "K": int(cfg["stepjepa"]["K"]),
            "lr_scale": cosine_lr(max(int(step) - 1, 0), warmup, 30090),
            "config": {
                "md": cfg.get("md"),
                "K": int(cfg["stepjepa"]["K"]),
                "label": cfg.get("label"),
            },
        },
        path,
    )
    return str(path)


def load_train_checkpoint(path, model, optimizer=None, restore_rng=False):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["state_dict"])
    if optimizer is not None:
        if "optimizer" not in payload:
            raise RuntimeError(f"{path} has no optimizer state; cannot resume training")
        optimizer.load_state_dict(payload["optimizer"])
    if restore_rng:
        if "rng" not in payload:
            raise RuntimeError(f"{path} has no RNG state; cannot resume training")
        restore_rng_state(payload["rng"])
    return payload


def run_arm_a_epochs(cfg, seed=0, run_dir=None, root=None):
    if not torch.cuda.is_available():
        raise SystemExit("Arm A epoch training requires CUDA")
    root = Path(root) if root else Path(__file__).resolve().parents[1]
    run_dir = Path(run_dir) if run_dir else root / "runs" / "arm_a_epoch" / "A" / str(seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    torch.backends.cuda.enable_math_sdp(True)

    runtime = cfg.get("runtime") or {}
    length_bucket = bool(runtime.get("length_bucket", False))
    if length_bucket:
        raise SystemExit("Arm A reproduction requires runtime.length_bucket false")
    if not bool(runtime.get("skip_padded_predictor", True)):
        raise SystemExit("Arm A reproduction requires skip_padded_predictor true")
    if not bool(runtime.get("activation_checkpoint", True)):
        raise SystemExit("Arm A reproduction requires activation_checkpoint true")
    precision = str(runtime.get("precision", "float32")).lower()
    if precision not in ("float32", "fp32"):
        raise SystemExit("Arm A epoch training stays FP32")
    if float(cfg["losses"]["p_ro"]) != 0.35:
        raise SystemExit("production p_ro must be 0.35")
    if float(cfg["lora"]["dropout"]) != 0.1:
        raise SystemExit("LoRA dropout must be 0.1")
    if int(cfg["schedule"]["epochs"]) != 10:
        raise SystemExit("Arm A reproduction uses 10 epochs")

    assets = ensure_assets(root, cfg)
    micro, accum, effective, batch_note = smoke_batch_plan(cfg, "A")
    set_seed(seed)
    train_loaded = load_split("train", data_dir=root / "data" / "gsm8k-aug", download=False)
    val_loaded = load_split("validation", data_dir=root / "data" / "gsm8k-aug", download=False)
    test_records = load_split("test", data_dir=root / "data" / "gsm8k-aug", download=False)
    if len(train_loaded) != PAPER_N_TRAIN:
        raise RuntimeError(f"train loader returned {len(train_loaded)} rows, not {PAPER_N_TRAIN}")

    model = build_model(cfg, "A", load_pretrained=True, root=root).to(device)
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
        raise RuntimeError(
            f"pretok train rows {len(train_records)} != pinned cache {PRETOK_N_TRAIN}"
        )
    if len(val_records) != PRETOK_N_VAL:
        raise RuntimeError(
            f"pretok val rows {len(val_records)} != pinned cache {PRETOK_N_VAL}"
        )
    if not str(model.backbone.weight_status).startswith("loaded"):
        raise RuntimeError(f"pretrained load failed: {model.backbone.weight_status}")
    if not str(model.backbone.tokenizer_status).startswith("official:"):
        raise RuntimeError(f"official tokenizer missing: {model.backbone.tokenizer_status}")

    live = live_schedule(cfg, len(train_records))
    write_json(run_dir / "schedule_live.json", live)
    total_steps = int(live["total_updates"])
    updates_per_epoch = int(live["updates_per_epoch"])
    warmup = int(live["warmup_steps"])
    flush_every = int(runtime.get("csv_flush_every", 20))
    clip_limit = float(cfg["optimizer"]["grad_clip"])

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
        },
    )
    optimizer = AdamW(
        param_groups(model, cfg, "A"),
        betas=(cfg["optimizer"]["beta1"], cfg["optimizer"]["beta2"]),
        eps=cfg["optimizer"]["epsilon"],
        **maybe_fused_adamw_kwargs(device),
    )
    reset_vram()
    csv_path = run_dir / "train_metrics.csv"
    if csv_path.exists():
        csv_path.unlink()

    global_step = 0
    best_acc = None
    best_epoch = None
    last_val = None
    t0 = time.perf_counter()
    model.train()
    for epoch in range(1, int(live["epochs"]) + 1):
        microbatches = plan_microbatches(
            train_records, micro, seed, epoch, length_bucket=False
        )
        need = updates_per_epoch * accum
        if len(microbatches) < need:
            raise RuntimeError(
                f"epoch {epoch}: need {need} microbatches, have {len(microbatches)}"
            )
        cursor = 0
        for _update in range(updates_per_epoch):
            step_t0 = time.perf_counter()
            optimizer.zero_grad()
            micro_rows = []
            for _accum_i in range(accum):
                batch_recs = microbatches[cursor]
                cursor += 1
                loss, row = microbatch_loss(
                    model, batch_recs, cfg, "A", device, global_step, total_steps
                )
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
            merged = average_rows(micro_rows)
            merged.update(
                {
                    "step": global_step + 1,
                    "arm": "A",
                    "lr": optimizer.param_groups[0]["lr"],
                    "grad_norm": grad_norm,
                    "clip_event": int(grad_norm > clip_limit),
                    "effective_batch": effective,
                }
            )
            append_train_csv(
                csv_path, merged, flush=((global_step + 1) % flush_every == 0)
            )
            global_step += 1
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
                    f"{time.perf_counter() - step_t0:.3f}",
                    flush=True,
                )

        cadence = run_cadence(
            epoch,
            model,
            val_records,
            cfg,
            "A",
            seed,
            run_dir,
            device,
            split="val",
        )
        last_val = cadence.get("summary") or {}
        val_acc = last_val.get("accuracy")
        write_json(
            run_dir / f"val_epoch_{epoch}.json",
            {"epoch": epoch, "step": global_step, "summary": last_val},
        )
        save_checkpoint(
            run_dir / "checkpoint_last.pt",
            model,
            "A",
            seed,
            epoch,
            global_step,
            val_acc,
        )
        if val_acc is not None and (best_acc is None or float(val_acc) > float(best_acc)):
            best_acc = float(val_acc)
            best_epoch = epoch
            save_checkpoint(
                run_dir / "checkpoint_best.pt",
                model,
                "A",
                seed,
                epoch,
                global_step,
                best_acc,
            )
        print(
            "epoch",
            epoch,
            "val_accuracy",
            val_acc,
            "best_epoch",
            best_epoch,
            "best_accuracy",
            best_acc,
            flush=True,
        )
        model.train()

    if best_epoch is None:
        raise RuntimeError("val selection produced no best checkpoint")
    load_state(run_dir / "checkpoint_best.pt", model, device)
    test_summary = run_final_test(
        model, test_records, cfg, "A", seed, device, run_dir
    )
    elapsed = time.perf_counter() - t0
    summary = {
        "label": "mvp_under_logged_assumptions",
        "arm": "A",
        "seed": seed,
        "epochs": int(live["epochs"]),
        "steps": global_step,
        "elapsed_s": elapsed,
        "best_epoch": best_epoch,
        "best_val_accuracy": best_acc,
        "last_val": last_val,
        "test": test_summary,
        "schedule": live,
        "length_bucket": False,
        "skip_padded_predictor": True,
        "activation_checkpoint": True,
        "lora_dropout": 0.1,
        "n_train_loaded": PAPER_N_TRAIN,
        "n_train_pretok": len(train_records),
        "n_val_pretok": len(val_records),
        "n_test": len(test_records),
        "init_hash": init_hash,
        "vram": vram_fields(),
        "gpu": gpu_query(),
        "batch_note": batch_note,
        "checkpoint_best": str(run_dir / "checkpoint_best.pt"),
        "checkpoint_last": str(run_dir / "checkpoint_last.pt"),
        "note": (
            "Arm A 10-epoch MVP under logged assumptions. "
            "One seed is not a finished multi-seed mean. Do not treat this as a paper reproduction score."
        ),
    }
    write_json(run_dir / "summary.json", summary)
    write_json(
        run_dir / "manifest.json",
        {
            "label": "arm_a_10epoch",
            "assets": assets,
            "schedule": live,
            "summary": summary,
        },
    )
    print("wrote", run_dir, json.dumps({"best_epoch": best_epoch, "best_val": best_acc}), flush=True)
    return 0
