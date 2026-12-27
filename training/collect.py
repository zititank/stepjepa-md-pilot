"""
Purpose: CSV, JSONL, manifest, and summary writers. Missing values stay unavailable.
Inputs: Metric rows and run metadata.
Outputs: Files under the run directory.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import subprocess
from pathlib import Path

UNAVAILABLE = "unavailable"
TRAIN_FIELDS = (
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
    "grad_norm",
    "clip_event",
    "lr",
    "lambda_j",
    "p_ro",
    "p_ro_realized",
    "effective_batch",
)
EVAL_FIELDS = (
    "example_id",
    "split",
    "gold_answer",
    "parsed_answer",
    "exact_match",
    "format_valid",
    "stop_reason",
    "halt_step",
    "latent_steps",
    "forward_calls",
    "output_tokens",
    "input_tokens",
    "latency_s",
    "gold_step_count",
    "gold_cot_token_count",
    "pred_text",
    "positions_encoder",
    "positions_predictor",
    "positions_decoder",
    "positions_readout",
    "positions_backbone",
)


def missing(value):
    return UNAVAILABLE if value is None else value


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    path = Path(path)
    if not path.is_file():
        return UNAVAILABLE
    return sha256_bytes(path.read_bytes())


def sha256_json(payload):
    blob = json.dumps(payload, sort_keys=True, default=str).encode()
    return sha256_bytes(blob)


def git_commit(start=None):
    cwd = Path(start) if start else Path(__file__).resolve().parents[1]
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(cwd),
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or UNAVAILABLE
    except (OSError, subprocess.CalledProcessError):
        return UNAVAILABLE


def tokenizer_revision(root, cfg):
    tok_dir = Path(root) / cfg["paths"]["tokenizer_dir"]
    tok_json = tok_dir / "tokenizer.json"
    digest = sha256_file(tok_json)
    return {
        "tokenizer_id": cfg["checkpoint"]["tokenizer_id"],
        "files_hash": digest,
        "status": "local_files" if digest != UNAVAILABLE else UNAVAILABLE,
    }


def cpu_name():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.lower().startswith("model name"):
                name = line.split(":", 1)[1].strip()
                if name:
                    return name
    except OSError:
        pass
    return platform.processor() or platform.machine() or UNAVAILABLE


def hardware_info(device):
    info = {
        "device": str(device),
        "cpu": cpu_name(),
        "cuda_available": False,
        "gpu_name": UNAVAILABLE,
    }
    try:
        import torch
    except ImportError:
        return info
    info["cuda_available"] = bool(torch.cuda.is_available())
    if info["cuda_available"]:
        info["gpu_name"] = torch.cuda.get_device_name(0)
    return info


def precision_name(device, cfg=None):
    runtime = (cfg or {}).get("runtime") or {}
    requested = str(runtime.get("precision", "float32")).lower()
    if requested in ("bf16", "bfloat16"):
        return "bfloat16_unaccepted"
    return "float32"


def vram_fields():
    try:
        import torch
    except ImportError:
        return {"peak_allocated_vram": UNAVAILABLE, "peak_reserved_vram": UNAVAILABLE}
    if not torch.cuda.is_available():
        return {"peak_allocated_vram": UNAVAILABLE, "peak_reserved_vram": UNAVAILABLE}
    return {
        "peak_allocated_vram": int(torch.cuda.max_memory_allocated()),
        "peak_reserved_vram": int(torch.cuda.max_memory_reserved()),
    }


def reset_vram():
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def model_hash(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def ab_identity(runs_root, seed):
    runs_root = Path(runs_root)
    hashes = {}
    for arm in ("A", "B"):
        path = runs_root / arm / str(seed) / "manifest.json"
        if not path.is_file():
            return UNAVAILABLE
        hashes[arm] = json.loads(path.read_text()).get("init_hash")
        if not hashes[arm] or hashes[arm] == UNAVAILABLE:
            return UNAVAILABLE
    return hashes["A"] == hashes["B"]


def append_train_csv(path, row, flush=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(TRAIN_FIELDS), extrasaction="ignore")
        if new:
            writer.writeheader()
        writer.writerow({key: row.get(key, UNAVAILABLE) for key in TRAIN_FIELDS})
        if flush:
            f.flush()


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, default=str) + "\n")


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")


def read_jsonl(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def eval_row(rec, pred_text):
    """Toy smoke helper. Full eval rows use example_metrics()."""
    from training.metrics import failure_category, format_valid, numeric_match, parse_number

    parsed = parse_number(pred_text)
    return {
        "id": rec["id"],
        "pred_text": pred_text,
        "gold": rec["y"],
        "parsed_answer": None if parsed is None else str(parsed),
        "numeric_match": numeric_match(pred_text, rec["y"]),
        "format_valid": format_valid(pred_text),
        "failure": failure_category(pred_text, rec["y"]),
    }


def example_metrics(rec, pred_text, compute, split=None):
    from training.metrics import format_valid, numeric_match, parse_number

    parsed = parse_number(pred_text)
    row = {
        "example_id": rec["id"],
        "split": split if split is not None else rec.get("split", UNAVAILABLE),
        "gold_answer": rec["y"],
        "parsed_answer": None if parsed is None else str(parsed),
        "exact_match": numeric_match(pred_text, rec["y"]),
        "format_valid": format_valid(pred_text),
        "gold_step_count": len(rec.get("gold_steps") or []),
        "pred_text": pred_text,
    }
    for key in EVAL_FIELDS:
        if key not in row:
            row[key] = missing(compute.get(key))
    return {key: row.get(key, UNAVAILABLE) for key in EVAL_FIELDS}


def seed_table(arm_dir, current_seed, current_accuracy):
    found = {str(current_seed): current_accuracy}
    arm_dir = Path(arm_dir)
    if arm_dir.is_dir():
        for child in sorted(arm_dir.iterdir()):
            summary_path = child / "summary.json"
            if not child.is_dir() or not summary_path.is_file():
                continue
            payload = json.loads(summary_path.read_text())
            acc = payload.get("accuracy")
            if acc in (None, UNAVAILABLE):
                continue
            found[str(child.name)] = acc
    found[str(current_seed)] = current_accuracy
    seeds = {key: found[key] for key in sorted(found, key=lambda s: int(s) if s.isdigit() else s)}
    if len(seeds) < 3:
        return seeds, UNAVAILABLE, UNAVAILABLE
    values = [float(seeds[key]) for key in list(seeds)[:3]]
    mean = sum(values) / 3.0
    var = sum((x - mean) ** 2 for x in values) / 2.0
    return seeds, mean, math.sqrt(var)


def summarize_rows(rows, arm, seed, arm_dir, split, latent_stats=None):
    n = len(rows)
    n_correct = sum(1 for row in rows if row.get("exact_match") is True)
    n_valid = sum(1 for row in rows if row.get("format_valid") is True)
    accuracy = (n_correct / n) if n else 0.0
    format_valid_rate = (n_valid / n) if n else 0.0
    seeds, mean, std = seed_table(arm_dir, seed, accuracy)
    return {
        "arm": arm,
        "seed": seed,
        "split": split,
        "accuracy": accuracy,
        "n": n,
        "n_correct": n_correct,
        "format_valid_rate": format_valid_rate,
        "seeds": seeds,
        "mean": mean,
        "std": std,
        "n_seeds": len(seeds),
        "latent_stats": latent_stats if latent_stats is not None else UNAVAILABLE,
    }


def build_manifest(
    *,
    arm,
    seed,
    root,
    cfg,
    data_path,
    init_hash,
    device,
    elapsed_s,
    throughput,
    runs_root,
):
    payload = {
        "arm": arm,
        "commit": git_commit(root),
        "dataset_hash": sha256_file(data_path),
        "init_hash": init_hash,
        "ab_identity": UNAVAILABLE,
        "seed": seed,
        "config_hash": sha256_json(cfg),
        "tokenizer_revision": tokenizer_revision(root, cfg),
        "hardware": hardware_info(device),
        "precision": precision_name(device, cfg),
        "elapsed_s": elapsed_s,
        "throughput": throughput,
    }
    payload.update(vram_fields())
    write_json(Path(runs_root) / arm / str(seed) / "manifest.json", payload)
    identity = ab_identity(runs_root, seed)
    for other in ("A", "B"):
        path = Path(runs_root) / other / str(seed) / "manifest.json"
        if not path.is_file():
            continue
        other_payload = json.loads(path.read_text())
        other_payload["ab_identity"] = identity
        write_json(path, other_payload)
        if other == arm:
            payload = other_payload
    return payload
