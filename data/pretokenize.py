"""
Purpose: Pretokenize GSM8k-Aug once. Training reads ids and does not retokenize.
Inputs: Records, tokenizer, canvas limits.
Outputs: data/cache/{train,validation}.jsonl.
"""

from __future__ import annotations

import json
from pathlib import Path

from data.collator import with_eos
from data.gsm8k_aug import record_fits

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "cache"


def cache_path(split, cache_dir=None):
    root = Path(cache_dir) if cache_dir else CACHE_DIR
    return root / f"{split}.jsonl"


def encode_record(rec, tokenize, cfg):
    eos = cfg["checkpoint"]["eos_token_id"]
    steps = [with_eos(tokenize(step), eos) for step in rec["gold_steps"]]
    return {
        "id": rec["id"],
        "x": rec["x"],
        "s0": rec["s0"],
        "gold_steps": rec["gold_steps"],
        "y": rec["y"],
        "split": rec.get("split"),
        "x_ids": tokenize(rec["x"]),
        "s0_ids": with_eos(tokenize(rec["s0"]), eos),
        "step_token_ids": steps,
        "answer_ids": with_eos(tokenize(rec["y"]), eos),
        "cot_ids": with_eos(tokenize(" ".join(rec["gold_steps"] + [rec["y"]])), eos),
        "trace_length": len(rec["gold_steps"]),
        "x_len": None,
    }


def pretokenize_records(records, tokenize, cfg, skip_overflow=True):
    rows = []
    skipped = 0
    for rec in records:
        if skip_overflow and not record_fits(rec, tokenize, cfg):
            skipped += 1
            continue
        row = encode_record(rec, tokenize, cfg)
        row["x_len"] = len(row["x_ids"])
        rows.append(row)
    return rows, skipped


def write_cache(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    return path


def load_cache(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def ensure_pretokenized(records, tokenize, cfg, split, cache_dir=None, rebuild=False):
    path = cache_path(split, cache_dir)
    if path.is_file() and not rebuild:
        return load_cache(path), path, 0
    rows, skipped = pretokenize_records(records, tokenize, cfg, skip_overflow=True)
    write_cache(rows, path)
    return rows, path, skipped
