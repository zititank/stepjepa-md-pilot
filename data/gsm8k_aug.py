"""
Purpose: Load public GSM8k-Aug parquet. Does not invent rows.
Inputs: Local parquet under data/gsm8k-aug/, or a download flag.
Outputs: Records with question, gold steps, and answer.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
S0 = "start ."
SCHEMA = ("question", "steps", "answer")
HUB_ID = "whynlp/gsm8k-aug"
HUB_REVISION = "62440e946e84a628b900b1777447cb06e31cad94"
SPLIT_FILES = {
    "train": "data/train-00000-of-00001.parquet",
    "validation": "data/validation-00000-of-00001.parquet",
    "val": "data/validation-00000-of-00001.parquet",
    "test": "data/test-00000-of-00001.parquet",
}
SPLIT_COUNTS = {"train": 385620, "validation": 500, "val": 500, "test": 1319}
LOCAL_DIR = ROOT / "data" / "gsm8k-aug"


def parse_source_row(row, idx, split="train"):
    missing = [key for key in SCHEMA if key not in row]
    if missing:
        raise ValueError(f"row {idx} missing {missing}; schema ASSUMPTION is {SCHEMA}")
    steps = row["steps"]
    if not isinstance(steps, list) or not steps:
        raise ValueError(f"row {idx} has no gold steps")
    clean = []
    for step in steps:
        text = str(step).strip()
        if not text:
            continue
        clean.append(text)
    # Empty step strings exist in the public Hub dump. Keep the row so the
    # loaded split still has the paper counts; training skips empty gold_steps.
    answer = str(row["answer"]).strip()
    if not answer:
        raise ValueError(f"row {idx} has an empty answer")
    rec_id = row.get("id") or f"{split}-{idx}"
    return {
        "id": rec_id,
        "x": str(row["question"]).strip(),
        "s0": S0,
        "gold_steps": clean,
        "y": answer,
        "split": split,
    }


def load_jsonl(path, split="train"):
    records = []
    for i, line in enumerate(Path(path).read_text().splitlines()):
        if not line.strip():
            continue
        records.append(parse_source_row(json.loads(line), i, split=split))
    return records


def load_json(path, split="train"):
    payload = json.loads(Path(path).read_text())
    if isinstance(payload, dict) and "data" in payload:
        payload = payload["data"]
    if not isinstance(payload, list):
        raise ValueError("JSON dataset must be a list of rows")
    return [parse_source_row(row, i, split=split) for i, row in enumerate(payload)]


def load_parquet(path, split="train"):
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise ImportError("pyarrow is required to read GSM8k-Aug parquet") from exc
    table = pq.read_table(path)
    rows = table.to_pylist()
    records = [parse_source_row(row, i, split=split) for i, row in enumerate(rows)]
    load_parquet.last_source_rows = len(rows)
    load_parquet.last_skipped = sum(1 for rec in records if not rec["gold_steps"])
    return records


def parquet_path(split, data_dir=None):
    split = "validation" if split == "val" else split
    if split not in ("train", "validation", "test"):
        raise ValueError(f"unknown split {split}")
    root = Path(data_dir) if data_dir else LOCAL_DIR
    name = {
        "train": "train-00000-of-00001.parquet",
        "validation": "validation-00000-of-00001.parquet",
        "test": "test-00000-of-00001.parquet",
    }[split]
    return root / "data" / name


def download_gsm8k_aug(data_dir=None, revision=HUB_REVISION):
    """Download the public Hub parquet splits. Does not upload."""
    from huggingface_hub import hf_hub_download
    import shutil

    root = Path(data_dir) if data_dir else LOCAL_DIR
    root.mkdir(parents=True, exist_ok=True)
    written = {}
    for split in ("train", "validation", "test"):
        dest = parquet_path(split, root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.is_file() and dest.stat().st_size > 0:
            written[split] = str(dest)
            continue
        cached = hf_hub_download(
            repo_id=HUB_ID,
            repo_type="dataset",
            filename=SPLIT_FILES[split],
            revision=revision,
        )
        shutil.copy2(cached, dest)
        written[split] = str(dest)
    return written


def load_split(split="train", data_dir=None, download=False):
    """Load a real GSM8k-Aug split. Train must be 385,620 rows."""
    split_key = "validation" if split == "val" else split
    path = parquet_path(split_key, data_dir)
    if (not path.is_file() or path.stat().st_size == 0) and download:
        download_gsm8k_aug(data_dir=data_dir)
    if not path.is_file() or path.stat().st_size == 0:
        raise FileNotFoundError(
            f"{path} is not local. Download {HUB_ID} revision {HUB_REVISION}."
        )
    records = load_parquet(path, split=split_key)
    expected = SPLIT_COUNTS[split_key]
    if len(records) != expected:
        raise ValueError(
            f"{split_key} has {len(records)} rows; expected {expected} from {HUB_ID}"
        )
    skipped = getattr(load_parquet, "last_skipped", 0)
    if skipped:
        print(
            "loaded",
            split_key,
            len(records),
            "rows;",
            skipped,
            "have empty gold steps and will be skipped during smoke sampling",
        )
    return records


def load_records(path=None, split="train"):
    if path is None:
        fixture = ROOT / "data" / "fixture.jsonl"
        print("mode fixture: loading", fixture)
        return load_jsonl(fixture, split="fixture")
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is not local. Full GSM8k-Aug is not downloaded in this MVP."
        )
    if path.suffix == ".jsonl":
        return load_jsonl(path, split=split)
    if path.suffix == ".json":
        return load_json(path, split=split)
    if path.suffix == ".parquet":
        return load_parquet(path, split=split)
    raise ValueError("loader accepts .json, .jsonl, or .parquet")


def record_fits(rec, tokenize, cfg):
    """True if the official canvases can hold this row. Overflow is rejected."""
    if not rec.get("gold_steps"):
        return False
    eos = cfg["checkpoint"]["eos_token_id"]
    l_s = cfg["canvases"]["L_s"]
    l_a = cfg["canvases"]["L_a"]
    cot_cap = cfg["canvases"]["cot_token_cap"]
    s0 = tokenize(rec["s0"]) + [eos]
    if len(s0) > l_s:
        return False
    for step in rec["gold_steps"]:
        if len(tokenize(step) + [eos]) > l_s:
            return False
    if len(tokenize(rec["y"]) + [eos]) > l_a:
        return False
    cot = tokenize(" ".join(rec["gold_steps"] + [rec["y"]])) + [eos]
    if len(cot) > cot_cap:
        return False
    return True
