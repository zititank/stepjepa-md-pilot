"""
Purpose: Toy CPU path: tokenize, encode, predict, decode, readout. Not a train run.
Inputs: Fixture rows and the default config.
Outputs: runs/toy/record.json and runs/toy/eval.jsonl.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def _torch_or_block():
    try:
        import torch
    except ImportError:
        print("BLOCKED: PyTorch is not importable in", sys.executable)
        return None
    return torch


def to_device_batch(raw, torch, device):
    batch = {}
    for key, value in raw.items():
        if key in ("answers", "ids"):
            batch[key] = value
        else:
            batch[key] = torch.tensor(value, device=device)
    return batch


def main():
    torch = _torch_or_block()
    from data.collator import collate_records
    from data.gsm8k_aug import load_records
    from load_config import load_config
    from training.collect import eval_row, write_json, write_jsonl
    from training.metrics import numeric_match

    cfg = load_config()
    records = load_records()
    run_dir = ROOT / "runs" / "toy"
    run_dir.mkdir(parents=True, exist_ok=True)

    blocked = []
    if torch is None:
        blocked.append("pytorch")
        write_json(
            run_dir / "record.json",
            {
                "status": "blocked",
                "blocked": blocked,
                "fixture_n": len(records),
                "note": "shape smoke needs torch",
            },
        )
        print("wrote", run_dir / "record.json")
        return 1

    from model.stepjepa import StepJEPA

    device = torch.device("cpu")
    model = StepJEPA(cfg, arm="A", load_pretrained=True, root=ROOT)
    model.to(device)
    model.eval()
    model.backbone.print_audit()
    if not str(model.backbone.weight_status).startswith("loaded"):
        blocked.append("pretrained_weights")
    if "dummy" in model.backbone.tokenizer_status:
        blocked.append("official_tokenizer")

    rec = records[0]
    raw = collate_records(
        [rec],
        model.backbone.tokenize,
        cfg["checkpoint"]["pad_token_id"],
        cfg["canvases"]["L_s"],
        cfg["canvases"]["L_a"],
        cfg["canvases"]["cot_token_cap"],
        eos_id=cfg["checkpoint"]["eos_token_id"],
    )
    batch = to_device_batch(raw, torch, device)
    with torch.no_grad():
        out = model.toy_forward(batch)

    gold = out["gold"]
    z_hat = out["z_hat"]
    dec_logits = out["dec_logits"]
    ans_logits = out["ans_logits"]
    t_len = len(rec["gold_steps"])
    bsz, k, d = 1, cfg["stepjepa"]["K"], cfg["stepjepa"]["d"]
    assert gold.shape == (bsz, 1 + t_len, k, d), gold.shape
    assert z_hat.shape == (bsz, t_len, k, d), z_hat.shape
    assert out["gold_chain"].shape == (bsz, t_len, k, d)
    assert out["pred_chain"].shape == (bsz, t_len, k, d)
    assert dec_logits.shape == (bsz, cfg["canvases"]["L_s"], cfg["checkpoint"]["vocab_size"])
    assert ans_logits.shape == (bsz, cfg["canvases"]["L_a"], cfg["checkpoint"]["vocab_size"])
    assert 0 <= int(out["delta"][0]) <= cfg["stepjepa"]["J"]

    pred_text = model.decode_texts(out["pred_rows"])[0]
    write_jsonl(run_dir / "eval.jsonl", [eval_row(rec, pred_text)])
    record = {
        "status": "ok",
        "blocked": blocked,
        "python": sys.executable,
        "torch": torch.__version__,
        "cuda": bool(torch.cuda.is_available()),
        "weights": model.backbone.weight_status,
        "tokenizer": model.backbone.tokenizer_status,
        "lora_modules": model.backbone.matched_lora,
        "fixture_id": rec["id"],
        "gold_answer": rec["y"],
        "pred_text": pred_text,
        "numeric_match": numeric_match(pred_text, rec["y"]),
        "trace_length": t_len,
        "delta": int(out["delta"][0]),
        "shapes": {
            "gold": list(gold.shape),
            "z_hat": list(z_hat.shape),
            "gold_chain": list(out["gold_chain"].shape),
            "pred_chain": list(out["pred_chain"].shape),
            "dec_logits": list(dec_logits.shape),
            "ans_logits": list(ans_logits.shape),
        },
        "p_done": [float(x) for x in out["p_done"][0].tolist()],
        "note": "random-init or untrained decode is not an accuracy result",
    }
    write_json(run_dir / "record.json", record)
    print("toy shapes", record["shapes"])
    print("blocked", blocked)
    print("wrote", run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
