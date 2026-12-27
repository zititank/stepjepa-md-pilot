"""
Purpose: KV greedy tokens must match the full-forward canvas decode.
Inputs: CPU fixture.
Outputs: Pass/fail on stdout.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    try:
        import torch
    except ImportError:
        print("BLOCKED: torch missing")
        return 0

    from data.gsm8k_aug import load_records
    from load_config import load_config
    from model.stepjepa import StepJEPA
    from training.trainer import collate_stepjepa, set_seed, to_device_batch

    cfg = load_config()
    c = dict(cfg)
    c["runtime"] = dict(cfg.get("runtime") or {})
    c["runtime"]["activation_checkpoint"] = False
    c["lora"] = dict(cfg["lora"])
    c["lora"]["dropout"] = 0.0
    set_seed(0)
    model = StepJEPA(c, arm="A", load_pretrained=False, root=ROOT)
    model.eval()
    rec = load_records()[0]
    batch = to_device_batch(collate_stepjepa([rec], model, cfg), torch.device("cpu"))
    with torch.no_grad():
        gold = model.encode_steps(
            batch["s0_ids"],
            batch["s0_mask"],
            batch["step_ids"],
            batch["step_mask"],
            batch["trace_length"],
        )
        delta = torch.zeros(1, dtype=torch.long)
        tf_pred, _ = model.teacher_forced(
            batch["x_ids"], batch["x_mask"], gold, delta, batch["trace_length"]
        )
        chain = tf_pred[:, : int(batch["trace_length"][0])]
        max_len = cfg["canvases"]["L_a"]
        eos = model.backbone.eos_id
        pad = model.backbone.pad_id
        canvas = torch.full((1, max_len), pad, dtype=torch.long)
        mask = torch.zeros(1, max_len, dtype=torch.long)
        full_tokens = []
        for j in range(max_len):
            logits = model.readout.forward(
                batch["x_ids"], batch["x_mask"], chain, canvas, mask, delta
            )
            token = int(logits[:, j].argmax(-1).item())
            if token == eos:
                break
            full_tokens.append(token)
            canvas[0, j] = token
            mask[0, j] = 1
        kv_tokens = model.readout.greedy(
            batch["x_ids"], batch["x_mask"], chain, delta, max_len, eos, pad
        )[0]
    ok = full_tokens == kv_tokens
    print("ok kv_greedy" if ok else "FAIL kv_greedy")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
