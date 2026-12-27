"""
Purpose: Encoder-gather check. CPU fixture. Encoder dropout stays off.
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
    records = load_records()

    def make(flag):
        c = dict(cfg)
        c["runtime"] = dict(cfg.get("runtime") or {})
        c["runtime"]["activation_checkpoint"] = False
        c["runtime"]["encode_valid_steps"] = flag
        c["lora"] = dict(cfg["lora"])
        c["lora"]["dropout"] = 0.0
        set_seed(0)
        model = StepJEPA(c, arm="A", load_pretrained=False, root=ROOT)
        model.eval()
        return model

    base = make(False)
    opt = make(True)
    opt.load_state_dict(base.state_dict())
    batch = to_device_batch(collate_stepjepa(records, base, cfg), torch.device("cpu"))
    gold0 = base.encode_steps(
        batch["s0_ids"], batch["s0_mask"], batch["step_ids"], batch["step_mask"], batch["trace_length"]
    )
    gold1 = opt.encode_steps(
        batch["s0_ids"], batch["s0_mask"], batch["step_ids"], batch["step_mask"], batch["trace_length"]
    )
    ok = bool(torch.allclose(gold0, gold1, atol=1e-5, rtol=1e-4))
    torch.manual_seed(1)
    p0 = base.forward_train(batch, 3000, 30120)
    torch.manual_seed(1)
    p1 = opt.forward_train(batch, 3000, 30120)
    for key in ("total", "jepa", "sigreg", "rec", "pdec", "done", "ans", "cot"):
        ok = ok and bool(torch.allclose(p0[key], p1[key], atol=1e-5, rtol=1e-4))
    print("ok encode_gather" if ok else "FAIL encode_gather")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
