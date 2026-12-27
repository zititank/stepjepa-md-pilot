"""
Purpose: Pad-skip check. Dropout off. CPU fixture. Not a timing claim.
Inputs: CPU fixture.
Outputs: Pass/fail on stdout.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ATOL = 1e-5
RTOL = 1e-4
GRAD_ATOL = 2e-4
GRAD_RTOL = 2e-3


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

    def make(skip):
        c = dict(cfg)
        c["runtime"] = dict(cfg.get("runtime") or {})
        c["runtime"]["activation_checkpoint"] = False
        c["runtime"]["skip_padded_predictor"] = skip
        c["lora"] = dict(cfg["lora"])
        c["lora"]["dropout"] = 0.0
        set_seed(0)
        model = StepJEPA(c, arm="A", load_pretrained=False, root=ROOT)
        model.train()
        return model

    base = make(False)
    opt = make(True)
    opt.load_state_dict(base.state_dict())
    batch = to_device_batch(collate_stepjepa(records, base, cfg), torch.device("cpu"))
    torch.manual_seed(1)
    p0 = base.forward_train(batch, 3000, 30120, p_ro_override=0.35)
    torch.manual_seed(1)
    p1 = opt.forward_train(batch, 3000, 30120, p_ro_override=0.35)
    ok = True
    tl = batch["trace_length"]
    for t in range(p0["tf_pred"].shape[1]):
        keep = tl > t
        if keep.any() and not torch.allclose(
            p0["tf_pred"][keep, t], p1["tf_pred"][keep, t], atol=ATOL, rtol=RTOL
        ):
            ok = False
            print("tf mismatch", t)
    for key in ("total", "jepa", "sigreg", "rec", "pdec", "done", "ans", "cot"):
        if not torch.allclose(p0[key], p1[key], atol=ATOL, rtol=RTOL):
            ok = False
            print("loss mismatch", key, float((p0[key] - p1[key]).abs()))
    p0["total"].backward()
    p1["total"].backward()
    for (name, a), (_, b) in zip(base.named_parameters(), opt.named_parameters()):
        if a.grad is None:
            continue
        if not torch.allclose(a.grad, b.grad, atol=GRAD_ATOL, rtol=GRAD_RTOL):
            ok = False
            print("grad mismatch", name)
    print("ok pad_skip" if ok else "FAIL pad_skip")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
