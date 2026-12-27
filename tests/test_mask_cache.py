"""
Purpose: Mask cache must match the reference masks and stay pad-specific.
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

    from model import modules, modules_reference

    device = torch.device("cpu")
    dtype = torch.float32
    x_keep = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]], dtype=torch.long)
    pred_new = modules.predictor_mask(2, 5, 3, 2, x_keep, device, dtype, True)
    pred_old = modules_reference.predictor_mask(2, 5, 3, 2, x_keep, device, dtype, True)
    ok = bool(torch.equal(pred_old, pred_new))
    text_keep = torch.tensor([[1, 1, 0, 0], [1, 0, 0, 0]])
    ok = ok and bool(
        torch.equal(
            modules.decoder_mask(2, 2, 4, text_keep, device, dtype),
            modules_reference.decoder_mask(2, 2, 4, text_keep, device, dtype),
        )
    )
    print("ok mask_cache" if ok else "FAIL mask_cache")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
