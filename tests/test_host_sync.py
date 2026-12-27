"""
Purpose: Host-sync loss and packing rewrites must match the old reductions.
Inputs: CPU tensors.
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

    from training import losses, losses_reference

    p_done = torch.tensor([[0.2, 0.8, 0.1, 0.1], [0.3, 0.1, 0.1, 0.1]])
    t_len = torch.tensor([2, 1])
    ok = bool(
        torch.allclose(
            losses_reference.halt_loss(p_done, t_len),
            losses.halt_loss(p_done, t_len),
            atol=1e-5,
            rtol=1e-4,
        )
    )
    pred = torch.randn(2, 3, 2, 4)
    gold = torch.randn(2, 3, 2, 4)
    terms = [
        losses_reference.jepa_loss(pred[b, : int(t_len[b])], gold[b, : int(t_len[b])])
        for b in range(2)
    ]
    ok = ok and bool(
        torch.allclose(
            torch.stack(terms).mean(),
            losses.jepa_loss_batch(pred, gold, t_len),
            atol=1e-5,
            rtol=1e-4,
        )
    )
    print("ok host_sync" if ok else "FAIL host_sync")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
