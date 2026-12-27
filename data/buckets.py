"""
Purpose: Optional length bucketing. Published pilots shuffle, then chunk.
Inputs: Records and a window size.
Outputs: Index batches.
"""

from __future__ import annotations

import random


def window_bucket_batches(records, micro, seed, window_mult=4):
    """Yield microbatches with less mixed T than a pure shuffle.

    The epoch order stays a seed shuffle. Inside each window of
    `micro * window_mult` rows, examples are sorted by (trace_length, |x|)
    before chunking. SIGReg still sees physical microbatches of size `micro`.
    """
    if micro <= 0:
        raise ValueError("micro must be positive")
    order = list(range(len(records)))
    rng = random.Random(seed)
    rng.shuffle(order)
    window = max(micro, micro * int(window_mult))
    batches = []
    for start in range(0, len(order), window):
        chunk = order[start : start + window]
        chunk.sort(
            key=lambda i: (
                int(records[i].get("trace_length") or len(records[i]["gold_steps"])),
                int(records[i].get("x_len") or 0),
            )
        )
        for j in range(0, len(chunk), micro):
            batch_idx = chunk[j : j + micro]
            if len(batch_idx) < micro:
                continue
            batches.append([records[i] for i in batch_idx])
    rng.shuffle(batches)
    return batches
