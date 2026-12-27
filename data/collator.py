"""
Purpose: Pad token canvases. Rejects a record that does not fit. Does not truncate.
Inputs: Token id lists and pad id.
Outputs: Padded canvases and masks.
"""

from __future__ import annotations


def pad_ids(ids, length, pad_id):
    if pad_id == 32000:
        raise ValueError("pad id 32000 is the MDM mask token")
    if len(ids) > length:
        raise ValueError(f"sequence length {len(ids)} exceeds canvas {length}")
    pad = length - len(ids)
    return list(ids) + [pad_id] * pad, [1] * len(ids) + [0] * pad


def with_eos(ids, eos_id):
    if eos_id == 32000:
        raise ValueError("eos/pad id 32000 is the MDM mask token")
    return list(ids) + [int(eos_id)]


def collate_records(records, tokenize, pad_id, l_s, l_a, cot_cap, eos_id=None):
    if eos_id is None:
        eos_id = pad_id
    batch = {
        "x_ids": [],
        "x_mask": [],
        "s0_ids": [],
        "s0_mask": [],
        "step_ids": [],
        "step_mask": [],
        "answer_ids": [],
        "answer_mask": [],
        "cot_ids": [],
        "cot_mask": [],
        "trace_length": [],
        "answers": [],
        "ids": [],
    }
    max_x = 1
    encoded = []
    for rec in records:
        if "x_ids" in rec and "step_token_ids" in rec:
            x_ids = list(rec["x_ids"])
            s0_ids = list(rec["s0_ids"])
            steps = [list(step) for step in rec["step_token_ids"]]
            answer = list(rec["answer_ids"])
            cot = list(rec["cot_ids"])
        else:
            x_ids = tokenize(rec["x"])
            s0_ids = with_eos(tokenize(rec["s0"]), eos_id)
            steps = [with_eos(tokenize(step), eos_id) for step in rec["gold_steps"]]
            answer = with_eos(tokenize(rec["y"]), eos_id)
            cot = with_eos(tokenize(" ".join(rec["gold_steps"] + [rec["y"]])), eos_id)
        if len(s0_ids) > l_s:
            raise ValueError("s0 exceeds L_s")
        for step in steps:
            if len(step) > l_s:
                raise ValueError("gold step exceeds L_s")
        if len(answer) > l_a:
            raise ValueError("answer exceeds L_a")
        if len(cot) > cot_cap:
            raise ValueError("cot trace exceeds cap")
        max_x = max(max_x, len(x_ids), 1)
        encoded.append((x_ids, s0_ids, steps, answer, cot, rec))
    max_t = max(len(rec["gold_steps"]) for rec in records)
    for x_ids, s0_ids, steps, answer, cot, rec in encoded:
        x_pad, x_mask = pad_ids(x_ids, max_x, pad_id)
        s0_pad, s0_mask = pad_ids(s0_ids, l_s, pad_id)
        step_pad = []
        step_mask = []
        for t in range(max_t):
            if t < len(steps):
                ids, mask = pad_ids(steps[t], l_s, pad_id)
            else:
                ids, mask = [pad_id] * l_s, [0] * l_s
            step_pad.append(ids)
            step_mask.append(mask)
        ans_pad, ans_mask = pad_ids(answer, l_a, pad_id)
        cot_pad, cot_mask = pad_ids(cot, cot_cap, pad_id)
        batch["x_ids"].append(x_pad)
        batch["x_mask"].append(x_mask)
        batch["s0_ids"].append(s0_pad)
        batch["s0_mask"].append(s0_mask)
        batch["step_ids"].append(step_pad)
        batch["step_mask"].append(step_mask)
        batch["answer_ids"].append(ans_pad)
        batch["answer_mask"].append(ans_mask)
        batch["cot_ids"].append(cot_pad)
        batch["cot_mask"].append(cot_mask)
        batch["trace_length"].append(len(rec["gold_steps"]))
        batch["answers"].append(rec["y"])
        batch["ids"].append(rec["id"])
    return batch
