"""
Purpose: Optimizer-step counts for the 19M GSM8k recipe. Does not train.
Inputs: Config and live pretok row count.
Outputs: Warmup, ramp, and epoch update counts.
"""

from __future__ import annotations


def updates_per_epoch(n_train, effective_batch, drop_last=True):
    """Optimizer updates in one epoch.

    drop_last=True drops the last incomplete effective batch.
    385620 / 128 = 3012 remainder 84, so drop_last yields 3012.
    """
    n_train = int(n_train)
    effective_batch = int(effective_batch)
    if effective_batch <= 0:
        raise ValueError("effective_batch must be positive")
    if drop_last:
        return n_train // effective_batch
    return (n_train + effective_batch - 1) // effective_batch


def production_total_updates(cfg):
    """Optimizer-update clock for the 10-epoch recipe. Smoke caps do not replace it."""
    return int(schedule_from_config(cfg)["total_updates"])


def p_ro_ramp_steps(cfg):
    """First half of production training. 30120 // 2 = 15060."""
    return production_total_updates(cfg) // 2


def p_ro_at(step, peak, ramp_steps):
    """Linear ramp 0 → peak over the first half of production training.

    `step` is the 0-based optimizer index, same clock as lambda_j_at.
    Reaches `peak` at `ramp_steps` (15060) and stays there afterwards.
    """
    peak = float(peak)
    ramp_steps = int(ramp_steps)
    if peak <= 0.0 or ramp_steps <= 0:
        return 0.0
    return peak * min(1.0, float(step) / float(ramp_steps))


def schedule_from_config(cfg):
    n_train = int(cfg["dataset"]["n_train"])
    effective = int(cfg["optimizer"]["effective_batch"])
    micro = int(cfg["optimizer"]["microbatch"])
    accum = int(cfg["optimizer"]["grad_accumulation"])
    drop_last = bool(cfg["schedule"]["drop_last"])
    updates = updates_per_epoch(n_train, effective, drop_last=drop_last)
    epochs = int(cfg["schedule"]["epochs"])
    return {
        "n_train": n_train,
        "effective_batch": effective,
        "microbatch": micro,
        "grad_accumulation": accum,
        "drop_last": drop_last,
        "remainder": n_train % effective,
        "updates_per_epoch": updates,
        "warmup_steps": int(cfg["schedule"]["warmup_steps"]),
        "lambda_j_ramp_steps": int(cfg["losses"]["lambda_j_ramp_steps"]),
        "epochs": epochs,
        "total_updates": updates * epochs,
        "p_ro_peak": float(cfg["losses"]["p_ro"]),
        "p_ro_ramp_steps": (updates * epochs) // 2,
        "microbatch_drop_last_updates": (n_train // micro) // accum,
        "microbatch_leftover_after_accum": (n_train // micro) % accum,
        "microbatch_remainder": n_train % micro,
        "rule": (
            "drop_last on the effective batch of 128: "
            f"{n_train} // {effective} = {updates}; remainder {n_train % effective} dropped"
            if drop_last
            else f"keep last partial batch: ceil({n_train}/{effective})"
        ),
    }


def milestone_report(cfg):
    """Evaluate warmup, JEPA ramp, and epoch length at the recipe milestones."""
    from training.losses import lambda_j_at
    from training.trainer import cosine_lr

    report = schedule_from_config(cfg)
    total = int(report["total_updates"])
    warmup = int(report["warmup_steps"])
    ramp = int(report["lambda_j_ramp_steps"])
    peak = float(cfg["losses"]["lambda_j_peak"])
    p_ro_peak = float(cfg["losses"]["p_ro"])
    p_ro_ramp = int(report["p_ro_ramp_steps"])
    payload = {
        "updates_per_epoch": report["updates_per_epoch"],
        "warmup_steps": warmup,
        "lambda_j_ramp_steps": ramp,
        "total_updates": total,
        "smoke_steps_do_not_finish_warmup": 450 < warmup,
        "smoke_steps_do_not_finish_jepa_ramp": 450 < ramp,
        "lr_scale": {
            "step_0": cosine_lr(0, warmup, total),
            "step_449": cosine_lr(449, warmup, total),
            "step_899": cosine_lr(899, warmup, total),
            "step_900": cosine_lr(900, warmup, total),
        },
        "lambda_j_A": {
            "step_0": lambda_j_at(0, peak, ramp, "A"),
            "step_450": lambda_j_at(450, peak, ramp, "A"),
            "step_1500": lambda_j_at(1500, peak, ramp, "A"),
            "step_3000": lambda_j_at(3000, peak, ramp, "A"),
        },
        "lambda_j_B": {
            "step_0": lambda_j_at(0, peak, ramp, "B", cfg["losses"]["lambda_j_B"]),
            "step_3000": lambda_j_at(3000, peak, ramp, "B", cfg["losses"]["lambda_j_B"]),
        },
        "production_p_ro": p_ro_peak,
        "p_ro_ramp_steps": p_ro_ramp,
        "p_ro_A": {
            "step_0": p_ro_at(0, p_ro_peak, p_ro_ramp),
            "step_450": p_ro_at(450, p_ro_peak, p_ro_ramp),
            "step_15060": p_ro_at(15060, p_ro_peak, p_ro_ramp),
            "step_30120": p_ro_at(30120, p_ro_peak, p_ro_ramp),
        },
    }
    assert payload["updates_per_epoch"] == 3012
    assert payload["warmup_steps"] == 900
    assert payload["lambda_j_ramp_steps"] == 3000
    assert payload["lr_scale"]["step_899"] == 1.0
    assert payload["lambda_j_A"]["step_3000"] == 1.0
    assert payload["lambda_j_B"]["step_3000"] == 0.0
    assert payload["production_p_ro"] == 0.35
    assert payload["p_ro_ramp_steps"] == 15060
    assert payload["p_ro_A"]["step_0"] == 0.0
    assert payload["p_ro_A"]["step_15060"] == 0.35
    assert payload["p_ro_A"]["step_450"] < 0.35
    return payload
