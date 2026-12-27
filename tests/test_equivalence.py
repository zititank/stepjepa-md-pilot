"""
Purpose: Fixed-microbatch equivalence: reference graph vs batched graph. CPU, tiny.
Inputs: Default config and fixture rows.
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


def _torch():
    try:
        import torch
    except ImportError:
        print("BLOCKED: torch missing")
        return None
    return torch


def _max_abs(a, b):
    if not a.numel():
        return 0.0
    return float((a.detach() - b.detach()).abs().max())


def _close(name, a, b, atol, rtol, rows):
    torch = _torch()
    ok = bool(torch.allclose(a, b, atol=atol, rtol=rtol))
    rows.append(
        {
            "name": name,
            "ok": ok,
            "max_abs": _max_abs(a.float(), b.float()),
            "ref": float(a.detach().float().mean()) if a.numel() else 0.0,
            "opt": float(b.detach().float().mean()) if b.numel() else 0.0,
        }
    )
    return ok


def test_masks_match_reference():
    torch = _torch()
    if torch is None:
        return []
    from model import modules, modules_reference

    device = torch.device("cpu")
    dtype = torch.float32
    rows = []
    x_keep = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]], dtype=torch.long)
    pred_new = modules.predictor_mask(2, 5, 3, 2, x_keep, device, dtype, True)
    pred_old = modules_reference.predictor_mask(2, 5, 3, 2, x_keep, device, dtype, True)
    _close("predictor_mask", pred_old, pred_new, 0, 0, rows)
    text_keep = torch.tensor([[1, 1, 0, 0], [1, 0, 0, 0]])
    dec_new = modules.decoder_mask(2, 2, 4, text_keep, device, dtype)
    dec_old = modules_reference.decoder_mask(2, 2, 4, text_keep, device, dtype)
    _close("decoder_mask", dec_old, dec_new, 0, 0, rows)
    ans_keep = torch.tensor([[1, 1, 0], [1, 1, 1]])
    ro_new = modules.readout_mask(2, 5, 4, 3, x_keep, ans_keep, device, dtype)
    ro_old = modules_reference.readout_mask(2, 5, 4, 3, x_keep, ans_keep, device, dtype)
    _close("readout_mask", ro_old, ro_new, 0, 0, rows)
    n_lat = torch.tensor([4, 2])
    var = modules.readout_mask_varlen(2, 5, 4, 3, x_keep, ans_keep, n_lat, device, dtype)
    # Example 0 has full latent width 4, so it must match the uniform mask.
    _close("readout_mask_varlen_full", ro_old[0], var[0], 0, 0, rows)
    rows.append(
        {
            "name": "masks",
            "ok": all(r["ok"] for r in rows),
            "max_abs": max(r["max_abs"] for r in rows),
        }
    )
    print("ok masks", rows[-1]["ok"])
    return rows


def test_losses_match_reference():
    torch = _torch()
    if torch is None:
        return []
    from training import losses, losses_reference

    rows = []
    ids = torch.tensor([[10, 11, 20, 21, 2, 2, 2]])
    keep = torch.tensor([[1, 1, 1, 1, 1, 0, 0]])
    new = losses.next_token_targets(ids, keep, [2])
    old = losses_reference.next_token_targets(ids, keep, [2])
    _close("next_token_targets", old.float(), new.float(), 0, 0, rows)
    p_done = torch.tensor([[0.2, 0.8, 0.1, 0.1], [0.3, 0.1, 0.1, 0.1]])
    t_len = torch.tensor([2, 1])
    _close(
        "halt_loss",
        losses_reference.halt_loss(p_done, t_len),
        losses.halt_loss(p_done, t_len),
        ATOL,
        RTOL,
        rows,
    )
    pred = torch.randn(2, 3, 2, 4)
    gold = torch.randn(2, 3, 2, 4)
    terms = []
    for b in range(2):
        terms.append(losses_reference.jepa_loss(pred[b, : int(t_len[b])], gold[b, : int(t_len[b])]))
    _close(
        "jepa_loss_batch",
        torch.stack(terms).mean(),
        losses.jepa_loss_batch(pred, gold, t_len),
        ATOL,
        RTOL,
        rows,
    )
    print("ok losses", all(r["ok"] for r in rows))
    return rows


def _collate(records, model, cfg, torch):
    from training.trainer import collate_stepjepa, to_device_batch

    raw = collate_stepjepa(records, model, cfg)
    return to_device_batch(raw, torch.device("cpu"))


def _clone_pair(cfg, torch):
    from load_config import load_config
    from model.stepjepa import StepJEPA
    from model.stepjepa_reference import StepJEPAReference
    from training.trainer import set_seed

    cfg = dict(cfg)
    cfg["runtime"] = dict(cfg.get("runtime") or {})
    cfg["runtime"]["activation_checkpoint"] = False
    set_seed(0)
    ref = StepJEPAReference(cfg, arm="A", load_pretrained=False, root=ROOT)
    set_seed(0)
    opt = StepJEPA(cfg, arm="A", load_pretrained=False, root=ROOT)
    opt.load_state_dict(ref.state_dict())
    ref.eval()
    opt.eval()
    return ref, opt


def _forward_parts(model, batch, torch, seed=0):
    torch.manual_seed(seed)
    return model.forward_train(batch, step=3000, total_steps=30120)


def test_graph_equivalence():
    torch = _torch()
    if torch is None:
        return []
    from data.gsm8k_aug import load_records
    from load_config import load_config

    cfg = load_config()
    records = load_records()
    ref, opt = _clone_pair(cfg, torch)
    batch = _collate(records, ref, cfg, torch)
    rows = []

    torch.manual_seed(0)
    gold_ref = ref.encode_steps(
        batch["s0_ids"], batch["s0_mask"], batch["step_ids"], batch["step_mask"], batch["trace_length"]
    )
    gold_opt = opt.encode_steps(
        batch["s0_ids"], batch["s0_mask"], batch["step_ids"], batch["step_mask"], batch["trace_length"]
    )
    _close("encoder_gold", gold_ref, gold_opt, ATOL, RTOL, rows)

    parts_ref = _forward_parts(ref, batch, torch, seed=1)
    parts_opt = _forward_parts(opt, batch, torch, seed=1)
    for key in ("total", "jepa", "sigreg", "rec", "pdec", "done", "ans", "cot"):
        _close(key, parts_ref[key].reshape(()), parts_opt[key].reshape(()), ATOL, RTOL, rows)
    _close("gold_after_train", parts_ref["gold"], parts_opt["gold"], ATOL, RTOL, rows)
    _close("tf_pred", parts_ref["tf_pred"], parts_opt["tf_pred"], ATOL, RTOL, rows)
    _close("roll3", parts_ref["roll3"], parts_opt["roll3"], ATOL, RTOL, rows)

    ref.zero_grad()
    opt.zero_grad()
    parts_ref = _forward_parts(ref, batch, torch, seed=2)
    parts_opt = _forward_parts(opt, batch, torch, seed=2)
    parts_ref["total"].backward()
    parts_opt["total"].backward()
    grad_ok = True
    max_grad = 0.0
    n_grad = 0
    for (n1, p1), (n2, p2) in zip(ref.named_parameters(), opt.named_parameters()):
        if p1.grad is None and p2.grad is None:
            continue
        if p1.grad is None or p2.grad is None:
            grad_ok = False
            rows.append({"name": f"grad_missing:{n1}", "ok": False, "max_abs": None})
            continue
        n_grad += 1
        delta = _max_abs(p1.grad, p2.grad)
        max_grad = max(max_grad, delta)
        if not torch.allclose(p1.grad, p2.grad, atol=GRAD_ATOL, rtol=GRAD_RTOL):
            grad_ok = False
            rows.append({"name": f"grad:{n1}", "ok": False, "max_abs": delta})
    rows.append({"name": "gradients", "ok": grad_ok, "max_abs": max_grad, "n": n_grad})

    # A/B still differ only through lambda_J.
    from model.stepjepa import StepJEPA
    from training.trainer import set_seed

    cfg_b = load_config()
    cfg_b["runtime"] = dict(cfg_b.get("runtime") or {})
    cfg_b["runtime"]["activation_checkpoint"] = False
    set_seed(0)
    model_b = StepJEPA(cfg_b, arm="B", load_pretrained=False, root=ROOT)
    model_b.load_state_dict(opt.state_dict())
    model_b.eval()
    parts_a = _forward_parts(opt, batch, torch, seed=3)
    parts_b = _forward_parts(model_b, batch, torch, seed=3)
    ab_ok = True
    for key in ("jepa", "sigreg", "rec", "pdec", "done", "ans", "cot"):
        if not torch.allclose(parts_a[key], parts_b[key], atol=ATOL, rtol=RTOL):
            ab_ok = False
    if abs(float(parts_b["lambda_j"]) - 0.0) > 0:
        ab_ok = False
    if abs(float(parts_a["lambda_j"]) - 1.0) > 1e-8:
        ab_ok = False
    rows.append(
        {
            "name": "ab_lambda_j_only",
            "ok": ab_ok,
            "lambda_a": float(parts_a["lambda_j"]),
            "lambda_b": float(parts_b["lambda_j"]),
        }
    )
    print("graph rows")
    for row in rows:
        print(row)
    return rows


def test_sigreg_population():
    torch = _torch()
    if torch is None:
        return []
    from data.gsm8k_aug import load_records
    from load_config import load_config

    cfg = load_config()
    records = load_records()
    ref, opt = _clone_pair(cfg, torch)
    batch = _collate(records, ref, cfg, torch)
    torch.manual_seed(0)
    gold_ref = ref.encode_steps(
        batch["s0_ids"], batch["s0_mask"], batch["step_ids"], batch["step_mask"], batch["trace_length"]
    )
    gold_opt = opt.encode_steps(
        batch["s0_ids"], batch["s0_mask"], batch["step_ids"], batch["step_mask"], batch["trace_length"]
    )
    delta = torch.zeros(batch["x_ids"].shape[0], dtype=torch.long)
    tf_ref, _ = ref.teacher_forced(batch["x_ids"], batch["x_mask"], gold_ref, delta, batch["trace_length"])
    tf_opt, _ = opt.teacher_forced(batch["x_ids"], batch["x_mask"], gold_opt, delta, batch["trace_length"])
    g_ref, t_ref, r_ref = ref._sigreg_slots(gold_ref, tf_ref, tf_ref, batch["trace_length"])
    g_opt, t_opt, r_opt = opt._sigreg_slots(gold_opt, tf_opt, tf_opt, batch["trace_length"])
    rows = []
    _close("sigreg_gold_slots", g_ref, g_opt, ATOL, RTOL, rows)
    _close("sigreg_tf_slots", t_ref, t_opt, ATOL, RTOL, rows)
    rows.append(
        {
            "name": "sigreg_slot_counts",
            "ok": g_ref.shape == g_opt.shape and t_ref.shape == t_opt.shape,
            "gold_n": int(g_ref.shape[0]),
            "tf_n": int(t_ref.shape[0]),
        }
    )
    print("ok sigreg population", rows[-1])
    return rows


def test_checkpoint_matches_train_backward():
    torch = _torch()
    if torch is None:
        return []
    from data.gsm8k_aug import load_records
    from load_config import load_config
    from model.stepjepa import StepJEPA
    from training.trainer import set_seed

    cfg = load_config()
    records = load_records()[:1]
    cfg_off = dict(cfg)
    cfg_off["runtime"] = dict(cfg.get("runtime") or {})
    cfg_off["runtime"]["activation_checkpoint"] = False
    cfg_on = dict(cfg)
    cfg_on["runtime"] = dict(cfg.get("runtime") or {})
    cfg_on["runtime"]["activation_checkpoint"] = True
    set_seed(0)
    off = StepJEPA(cfg_off, arm="A", load_pretrained=False, root=ROOT)
    set_seed(0)
    on = StepJEPA(cfg_on, arm="A", load_pretrained=False, root=ROOT)
    on.load_state_dict(off.state_dict())
    off.train()
    on.train()
    batch = _collate(records, off, cfg, torch)
    torch.manual_seed(0)
    p0 = off.forward_train(batch, 0, 10)
    torch.manual_seed(0)
    p1 = on.forward_train(batch, 0, 10)
    rows = []
    _close("checkpoint_loss", p0["total"].reshape(()), p1["total"].reshape(()), ATOL, RTOL, rows)
    p0["total"].backward()
    p1["total"].backward()
    max_grad = 0.0
    ok = True
    for (_, a), (_, b) in zip(off.named_parameters(), on.named_parameters()):
        if a.grad is None:
            continue
        max_grad = max(max_grad, _max_abs(a.grad, b.grad))
        if not torch.allclose(a.grad, b.grad, atol=GRAD_ATOL, rtol=GRAD_RTOL):
            ok = False
    rows.append({"name": "checkpoint_gradients", "ok": ok, "max_abs": max_grad})
    print("ok checkpoint", rows)
    return rows


def test_bf16_harness():
    torch = _torch()
    if torch is None:
        return {"status": "blocked_no_torch"}
    from data.gsm8k_aug import load_records
    from load_config import load_config
    from training.precision import autocast_context

    cfg = load_config()
    records = load_records()[:2]
    _, opt = _clone_pair(cfg, torch)
    batch = _collate(records, opt, cfg, torch)
    parts_fp32 = _forward_parts(opt, batch, torch, seed=4)
    opt.zero_grad(set_to_none=True)
    parts_fp32["total"].backward()
    grads_fp32 = {
        n: p.grad.detach().clone()
        for n, p in opt.named_parameters()
        if p.grad is not None
    }
    opt.zero_grad(set_to_none=True)
    torch.manual_seed(4)
    with autocast_context(torch.device("cpu"), {"runtime": {"precision": "bf16"}}):
        parts_bf16 = opt.forward_train(batch, step=3000, total_steps=30120)
    parts_bf16["total"].float().backward()
    diffs = {}
    for key in ("total", "jepa", "sigreg", "rec", "pdec", "ans", "cot"):
        diffs[key] = float((parts_fp32[key].float() - parts_bf16[key].float()).abs())
    grad_max = 0.0
    for n, g in grads_fp32.items():
        other = dict(opt.named_parameters())[n].grad
        if other is None:
            continue
        grad_max = max(grad_max, float((g.float() - other.float()).abs().max()))
    payload = {
        "status": "measured_cpu_tiny",
        "accepted": False,
        "reason": "BF16 is not accepted without a later GPU numerical/gradient comparison",
        "loss_abs_diff": diffs,
        "grad_max_abs": grad_max,
        "cuda": bool(torch.cuda.is_available()),
    }
    print("bf16 harness", payload)
    return payload


def main():
    rows = []
    rows.extend(test_masks_match_reference())
    rows.extend(test_losses_match_reference())
    rows.extend(test_sigreg_population())
    rows.extend(test_graph_equivalence())
    rows.extend(test_checkpoint_matches_train_backward())
    bf16 = test_bf16_harness()
    failed = [r for r in rows if r.get("ok") is False]
    print("equivalence failed", len(failed), "of", len(rows))
    print("bf16 accepted", bf16.get("accepted"))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
