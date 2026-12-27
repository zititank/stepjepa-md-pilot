"""
Purpose: Halt, CE mask, M/S_ro, and schedule checks. CPU torch.
Inputs: Default config.
Outputs: Pass/fail on stdout.
"""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _torch():
    try:
        import torch
    except ImportError:
        print("BLOCKED: torch missing")
        return None
    return torch


def test_recipe_config():
    from load_config import load_config

    cfg = load_config()
    assert cfg["stepjepa"]["M"] == 2
    assert cfg["stepjepa"]["S_ro"] == 3
    assert cfg["optimizer"]["weight_decay"] == 0.1
    assert cfg["schedule"]["warmup_steps"] == 900
    assert cfg["lora"]["r"] == 128
    assert cfg["lora"]["alpha"] == 32
    assert cfg["lora"]["target_modules"] == [
        "attn.attn",
        "attn.proj",
        "mlp.swiglu.w1",
        "mlp.swiglu.w2",
        "mlp.swiglu.w3",
    ]
    assert cfg["canvases"]["L_s"] == 40
    assert cfg["canvases"]["L_a"] == 10
    assert cfg["stepjepa"]["J"] == 16
    assert cfg["stepjepa"]["rope"] == "compact"
    assert cfg["losses"]["alpha_g"] == 0.5
    assert cfg["losses"]["p_ro"] == 0.35
    assert cfg["losses"]["tau"] == 0.5
    assert cfg["evaluation"]["T_max"] == 16
    assert cfg["schedule"]["drop_last"] is True
    print("ok recipe config")


def test_schedule_math():
    from load_config import load_config
    from training.losses import lambda_j_at
    from training.schedule import schedule_from_config, updates_per_epoch
    from training.trainer import cosine_lr

    cfg = load_config()
    report = schedule_from_config(cfg)
    assert updates_per_epoch(385620, 128, drop_last=True) == 3012
    assert 385620 % 128 == 84
    assert report["updates_per_epoch"] == 3012
    assert report["warmup_steps"] == 900
    assert report["lambda_j_ramp_steps"] == 3000
    assert report["total_updates"] == 30120
    # Micro-batch drop_last is a different rule: 12050 micros, 3012 full accum steps
    # plus 2 leftover micros. Documented, not the live drop_last rule.
    assert report["microbatch_drop_last_updates"] == 3012
    assert cosine_lr(0, 900, 30120) == 1 / 900
    assert cosine_lr(899, 900, 30120) == 1.0
    assert lambda_j_at(0, 1.0, 3000, "A") == 0.0
    assert lambda_j_at(1500, 1.0, 3000, "A") == 0.5
    assert lambda_j_at(3000, 1.0, 3000, "A") == 1.0
    assert lambda_j_at(10, 1.0, 3000, "B") == 0.0
    from training.schedule import p_ro_at, p_ro_ramp_steps

    assert p_ro_ramp_steps(cfg) == 15060
    assert report["p_ro_ramp_steps"] == 15060
    assert p_ro_at(0, 0.35, 15060) == 0.0
    assert p_ro_at(15060, 0.35, 15060) == 0.35
    assert p_ro_at(450, 0.35, 15060) == 0.35 * (450 / 15060)
    print("ok schedule", report["rule"])


def test_ce_targets_ignore_prompt_and_pad():
    torch = _torch()
    if torch is None:
        return
    from training.losses import IGNORE_INDEX, canvas_ce, next_token_targets, token_ce

    # packed: prompt 10,11 then tail 20,21,eos=2, then pad 2,2
    ids = torch.tensor([[10, 11, 20, 21, 2, 2, 2]])
    keep = torch.tensor([[1, 1, 1, 1, 1, 0, 0]])
    labels = next_token_targets(ids, keep, [2])
    # shifted labels correspond to ids[1:] = 11,20,21,2,2,2
    assert labels[0, 0].item() == IGNORE_INDEX  # prompt token 11
    assert labels[0, 1].item() == 20
    assert labels[0, 2].item() == 21
    assert labels[0, 3].item() == 2  # EOS is scored
    assert labels[0, 4].item() == IGNORE_INDEX
    assert labels[0, 5].item() == IGNORE_INDEX
    logits = torch.zeros(1, 6, 32)
    loss = token_ce(logits, labels)
    assert torch.isfinite(loss)
    # Canvas CE still averages every slot, including pad id 2.
    canvas_logits = torch.zeros(1, 4, 8)
    canvas_labels = torch.tensor([[1, 2, 2, 2]])
    canvas = canvas_ce(canvas_logits, canvas_labels)
    assert torch.isfinite(canvas)
    print("ok CE ignore_index", labels[0].tolist())


def test_ab_c_direct_target_masks():
    torch = _torch()
    if torch is None:
        return
    from data.gsm8k_aug import load_records
    from load_config import load_config
    from model.autoreg import AutoregModel
    from training.losses import IGNORE_INDEX, next_token_targets
    from training.trainer import build_model, collate_stepjepa, set_seed

    cfg = load_config()
    records = load_records()[:1]
    rec = records[0]
    set_seed(0)
    model_a = build_model(cfg, "A", load_pretrained=False, root=ROOT)
    raw = collate_stepjepa(records, model_a, cfg)
    x_len = sum(raw["x_mask"][0])
    c_len = sum(raw["cot_mask"][0])
    x_ids = raw["x_ids"][0][:x_len]
    cot_ids = raw["cot_ids"][0][:c_len]
    packed = x_ids + cot_ids
    ids = torch.tensor([packed + [cfg["checkpoint"]["pad_token_id"]] * 3])
    keep = torch.tensor([[1] * len(packed) + [0, 0, 0]])
    labels = next_token_targets(ids, keep, [x_len])
    scored = [int(v) for v in labels[0].tolist() if int(v) != IGNORE_INDEX]
    assert scored == cot_ids, (scored, cot_ids)
    eos = cfg["checkpoint"]["eos_token_id"]
    assert scored[-1] == eos
    assert all(tok != IGNORE_INDEX for tok in scored)
    # Prompt labels are ignored.
    assert all(int(labels[0, i]) == IGNORE_INDEX for i in range(max(x_len - 1, 0)))

    model_c = AutoregModel(cfg, "C", load_pretrained=False, root=ROOT)
    packed_c, keep_c, x_lens_c = model_c.pack(records)
    labels_c = next_token_targets(
        torch.tensor(packed_c), torch.tensor(keep_c), x_lens_c
    )
    scored_c = [int(v) for v in labels_c[0].tolist() if int(v) != IGNORE_INDEX]
    tail_c = model_c.backbone.tokenize(" ".join(rec["gold_steps"] + [rec["y"]])) + [eos]
    assert scored_c == tail_c, (scored_c, tail_c)

    model_d = AutoregModel(cfg, "DirectAnswer", load_pretrained=False, root=ROOT)
    packed_d, keep_d, x_lens_d = model_d.pack(records)
    labels_d = next_token_targets(
        torch.tensor(packed_d), torch.tensor(keep_d), x_lens_d
    )
    scored_d = [int(v) for v in labels_d[0].tolist() if int(v) != IGNORE_INDEX]
    tail_d = model_d.backbone.tokenize(rec["y"]) + [eos]
    assert scored_d == tail_d, (scored_d, tail_d)
    print("ok A/B/C/Direct CE targets", len(scored), len(scored_c), len(scored_d))


def test_m_and_s_ro_graph():
    torch = _torch()
    if torch is None:
        return
    from data.gsm8k_aug import load_records
    from load_config import load_config
    from training.trainer import build_model, collate_stepjepa, set_seed, to_device_batch

    cfg = load_config()
    set_seed(0)
    model = build_model(cfg, "A", load_pretrained=False, root=ROOT)
    assert model.predictor.m_passes == 2
    assert model.S_ro == 3
    records = load_records()[:1]
    raw = collate_stepjepa(records, model, cfg)
    batch = to_device_batch(raw, torch.device("cpu"))
    calls = {"n": 0}
    orig = model.backbone.forward_hidden

    def wrapped(*args, **kwargs):
        calls["n"] += 1
        return orig(*args, **kwargs)

    model.backbone.forward_hidden = wrapped
    model.eval()
    with torch.no_grad():
        z0 = model.encoder.forward(batch["s0_ids"], batch["s0_mask"])
        before = calls["n"]
        model.predictor.forward_step(
            batch["x_ids"],
            batch["x_mask"],
            z0.unsqueeze(1),
            torch.zeros(1, dtype=torch.long),
        )
        draft_calls = calls["n"] - before
    assert draft_calls == 2, draft_calls

    gold = model.encode_steps(
        batch["s0_ids"],
        batch["s0_mask"],
        batch["step_ids"],
        batch["step_mask"],
        batch["trace_length"],
    )
    z0 = gold[:, 0]
    preds, dones = model.training_rollouts(
        batch["x_ids"],
        batch["x_mask"],
        gold,
        z0,
        torch.zeros(1, dtype=torch.long),
        batch["trace_length"],
    )
    assert len(preds) == 3
    assert len(dones) == 3
    assert torch.equal(z0, gold[:, 0])
    print("ok M=2 draft passes and S_ro=3 rollouts")


def test_eval_halt_ignores_gold_length():
    torch = _torch()
    if torch is None:
        return
    from data.gsm8k_aug import load_records
    from load_config import load_config
    from model.stepjepa import StepJEPA
    from training.trainer import build_model, collate_stepjepa, set_seed, to_device_batch

    source = inspect.getsource(StepJEPA.infer_answer)
    assert "gold_trace_length" not in source
    assert "trace_length" not in source
    assert "learned_halt" in source
    assert "max_steps" in source

    cfg = load_config()
    cfg = dict(cfg)
    cfg["evaluation"] = dict(cfg["evaluation"])
    cfg["evaluation"]["T_max"] = 4
    set_seed(0)
    model = build_model(cfg, "A", load_pretrained=False, root=ROOT)
    records = load_records()
    rec_long = records[0]  # 4 gold steps
    rec_short = records[1]  # 1 gold step
    raw = collate_stepjepa([rec_long], model, cfg)
    batch = to_device_batch(raw, torch.device("cpu"))

    def always_low(*_args, **_kwargs):
        z = torch.zeros(1, model.K, cfg["stepjepa"]["d"])
        p = torch.tensor([0.1])
        return z, p

    def halt_on_second(counter={"n": 0}):
        def _fn(*_args, **_kwargs):
            counter["n"] += 1
            z = torch.zeros(1, model.K, cfg["stepjepa"]["d"])
            p = torch.tensor([0.9 if counter["n"] >= 2 else 0.1])
            return z, p

        return _fn

    model.predictor.forward_step = always_low
    out_max = model.infer_answer(
        batch["x_ids"], batch["x_mask"], batch["s0_ids"], batch["s0_mask"]
    )
    assert out_max["stop_reason"] == "max_steps"
    assert out_max["halt_step"] == 4
    # Gold length of the long fixture is 4, same as this T_max. Use the short row
    # with a different gold length to prove halt is independent of gold.
    raw_short = collate_stepjepa([rec_short], model, cfg)
    batch_short = to_device_batch(raw_short, torch.device("cpu"))
    # Same prompt path is not required; halt uses x/s0 only. Force T_max stop.
    model.predictor.forward_step = always_low
    out_short = model.infer_answer(
        batch_short["x_ids"],
        batch_short["x_mask"],
        batch_short["s0_ids"],
        batch_short["s0_mask"],
    )
    assert out_short["stop_reason"] == "max_steps"
    assert out_short["halt_step"] == 4
    assert len(rec_short["gold_steps"]) == 1

    model.predictor.forward_step = halt_on_second()
    out_halt = model.infer_answer(
        batch["x_ids"], batch["x_mask"], batch["s0_ids"], batch["s0_mask"]
    )
    assert out_halt["stop_reason"] == "learned_halt"
    assert out_halt["halt_step"] == 2
    assert out_halt["halt_step"] != len(rec_long["gold_steps"])
    print("ok eval halt ignores gold length", out_halt["stop_reason"], out_max["stop_reason"])


def test_ab_init_identity():
    torch = _torch()
    if torch is None:
        return
    from load_config import load_config
    from training.collect import model_hash
    from training.trainer import build_model, set_seed

    cfg = load_config()
    set_seed(0)
    model_a = build_model(cfg, "A", load_pretrained=False, root=ROOT)
    hash_a = model_hash(model_a)
    set_seed(0)
    model_b = build_model(cfg, "B", load_pretrained=False, root=ROOT)
    hash_b = model_hash(model_b)
    assert hash_a == hash_b, (hash_a, hash_b)
    print("ok A/B init identity", hash_a)


def test_strict_pretrained_load_if_present():
    torch = _torch()
    if torch is None:
        return
    from load_config import load_config
    from training.trainer import build_model

    cfg = load_config()
    path = ROOT / cfg["paths"]["weights"]
    if not path.is_file():
        print("BLOCKED: pretrained weights not local")
        return
    model = build_model(cfg, "A", load_pretrained=True, root=ROOT)
    assert str(model.backbone.weight_status).startswith("loaded"), model.backbone.weight_status
    assert model.backbone.tokenizer_status.startswith("official:")
    print("ok strict load", model.backbone.weight_status, model.backbone.tokenizer_status)


def main():
    tests = [
        test_recipe_config,
        test_schedule_math,
        test_ce_targets_ignore_prompt_and_pad,
        test_ab_c_direct_target_masks,
        test_m_and_s_ro_graph,
        test_eval_halt_ignores_gold_length,
        test_ab_init_identity,
        test_strict_pretrained_load_if_present,
    ]
    for fn in tests:
        fn()
        print("ok", fn.__name__)
    print("halt/ce tests", len(tests))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
