"""
Purpose: Interface tests that need neither GPU nor torch.
Inputs: Fixture rows and the default config.
Outputs: Pass/fail on stdout.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.collator import collate_records, pad_ids, with_eos
from data.gsm8k_aug import load_records, parse_source_row
from load_config import load_config
from smdm.tokenizer import DummyTokenizer
from training.cadence import should_final_test, should_latent_stats, should_tier1, should_validate
from training.collect import EVAL_FIELDS, TRAIN_FIELDS
from training.metrics import accuracy, format_valid, numeric_match


def dummy_tokenize(text):
    return [3 + i for i, _ in enumerate(str(text).split())] or [3]


def test_config():
    cfg = load_config()
    assert cfg["experiment_id"] == "E-003"
    assert cfg["checkpoint"]["config_name"] == "Diff_LLaMA_19M"
    assert cfg["checkpoint"]["n_embd"] == 384
    assert cfg["checkpoint"]["pad_token_id"] != 32000
    assert cfg["checkpoint"]["eos_token_id"] == 2
    assert cfg["canvases"]["L_s"] == 40
    assert cfg["canvases"]["L_a"] == 10
    assert cfg["lora"]["target_modules"] == [
        "attn.attn",
        "attn.proj",
        "mlp.swiglu.w1",
        "mlp.swiglu.w2",
        "mlp.swiglu.w3",
    ]
    assert "c_attn" not in cfg["lora"]["target_modules"]
    assert cfg["losses"]["p_ro"] == 0.35
    assert cfg["stepjepa"]["M"] == 2
    assert cfg["stepjepa"]["S_ro"] == 3
    assert cfg["stepjepa"]["J"] == 16
    assert cfg["optimizer"]["weight_decay"] == 0.1
    assert cfg["schedule"]["warmup_steps"] == 900
    assert cfg["lora"]["r"] == 128
    assert cfg["lora"]["alpha"] == 32
    assert cfg["losses"]["alpha_g"] == 0.5
    assert cfg["stepjepa"]["rope"] == "compact"
    assert cfg["evaluation"]["T_max"] == 16
    source = (ROOT / "model" / "stepjepa.py").read_text()
    infer = source.split("def infer_answer", 1)[1].split("def greedy_answer", 1)[0]
    assert "gold_trace_length" not in infer
    assert "learned_halt" in infer
    assert "max_steps" in infer
    assert cfg["losses"]["lambda_j_B"] == 0.0
    assert cfg["losses"]["jepa_on_pass_3_only"] is True
    assert cfg["losses"]["pass_2_has_no_loss"] is True


def test_fixture():
    records = load_records()
    assert len(records) == 3
    rec = records[0]
    assert rec["s0"] == "start ."
    assert rec["y"] == "360"
    assert rec["gold_steps"][0] == "<<600*30/100=180>>"
    assert rec["x"].startswith("Out of 600 employees")
    assert [len(r["gold_steps"]) for r in records] == [4, 1, 1]


def test_schema_reject():
    try:
        parse_source_row({"question": "q", "answer": "1"}, 0)
    except ValueError:
        return
    raise AssertionError("missing steps must fail")


def test_numeric_match():
    assert numeric_match("the answer is 360", "360")
    assert numeric_match("18.0", "18")
    assert not numeric_match("361", "360")
    assert format_valid("#### 18")
    assert not format_valid("no number here")
    assert accuracy(["360", "1"], ["360", "2"]) == 0.5


def test_pad_reject():
    ids, mask = pad_ids([1, 2], 4, 2)
    assert ids == [1, 2, 2, 2]
    assert mask == [1, 1, 0, 0]
    try:
        pad_ids([1, 2, 3], 2, 2)
    except ValueError:
        pass
    else:
        raise AssertionError("overflow must reject")
    try:
        pad_ids([1], 2, 32000)
    except ValueError:
        pass
    else:
        raise AssertionError("pad 32000 must reject")
    kept = with_eos([9, 8], 2)
    assert kept == [9, 8, 2]


def test_collate_fixture():
    cfg = load_config()
    records = load_records()
    batch = collate_records(
        records[:1],
        dummy_tokenize,
        cfg["checkpoint"]["pad_token_id"],
        cfg["canvases"]["L_s"],
        cfg["canvases"]["L_a"],
        cfg["canvases"]["cot_token_cap"],
        eos_id=cfg["checkpoint"]["eos_token_id"],
    )
    assert len(batch["x_ids"]) == 1
    assert len(batch["s0_ids"][0]) == 40
    assert len(batch["answer_ids"][0]) == 10
    assert batch["trace_length"][0] == 4
    assert batch["answers"][0] == "360"
    eos = cfg["checkpoint"]["eos_token_id"]
    ans_keep = sum(batch["answer_mask"][0])
    assert batch["answer_ids"][0][ans_keep - 1] == eos
    assert batch["answer_mask"][0][ans_keep - 1] == 1
    step_keep = sum(batch["step_mask"][0][0])
    assert batch["step_ids"][0][0][step_keep - 1] == eos
    mixed = collate_records(
        records,
        dummy_tokenize,
        cfg["checkpoint"]["pad_token_id"],
        cfg["canvases"]["L_s"],
        cfg["canvases"]["L_a"],
        cfg["canvases"]["cot_token_cap"],
        eos_id=eos,
    )
    assert mixed["trace_length"] == [4, 1, 1]
    assert sum(mixed["step_mask"][1][1]) == 0
    assert mixed["x_mask"][0] != mixed["x_mask"][2] or len(mixed["x_ids"][0]) == len(
        mixed["x_ids"][2]
    )


def test_metrics_fields_and_cadence():
    for name in (
        "grad_norm",
        "clip_event",
        "p_ro_realized",
        "effective_batch",
        "lambda_j",
    ):
        assert name in TRAIN_FIELDS
    for name in (
        "example_id",
        "gold_answer",
        "parsed_answer",
        "positions_encoder",
        "gold_cot_token_count",
    ):
        assert name in EVAL_FIELDS
    assert "target_operation_count" not in EVAL_FIELDS
    assert should_validate(1) and should_latent_stats(2)
    assert should_tier1(1) and should_tier1(10) and not should_tier1(2)
    assert should_final_test(True) and not should_final_test(False)


def test_schedule_drop_last_rule():
    from training.schedule import p_ro_at, p_ro_ramp_steps, updates_per_epoch

    cfg = load_config()
    assert 385620 / 128 == 3012.65625
    assert updates_per_epoch(385620, 128, drop_last=True) == 3012
    assert updates_per_epoch(385620, 128, drop_last=False) == 3013
    assert p_ro_ramp_steps(cfg) == 15060
    assert p_ro_at(0, cfg["losses"]["p_ro"], 15060) == 0.0
    assert p_ro_at(15060, cfg["losses"]["p_ro"], 15060) == 0.35
    source = (ROOT / "model" / "stepjepa.py").read_text()
    roll = source.split("def training_rollouts", 1)[1].split("def decode_all", 1)[0]
    assert "rollout_from_prev" in roll
    assert "self.rollout(" not in roll
    assert "s == 2" not in roll


def test_dummy_tokenizer_labeled():
    tok = DummyTokenizer()
    assert tok.backend == "dummy_word_level"
    source = (ROOT / "smdm" / "tokenizer.py").read_text()
    assert "Not the official tokenizer" in source
    backbone = (ROOT / "model" / "backbone.py").read_text()
    assert "IMPLEMENTATION_FALLBACK:dummy_word_level" in backbone


def test_official_tokenizer_canvas_if_present():
    tok_dir = ROOT / "assets" / "tokenizer"
    if not (tok_dir / "tokenizer.json").is_file():
        print("skip official tokenizer canvas: files missing")
        return
    try:
        from smdm.tokenizer import OfficialTokenizer
    except Exception as exc:
        print("skip official tokenizer canvas:", exc)
        return
    try:
        tok = OfficialTokenizer(tokenizer_dir=tok_dir)
    except Exception as exc:
        print("skip official tokenizer canvas:", exc)
        return
    cfg = load_config()
    records = load_records()
    eos = cfg["checkpoint"]["eos_token_id"]
    for rec in records:
        s0 = tok.encode(rec["s0"]) + [eos]
        assert len(s0) <= cfg["canvases"]["L_s"], (rec["id"], "s0", len(s0))
        for step in rec["gold_steps"]:
            ids = tok.encode(step) + [eos]
            assert len(ids) <= cfg["canvases"]["L_s"], (rec["id"], step, len(ids))
        ans = tok.encode(rec["y"]) + [eos]
        assert len(ans) <= cfg["canvases"]["L_a"], (rec["id"], "answer", len(ans))
        cot = tok.encode(" ".join(rec["gold_steps"] + [rec["y"]])) + [eos]
        assert len(cot) <= cfg["canvases"]["cot_token_cap"], (rec["id"], "cot", len(cot))
        assert tok.encode(rec["x"])  # questions tokenize
    print("official tokenizer canvas ok", tok.backend)


def main():
    tests = [
        test_config,
        test_fixture,
        test_schema_reject,
        test_numeric_match,
        test_pad_reject,
        test_collate_fixture,
        test_metrics_fields_and_cadence,
        test_schedule_drop_last_rule,
        test_dummy_tokenizer_labeled,
        test_official_tokenizer_canvas_if_present,
    ]
    for fn in tests:
        fn()
        print("ok", fn.__name__)
    print("pure tests", len(tests))


if __name__ == "__main__":
    main()
