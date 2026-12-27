"""
Purpose: Tensor shape checks. Skips with a blocked message if torch is missing.
Inputs: Default config.
Outputs: Pass/fail on stdout.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _linear_weight(module):
    return module.base.weight if hasattr(module, "base") else module.weight


def main():
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        print("BLOCKED: torch missing; shape tests not run")
        return 0

    from data.collator import collate_records
    from data.gsm8k_aug import load_records
    from load_config import latent_width, load_config
    from model.backbone import LORA_TARGETS, LoRALinear
    from model.modules import unpadded_lengths
    from model.stepjepa import StepJEPA
    from smdm.config import Config
    from smdm.model import SwiGLU

    cfg = load_config()
    assert cfg["md"]["mode"] == "off"
    assert cfg["md"]["layers"] == [3, 8]
    assert latent_width(cfg) == 384
    config = Config.from_name("Diff_LLaMA_19M")
    assert config.n_layer == 8
    assert config.n_embd == 384
    assert config.intermediate_size == 1536
    assert config.padded_vocab_size == 32000

    swiglu = SwiGLU(384, 1536)
    assert tuple(swiglu.w1.weight.shape) == (1536, 384)
    assert tuple(swiglu.w2.weight.shape) == (1536, 384)
    assert tuple(swiglu.w3.weight.shape) == (384, 1536)
    x = torch.randn(2, 3, 384)
    y = swiglu(x)
    expect = swiglu.w3(F.silu(swiglu.w1(x)) * swiglu.w2(x))
    assert torch.allclose(y, expect)
    assert swiglu.w2.in_features == 384 and swiglu.w2.out_features == 1536
    assert swiglu.w3.in_features == 1536 and swiglu.w3.out_features == 384

    model = StepJEPA(cfg, arm="A", load_pretrained=False, root=ROOT)
    assert tuple(model.heads.W_in.weight.shape) == (384, 384)
    assert tuple(model.heads.W_out.weight.shape) == (384, 384)
    assert model.heads.md_fuse is None
    assert model.heads.latent_d == 384
    names = model.backbone.matched_lora
    assert len(names) == 8 * len(LORA_TARGETS), names
    for name in names:
        assert not any(bad in name for bad in ("c_attn", "c_fc", "fc_1", "fc_2"))

    wrapped = model.backbone.gpt.transformer.h[0].mlp.swiglu
    assert tuple(_linear_weight(wrapped.w1).shape) == (1536, 384)
    assert tuple(_linear_weight(wrapped.w2).shape) == (1536, 384)
    assert tuple(_linear_weight(wrapped.w3).shape) == (384, 1536)

    weight_path = ROOT / cfg["paths"]["weights"]
    if weight_path.is_file():
        loaded = StepJEPA(cfg, arm="A", load_pretrained=True, root=ROOT)
        assert str(loaded.backbone.weight_status).startswith("loaded")
        print("strict load ok", loaded.backbone.weight_status)
    else:
        print("BLOCKED: pretrained weights not local; SwiGLU shapes still match official contract")

    records = load_records()
    rec = records[0]
    raw = collate_records(
        [rec],
        model.backbone.tokenize,
        cfg["checkpoint"]["pad_token_id"],
        cfg["canvases"]["L_s"],
        cfg["canvases"]["L_a"],
        cfg["canvases"]["cot_token_cap"],
        eos_id=cfg["checkpoint"]["eos_token_id"],
    )
    batch = {
        key: (value if key in ("answers", "ids") else torch.tensor(value))
        for key, value in raw.items()
    }
    model.eval()
    with torch.no_grad():
        out = model.toy_forward(batch, eval_delta0=True)
    k, d = cfg["stepjepa"]["K"], latent_width(cfg)
    t_len = int(batch["trace_length"][0])
    assert t_len == 4
    assert tuple(out["z_hat"].shape) == (1, t_len, k, d)
    assert tuple(out["gold"].shape) == (1, 1 + t_len, k, d)
    assert tuple(out["gold_chain"].shape) == (1, t_len, k, d)
    assert tuple(out["pred_chain"].shape) == (1, t_len, k, d)
    seen_dec = []

    def _dec_hook(module, inputs, output):
        seen_dec.append(int(inputs[0].shape[-1]))

    handle = model.heads.W_in.register_forward_hook(_dec_hook)
    with torch.no_grad():
        model.decoder.forward(
            out["gold_chain"][:, 0], batch["step_ids"][:, 0], batch["step_mask"][:, 0], out["delta"]
        )
    handle.remove()
    assert seen_dec == [384]
    assert tuple(out["dec_logits"].shape) == (1, 40, 32000)
    assert tuple(out["ans_logits"].shape) == (1, 10, 32000)
    assert tuple(out["pred_ans_logits"].shape) == (1, 10, 32000)
    assert int(out["delta"][0]) == 0

    mixed_raw = collate_records(
        records,
        model.backbone.tokenize,
        cfg["checkpoint"]["pad_token_id"],
        cfg["canvases"]["L_s"],
        cfg["canvases"]["L_a"],
        cfg["canvases"]["cot_token_cap"],
        eos_id=cfg["checkpoint"]["eos_token_id"],
    )
    mixed = {
        key: (value if key in ("answers", "ids") else torch.tensor(value))
        for key, value in mixed_raw.items()
    }
    x_lens = unpadded_lengths(mixed["x_mask"])
    if "dummy" in str(model.backbone.tokenizer_status):
        print("skip mixed-length pad check: official tokenizer is not local")
    else:
        assert int(x_lens[0]) != int(mixed["x_ids"].shape[1]) or int(x_lens.min()) == int(
            mixed["x_ids"].shape[1]
        )
    assert mixed["trace_length"].tolist() == [4, 1, 1]
    delta = torch.zeros(3, dtype=torch.long)
    n_latent = 2
    pos = model.predictor._positions(
        3, mixed["x_ids"].shape[1], n_latent, delta, mixed["x_ids"].device, mixed["x_mask"]
    )
    k = cfg["stepjepa"]["K"]
    n_x = mixed["x_ids"].shape[1]
    for b in range(3):
        assert int(pos[b, n_x]) == int(x_lens[b])
        assert int(pos[b, n_x]) != int(n_x) or int(x_lens[b]) == int(n_x)
        for t in range(1, (n_latent // k) + 1):
            for slot in range(1, k + 1):
                offset = (t - 1) * k + (slot - 1)
                if offset >= n_latent:
                    continue
                expect = int(x_lens[b]) + 0 + offset
                assert int(pos[b, n_x + offset]) == expect

    sampled = model.toy_forward(batch, eval_delta0=False)
    assert 0 <= int(sampled["delta"][0]) <= cfg["stepjepa"]["J"]

    model.train()
    seen = []

    def _hook(module, inputs, output):
        if isinstance(module, LoRALinear):
            seen.append(module.disable_dropout)

    handles = [
        module.register_forward_hook(_hook)
        for module in model.backbone.gpt.modules()
        if isinstance(module, LoRALinear)
    ]
    with torch.no_grad():
        model.encoder.forward(batch["s0_ids"], batch["s0_mask"])
    for handle in handles:
        handle.remove()
    assert seen and all(seen)

    print("ok shapes", tuple(out["gold"].shape), tuple(out["ans_logits"].shape))
    print("ok swiglu", tuple(swiglu.w2.weight.shape), tuple(swiglu.w3.weight.shape))
    print("ok unpadded |x|", x_lens.tolist(), "pad_width", int(mixed["x_ids"].shape[1]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
