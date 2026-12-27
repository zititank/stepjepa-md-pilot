"""
Purpose: MD shape checks. Vanilla and MD both keep K x 384 slots.
Inputs: Concat and off configs.
Outputs: Pass/fail on stdout.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _cfg(mode, k=2):
    from load_config import load_config

    cfg = copy.deepcopy(load_config())
    cfg["md"]["mode"] = mode
    cfg["stepjepa"]["K"] = int(k)
    cfg["runtime"] = dict(cfg.get("runtime") or {})
    cfg["runtime"]["activation_checkpoint"] = False
    cfg["lora"] = dict(cfg["lora"])
    cfg["lora"]["dropout"] = 0.0
    return cfg


def _batch(model, cfg, torch):
    from data.collator import collate_records
    from data.gsm8k_aug import load_records

    rec = load_records()[0]
    raw = collate_records(
        [rec],
        model.backbone.tokenize,
        cfg["checkpoint"]["pad_token_id"],
        cfg["canvases"]["L_s"],
        cfg["canvases"]["L_a"],
        cfg["canvases"]["cot_token_cap"],
        eos_id=cfg["checkpoint"]["eos_token_id"],
    )
    return {
        key: (value if key in ("answers", "ids") else torch.tensor(value))
        for key, value in raw.items()
    }


def _check_mode(mode, k, torch):
    from load_config import latent_width
    from model.stepjepa import StepJEPA

    cfg = _cfg(mode, k)
    assert latent_width(cfg) == 384
    model = StepJEPA(cfg, arm="A", load_pretrained=False, root=ROOT)
    model.eval()
    assert model.heads.K == k
    assert tuple(model.heads.pool_queries.shape) == (k, 384)
    assert tuple(model.heads.draft_vectors.shape) == (k, 384)
    assert tuple(model.heads.W_in.weight.shape) == (384, 384)
    assert tuple(model.heads.W_out.weight.shape) == (384, 384)
    if mode == "off":
        assert model.heads.md_fuse is None
        assert not any("md_fuse" in name for name, _ in model.named_parameters())
    else:
        assert model.heads.md_fuse is not None
        assert tuple(model.heads.md_fuse.squeeze.weight.shape) == (192, 384)
    assert model.backbone.n_embd == 384
    batch = _batch(model, cfg, torch)
    with torch.no_grad():
        out = model.toy_forward(batch, eval_delta0=True)
    t_len = int(batch["trace_length"][0])
    assert tuple(out["gold"].shape) == (1, 1 + t_len, k, 384)
    assert tuple(out["z_hat"].shape) == (1, t_len, k, 384)
    assert tuple(out["dec_logits"].shape) == (1, 40, 32000)
    assert tuple(out["ans_logits"].shape) == (1, 10, 32000)
    down = model.heads.downstream_slots(out["gold_chain"][:, 0])
    assert tuple(down.shape) == (1, k, 384)
    if mode == "duplicate_final":
        gold = out["gold"]
        assert torch.allclose(gold[..., :192], gold[..., 192:])
    seen = []

    def _hook(module, inputs, output):
        seen.append(int(inputs[0].shape[-1]))

    handle = model.heads.W_in.register_forward_hook(_hook)
    with torch.no_grad():
        model.decoder.forward(
            out["gold_chain"][:, 0],
            batch["step_ids"][:, 0],
            batch["step_mask"][:, 0],
            out["delta"],
        )
        model.readout.forward(
            batch["x_ids"],
            batch["x_mask"],
            out["gold_chain"],
            batch["answer_ids"],
            batch["answer_mask"],
            out["delta"],
            trace_length=batch["trace_length"],
        )
    handle.remove()
    assert seen and all(w == 384 for w in seen), seen
    halt_w = []

    def _halt(module, inputs, output):
        halt_w.append(int(inputs[0].shape[-1]))

    h = model.heads.halt.register_forward_hook(_halt)
    with torch.no_grad():
        model.predictor.forward_step(
            batch["x_ids"],
            batch["x_mask"],
            out["gold"][:, :1],
            out["delta"],
        )
    h.remove()
    assert halt_w == [384]
    print("ok", mode, "K", k, "latent 384")
    return model, batch, cfg


def _check_vanilla_untouched(torch):
    from model.encoder import Encoder
    from model.stepjepa import StepJEPA

    cfg = _cfg("off", 2)
    model = StepJEPA(cfg, arm="A", load_pretrained=False, root=ROOT)
    model.eval()
    batch = _batch(model, cfg, torch)
    ids, mask = batch["s0_ids"], batch["s0_mask"]
    with torch.no_grad():
        z = model.encoder.forward(ids, mask)
        embeds = model.backbone.embed_tokens(ids) + model.heads.roles.step
        from model.modules import cached_arange, encoder_mask

        length = ids.shape[1]
        pos = cached_arange(length, ids.device).unsqueeze(0)
        add = encoder_mask(1, length, mask, ids.device, embeds.dtype)
        hidden = model.backbone.forward_hidden(
            embeds, add, pos, disable_dropout=True
        )
        pooled = Encoder(model.backbone, model.heads)._pool(hidden, mask)
    assert tuple(z.shape) == (1, 2, 384)
    assert torch.equal(z, pooled)
    print("ok vanilla encoder is final pool only")


def _check_shared_squeeze(torch):
    from model.md_jepa import MDFuse

    fuse = MDFuse(384)
    left = torch.randn(2, 3, 384)
    right = torch.randn(2, 3, 384)
    out = fuse(left, right)
    assert tuple(out.shape) == (2, 3, 384)
    assert torch.equal(out[..., :192], fuse.squeeze(left))
    assert torch.equal(out[..., 192:], fuse.squeeze(right))
    dup = fuse(right, right)
    assert torch.equal(dup[..., :192], dup[..., 192:])
    print("ok shared squeeze concat")


def _check_taps(torch):
    from model.stepjepa import StepJEPA

    cfg = _cfg("concat", 2)
    model = StepJEPA(cfg, arm="A", load_pretrained=False, root=ROOT)
    model.eval()
    batch = _batch(model, cfg, torch)
    ids, mask = batch["s0_ids"], batch["s0_mask"]
    embeds = model.backbone.embed_tokens(ids) + model.heads.roles.step
    from model.modules import cached_arange, encoder_mask

    length = ids.shape[1]
    pos = cached_arange(length, ids.device).unsqueeze(0)
    add = encoder_mask(1, length, mask, ids.device, embeds.dtype)
    with torch.no_grad():
        final, taps = model.backbone.forward_hidden(
            embeds, add, pos, disable_dropout=True, tap_layers=(3, 8)
        )
        hidden = embeds
        gpt = model.backbone.gpt
        rope = gpt.rope(hidden.device, hidden.dtype)
        raw3 = raw8 = None
        for i, block in enumerate(gpt.transformer.h):
            hidden = block(hidden, rope, pos, add)
            if i + 1 == 3:
                raw3 = hidden
            if i + 1 == 8:
                raw8 = hidden
        post = gpt.transformer.ln_f(raw8)
    assert torch.allclose(taps[3], raw3)
    assert torch.allclose(taps[8], post)
    assert torch.allclose(final, post)
    print("ok taps layer3 raw, layer8 after ln_f")


def main():
    try:
        import torch
    except ImportError:
        print("BLOCKED: torch missing; MD shape tests not run")
        return 0

    from load_config import load_config

    cfg = load_config()
    assert cfg["md"]["mode"] == "off"
    assert cfg["stepjepa"]["K"] == 2
    _check_mode("off", 2, torch)
    _check_mode("concat", 2, torch)
    _check_mode("duplicate_final", 2, torch)
    _check_mode("off", 4, torch)
    _check_mode("concat", 4, torch)
    _check_mode("duplicate_final", 4, torch)
    _check_vanilla_untouched(torch)
    _check_shared_squeeze(torch)
    _check_taps(torch)
    print("ok md shapes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
