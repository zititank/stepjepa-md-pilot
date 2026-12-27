"""
Purpose: Cheap MD concat checks: per-depth LN stats, autograd, vanilla identity.
Inputs: CPU fixture.
Outputs: Pass/fail on stdout.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _cfg(mode, k=4):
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


def tensor_stats(tensor):
    x = tensor.detach().float().reshape(-1)
    return {
        "shape": [int(v) for v in tensor.shape],
        "mean": float(x.mean()),
        "std": float(x.std(unbiased=False)),
        "min": float(x.min()),
        "max": float(x.max()),
    }


def _slot_ln_ok(tensor, eps):
    import torch

    mean = tensor.mean(dim=-1)
    std = tensor.std(dim=-1, unbiased=False)
    return bool(torch.allclose(mean, torch.zeros_like(mean), atol=1e-4)) and bool(
        torch.allclose(std, torch.ones_like(std), atol=2e-2)
    )


def _rebuild_pool(model, hidden, step_mask, torch, apply_ln):
    import math
    import torch.nn.functional as F

    dim = hidden.shape[-1]
    queries = model.heads.pool_queries
    scores = torch.matmul(hidden, queries.transpose(0, 1)) / math.sqrt(dim)
    scores = scores.transpose(1, 2)
    scores = scores.masked_fill(step_mask[:, None, :] == 0, -1e9)
    weights = F.softmax(scores, dim=-1)
    pooled = torch.matmul(weights, hidden)
    if apply_ln:
        return F.layer_norm(pooled, (dim,), eps=model.heads.pool_ln_eps)
    return pooled


def check_per_depth_ln_and_stats(torch):
    from model.modules import cached_arange, encoder_mask
    from model.stepjepa import StepJEPA

    off = StepJEPA(_cfg("off", 4), arm="A", load_pretrained=False, root=ROOT)
    assert off.heads.md_fuse is None
    assert not any("md_fuse" in name for name, _ in off.named_parameters())
    del off

    cfg = _cfg("concat", 4)
    model = StepJEPA(cfg, arm="A", load_pretrained=False, root=ROOT)
    model.eval()
    assert model.heads.md_fuse is not None
    assert not any(isinstance(m, torch.nn.LayerNorm) for m in model.heads.md_fuse.modules())
    batch = _batch(model, cfg, torch)
    ids, mask = batch["s0_ids"], batch["s0_mask"]
    embeds = model.backbone.embed_tokens(ids) + model.heads.roles.step
    length = ids.shape[1]
    pos = cached_arange(length, ids.device).unsqueeze(0)
    add = encoder_mask(1, length, mask, ids.device, embeds.dtype)
    with torch.no_grad():
        _final, taps = model.backbone.forward_hidden(
            embeds, add, pos, disable_dropout=True, tap_layers=(3, 8)
        )
        raw3 = _rebuild_pool(model, taps[3], mask, torch, apply_ln=False)
        raw8 = _rebuild_pool(model, taps[8], mask, torch, apply_ln=False)
        z3 = model.encoder._pool(taps[3], mask)
        z8 = model.encoder._pool(taps[8], mask)
        fused = model.encoder.forward(ids, mask)
        squeezed3 = model.heads.md_fuse.squeeze(z3)
        squeezed8 = model.heads.md_fuse.squeeze(z8)
    assert torch.allclose(z3, _rebuild_pool(model, taps[3], mask, torch, apply_ln=True))
    assert torch.allclose(z8, _rebuild_pool(model, taps[8], mask, torch, apply_ln=True))
    assert _slot_ln_ok(z3, model.heads.pool_ln_eps)
    assert _slot_ln_ok(z8, model.heads.pool_ln_eps)
    assert torch.equal(fused[..., :192], squeezed3)
    assert torch.equal(fused[..., 192:], squeezed8)
    assert not torch.allclose(z3, z8)
    assert not torch.allclose(raw3, z3)
    stats = {
        "Z3_pooled_raw": tensor_stats(raw3),
        "Z8_pooled_raw": tensor_stats(raw8),
        "Z3_ln": tensor_stats(z3),
        "Z8_ln": tensor_stats(z8),
        "squeeze_ell": tensor_stats(squeezed3),
        "squeeze_L": tensor_stats(squeezed8),
        "fused_384": tensor_stats(fused),
        "note": (
            "CPU fixture, random init, K=4 concat. "
            "50-update GPU gate logged shapes only; these are not GPU activation stats."
        ),
    }
    print("ok per-depth LN", json.dumps(stats, sort_keys=True))
    return stats


def _nonzero_grad(param):
    return param.grad is not None and float(param.grad.detach().abs().sum()) > 0.0


def _zero_or_none(param):
    if param.grad is None:
        return True
    return float(param.grad.detach().abs().sum()) == 0.0


def check_grad_flow_and_stopgrad(torch):
    from model.modules import cached_arange, encoder_mask
    from model.stepjepa import StepJEPA
    from training.losses import jepa_loss_batch

    report = {}
    for mode in ("concat", "off"):
        cfg = _cfg(mode, 4)
        torch.manual_seed(0)
        model = StepJEPA(cfg, arm="A", load_pretrained=False, root=ROOT)
        model.train()
        batch = _batch(model, cfg, torch)
        ids, mask = batch["s0_ids"], batch["s0_mask"]
        retained = {}

        if mode == "concat":
            embeds = model.backbone.embed_tokens(ids) + model.heads.roles.step
            length = ids.shape[1]
            pos = cached_arange(length, ids.device).unsqueeze(0)
            add = encoder_mask(1, length, mask, ids.device, embeds.dtype)
            _final, taps = model.backbone.forward_hidden(
                embeds, add, pos, disable_dropout=True, tap_layers=(3, 8)
            )
            z3 = model.encoder._pool(taps[3], mask)
            z8 = model.encoder._pool(taps[8], mask)
            z3.retain_grad()
            z8.retain_grad()
            fused = model.heads.md_fuse(z3, z8)
            fused.pow(2).mean().backward()
            assert z3.grad is not None and float(z3.grad.abs().sum()) > 0
            assert z8.grad is not None and float(z8.grad.abs().sum()) > 0
            squeeze = model.heads.md_fuse.squeeze.weight
            assert _nonzero_grad(squeeze)
            lora3 = [
                p
                for n, p in model.named_parameters()
                if p.requires_grad and "h.2." in n and "lora_" in n
            ]
            lora8 = [
                p
                for n, p in model.named_parameters()
                if p.requires_grad and "h.7." in n and "lora_" in n
            ]
            assert lora3 and any(_nonzero_grad(p) for p in lora3)
            assert lora8 and any(_nonzero_grad(p) for p in lora8)
            retained = {
                "z3_grad_l1": float(z3.grad.abs().sum()),
                "z8_grad_l1": float(z8.grad.abs().sum()),
                "squeeze_grad_l1": float(squeeze.grad.abs().sum()),
                "layer3_lora_nonzero": True,
                "layer8_lora_nonzero": True,
            }
            model.zero_grad(set_to_none=True)

        gold = model.encode_steps(
            batch["s0_ids"],
            batch["s0_mask"],
            batch["step_ids"],
            batch["step_mask"],
            batch["trace_length"],
        )
        gold_steps = gold[:, 1:]
        assert gold_steps.requires_grad
        delta = model.resolve_delta(batch["x_ids"].shape[0], gold.device, eval_delta0=True)
        pred, _p_done = model.predictor.forward_step(
            batch["x_ids"],
            batch["x_mask"],
            gold[:, :1].detach(),
            delta,
        )
        loss = jepa_loss_batch(
            pred.unsqueeze(1), gold_steps[:, :1], batch["trace_length"].clamp_max(1)
        )
        loss.backward()
        # JEPA target detach must leave encoder-only heads without grads.
        # Shared backbone LoRA still trains through the predictor path.
        encoder_only = [
            (n, p)
            for n, p in model.named_parameters()
            if p.requires_grad
            and (
                n == "heads.pool_queries"
                or n.startswith("heads.roles.step")
                or n.startswith("heads.md_fuse")
            )
        ]
        predictor_heads = [
            p
            for n, p in model.named_parameters()
            if p.requires_grad
            and (
                n.startswith("heads.W_in")
                or n.startswith("heads.W_out")
                or n.startswith("heads.draft_vectors")
            )
        ]
        leak = [n for n, p in encoder_only if not _zero_or_none(p)]
        assert not leak, leak
        assert any(_nonzero_grad(p) for p in predictor_heads)
        retained["jepa_target_encoder_grads"] = "none"
        retained["jepa_predictor_grads"] = "nonzero"
        retained["gold_steps_requires_grad"] = True
        retained["gold_target_detached_in_jepa"] = True
        report[mode] = retained
        print("ok stop-grad", mode, json.dumps(retained, sort_keys=True))
    return report


def check_md_off_identity(torch):
    from load_config import load_config
    from model.encoder import Encoder
    from model.modules import cached_arange, encoder_mask
    from model.stepjepa import StepJEPA
    from model.stepjepa_reference import StepJEPAReference

    cfg = load_config()
    assert cfg["md"]["mode"] == "off"
    assert cfg["stepjepa"]["K"] == 2
    torch.manual_seed(0)
    live = StepJEPA(copy.deepcopy(cfg), arm="A", load_pretrained=False, root=ROOT)
    torch.manual_seed(0)
    ref = StepJEPAReference(copy.deepcopy(cfg), arm="A", load_pretrained=False, root=ROOT)
    live.eval()
    ref.eval()
    assert live.heads.md_fuse is None
    assert ref.heads.md_fuse is None
    batch = _batch(live, cfg, torch)
    ids, mask = batch["s0_ids"], batch["s0_mask"]
    with torch.no_grad():
        z_live = live.encoder.forward(ids, mask)
        z_ref = ref.encoder.forward(ids, mask)
        embeds = live.backbone.embed_tokens(ids) + live.heads.roles.step
        length = ids.shape[1]
        pos = cached_arange(length, ids.device).unsqueeze(0)
        add = encoder_mask(1, length, mask, ids.device, embeds.dtype)
        hidden = live.backbone.forward_hidden(embeds, add, pos, disable_dropout=True)
        pooled = Encoder(live.backbone, live.heads)._pool(hidden, mask)
    assert tuple(z_live.shape) == (1, 2, 384)
    assert torch.equal(z_live, pooled)
    # Same seed builds matching random init; eval encoder is dropout-off.
    max_delta = float((z_live - z_ref).abs().max())
    assert max_delta == 0.0, max_delta
    print("ok md-off identity", tuple(z_live.shape), "max_delta", max_delta)
    return {"shape": [1, 2, 384], "max_delta": max_delta, "md_fuse": None}


def check_resume_payload_roundtrip(torch):
    from training.epoch_train import load_train_checkpoint, save_train_checkpoint
    from training.trainer import cosine_lr, param_groups, set_seed
    from model.stepjepa import StepJEPA
    from torch.optim import AdamW
    import tempfile

    cfg = _cfg("concat", 4)
    set_seed(0)
    model = StepJEPA(cfg, arm="A", load_pretrained=False, root=ROOT)
    opt = AdamW(param_groups(model, cfg, "A"), lr=cfg["optimizer"]["lr"])
    loss = next(p for p in model.parameters() if p.requires_grad).sum()
    loss.backward()
    opt.step()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "checkpoint_last.pt"
        save_train_checkpoint(
            path,
            model,
            opt,
            arm="A",
            seed=0,
            epoch=1,
            step=7,
            cursor=28,
            val_accuracy=None,
            cfg=cfg,
        )
        payload = torch.load(path, map_location="cpu", weights_only=False)
        for key in (
            "arm",
            "seed",
            "epoch",
            "step",
            "cursor",
            "state_dict",
            "optimizer",
            "rng",
            "md",
            "K",
            "lr_scale",
        ):
            assert key in payload, key
        assert payload["step"] == 7
        assert payload["cursor"] == 28
        assert "heads.md_fuse.squeeze.weight" in payload["state_dict"]
        model2 = StepJEPA(cfg, arm="A", load_pretrained=False, root=ROOT)
        opt2 = AdamW(param_groups(model2, cfg, "A"), lr=cfg["optimizer"]["lr"])
        loaded = load_train_checkpoint(path, model2, opt2, restore_rng=True)
        assert loaded["step"] == 7
        w1 = model.heads.md_fuse.squeeze.weight.detach()
        w2 = model2.heads.md_fuse.squeeze.weight.detach()
        assert torch.equal(w1, w2)
        assert abs(float(payload["lr_scale"]) - cosine_lr(6, 900, 30090)) < 1e-12
    print("ok resume payload roundtrip")
    return {"keys": sorted(payload.keys()), "step": 7, "cursor": 28}


def check_md_half_diagnostics(torch):
    """Half JEPA logs. Concat and duplicate_final expose 192/192. Vanilla does not.

    Training still uses the 384-d JEPA MSE. Halves are diagnostics only.
    """
    from model.stepjepa import StepJEPA

    report = {}
    for mode in ("concat", "duplicate_final", "off"):
        cfg = _cfg(mode, 4)
        torch.manual_seed(0)
        model = StepJEPA(cfg, arm="A", load_pretrained=False, root=ROOT)
        model.train()
        batch = _batch(model, cfg, torch)
        parts = model.forward_train(batch, step=0, total_steps=8)
        jepa = float(parts["jepa"].detach())
        if mode == "off":
            assert model.heads.md_fuse is None
            for key in ("jepa_ell", "jepa_L", "sigreg_ell", "sigreg_L"):
                assert key not in parts, key
            report[mode] = {"jepa": jepa, "halves": "unavailable"}
            print("ok halves unavailable", mode, "jepa", jepa)
            continue
        assert model.heads.md_fuse is not None
        assert model.heads.md_fuse.half == 192
        jepa_ell = float(parts["jepa_ell"].detach())
        jepa_L = float(parts["jepa_L"].detach())
        mean_halves = 0.5 * (jepa_ell + jepa_L)
        assert abs(jepa - mean_halves) < 1e-5, (jepa, jepa_ell, jepa_L)
        if mode == "duplicate_final":
            gold = model.encode_steps(
                batch["s0_ids"],
                batch["s0_mask"],
                batch["step_ids"],
                batch["step_mask"],
                batch["trace_length"],
            )
            assert torch.allclose(gold[..., :192], gold[..., 192:])
        report[mode] = {
            "jepa": jepa,
            "jepa_ell": jepa_ell,
            "jepa_L": jepa_L,
            "mean_halves": mean_halves,
        }
        print("ok halves", mode, json.dumps(report[mode], sort_keys=True))
    return report


def check_pilot_metric_fields():
    from training.pilot_train import PILOT_FIELDS, _average_pilot_rows

    for name in (
        "total",
        "jepa",
        "sigreg",
        "rec",
        "pdec",
        "done",
        "ans",
        "cot",
        "jepa_ell",
        "jepa_L",
        "step_seconds",
        "allocated_vram",
        "reserved_vram",
    ):
        assert name in PILOT_FIELDS, name
    vanilla = _average_pilot_rows(
        [
            {
                "total": 1.0,
                "jepa": 0.4,
                "sigreg": 0.2,
                "rec": 0.1,
                "pdec": 0.1,
                "done": 0.1,
                "ans": 0.1,
                "cot": 0.1,
                "lambda_j": 0.0,
                "p_ro": 0.0,
                "p_ro_realized": 0.0,
            }
        ]
    )
    assert vanilla["jepa"] == 0.4
    assert vanilla["jepa_ell"] == "unavailable"
    assert vanilla["jepa_L"] == "unavailable"
    concat = _average_pilot_rows(
        [
            {
                "total": 1.0,
                "jepa": 0.5,
                "sigreg": 0.2,
                "rec": 0.1,
                "pdec": 0.1,
                "done": 0.1,
                "ans": 0.1,
                "cot": 0.1,
                "lambda_j": 0.0,
                "p_ro": 0.0,
                "p_ro_realized": 0.0,
                "jepa_ell": 0.4,
                "jepa_L": 0.6,
                "sigreg_ell": 0.2,
                "sigreg_L": 0.2,
            }
        ]
    )
    assert concat["jepa_ell"] == 0.4
    assert concat["jepa_L"] == 0.6
    print("ok pilot metric fields")
    return {"fields": list(PILOT_FIELDS)}


def main():
    try:
        import torch
    except ImportError:
        print("BLOCKED: torch missing; MD verify tests not run")
        return 0

    from training.pilot_train import pick_train_panel

    recs = [{"id": f"train-{i}"} for i in range(20)]
    a = [r["id"] for r in pick_train_panel(recs, 5, 0)]
    b = [r["id"] for r in pick_train_panel(recs, 5, 0)]
    c = [r["id"] for r in pick_train_panel(recs, 5, 1)]
    assert a == b and len(a) == 5
    assert a != c
    print("ok train panel seed", a)
    check_pilot_metric_fields()
    check_per_depth_ln_and_stats(torch)
    check_grad_flow_and_stopgrad(torch)
    check_md_half_diagnostics(torch)
    check_md_off_identity(torch)
    try:
        from training.epoch_train import save_train_checkpoint  # noqa: F401
    except ImportError:
        print("skip resume roundtrip; save_train_checkpoint not wired yet")
    else:
        check_resume_payload_roundtrip(torch)
    print("ok md verify")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
