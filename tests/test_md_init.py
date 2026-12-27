"""
Purpose: Paired init. Same seed matches vanilla and concat shared heads and RNG.
Inputs: Default off config and K=4 concat.
Outputs: Pass/fail on stdout.
CPU fixture only. Not a train run. Not Table 14.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

VANILLA_PRETRAINED_HASH = (
    "5f05e7db610dce70efcc5810cd0c99873f9f63971243cf4a3923779be1594fb4"
)


def _cfg(mode, k=4):
    from load_config import load_config

    cfg = copy.deepcopy(load_config())
    cfg["md"]["mode"] = mode
    cfg["stepjepa"]["K"] = int(k)
    cfg["runtime"] = dict(cfg.get("runtime") or {})
    cfg["runtime"]["activation_checkpoint"] = False
    return cfg


def _build(mode, torch, load_pretrained, seed=0):
    from model.stepjepa import StepJEPA

    torch.manual_seed(seed)
    return StepJEPA(
        _cfg(mode, 4), arm="A", load_pretrained=load_pretrained, root=ROOT
    )


def _shared_heads(model):
    heads = model.heads
    return {
        "W_in": heads.W_in.weight,
        "W_out": heads.W_out.weight,
        "roles": torch_cat_params(heads.roles),
        "pool_queries": heads.pool_queries,
        "draft_vectors": heads.draft_vectors,
        "halt.weight": heads.halt.weight,
        "halt.bias": heads.halt.bias,
    }


def torch_cat_params(module):
    import torch

    return torch.cat([p.detach().reshape(-1) for p in module.parameters()])


def _assert_pair(vanilla, concat, torch):
    assert vanilla.heads.md_fuse is None
    assert not any("md_fuse" in name for name, _ in vanilla.named_parameters())
    assert concat.heads.md_fuse is not None
    fuse = concat.heads.md_fuse.squeeze.weight
    assert tuple(fuse.shape) == (192, 384)
    assert int(fuse.numel()) == 73728
    left = _shared_heads(vanilla)
    right = _shared_heads(concat)
    for name in left:
        assert torch.equal(left[name], right[name]), name
    assert torch.equal(vanilla.heads.W_in.weight, concat.heads.W_in.weight)
    assert torch.equal(vanilla.heads.W_out.weight, concat.heads.W_out.weight)


def check_pair(torch, load_pretrained):
    from training.collect import model_hash

    vanilla = _build("off", torch, load_pretrained)
    vanilla_rng = torch.get_rng_state().clone()
    vanilla_draw = torch.randint(0, 17, (8,))
    concat = _build("concat", torch, load_pretrained)
    concat_rng = torch.get_rng_state().clone()
    concat_draw = torch.randint(0, 17, (8,))
    _assert_pair(vanilla, concat, torch)
    assert torch.equal(vanilla_rng, concat_rng)
    assert torch.equal(vanilla_draw, concat_draw)
    concat_again = _build("concat", torch, load_pretrained)
    assert torch.equal(
        concat.heads.md_fuse.squeeze.weight,
        concat_again.heads.md_fuse.squeeze.weight,
    )
    hashes = {
        "vanilla": model_hash(vanilla),
        "concat": model_hash(concat),
    }
    print(
        "ok paired init",
        "pretrained" if load_pretrained else "random",
        "vanilla",
        hashes["vanilla"],
        "concat",
        hashes["concat"],
        "randint",
        vanilla_draw.tolist(),
    )
    return hashes


def check_pretrained_keeps_rng(torch):
    torch.manual_seed(0)
    before = torch.get_rng_state().clone()
    _ = _build("off", torch, False)
    after_random = torch.get_rng_state().clone()
    torch.manual_seed(0)
    _ = _build("off", torch, True)
    after_loaded = torch.get_rng_state().clone()
    assert torch.equal(after_random, after_loaded)
    assert not torch.equal(before, after_loaded)
    print("ok load_pretrained does not rewind RNG")


def main():
    try:
        import torch
    except ImportError:
        print("BLOCKED: torch missing; MD init tests not run")
        return 0

    from load_config import load_config

    cfg = load_config()
    assert cfg["md"]["mode"] == "off"
    assert cfg["stepjepa"]["K"] == 2
    check_pair(torch, False)
    weight_path = ROOT / cfg["paths"]["weights"]
    if weight_path.is_file():
        check_pretrained_keeps_rng(torch)
        hashes = check_pair(torch, True)
        assert hashes["vanilla"] == VANILLA_PRETRAINED_HASH, hashes["vanilla"]
    else:
        print("BLOCKED: pretrained weights not local; random-init pair still checked")
    print("ok md init")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
