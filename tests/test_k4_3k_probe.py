"""
Purpose: Cheap CPU tests for probes A-E. Fixture rows and synthetic tensors only.
Inputs: configs/concat_k4_3k.yaml.
Outputs: Pass/fail on stdout.
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _concat_cfg():
    from load_config import load_config

    cfg = copy.deepcopy(load_config(ROOT / "configs/concat_k4_3k.yaml"))
    cfg["runtime"] = dict(cfg.get("runtime") or {})
    cfg["runtime"]["activation_checkpoint"] = False
    cfg["lora"] = dict(cfg["lora"])
    cfg["lora"]["dropout"] = 0.0
    return cfg


def _fixture_batch(model, cfg, torch):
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


def test_mean_mse_matches_jepa(torch):
    from probes.metrics import mean_mse_batch
    from training.losses import jepa_loss_batch

    torch.manual_seed(0)
    pred = torch.randn(2, 3, 4, 8)
    gold = torch.randn(2, 3, 4, 8)
    trace = torch.tensor([3, 1])
    a = float(mean_mse_batch(pred, gold, trace).item())
    b = float(jepa_loss_batch(pred, gold, trace).item())
    assert abs(a - b) < 1e-6, (a, b)
    print("ok mean-MSE matches jepa_loss_batch")


def test_a_nmse_matches_jepa_reduction(torch):
    from probes.metrics import example_feature_variance_sum, nmse, pack_valid_steps, target_variance
    from training.losses import jepa_loss_batch

    torch.manual_seed(3)
    pred = torch.randn(6, 4, 4, 8)
    gold = torch.randn(6, 4, 4, 8)
    trace = torch.tensor([1, 2, 3, 4, 2, 1])
    mse = jepa_loss_batch(pred, gold, trace)
    feat_sum, n = example_feature_variance_sum(gold, trace)
    var = (feat_sum / n).mean()
    packed_var = target_variance(pack_valid_steps(gold, trace))
    paired = float(nmse(mse, var).item())
    mixed = float(nmse(mse, packed_var).item())
    assert n == 6
    assert abs(paired - float((mse / (var + 1e-8)).item())) < 1e-6
    # Variable-length batches make packed V a different reduction from jepa MSE.
    assert abs(float(var.item()) - float(packed_var.item())) > 1e-6
    assert abs(paired - mixed) > 1e-6
    print("ok A NMSE uses example-mean V matching jepa_loss_batch", paired)


def test_nmse_invariance(torch):
    from probes.metrics import nmse_invariance

    torch.manual_seed(1)
    pred = torch.randn(16, 5)
    target = torch.randn(16, 5)
    mean_nmse, sum_nmse = nmse_invariance(pred, target)
    assert abs(mean_nmse - sum_nmse) < 1e-5, (mean_nmse, sum_nmse)
    print("ok NMSE invariance", mean_nmse)


def test_rank_and_cka(torch):
    from probes.metrics import covariance_eigh, effective_rank_from_eigs, linear_cka

    torch.manual_seed(2)
    iso = torch.randn(80, 6)
    rank1 = torch.randn(80, 1) @ torch.randn(1, 6)
    r_iso = effective_rank_from_eigs(covariance_eigh(iso))
    r_one = effective_rank_from_eigs(covariance_eigh(rank1))
    assert r_iso > r_one + 1.0, (r_iso, r_one)
    cka = float(linear_cka(iso, iso).item())
    assert abs(cka - 1.0) < 1e-4, cka
    print("ok rank isotropic vs rank-1 and CKA self", r_iso, r_one, cka)


def test_derangement():
    from probes.metrics import length_bucketed_derangement

    ids = [f"id{i}" for i in range(14)]
    lengths = [1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 8, 8, 8, 8]
    der = length_bucketed_derangement(ids, lengths, seed=0)
    assert der["n_skipped"] == 0
    assert der["no_fixed_points"] is True
    mapping = der["mapping"]
    by_id = dict(zip(ids, lengths))
    for src, dst in mapping.items():
        assert src != dst
        assert by_id[src] == by_id[dst]
    singleton = length_bucketed_derangement(["only"], [4], seed=0)
    assert singleton["n_skipped"] == 1
    print("ok derangement no fixed points, buckets stay inside")


def test_fixture_encode(torch):
    from model.stepjepa import StepJEPA
    from probes.encode import concat_taps, duplicate_final_forward, shuffled_fuse

    cfg = _concat_cfg()
    model = StepJEPA(cfg, arm="A", load_pretrained=False, root=ROOT)
    model.eval()
    batch = _fixture_batch(model, cfg, torch)
    ids, mask = batch["s0_ids"], batch["s0_mask"]
    with torch.no_grad():
        taps = concat_taps(model, ids, mask)
        fused = model.encoder.forward(ids, mask)
        dup = duplicate_final_forward(model, ids, mask)
        shuffled = shuffled_fuse(model, taps["z_last"], taps["z_last"])
        mixed = shuffled_fuse(model, taps["z_ell"] + 0.5, taps["z_last"])
    assert tuple(taps["squeeze_ell"].shape[-1:]) == (192,)
    assert tuple(taps["squeeze_L"].shape[-1:]) == (192,)
    assert tuple(taps["fused"].shape[-1:]) == (384,)
    assert torch.allclose(fused[..., :192], taps["squeeze_ell"])
    assert torch.allclose(fused[..., 192:], taps["squeeze_L"])
    assert torch.allclose(dup[..., :192], dup[..., 192:])
    assert torch.allclose(shuffled[..., :192], shuffled[..., 192:])
    assert not torch.allclose(mixed[..., :192], fused[..., :192])
    assert torch.allclose(mixed[..., 192:], fused[..., 192:])
    assert model.heads.md_mode == "concat"
    print("ok fixture concat halves, duplicate-final, shuffled keeps L")


def test_downstream_slots(torch):
    from model.stepjepa import StepJEPA

    cfg = _concat_cfg()
    model = StepJEPA(cfg, arm="A", load_pretrained=False, root=ROOT)
    bad = torch.zeros(1, 4, 192)
    good = torch.zeros(1, 4, 384)
    try:
        model.heads.downstream_slots(bad)
        raise AssertionError("downstream_slots accepted 192-d")
    except ValueError:
        pass
    out = model.heads.downstream_slots(good)
    assert tuple(out.shape) == (1, 4, 384)
    print("ok downstream_slots rejects 192 and accepts 384")


def test_default_config_guard():
    from load_config import load_config, md_mode
    from probes.k4_3k import default_config_guard, job_config_guard

    cfg = load_config()
    assert md_mode(cfg) == "off"
    assert int(cfg["stepjepa"]["K"]) == 2
    default_config_guard()
    jobs = job_config_guard()
    assert jobs["concat"]["md_mode"] == "concat"
    assert jobs["vanilla"]["md_mode"] == "off"
    assert jobs["gate"]["K"] == 4
    print("ok default config guard md.mode off K=2")


def main():
    try:
        import torch
    except ImportError:
        print("BLOCKED: torch missing; probe tests not run")
        return 0

    test_mean_mse_matches_jepa(torch)
    test_a_nmse_matches_jepa_reduction(torch)
    test_nmse_invariance(torch)
    test_rank_and_cka(torch)
    test_derangement()
    test_fixture_encode(torch)
    test_downstream_slots(torch)
    test_default_config_guard()
    print("ok k4 3k probe tests")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
