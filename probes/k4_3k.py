"""
Purpose: Frozen-checkpoint K=4 3K probes A-E. Does not retrain. Short 3000-update pilot, not a finished full training run.
Inputs: Concat and vanilla 3K checkpoints, pretok val, CUDA.
Outputs: runs/k4_3k_probe/ JSON summaries.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EPS = 1e-8
CONCAT_SHA = "bc9d2cc9fed1c41d61c5168fa353974560538f328adcf82142e5be87d3a2a99a"
VANILLA_SHA = "afe2a69fea8ea5280294c137783650a60e42bbbf3400e4d21639ba130e5cad8a"
GATE_SHA = "10bcaad7adf5215d5970f3ddfd8c068cc346805936be218476569c8347baa56e"
TRAIN_JSONL_SHA = "00d1db09946564a2960d0f6104c06b0204e53a89279812f86af6f95c438348e7"
VAL_JSONL_SHA = "2e8a350ceb9cc8b788f6f984b59a54f701f326064d9c4865a27bd62fd46eb0d2"
SIDECAR_SHA = "e0d47755b9372675f4e4beb1b14745f1d135db3505911a1b9652d4a7b1eb4fde"
WEIGHTS_SHA = "1d5f22894bd086f1ce7d3d837ecddc15f2a103cae1827f683a7556312aca1808"
TOKENIZER_SHA = "bcd04f0eadf90287bd26e1a183ac487d8a141b09b06aecb7725bbdd343640f2e"
PARQUET_TRAIN_SHA = "3b3e56a4412ec4edf1ac3efe75be5b911428744506529cb97c7f057d0a560e2b"
PARQUET_VAL_SHA = "b1d4694cbc7c4b8cd58d09f1454588dfb9e8565584df27d4d22f16c01efde7ff"
PARQUET_TEST_SHA = "53fc5a1bd92fd316a6d7b02a598b2872499c48aa0f32c76eefafe02dc13682ff"
PRETOK_N_TRAIN = 385246
PRETOK_N_VAL = 494
LIVE_TOTAL_STEPS = 30090
PILOT_STEP = 3000
VAL_TRACE_HIST = {1: 26, 2: 155, 3: 140, 4: 91, 5: 53, 6: 18, 7: 8, 8: 3}

DEFAULT_CONCAT_CFG = "configs/concat_k4_3k.yaml"
DEFAULT_VANILLA_CFG = "configs/vanilla_k4_3k.yaml"
DEFAULT_GATE_CFG = "configs/concat_k4_gate.yaml"
DEFAULT_CONCAT_CKPT = "runs/md_concat_k4_3k/A/0/checkpoint_last.pt"
DEFAULT_VANILLA_CKPT = "runs/k4_off_3k/A/0/checkpoint_last.pt"
DEFAULT_GATE_CKPT = "runs/md_concat_k4_gate/A/0/checkpoint.pt"
DEFAULT_OUT = "runs/k4_3k_probe"


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str) + "\n")


def load_json(path):
    return json.loads(Path(path).read_text())


def tensor_list(tensor):
    return [float(v) for v in tensor.detach().cpu().reshape(-1).tolist()]


def finite_or_raise(payload, path=""):
    if isinstance(payload, dict):
        for key, value in payload.items():
            finite_or_raise(value, f"{path}.{key}" if path else str(key))
        return
    if isinstance(payload, (list, tuple)):
        for i, value in enumerate(payload):
            finite_or_raise(value, f"{path}[{i}]")
        return
    if isinstance(payload, float):
        if payload != payload or payload in (float("inf"), float("-inf")):
            raise RuntimeError(f"non-finite scalar at {path}: {payload}")


def header(
    *,
    seed,
    split,
    n,
    checkpoint,
    checkpoint_sha256,
    config,
    md_mode,
    md_layers,
    arm="A",
    k=4,
):
    return {
        "pilot_diagnostic": True,
        "diagnostic": True,
        "seed": int(seed),
        "arm": arm,
        "K": int(k),
        "split": split,
        "n": int(n),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha256,
        "config": str(config),
        "md_mode": md_mode,
        "md_layers": list(md_layers),
        "mse_convention": "mean_over_valid_coords",
        "eps": EPS,
    }


def resolve_path(path):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    return path


def default_config_guard():
    from load_config import load_config, md_mode

    cfg = load_config(ROOT / "configs" / "default.yaml")
    mode = md_mode(cfg)
    k = int(cfg["stepjepa"]["K"])
    if mode != "off" or k != 2:
        raise RuntimeError(f"default configs/default.yaml drifted: md.mode={mode} K={k}")
    return {"md_mode": mode, "K": k, "ok": True}


def job_config_guard():
    from load_config import load_config, md_mode

    concat = load_config(ROOT / DEFAULT_CONCAT_CFG)
    vanilla = load_config(ROOT / DEFAULT_VANILLA_CFG)
    gate = load_config(ROOT / DEFAULT_GATE_CFG)
    checks = {
        "concat": {
            "K": int(concat["stepjepa"]["K"]),
            "md_mode": md_mode(concat),
            "layers": list(concat["md"]["layers"]),
        },
        "vanilla": {
            "K": int(vanilla["stepjepa"]["K"]),
            "md_mode": md_mode(vanilla),
            "layers": list(vanilla["md"]["layers"]),
        },
        "gate": {
            "K": int(gate["stepjepa"]["K"]),
            "md_mode": md_mode(gate),
            "layers": list(gate["md"]["layers"]),
        },
    }
    if checks["concat"]["K"] != 4 or checks["concat"]["md_mode"] != "concat":
        raise RuntimeError(f"concat 3K config mismatch: {checks['concat']}")
    if checks["vanilla"]["K"] != 4 or checks["vanilla"]["md_mode"] != "off":
        raise RuntimeError(f"vanilla 3K config mismatch: {checks['vanilla']}")
    if checks["gate"]["K"] != 4 or checks["gate"]["md_mode"] != "concat":
        raise RuntimeError(f"gate config mismatch: {checks['gate']}")
    if checks["concat"]["layers"] != [3, 8] or checks["gate"]["layers"] != [3, 8]:
        raise RuntimeError("concat/gate layers must stay [3, 8]")
    return checks


def hash_check(path, expected, label):
    path = resolve_path(path)
    if not path.is_file():
        raise RuntimeError(f"missing {label}: {path}")
    got = sha256_file(path)
    matched = got == expected
    if (not matched) and ("checkpoint" not in label):
        raise RuntimeError(f"{label} SHA256 {got} != pin {expected}")
    return {"path": str(path), "sha256": got, "ok": True, "matched_published_pin": matched}


def pretok_and_asset_hashes():
    payload = {
        "concat_ckpt": hash_check(DEFAULT_CONCAT_CKPT, CONCAT_SHA, "concat 3K checkpoint"),
        "vanilla_ckpt": hash_check(DEFAULT_VANILLA_CKPT, VANILLA_SHA, "vanilla 3K checkpoint"),
        "train_jsonl": hash_check("data/cache/train.jsonl", TRAIN_JSONL_SHA, "pretok train"),
        "validation_jsonl": hash_check(
            "data/cache/validation.jsonl", VAL_JSONL_SHA, "pretok val"
        ),
        "weights": hash_check(
            "weights/ar-19M-10e18.safetensors", WEIGHTS_SHA, "SMDM weights"
        ),
        "tokenizer": hash_check(
            "assets/tokenizer/tokenizer.json", TOKENIZER_SHA, "tokenizer"
        ),
        "parquet_train": hash_check(
            "data/gsm8k-aug/data/train-00000-of-00001.parquet",
            PARQUET_TRAIN_SHA,
            "parquet train",
        ),
        "parquet_val": hash_check(
            "data/gsm8k-aug/data/validation-00000-of-00001.parquet",
            PARQUET_VAL_SHA,
            "parquet val",
        ),
        "parquet_test": hash_check(
            "data/gsm8k-aug/data/test-00000-of-00001.parquet",
            PARQUET_TEST_SHA,
            "parquet test",
        ),
    }
    gate_path = resolve_path(DEFAULT_GATE_CKPT)
    if gate_path.is_file():
        payload["gate_ckpt"] = hash_check(DEFAULT_GATE_CKPT, GATE_SHA, "gate checkpoint")
    else:
        payload["gate_ckpt"] = {"status": "optional_absent"}
    sidecar_path = ROOT / "data" / "cache" / "sidecar.json"
    if sidecar_path.is_file():
        sidecar = load_json(sidecar_path)
        payload["sidecar"] = hash_check(
            "data/cache/sidecar.json", SIDECAR_SHA, "pretok sidecar"
        )
        payload["sidecar_jsonl_sha256"] = sidecar.get("jsonl_sha256")
        payload["sidecar_row_counts"] = sidecar.get("row_counts")
    else:
        payload["sidecar"] = {"status": "optional_absent"}
    return payload


def val_id_and_hist_check():
    from collections import Counter

    from data.pretokenize import load_cache

    rows = load_cache(ROOT / "data" / "cache" / "validation.jsonl")
    if len(rows) != PRETOK_N_VAL:
        raise RuntimeError(f"pretok val rows {len(rows)} != {PRETOK_N_VAL}")
    hist = dict(sorted(Counter(int(r["trace_length"]) for r in rows).items()))
    if hist != VAL_TRACE_HIST:
        raise RuntimeError(f"val trace_length hist {hist} != {VAL_TRACE_HIST}")
    ids = [r["id"] for r in rows]
    summary_path = ROOT / "runs" / "md_concat_k4_3k" / "A" / "0" / "val_diagnostic.json"
    matched = None
    if summary_path.is_file():
        summary = load_json(summary_path)
        expected = summary.get("example_ids")
        matched = ids == expected
        if not matched:
            raise RuntimeError("pretok val IDs do not match 3K concat val_diagnostic.json")
    return {
        "n": len(rows),
        "ids_match_3k_summary": matched,
        "trace_length_hist": hist,
        "first_id": ids[0],
        "last_id": ids[-1],
    }


def synthetic_metric_check():
    import torch

    from probes.metrics import (
        canonical_correlations,
        covariance_eigh,
        effective_rank_from_eigs,
        length_bucketed_derangement,
        linear_cka,
        mean_mse_batch,
        nmse_invariance,
        participation_ratio,
    )
    from training.losses import jepa_loss_batch

    torch.manual_seed(0)
    pred = torch.randn(3, 4, 4, 8)
    gold = torch.randn(3, 4, 4, 8)
    trace = torch.tensor([4, 2, 3])
    a = float(mean_mse_batch(pred, gold, trace).item())
    b = float(jepa_loss_batch(pred, gold, trace).item())
    if abs(a - b) > 1e-6:
        raise RuntimeError(f"mean-MSE {a} != jepa_loss_batch {b}")
    packed_pred = torch.randn(20, 6)
    packed_tgt = torch.randn(20, 6)
    nmse_mean, nmse_sum = nmse_invariance(packed_pred, packed_tgt)
    if abs(nmse_mean - nmse_sum) > 1e-5:
        raise RuntimeError(f"NMSE invariance failed: {nmse_mean} vs {nmse_sum}")
    iso = torch.randn(64, 8)
    rank_iso = effective_rank_from_eigs(covariance_eigh(iso))
    rank1 = torch.randn(64, 1) @ torch.randn(1, 8)
    rank_one = effective_rank_from_eigs(covariance_eigh(rank1))
    if not (rank_iso > rank_one + 1.0):
        raise RuntimeError(f"rank isotropic {rank_iso} not above rank-1 {rank_one}")
    cka = float(linear_cka(iso, iso).item())
    if abs(cka - 1.0) > 1e-4:
        raise RuntimeError(f"CKA self {cka} != 1")
    ids = [f"e{i}" for i in range(12)]
    lengths = [1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 4, 4]
    der = length_bucketed_derangement(ids, lengths, seed=0)
    if der["n_skipped"] != 0 or not der["no_fixed_points"]:
        raise RuntimeError(f"synthetic derangement failed: {der}")
    pr = participation_ratio(covariance_eigh(iso))
    cca = canonical_correlations(iso, iso)
    return {
        "mean_mse_matches_jepa_loss_batch": True,
        "nmse_invariance": True,
        "rank_iso": rank_iso,
        "rank_one": rank_one,
        "cka_self": cka,
        "participation_ratio_iso": pr,
        "cca_self_mean": float(cca.mean().item()),
        "derangement_ok": True,
    }


def fixture_concat_encode_check():
    import copy

    import torch

    from data.collator import collate_records
    from data.gsm8k_aug import load_records
    from load_config import load_config
    from model.stepjepa import StepJEPA
    from probes.encode import concat_taps, duplicate_final_forward, shuffled_fuse

    cfg = copy.deepcopy(load_config(ROOT / DEFAULT_CONCAT_CFG))
    cfg["runtime"] = dict(cfg.get("runtime") or {})
    cfg["runtime"]["activation_checkpoint"] = False
    cfg["lora"] = dict(cfg["lora"])
    cfg["lora"]["dropout"] = 0.0
    model = StepJEPA(cfg, arm="A", load_pretrained=False, root=ROOT)
    model.eval()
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
    ids = torch.tensor(raw["s0_ids"])
    mask = torch.tensor(raw["s0_mask"])
    with torch.no_grad():
        taps = concat_taps(model, ids, mask)
        fused_enc = model.encoder.forward(ids, mask)
        dup = duplicate_final_forward(model, ids, mask)
        shuffled = shuffled_fuse(model, taps["z_last"], taps["z_last"])
    if tuple(taps["squeeze_ell"].shape) != (1, 4, 192):
        raise RuntimeError(f"squeeze_ell shape {tuple(taps['squeeze_ell'].shape)}")
    if tuple(taps["squeeze_L"].shape) != (1, 4, 192):
        raise RuntimeError(f"squeeze_L shape {tuple(taps['squeeze_L'].shape)}")
    if tuple(taps["fused"].shape) != (1, 4, 384):
        raise RuntimeError(f"fused shape {tuple(taps['fused'].shape)}")
    if not torch.allclose(taps["fused"][..., :192], taps["squeeze_ell"]):
        raise RuntimeError("fused left half != squeeze(ell)")
    if not torch.allclose(taps["fused"][..., 192:], taps["squeeze_L"]):
        raise RuntimeError("fused right half != squeeze(L)")
    if not torch.allclose(taps["fused"], fused_enc):
        raise RuntimeError("tap fuse != Encoder.forward concat")
    if not torch.allclose(dup[..., :192], dup[..., 192:]):
        raise RuntimeError("duplicate-final halves differ")
    if model.heads.md_mode != "concat":
        raise RuntimeError("md_mode was not restored to concat")
    if not torch.allclose(shuffled[..., :192], shuffled[..., 192:]):
        raise RuntimeError("shuffle helper fuse(L, L) halves differ")
    try:
        model.heads.downstream_slots(taps["squeeze_ell"])
        raise RuntimeError("downstream_slots accepted 192-d")
    except ValueError:
        pass
    accepted = model.heads.downstream_slots(taps["fused"])
    if tuple(accepted.shape) != (1, 4, 384):
        raise RuntimeError("downstream_slots rejected 384-d")
    return {
        "squeeze_ell": list(taps["squeeze_ell"].shape),
        "squeeze_L": list(taps["squeeze_L"].shape),
        "fused": list(taps["fused"].shape),
        "half_equality": True,
        "duplicate_final_halves_equal": True,
        "md_mode_restored": True,
        "downstream_slots_384": True,
        "cuda_required": False,
        "loaded_3k_weights": False,
    }


def rng_restore_fixture_check():
    """Cheap CPU check that snapshot/restore of torch RNG repeats a dropout mask."""
    import torch
    import torch.nn as nn

    drop = nn.Dropout(0.1)
    drop.train()
    x = torch.ones(64)
    cpu = torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    y1 = drop(x)
    torch.set_rng_state(cpu)
    if cuda is not None:
        torch.cuda.set_rng_state_all(cuda)
    y2 = drop(x)
    ok = bool(torch.equal(y1, y2))
    return {"ok": ok, "policy_if_fail": "dropout_off"}


def run_check(out_dir):
    import torch

    out_dir = resolve_path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "pilot_diagnostic": True,
        "diagnostic": True,
        "phase": "check",
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_required": False,
        "loaded_3k_val_forward": False,
        "torch": torch.__version__,
        "default_config": default_config_guard(),
        "job_configs": job_config_guard(),
        "hashes": pretok_and_asset_hashes(),
        "val": val_id_and_hist_check(),
        "metrics": synthetic_metric_check(),
        "fixture_encode": fixture_concat_encode_check(),
        "rng_restore_fixture": rng_restore_fixture_check(),
        "utc": utc_now(),
    }
    write_json(out_dir / "local_check.json", payload)
    print("ok --check", out_dir / "local_check.json", flush=True)
    return payload


def require_cuda():
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("A-E probes require CUDA")
    return torch.device("cuda")


def load_pretok_val():
    from data.pretokenize import load_cache

    rows = load_cache(ROOT / "data" / "cache" / "validation.jsonl")
    if len(rows) != PRETOK_N_VAL:
        raise RuntimeError(f"pretok val rows {len(rows)} != {PRETOK_N_VAL}")
    return rows


def load_pretok_train():
    from data.pretokenize import load_cache

    rows = load_cache(ROOT / "data" / "cache" / "train.jsonl")
    if len(rows) != PRETOK_N_TRAIN:
        raise RuntimeError(f"pretok train rows {len(rows)} != {PRETOK_N_TRAIN}")
    return rows


def build_loaded_model(cfg, ckpt_path, device, load_optimizer=False, weights_only=False):
    import torch
    from torch.optim import AdamW

    from training.epoch_train import load_train_checkpoint
    from training.precision import maybe_fused_adamw_kwargs
    from training.trainer import build_model, param_groups

    model = build_model(cfg, "A", load_pretrained=True, root=ROOT).to(device)
    optimizer = None
    if load_optimizer:
        optimizer = AdamW(
            param_groups(model, cfg, "A"),
            betas=(cfg["optimizer"]["beta1"], cfg["optimizer"]["beta2"]),
            eps=cfg["optimizer"]["epsilon"],
            **maybe_fused_adamw_kwargs(device),
        )
    ckpt_path = resolve_path(ckpt_path)
    if weights_only:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(payload["state_dict"])
    else:
        payload = load_train_checkpoint(
            ckpt_path, model, optimizer=optimizer, restore_rng=False
        )
    if optimizer is not None:
        for state in optimizer.state.values():
            for key, value in list(state.items()):
                if torch.is_tensor(value):
                    state[key] = value.to(device)
    return model, optimizer, payload


def unload(model, optimizer=None):
    import gc

    import torch

    del model
    if optimizer is not None:
        del optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def iter_batches(records, size):
    for start in range(0, len(records), size):
        yield records[start : start + size]


def collate_to_device(records, model, cfg, device):
    from training.trainer import collate_stepjepa, to_device_batch

    raw = collate_stepjepa(records, model, cfg)
    return to_device_batch(raw, device)


def concat_half_jepa(pred, gold_steps, trace_length):
    from probes.metrics import mean_mse_batch

    half = pred.shape[-1] // 2
    jepa_384 = mean_mse_batch(pred, gold_steps, trace_length)
    jepa_ell = mean_mse_batch(pred[..., :half], gold_steps[..., :half], trace_length)
    jepa_l = mean_mse_batch(pred[..., half:], gold_steps[..., half:], trace_length)
    return jepa_384, jepa_ell, jepa_l


def accumulate_example_mse(store, pred, gold_steps, trace_length):
    jepa_384, jepa_ell, jepa_l = concat_half_jepa(pred, gold_steps, trace_length)
    n = int((trace_length > 0).sum().item())
    store["n"] += n
    store["jepa_384"] += float(jepa_384.item()) * n
    store["jepa_ell"] += float(jepa_ell.item()) * n
    store["jepa_L"] += float(jepa_l.item()) * n


def finalize_mse(store):
    n = max(store["n"], 1)
    jepa_384 = store["jepa_384"] / n
    jepa_ell = store["jepa_ell"] / n
    jepa_l = store["jepa_L"] / n
    return {
        "jepa_384": jepa_384,
        "jepa_ell": jepa_ell,
        "jepa_L": jepa_l,
        "half_mean_identity_abs": abs(jepa_384 - 0.5 * (jepa_ell + jepa_l)),
        "n": store["n"],
    }


def pass3_rollout(model, batch, gold, delta):
    z0 = gold[:, 0]
    preds, _dones = model.training_rollouts(
        batch["x_ids"],
        batch["x_mask"],
        gold,
        z0,
        delta,
        batch["trace_length"],
    )
    return preds[0], preds[-1]


def run_a(model, cfg, records, device, meta):
    import torch

    from probes.metrics import branch_metrics, example_feature_variance_sum, pack_valid_steps

    model.eval()
    packed = {
        "tf": {"ell_p": [], "ell_t": [], "L_p": [], "L_t": [], "f_p": [], "f_t": []},
        "p3": {"ell_p": [], "ell_t": [], "L_p": [], "L_t": [], "f_p": [], "f_t": []},
    }
    mse = {
        "tf": {"n": 0, "jepa_384": 0.0, "jepa_ell": 0.0, "jepa_L": 0.0},
        "p3": {"n": 0, "jepa_384": 0.0, "jepa_ell": 0.0, "jepa_L": 0.0},
    }
    # Targets are shared by teacher-forced and pass-3. Variance uses the same
    # example-mean reduction as jepa_loss_batch so NMSE stays paired.
    target_var = {
        "n": 0,
        "ell": None,
        "L": None,
        "fused": None,
    }
    with torch.no_grad():
        for recs in iter_batches(records, 32):
            batch = collate_to_device(recs, model, cfg, device)
            delta = model.resolve_delta(batch["x_ids"].shape[0], device, eval_delta0=True)
            gold = model.encode_steps(
                batch["s0_ids"],
                batch["s0_mask"],
                batch["step_ids"],
                batch["step_mask"],
                batch["trace_length"],
            )
            tf_pred, roll3 = pass3_rollout(model, batch, gold, delta)
            gold_steps = gold[:, 1:]
            trace = batch["trace_length"]
            accumulate_example_mse(mse["tf"], tf_pred, gold_steps, trace)
            accumulate_example_mse(mse["p3"], roll3, gold_steps, trace)
            ell_sum, n_var = example_feature_variance_sum(gold_steps[..., :192], trace)
            l_sum, _n_l = example_feature_variance_sum(gold_steps[..., 192:], trace)
            f_sum, _n_f = example_feature_variance_sum(gold_steps, trace)
            target_var["n"] += n_var
            target_var["ell"] = ell_sum.cpu() if target_var["ell"] is None else target_var["ell"] + ell_sum.cpu()
            target_var["L"] = l_sum.cpu() if target_var["L"] is None else target_var["L"] + l_sum.cpu()
            target_var["fused"] = f_sum.cpu() if target_var["fused"] is None else target_var["fused"] + f_sum.cpu()
            for key, pred in (("tf", tf_pred), ("p3", roll3)):
                packed[key]["ell_p"].append(pack_valid_steps(pred[..., :192], trace).cpu())
                packed[key]["ell_t"].append(
                    pack_valid_steps(gold_steps[..., :192], trace).cpu()
                )
                packed[key]["L_p"].append(pack_valid_steps(pred[..., 192:], trace).cpu())
                packed[key]["L_t"].append(
                    pack_valid_steps(gold_steps[..., 192:], trace).cpu()
                )
                packed[key]["f_p"].append(pack_valid_steps(pred, trace).cpu())
                packed[key]["f_t"].append(pack_valid_steps(gold_steps, trace).cpu())

    def source_block(key):
        cat = {name: torch.cat(parts, dim=0) for name, parts in packed[key].items()}
        mse_block = finalize_mse(mse[key])
        branches = {
            "ell": branch_metrics(cat["ell_p"], cat["ell_t"], 192),
            "L": branch_metrics(cat["L_p"], cat["L_t"], 192),
            "fused": branch_metrics(cat["f_p"], cat["f_t"], 384),
        }
        # Keep A MSE on the jepa_loss_batch convention as the headline scalars.
        branches["ell"]["mse"] = mse_block["jepa_ell"]
        branches["L"]["mse"] = mse_block["jepa_L"]
        branches["fused"]["mse"] = mse_block["jepa_384"]
        n_var = max(int(target_var["n"]), 1)
        for name, width in (("ell", 192), ("L", 192), ("fused", 384)):
            feat = (target_var[name] / n_var).tolist()
            branches[name]["target_feature_variance"] = [float(v) for v in feat]
            branches[name]["target_variance"] = float(sum(feat) / max(len(feat), 1))
            branches[name]["nmse"] = branches[name]["mse"] / (
                branches[name]["target_variance"] + EPS
            )
            if len(branches[name]["target_feature_variance"]) != width:
                raise RuntimeError(f"A {name} feature variance length mismatch")
        return {
            "branches": branches,
            "jepa_384": mse_block["jepa_384"],
            "jepa_ell": mse_block["jepa_ell"],
            "jepa_L": mse_block["jepa_L"],
            "half_mean_identity_abs": mse_block["half_mean_identity_abs"],
        }

    payload = header(**meta, split="val", n=len(records))
    payload.update(
        {
            "probe": "A",
            "include_s0": False,
            "delta": 0,
            "primary": source_block("tf"),
            "pass3": source_block("p3"),
            "pass3_label": "training-diagnostic source jepa_src=roll_final",
            "jepa_384": None,
            "jepa_ell": None,
            "jepa_L": None,
            "rank_source": "covariance_eigenvalues",
            "evaluate_effective_rank_used": False,
        }
    )
    payload["jepa_384"] = payload["primary"]["jepa_384"]
    payload["jepa_ell"] = payload["primary"]["jepa_ell"]
    payload["jepa_L"] = payload["primary"]["jepa_L"]
    payload["primary"]["label"] = "teacher_forced_gold_context_delta0"
    payload["pass3"]["label"] = "pass3_rollout_preds"
    finite_or_raise(payload)
    return payload


def run_b(model, cfg, records, device, meta):
    import torch

    from probes.encode import encode_steps_taps
    from probes.metrics import (
        canonical_correlations,
        geometry_block,
        linear_cka,
        pack_with_s0,
    )

    model.eval()
    ell_rows = []
    last_rows = []
    fused_rows = []
    row_index = []
    with torch.no_grad():
        for recs in iter_batches(records, 32):
            batch = collate_to_device(recs, model, cfg, device)
            taps = encode_steps_taps(model, batch)
            trace = batch["trace_length"]
            ell = pack_with_s0(taps["squeeze_ell"], trace).cpu()
            last = pack_with_s0(taps["squeeze_L"], trace).cpu()
            fused = pack_with_s0(taps["fused"], trace).cpu()
            ell_rows.append(ell)
            last_rows.append(last)
            fused_rows.append(fused)
            for rec, t_len in zip(recs, trace.tolist()):
                t_len = int(t_len)
                for gold_index in range(t_len + 1):
                    for slot in range(int(model.K)):
                        row_index.append(
                            {
                                "example_id": rec["id"],
                                "gold_index": gold_index,
                                "slot": slot,
                            }
                        )
    x_ell = torch.cat(ell_rows, dim=0)
    x_l = torch.cat(last_rows, dim=0)
    x_f = torch.cat(fused_rows, dim=0)
    if tuple(x_ell.shape[1:]) != (192,) or tuple(x_l.shape[1:]) != (192,):
        raise RuntimeError(f"B halves not 192-d: {tuple(x_ell.shape)} {tuple(x_l.shape)}")
    if tuple(x_f.shape[1:]) != (384,):
        raise RuntimeError(f"B fused not 384-d: {tuple(x_f.shape)}")
    if x_ell.shape[0] != len(row_index):
        raise RuntimeError("B row index length mismatch")
    cca = canonical_correlations(x_ell, x_l)
    payload = header(**meta, split="val", n=len(records))
    payload.update(
        {
            "probe": "B",
            "include_s0": True,
            "M": int(x_ell.shape[0]),
            "rows": row_index,
            "X_ell": geometry_block(x_ell),
            "X_L": geometry_block(x_l),
            "fused": geometry_block(x_f),
            "linear_cka_ell_L": float(linear_cka(x_ell, x_l).item()),
            "canonical_corr_ell_L": tensor_list(cca),
            "canonical_corr_ell_L_mean": float(cca.mean().item()),
            "centered_for_rank_cka_cca": True,
            "svd_uncentered": True,
            "evaluate_effective_rank_used": False,
            "note": "evaluate.effective_rank was not used",
        }
    )
    finite_or_raise({k: v for k, v in payload.items() if k != "rows"})
    return payload


def _precompute_val_taps(model, cfg, records, device):
    import torch

    from probes.encode import encode_steps_taps

    store = {}
    model.eval()
    with torch.no_grad():
        for recs in iter_batches(records, 32):
            batch = collate_to_device(recs, model, cfg, device)
            taps = encode_steps_taps(model, batch)
            dup = None
            from probes.encode import encode_steps_duplicate_final

            dup = encode_steps_duplicate_final(model, batch)
            for i, rec in enumerate(recs):
                t_len = int(batch["trace_length"][i].item())
                store[rec["id"]] = {
                    "trace_length": t_len,
                    "z_ell": taps["z_ell"][i, : t_len + 1].detach().cpu(),
                    "z_last": taps["z_last"][i, : t_len + 1].detach().cpu(),
                    "fused": taps["fused"][i, : t_len + 1].detach().cpu(),
                    "dup": dup[i, : t_len + 1].detach().cpu(),
                }
    if model.heads.md_mode != "concat":
        raise RuntimeError("md_mode not concat after duplicate-final precompute")
    return store


def _assemble_gold(model, recs, store, device, condition, mapping):
    import torch

    max_t = max(int(store[rec["id"]]["trace_length"]) for rec in recs)
    k = int(model.K)
    gold = torch.zeros(len(recs), max_t + 1, k, 384, device=device)
    targets = torch.zeros(len(recs), max_t, k, 384, device=device)
    trace = torch.zeros(len(recs), device=device, dtype=torch.long)
    for i, rec in enumerate(recs):
        item = store[rec["id"]]
        t_len = item["trace_length"]
        trace[i] = t_len
        orig = item["fused"].to(device)
        targets[i, :t_len] = orig[1:]
        if condition == "full":
            gold[i, : t_len + 1] = orig
        elif condition == "duplicate_final":
            dup = item["dup"].to(device)
            if not torch.allclose(dup[..., :192], dup[..., 192:]):
                raise RuntimeError("duplicate-final left half != right half")
            gold[i, : t_len + 1] = dup
        elif condition == "shuffled_ell":
            donor = store[mapping[rec["id"]]]
            if donor["trace_length"] != t_len:
                raise RuntimeError("shuffled donor trace_length mismatch")
            fused = model.heads.md_fuse(
                donor["z_ell"].to(device), item["z_last"].to(device)
            )
            gold[i, : t_len + 1] = fused
        else:
            raise ValueError(condition)
    return gold, targets, trace


def _score_c_condition(model, cfg, records, device, store, condition, mapping):
    import torch

    mse = {"n": 0, "jepa_384": 0.0, "jepa_ell": 0.0, "jepa_L": 0.0}
    model.eval()
    with torch.no_grad():
        for recs in iter_batches(records, 32):
            batch = collate_to_device(recs, model, cfg, device)
            gold, targets, trace = _assemble_gold(
                model, recs, store, device, condition, mapping
            )
            delta = model.resolve_delta(batch["x_ids"].shape[0], device, eval_delta0=True)
            tf_pred, _done = model.teacher_forced(
                batch["x_ids"], batch["x_mask"], gold, delta, trace
            )
            accumulate_example_mse(mse, tf_pred, targets, trace)
    return finalize_mse(mse)


def _c_em(model, cfg, records, device, store, condition, mapping):
    import torch

    from probes.encode import duplicate_final_mode, patched_s0_encoder
    from training.metrics import numeric_match

    model.eval()
    n_correct = 0
    with torch.no_grad():
        for rec in records:
            batch = collate_to_device([rec], model, cfg, device)
            item = store[rec["id"]]
            if condition == "full":
                out = model.infer_answer(
                    batch["x_ids"], batch["x_mask"], batch["s0_ids"], batch["s0_mask"]
                )
            elif condition == "duplicate_final":
                with duplicate_final_mode(model):
                    out = model.infer_answer(
                        batch["x_ids"],
                        batch["x_mask"],
                        batch["s0_ids"],
                        batch["s0_mask"],
                    )
            elif condition == "shuffled_ell":
                donor = store[mapping[rec["id"]]]
                z0 = model.heads.md_fuse(
                    donor["z_ell"][:1].to(device), item["z_last"][:1].to(device)
                )
                with patched_s0_encoder(model, z0):
                    out = model.infer_answer(
                        batch["x_ids"],
                        batch["x_mask"],
                        batch["s0_ids"],
                        batch["s0_mask"],
                    )
            else:
                raise ValueError(condition)
            n_correct += int(numeric_match(out["texts"][0], rec["y"]))
    if model.heads.md_mode != "concat":
        raise RuntimeError("md_mode not restored after C EM")
    n = len(records)
    return {
        "answer_em": n_correct / n if n else 0.0,
        "n": n,
        "n_correct": n_correct,
        "label": "inference_time_sensitivity",
    }


def run_c(model, cfg, records, device, meta, out_dir, seed):
    from probes.metrics import length_bucketed_derangement

    ids = [rec["id"] for rec in records]
    lengths = [int(rec["trace_length"]) for rec in records]
    der = length_bucketed_derangement(ids, lengths, seed=seed)
    if der["n_skipped"] != 0:
        raise RuntimeError(f"C derangement skipped {der['n_skipped']} val rows")
    if not der["no_fixed_points"]:
        raise RuntimeError("C derangement has a fixed point")
    der_payload = header(**meta, split="val", n=len(records))
    der_payload.update(der)
    write_json(Path(out_dir) / "derangement.json", der_payload)

    store = _precompute_val_taps(model, cfg, records, device)
    mapping = der["mapping"]
    conditions = {}
    full_scores = None
    for name in ("full", "duplicate_final", "shuffled_ell"):
        scores = _score_c_condition(model, cfg, records, device, store, name, mapping)
        em = _c_em(model, cfg, records, device, store, name, mapping)
        block = {
            "jepa_384": scores["jepa_384"],
            "jepa_ell": scores["jepa_ell"],
            "jepa_L": scores["jepa_L"],
            "half_mean_identity_abs": scores["half_mean_identity_abs"],
            "answer_em": em["answer_em"],
            "n": em["n"],
            "label": "inference_time_sensitivity",
            "decoder_readout_width": 384,
            "downstream_slots": True,
            "targets": "original_concat",
            "delta": 0,
            "teacher_forced": True,
        }
        if name == "full":
            full_scores = scores
            block["delta_jepa_384"] = 0.0
            block["delta_jepa_ell"] = 0.0
            block["delta_jepa_L"] = 0.0
        else:
            block["delta_jepa_384"] = scores["jepa_384"] - full_scores["jepa_384"]
            block["delta_jepa_ell"] = scores["jepa_ell"] - full_scores["jepa_ell"]
            block["delta_jepa_L"] = scores["jepa_L"] - full_scores["jepa_L"]
        conditions[name] = block
    payload = header(**meta, split="val", n=len(records))
    payload.update(
        {
            "probe": "C",
            "conditions": conditions,
            "targets_kept": "original_concat_[E_ell;E_L]",
            "duplicate_final_left_equals_right": True,
            "derangement_seed": int(seed),
            "n_skipped": der["n_skipped"],
        }
    )
    finite_or_raise(payload)
    return payload


def _named_trainable(model):
    return [(name, param) for name, param in model.named_parameters() if param.requires_grad]


def _group_params(model):
    groups = {
        "all_trainable": [],
        "backbone_lora": [],
        "pool_queries": [],
        "md_fuse_squeeze": [],
        "predictor_heads": [],
    }
    for name, param in _named_trainable(model):
        groups["all_trainable"].append(param)
        if "lora_A" in name or "lora_B" in name:
            groups["backbone_lora"].append(param)
        if name == "heads.pool_queries":
            groups["pool_queries"].append(param)
        if name.startswith("heads.md_fuse.squeeze"):
            groups["md_fuse_squeeze"].append(param)
        if name in (
            "heads.W_in.weight",
            "heads.W_out.weight",
            "heads.draft_vectors",
            "heads.halt.weight",
            "heads.halt.bias",
        ) or name.startswith("heads.W_in.") or name.startswith("heads.W_out.") or name.startswith(
            "heads.halt."
        ):
            groups["predictor_heads"].append(param)
    return groups


def _flat_grad(params):
    import torch

    chunks = []
    for param in params:
        if param.grad is None:
            chunks.append(torch.zeros(param.numel(), device=param.device))
        else:
            chunks.append(param.grad.detach().reshape(-1).float())
    if not chunks:
        return torch.zeros(1)
    return torch.cat(chunks)


def _grad_cosine_norm(g_ell, g_l):
    import torch

    n_ell = float(g_ell.norm().item())
    n_l = float(g_l.norm().item())
    if n_ell == 0.0 or n_l == 0.0:
        cosine = 0.0
    else:
        cosine = float(torch.nn.functional.cosine_similarity(g_ell, g_l, dim=0).item())
    return {"cosine": cosine, "g_ell_norm": n_ell, "g_L_norm": n_l}


def _snapshot_rng():
    import random

    import torch

    payload = {"python": random.getstate(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        payload["cuda"] = torch.cuda.get_rng_state_all()
    return payload


def _restore_rng(payload):
    import random

    import torch

    random.setstate(payload["python"])
    rng = payload["torch"]
    if not torch.is_tensor(rng):
        rng = torch.as_tensor(rng, dtype=torch.uint8)
    torch.set_rng_state(rng.cpu())
    if torch.cuda.is_available() and payload.get("cuda") is not None:
        torch.cuda.set_rng_state_all(payload["cuda"])


def _d_half_backward(model, batch, half):
    from training.losses import jepa_loss_batch

    delta = model.sample_delta(batch["x_ids"].shape[0], batch["x_ids"].device)
    gold = model.encode_steps(
        batch["s0_ids"],
        batch["s0_mask"],
        batch["step_ids"],
        batch["step_mask"],
        batch["trace_length"],
    )
    gold_steps = gold[:, 1:]
    _tf, roll3 = pass3_rollout(model, batch, gold, delta)
    width = roll3.shape[-1] // 2
    if half == "ell":
        loss = jepa_loss_batch(
            roll3[..., :width], gold_steps[..., :width], batch["trace_length"]
        )
    else:
        loss = jepa_loss_batch(
            roll3[..., width:], gold_steps[..., width:], batch["trace_length"]
        )
    model.zero_grad(set_to_none=True)
    loss.backward()
    return float(loss.detach().item())


def run_d(model, cfg, train_records, device, meta, n_microbatches, seed, weights_only=False, step=3000):
    import torch

    from training.epoch_train import plan_microbatches

    rng_ok = rng_restore_fixture_check()["ok"]
    dropout_policy = (
        "model.train LoRA dropout 0.1; RNG restored between ell and L backwards; encoder dropout off"
        if rng_ok
        else "dropout_off fallback after RNG restore fixture failed"
    )
    if not rng_ok:
        cfg = dict(cfg)
        cfg["lora"] = dict(cfg["lora"])
        cfg["lora"]["dropout"] = 0.0
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0

    model.train()
    micros = plan_microbatches(train_records, 32, seed, 1, length_bucket=False)
    chosen = micros[: int(n_microbatches)]
    if len(chosen) != int(n_microbatches):
        raise RuntimeError("not enough train microbatches for D")
    groups = _group_params(model)
    per_batch = []
    sums = {
        name: {"cosine": 0.0, "g_ell_norm": 0.0, "g_L_norm": 0.0} for name in groups
    }
    for recs in chosen:
        batch = collate_to_device(recs, model, cfg, device)
        snap = _snapshot_rng()
        loss_ell = _d_half_backward(model, batch, "ell")
        grads_ell = {name: _flat_grad(params).cpu() for name, params in groups.items()}
        model.zero_grad(set_to_none=True)
        _restore_rng(snap)
        loss_l = _d_half_backward(model, batch, "L")
        grads_l = {name: _flat_grad(params).cpu() for name, params in groups.items()}
        model.zero_grad(set_to_none=True)
        row = {"jepa_ell": loss_ell, "jepa_L": loss_l, "groups": {}}
        for name in groups:
            stats = _grad_cosine_norm(grads_ell[name], grads_l[name])
            row["groups"][name] = stats
            for key in sums[name]:
                sums[name][key] += stats[key]
        per_batch.append(row)
    n = float(len(per_batch))
    mean_groups = {
        name: {key: sums[name][key] / n for key in sums[name]} for name in sums
    }
    payload = header(**meta, split="train", n=int(n_microbatches) * 32)
    payload.update(
        {
            "probe": "D",
            "n_microbatches": int(n_microbatches),
            "microbatch": 32,
            "dropout_policy": dropout_policy,
            "jepa_src": "roll_final",
            "groups": mean_groups,
            "per_microbatch": per_batch,
            "predictor_heads_names": [
                "heads.W_in",
                "heads.W_out",
                "heads.draft_vectors",
                "heads.halt",
            ],
            "optimizer_step": False,
            "label": "diagnostic_branch_gradients",
            "step": int(step),
            "weights_only": bool(weights_only),
            "delta": "sample_delta",
        }
    )
    finite_or_raise({k: v for k, v in payload.items() if k != "per_microbatch"})
    return payload


class LightTimers:
    """Host timers with CUDA sync at region boundaries. No CUDA events."""

    def __init__(self, enabled):
        self.enabled = bool(enabled)
        self.seconds = {
            "step_encoder": 0.0,
            "pool": 0.0,
            "squeeze": 0.0,
            "predictor": 0.0,
            "sigreg": 0.0,
        }
        self._saved = []

    def _sync(self):
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def wrap(self, obj, name, bucket):
        import time as time_mod

        orig = getattr(obj, name)
        timers = self

        def wrapped(*args, **kwargs):
            if not timers.enabled:
                return orig(*args, **kwargs)
            timers._sync()
            t0 = time_mod.perf_counter()
            try:
                return orig(*args, **kwargs)
            finally:
                timers._sync()
                timers.seconds[bucket] += time_mod.perf_counter() - t0

        self._saved.append((obj, name, orig))
        setattr(obj, name, wrapped)

    def wrap_fn(self, module, name, bucket):
        import time as time_mod

        orig = getattr(module, name)
        timers = self

        def wrapped(*args, **kwargs):
            if not timers.enabled:
                return orig(*args, **kwargs)
            timers._sync()
            t0 = time_mod.perf_counter()
            try:
                return orig(*args, **kwargs)
            finally:
                timers._sync()
                timers.seconds[bucket] += time_mod.perf_counter() - t0

        self._saved.append((module, name, orig))
        setattr(module, name, wrapped)

    def install(self, model):
        self.wrap(model, "encode_steps", "step_encoder")
        self.wrap(model.encoder, "_pool", "pool")
        if model.heads.md_fuse is not None:
            # squeeze is nn.Linear; wrap Linear.forward, do not replace the module.
            self.wrap(model.heads.md_fuse.squeeze, "forward", "squeeze")
        self.wrap(model.predictor, "forward_step", "predictor")
        import model.stepjepa as stepjepa_mod

        self.wrap_fn(stepjepa_mod, "sigreg_loss", "sigreg")

    def restore(self):
        for obj, name, orig in reversed(self._saved):
            setattr(obj, name, orig)
        self._saved = []

    def snapshot(self):
        return dict(self.seconds)

    def reset(self):
        for key in self.seconds:
            self.seconds[key] = 0.0


def _median(values):
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(ordered[mid])
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def _id_list_hash(groups):
    blob = json.dumps(groups, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def build_e_microbatches(train_records, seed, n_updates):
    from training.epoch_train import plan_microbatches

    micros = plan_microbatches(train_records, 32, seed, 1, length_bucket=False)
    need = int(n_updates) * 4
    if len(micros) < need:
        raise RuntimeError("not enough epoch-1 microbatches for E")
    groups = []
    for update in range(int(n_updates)):
        chunk = micros[update * 4 : (update + 1) * 4]
        groups.append([[rec["id"] for rec in micro] for micro in chunk])
    return micros[:need], groups


def run_e_job(
    model,
    optimizer,
    cfg,
    microbatches,
    id_groups,
    device,
    meta,
    e_warmup,
    e_timed,
    squeeze_present,
):
    import torch

    from training.gpu_smoke import gpu_query, microbatch_loss
    from training.trainer import cosine_lr

    model.train()
    accum = 4
    clip_limit = float(cfg["optimizer"]["grad_clip"])
    warmup_lr = int(cfg["schedule"]["warmup_steps"])
    n_updates = int(e_warmup) + int(e_timed)
    torch.cuda.reset_peak_memory_stats()
    timers = LightTimers(enabled=False)
    timers.install(model)
    updates = []
    try:
        for update_i in range(n_updates):
            timed = update_i >= int(e_warmup)
            timers.enabled = timed
            timers.reset()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            optimizer.zero_grad()
            for accum_i in range(accum):
                recs = microbatches[update_i * accum + accum_i]
                loss, _row = microbatch_loss(
                    model,
                    recs,
                    cfg,
                    "A",
                    device,
                    PILOT_STEP,
                    LIVE_TOTAL_STEPS,
                )
                if not torch.isfinite(loss):
                    raise RuntimeError(f"non-finite E loss at update {update_i}")
                (loss / accum).backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                clip_limit,
            )
            lr_scale = cosine_lr(PILOT_STEP, warmup_lr, LIVE_TOTAL_STEPS)
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * lr_scale
            optimizer.step()
            torch.cuda.synchronize()
            seconds = time.perf_counter() - t0
            regions = timers.snapshot()
            if not squeeze_present:
                regions["squeeze"] = "unavailable"
            updates.append(
                {
                    "update_index": update_i,
                    "timed": timed,
                    "step_seconds": seconds,
                    "regions": regions,
                    "microbatch_ids": id_groups[update_i],
                }
            )
    finally:
        timers.restore()
        timers.enabled = False

    timed_rows = [row for row in updates if row["timed"]]
    step_vals = [row["step_seconds"] for row in timed_rows]
    region_mean = {}
    region_median = {}
    for key in ("step_encoder", "pool", "squeeze", "predictor", "sigreg"):
        vals = []
        unavailable = False
        for row in timed_rows:
            value = row["regions"][key]
            if value == "unavailable":
                unavailable = True
                break
            vals.append(float(value))
        if unavailable:
            region_mean[key] = "unavailable"
            region_median[key] = "unavailable"
        else:
            region_mean[key] = sum(vals) / len(vals)
            region_median[key] = _median(vals)
    payload = header(**meta, split="train", n=n_updates * 128)
    payload.update(
        {
            "probe": "E",
            "gpu_name": torch.cuda.get_device_name(0),
            "recipe": {
                "arm": "A",
                "seed": meta["seed"],
                "K": 4,
                "microbatch": 32,
                "grad_accumulation": 4,
                "precision": "float32",
                "activation_checkpoint": True,
                "step_index": PILOT_STEP,
                "total_steps": LIVE_TOTAL_STEPS,
            },
            "e_warmup": int(e_warmup),
            "e_timed": int(e_timed),
            "updates": updates,
            "mean_step_seconds": sum(step_vals) / len(step_vals),
            "median_step_seconds": _median(step_vals),
            "mean_region_seconds": region_mean,
            "median_region_seconds": region_median,
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
            "nvidia_smi": gpu_query(),
            "nested_cuda_events": False,
            "torch_profiler_in_timed_loop": False,
            "microbatch_id_list_hash": _id_list_hash(id_groups),
            "wrote_3k_checkpoint": False,
            "squeeze_present": bool(squeeze_present),
            "vanilla_pool_note": (
                None
                if squeeze_present
                else "vanilla step_encoder includes one last-layer pool and no squeeze"
            ),
        }
    )
    finite_or_raise(
        {
            "mean_step_seconds": payload["mean_step_seconds"],
            "median_step_seconds": payload["median_step_seconds"],
        }
    )
    return payload


def compare_e(concat_payload, vanilla_payload):
    def delta(a, b):
        if a == "unavailable" or b == "unavailable":
            return "unavailable"
        return float(a) - float(b)

    regions = {}
    for key in concat_payload["mean_region_seconds"]:
        regions[key] = delta(
            concat_payload["mean_region_seconds"][key],
            vanilla_payload["mean_region_seconds"][key],
        )
    payload = {
        "pilot_diagnostic": True,
        "diagnostic": True,
        "probe": "E_compare",
        "same_microbatch_ids": concat_payload["microbatch_id_list_hash"]
        == vanilla_payload["microbatch_id_list_hash"],
        "microbatch_id_list_hash": concat_payload["microbatch_id_list_hash"],
        "concat_minus_vanilla_mean_step_seconds": concat_payload["mean_step_seconds"]
        - vanilla_payload["mean_step_seconds"],
        "concat_minus_vanilla_mean_region_seconds": regions,
        "concat_mean_step_seconds": concat_payload["mean_step_seconds"],
        "vanilla_mean_step_seconds": vanilla_payload["mean_step_seconds"],
        "unused_cross_host_3k_times": {
            "concat_s": 16.212,
            "vanilla_s": 16.879,
            "note": "3K South Africa / Japan times are uncontrolled history and unused as E",
        },
        "nested_cuda_events": False,
        "torch_profiler_in_timed_loop": False,
    }
    return payload


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(ROOT),
            text=True,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def code_hashes():
    files = [
        "probes/__init__.py",
        "probes/metrics.py",
        "probes/encode.py",
        "probes/k4_3k.py",
        "scripts/probe_k4_3k.sh",
        "configs/default.yaml",
        DEFAULT_CONCAT_CFG,
        DEFAULT_VANILLA_CFG,
        DEFAULT_GATE_CFG,
    ]
    out = {}
    for rel in files:
        path = ROOT / rel
        if path.is_file():
            out[rel] = sha256_file(path)
    return out


def environment_payload():
    import torch

    payload = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "utc": utc_now(),
    }
    if torch.cuda.is_available():
        payload["gpu_name"] = torch.cuda.get_device_name(0)
    return payload


def run_gpu(args):
    from load_config import load_config, md_mode

    device = require_cuda()
    out_dir = resolve_path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "concat").mkdir(parents=True, exist_ok=True)
    (out_dir / "e").mkdir(parents=True, exist_ok=True)
    start = utc_now()
    default_config_guard()

    concat_cfg = load_config(resolve_path(args.concat_config))
    vanilla_cfg = load_config(resolve_path(args.vanilla_config))
    gate_cfg = load_config(resolve_path(args.gate_config))
    if int(concat_cfg["stepjepa"]["K"]) != 4 or md_mode(concat_cfg) != "concat":
        raise SystemExit("concat A-D require K=4 concat config")
    if int(vanilla_cfg["stepjepa"]["K"]) != 4 or md_mode(vanilla_cfg) != "off":
        raise SystemExit("E vanilla requires K=4 md.mode off config")

    concat_sha = sha256_file(resolve_path(args.concat_ckpt))
    vanilla_sha = sha256_file(resolve_path(args.vanilla_ckpt))
    if concat_sha != CONCAT_SHA:
        print("note: concat checkpoint SHA differs from the published pilot snapshot", flush=True)
    if vanilla_sha != VANILLA_SHA:
        print("note: vanilla checkpoint SHA differs from the published pilot snapshot", flush=True)

    write_json(out_dir / "environment.json", environment_payload())
    phase = args.phase
    val_records = None
    train_records = None
    summary = {
        "pilot_diagnostic": True,
        "diagnostic": True,
        "phase": phase,
        "seed": int(args.seed),
        "started_utc": start,
    }

    concat_meta = dict(
        seed=args.seed,
        checkpoint=str(resolve_path(args.concat_ckpt)),
        checkpoint_sha256=concat_sha,
        config=str(resolve_path(args.concat_config)),
        md_mode="concat",
        md_layers=list(concat_cfg["md"]["layers"]),
    )

    if phase in ("abcd", "all"):
        val_records = load_pretok_val()
        train_records = load_pretok_train()
        model, _opt, payload = build_loaded_model(
            concat_cfg, args.concat_ckpt, device, load_optimizer=False
        )
        if model.heads.md_fuse is None or model.heads.md_mode != "concat":
            raise SystemExit("concat A-D refused: md.mode is not concat or fuse missing")
        if tuple(model.heads.md_fuse.squeeze.weight.shape) != (192, 384):
            raise SystemExit("concat fuse squeeze is not [192, 384]")
        if int(payload.get("K", -1)) != 4:
            raise SystemExit("concat checkpoint K != 4")
        a_payload = run_a(model, concat_cfg, val_records, device, concat_meta)
        write_json(out_dir / "concat" / "A.json", a_payload)
        b_payload = run_b(model, concat_cfg, val_records, device, concat_meta)
        write_json(out_dir / "concat" / "B.json", b_payload)
        c_payload = run_c(
            model, concat_cfg, val_records, device, concat_meta, out_dir, args.seed
        )
        write_json(out_dir / "concat" / "C.json", c_payload)
        d_payload = run_d(
            model,
            concat_cfg,
            train_records,
            device,
            concat_meta,
            args.d_microbatches,
            args.seed,
            weights_only=False,
            step=int(payload.get("step", PILOT_STEP)),
        )
        write_json(out_dir / "concat" / "D.json", d_payload)
        unload(model)

        gate_path = resolve_path(args.gate_ckpt)
        if gate_path.is_file():
            gate_sha = sha256_file(gate_path)
            if gate_sha != GATE_SHA:
                print("note: gate checkpoint SHA differs from the published gate snapshot", flush=True)
            gate_model, _gopt, gate_payload = build_loaded_model(
                gate_cfg, gate_path, device, load_optimizer=False, weights_only=True
            )
            gate_meta = dict(
                seed=args.seed,
                checkpoint=str(gate_path),
                checkpoint_sha256=gate_sha,
                config=str(resolve_path(args.gate_config)),
                md_mode="concat",
                md_layers=list(gate_cfg["md"]["layers"]),
            )
            d_gate = run_d(
                gate_model,
                gate_cfg,
                train_records,
                device,
                gate_meta,
                args.d_microbatches,
                args.seed,
                weights_only=True,
                step=int(gate_payload.get("step", 50)),
            )
            d_gate["step"] = 50
            d_gate["weights_only"] = True
            write_json(out_dir / "concat" / "D_gate.json", d_gate)
            unload(gate_model)
        else:
            summary["gate_d"] = "skipped_missing_checkpoint"
        summary["abcd"] = "ok"

    if phase in ("e", "all"):
        if train_records is None:
            train_records = load_pretok_train()
        n_updates = int(args.e_warmup) + int(args.e_timed)
        microbatches, id_groups = build_e_microbatches(
            train_records, args.seed, n_updates
        )
        id_hash = _id_list_hash(id_groups)
        write_json(
            out_dir / "microbatch_ids.json",
            {
                "pilot_diagnostic": True,
                "diagnostic": True,
                "seed": int(args.seed),
                "epoch": 1,
                "n_updates": n_updates,
                "microbatch": 32,
                "accum": 4,
                "updates": id_groups,
                "sha256": id_hash,
            },
        )

        concat_model, concat_opt, _payload = build_loaded_model(
            concat_cfg, args.concat_ckpt, device, load_optimizer=True
        )
        if concat_model.heads.md_fuse is None:
            raise SystemExit("E concat requires md_fuse")
        e_concat = run_e_job(
            concat_model,
            concat_opt,
            concat_cfg,
            microbatches,
            id_groups,
            device,
            concat_meta,
            args.e_warmup,
            args.e_timed,
            squeeze_present=True,
        )
        write_json(out_dir / "e" / "concat.json", e_concat)
        unload(concat_model, concat_opt)

        vanilla_sha = sha256_file(resolve_path(args.vanilla_ckpt))
        vanilla_model, vanilla_opt, _vpayload = build_loaded_model(
            vanilla_cfg, args.vanilla_ckpt, device, load_optimizer=True
        )
        if vanilla_model.heads.md_fuse is not None:
            raise SystemExit("E vanilla refused: fuse is present")
        vanilla_meta = dict(
            seed=args.seed,
            checkpoint=str(resolve_path(args.vanilla_ckpt)),
            checkpoint_sha256=vanilla_sha,
            config=str(resolve_path(args.vanilla_config)),
            md_mode="off",
            md_layers=list(vanilla_cfg["md"]["layers"]),
        )
        e_vanilla = run_e_job(
            vanilla_model,
            vanilla_opt,
            vanilla_cfg,
            microbatches,
            id_groups,
            device,
            vanilla_meta,
            args.e_warmup,
            args.e_timed,
            squeeze_present=False,
        )
        write_json(out_dir / "e" / "vanilla.json", e_vanilla)
        write_json(out_dir / "e" / "compare.json", compare_e(e_concat, e_vanilla))
        unload(vanilla_model, vanilla_opt)
        summary["e"] = "ok"

    end = utc_now()
    manifest = {
        "pilot_diagnostic": True,
        "diagnostic": True,
        "git_commit": git_commit(),
        "code_hashes": code_hashes(),
        "checkpoint_hashes": {
            "concat": concat_sha,
            "vanilla": vanilla_sha,
            "gate": sha256_file(resolve_path(args.gate_ckpt))
            if resolve_path(args.gate_ckpt).is_file()
            else None,
        },
        "pretok_hashes": {
            "train": sha256_file(ROOT / "data" / "cache" / "train.jsonl"),
            "validation": sha256_file(ROOT / "data" / "cache" / "validation.jsonl"),
            "sidecar": sha256_file(ROOT / "data" / "cache" / "sidecar.json")
            if (ROOT / "data" / "cache" / "sidecar.json").is_file()
            else None,
        },
        "cli": vars(args),
        "start_utc": start,
        "end_utc": end,
    }
    write_json(out_dir / "manifest.json", manifest)
    summary["ended_utc"] = end
    summary["default_config"] = default_config_guard()
    write_json(out_dir / "summary.json", summary)
    print("ok phase", phase, out_dir, flush=True)
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="E-003 K=4 3K frozen-checkpoint probes")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--phase", choices=("check", "abcd", "e", "all"), default=None)
    parser.add_argument("--concat-config", default=DEFAULT_CONCAT_CFG)
    parser.add_argument("--vanilla-config", default=DEFAULT_VANILLA_CFG)
    parser.add_argument("--gate-config", default=DEFAULT_GATE_CFG)
    parser.add_argument("--concat-ckpt", default=DEFAULT_CONCAT_CKPT)
    parser.add_argument("--vanilla-ckpt", default=DEFAULT_VANILLA_CKPT)
    parser.add_argument("--gate-ckpt", default=DEFAULT_GATE_CKPT)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--d-microbatches", type=int, default=8)
    parser.add_argument("--e-warmup", type=int, default=2)
    parser.add_argument("--e-timed", type=int, default=8)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    phase = "check" if args.check else args.phase
    if phase is None:
        raise SystemExit("pass --check or --phase check|abcd|e|all")
    if phase == "check":
        run_check(args.out)
        return 0
    run_gpu(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
