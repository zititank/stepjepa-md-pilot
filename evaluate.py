"""
Purpose: Score GSM8k-Aug examples and write Tier 0 / Tier 1 metric files.
Inputs: A model, records, and config.
Outputs: Eval JSON, JSONL, and summary files under runs/.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

UNAVAILABLE = "unavailable"


class RoleProbe:
    """Count transformer positions by the role that issued each forward."""

    ROLES = ("encoder", "predictor", "decoder", "readout", "backbone")

    def __init__(self, model, arm):
        self.model = model
        self.arm = arm
        self.role = "backbone"
        self.positions = {name: 0 for name in self.ROLES}
        self.forward_calls = 0
        self._saved = []

    def _set(self, obj, name, fn):
        self._saved.append((obj, name, getattr(obj, name)))
        setattr(obj, name, fn)

    def start(self):
        probe = self
        orig_hidden = self.model.backbone.forward_hidden

        def hidden(inputs_embeds, *args, **kwargs):
            probe.forward_calls += 1
            npos = int(inputs_embeds.shape[0]) * int(inputs_embeds.shape[1])
            role = probe.role if probe.role in probe.positions else "backbone"
            probe.positions[role] += npos
            return orig_hidden(inputs_embeds, *args, **kwargs)

        self._set(self.model.backbone, "forward_hidden", hidden)
        if self.arm in ("A", "B"):
            wraps = (
                ("encoder", self.model.encoder, "forward"),
                ("predictor", self.model.predictor, "forward_step"),
                ("decoder", self.model.decoder, "forward"),
                ("readout", self.model.readout, "forward"),
            )
            for role, obj, name in wraps:
                orig = getattr(obj, name)

                def wrapped(*args, _orig=orig, _role=role, **kwargs):
                    prev = probe.role
                    probe.role = _role
                    try:
                        return _orig(*args, **kwargs)
                    finally:
                        probe.role = prev

                self._set(obj, name, wrapped)
        return self

    def stop(self):
        for obj, name, orig in reversed(self._saved):
            setattr(obj, name, orig)
        self._saved = []

    def snapshot(self):
        if self.arm in ("A", "B"):
            return {
                "forward_calls": self.forward_calls,
                "positions_encoder": self.positions["encoder"],
                "positions_predictor": self.positions["predictor"],
                "positions_decoder": self.positions["decoder"],
                "positions_readout": self.positions["readout"],
                "positions_backbone": UNAVAILABLE,
            }
        return {
            "forward_calls": self.forward_calls,
            "positions_encoder": UNAVAILABLE,
            "positions_predictor": UNAVAILABLE,
            "positions_decoder": UNAVAILABLE,
            "positions_readout": UNAVAILABLE,
            "positions_backbone": self.positions["backbone"],
        }


def _collate_one(rec, model, cfg, device):
    from training.trainer import collate_stepjepa, to_device_batch

    raw = collate_stepjepa([rec], model, cfg)
    return to_device_batch(raw, device)


def gold_cot_tokens(model, rec):
    text = " ".join(list(rec.get("gold_steps") or []) + [rec["y"]])
    return len(model.backbone.tokenize(text))


def predict_one(model, rec, cfg, arm, device):
    import torch

    if arm in ("A", "B"):
        batch = _collate_one(rec, model, cfg, device)
        with torch.no_grad():
            out = model.infer_answer(
                batch["x_ids"], batch["x_mask"], batch["s0_ids"], batch["s0_mask"]
            )
        tokens = out["token_rows"][0]
        return {
            "pred_text": out["texts"][0],
            "stop_reason": out["stop_reason"],
            "halt_step": out["halt_step"],
            "latent_steps": out["latent_steps"],
            "output_tokens": len(tokens),
            "chain": out["chain"],
            "batch": batch,
        }
    max_new = (
        cfg["canvases"]["cot_token_cap"]
        if arm == "C"
        else cfg["canvases"]["L_a"] + 64
    )
    generated = model.greedy(rec, max_new)
    stop = "eos" if len(generated) < max_new else "max_new_tokens"
    text = model.backbone.decode(generated).strip()
    return {
        "pred_text": text,
        "stop_reason": stop,
        "halt_step": UNAVAILABLE,
        "latent_steps": UNAVAILABLE,
        "output_tokens": len(generated),
        "chain": None,
        "batch": None,
    }


def score_records(model, records, cfg, arm, device, split, collect_latents=False):
    from training.collect import example_metrics

    model.eval()
    rows = []
    chains = []
    for rec in records:
        probe = RoleProbe(model, arm).start()
        t0 = time.perf_counter()
        try:
            pred = predict_one(model, rec, cfg, arm, device)
        finally:
            probe.stop()
        compute = probe.snapshot()
        compute.update(
            {
                "stop_reason": pred["stop_reason"],
                "halt_step": pred["halt_step"],
                "latent_steps": pred["latent_steps"],
                "output_tokens": pred["output_tokens"],
                "input_tokens": len(model.backbone.tokenize(rec["x"])),
                "latency_s": time.perf_counter() - t0,
                "gold_cot_token_count": gold_cot_tokens(model, rec),
            }
        )
        rows.append(example_metrics(rec, pred["pred_text"], compute, split=split))
        if collect_latents and pred["chain"] is not None:
            chains.append(pred["chain"][0].detach().cpu())
    latent = latent_stats_from_chains(chains) if collect_latents else None
    if collect_latents and arm not in ("A", "B"):
        latent = {
            "status": UNAVAILABLE,
            "reason": "arms C and DirectAnswer have no latent chain",
        }
    return rows, latent


def _slot_vectors(chain):
    # chain [T, K, d]
    return chain.reshape(-1, chain.shape[-1]).float()


def effective_rank(matrix):
    import torch

    if matrix.numel() == 0 or matrix.shape[0] == 0:
        return UNAVAILABLE
    singular = torch.linalg.svdvals(matrix.float())
    total = float(singular.sum().item())
    if total <= 0:
        return 0.0
    probs = singular / singular.sum()
    entropy = 0.0
    for p in probs.tolist():
        if p > 0:
            entropy -= p * math.log(p)
    return math.exp(entropy)


def latent_stats_from_chains(chains):
    import torch

    if not chains:
        return {"status": UNAVAILABLE, "reason": "no latent chains collected"}
    norms = []
    slots = []
    pair_cos = []
    for chain in chains:
        vecs = _slot_vectors(chain)
        slots.append(vecs)
        norms.extend(float(v.norm().item()) for v in vecs)
        if chain.shape[1] >= 2:
            a = chain[:, 0].float()
            b = chain[:, 1].float()
            cos = torch.nn.functional.cosine_similarity(a, b, dim=-1)
            pair_cos.extend(float(x) for x in cos.tolist())
    stacked = torch.cat(slots, dim=0)
    return {
        "status": "ok",
        "n_examples": len(chains),
        "n_vectors": int(stacked.shape[0]),
        "mean_l2_norm": sum(norms) / len(norms),
        "effective_rank": effective_rank(stacked),
        "slot_cosine": (sum(pair_cos) / len(pair_cos)) if pair_cos else UNAVAILABLE,
    }


def write_eval_outputs(run_dir, rows, arm, seed, split, latent_stats):
    from training.collect import summarize_rows, write_json, write_jsonl

    run_dir = Path(run_dir)
    write_jsonl(run_dir / "eval_examples.jsonl", rows)
    summary = summarize_rows(
        rows, arm, seed, run_dir.parent, split, latent_stats=latent_stats
    )
    write_json(run_dir / "summary.json", summary)
    return summary


def _accuracy(rows):
    if not rows:
        return 0.0
    return sum(1 for row in rows if row.get("exact_match") is True) / len(rows)


def _readout_chain(model, rec, cfg, device, chain):
    import torch

    batch = _collate_one(rec, model, cfg, device)
    halt = int(chain.shape[0])
    delta = torch.zeros(1, device=device, dtype=torch.long)
    trace = torch.tensor([halt], device=device, dtype=torch.long)
    tokens = model.greedy_answer(
        batch["x_ids"], batch["x_mask"], chain.unsqueeze(0).to(device), delta, trace
    )
    return model.decode_texts(tokens)[0]


def _base_chains(model, records, cfg, device):
    import torch

    packed = []
    model.eval()
    with torch.no_grad():
        for rec in records:
            batch = _collate_one(rec, model, cfg, device)
            out = model.infer_answer(
                batch["x_ids"], batch["x_mask"], batch["s0_ids"], batch["s0_mask"]
            )
            packed.append(
                {
                    "rec": rec,
                    "batch": batch,
                    "chain": out["chain"][0].detach(),
                    "halt_step": out["halt_step"],
                    "pred_text": out["texts"][0],
                    "stop_reason": out["stop_reason"],
                }
            )
    return packed


def diagnostic_swap(model, packed, cfg, device, base_acc):
    from training.metrics import numeric_match

    if len(packed) < 2:
        return {"status": UNAVAILABLE, "reason": "need at least two panel examples"}
    slot_hits = 0
    pair_hits = 0
    pair_n = 0
    for item in packed:
        chain = item["chain"]
        swapped = chain[:, [1, 0], :] if chain.shape[1] >= 2 else chain
        text = _readout_chain(model, item["rec"], cfg, device, swapped)
        slot_hits += int(numeric_match(text, item["rec"]["y"]))
    for i in range(0, len(packed) - 1, 2):
        left, right = packed[i], packed[i + 1]
        t = min(left["chain"].shape[0], right["chain"].shape[0])
        text_l = _readout_chain(model, left["rec"], cfg, device, right["chain"][:t])
        text_r = _readout_chain(model, right["rec"], cfg, device, left["chain"][:t])
        pair_hits += int(numeric_match(text_l, left["rec"]["y"]))
        pair_hits += int(numeric_match(text_r, right["rec"]["y"]))
        pair_n += 2
    n = len(packed)
    slot_acc = slot_hits / n
    pair_acc = (pair_hits / pair_n) if pair_n else UNAVAILABLE
    return {
        "status": "ok",
        "base_accuracy": base_acc,
        "slot_swap_accuracy": slot_acc,
        "slot_swap_drop": base_acc - slot_acc,
        "example_swap_accuracy": pair_acc,
        "example_swap_drop": (
            UNAVAILABLE if pair_acc == UNAVAILABLE else base_acc - pair_acc
        ),
        "n": n,
        "n_example_swap": pair_n,
    }


def diagnostic_shuffle(model, packed, cfg, device, base_acc):
    from training.metrics import numeric_match

    rng = random.Random(0)
    hits = 0
    n = 0
    skipped = 0
    for item in packed:
        chain = item["chain"]
        t = int(chain.shape[0])
        if t < 2:
            skipped += 1
            text = item["pred_text"]
        else:
            order = list(range(t))
            rng.shuffle(order)
            text = _readout_chain(
                model, item["rec"], cfg, device, chain[order]
            )
        hits += int(numeric_match(text, item["rec"]["y"]))
        n += 1
    if n == 0:
        return {"status": UNAVAILABLE, "reason": "empty panel"}
    acc = hits / n
    return {
        "status": "ok",
        "base_accuracy": base_acc,
        "shuffled_accuracy": acc,
        "accuracy_drop": base_acc - acc,
        "n": n,
        "n_unshuffled_t_lt_2": skipped,
    }


def diagnostic_reconstruction(model, packed, cfg, device):
    import torch

    gold_hits = 0
    pred_hits = 0
    n_steps = 0
    model.eval()
    with torch.no_grad():
        for item in packed:
            rec = item["rec"]
            batch = item["batch"]
            delta = torch.zeros(1, device=device, dtype=torch.long)
            gold = model.encode_steps(
                batch["s0_ids"],
                batch["s0_mask"],
                batch["step_ids"],
                batch["step_mask"],
                batch["trace_length"],
            )
            t_len = int(batch["trace_length"][0].item())
            tf_pred, _ = model.teacher_forced(
                batch["x_ids"], batch["x_mask"], gold, delta, batch["trace_length"]
            )
            for t in range(t_len):
                gold_text = model.decode_canvas(
                    gold[:, t + 1], batch["step_ids"][:, t], batch["step_mask"][:, t], delta
                )[0]
                pred_text = model.decode_canvas(
                    tf_pred[:, t], batch["step_ids"][:, t], batch["step_mask"][:, t], delta
                )[0]
                target = rec["gold_steps"][t].strip()
                gold_hits += int(gold_text == target)
                pred_hits += int(pred_text == target)
                n_steps += 1
    if n_steps == 0:
        return {"status": UNAVAILABLE, "reason": "no gold steps"}
    return {
        "status": "ok",
        "n_steps": n_steps,
        "gold_exact": gold_hits / n_steps,
        "predicted_exact": pred_hits / n_steps,
        "gold_hits": gold_hits,
        "predicted_hits": pred_hits,
    }


def diagnostic_transition(model, packed, device):
    import torch
    from training.losses import jepa_loss

    tf_vals = []
    fr_vals = []
    model.eval()
    with torch.no_grad():
        for item in packed:
            batch = item["batch"]
            delta = torch.zeros(1, device=device, dtype=torch.long)
            gold = model.encode_steps(
                batch["s0_ids"],
                batch["s0_mask"],
                batch["step_ids"],
                batch["step_mask"],
                batch["trace_length"],
            )
            t_len = int(batch["trace_length"][0].item())
            tf_pred, _ = model.teacher_forced(
                batch["x_ids"], batch["x_mask"], gold, delta, batch["trace_length"]
            )
            roll, _ = model.rollout(
                batch["x_ids"], batch["x_mask"], gold[:, 0], t_len, delta
            )
            tf_vals.append(float(jepa_loss(tf_pred[0, :t_len], gold[0, 1 : t_len + 1])))
            fr_vals.append(float(jepa_loss(roll[0, :t_len], gold[0, 1 : t_len + 1])))
    if not tf_vals:
        return {"status": UNAVAILABLE, "reason": "empty panel"}
    tf_mean = sum(tf_vals) / len(tf_vals)
    fr_mean = sum(fr_vals) / len(fr_vals)
    return {
        "status": "ok",
        "n": len(tf_vals),
        "teacher_forced_mse": tf_mean,
        "free_running_mse": fr_mean,
        "gap_free_minus_tf": fr_mean - tf_mean,
    }


def diagnostic_halt(packed):
    premature = 0
    late = 0
    on_time = 0
    pairs = []
    for item in packed:
        gold_n = len(item["rec"]["gold_steps"])
        halt = int(item["halt_step"])
        pairs.append({"halt_step": halt, "gold_step_count": gold_n})
        if halt < gold_n:
            premature += 1
        elif halt > gold_n:
            late += 1
        else:
            on_time += 1
    n = len(packed)
    if n == 0:
        return {"status": UNAVAILABLE, "reason": "empty panel"}
    diffs = [abs(p["halt_step"] - p["gold_step_count"]) for p in pairs]
    return {
        "status": "ok",
        "n": n,
        "premature": premature,
        "late": late,
        "on_time": on_time,
        "mean_abs_diff": sum(diffs) / n,
        "pairs": pairs,
    }


def _bin_accuracy(rows, key_fn):
    buckets = {}
    for row, key in key_fn:
        bucket = buckets.setdefault(str(key), {"n": 0, "n_correct": 0})
        bucket["n"] += 1
        bucket["n_correct"] += int(row.get("exact_match") is True)
    for bucket in buckets.values():
        bucket["accuracy"] = bucket["n_correct"] / bucket["n"] if bucket["n"] else 0.0
    return buckets


def diagnostic_depth(rows, records):
    pairs = []
    by_id = {rec["id"]: rec for rec in records}
    for row in rows:
        rec = by_id[row["example_id"]]
        pairs.append((row, len(rec["gold_steps"])))
    return {"status": "ok", "bins": "gold_step_count", "by_depth": _bin_accuracy(rows, pairs)}


def cot_bin(n_tokens):
    if n_tokens < 32:
        return "0-31"
    if n_tokens < 64:
        return "32-63"
    if n_tokens < 128:
        return "64-127"
    if n_tokens <= 256:
        return "128-256"
    return "257+"


def diagnostic_cot_length(rows):
    pairs = [(row, cot_bin(int(row["gold_cot_token_count"]))) for row in rows]
    return {
        "status": "ok",
        "bins": "gold_cot_token_count",
        "by_cot_length": _bin_accuracy(rows, pairs),
    }


def run_tier1(model, records, cfg, arm, device, run_dir, split, panel_target=256):
    from training.collect import write_json

    panel_n = len(records)
    payload = {
        "split": split,
        "panel_n": panel_n,
        "panel_target": panel_target,
        "panel_incomplete": panel_n < panel_target,
        "panel_reason": (
            None
            if panel_n >= panel_target
            else f"only {panel_n} local records; full val is not local"
        ),
    }
    if arm not in ("A", "B"):
        payload["status"] = UNAVAILABLE
        payload["reason"] = "Tier 1 latent diagnostics apply to arms A and B"
        write_json(Path(run_dir) / "tier1.json", payload)
        return payload
    if panel_n == 0:
        payload["status"] = UNAVAILABLE
        payload["reason"] = "no local validation records"
        write_json(Path(run_dir) / "tier1.json", payload)
        return payload

    rows, latent = score_records(
        model, records, cfg, arm, device, split=split, collect_latents=True
    )
    packed = _base_chains(model, records, cfg, device)
    base_acc = _accuracy(rows)
    payload.update(
        {
            "status": "ok",
            "base_accuracy": base_acc,
            "n": panel_n,
            "swap": diagnostic_swap(model, packed, cfg, device, base_acc),
            "shuffle": diagnostic_shuffle(model, packed, cfg, device, base_acc),
            "reconstruction": diagnostic_reconstruction(model, packed, cfg, device),
            "transition": diagnostic_transition(model, packed, device),
            "halt": diagnostic_halt(packed),
            "depth": diagnostic_depth(rows, records),
            "cot_length": diagnostic_cot_length(rows),
            "latent": latent,
        }
    )
    write_json(Path(run_dir) / "tier1.json", payload)
    return payload


def run_final_test(model, records, cfg, arm, seed, device, run_dir, split="test"):
    """Write test artifacts only. Do not overwrite val summary or eval JSONL."""
    from training.collect import write_json, write_jsonl

    run_dir = Path(run_dir)
    if not records:
        payload = {
            "status": UNAVAILABLE,
            "reason": "test split is not local",
            "split": split,
        }
        write_json(run_dir / "test_summary.json", payload)
        return payload
    rows, latent = score_records(
        model, records, cfg, arm, device, split=split, collect_latents=True
    )
    write_jsonl(run_dir / "test_examples.jsonl", rows)
    n = len(rows)
    n_correct = sum(1 for row in rows if row.get("exact_match") is True)
    n_valid = sum(1 for row in rows if row.get("format_valid") is True)
    summary = {
        "arm": arm,
        "seed": seed,
        "split": split,
        "accuracy": (n_correct / n) if n else 0.0,
        "n": n,
        "n_correct": n_correct,
        "format_valid_rate": (n_valid / n) if n else 0.0,
        "latent_stats": latent if latent is not None else UNAVAILABLE,
        "status": "ok",
    }
    write_json(run_dir / "test_summary.json", summary)
    return summary


def run_cadence(
    epoch,
    model,
    val_records,
    cfg,
    arm,
    seed,
    run_dir,
    device,
    split="val",
    selected=False,
    test_records=None,
    final_test=False,
):
    from training.cadence import (
        PANEL_N,
        should_final_test,
        should_latent_stats,
        should_tier1,
        should_validate,
    )

    out = {"epoch": int(epoch)}
    latent = None
    rows = []
    if should_validate(epoch):
        rows, latent = score_records(
            model,
            val_records,
            cfg,
            arm,
            device,
            split=split,
            collect_latents=should_latent_stats(epoch),
        )
        out["summary"] = write_eval_outputs(
            run_dir, rows, arm, seed, split, latent if should_latent_stats(epoch) else None
        )
    if should_tier1(epoch):
        panel = list(val_records[:PANEL_N])
        out["tier1"] = run_tier1(
            model, panel, cfg, arm, device, run_dir, split=split, panel_target=PANEL_N
        )
    if final_test and should_final_test(selected):
        out["test"] = run_final_test(
            model, test_records or [], cfg, arm, seed, device, run_dir
        )
    return out


def main():
    parser = argparse.ArgumentParser(description="E-003 eval and metrics")
    parser.add_argument("--arm", default="A", choices=["A", "B", "C", "DirectAnswer"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--data", default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--epoch", type=int, default=1)
    parser.add_argument("--tier1", action="store_true")
    parser.add_argument("--final-test", action="store_true")
    parser.add_argument("--test-data", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()
    if args.epochs is not None:
        raise SystemExit("refusing epoch training; this MVP only runs --smoke")
    if not args.smoke and not args.data and not args.final_test:
        raise SystemExit("pass --smoke or --data PATH")

    try:
        import torch
    except ImportError:
        print("BLOCKED: PyTorch is not importable in", sys.executable)
        return 1

    from data.gsm8k_aug import load_records
    from load_config import load_config
    from training.trainer import build_model, set_seed

    cfg = load_config()
    set_seed(args.seed)
    device = torch.device("cpu")
    run_dir = ROOT / "runs" / args.arm / str(args.seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    model = build_model(cfg, args.arm, load_pretrained=False, root=ROOT).to(device)
    model.eval()

    if args.final_test:
        test_records = load_records(args.test_data, split="test") if args.test_data else []
        run_final_test(model, test_records, cfg, args.arm, args.seed, device, run_dir)
        print("wrote", run_dir)
        return 0

    if args.data:
        records = load_records(args.data, split=args.split or "data")
        split = args.split or "data"
    else:
        records = load_records()
        split = args.split or "fixture"
        print("mode fixture: full val is not local")

    force_tier1 = args.tier1 or args.smoke
    epoch = args.epoch
    if force_tier1 and epoch not in (1, 3, 5, 7, 10):
        epoch = 1
    run_cadence(
        epoch,
        model,
        records,
        cfg,
        args.arm,
        args.seed,
        run_dir,
        device,
        split=split,
    )
    print("wrote", run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
