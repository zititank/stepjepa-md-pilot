"""
Purpose: Train entry for smoke, optional 10-epoch Arm A, and the 3000-update K=4 pilots.
Inputs: CLI flags and a YAML config under configs/.
Outputs: runs/<job>/A/<seed>/ metrics, diagnostics, and checkpoints.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description="E-003 trainer")
    parser.add_argument(
        "--arm", default="A", choices=["A", "B", "C", "D", "DirectAnswer"]
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=2)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--gpu-smoke", action="store_true")
    parser.add_argument("--n-eval", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--md-gate", action="store_true")
    parser.add_argument("--pilot-updates", type=int, default=None)
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    if args.pilot_updates is not None:
        if args.smoke or args.gpu_smoke or args.epochs is not None or args.md_gate:
            raise SystemExit("do not mix --pilot-updates with --smoke, --gpu-smoke, --epochs, or --md-gate")
        if args.pilot_updates != 3000:
            raise SystemExit("3K pilot uses --pilot-updates 3000")
        if args.arm != "A":
            raise SystemExit("3K pilot currently launches arm A only")
        if not args.config:
            raise SystemExit("3K pilot requires --config configs/concat_k4_3k.yaml or configs/vanilla_k4_3k.yaml")
        try:
            import torch
        except ImportError:
            print("BLOCKED: PyTorch is not importable in", sys.executable)
            return 1
        if not torch.cuda.is_available():
            raise SystemExit("3K K=4 pilot requires CUDA")
        from load_config import load_config, md_mode
        from training.pilot_train import run_k4_pilot

        cfg = load_config(args.config)
        mode = md_mode(cfg)
        if int(cfg["stepjepa"]["K"]) != 4 or mode not in ("concat", "off"):
            raise SystemExit("3K pilot configs are K=4 concat or K=4 md.mode off")
        run_name = "md_concat_k4_3k" if mode == "concat" else "k4_off_3k"
        run_dir = ROOT / "runs" / run_name / "A" / str(args.seed)
        return run_k4_pilot(
            cfg,
            arm=args.arm,
            seed=args.seed,
            max_updates=args.pilot_updates,
            run_dir=run_dir,
            root=ROOT,
            config_path=args.config,
            resume=True,
            train_eval_n=args.n_eval,
        )
    if args.md_gate:
        if args.smoke or args.gpu_smoke or args.epochs is not None:
            raise SystemExit("do not mix --md-gate with --smoke, --gpu-smoke, or --epochs")
        if args.arm != "A":
            raise SystemExit("concat K=4 gate currently launches arm A only")
        if not args.config:
            raise SystemExit("concat K=4 gate requires --config configs/concat_k4_gate.yaml")
        max_steps = args.max_steps
        if "--max-steps" not in sys.argv:
            max_steps = 50
        if max_steps != 50:
            raise SystemExit("concat K=4 gate runs 50 optimizer updates")
        try:
            import torch
        except ImportError:
            print("BLOCKED: PyTorch is not importable in", sys.executable)
            return 1
        if not torch.cuda.is_available():
            raise SystemExit("concat K=4 gate requires CUDA")
        from load_config import load_config
        from training.md_gate import run_md_gate

        cfg = load_config(args.config)
        run_dir = ROOT / "runs" / "md_concat_k4_gate" / "A" / str(args.seed)
        return run_md_gate(
            cfg,
            arm=args.arm,
            seed=args.seed,
            max_steps=max_steps,
            run_dir=run_dir,
            root=ROOT,
            n_eval=args.n_eval,
            config_path=args.config,
        )
    if args.epochs is not None:
        if args.smoke or args.gpu_smoke:
            raise SystemExit("do not mix --epochs with --smoke or --gpu-smoke")
        if args.epochs != 10:
            raise SystemExit("Arm A reproduction uses --epochs 10")
        if args.arm != "A":
            raise SystemExit("epoch reproduction currently launches arm A only")
        try:
            import torch
        except ImportError:
            print("BLOCKED: PyTorch is not importable in", sys.executable)
            return 1
        if not torch.cuda.is_available():
            raise SystemExit("Arm A epoch training requires CUDA")
        from load_config import load_config
        from training.epoch_train import run_arm_a_epochs

        cfg = load_config()
        run_dir = ROOT / "runs" / "arm_a_epoch" / "A" / str(args.seed)
        return run_arm_a_epochs(cfg, seed=args.seed, run_dir=run_dir, root=ROOT)
    if args.gpu_smoke:
        try:
            import torch
        except ImportError:
            print("BLOCKED: PyTorch is not importable in", sys.executable)
            return 1
        max_steps = args.max_steps
        if "--max-steps" not in sys.argv:
            max_steps = 450
        if max_steps < 1 or max_steps > 450:
            raise SystemExit("gpu smoke max-steps must be 1..450")
        if not torch.cuda.is_available():
            raise SystemExit("GPU smoke requires CUDA")
        from load_config import load_config
        from training.gpu_smoke import run_gpu_smoke

        cfg = load_config()
        if float(cfg["losses"]["p_ro"]) != 0.35:
            raise SystemExit("production p_ro must be 0.35")
        runtime = cfg.get("runtime") or {}
        precision = str(runtime.get("precision", "float32")).lower()
        if precision not in ("float32", "fp32"):
            raise SystemExit("GPU smoke stays FP32; BF16 is not accepted")
        if int(cfg["optimizer"]["microbatch"]) != 32 or int(cfg["optimizer"]["grad_accumulation"]) != 4:
            raise SystemExit("GPU smoke requires microbatch 32 and accumulation 4")
        if int(cfg["optimizer"]["effective_batch"]) != 128:
            raise SystemExit("GPU smoke requires effective batch 128")
        arm = "DirectAnswer" if args.arm == "D" else args.arm
        smoke_run = os.environ.get("E003_GPU_SMOKE_RUN", "v1_smoke")
        run_dir = ROOT / "runs" / smoke_run / args.arm
        return run_gpu_smoke(
            cfg,
            arm=arm,
            seed=args.seed,
            max_steps=max_steps,
            run_dir=run_dir,
            root=ROOT,
            n_eval=args.n_eval,
        )
    if not args.smoke:
        raise SystemExit("pass --smoke. Full baseline training is blocked in this MVP.")
    if args.max_steps < 1 or args.max_steps > 2:
        raise SystemExit("max-steps must be 1 or 2")

    try:
        import torch
    except ImportError:
        print("BLOCKED: PyTorch is not importable in", sys.executable)
        return 1

    from data.gsm8k_aug import load_records
    from evaluate import run_cadence
    from load_config import load_config
    from training.collect import build_manifest
    from training.trainer import train_smoke

    cfg = load_config()
    records = load_records()
    run_dir = ROOT / "runs" / args.arm / str(args.seed)
    t0 = time.perf_counter()
    model, _logged, info = train_smoke(
        cfg,
        records,
        arm=args.arm,
        seed=args.seed,
        max_steps=args.max_steps,
        run_dir=run_dir,
        load_pretrained=False,
        root=ROOT,
        device=torch.device("cpu"),
    )
    # Smoke is not an epoch. Cadence epoch 1 still runs val, latent stats, and Tier 1
    # so the logging path is exercised on the local fixture.
    run_cadence(
        1,
        model,
        records,
        cfg,
        args.arm,
        args.seed,
        run_dir,
        torch.device("cpu"),
        split="fixture",
    )
    elapsed = time.perf_counter() - t0
    build_manifest(
        arm=args.arm,
        seed=args.seed,
        root=ROOT,
        cfg=cfg,
        data_path=ROOT / "data" / "fixture.jsonl",
        init_hash=info["init_hash"],
        device=torch.device("cpu"),
        elapsed_s=elapsed,
        throughput=info["throughput"],
        runs_root=ROOT / "runs",
    )
    print("wrote", run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
