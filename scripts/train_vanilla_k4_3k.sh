#!/usr/bin/env bash
# Purpose: Train the vanilla K=4 3000-update pilot, then score val and a 128-row train panel.
# Inputs: CUDA, staged public assets, configs/vanilla_k4_3k.yaml. Seed 0, arm A.
# Outputs: runs/k4_off_3k/A/0/ including checkpoint_last.pt and diagnostics. Short 3000-update pilot.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
python -c "import torch; assert torch.cuda.is_available(), 'CUDA required'"
python train.py --pilot-updates 3000 --config configs/vanilla_k4_3k.yaml --arm A --seed 0 --n-eval 128
