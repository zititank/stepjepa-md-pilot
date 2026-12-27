#!/usr/bin/env bash
# Purpose: Train the concat MD K=4 3000-update pilot, then score val and a 128-row train panel.
# Inputs: CUDA, staged public assets, configs/concat_k4_3k.yaml. Seed 0, arm A.
# Outputs: runs/md_concat_k4_3k/A/0/ including checkpoint_last.pt and diagnostics. Short 3000-update pilot.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
python -c "import torch; assert torch.cuda.is_available(), 'CUDA required'"
python train.py --pilot-updates 3000 --config configs/concat_k4_3k.yaml --arm A --seed 0 --n-eval 128
