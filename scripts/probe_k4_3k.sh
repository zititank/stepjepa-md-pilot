#!/usr/bin/env bash
# Purpose: Optional frozen-checkpoint probes A-E on the two 3K K=4 pilots. Does not retrain.
# Inputs: CUDA, pretok val cache, both 3K checkpoints. Gate checkpoint is optional.
# Outputs: runs/k4_3k_probe/. Pilot diagnostic from a short 3000-update run.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
python -c "import torch; assert torch.cuda.is_available(), 'CUDA required'"
python -m probes.k4_3k --phase all --seed 0
