#!/usr/bin/env bash
# Purpose: Optional WIDER-style geometry on frozen 3K predicted trajectories. Not a WIDER reproduction.
# Inputs: CUDA, pretok val cache, concat 3K checkpoint. Vanilla checkpoint is optional.
# Outputs: runs/k4_3k_wider/. Pilot diagnostic from a short 3000-update run.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
python -c "import torch; assert torch.cuda.is_available(), 'CUDA required'"
python -m probes.k4_3k_wider --phase all --seed 0 --halves --z0-sidecar --nmi
