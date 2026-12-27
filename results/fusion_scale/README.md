# Fusion-scale diagnostic

Pilot diagnostic on the frozen concat 3K checkpoint. Not a finished full training run. Not Table 14. The trained fusion design was not changed.

Layer 3 is the residual before `ln_f`. Layer 8 is after `ln_f`. Pooling scores use those raw taps. Parameter-free LN after pooling does not undo scale differences in the attention distribution.

CPU panel: first 32 pretok val rows, `s0` plus gold-step canvases.

| Quantity | Value |
| --- | --- |
| ell token RMS mean | 0.0567 |
| L token RMS mean | 3.538 |
| ell pooling entropy / log n | 0.999997 |
| L pooling entropy / log n | 0.778 |
| fused cosine after ell `ln_f` before pooling | 0.975 |
| fused cosine after ell token LN before pooling | 0.981 |

Layer-3 pooling on this panel is essentially uniform. A token-level ell norm before pooling changes fused inputs. This file does not re-score val EM.

JSON: `summary.json`. Script: `probes/k4_3k_fusion_scale.py`. The checkpoint must already be local.
