"""
Purpose: Which evals run at which epoch. Does not score by itself.
Inputs: Epoch index and config.
Outputs: Boolean cadence flags.
"""

from __future__ import annotations

TIER1_EPOCHS = (1, 3, 5, 7, 10)
PANEL_N = 256


def should_validate(epoch):
    return int(epoch) >= 1


def should_latent_stats(epoch):
    return int(epoch) >= 1


def should_tier1(epoch):
    return int(epoch) in TIER1_EPOCHS


def should_final_test(selected):
    return bool(selected)
