"""
Purpose: Load and validate one YAML recipe. Default file is configs/default.yaml.
Inputs: Optional config path.
Outputs: A dict with md.mode and K normalized.
"""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent

MD_MODES = ("off", "concat", "duplicate_final")


def md_mode(cfg):
    raw = (cfg.get("md") or {}).get("mode", "off")
    return "off" if raw is False else str(raw)


def latent_width(cfg):
    """JEPA slot width. MD squeeze-concat keeps the vanilla 384-d budget."""
    return int(cfg["stepjepa"]["d"])


def load_config(path=None):
    cfg_path = Path(path) if path else ROOT / "configs" / "default.yaml"
    with cfg_path.open() as f:
        cfg = yaml.safe_load(f)
    if cfg["checkpoint"]["pad_token_id"] == cfg["checkpoint"]["forbidden_pad_id"]:
        raise ValueError("pad id 32000 is the MDM mask token and is forbidden")
    if cfg["stepjepa"]["d"] != cfg["checkpoint"]["n_embd"]:
        raise ValueError("stepjepa.d must equal the SMDM 19M width 384")
    k = int(cfg["stepjepa"]["K"])
    if k < 1:
        raise ValueError("stepjepa.K must be >= 1")
    cfg["stepjepa"]["K"] = k
    md = dict(cfg.get("md") or {})
    raw_mode = md.get("mode", "off")
    # PyYAML 1.1 reads unquoted `off` as boolean False.
    mode = "off" if raw_mode is False else str(raw_mode)
    if mode not in MD_MODES:
        raise ValueError(f"md.mode must be one of {MD_MODES}")
    layers = [int(x) for x in (md.get("layers") or [3, 8])]
    if len(layers) != 2:
        raise ValueError("md.layers must be two 1-based residual indices [ell, L]")
    n_layer = int(cfg["checkpoint"]["n_layer"])
    ell, last = layers
    if last != n_layer:
        raise ValueError("md.layers final tap must equal n_layer (post-ln_f)")
    if not (1 <= ell <= n_layer):
        raise ValueError("md.layers intermediate tap must be in 1..n_layer")
    if mode == "concat" and ell == last:
        raise ValueError("concat needs an intermediate layer distinct from the final tap")
    cfg["md"] = {"mode": mode, "layers": layers}
    return cfg
