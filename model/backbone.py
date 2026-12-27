"""
Purpose: SMDM-AR 19M adapter: embeddings, caller position ids, role masks, LoRA.
Inputs: Config and optional pretrained weights.
Outputs: Hidden states for the four StepJEPA roles.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn

from smdm.config import Config
from smdm.model import FALLBACKS, GPT
from smdm.tokenizer import DummyTokenizer, OfficialTokenizer

LORA_TARGETS = (
    "attn.attn",
    "attn.proj",
    "mlp.swiglu.w1",
    "mlp.swiglu.w2",
    "mlp.swiglu.w3",
)
FORBIDDEN_LORA = ("c_attn", "c_fc", "c_proj", "fc_1", "fc_2")


class LoRALinear(nn.Module):
    """LoRA on nn.Linear. Weight layout is (out, in)."""

    def __init__(self, base, r, alpha, dropout):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False
        out_features, in_features = base.weight.shape
        self.r = r
        self.scale = alpha / r
        self.lora_A = nn.Parameter(torch.empty(r, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.dropout = nn.Dropout(dropout)
        self.disable_dropout = False

    def forward(self, x):
        dropped = x if self.disable_dropout or not self.training else self.dropout(x)
        update = dropped @ self.lora_A.t() @ self.lora_B.t()
        return self.base(x) + update * self.scale


def _wrap_lora(module, r, alpha, dropout, prefix=""):
    matched = []
    for name, child in list(module.named_children()):
        full = f"{prefix}.{name}" if prefix else name
        hit = any(full.endswith(target) for target in LORA_TARGETS)
        if hit and isinstance(child, nn.Linear):
            setattr(module, name, LoRALinear(child, r, alpha, dropout))
            matched.append(full)
        else:
            matched.extend(_wrap_lora(child, r, alpha, dropout, full))
    return matched


class SMDMBackbone(nn.Module):
    def __init__(self, cfg, load_pretrained=False, root=None):
        super().__init__()
        ckpt = cfg["checkpoint"]
        lora = cfg["lora"]
        self.root = Path(root) if root else Path(__file__).resolve().parents[1]
        self.pad_id = ckpt["pad_token_id"]
        self.eos_id = ckpt["eos_token_id"]
        self.bos_id = ckpt["bos_token_id"]
        if self.pad_id == ckpt["forbidden_pad_id"]:
            raise ValueError("pad id 32000 is forbidden")
        config = Config.from_name(ckpt["config_name"])
        self.gpt = GPT(config)
        self.fallbacks = list(FALLBACKS)
        self.weight_status = "random_init"
        weight_path = self.root / cfg["paths"]["weights"]
        if load_pretrained:
            self._load_weights(weight_path)
        self.tokenizer, self.tokenizer_status = self._load_tokenizer(cfg)
        if list(lora["target_modules"]) != list(LORA_TARGETS):
            raise ValueError("LoRA targets must be the live SMDM SwiGLU/attention names")
        for bad in FORBIDDEN_LORA:
            if bad in lora["target_modules"]:
                raise ValueError(f"forbidden leftover LoRA name {bad}")
        self.matched_lora = _wrap_lora(self.gpt, lora["r"], lora["alpha"], lora["dropout"])
        if lora["freeze_base"]:
            self.freeze_base()
        self.n_embd = ckpt["n_embd"]
        self.n_head = ckpt["n_head"]
        self.n_layer = ckpt["n_layer"]
        self.add_bos = bool(ckpt.get("add_bos", False))

    def _load_weights(self, path):
        path = Path(path)
        if not path.is_file():
            self.weight_status = f"blocked_missing:{path}"
            print("BLOCKED: pretrained weights not found at", path)
            return
        try:
            from safetensors.torch import load_file
        except ImportError:
            self.weight_status = "blocked_missing_safetensors"
            print("BLOCKED: safetensors is not installed")
            return
        state = load_file(str(path))
        self.gpt.load_state_dict(state, strict=True)
        self.weight_status = f"loaded:{path}"

    def _load_tokenizer(self, cfg):
        tok_dir = self.root / cfg["paths"]["tokenizer_dir"]
        hub = cfg["checkpoint"]["tokenizer_id"]
        try:
            tok = OfficialTokenizer(tokenizer_dir=tok_dir, hub_id=hub)
            return tok, f"official:{tok.backend}"
        except Exception as exc:
            print("BLOCKED: official tokenizer unavailable:", exc)
            print("IMPLEMENTATION FALLBACK: dummy word-level tokenizer")
            return DummyTokenizer(cfg["checkpoint"]["vocab_size"]), "IMPLEMENTATION_FALLBACK:dummy_word_level"

    def freeze_base(self):
        for name, param in self.gpt.named_parameters():
            param.requires_grad = "lora_A" in name or "lora_B" in name

    def tokenize(self, text):
        return self.tokenizer.encode(text, add_bos=self.add_bos)

    def decode(self, ids):
        return self.tokenizer.decode(ids)

    def embed_tokens(self, input_ids):
        return self.gpt.transformer.wte(input_ids)

    def forward_hidden(
        self,
        inputs_embeds,
        additive_mask,
        position_ids,
        dropout_p=None,
        disable_dropout=False,
        past_key_values=None,
        use_cache=False,
        tap_layers=None,
    ):
        del dropout_p
        self._set_lora_dropout(disabled=bool(disable_dropout))
        try:
            if position_ids.numel() and position_ids.device.type == "cpu":
                max_pos = int(position_ids.max())
                if max_pos >= self.gpt.config.block_size:
                    raise ValueError(f"position {max_pos} exceeds block size")
            return self.gpt.forward_hidden(
                inputs_embeds,
                position_ids,
                additive_mask,
                lora_dropout_disabled=bool(disable_dropout),
                past_key_values=past_key_values,
                use_cache=use_cache,
                tap_layers=tap_layers,
            )
        finally:
            self._set_lora_dropout(disabled=False)

    def set_activation_checkpoint(self, enabled):
        self.gpt.activation_checkpoint = bool(enabled)

    def _set_lora_dropout(self, disabled):
        for module in self.gpt.modules():
            if isinstance(module, LoRALinear):
                module.disable_dropout = disabled

    def logits(self, hidden):
        return self.gpt.lm_head(hidden)

    def lora_parameters(self):
        return [p for n, p in self.gpt.named_parameters() if p.requires_grad]

    def print_audit(self):
        trainable = sum(p.numel() for p in self.gpt.parameters() if p.requires_grad)
        frozen = sum(p.numel() for p in self.gpt.parameters() if not p.requires_grad)
        print("weights", self.weight_status)
        print("tokenizer", self.tokenizer_status)
        print("lora modules", len(self.matched_lora))
        for name in self.matched_lora:
            print(" ", name)
        print("trainable", trainable, "frozen", frozen)
        print("n_layer", self.n_layer, "n_head", self.n_head, "n_embd", self.n_embd)
        for item in self.fallbacks:
            print("fallback", item)
