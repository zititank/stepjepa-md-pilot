"""
Purpose: SMDM GPT with eager RMSNorm and RoPE fallbacks. State-dict names match Diff_LLaMA_19M.
Inputs: Token or embedding inputs and position ids.
Outputs: Hidden states. LM head is unused by StepJEPA pooling.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from smdm.config import Config
from smdm.rmsnorm import RMSNorm

FALLBACKS = []


def _note(msg):
    if msg not in FALLBACKS:
        FALLBACKS.append(msg)
        print("IMPLEMENTATION FALLBACK:", msg)


_note("eager RMSNorm; fused dropout_layer_norm is not installed")
_note("eager SwiGLU with w1/w2/w3; xformers is not required")
_note("eager NeoX RoPE; fused rotary_emb is not required")
_note("eager SDPA attention; flash-attn is not required")

RoPECache = Tuple[torch.Tensor, torch.Tensor]


def build_rope_cache(seq_len, n_elem, dtype, device, base=10000, condense_ratio=1):
    theta = 1.0 / (base ** (torch.arange(0, n_elem, 2, device=device) / n_elem))
    seq_idx = torch.arange(seq_len, device=device) / condense_ratio
    idx_theta = torch.outer(seq_idx, theta)
    cos, sin = torch.cos(idx_theta), torch.sin(idx_theta)
    if dtype == torch.bfloat16:
        return cos.bfloat16(), sin.bfloat16()
    if dtype in (torch.float16, torch.bfloat16):
        return cos.half(), sin.half()
    return cos, sin


def apply_rope_at(x, cos, sin, position_ids):
    """x [B, T, H, D]; cos/sin [S, D/2]; position_ids [B, T]. NeoX halves."""
    # gather per-token frequencies
    c = cos[position_ids]  # [B, T, D/2]
    s = sin[position_ids]
    c = c.unsqueeze(2)
    s = s.unsqueeze(2)
    x1 = x[..., : x.size(-1) // 2]
    x2 = x[..., x.size(-1) // 2 :]
    o1 = x1 * c - x2 * s
    o2 = x2 * c + x1 * s
    return torch.cat((o1, o2), dim=-1).type_as(x)


class SwiGLU(nn.Module):
    """Official SMDM/xformers layout, not HuggingFace Llama.

    w1, w2: n_embd -> intermediate
    w3: intermediate -> n_embd
    forward: w3(silu(w1(x)) * w2(x))
    """

    def __init__(self, n_embd, intermediate):
        super().__init__()
        self.w1 = nn.Linear(n_embd, intermediate, bias=False)
        self.w2 = nn.Linear(n_embd, intermediate, bias=False)
        self.w3 = nn.Linear(intermediate, n_embd, bias=False)

    def forward(self, x):
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class LLaMAMLP(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.swiglu = SwiGLU(config.n_embd, config.intermediate_size)

    def forward(self, x):
        return self.swiglu(x)


class CausalSelfAttention(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        shape = (config.n_head + 2 * config.n_query_groups) * config.head_size
        self.attn = nn.Linear(config.n_embd, shape, bias=config.bias)
        self.proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.config = config

    def forward(self, x, rope, position_ids, additive_mask=None, past_kv=None, use_cache=False):
        batch, seq, width = x.size()
        qkv = self.attn(x)
        q_per_kv = self.config.n_head // self.config.n_query_groups
        total_qkv = q_per_kv + 2
        qkv = qkv.view(batch, seq, self.config.n_query_groups, total_qkv, self.config.head_size)
        q, k, v = qkv.split((q_per_kv, 1, 1), dim=-2)
        q = q.reshape(batch, seq, -1, self.config.head_size)
        k = k.reshape(batch, seq, -1, self.config.head_size)
        v = v.reshape(batch, seq, -1, self.config.head_size)
        cos, sin = rope
        q = apply_rope_at(q, cos, sin, position_ids)
        k = apply_rope_at(k, cos, sin, position_ids)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        scale = 1.0 / math.sqrt(self.config.head_size)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=additive_mask, dropout_p=0.0, scale=scale, is_causal=False
        )
        y = y.transpose(1, 2).contiguous().view(batch, seq, width)
        out = self.proj(y)
        if use_cache:
            return out, (k, v)
        return out


class Block(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        self.norm_1 = RMSNorm(config.n_embd, eps=config.norm_eps)
        self.attn = CausalSelfAttention(config)
        self.norm_2 = RMSNorm(config.n_embd, eps=config.norm_eps)
        self.mlp = LLaMAMLP(config)

    def forward(self, x, rope, position_ids, additive_mask=None, past_kv=None, use_cache=False):
        attn_out = self.attn(
            self.norm_1(x),
            rope,
            position_ids,
            additive_mask,
            past_kv=past_kv,
            use_cache=use_cache,
        )
        if use_cache:
            h, present = attn_out
        else:
            h = attn_out
            present = None
        x = x + h
        x = x + self.mlp(self.norm_2(x))
        if use_cache:
            return x, present
        return x


class GPT(nn.Module):
    def __init__(self, config: Config) -> None:
        super().__init__()
        if config.padded_vocab_size is None:
            raise ValueError("padded_vocab_size must be set")
        self.config = config
        self.lm_head = nn.Linear(config.n_embd, config.padded_vocab_size, bias=False)
        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.padded_vocab_size, config.n_embd),
                h=nn.ModuleList(Block(config) for _ in range(config.n_layer)),
                ln_f=RMSNorm(config.n_embd, eps=config.norm_eps),
            )
        )
        self.rope_cache: Optional[RoPECache] = None
        self.activation_checkpoint = False

    def rope(self, device, dtype):
        if self.rope_cache is None or self.rope_cache[0].device != device:
            n_elem = int(self.config.rotary_percentage * self.config.head_size)
            self.rope_cache = build_rope_cache(
                self.config.block_size, n_elem, dtype, device, base=10000
            )
        return self.rope_cache

    def _set_block_lora_dropout(self, block, disabled):
        for module in block.modules():
            if hasattr(module, "disable_dropout") and hasattr(module, "lora_A"):
                module.disable_dropout = bool(disabled)

    def _checkpoint_block(
        self, block, hidden, cos, sin, position_ids, additive_mask, dropout_flag
    ):
        # Restore the forward-time LoRA dropout flag. Encoder disables dropout;
        # later forwards must not leak into this block's recompute.
        self._set_block_lora_dropout(block, bool(float(dropout_flag.detach()) > 0.5))
        return block(hidden, (cos, sin), position_ids, additive_mask)

    def forward_hidden(
        self,
        inputs_embeds,
        position_ids,
        additive_mask=None,
        lora_dropout_disabled=False,
        past_key_values=None,
        use_cache=False,
        tap_layers=None,
    ):
        """Default path returns post-ln_f hidden, matching today's encoder.

        tap_layers: optional 1-based residual indices. Layer i is the residual
        after transformer block i (h[i-1]). Intermediate taps are raw residuals
        before ln_f. The final layer tap is after ln_f.
        """
        if tap_layers is not None and use_cache:
            raise ValueError("tap_layers is not wired on the KV-cache path")
        hidden = inputs_embeds
        rope = self.rope(hidden.device, hidden.dtype)
        cos, sin = rope
        use_ckpt = (
            bool(self.activation_checkpoint)
            and torch.is_grad_enabled()
            and not use_cache
        )
        flag = hidden.new_tensor(1.0 if lora_dropout_disabled else 0.0)
        presents = []
        tap_set = None if tap_layers is None else {int(x) for x in tap_layers}
        taps = {} if tap_set is not None else None
        n_blocks = len(self.transformer.h)
        for i, block in enumerate(self.transformer.h):
            past = None if past_key_values is None else past_key_values[i]
            if use_ckpt:
                hidden = checkpoint(
                    self._checkpoint_block,
                    block,
                    hidden,
                    cos,
                    sin,
                    position_ids,
                    additive_mask,
                    flag,
                    use_reentrant=False,
                )
            elif use_cache:
                hidden, present = block(
                    hidden,
                    rope,
                    position_ids,
                    additive_mask,
                    past_kv=past,
                    use_cache=True,
                )
                presents.append(present)
            else:
                hidden = block(hidden, rope, position_ids, additive_mask)
            if taps is not None:
                layer = i + 1
                if layer in tap_set and layer != n_blocks:
                    taps[layer] = hidden
        hidden = self.transformer.ln_f(hidden)
        if taps is not None and n_blocks in tap_set:
            taps[n_blocks] = hidden
        if use_cache:
            return hidden, presents
        if taps is not None:
            return hidden, taps
        return hidden

    def forward(self, idx, max_seq_length=None, input_pos=None):
        """Native token-id path. StepJEPA must not use this."""
        del max_seq_length, input_pos
        batch, seq = idx.size()
        pos = torch.arange(seq, device=idx.device).unsqueeze(0).expand(batch, -1)
        hidden = self.transformer.wte(idx)
        causal = torch.zeros(seq, seq, device=idx.device, dtype=hidden.dtype)
        blocked = torch.triu(torch.ones(seq, seq, device=idx.device, dtype=torch.bool), diagonal=1)
        causal = causal.masked_fill(blocked, -1e9).view(1, 1, seq, seq)
        hidden = self.forward_hidden(hidden, pos, additive_mask=causal)
        return self.lm_head(hidden)
