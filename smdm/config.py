"""
Purpose: Trimmed SMDM Config. Diff_LLaMA_19M width 384, 8 layers, 6 heads.
Inputs: No runtime inputs.
Outputs: A dataclass of architecture sizes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


def find_multiple(n: int, k: int) -> int:
    if n % k == 0:
        return n
    return n + k - (n % k)


@dataclass
class Config:
    name: str = "Diff_LLaMA_19M"
    block_size: int = 2048
    vocab_size: int = 32000
    padding_multiple: int = 64
    padded_vocab_size: Optional[int] = None
    n_layer: int = 8
    n_head: int = 6
    n_embd: int = 384
    rotary_percentage: float = 1.0
    parallel_residual: bool = False
    bias: bool = False
    n_query_groups: Optional[int] = 6
    shared_attention_norm: bool = False
    norm_eps: float = 1e-5
    intermediate_size: Optional[int] = 1536
    condense_ratio: int = 1

    def __post_init__(self):
        if self.n_embd % self.n_head != 0:
            raise ValueError("n_embd must divide n_head")
        if self.padded_vocab_size is None:
            self.padded_vocab_size = find_multiple(self.vocab_size, self.padding_multiple)
        if self.n_query_groups is None:
            self.n_query_groups = self.n_head

    @property
    def head_size(self) -> int:
        return self.n_embd // self.n_head

    @classmethod
    def from_name(cls, name: str, **kwargs: Any) -> "Config":
        if name not in NAME_TO_CONFIG:
            raise KeyError(f"unknown config {name}")
        conf = NAME_TO_CONFIG[name].copy()
        conf.update(kwargs)
        return cls(**conf)


NAME_TO_CONFIG = {
    "Diff_LLaMA_19M": dict(
        name="Diff_LLaMA_19M",
        block_size=2048,
        vocab_size=32000,
        padding_multiple=64,
        n_layer=8,
        n_head=6,
        n_embd=384,
        rotary_percentage=1.0,
        parallel_residual=False,
        bias=False,
        norm_eps=1e-5,
        intermediate_size=1536,
        n_query_groups=6,
    )
}
