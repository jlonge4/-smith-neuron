"""The toy model every CPU smoke test shares (Python server, Rust step worker)."""
from __future__ import annotations

from dataclasses import replace

from ..models.qwen3 import Qwen3Config, random_weights

TOY = Qwen3Config(hidden=64, layers=2, heads=4, kv_heads=2, head_dim=16, intermediate=128, vocab=512)


def toy_setup(campaign, seed: int = 0):
    """Shrink a campaign to the toy model (TP1, fp32, 512 pages). Mutates
    ``campaign.layout`` and returns (model_cfg, weights)."""
    campaign.layout = replace(campaign.layout, tp=1, num_pages=512, dtype="fp32", kv_dtype="fp32")
    return TOY, random_weights(TOY, campaign.layout, seed=seed)
