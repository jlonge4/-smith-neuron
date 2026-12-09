"""Load a campaign: its config, hardware roofs, layout and the engine's programs."""
from __future__ import annotations

import importlib
from dataclasses import dataclass
from pathlib import Path

import yaml

from .hw import Hardware, get_hardware
from .models.qwen3 import Layout


@dataclass
class Campaign:
    path: Path
    cfg: dict
    hw: Hardware
    layout: Layout

    @property
    def engine_module(self):
        return importlib.import_module(self.cfg["engine"])

    def programs(self, model_cfg=None) -> dict:
        return self.engine_module.build_programs(self, model_cfg)

    def decode_buckets(self):
        return list(self.cfg["buckets"]["decode"])

    def prefill_buckets(self):
        return list(self.cfg["buckets"]["prefill"])


def load(path: str | Path) -> Campaign:
    p = Path(path)
    cfg = yaml.safe_load((p / "campaign.yaml").read_text())
    hw = get_hardware(cfg["hardware"], p / cfg.get("roofs", "roofs.json"))
    lay = Layout(**cfg["layout"])
    return Campaign(p, cfg, hw, lay)
