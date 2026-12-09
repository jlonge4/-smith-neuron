"""Hardware roofs for entitlement analysis.

Every roof is labelled ``spec`` (derived from documentation) or ``measured``
(from a microbenchmark or profiler metadata on the target host). This follows
Day 4 of the Hardware Entitlement curriculum: an entitlement is only as good as
its roofs, and a measurement that beats a spec roof means a spec input is wrong.

Scope matters (curriculum, "Wrong LNC scope"): a roof belongs to one logical
NeuronCore at a given LNC setting. With LNC=2 two physical cores share an HBM
bank, so loads issued unconditionally by both cores are counted once per
physical core (see ``roofline.Transfer.per_physical_core``).

Campaigns replace spec roofs with measured ones by writing ``roofs.json`` in
the campaign directory (see ``Hardware.with_overrides``).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path


@dataclass(frozen=True)
class Roof:
    value: float
    unit: str
    source: str  # "spec" | "measured"
    note: str = ""

    def __post_init__(self):
        if self.source not in ("spec", "measured"):
            raise ValueError(f"roof source must be spec or measured, got {self.source!r}")
        if self.value <= 0:
            raise ValueError("roof value must be positive")


@dataclass(frozen=True)
class Hardware:
    """Roofs for ONE logical NeuronCore."""

    name: str
    lnc: int
    te_peak: dict  # dtype -> Roof (FLOP/s)
    hbm_bw: Roof  # bytes/s, HBM -> SBUF, per logical core
    sbuf_bytes: int  # per logical core
    psum_bytes: int  # per physical core
    partitions: int = 128
    hbm_capacity_bytes: int = 0
    link_bw: Roof | None = None  # collective link, per logical core
    # per-collective fixed latency (s) at small message sizes, keyed by op.
    # Small decode collectives are latency-bound, not bandwidth-bound.
    collective_latency: dict = field(default_factory=dict)
    notes: tuple = field(default_factory=tuple)

    def peak(self, dtype: str) -> float:
        try:
            return self.te_peak[dtype].value
        except KeyError as e:
            raise KeyError(f"{self.name} has no Tensor Engine roof for dtype {dtype!r}") from e

    def ridge(self, dtype: str) -> float:
        """I* = P / BW (FLOPs/byte). Ridges are per dtype."""
        return self.peak(dtype) / self.hbm_bw.value

    def with_overrides(self, path: str | Path) -> "Hardware":
        """Apply measured roofs from a JSON file::

            {"hbm_bw": 6.9e11, "te_peak": {"bf16": 1.5e14}, "link_bw": 1.2e12,
             "note": "copy-kernel sweep 2026-12-10, trn3 host i-0abc"}
        """
        data = json.loads(Path(path).read_text())
        note = data.get("note", f"measured ({Path(path).name})")
        hw = self
        if "hbm_bw" in data:
            hw = replace(hw, hbm_bw=Roof(float(data["hbm_bw"]), "B/s", "measured", note))
        if "te_peak" in data:
            te = dict(hw.te_peak)
            for dt, v in data["te_peak"].items():
                te[dt] = Roof(float(v), "FLOP/s", "measured", note)
            hw = replace(hw, te_peak=te)
        if "link_bw" in data:
            hw = replace(hw, link_bw=Roof(float(data["link_bw"]), "B/s", "measured", note))
        return hw

    def describe(self) -> str:
        lines = [f"{self.name} (LNC={self.lnc}, per logical core)"]
        for dt, r in self.te_peak.items():
            lines.append(f"  P[{dt}] = {r.value/1e12:.2f} TFLOP/s ({r.source}) ridge={self.ridge(dt):.0f}")
        lines.append(f"  BW = {self.hbm_bw.value/1e9:.1f} GB/s ({self.hbm_bw.source})")
        if self.link_bw:
            lines.append(f"  link = {self.link_bw.value/1e9:.0f} GB/s ({self.link_bw.source})")
        return "\n".join(lines)


_MiB = 1 << 20
_GiB = 1 << 30

# Trainium2, one physical core (LNC=1). Curriculum Day 6: 128x128x2x2.4 GHz.
# BW 3 TB/s per device / 8 cores = 375 GB/s; flagged in the curriculum as the
# weakest number on the sheet -- measure it (Day 4) before trusting a ridge.
TRN2_LNC1 = Hardware(
    name="trn2-lnc1",
    lnc=1,
    te_peak={
        "bf16": Roof(78.6e12, "FLOP/s", "spec", "128*128*2*2.4e9; documented 79"),
        "fp8": Roof(158e12, "FLOP/s", "spec", "documented"),
        "fp32": Roof(20e12, "FLOP/s", "spec", "documented"),
    },
    hbm_bw=Roof(375e9, "B/s", "spec", "3 TB/s per device / 8 physical cores (weakest number; measure)"),
    sbuf_bytes=28 * _MiB,  # NeuronCore-v3: 128 partitions x 224 KiB
    psum_bytes=2 * _MiB,
    hbm_capacity_bytes=12 * _GiB,
)

# Trainium2, LNC=2 (default). Profiler metadata from a trn2 host (as used by
# neuron-agentic-development's planner): 158 TFLOP/s bf16, 716 GB/s HBM per
# logical core. These are profiler-reported, hence "measured".
TRN2_LNC2 = Hardware(
    name="trn2-lnc2",
    lnc=2,
    te_peak={
        "bf16": Roof(158e12, "FLOP/s", "measured", "profiler metadata: 128*128*2*2.4e9*2 cores"),
        "fp8": Roof(316e12, "FLOP/s", "spec", "2x bf16"),
    },
    hbm_bw=Roof(716e9, "B/s", "measured", "profiler metadata hbm_ddr_bandwidth for an LNC2 rank"),
    sbuf_bytes=56 * _MiB,  # two physical cores x 28 MiB
    psum_bytes=2 * _MiB,
    hbm_capacity_bytes=24 * _GiB,
    link_bw=Roof(1.28e12, "B/s", "spec", "within-node link; not hardware-certified"),
    collective_latency={
        # nccom-test small-message latency, TP4 on one chip (neuron-agentic-development
        # parallelism-planner references/trn2_collectives_lnc2.json). Standalone
        # collectives -- in-kernel nki.collectives may do better: that is a campaign question.
        "all_reduce": Roof(8.0e-6, "s", "measured", "nccom-test all_reduce g=4 on_chip, 256 B"),
        "all_gather": Roof(3.3e-6, "s", "measured", "nccom-test all_gather g=4 on_chip, 256 B"),
        "reduce_scatter": Roof(8.5e-6, "s", "measured", "nccom-test reduce_scatter g=4 on_chip, 256 B"),
    },
)

# Trainium3, LNC=1. Published per-chip ceilings / 8 cores (equal shares):
# 671 TFLOP/s bf16 and 4.9 TB/s HBM per chip -> 83.875 TFLOP/s, 612.5 GB/s.
# A profiled host reported a 2.4 GHz TE clock (vs 2.56 implied): measure.
TRN3_LNC1 = Hardware(
    name="trn3-lnc1",
    lnc=1,
    te_peak={
        "bf16": Roof(83.875e12, "FLOP/s", "spec", "671 TFLOP/s per chip / 8"),
    },
    hbm_bw=Roof(612.5e9, "B/s", "spec", "4.9 TB/s per chip / 8 (equal share; measure)"),
    sbuf_bytes=28 * _MiB,  # assumed = NeuronCore-v3; verify against the Trn3 arch guide
    psum_bytes=2 * _MiB,
    hbm_capacity_bytes=18 * _GiB,
    link_bw=Roof(2.56e12 / 8, "B/s", "spec", "NeuronLink 2.56 TB/s per chip / 8"),
    collective_latency={
        # nccom-test, TP8 on one chip (trn3_collectives_lnc1.json). No TP4 record: measure.
        "all_reduce": Roof(3.7e-6, "s", "measured", "nccom-test all_reduce g=8 on_chip, 256 B"),
        "all_gather": Roof(3.7e-6, "s", "spec", "assumed = all_reduce; no record"),
    },
)

HARDWARE = {hw.name: hw for hw in (TRN2_LNC1, TRN2_LNC2, TRN3_LNC1)}


def get_hardware(name: str, overrides: str | Path | None = None) -> Hardware:
    if name not in HARDWARE:
        raise KeyError(f"unknown hardware {name!r}; known: {sorted(HARDWARE)}")
    hw = HARDWARE[name]
    if overrides and Path(overrides).exists():
        hw = hw.with_overrides(overrides)
    return hw
