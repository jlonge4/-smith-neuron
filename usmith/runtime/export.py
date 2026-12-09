"""Export what the Rust serving engine's ``nrt`` executor loads: a manifest plus
per-rank resident weight files in device dtype.

Layout written under ``out_dir``::

    manifest.json
    rank{r}/{tensor}.bin        raw little-endian bytes, row-major, device dtype

Every path in the manifest (weight files, NEFFs) is relative to the manifest's directory.

``manifest.json``::

    {"tp", "layout", "decode_buckets", "prefill_buckets", "vocab", "eos_id", "tokenizer",
     "programs": {"decode:1": {"neff": path, "inputs": [{name, shape, dtype}],
                               "outputs": [{name, shape, dtype}], "state_outputs": {}}},
     "resident": [{"name", "kind": "weight"|"state", "shape", "dtype", "bytes", "files": [per rank or []]}]}

State tensors (the KV cache) have no files: the engine allocates them zeroed.
``state_outputs`` maps a NEFF output name to the state tensor it must alias
(in-place update). It is empty until Phase 0 confirms how the step NEFF names
its in-place outputs on a device.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path

import numpy as np

DTYPE_BYTES = {"bf16": 2, "fp16": 2, "fp32": 4, "int32": 4, "fp8": 1, "int8": 1}


def _np_dtype(dt: str):
    if dt == "bf16":
        import ml_dtypes
        return ml_dtypes.bfloat16
    if dt == "fp8":
        import ml_dtypes
        return ml_dtypes.float8_e4m3
    return {"fp16": np.float16, "fp32": np.float32, "int32": np.int32, "int8": np.int8}[dt]


def _io(prog, kind: str) -> list:
    return [{"name": t.name, "shape": list(t.shape), "dtype": t.dtype} for t in prog.tensors.values() if t.kind == kind]


def export(campaign, programs: dict, weights_by_rank: list, out_dir, neff_dir=None, vocab=None,
           eos_id=None, tokenizer=None) -> dict:
    out = Path(out_dir)
    neff_dir = Path(neff_dir) if neff_dir else out
    tp = len(weights_by_rank)
    any_prog = next(iter(programs.values()))
    resident = []
    for t in any_prog.tensors.values():
        if t.kind not in ("weight", "state"):
            continue
        nbytes = int(np.prod(t.shape)) * DTYPE_BYTES[t.dtype]
        files = []
        if t.kind == "weight":
            for r, w in enumerate(weights_by_rank):
                a = np.ascontiguousarray(np.asarray(w[t.name]).astype(_np_dtype(t.dtype)))
                if tuple(a.shape) != tuple(t.shape):
                    raise ValueError(f"rank {r} weight {t.name}: shape {a.shape} != program {t.shape}")
                rel = f"rank{r}/{t.name}.bin"
                (out / f"rank{r}").mkdir(parents=True, exist_ok=True)
                a.tofile(out / rel)
                files.append(rel)
        resident.append({"name": t.name, "kind": t.kind, "shape": list(t.shape), "dtype": t.dtype,
                         "bytes": nbytes, "files": files})
    progs = {}
    for (phase, bucket), p in programs.items():
        neff = os.path.relpath((neff_dir / f"step_{phase}_{bucket}.neff").resolve(), out.resolve())
        progs[f"{phase}:{bucket}"] = {"neff": neff,
                                      "inputs": _io(p, "input"), "outputs": _io(p, "output"), "state_outputs": {}}
    manifest = {"tp": tp, "layout": asdict(campaign.layout), "decode_buckets": campaign.decode_buckets(),
                "prefill_buckets": campaign.prefill_buckets(), "vocab": vocab, "eos_id": eos_id,
                "tokenizer": tokenizer, "programs": progs, "resident": resident}
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest
