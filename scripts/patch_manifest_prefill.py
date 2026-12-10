"""Patch an existing mega manifest to add prefill:1 program and prefill NEFFs.

Usage (run from /dev/shm/prefill on box):
    python3 scripts/patch_manifest_prefill.py \\
        --manifest /dev/shm/qm/manifest.json \\
        --prep-neff /dev/shm/pprep_neff/kernel.neff \\
        --layers-neff /dev/shm/players_neff/kernel.neff

Copies NEFFs to <manifest_dir>/neff/prefill_{prep,layers}/kernel.neff,
adds them to neffs dict, writes prefill_mask weight, and adds prefill:1 program.
"""
from __future__ import annotations
import argparse
import json
import shutil
from pathlib import Path

import ml_dtypes
import numpy as np

BF16 = ml_dtypes.bfloat16


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--prep-neff", required=True)
    ap.add_argument("--layers-neff", required=True)
    a = ap.parse_args()

    mpath = Path(a.manifest)
    base = mpath.parent
    m = json.loads(mpath.read_text())

    # Qwen3-8B constants
    C, B, HQ = 64, 1, 32
    HKV, PAGE, MAX_PAGES, LAYERS = 8, 32, 64, 36

    # Copy NEFFs
    prep_dst = base / "neff" / "prefill_prep"
    layers_dst = base / "neff" / "prefill_layers"
    prep_dst.mkdir(parents=True, exist_ok=True)
    layers_dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(a.prep_neff, prep_dst / "kernel.neff")
    shutil.copy2(a.layers_neff, layers_dst / "kernel.neff")
    print(f"copied NEFFs to {prep_dst} and {layers_dst}")

    # Add NEFF paths to manifest
    m["neffs"]["prefill_prep"] = "neff/prefill_prep/kernel.neff"
    m["neffs"]["prefill_layers"] = "neff/prefill_layers/kernel.neff"

    # Write prefill_mask weight: [C, B, HQ, C] uint8 causal triangular
    causal = np.tril(np.ones((C, C), np.uint8))
    mask = np.broadcast_to(causal[:, None, None, :], (C, B, HQ, C)).copy()
    rank0 = base / "rank0"
    rank0.mkdir(exist_ok=True)
    mask_file = rank0 / "prefill_mask.bin"
    mask.tofile(mask_file)
    print(f"wrote prefill_mask: {mask.shape} {mask.dtype} -> {mask_file}")

    # Add prefill_mask to resident tensors if not present
    if not any(r["name"] == "prefill_mask" for r in m["resident"]):
        m["resident"].append({
            "name": "prefill_mask",
            "kind": "weight",
            "shape": list(mask.shape),
            "dtype": "uint8",
            "bytes": mask.nbytes,
            "files": ["rank0/prefill_mask.bin"],
        })

    # Build prefill:1 calls
    prefill_calls = [
        {"neff": "prefill_prep", "bind": {"output_0": "px0", "output_1": "pcos", "output_2": "psin"}},
        {"neff": "prefill_layers",
         "bind": {
             "x": "px0", "pos_ids": "positions_f32",
             "cos": "pcos", "sin": "psin",
             "block_tables": "block_tables_hm",
             "mask": "prefill_mask",
             "kv_rows": "kv_rows",
             "output_0": "x1",
             **{f"{c}_{i}": f"l{i}.{c}" for i in range(LAYERS) for c in ("k_cache", "v_cache")},
         }},
        {"neff": "head", "bind": {"x": "x1", "output_0": "next_tokens"}},
    ]

    paged_kv = {"heads": HKV, "page_size": PAGE}
    m["programs"]["prefill:1"] = {"calls": prefill_calls, "paged_kv": paged_kv}
    # Update prefill_buckets to include C_PREFILL=64
    if 64 not in m.get("prefill_buckets", []):
        m["prefill_buckets"] = [64]

    mpath.write_text(json.dumps(m, indent=1))
    print(f"updated {mpath}: prefill:1 added with {len(prefill_calls)} calls, prefill_buckets={m['prefill_buckets']}")


if __name__ == "__main__":
    main()
