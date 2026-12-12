"""Measured HBM roof (curriculum Day 4: a roof counts only when a copy kernel measures it).

Two NEFFs over an N-byte bf16 tensor, run with examples/nrt_run:
  copy:   one HBM -> HBM dma_copy (reads N, writes N)
  stream: HBM -> SBUF in [128, 4096] tiles, every tile loaded once (reads N, writes nothing back
          but a [128, 1] checksum), which is what weight streaming does in a decode step.

  NKI_ARTIFACTS_DIR=DIR/copy   ROOF=copy   python hbm_roof.py DIR/io_copy
  NKI_ARTIFACTS_DIR=DIR/stream ROOF=stream python hbm_roof.py DIR/io_stream

ROOF_COLS sets the tile width, so each partition row of a load is 2 * ROOF_COLS contiguous bytes (TP8 weight
rows: wqkv 768 cols = 1.5 KB, w_gate / w_up 1536 = 3 KB): bandwidth against transfer size for the weight
pre-tiling estimate.
"""

import os
import sys

import ml_dtypes
import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np

BF16 = ml_dtypes.bfloat16
ROWS = 128
COLS = int(os.environ.get("ROOF_COLS", "4096"))  # contiguous bytes per partition row = 2 * COLS
TILES = int(os.environ.get("ROOF_TILES", str(512 * 4096 // COLS)))  # default 512 MiB whatever COLS is


@nki.jit
def copy(x):
    out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=x)
    return out


@nki.jit
def stream(x):
    acc = nl.ndarray((ROWS, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=acc, value=0.0)
    for i in nl.sequential_range(TILES):
        t = nl.load(x[i])
        s = nl.sum(t, axis=1, keepdims=True, dtype=nl.float32)
        acc[...] = nl.add(acc, s)
    out = nl.ndarray((ROWS, 1), dtype=nl.float32, buffer=nl.shared_hbm)
    nl.store(out, value=acc)
    return out


def main():
    kind = os.environ.get("ROOF", "copy")
    io = sys.argv[1]
    x = (np.random.default_rng(0).standard_normal((TILES, ROWS, COLS)) * 0.01).astype(BF16)
    os.makedirs(io, exist_ok=True)
    x.tofile(os.path.join(io, "x.bin"))
    execute = getattr(nki, "execute")  # noqa: B009  NKI 0.8 API
    try:
        execute(copy if kind == "copy" else stream, x)
    except ImportError as e:  # NKI's own runtime (nrtpy) is not in the image; nrt_run executes the NEFF
        print(f"compiled {kind} ({e.__cause__ or e}); bytes read per run: {x.nbytes}")


if __name__ == "__main__":
    main()
