"""Compile probe: L Qwen3-8B decoder layers in ONE NEFF (stacked [L, ...] weights and KV caches).

Pattern from nkilib's gpt_oss giga kernel (models/gpt_oss/c128_giga_kernel): per layer, a DMA name
scope (set_dma_name_scope) and an SBUF manager name prefix, so the inlined sub-kernels' op names stay
unique in one NEFF.

  MEGA_L=2 MEGA_ATTN=fork|main MEGA_KV=attn|mlp NEURON_LOGICAL_NC_CONFIG=1 NKI_ARTIFACTS_DIR=DIR \\
      PYTHONPATH=. python scripts/probe/qwen3_mega.py
"""

import os

import nki
import nki.isa as nisa
import nki.language as nl
import numpy as np
from nkilib.core.mlp import mlp as M
from nkilib.core.utils.allocator import SbufManager, create_auto_alloc_manager

from engines.qwen3_8b.device import (
    EPS,
    HKV,
    HQ,
    MAX_PAGES,
    NUM_PAGES,
    PAGE,
    B,
    D,
    F,
    H,
    bf16,
)

L = int(os.environ.get("MEGA_L", "2"))
FORK = os.environ.get("MEGA_ATTN", "fork") == "fork"
KV_IN_ATTN = os.environ.get("MEGA_KV", "mlp") == "attn"
if FORK:
    from nkilib.models.gpt_oss.c128_giga_kernel.core.utils.dma_names import (
        set_dma_name_scope,
    )
    from nkilib.models.gpt_oss.c128_giga_kernel.experimental.transformer import (
        attention_block_tkg as A,
    )
else:
    from nkilib.experimental.transformer import attention_block_tkg as A

    def set_dma_name_scope(_scope):
        pass


def kv_write(new, rows, cache, transposed):
    t = nl.ndarray((HKV, D), dtype=cache.dtype, buffer=nl.sbuf)
    pattern = [[1, HKV], [HKV, D]] if transposed else [[D, HKV], [1, D]]
    nisa.dma_copy(dst=t, src=new.ap(pattern=pattern, offset=0))
    flat = cache.reshape((NUM_PAGES * HKV * PAGE, D))
    nisa.dma_copy(dst=flat.ap(pattern=[[D, HKV], [1, D]], offset=0, vector_offset=rows, indirect_dim=0), src=t)


@nki.jit
def layers(x, pos_ids, cos, sin, block_tables, mask, kv_rows, slots,
           ln1, wqkv, q_norm, k_norm, wo, ln2, w_gate, w_up, w_down, k_cache, v_cache):
    none = A.QuantizationType.NONE
    h = x
    for i in range(L):
        set_dma_name_scope(f"L{i}_")
        # MEGA_ATTN_SBM=auto: compiler-allocated (giga kernel); explicit: fixed addresses over all of SBUF,
        # like mlp's own manager, so the two reuse the same space one after the other
        if os.environ.get("MEGA_ATTN_SBM", "auto") == "auto":
            sbm = create_auto_alloc_manager()
        else:
            # leave the top of SBUF to the compiler (its identity tiles, small auto-allocated tiles)
            sbm = SbufManager(0, int(os.environ.get("MEGA_ATTN_SBUF_KIB", "200")) * 1024)
        sbm.set_name_prefix(f"attn{i}_")
        mlp_sbm = SbufManager(0, 200 * 1024)  # what mlp builds for itself, with a per-layer name prefix
        mlp_sbm.set_name_prefix(f"mlp{i}_")
        a, k_new, v_new = A.attention_block_tkg(
            h.reshape((B, 1, H)), None, True, EPS, ln1[i],
            wqkv[i], None, none, None, None,
            True, EPS, q_norm[i], k_norm[i],
            cos.reshape((D // 2, B, 1)), sin.reshape((D // 2, B, 1)), True,
            False, EPS, None, None,
            False, block_tables, k_cache[i], v_cache[i], mask, None,
            KV_IN_ATTN, slots if KV_IN_ATTN else None,  # per-head row indices into [nb*kv*blk, d]
            wo[i], None, none, None, None, False,
            False,
            pos_ids=pos_ids, sbm=sbm if os.environ.get("MEGA_SBM", "1") == "1" else None,
        )
        print(f"trace L{i}: a {a.shape} {a.buffer} k_new {k_new.shape} v_new {v_new.shape}")
        mo, h2 = M.mlp(
            a.reshape((B, 1, H)), w_gate[i], w_up[i], w_down[i], ln2[i],
            fused_add_tensor=h.reshape((B, 1, H)), store_fused_add_result=True,
            normalization_type=M.NormType.RMS_NORM, eps=EPS, sbm=mlp_sbm,
        )
        hn = nl.ndarray((B, H), dtype=x.dtype, buffer=nl.hbm, name=f"h_L{i}")
        nl.store(hn, value=nl.add(nl.load(mo.reshape((B, H))), nl.load(h2.reshape((B, H)))))
        if not KV_IN_ATTN:
            rows = nl.ndarray((HKV, 1), dtype=kv_rows.dtype, buffer=nl.sbuf, name=f"kvrows_L{i}")
            nisa.dma_copy(dst=rows, src=kv_rows.ap(pattern=[[1, HKV], [1, 1]], offset=0))
            kv_write(k_new, rows, k_cache[i], transposed=True)
            kv_write(v_new, rows, v_cache[i], transposed=False)
        h = hn
    set_dma_name_scope(None)
    out = nl.ndarray((B, H), dtype=x.dtype, buffer=nl.shared_hbm)
    nl.store(out, value=nl.load(h))
    return out, k_cache, v_cache


def main():
    bt, z = bf16(), np.zeros
    cache = z((L, NUM_PAGES, HKV, PAGE, D), bt)
    args = [z((B, H), bt), z((B, 1), np.float32), z((B, D // 2), bt), z((B, D // 2), bt),
            z((B, HKV, MAX_PAGES), np.int32), z((1, B, HQ, 1), np.uint8), z(B * HKV, np.int32), z((B * HKV, 1), np.uint32),
            z((L, 1, H), bt), z((L, H, (HQ + 2 * HKV) * D), bt), z((L, 1, D), bt), z((L, 1, D), bt),
            z((L, HQ * D, H), bt), z((L, 1, H), bt), z((L, H, F), bt), z((L, H, F), bt), z((L, F, H), bt),
            cache, cache.copy()]
    dump = os.environ.get("MEGA_DUMP")
    if dump:  # inputs for examples/nrt_run: zeros, with valid block tables and KV rows (page 1, offset 0)
        names = ["x", "pos_ids", "cos", "sin", "block_tables", "mask", "kv_rows", "slots", "ln1", "wqkv", "q_norm",
                 "k_norm", "wo", "ln2", "w_gate", "w_up", "w_down", "k_cache", "v_cache"]
        g = np.arange(HKV, dtype=np.int32)
        args[4][:] = (np.arange(MAX_PAGES, dtype=np.int32)[None, None, :] * 0 + 1) * HKV + g[None, :, None]
        args[6][:] = (1 * HKV + g) * PAGE
        args[7][:, 0] = (1 * HKV + g) * PAGE
        args[5][:] = 1
        os.makedirs(dump, exist_ok=True)
        for n, a in zip(names, args):
            np.ascontiguousarray(a).tofile(os.path.join(dump, f"{n}.bin"))
    execute = getattr(nki, "execute")  # noqa: B009  NKI 0.8 API
    try:
        execute(layers, *args)
    except ImportError as e:  # nrtpy is not in the image; the Rust executor runs the NEFF
        if not os.path.exists(os.path.join(os.environ.get("NKI_ARTIFACTS_DIR", ""), "kernel.neff")):
            raise
        print(f"compiled L={L} attn={'fork' if FORK else 'main'} kv={'attn' if KV_IN_ATTN else 'mlp'} ({e.__cause__ or e})")


if __name__ == "__main__":
    main()
