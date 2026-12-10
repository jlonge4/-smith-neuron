"""CTE-path prefill kernels for Qwen3-8B.

One decoder layer per @nki.jit kernel using the standard nkilib CTE kernels:
  nkilib.core.qkv.qkv               → QKV projection + RMSNorm + RoPE + QK-norm
  nkilib.core.attention.attention_cte → causal self-attention
  nkilib.core.output_projection.output_projection_cte → output projection
  nkilib.core.mlp.mlp                → SwiGLU MLP + fused RMSNorm + residual

KV cache write uses indirect DMA scatter (same approach as decode kv_write).

Design follows vllm-neuron/vllm_neuron/model/qwen3/model.py:forward_prefill with
GQA expanded via repeat_interleave (K/V from HKV=8 to HQ=32 heads) before attention.

C_PREFILL = 1024 (the full bucket; one prefill step per ISL=1024 prompt).
"""
from __future__ import annotations

import math

import nki
import nki.isa as nisa
import nki.language as nl

from nkilib.core.attention.attention_cte import attention_cte
from nkilib.core.mlp import mlp as M
from nkilib.core.output_projection.output_projection_cte import output_projection_cte
from nkilib.core.qkv import qkv as Q
from nkilib.core.utils.allocator import SbufManager

from engines.qwen3_8b.device import (
    B,
    C_PREFILL,
    D,
    EPS,
    F,
    H,
    HKV,
    HQ,
    NUM_PAGES,
    PAGE,
    SBUF_KIB,
    V,
)

C = C_PREFILL        # 1024
GQA_GROUPS = HQ // HKV  # 4


# ---------------------------------------------------------------------------
# KV cache write helper (scatter C tokens for all HKV heads)
# ---------------------------------------------------------------------------

def kv_write_cte(k, v, kv_rows, k_cache, v_cache):
    """Scatter C new tokens to the paged KV cache.

    k: [HKV, C, D] bf16 in HBM (K, sequence-major)
    v: [HKV, C, D] bf16 in HBM (V, sequence-major)
    kv_rows: [HKV, C] uint32 — flat-cache row index for each (head, position)
    k_cache / v_cache: [NUM_PAGES, HKV, PAGE, D] bf16 in HBM

    For each head h and position c:
        flat_cache[kv_rows[h, c], :] = k[h, c, :]
    where flat_cache = cache.reshape(NUM_PAGES * HKV * PAGE, D).
    """
    for c in nl.static_range(C):
        # Load kv_rows[:, c] → [HKV, 1] into SBUF for indirect DMA.
        rows_c = nl.ndarray((HKV, 1), dtype=kv_rows.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=rows_c, src=kv_rows[nl.ds(0, HKV), nl.ds(c, 1)])

        # K: scatter k[:, c, :] → flat K cache.
        k_row = nl.ndarray((HKV, D), dtype=k.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=k_row, src=k[nl.ds(0, HKV), nl.ds(c, 1), nl.ds(0, D)].reshape((HKV, D)))
        k_flat = k_cache.reshape((NUM_PAGES * HKV * PAGE, D))
        nisa.dma_copy(
            dst=k_flat.ap(pattern=[[D, HKV], [1, D]], offset=0, vector_offset=rows_c, indirect_dim=0),
            src=k_row,
        )

        # V: scatter v[:, c, :] → flat V cache.
        v_row = nl.ndarray((HKV, D), dtype=v.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=v_row, src=v[nl.ds(0, HKV), nl.ds(c, 1), nl.ds(0, D)].reshape((HKV, D)))
        v_flat = v_cache.reshape((NUM_PAGES * HKV * PAGE, D))
        nisa.dma_copy(
            dst=v_flat.ap(pattern=[[D, HKV], [1, D]], offset=0, vector_offset=rows_c, indirect_dim=0),
            src=v_row,
        )


# ---------------------------------------------------------------------------
# GQA expand: repeat K or V from HKV to HQ heads
# ---------------------------------------------------------------------------

def gqa_expand(x_hkv, out_hq):
    """Copy x_hkv[HKV, ...] into out_hq[HQ, ...] with 4× repeat along head dim.

    x_hkv: [HKV, ...] in HBM  (shape[1:] is the remaining dims)
    out_hq: [HQ, ...] in HBM  (pre-allocated)

    Uses DMA copy with group=GQA_GROUPS repetitions.
    """
    for h in nl.static_range(HKV):
        for g in nl.static_range(GQA_GROUPS):
            # Read one HKV head slice from x_hkv.
            free_size = 1
            for d in x_hkv.shape[1:]:
                free_size *= d
            src_tile = nl.ndarray((1, free_size), dtype=x_hkv.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=src_tile,
                          src=x_hkv[nl.ds(h, 1), ...].reshape((1, free_size)))
            dst_idx = h * GQA_GROUPS + g
            nisa.dma_copy(dst=out_hq[nl.ds(dst_idx, 1), ...].reshape((1, free_size)),
                          src=src_tile)


# ---------------------------------------------------------------------------
# Full prefill decoder layer
# ---------------------------------------------------------------------------

@nki.jit
def prefill_cte_layer(
    h,            # [B * C, H] bf16 — hidden state input
    pos_ids,      # [C] int32 (or [B, C]) — token positions (unused after cos/sin gather)
    cos,          # [1, C, D//2] bf16 — RoPE cosines for C positions
    sin,          # [1, C, D//2] bf16 — RoPE sines for C positions
    kv_rows,      # [HKV, C] uint32 — flat cache row per (head, position)
    ln1,          # [1, H] bf16 — input RMSNorm gamma
    wqkv,         # [H, (HQ+2*HKV)*D] bf16 — fused QKV weight
    q_norm_w,     # [1, D] bf16 — Q-head RMSNorm gamma (pre-RoPE)
    k_norm_w,     # [1, D] bf16 — K-head RMSNorm gamma (pre-RoPE)
    wo,           # [HQ*D, H] bf16 — output projection weight
    ln2,          # [1, H] bf16 — post-attention RMSNorm gamma
    w_gate,       # [H, F] bf16
    w_up,         # [H, F] bf16
    w_down,       # [F, H] bf16
    k_cache,      # [NUM_PAGES, HKV, PAGE, D] bf16
    v_cache,      # [NUM_PAGES, HKV, PAGE, D] bf16
):
    """Single Qwen3-8B prefill decoder layer, C=1024 tokens at prefix 0.

    Returns: next hidden states [B * C, H] in shared_hbm.
    """
    # -----------------------------------------------------------------
    # Step 1: QKV projection with fused pre-norm, RoPE, QK-norm.
    # input  [1, C, H]
    # output [1, C, (HQ+2*HKV)*D]  (QKVOutputLayout.BSD = [B, S, I])
    # -----------------------------------------------------------------
    qkv_out = Q.qkv(
        h.reshape((1, C, H)),
        wqkv,
        output_layout=Q.QKVOutputLayout.BSD,
        fused_norm_type=Q.NormType.RMS_NORM,
        gamma_norm_weights=ln1,
        norm_eps=EPS,
        fused_rope=True,
        cos_cache=cos,
        sin_cache=sin,
        num_q_heads=HQ,
        num_kv_heads=HKV,
        d_head=D,
        qk_norm_pre_rope=Q.QKNormConfig(norm_type=Q.NormType.RMS_NORM, eps=EPS),
        qk_norm_pre_rope_q_gamma=q_norm_w,
        qk_norm_pre_rope_k_gamma=k_norm_w,
    )
    # qkv_out: [1, C, (HQ+2*HKV)*D] = [1, 1024, 6144]

    # -----------------------------------------------------------------
    # Step 2: Split QKV into Q, K, V and reshape for attention.
    # Q: [1, C, HQ*D] → [HQ, C, D]  (via HBM copy)
    # K: [1, C, HKV*D] → [HKV, C, D]
    # V: [1, C, HKV*D] → [HKV, C, D]
    # -----------------------------------------------------------------
    q_hbm = nl.ndarray((HQ, C, D),  dtype=h.dtype, buffer=nl.hbm)
    k_hbm = nl.ndarray((HKV, C, D), dtype=h.dtype, buffer=nl.hbm)
    v_hbm = nl.ndarray((HKV, C, D), dtype=h.dtype, buffer=nl.hbm)

    # Copy Q: qkv_out[0, :, 0:HQ*D] → reshape to [HQ, C, D]
    # We load per-head slices of [1, C, D] from qkv_out and store to [q_head, C, D].
    for hq in nl.static_range(HQ):
        tile_q = nl.ndarray((C, D), dtype=h.dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=tile_q,
            src=qkv_out[nl.ds(0, 1), :, nl.ds(hq * D, D)].reshape((C, D)),
        )
        nisa.dma_copy(
            dst=q_hbm[nl.ds(hq, 1), :, :].reshape((C, D)),
            src=tile_q,
        )

    for hkv_i in nl.static_range(HKV):
        tile_k = nl.ndarray((C, D), dtype=h.dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=tile_k,
            src=qkv_out[nl.ds(0, 1), :, nl.ds(HQ * D + hkv_i * D, D)].reshape((C, D)),
        )
        nisa.dma_copy(
            dst=k_hbm[nl.ds(hkv_i, 1), :, :].reshape((C, D)),
            src=tile_k,
        )

        tile_v = nl.ndarray((C, D), dtype=h.dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=tile_v,
            src=qkv_out[nl.ds(0, 1), :, nl.ds((HQ + HKV) * D + hkv_i * D, D)].reshape((C, D)),
        )
        nisa.dma_copy(
            dst=v_hbm[nl.ds(hkv_i, 1), :, :].reshape((C, D)),
            src=tile_v,
        )

    # -----------------------------------------------------------------
    # Step 3: Write K, V to KV cache.
    # -----------------------------------------------------------------
    kv_write_cte(k_hbm, v_hbm, kv_rows, k_cache, v_cache)

    # -----------------------------------------------------------------
    # Step 4: Expand K, V from HKV to HQ heads for GQA.
    # K: [HKV, C, D] → [HQ, C, D]
    # V: [HKV, C, D] → [HQ, C, D]
    # -----------------------------------------------------------------
    k_full = nl.ndarray((HQ, C, D), dtype=h.dtype, buffer=nl.hbm)
    v_full = nl.ndarray((HQ, C, D), dtype=h.dtype, buffer=nl.hbm)
    for hkv_i in nl.static_range(HKV):
        tile = nl.ndarray((C, D), dtype=h.dtype, buffer=nl.sbuf)
        for g in nl.static_range(GQA_GROUPS):
            nisa.dma_copy(
                dst=tile,
                src=k_hbm[nl.ds(hkv_i, 1), :, :].reshape((C, D)),
            )
            nisa.dma_copy(
                dst=k_full[nl.ds(hkv_i * GQA_GROUPS + g, 1), :, :].reshape((C, D)),
                src=tile,
            )
        for g in nl.static_range(GQA_GROUPS):
            nisa.dma_copy(
                dst=tile,
                src=v_hbm[nl.ds(hkv_i, 1), :, :].reshape((C, D)),
            )
            nisa.dma_copy(
                dst=v_full[nl.ds(hkv_i * GQA_GROUPS + g, 1), :, :].reshape((C, D)),
                src=tile,
            )

    # -----------------------------------------------------------------
    # Step 5: Causal self-attention (CTE).
    # Q: [HQ, C, D] tp_q=True  → vllm-neuron uses [HQ, D, C] tp_q=False but
    #    we try tp_q=True (simpler layout after split above).
    # K: [HQ, C, D] tp_k=True  (same layout as Q)
    # V: [HQ, C, D]
    # scale: pre-applied to Q (q = q * scale before kernel)
    # output: [HQ, D, C] with tp_out=True
    # -----------------------------------------------------------------
    scale = 1.0 / math.sqrt(D)
    # pre-scale Q (attention_cte expects scale=1.0 for causal, or scale=s)
    # We pass scale directly since C < 512 isn't the constraint here.
    attn_out = attention_cte(
        q=q_hbm,          # [HQ, C, D]
        k=k_full,         # [HQ, C, D]
        v=v_full,         # [HQ, C, D]
        scale=scale,
        causal_mask=True,
        tp_q=True,        # Q is [B, S, D]
        tp_k=True,        # K is [B, S, D]
        tp_out=True,      # output: [B, D, S] = [HQ, D, C]
    )
    # attn_out: [HQ, D, C]

    # -----------------------------------------------------------------
    # Step 6: Output projection.
    # Reshape attn_out [HQ, D, C] → [1, HQ, D, C] for output_projection_cte.
    # output: [1, C, H]
    # -----------------------------------------------------------------
    attn_proj = output_projection_cte(
        attention=attn_out.reshape((1, HQ, D, C)),
        weight=wo,
    )
    # attn_proj: [1, C, H]

    # -----------------------------------------------------------------
    # Step 7: MLP with fused residual + RMSNorm.
    # Residual 1: attn_proj + h (attention output + pre-attention residual)
    # Residual 2: mlp_output + (attn_proj + h)
    # MLP input: RMSNorm(attn_proj + h) × ln2
    # -----------------------------------------------------------------
    result = M.mlp(
        attn_proj,
        w_gate, w_up, w_down,
        normalization_weights_tensor=ln2,
        fused_add_tensor=h.reshape((1, C, H)),
        store_fused_add_result=True,
        normalization_type=M.NormType.RMS_NORM,
        eps=EPS,
    )
    # result[0]: [1, C, H] mlp output  (gate_proj output)
    # result[1]: [1, C, H] fused add = attn_proj + h

    mlp_out = result[0]
    residual2 = result[1]

    # Final: mlp_out + residual2
    out = nl.ndarray((1, C, H), dtype=h.dtype, buffer=nl.shared_hbm)
    nl.store(out, value=nl.add(nl.load(mlp_out), nl.load(residual2)))
    return out


# ---------------------------------------------------------------------------
# 36-layer all-layers kernel (for profiling and compile)
# ---------------------------------------------------------------------------

def prefill_cte_all_layers_source(n_layers):
    """Generate Python source code for the N-layer CTE prefill kernel."""
    lines = [
        "import nki",
        "import nki.language as nl",
        "from engines.qwen3_8b.kernels.step_cte_prefill import prefill_cte_layer",
        "from engines.qwen3_8b.device import B, C_PREFILL, D, H, HQ, HKV, NUM_PAGES, PAGE",
        "",
        "@nki.jit",
        "def prefill_cte_layers(",
        "    h, pos_ids, cos, sin, kv_rows,",
        "    ln1, wqkv, q_norm_w, k_norm_w, wo, ln2, w_gate, w_up, w_down,",
        "    *caches,",
        "):",
        f"    C = C_PREFILL",
        f"    n_layers = {n_layers}",
        "    for i in range(n_layers):",
        "        h = prefill_cte_layer(",
        "            h.reshape((B * C, H)), pos_ids, cos, sin, kv_rows[i],",
        "            ln1[i], wqkv[i], q_norm_w[i], k_norm_w[i], wo[i],",
        "            ln2[i], w_gate[i], w_up[i], w_down[i],",
        "            caches[2 * i], caches[2 * i + 1],",
        "        )",
        "    out = nl.ndarray((B * C, H), dtype=h.dtype, buffer=nl.shared_hbm)",
        "    nl.store(out, value=nl.load(h))",
        "    return out",
    ]
    return "\n".join(lines)
