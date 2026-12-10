"""The Qwen3-8B device step kernels (see engines/qwen3_8b/device.py). Neuron host only: imports nki."""

import nki
import nki.isa as nisa
import nki.language as nl
from nkilib.core.max.cascaded_max import cascaded_max
from nkilib.core.mlp import mlp as M
from nkilib.core.qkv import qkv as Q
from nkilib.core.utils.allocator import SbufManager, create_auto_alloc_manager
from nkilib.experimental.misc.gather import gather
from nkilib.experimental.transformer import attention_block_tkg as A
from nkilib.models.gpt_oss.c128_giga_kernel.core.utils.dma_names import (
    set_dma_name_scope,
)
from nkilib.models.gpt_oss.c128_giga_kernel.experimental.trace_caches import (
    reset_trace_state,
)
from nkilib.models.gpt_oss.c128_giga_kernel.experimental.transformer import (
    attention_block_tkg as GA,
)
import contextlib
import sys
from engines.qwen3_8b.kernels.qkv_tkg_prefill_patch import make_patched_qkv_projection_H_column_tiled


@contextlib.contextmanager
def _prefill_dma_dedup():
    """Context manager that deduplicates DMA names for prefill (S_tkg=64) attention traces,
    and patches _qkv_projection_H_column_tiled with a fixed SBUF reservation formula.

    The gpt_oss fork generates DMA names like 'norm_hidden_load' or
    'v_idx_deinterleave_store_g{g}_n{N}' as fixed strings with no call-site index.  For S_tkg=1
    (decode) each function is called once per layer, so names are unique.  For S_tkg=64 (prefill),
    the fork shards computation over B*S_tkg positions, calling the same DMA-generating functions
    multiple times per layer with identical name strings → NCC_INKI016.

    Fix: replace `dma_name` in every loaded gpt_oss module's namespace with a wrapper that appends
    '_{n}' on the nth duplicate occurrence within this context.  The original bindings are restored
    on exit so decode kernel traces are unaffected.

    All 36 layers call this once each; each call gets a fresh duplicate counter because the DMA
    name scope 'PL{i}_' already makes inter-layer names unique (and reset_trace_state() clears
    the gpt_oss fork's _issued set at the start of each layer).
    """
    _GPT_OSS_MODULES = [
        "nkilib.models.gpt_oss.c128_giga_kernel.core.attention.attention_tkg",
        "nkilib.models.gpt_oss.c128_giga_kernel.core.attention.gen_mask_tkg",
        "nkilib.models.gpt_oss.c128_giga_kernel.core.output_projection.output_projection_tkg",
        "nkilib.models.gpt_oss.c128_giga_kernel.core.qkv.qkv_tkg",
        "nkilib.models.gpt_oss.c128_giga_kernel.core.subkernels.norm_tkg_utils",
        "nkilib.models.gpt_oss.c128_giga_kernel.core.subkernels.rmsnorm_mx_quantize_tkg",
        "nkilib.models.gpt_oss.c128_giga_kernel.experimental.gpt_oss.gpt_oss_decode_layer_dp_tp_ep",
        "nkilib.models.gpt_oss.c128_giga_kernel.experimental.trace_caches",
        "nkilib.models.gpt_oss.c128_giga_kernel.experimental.transformer.attention_block_tkg",
    ]

    # Count occurrences of each base name within this context.
    _name_counts: dict[str, int] = {}

    # Collect modules that have a local dma_name binding.
    _patched: list[tuple] = []  # (module, attr_name, original_value)
    for mod_path in _GPT_OSS_MODULES:
        mod = sys.modules.get(mod_path)
        if mod is None:
            continue
        orig = getattr(mod, "dma_name", None)
        if orig is None:
            continue

        def _make_dedup(orig_fn):
            def _dedup(name):
                n = _name_counts.get(name, 0) + 1
                _name_counts[name] = n
                return orig_fn(name if n == 1 else f"{name}_{n}")
            return _dedup

        mod.dma_name = _make_dedup(orig)
        _patched.append((mod, "dma_name", orig))

    # Patch _qkv_projection_H_column_tiled with the fixed SBUF reservation formula.
    # nkilib bug: original multiplies all dims (including partition dim) → 64x overcount for
    # S_tkg=64.  Vendored copy in qkv_tkg_prefill_patch.py uses shape[1:] only.  See
    # qkv_tkg.py lines 1565-1567 vs allocator.py alloc_stack:388 (charges shape[1:] only).
    # Only H-column-tiling is used for Qwen3-8B (H=4096 ≠ 3072, so use_I_column_tiling=False).
    _qkv_mod = sys.modules.get("nkilib.models.gpt_oss.c128_giga_kernel.core.qkv.qkv_tkg")
    if _qkv_mod is not None:
        _orig_proj = getattr(_qkv_mod, "_qkv_projection_H_column_tiled", None)
        if _orig_proj is not None:
            _qkv_mod._qkv_projection_H_column_tiled = make_patched_qkv_projection_H_column_tiled(_qkv_mod)
            _patched.append((_qkv_mod, "_qkv_projection_H_column_tiled", _orig_proj))

    try:
        yield
    finally:
        for mod, attr, orig in _patched:
            setattr(mod, attr, orig)

from engines.qwen3_8b.device import (
    C_PREFILL,
    EPS,
    HKV,
    NUM_PAGES,
    PAGE,
    SBUF_KIB,
    SBUF_KIB_PREFILL,
    SBUF_KIB_MLP_PREFILL,
    B,
    D,
    H,
    V,
)


@nki.jit
def prep(tokens, positions, embed, cos_table, sin_table):
    return gather(embed, 0, tokens), gather(cos_table, 0, positions), gather(sin_table, 0, positions)


@nki.jit
def prefill_prep(tokens, positions, embed, cos_table, sin_table):
    """Embedding + RoPE gather for C_PREFILL tokens.

    Outputs x0[C, H], cos[D//2, 1, C], sin[D//2, 1, C] in the layout the gpt_oss fork expects:
    result[j, 0, p] = cos_table[positions[p], j].  Uses dma_transpose (hwdge, 16-row blocks) to
    convert the row-gather output [C, D//2] to the frequency-major layout [D//2, 1, C].
    """
    C = C_PREFILL
    D_2 = D // 2

    x = gather(embed, 0, tokens)                    # [C, H]
    cos_flat = gather(cos_table, 0, positions)       # [C, D//2]
    sin_flat = gather(sin_table, 0, positions)       # [C, D//2]

    # Load [C, D//2] from HBM into SBUF for transpose.
    cos_sb = nl.ndarray((C, D_2), dtype=cos_flat.dtype, buffer=nl.sbuf)
    sin_sb = nl.ndarray((C, D_2), dtype=sin_flat.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=cos_sb, src=cos_flat)
    nisa.dma_copy(dst=sin_sb, src=sin_flat)

    # Transpose [C, D//2] -> [D//2, C] in SBUF using hwdge dma_transpose.
    # hwdge requires src.shape[0] in {1,2,4,8,16}; use blocks of 16 (C//16 blocks).
    cos_T = nl.ndarray((D_2, C), dtype=cos_flat.dtype, buffer=nl.sbuf)
    sin_T = nl.ndarray((D_2, C), dtype=sin_flat.dtype, buffer=nl.sbuf)
    for b in nl.static_range(C // 16):
        b_start = b * 16
        nisa.dma_transpose(dst=cos_T[:, nl.ds(b_start, 16)],
                           src=cos_sb[nl.ds(b_start, 16), :],
                           dge_mode=nisa.dge_mode.hwdge)
        nisa.dma_transpose(dst=sin_T[:, nl.ds(b_start, 16)],
                           src=sin_sb[nl.ds(b_start, 16), :],
                           dge_mode=nisa.dge_mode.hwdge)

    # Store transposed result to HBM in [D//2, 1, C] layout.
    cos_out = nl.ndarray((D_2, 1, C), dtype=cos_flat.dtype, buffer=nl.shared_hbm)
    sin_out = nl.ndarray((D_2, 1, C), dtype=sin_flat.dtype, buffer=nl.shared_hbm)
    nl.store(cos_out.reshape((D_2, C)), cos_T)
    nl.store(sin_out.reshape((D_2, C)), sin_T)

    return x, cos_out, sin_out


@nki.jit
def attn(x, pos_ids, cos, sin, block_tables, mask, ln1, wqkv, q_norm, k_norm, wo, k_cache, v_cache):
    none = A.QuantizationType.NONE
    a, k_new, v_new = A.attention_block_tkg(
        x.reshape((B, 1, H)), None, True, EPS, ln1,
        wqkv, None, none, None, None,
        True, EPS, q_norm, k_norm,
        cos.reshape((D // 2, B, 1)), sin.reshape((D // 2, B, 1)), True,
        False, EPS, None, None,
        False, block_tables, k_cache, v_cache, mask, None,
        False, None,
        wo, None, none, None, None, False,
        False,
        pos_ids=pos_ids,
    )
    return a, k_new, v_new


def kv_write(new, rows, cache, transposed):
    """cache[rows[g], :] = new head g (B=1). K arrives [D, B, HKV, 1], V [B, HKV, 1, D]."""
    t = nl.ndarray((HKV, D), dtype=cache.dtype, buffer=nl.sbuf)
    pattern = [[1, HKV], [HKV, D]] if transposed else [[D, HKV], [1, D]]
    nisa.dma_copy(dst=t, src=new.ap(pattern=pattern, offset=0))
    flat = cache.reshape((NUM_PAGES * HKV * PAGE, D))
    nisa.dma_copy(dst=flat.ap(pattern=[[D, HKV], [1, D]], offset=0, vector_offset=rows, indirect_dim=0), src=t)


def kv_write_prefill(k_new, v_new, kv_rows, k_cache, v_cache, C):
    """Write C new K/V tokens (all heads) to the paged KV cache.

    k_new: [D, B, HKV, C] @ HBM  (from GA.attention_block_tkg with update_cache=False, kv_heads>1)
    v_new: [B, HKV, C, D] @ HBM
    kv_rows: [B, HKV, C] uint32  (row index per (batch, head, position) in flat cache)
    Loops over C positions; each calls kv_write for one token (all HKV heads at once).
    """
    for c in nl.static_range(C):
        rows_c = nl.ndarray((HKV, 1), dtype=kv_rows.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=rows_c,
                      src=kv_rows[nl.ds(0, B), :, nl.ds(c, 1)].reshape((HKV, 1)))
        kv_write(k_new[:, :, :, nl.ds(c, 1)], rows_c, k_cache, transposed=True)
        kv_write(v_new[:, :, nl.ds(c, 1), :], rows_c, v_cache, transposed=False)


@nki.jit
def mlp(a, x, ln2, w_gate, w_up, w_down, k_new, v_new, kv_rows, k_cache, v_cache):
    mo, h2 = M.mlp(
        a, w_gate, w_up, w_down, ln2,
        fused_add_tensor=x.reshape((B, 1, H)), store_fused_add_result=True,
        normalization_type=M.NormType.RMS_NORM, eps=EPS,
    )
    h = nl.ndarray((B, H), dtype=x.dtype, buffer=nl.shared_hbm)
    nl.store(h, value=nl.add(nl.load(mo.reshape((B, H))), nl.load(h2.reshape((B, H)))))
    rows = nl.ndarray((HKV, 1), dtype=kv_rows.dtype, buffer=nl.sbuf)
    nisa.dma_copy(dst=rows, src=kv_rows.ap(pattern=[[1, HKV], [1, 1]], offset=0))
    kv_write(k_new, rows, k_cache, transposed=True)
    kv_write(v_new, rows, v_cache, transposed=False)
    return h, k_cache, v_cache


@nki.jit
def head(x, norm, lm_head):
    logits = Q.qkv(x.reshape((B, 1, H)), lm_head, fused_norm_type=Q.NormType.RMS_NORM,
                   gamma_norm_weights=norm, norm_eps=EPS)
    _vals, idx = cascaded_max(logits.reshape((B, V)))
    return idx


def decoder_layer(i, h, pos_ids, cos, sin, block_tables, mask, kv_rows,
                  ln1, wqkv, q_norm, k_norm, wo, ln2, w_gate, w_up, w_down, k_cache, v_cache):
    """Layer i of the all-layers kernel (inlined; see device.layers_source). Weights are slices of the
    stacked [L, ...] tensors; k_cache/v_cache are this layer's own tensors (indirect DMA into a slice
    of a stacked cache goes out of bounds on device). The new K/V token is written in-kernel.

    A DMA name scope and SBUF name prefixes keep the inlined sub-kernels' op names unique (the pattern
    of nkilib's gpt_oss giga kernel, whose attention_block_tkg fork names its DMAs). Attention and MLP
    each get an explicit-address SBUF manager over the same SBUF_KIB, used one after the other; the
    rest of SBUF is left to the compiler.
    """
    none = GA.QuantizationType.NONE
    # The fork memoizes block-table index tiles across layers (_ABT_CACHE and friends). Those tiles
    # live in SBUF, which the next layer's explicit-address managers overwrite, so a memo hit in
    # layer >= 1 reads garbage indices (out-of-bounds indirect DMA on device). Rebuild them per layer.
    reset_trace_state()
    set_dma_name_scope(f"L{i}_")
    sbm = SbufManager(0, SBUF_KIB * 1024)
    sbm.set_name_prefix(f"attn{i}_")
    a, _k, _v = GA.attention_block_tkg(  # _k, _v: the updated caches (aliases of the inputs)
        h.reshape((B, 1, H)), None, True, EPS, ln1[i],
        wqkv[i], None, none, None, None,
        True, EPS, q_norm[i], k_norm[i],
        cos.reshape((D // 2, B, 1)), sin.reshape((D // 2, B, 1)), True,
        False, EPS, None, None,
        False, block_tables, k_cache, v_cache, mask, None,
        True, kv_rows,  # per-(batch, head) row of the new token in the cache viewed as [nb*kv*blk, d]
        wo[i], None, none, None, None, False,
        False,
        pos_ids=pos_ids, sbm=sbm,
    )
    mlp_sbm = SbufManager(0, SBUF_KIB * 1024)
    mlp_sbm.set_name_prefix(f"mlp{i}_")
    mo, h2 = M.mlp(
        a.reshape((B, 1, H)), w_gate[i], w_up[i], w_down[i], ln2[i],
        fused_add_tensor=h.reshape((B, 1, H)), store_fused_add_result=True,
        normalization_type=M.NormType.RMS_NORM, eps=EPS, sbm=mlp_sbm,
    )
    hn = nl.ndarray((B, H), dtype=h.dtype, buffer=nl.hbm, name=f"h_L{i}")
    nl.store(hn, value=nl.add(nl.load(mo.reshape((B, H))), nl.load(h2.reshape((B, H)))))
    set_dma_name_scope(None)
    return hn


def store_out(h):
    out = nl.ndarray((B, H), dtype=h.dtype, buffer=nl.shared_hbm)
    nl.store(out, value=nl.load(h))
    return out


def prefill_decoder_layer(i, h, C, pos_ids, cos, sin, block_tables, mask, kv_rows,
                          ln1, wqkv, q_norm, k_norm, wo, ln2, w_gate, w_up, w_down, k_cache, v_cache):
    """Layer i of the prefill all-layers kernel: C tokens per step (S_tkg=C < 128).

    kv_rows: [B, HKV, C] head-major row indices in the flat cache.
    h:       [B * C, H] (C prefill tokens, flattened).
    cos/sin: [D//2, B, C].
    mask:    [C, B, HQ, C] causal.
    pos_ids: [B, C] float32.
    Returns: [B, C, H] (C updated hidden states).
    """
    none = GA.QuantizationType.NONE
    reset_trace_state()
    set_dma_name_scope(f"PL{i}_")
    # Use update_cache=False to avoid the gpt_oss fork's KV-write deinterleave code path, which:
    # - with auto-alloc (use_auto_alloc=True): generates duplicate DMA names for S_tkg=64
    # - with manual SbufManager(0, N) + update_cache=True: NCC_INLA001 / ValueError from simulator
    #   (kv_cache_update_idx tile placed at manager_end-4 regardless of tile size)
    # - with auto_alloc (create_auto_alloc_manager()): NCC_EGCA111 (allocator assigns
    #   non-overlapping SBUF to all 36 unrolled layers simultaneously, exhausting per-NC SBUF)
    # With update_cache=False, kv_cache_update_idx is never allocated, so the heap tile at
    # manager_end-4 is only rms_recip_sb (4 bytes/partition).  SBUF_KIB_PREFILL=200 gives
    # manager_end=204800 ≤ 212984 (hardware per-partition limit), so the heap tile fits.
    # Fixed address range lets NCC reuse the 200 KB window across all 36 layers (no NCC_EGCA111).
    # Manual SbufManager also sets is_auto_alloc()=False, disabling DMA batching, so
    # _rearrange_indices_for_batched_dma is not called and the context manager below is a no-op.
    sbm = SbufManager(0, SBUF_KIB_PREFILL * 1024)
    sbm.set_name_prefix(f"pattn{i}_")
    with _prefill_dma_dedup():
        a, k_new, v_new = GA.attention_block_tkg(
            h.reshape((B, C, H)), None, True, EPS, ln1[i],
            wqkv[i], None, none, None, None,
            True, EPS, q_norm[i], k_norm[i],
            cos.reshape((D // 2, B, C)), sin.reshape((D // 2, B, C)), True,
            False, EPS, None, None,
            False, block_tables, k_cache, v_cache, mask, None,
            False, None,  # update_cache=False; write cache externally via kv_write_prefill
            wo[i], None, none, None, None, False,
            False,
            pos_ids=pos_ids, sbm=sbm, S_tkg=C,
        )
    kv_write_prefill(k_new, v_new, kv_rows, k_cache, v_cache, C)
    mlp_sbm = SbufManager(0, SBUF_KIB_MLP_PREFILL * 1024)
    mlp_sbm.set_name_prefix(f"pmlp{i}_")
    mo, h2 = M.mlp(
        a.reshape((B, C, H)), w_gate[i], w_up[i], w_down[i], ln2[i],
        fused_add_tensor=h.reshape((B, C, H)), store_fused_add_result=True,
        normalization_type=M.NormType.RMS_NORM, eps=EPS, sbm=mlp_sbm,
    )
    hn = nl.ndarray((B * C, H), dtype=h.dtype, buffer=nl.hbm, name=f"ph_L{i}")
    nl.store(hn, value=nl.add(nl.load(mo.reshape((B * C, H))), nl.load(h2.reshape((B * C, H)))))
    set_dma_name_scope(None)
    return hn


def store_out_prefill_last(h, C):
    """Extract the last of C tokens from [B, C, H] and copy to shared HBM [B, H]."""
    out = nl.ndarray((B, H), dtype=h.dtype, buffer=nl.shared_hbm)
    nl.store(out, value=nl.load(h.reshape((B * C, H))[nl.ds(C - 1, 1), :].reshape((B, H))))
    return out
