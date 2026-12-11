"""TP4 prefill: all decoder layers for one C-token chunk (prefix 0) in one NEFF, at LNC1.

Per layer: qkv_cte (RMSNorm, BSD output, fused RoPE, qk-norm) -> split into head-major Q/K/V and write K/V
into the decode cache layout [page, head, slot, D] by indirect row DMA -> attention_cte (causal) ->
output_projection_cte -> all-reduce -> mlp_cte (fused residual add) -> all-reduce -> residual add.
nkilib intermediates stay in private HBM (`_private_shared_hbm`): at LNC1 a shared_hbm tensor is one buffer
for both cores of an HBM pair. Verified on device against NumPy for one layer at C=256 and C=1024
(rel err <= 0.0095, K/V cache <= 0.009, 3 identical runs, all ranks).

Chunked mode (`configure(..., prior=P)`, P > 0): the chunk starts at any position. Each layer gathers the
sequence's earlier K/V (up to P positions) from the paged cache into dense [HKV, P, D] buffers and passes them
to attention_cte as k_prior/v_prior with prior_used_len = chunk start. attention_cte's sequence-packing bounds
are not compatible with a prior, so chunks are back-padded (real rows first; pad rows write K/V to the scratch
page and are never attended by real rows under the causal mask) and the head reads row `last_row`.
"""

import os
from contextlib import contextmanager

import ml_dtypes
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
import nkilib.core.mlp.mlp_cte.basic.mlp_cte_basic as _mcb
import numpy as np
from nkilib.core.attention.attention_cte import attention_cte
from nkilib.core.max.cascaded_max import cascaded_max
from nkilib.core.mlp import mlp as M
from nkilib.core.output_projection.output_projection_cte import output_projection_cte
from nkilib.core.qkv.qkv import NormType, QKVOutputLayout
from nkilib.core.qkv.qkv import qkv as nk_qkv
from nkilib.core.utils.allocator import SbufManager
from nkilib.core.utils.common_types import QKNormConfig
from nkilib.experimental.misc.gather import gather

from engines.qwen3_8b.kernels.step import _private_shared_hbm

_LAYER = [""]
_orig_ndarray = nl.ndarray


def _scoped_ndarray(*a, **k):
    """Prefix named tensors with the current layer so repeated nkilib calls get unique op names."""
    if _LAYER[0] and k.get("name"):
        k["name"] = f"{_LAYER[0]}{k['name']}"
    return _orig_ndarray(*a, **k)


@contextmanager
def _prefill_trace_patches():
    """Trace-time adjustments to nkilib, undone on exit. mlp_cte sizes its SBUF for one bf16 identity, but
    attention_cte adds an f32 identity that the compiler places above it, past the end of SBUF; give mlp_cte
    1 KiB less. nl.ndarray gets the per-layer name prefix (CTE kernels create unprefixed SBUF managers)."""
    budget = _mcb.MAX_AVAILABLE_SBUF_SIZE
    _mcb.MAX_AVAILABLE_SBUF_SIZE = budget - 1024
    nl.ndarray = _scoped_ndarray  # ty: ignore[invalid-assignment]
    try:
        yield
    finally:
        _mcb.MAX_AVAILABLE_SBUF_SIZE = budget
        nl.ndarray = _orig_ndarray


TP = 4
H, D, EPS, PAGE = 4096, 128, 1e-6, 16
C = NL = HQ = HKV = F = TH = V = 0
NP, MAX_POS = 257, 2048  # KV-cache pages per rank and rope-table rows: must match the decode manifest
PRIOR = 0  # prior (cached-prefix) positions gathered per chunk; 0 = prefix-0 chunks with front padding


def configure(c: int, n_layers: int = 36, tp: int = TP, vocab: int = 151936, num_pages: int = 257,
              max_pos: int = 2048, prior: int = 0):
    """Set the chunk length, layer count, TP degree, vocab, cache/rope sizes and prior length the kernel is
    traced for (one per process)."""
    global C, NL, TP, HQ, HKV, F, TH, V, NP, MAX_POS, PRIOR
    assert prior % 128 == 0, "prior must be a multiple of 128"
    C, NL, TP, V, NP, MAX_POS, PRIOR = c, n_layers, tp, vocab, num_pages, max_pos, prior
    HQ, HKV, F = 32 // tp, 8 // tp, 12288 // tp
    TH = HQ + 2 * HKV


configure(
    int(os.environ.get("C", "1024")),
    int(os.environ.get("NL", "36")),
    int(os.environ.get("TP", "4")),
)


def priv(x, name):
    p = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.hbm, name=name)
    nisa.dma_copy(dst=p, src=x)
    return p


def all_reduce(x, group, name):
    s = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    ncc.all_reduce(srcs=[x], dsts=[s], replica_group=group, op=nl.add)
    return priv(s, name)


def split_qkv(i, qkv_out, kv_rows, k_cache, v_cache):
    src = qkv_out.reshape((C, TH * D))
    qh = nl.ndarray((HQ, C, D), dtype=qkv_out.dtype, buffer=nl.hbm, name=f"q_heads{i}")
    kh = nl.ndarray((HKV, C, D), dtype=qkv_out.dtype, buffer=nl.hbm, name=f"k_heads{i}")
    vh = nl.ndarray((HKV, C, D), dtype=qkv_out.dtype, buffer=nl.hbm, name=f"v_heads{i}")
    kf = k_cache.reshape((NP * HKV * PAGE, D))
    vf = v_cache.reshape((NP * HKV * PAGE, D))
    for t in range(C // 128):
        r0, r1 = t * 128, (t + 1) * 128
        for hq in range(HQ):
            # attention_cte's bounded (range_select) path needs scale 1.0, so Q carries 1/sqrt(D)
            qt = nl.load(src[r0:r1, hq * D : (hq + 1) * D])
            nl.store(qh[hq, r0:r1, 0:D], value=nl.multiply(qt, float(D**-0.5)))
        for g in range(HKV):
            rows = nl.ndarray((128, 1), dtype=kv_rows.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=rows,
                src=kv_rows.ap(pattern=[[HKV, 128], [1, 1]], offset=t * 128 * HKV + g),
            )
            for col, dst, flat in (
                ((HQ + g) * D, kh, kf),
                ((HQ + HKV + g) * D, vh, vf),
            ):
                tile = nl.ndarray((128, D), dtype=qkv_out.dtype, buffer=nl.sbuf)
                nisa.dma_copy(dst=tile, src=src[r0:r1, col : col + D])
                nisa.dma_copy(dst=dst[g, r0:r1, 0:D], src=tile)
                nisa.dma_copy(
                    dst=flat.ap(
                        pattern=[[D, 128], [1, D]],
                        offset=0,
                        vector_offset=rows,
                        indirect_dim=0,
                    ),
                    src=tile,
                )
    return qh, kh, vh


def gather_prior(i, prior_rows, k_cache, v_cache):
    """Dense [HKV, PRIOR, D] K and V of the sequence's earlier positions. prior_rows [HKV * PRIOR, 1] holds,
    head-major, the cache row (in the [NP * HKV * PAGE, D] view) of every prior position; positions at or past
    the chunk start point at the scratch page and are masked by prior_used_len."""
    kp = nl.ndarray((HKV, PRIOR, D), dtype=k_cache.dtype, buffer=nl.hbm, name=f"k_prior{i}")
    vp = nl.ndarray((HKV, PRIOR, D), dtype=v_cache.dtype, buffer=nl.hbm, name=f"v_prior{i}")
    kf = k_cache.reshape((NP * HKV * PAGE, D))
    vf = v_cache.reshape((NP * HKV * PAGE, D))
    for g in range(HKV):
        for t in range(PRIOR // 128):
            rows = nl.ndarray((128, 1), dtype=prior_rows.dtype, buffer=nl.sbuf)
            nisa.dma_copy(dst=rows, src=prior_rows.ap(pattern=[[1, 128], [1, 1]], offset=g * PRIOR + t * 128))
            for flat, dst in ((kf, kp), (vf, vp)):
                tile = nl.ndarray((128, D), dtype=flat.dtype, buffer=nl.sbuf)
                nisa.dma_copy(
                    dst=tile,
                    src=flat.ap(pattern=[[D, 128], [1, D]], offset=0, vector_offset=rows, indirect_dim=0),
                )
                nisa.dma_copy(dst=dst[g, t * 128 : (t + 1) * 128, 0:D], src=tile)
    return kp, vp


def layer(i, *a):
    _LAYER[0] = f"L{i}_"
    try:
        return _layer(i, *a)
    finally:
        _LAYER[0] = ""


def chunk_attention(i, hp, cp, sp, kv_rows, bounds, ln1, wqkv, q_norm, k_norm, wo, kc, vc, prior=None):
    """Attention block of layer i for the C chunk rows: qkv (RMSNorm, qk-norm, RoPE), K/V written to the
    cache at kv_rows, attention_cte (front-pad bounds, or the cached prefix when prior = (prior_rows,
    prior_len)), o_proj. Returns this rank's partial o_proj output."""
    qkv_out = nl.ndarray(
        (1, C, TH * D), dtype=hp.dtype, buffer=nl.hbm, name=f"qkv_out{i}"
    )
    with _private_shared_hbm():
        nk_qkv(
            hp,
            wqkv[i],
            output_layout=QKVOutputLayout.BSD,
            fused_norm_type=NormType.RMS_NORM,
            gamma_norm_weights=ln1[i],
            norm_eps=EPS,
            d_head=D,
            num_q_heads=HQ,
            num_kv_heads=HKV,
            qk_norm_pre_rope=QKNormConfig(
                q_norm=NormType.RMS_NORM, k_norm=NormType.RMS_NORM, eps=EPS
            ),
            qk_norm_pre_rope_q_gamma=q_norm[i],
            qk_norm_pre_rope_k_gamma=k_norm[i],
            fused_rope=True,
            cos_cache=cp,
            sin_cache=sp,
            output_hbm=qkv_out,
            sbm=SbufManager(0, 200 * 1024),
            use_auto_allocation=False,
        )
        if prior is not None:
            # gather before this chunk's K/V lands in the cache (valid prior rows never alias it anyway)
            kp, vp = gather_prior(i, prior[0], kc, vc)
        q, k, v = split_qkv(i, qkv_out, kv_rows, kc, vc)
        if prior is not None:
            attn = attention_cte(
                q=q,
                k=k,
                v=v,
                scale=1.0,
                causal_mask=True,
                k_prior=kp,
                v_prior=vp,
                prior_used_len=prior[1],
                tp_q=True,
                tp_k=True,
                tp_out=True,
                cache_softmax=False,
                softmax_dtype="float32",
            )
        else:
            attn = attention_cte(
                q=q,
                k=k,
                v=v,
                scale=1.0,
                causal_mask=True,
                tp_q=True,
                tp_k=True,
                tp_out=True,
                cache_softmax=False,
                softmax_dtype="float32",
                bound_min=bounds[0],
                bound_max=bounds[1],
            )
        o = output_projection_cte(attention=attn.reshape((1, HQ, D, C)), weight=wo[i])
        o = o[0] if isinstance(o, (list, tuple)) else o
    return o


def _layer(
    i,
    hp,
    cp,
    sp,
    kv_rows,
    bounds,
    ln1,
    wqkv,
    q_norm,
    k_norm,
    wo,
    ln2,
    w_gate,
    w_up,
    w_down,
    kc,
    vc,
    group,
    prior=None,
):
    o = chunk_attention(i, hp, cp, sp, kv_rows, bounds, ln1, wqkv, q_norm, k_norm, wo, kc, vc, prior)
    a_total = all_reduce(priv(o, f"o_priv{i}"), group, f"a_total{i}")
    sbm = SbufManager(0, 200 * 1024)
    sbm.set_name_prefix(f"mlp{i}_")
    with _private_shared_hbm():
        mo, h1 = M.mlp(
            a_total,
            w_gate[i],
            w_up[i],
            w_down[i],
            ln2[i],
            fused_add_tensor=hp,
            store_fused_add_result=True,
            normalization_type=M.NormType.RMS_NORM,
            eps=EPS,
            sbm=sbm,
        )
    mo_total = all_reduce(priv(mo, f"mo_priv{i}"), group, f"mo_total{i}")
    hn = nl.ndarray((1, C, H), dtype=hp.dtype, buffer=nl.hbm, name=f"h{i}")
    for ct in nl.affine_range(C // 128):
        for ht in nl.affine_range(H // 512):
            r, c = ct * 128, ht * 512
            nl.store(
                hn[0, r : r + 128, c : c + 512],
                value=nl.add(
                    nl.load(h1.reshape((1, C, H))[0, r : r + 128, c : c + 512]),
                    nl.load(mo_total[0, r : r + 128, c : c + 512]),
                ),
            )
    return hn


def attention_bounds(positions_f32):
    """Per-row KV range [i - pos_i, i + 1) for attention_cte, shape [HQ, C, 1] each. The engine front-pads a
    chunk (pad rows carry the chunk's first position), so real row i (position pos_i, chunk start 0) must skip
    the i - pos_i pad rows before it; pad rows attend only themselves."""
    lo = nl.ndarray((HQ, C, 1), dtype=nl.float32, buffer=nl.hbm, name="bound_min")
    hi = nl.ndarray((HQ, C, 1), dtype=nl.float32, buffer=nl.hbm, name="bound_max")
    for t in range(C // 128):
        r0, r1 = t * 128, (t + 1) * 128
        idx_i = nl.ndarray((128, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.iota(dst=idx_i, pattern=[[0, 1]], offset=r0, channel_multiplier=1)
        idx = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=idx, src=idx_i)
        pos = nl.ndarray((128, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=pos, src=positions_f32.ap(pattern=[[1, 128], [1, 1]], offset=r0)
        )
        lo_t = nl.subtract(idx, pos)
        hi_t = nl.add(idx, 1.0)
        for hq in range(HQ):
            nl.store(lo[hq, r0:r1, 0:1], value=lo_t)
            nl.store(hi[hq, r0:r1, 0:1], value=hi_t)
    return lo, hi


def embed_and_rope(tokens, positions, embed, cos_table, sin_table):
    """x [1, C, H] from the embedding table; cos/sin [1, C, D] with the half table repeated (HF rotate_half)."""
    with _private_shared_hbm():
        x = gather(embed, 0, tokens)
        ch = gather(cos_table, 0, positions)
        sh = gather(sin_table, 0, positions)
    xp = nl.ndarray((1, C, H), dtype=embed.dtype, buffer=nl.hbm, name="x_embed")
    nisa.dma_copy(dst=xp.reshape((C, H)), src=x.reshape((C, H)))
    out = []
    for half, name in ((ch, "cos_full"), (sh, "sin_full")):
        full = nl.ndarray((1, C, D), dtype=cos_table.dtype, buffer=nl.hbm, name=name)
        f2 = full.reshape((C, D))
        nisa.dma_copy(dst=f2[0:C, 0 : D // 2], src=half.reshape((C, D // 2)))
        nisa.dma_copy(dst=f2[0:C, D // 2 : D], src=half.reshape((C, D // 2)))
        out.append(full)
    return xp, out[0], out[1]


def last_row_head(h, norm, lm_head, last_row=None):
    """Greedy next token from the chunk's last real row: row C - 1 when the engine front-pads, row
    `last_row` [1, 1] (uint32) when it back-pads (chunked mode)."""
    xl = nl.ndarray((1, H), dtype=h.dtype, buffer=nl.hbm, name="head_x")
    if last_row is None:
        nisa.dma_copy(dst=xl, src=h.reshape((C, H))[C - 1 : C, 0:H])
    else:
        lr = nl.ndarray((1, 1), dtype=last_row.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=lr, src=last_row)
        row = nl.ndarray((1, H), dtype=h.dtype, buffer=nl.sbuf)
        nisa.dma_copy(
            dst=row,
            src=h.reshape((C, H)).ap(pattern=[[H, 1], [1, H]], offset=0, vector_offset=lr, indirect_dim=0),
        )
        nisa.dma_copy(dst=xl, src=row)
    with _private_shared_hbm():
        logits = nk_qkv(
            xl.reshape((1, 1, H)),
            lm_head,
            fused_norm_type=NormType.RMS_NORM,
            gamma_norm_weights=norm,
            norm_eps=EPS,
        )
        _vals, idx = cascaded_max(logits.reshape((1, V)))
    out = nl.ndarray(idx.shape, dtype=idx.dtype, buffer=nl.shared_hbm)
    nl.store(out, value=nl.load(idx))
    return out


def forward(
    tokens,
    positions,
    positions_f32,
    kv_rows,
    embed,
    cos_table,
    sin_table,
    norm,
    lm_head,
    ln1,
    wqkv,
    q_norm,
    k_norm,
    wo,
    ln2,
    w_gate,
    w_up,
    w_down,
    k_caches,
    v_caches,
    prior_rows=None,
    prior_len=None,
    last_row=None,
):
    """One prefill chunk through all layers; returns the next token. Caches are updated in place."""
    group = ncc.ReplicaGroup([list(range(TP))])  # ty: ignore[too-many-positional-arguments]
    h, cp, sp = embed_and_rope(tokens, positions, embed, cos_table, sin_table)
    prior = (prior_rows, prior_len) if PRIOR else None
    bounds = None if PRIOR else attention_bounds(positions_f32)
    with _prefill_trace_patches():
        for i in range(NL):
            h = layer(
                i,
                h,
                cp,
                sp,
                kv_rows,
                bounds,
                ln1,
                wqkv,
                q_norm,
                k_norm,
                wo,
                ln2,
                w_gate,
                w_up,
                w_down,
                k_caches[i],
                v_caches[i],
                group,
                prior,
            )
    return last_row_head(h, norm, lm_head, last_row if PRIOR else None)


ARGS = (
    "tokens",
    "positions",
    "positions_f32",
    "kv_rows",
    "embed",
    "cos_table",
    "sin_table",
    "norm",
    "lm_head",
    "ln1",
    "wqkv",
    "q_norm",
    "k_norm",
    "wo",
    "ln2",
    "w_gate",
    "w_up",
    "w_down",
)
PRIOR_ARGS = ("prior_rows", "prior_len", "last_row")  # chunked mode only


def prefill_source(c: int, n_layers: int, tp: int = TP, vocab: int = 151936, num_pages: int = 257,
                   max_pos: int = 2048, prior: int = 0) -> str:
    """Source of the prefill kernel for one bucket: each layer's KV cache is its own argument (k_cache_<i>,
    v_cache_<i>) so the engine binds the same resident caches as decode. Generated because NKI kernels take
    no variadic or list arguments."""
    caches = [f"{k}_{i}" for k in ("k_cache", "v_cache") for i in range(n_layers)]
    ks, vs = caches[:n_layers], caches[n_layers:]
    args = (*ARGS, *(PRIOR_ARGS if prior else ()))
    kw = "".join(f", {a}={a}" for a in (PRIOR_ARGS if prior else ()))
    return "\n".join(
        [
            "# AUTO-GENERATED by engines.qwen3_8b.kernels.prefill_tp4.prefill_source; do not edit.",
            "import nki",
            "from engines.qwen3_8b.kernels import prefill_tp4 as P",
            "",
            f"P.configure({c}, {n_layers}, {tp}, {vocab}, {num_pages}, {max_pos}, {prior})",
            "",
            "",
            "@nki.jit",
            f"def prefill({', '.join((*args, *caches))}):",
            f"    out = P.forward({', '.join(ARGS)}, [{', '.join(ks)}], [{', '.join(vs)}]{kw})",
            f"    return (out, {', '.join(caches)})",
            "",
        ]
    )


def example_args(c: int, n_layers: int, tp: int = TP, vocab: int = 151936, num_pages: int = 257,
                 max_pos: int = 2048, prior: int = 0):
    """Zero arrays in the prefill kernel's argument order (per-rank shapes), for compiling."""
    configure(c, n_layers, tp, vocab, num_pages, max_pos, prior)
    bf, z = ml_dtypes.bfloat16, np.zeros
    cache = z((NP, HKV, PAGE, D), bf)
    return (
        z(C, np.int32),
        z(C, np.int32),
        z(C, np.float32),
        z((C * HKV, 1), np.uint32),
        z((V, H), bf),
        z((MAX_POS, D // 2), bf),
        z((MAX_POS, D // 2), bf),
        z((1, H), bf),
        z((H, V), bf),
        z((NL, 1, H), bf),
        z((NL, H, TH * D), bf),
        z((NL, 1, D), bf),
        z((NL, 1, D), bf),
        z((NL, HQ * D, H), bf),
        z((NL, 1, H), bf),
        z((NL, H, F), bf),
        z((NL, H, F), bf),
        z((NL, F, H), bf),
        *((z((HKV * PRIOR, 1), np.uint32), z((1,), np.float32), z((1, 1), np.uint32)) if PRIOR else ()),
        *[cache.copy() for _ in range(2 * NL)],
    )
