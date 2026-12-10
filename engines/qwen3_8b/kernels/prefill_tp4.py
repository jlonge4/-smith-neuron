"""TP4 prefill: all decoder layers for one C-token chunk (prefix 0) in one NEFF, at LNC1.

Per layer: qkv_cte (RMSNorm, BSD output, fused RoPE, qk-norm) -> split into head-major Q/K/V and write K/V
into the decode cache layout [page, head, slot, D] by indirect row DMA -> attention_cte (causal) ->
output_projection_cte -> all-reduce -> mlp_cte (fused residual add) -> all-reduce -> residual add.
nkilib intermediates stay in private HBM (`_private_shared_hbm`): at LNC1 a shared_hbm tensor is one buffer
for both cores of an HBM pair. Verified on device against NumPy for one layer at C=256 and C=1024
(rel err <= 0.0095, K/V cache <= 0.009, 3 identical runs, all ranks).
"""

import os
from contextlib import contextmanager

import ml_dtypes
import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
import nkilib.core.mlp.mlp_cte.basic.mlp_cte_basic as _mcb
import numpy as np
from nkilib.core.attention.attention_cte import attention_cte
from nkilib.core.mlp import mlp as M
from nkilib.core.output_projection.output_projection_cte import output_projection_cte
from nkilib.core.qkv.qkv import NormType, QKVOutputLayout
from nkilib.core.qkv.qkv import qkv as nk_qkv
from nkilib.core.utils.allocator import SbufManager
from nkilib.core.utils.common_types import QKNormConfig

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
    nl.ndarray = _scoped_ndarray
    try:
        yield
    finally:
        _mcb.MAX_AVAILABLE_SBUF_SIZE = budget
        nl.ndarray = _orig_ndarray


C, NL = int(os.environ.get("C", "1024")), int(os.environ.get("NL", "36"))
H, HQ, HKV, D, F, EPS, PAGE, NP, TP = 4096, 8, 2, 128, 3072, 1e-6, 16, 257, 4
TH = HQ + 2 * HKV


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
            nisa.dma_copy(dst=qh[hq, r0:r1, 0:D], src=src[r0:r1, hq * D : (hq + 1) * D])
        for g in range(HKV):
            rows = nl.ndarray((128, 1), dtype=kv_rows.dtype, buffer=nl.sbuf)
            nisa.dma_copy(
                dst=rows,
                src=kv_rows.ap(pattern=[[1, 128], [1, 1]], offset=g * C + t * 128),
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


def layer(i, *a):
    _LAYER[0] = f"L{i}_"
    try:
        return _layer(i, *a)
    finally:
        _LAYER[0] = ""


def _layer(
    i,
    hp,
    cp,
    sp,
    kv_rows,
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
):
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
        q, k, v = split_qkv(i, qkv_out, kv_rows, kc, vc)
        attn = attention_cte(
            q=q,
            k=k,
            v=v,
            scale=float(D**-0.5),
            causal_mask=True,
            tp_q=True,
            tp_k=True,
            tp_out=True,
            cache_softmax=False,
            softmax_dtype="float32",
        )
        o = output_projection_cte(attention=attn.reshape((1, HQ, D, C)), weight=wo[i])
        o = o[0] if isinstance(o, (list, tuple)) else o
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


@nki.jit
def prefill_layers_tp4(
    x,
    cos,
    sin,
    kv_rows,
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
):
    group = ncc.ReplicaGroup([list(range(TP))])
    h, cp, sp = priv(x, "h_in"), priv(cos, "cp"), priv(sin, "sp")
    with _prefill_trace_patches():
        for i in range(NL):
            h = layer(
                i,
                h,
                cp,
                sp,
                kv_rows,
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
            )
    out = nl.ndarray((1, C, H), dtype=x.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=out, src=h)
    return out, k_caches, v_caches


if __name__ == "__main__":
    bf, z = ml_dtypes.bfloat16, np.zeros
    cache = z((NL, NP, HKV, PAGE, D), bf)
    args = (
        z((1, C, H), bf),
        z((1, C, D), bf),
        z((1, C, D), bf),
        z((HKV * C, 1), np.uint32),
        z((NL, 1, H), bf),
        z((NL, H, TH * D), bf),
        z((NL, 1, D), bf),
        z((NL, 1, D), bf),
        z((NL, HQ * D, H), bf),
        z((NL, 1, H), bf),
        z((NL, H, F), bf),
        z((NL, H, F), bf),
        z((NL, F, H), bf),
        cache,
        cache.copy(),
    )
    try:
        nki.multi_rank_execute(
            prefill_layers_tp4,
            world_size=TP,
            per_rank_inputs=[(args, {}) for _ in range(TP)],
        )
    except ImportError as e:
        print("compiled", e)
