"""Check nkilib kernels (the copy installed in the Neuron container) against
usmith's NumPy semantics in the NKI simulator, at toy shapes that meet the
kernels' constraints (H and head_dim multiples of 128).

Runs on the box (NKI 0.8 + nkilib in site-packages):

  NEURON_PLATFORM_TARGET_OVERRIDE=trn2 NEURON_LOGICAL_NC_CONFIG=2 python scripts/probe/nkilib_sim.py [names...]
"""

import os
import sys

import ml_dtypes
import nki
import numpy as np

BF16 = ml_dtypes.bfloat16
RNG = np.random.default_rng(0)


def rand(*shape, scale=0.1):
    return (RNG.standard_normal(shape) * scale).astype(BF16)


def f32(x):
    return np.asarray(x, dtype=np.float32)


def rms(x, w, eps=1e-6):
    x = f32(x)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * f32(w)


def silu(x):
    return x / (1 + np.exp(-x))


def report(name, got, want, tol=3e-2):
    got, want = f32(got), f32(want)
    err = np.abs(got - want).max() / max(np.abs(want).max(), 1e-6)
    ok = err < tol
    print(f"{'ok  ' if ok else 'FAIL'} {name}: shape {got.shape}, max rel err {err:.2e}")
    return ok


def check_mlp() -> bool:
    from nkilib.core.mlp import mlp as M

    H, inter = 256, 512
    ok = True
    for label, (b, s) in {"tkg": (4, 1), "cte": (1, 128)}.items():
        x, res = rand(b, s, H), rand(b, s, H)
        nw = (1 + rand(1, H)).astype(BF16)
        g, u, d = rand(H, inter), rand(H, inter), rand(inter, H)
        outs = nki.simulate(M.mlp)(
            x, g, u, d, nw,
            fused_add_tensor=res, store_fused_add_result=True,
            normalization_type=M.NormType.RMS_NORM,
        )
        h = f32(x) + f32(res)
        n = rms(h, nw)
        want = (silu(n @ f32(g)) * (n @ f32(u))) @ f32(d)
        print(f"     mlp {label}: returned {len(outs)} tensor(s), shapes {[np.shape(o) for o in outs]}")
        ok &= report(f"mlp {label} out", outs[0], want)
        if len(outs) > 1:
            ok &= report(f"mlp {label} fused add", outs[1], h)
    return ok


def check_gather() -> bool:
    from nkilib.experimental.misc.gather import gather

    table = rand(1024, 256)
    idx = np.array([5, 0, 1023, 77], dtype=np.int32)
    out = nki.simulate(gather)(table, 0, idx)
    return report("gather (embed)", out, f32(table)[idx], tol=1e-6)


def rope(x, pos, theta=1e6):
    """Rotate-half RoPE (Qwen3); x [..., d], pos broadcastable to x[..., 0]."""
    d = x.shape[-1]
    ang = np.asarray(pos, np.float32)[..., None] * theta ** (-np.arange(0, d, 2, dtype=np.float32) / d)
    c, s = np.cos(ang), np.sin(ang)
    x1, x2 = x[..., : d // 2], x[..., d // 2:]
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], -1)


def check_attn_decode() -> bool:
    """attention_block_tkg, block KV, one KV head per rank (Qwen3-8B at TP8; toy GQA 2:1)."""
    from nkilib.experimental.transformer import attention_block_tkg as A

    B, H, hq, d, blk, nb_seq = 4, 256, 2, 128, 32, 4
    nblocks = B * nb_seq + 1                      # block 0 unused (usmith scratch page)
    pos = np.array([0, 5, 40, 127], np.int32)      # prior length per sequence
    x, gx = rand(B, 1, H), (1 + rand(1, H)).astype(BF16)
    wqkv, wo = rand(H, d * (hq + 2)), rand(hq * d, H)
    gq, gk = (1 + rand(1, d)).astype(BF16), (1 + rand(1, d)).astype(BF16)
    kc, vc = rand(nblocks, blk, d, scale=1.0), rand(nblocks, blk, d, scale=1.0)
    table = (1 + np.arange(B * nb_seq, dtype=np.int32)).reshape(B, nb_seq)
    slot = np.array([table[b, pos[b] // blk] * blk + pos[b] % blk for b in range(B)], np.uint32)[:, None]
    ang = pos[:, None].astype(np.float32) * 1e6 ** (-np.arange(0, d, 2, dtype=np.float32) / d)  # [B, d/2]
    cos, sin = np.cos(ang).T[:, :, None].astype(BF16), np.sin(ang).T[:, :, None].astype(BF16)  # [d/2, B, 1]
    mask = np.ones((1, B, hq, 1), np.uint8)
    none = A.QuantizationType.NONE
    out, k_out, v_out = nki.simulate(A.attention_block_tkg)(
        x, None, True, 1e-6, gx,
        wqkv, None, none, None, None,
        True, 1e-6, gq, gk,
        cos, sin, True,
        False, 1e-6, None, None,
        False, table, kc.copy(), vc.copy(), mask, None,
        True, slot,
        wo, None, none, None, None, False,
        False,
        pos_ids=pos[:, None].astype(np.float32),  # nkilib takes positions as float32
    )
    # reference
    n = rms(x[:, 0], gx)                                     # [B, H]
    qkv = n @ f32(wqkv)
    q = qkv[:, : hq * d].reshape(B, hq, d)
    k, v = qkv[:, hq * d: (hq + 1) * d], qkv[:, (hq + 1) * d:]
    q = rope(rms(q, gq), pos[:, None])
    k = rope(rms(k, gk), pos)
    want = np.zeros((B, H), np.float32)
    kcf, vcf = f32(kc).reshape(-1, d), f32(vc).reshape(-1, d)
    for b in range(B):
        slots = [table[b, p // blk] * blk + p % blk for p in range(pos[b])]
        K = np.concatenate([kcf[slots], k[b][None]])         # prior + active
        V = np.concatenate([vcf[slots], v[b][None]])
        att = np.empty((hq, d), np.float32)
        for h in range(hq):
            sc = K @ q[b, h] / np.sqrt(d)
            p = np.exp(sc - sc.max())
            att[h] = (p / p.sum()) @ V
        want[b] = att.reshape(-1) @ f32(wo)
    ok = report("attn_decode out", np.reshape(out, (B, H)), want, tol=5e-2)
    kw = f32(k_out).reshape(-1, d)[slot[:, 0]]
    vw = f32(v_out).reshape(-1, d)[slot[:, 0]]
    ok &= report("attn_decode K written", kw, k, tol=5e-2)
    ok &= report("attn_decode V written", vw, v, tol=5e-2)
    return ok


def check_prefill() -> bool:
    """Chunked prefill with a cached prefix: qkv (rmsnorm, qkv, qk-norm, rope, paged KV write)
    then attention_segmented_cte over prefix + chunk. One KV head per rank."""
    from nkilib.core.attention.attention_segmented_cte import attention_segmented_cte
    from nkilib.core.qkv import qkv as Q
    from nkilib.core.utils.common_types import QKNormConfig

    H, hq, d, blk, S = 256, 2, 128, 32, 128
    prior = int(os.environ.get("PRIOR", "64"))
    pt_dtype = np.dtype(os.environ.get("PRIOR_DTYPE", "float32"))
    nb_seq = (prior + S) // blk
    nblocks = nb_seq + 1
    x, gx = rand(1, S, H), (1 + rand(1, H)).astype(BF16)
    wqkv = rand(H, d * (hq + 2))
    gq, gk = (1 + rand(1, d)).astype(BF16), (1 + rand(1, d)).astype(BF16)
    kc, vc = rand(nblocks, blk, d, scale=1.0), rand(nblocks, blk, d, scale=1.0)
    kc0 = kc.copy()
    table = (1 + np.arange(nb_seq, dtype=np.int32))[None]           # [1, nb_seq]
    pos = prior + np.arange(S)
    slots = (table[0, pos // blk] * blk + pos % blk).astype(np.int32)
    ang = pos[:, None].astype(np.float32) * 1e6 ** (-np.arange(0, d, 2, dtype=np.float32) / d)
    cos = np.concatenate([np.cos(ang)] * 2, -1)[None].astype(BF16)  # [1, S, d]
    sin = np.concatenate([np.sin(ang)] * 2, -1)[None].astype(BF16)
    q_out = nki.simulate(Q.qkv)(
        x, wqkv, output_layout=Q.QKVOutputLayout.BNSd,
        fused_norm_type=Q.NormType.RMS_NORM, gamma_norm_weights=gx, norm_eps=1e-6,
        fused_rope=True, cos_cache=cos, sin_cache=sin, d_head=d, num_q_heads=hq, num_kv_heads=1,
        k_cache=kc, v_cache=vc, use_block_kv=True, block_size=blk, slot_mapping=slots,
        qk_norm_pre_rope=QKNormConfig(q_norm=Q.NormType.RMS_NORM, k_norm=Q.NormType.RMS_NORM, eps=1e-6),
        qk_norm_pre_rope_q_gamma=gq, qk_norm_pre_rope_k_gamma=gk,
    )
    if isinstance(q_out, (tuple, list)):
        print(f"     qkv returned {len(q_out)} tensors, shapes {[np.shape(t) for t in q_out]}")
        q_out, kc, vc = q_out[0], q_out[1].reshape(kc.shape), q_out[2].reshape(vc.shape)
    else:
        print(f"     qkv returned shape {np.shape(q_out)}; cache mutated: {not np.array_equal(f32(kc), f32(kc0))}")
    # reference
    n = rms(x[0], gx)
    qkv_ = n @ f32(wqkv)
    q = rope(rms(qkv_[:, : hq * d].reshape(S, hq, d), gq), pos[:, None])  # [S, hq, d]
    k = rope(rms(qkv_[:, hq * d: (hq + 1) * d], gk), pos)
    v = qkv_[:, (hq + 1) * d:]
    ok = report("prefill q", np.reshape(q_out, (hq, S, d)), q.transpose(1, 0, 2), tol=5e-2)
    ok &= report("prefill K written", f32(kc).reshape(-1, d)[slots], k, tol=5e-2)
    ok &= report("prefill V written", f32(vc).reshape(-1, d)[slots], v, tol=5e-2)
    if not ok:
        return False

    print(f"     qkv output dtypes: q {np.asarray(q_out).dtype}, k_cache {np.asarray(kc).dtype}")
    kcache = np.asarray(kc).astype(BF16).reshape(nblocks, 1, blk, d)
    vcache = np.asarray(vc).astype(BF16).reshape(nblocks, 1, blk, d)
    # The kernel reads up to one segment past the real blocks (nkilib's tests pad the table too).
    padded = np.zeros((1, nb_seq + S // blk), np.int32)
    padded[:, :nb_seq] = table
    out = nki.simulate(attention_segmented_cte)(
        np.asarray(q_out).astype(BF16).reshape(hq, S, d), kcache, vcache, padded, np.array([[prior]], pt_dtype),
        blk, S, scale=float(1 / np.sqrt(d)), num_q_heads=hq,  # prior_seg_size = S (nkilib tests use the chunk length)
    )
    print(f"     attention_segmented_cte returned shape {np.shape(out)}")
    kf, vf = f32(kc).reshape(-1, d), f32(vc).reshape(-1, d)
    all_slots = table[0, np.arange(prior + S) // blk] * blk + np.arange(prior + S) % blk
    K, V = kf[all_slots], vf[all_slots]
    want = np.empty((hq, S, d), np.float32)
    for h in range(hq):
        sc = q[:, h] @ K.T / np.sqrt(d)                                    # [S, prior+S]
        sc[np.arange(S)[:, None] + prior < np.arange(prior + S)[None]] = -np.inf
        p = np.exp(sc - sc.max(-1, keepdims=True))
        want[h] = (p / p.sum(-1, keepdims=True)) @ V
    got = f32(out).reshape(hq, S, d)  # tp_out=False: [B*hq, S, d]
    print(f"     nan: kernel {int(np.isnan(got).sum())}, reference {int(np.isnan(want).sum())}; "
          f"kernel nan rows (h, s): {sorted({(int(h), int(t)) for h, t, _ in np.argwhere(np.isnan(got))})[:6]}")
    import torch
    from nkilib.core.attention.attention_segmented_cte_torch import (
        attention_segmented_cte_torch_ref,
    )
    tref = attention_segmented_cte_torch_ref(
        torch.tensor(f32(q_out).reshape(hq, S, d)), torch.tensor(f32(kcache)), torch.tensor(f32(vcache)),
        torch.tensor(padded), torch.tensor(np.array([[prior]], np.int32)), blk, S, scale=float(1 / np.sqrt(d)), num_q_heads=hq,
    ).numpy()
    report("     kernel vs nkilib torch ref (same inputs)", got, tref, tol=5e-2)
    report("     numpy ref vs nkilib torch ref", want, tref, tol=5e-2)
    for h in range(hq):
        e = np.abs(got[h] - want[h]).max() / np.abs(want[h]).max()
        print(f"     head {h}: max rel err {e:.2e}")
    return ok & report("prefill attention", got, want, tol=5e-2)


def check_segcte() -> bool:
    """attention_segmented_cte vs nkilib's own torch reference, varying one setting at a time
    (FIRST_BLOCK: 0 like nkilib's tests or 1 like usmith's scratch page 0; SCALE)."""
    import torch
    from nkilib.core.attention.attention_segmented_cte import attention_segmented_cte
    from nkilib.core.attention.attention_segmented_cte_torch import (
        attention_segmented_cte_torch_ref,
    )

    hq, d, S = 2, 128, 128
    blk = int(os.environ.get("BLK", "32"))
    prior = int(os.environ.get("PRIOR", "0"))
    first = int(os.environ.get("FIRST_BLOCK", "0"))
    scale = float(os.environ.get("SCALE", "1.0"))
    nreal = (prior + S) // blk
    q = rand(hq, S, d, scale=1.0)
    kc, vc = rand(first + nreal, 1, blk, d, scale=1.0), rand(first + nreal, 1, blk, d, scale=1.0)
    pad = int(os.environ.get("PAD", "0"))  # extra zero entries after the real blocks
    table = np.zeros((1, nreal + pad), np.int32)
    table[0, :nreal] = first + np.arange(nreal, dtype=np.int32)
    pt = np.array([[prior]], np.int32)
    out = nki.simulate(attention_segmented_cte)(q, kc, vc, table, pt, blk, S, scale=scale, num_q_heads=hq)
    want = attention_segmented_cte_torch_ref(
        torch.tensor(f32(q)), torch.tensor(f32(kc)), torch.tensor(f32(vc)), torch.tensor(table),
        torch.tensor(pt), blk, S, scale=scale, num_q_heads=hq,
    ).numpy()
    return report(f"segcte prior={prior} blk={blk} first_block={first} scale={scale} pad={pad}", out, want, tol=5e-2)


CHECKS = {"segcte": check_segcte, "mlp": check_mlp, "gather": check_gather, "attn_decode": check_attn_decode, "prefill": check_prefill}

if __name__ == "__main__":
    names = sys.argv[1:] or list(CHECKS)
    results = {}
    for n in names:
        try:
            results[n] = CHECKS[n]()
        except Exception as e:  # noqa: BLE001  report every kernel, not just the first failure
            print(f"FAIL {n}: {type(e).__name__}: {e}")
            results[n] = False
    print("SUMMARY", {k: "ok" if v else "FAIL" for k, v in results.items()})
    sys.exit(0 if all(results.values()) else 1)
