"""Check nkilib kernels (the copy installed in the Neuron container) against
usmith's NumPy semantics in the NKI simulator, at toy shapes that meet the
kernels' constraints (H and head_dim multiples of 128).

Runs on the box (NKI 0.8 + nkilib in site-packages):

  NEURON_PLATFORM_TARGET_OVERRIDE=trn2 NEURON_LOGICAL_NC_CONFIG=2 python scripts/probe/nkilib_sim.py [names...]
"""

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


CHECKS = {"mlp": check_mlp, "gather": check_gather, "attn_decode": check_attn_decode}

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
