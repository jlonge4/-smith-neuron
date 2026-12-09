"""Toy Qwen3-style decode step built from nkilib kernels, end to end in one NEFF.

  embed (gather) -> L x [attention_block_tkg (rmsnorm, qkv, qk-norm, rope, paged KV write,
  attention, o_proj) -> mlp (residual add + rmsnorm + SwiGLU) -> residual add]
  -> rmsnorm + lm_head (qkv kernel as norm+linear) -> logits, argmax (cascaded_max)

Weights are stacked [L, ...] (NKI rejects Python-list kernel args); each layer
updates its slice of the stacked KV caches in place and the kernel returns the
caches, so NKI aliases them (in-place on device).

  python scripts/probe/toy_decode.py --simulate             # NKI simulator vs NumPy
  NKI_ARTIFACTS_DIR=~/usmith-probe/toy python scripts/probe/toy_decode.py --dump ~/usmith-probe/toy/io
      # compile kernel.neff and write inputs + expected outputs as raw files for nrt_run
"""

import argparse
import os

import ml_dtypes
import nki
import nki.language as nl
import numpy as np
from nkilib.core.max.cascaded_max import cascaded_max
from nkilib.core.mlp import mlp as M
from nkilib.core.qkv import qkv as Q
from nkilib.core.utils.allocator import create_auto_alloc_manager
from nkilib.experimental.misc.gather import gather
from nkilib.experimental.transformer import attention_block_tkg as A

BF16 = ml_dtypes.bfloat16
B, H, HQ, D, F, V = 4, 256, 2, 128, 512, 1024
L = int(os.environ.get("TOY_LAYERS", "2"))
BLK, NB_SEQ = 32, 4
NBLOCKS = int(os.environ.get("TOY_NBLOCKS", str(B * NB_SEQ + 1)))  # block 0 is the scratch page
EPS, THETA = 1e-6, 1e6
SLOTS = np.zeros(0, np.int64)


UPDATE = os.environ.get("TOY_UPDATE", "1") == "1"  # in-kernel KV write (else returns new K/V)
UNSTACKED = os.environ.get("TOY_UNSTACKED") == "1"  # L=1 only: pass the KV cache without the layer dim


def _layer(t, i):
    return t if UNSTACKED else t[i]


def _add(a, b):
    out = nl.ndarray(a.shape, dtype=a.dtype, buffer=nl.hbm)
    nl.store(out, value=nl.add(nl.load(a), nl.load(b)))
    return out


@nki.jit
def toy_decode(tokens, pos_ids, cos, sin, slots, block_tables, mask,
               embed, ln1, wqkv, q_norm, k_norm, wo, ln2, w_gate, w_up, w_down, norm, lm_head,
               k_cache, v_cache):
    none = A.QuantizationType.NONE
    h = gather(embed, 0, tokens)  # [B, H]
    for i in range(L):
        # nkilib names its buffers statically; a per-layer name prefix keeps them unique in one NEFF
        # (as nkilib's gpt_oss mega kernel does).
        sbm_attn = create_auto_alloc_manager()
        sbm_attn.set_name_prefix(f"attn{i}_")
        a, k_new, v_new = A.attention_block_tkg(
            h.reshape((B, 1, H)), None, True, EPS, ln1[i],
            wqkv[i], None, none, None, None,
            True, EPS, q_norm[i], k_norm[i],
            cos, sin, True,
            False, EPS, None, None,
            False, block_tables, _layer(k_cache, i), _layer(v_cache, i), mask, None,
            UPDATE, slots if UPDATE else None,
            wo[i], None, none, None, None, False,
            False,
            pos_ids=pos_ids, sbm=sbm_attn,
        )
        mo, h2 = M.mlp(
            a.reshape((B, 1, H)), w_gate[i], w_up[i], w_down[i], ln2[i],
            fused_add_tensor=h.reshape((B, 1, H)), store_fused_add_result=True,
            normalization_type=M.NormType.RMS_NORM, eps=EPS,
        )
        h = _add(mo.reshape((B, H)), h2.reshape((B, H)))
    logits = Q.qkv(h.reshape((B, 1, H)), lm_head, fused_norm_type=Q.NormType.RMS_NORM,
                   gamma_norm_weights=norm, norm_eps=EPS)
    logits = logits.reshape((B, V))
    _vals, idx = cascaded_max(logits)
    if not UPDATE:  # L=1 probe: the host writes these into the cache
        return logits, idx, k_new, v_new
    return logits, idx, k_cache, v_cache


# ------------------------------------------------------------------ inputs and reference

def f32(x):
    return np.asarray(x, dtype=np.float32)


def rms(x, w):
    x = f32(x)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * f32(w).reshape(-1)


def rope(x, pos):
    ang = np.asarray(pos, np.float32)[..., None] * THETA ** (-np.arange(0, D, 2, dtype=np.float32) / D)
    c, s = np.cos(ang), np.sin(ang)
    x1, x2 = x[..., : D // 2], x[..., D // 2:]
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], -1)


def make_inputs(seed=0):
    rng = np.random.default_rng(seed)

    def r(*shape, scale=0.1):
        return (rng.standard_normal(shape) * scale).astype(BF16)

    def gamma(*shape):
        return (1 + rng.standard_normal(shape) * 0.1).astype(BF16)

    pos = np.array([0, 5, 40, 127], np.int32)  # prior length per sequence (cache holds random prior K/V)
    table = (1 + np.arange(B * NB_SEQ, dtype=np.int32)).reshape(B, NB_SEQ)
    slot_dt = np.dtype(os.environ.get("TOY_SLOT_DTYPE", "uint32"))
    slots = np.array([table[b, pos[b] // BLK] * BLK + pos[b] % BLK for b in range(B)], slot_dt)[:, None]
    ang = pos[:, None].astype(np.float32) * THETA ** (-np.arange(0, D, 2, dtype=np.float32) / D)
    w = {
        "embed": r(V, H, scale=1.0), "ln1": gamma(L, 1, H), "wqkv": r(L, H, D * (HQ + 2)),
        "q_norm": gamma(L, 1, D), "k_norm": gamma(L, 1, D), "wo": r(L, HQ * D, H), "ln2": gamma(L, 1, H),
        "w_gate": r(L, H, F), "w_up": r(L, H, F), "w_down": r(L, F, H), "norm": gamma(1, H), "lm_head": r(H, V),
        "k_cache": r(L, NBLOCKS, BLK, D, scale=1.0), "v_cache": r(L, NBLOCKS, BLK, D, scale=1.0),
    }
    if UNSTACKED:
        w["k_cache"], w["v_cache"] = w["k_cache"][0], w["v_cache"][0]
    inp = {
        "tokens": np.array([3, 500, 77, 1023], np.int32),
        "pos_ids": pos[:, None].astype(np.float32),
        "cos": np.cos(ang).T[:, :, None].astype(BF16), "sin": np.sin(ang).T[:, :, None].astype(BF16),
        "slots": slots, "block_tables": table, "mask": np.ones((1, B, HQ, 1), np.uint8),
    }
    global SLOTS
    SLOTS = slots[:, 0].astype(np.int64)
    return inp, w, pos


ARG_ORDER = ["tokens", "pos_ids", "cos", "sin", "slots", "block_tables", "mask",
             "embed", "ln1", "wqkv", "q_norm", "k_norm", "wo", "ln2", "w_gate", "w_up", "w_down", "norm", "lm_head",
             "k_cache", "v_cache"]


def reference(inp, w, pos):
    h = f32(w["embed"])[inp["tokens"]]
    kc = f32(w["k_cache"]).reshape(L, NBLOCKS, BLK, D).copy()
    vc = f32(w["v_cache"]).reshape(L, NBLOCKS, BLK, D).copy()
    table, slots = inp["block_tables"], inp["slots"][:, 0]
    for i in range(L):
        n = rms(h, w["ln1"][i])
        qkv = n @ f32(w["wqkv"][i])
        q = rope(rms(qkv[:, : HQ * D].reshape(B, HQ, D), w["q_norm"][i]), pos[:, None])
        k = rope(rms(qkv[:, HQ * D:(HQ + 1) * D], w["k_norm"][i]), pos)
        v = qkv[:, (HQ + 1) * D:]
        kf, vf = kc[i].reshape(-1, D), vc[i].reshape(-1, D)
        kf[slots], vf[slots] = k, v
        att = np.empty((B, HQ * D), np.float32)
        for b in range(B):
            s = [table[b, p // BLK] * BLK + p % BLK for p in range(pos[b] + 1)]
            for hh in range(HQ):
                sc = kf[s] @ q[b, hh] / np.sqrt(D)
                p_ = np.exp(sc - sc.max())
                att[b, hh * D:(hh + 1) * D] = (p_ / p_.sum()) @ vf[s]
        h2 = h + att @ f32(w["wo"][i])
        x2 = rms(h2, w["ln2"][i])
        g, u = x2 @ f32(w["w_gate"][i]), x2 @ f32(w["w_up"][i])
        h = h2 + ((g / (1 + np.exp(-g))) * u) @ f32(w["w_down"][i])
    logits = rms(h, w["norm"]) @ f32(w["lm_head"])
    return logits, logits.argmax(-1).astype(np.int32), kc, vc


def compare(logits, idx, kc, vc, want):
    wl, wi, wk, wv = want
    err = np.abs(f32(logits) - wl).max() / np.abs(wl).max()
    got_idx = np.asarray(idx).reshape(-1).astype(np.int64)
    top2 = np.sort(wl, -1)[:, -2:]
    print(f"logits max rel err {err:.2e}")
    print(f"argmax kernel {got_idx.tolist()} reference {wi.tolist()} (top-2 margin {np.round(top2[:, 1] - top2[:, 0], 3).tolist()})")
    slots = SLOTS
    for i in range(L):
        for nm, got, ref in (("K", kc, wk), ("V", vc, wv)):
            g, r_ = f32(got)[i].reshape(-1, D), ref[i].reshape(-1, D)
            other = np.setdiff1d(np.arange(g.shape[0]), slots)
            print(f"layer {i} {nm}: written slots max abs err {np.abs(g[slots] - r_[slots]).max():.2e} "
                  f"(ref magnitude {np.abs(r_[slots]).max():.2f}), other slots {np.abs(g[other] - r_[other]).max():.2e}")
    return err < 5e-2 and got_idx.tolist() == wi.tolist()


def _raw(d, name, n):
    """Read an nrt_run output; dtype from its size (n elements)."""
    b = np.fromfile(os.path.join(d, f"out_{name}.bin"), np.uint8)
    per = b.size // n
    return b.view(BF16 if per == 2 else np.float32) if per in (2, 4) else b, per


def check_device(d, want):
    import json
    with open(os.path.join(d, "outputs.json")) as fh:
        outs = {o["name"]: o for o in json.load(fh)}
    print("device outputs:", {k: (v["size"], v["shape"]) for k, v in outs.items()})
    logits, _ = _raw(d, "output_0", B * V)
    idx_raw = np.fromfile(os.path.join(d, "out_output_1.bin"), np.uint8)
    as_u32, as_f32 = idx_raw.view(np.uint32), idx_raw.view(np.float32)
    idx = as_u32 if (as_u32 < V).all() else as_f32.astype(np.int64)
    if "k_cache" not in outs:  # update_cache=False: outputs are the new K/V tokens; check logits only
        wl, wi = want[0], want[1]
        err = np.abs(f32(logits).reshape(B, V) - wl).max() / np.abs(wl).max()
        print(f"logits max rel err {err:.2e}; argmax device {idx.reshape(-1).tolist()} reference {wi.tolist()}")
        ok = err < 5e-2 and idx.reshape(-1).tolist() == wi.tolist()
        print("TOY DEVICE PASSED" if ok else "TOY DEVICE FAILED")
        return ok
    kc, _ = _raw(d, "k_cache", L * NBLOCKS * BLK * D)
    vc, _ = _raw(d, "v_cache", L * NBLOCKS * BLK * D)
    ok = compare(logits.reshape(B, V), idx, kc.reshape(L, NBLOCKS, BLK, D), vc.reshape(L, NBLOCKS, BLK, D), want)
    print("TOY DEVICE PASSED" if ok else "TOY DEVICE FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--dump", help="directory for raw input/expected files (device run)")
    ap.add_argument("--check", help="directory with nrt_run outputs to compare with the reference")
    a = ap.parse_args()
    inp, w, pos = make_inputs()
    if a.check:
        raise SystemExit(0 if check_device(a.check, reference(inp, w, pos)) else 1)
    args = {**inp, **w}
    want = reference(inp, w, pos)
    if a.simulate:
        logits, idx, kc, vc = nki.simulate(toy_decode)(*[args[k].copy() for k in ARG_ORDER])
        ok = compare(logits, idx, f32(kc).reshape(L, NBLOCKS, BLK, D), f32(vc).reshape(L, NBLOCKS, BLK, D), want)
        print("TOY SIM PASSED" if ok else "TOY SIM FAILED")
        raise SystemExit(0 if ok else 1)
    try:
        execute = getattr(nki, "execute")  # noqa: B009  NKI 0.8 API; the local 0.7 wheel lacks it
        execute(toy_decode, *[args[k] for k in ARG_ORDER])
    except ImportError as e:  # NKI's own runtime (nrtpy) is not in the image; nrt_run executes the NEFF
        neff = os.path.join(os.environ.get("NKI_ARTIFACTS_DIR", ""), "kernel.neff")
        if not os.path.exists(neff):
            raise
        print(f"compiled {neff} ({e.__cause__ or e})")
    if a.dump:
        os.makedirs(a.dump, exist_ok=True)
        for k in ARG_ORDER:
            np.ascontiguousarray(args[k]).tofile(os.path.join(a.dump, f"{k}.bin"))
        wl, wi, wk, wv = want
        np.save(os.path.join(a.dump, "want_logits.npy"), wl)
        np.save(os.path.join(a.dump, "want_next.npy"), wi)
        np.save(os.path.join(a.dump, "want_k_cache.npy"), wk)
        np.save(os.path.join(a.dump, "want_v_cache.npy"), wv)
        print(f"wrote inputs and expected outputs to {a.dump}")


if __name__ == "__main__":
    main()
