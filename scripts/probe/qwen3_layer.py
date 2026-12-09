"""Qwen3-8B on trn2, one decoder layer per NEFF (TP1, B=1, decode).

Each decoder layer is two NEFFs built from nkilib kernels: attention_block_tkg
(rmsnorm, qkv, qk-norm, rope, paged GQA attention over the prior cache plus the
active token, o_proj) -> mlp (residual add, rmsnorm, SwiGLU) -> residual add.
Weights and the KV cache are NEFF inputs, so the Rust driver
(examples/qwen3_decode) loads the NEFF once per layer with that layer's
resident weights. update_cache=False (the in-kernel block KV write does not
compile with neuronxcc 2.29): the NEFF returns the new K/V tokens and the driver
writes them into the resident cache. Embedding and final norm + lm_head run on
the host here.

  python qwen3_layer.py compile                 # NKI_ARTIFACTS_DIR=... keeps kernel.neff
  python qwen3_layer.py export DIR --prompt ... # per-layer bf16 weights, per-step inputs, NumPy reference
  python qwen3_layer.py check DIR               # compare the driver's final hidden states
"""

import argparse
import glob
import json
import os

import ml_dtypes
import nki
import nki.language as nl
import numpy as np
from nkilib.core.mlp import mlp as M
from nkilib.experimental.transformer import attention_block_tkg as A

BF16 = ml_dtypes.bfloat16
H, HQ, HKV, D, F, V, LAYERS = 4096, 32, 8, 128, 12288, 151936, 36
EPS, THETA = 1e-6, 1e6
B, BLK, NB_SEQ = 1, 32, 4  # attention needs the table to cover a multiple of 128 tokens
NBLOCKS = NB_SEQ + 1  # block 0 is the scratch page
WEIGHTS = ["ln1", "wqkv", "q_norm", "k_norm", "wo", "ln2", "w_gate", "w_up", "w_down"]
STEP_INPUTS = ["x", "pos_ids", "cos", "sin", "block_tables", "mask"]


# One layer does not fit SBUF as a single kernel at F=12288 (NCC_EGCA111, no spilling), so each
# layer is two NEFFs: attention and MLP. Both bind the same per-layer resident tensors by name.
@nki.jit
def qwen3_attn(x, pos_ids, cos, sin, block_tables, mask, ln1, wqkv, q_norm, k_norm, wo, k_cache, v_cache):
    none = A.QuantizationType.NONE
    a, k_new, v_new = A.attention_block_tkg(
        x, None, True, EPS, ln1,
        wqkv, None, none, None, None,
        True, EPS, q_norm, k_norm,
        cos, sin, True,
        False, EPS, None, None,
        False, block_tables, k_cache, v_cache, mask, None,
        False, None,
        wo, None, none, None, None, False,
        False,
        pos_ids=pos_ids,
    )
    return a, k_new, v_new


@nki.jit
def qwen3_mlp(a, x, ln2, w_gate, w_up, w_down):
    """h = (x + a) + mlp(rmsnorm(x + a))."""
    mo, h2 = M.mlp(
        a, w_gate, w_up, w_down, ln2,
        fused_add_tensor=x, store_fused_add_result=True,
        normalization_type=M.NormType.RMS_NORM, eps=EPS,
    )
    h = nl.ndarray((B, H), dtype=x.dtype, buffer=nl.shared_hbm)
    nl.store(h, value=nl.add(nl.load(mo.reshape((B, H))), nl.load(h2.reshape((B, H)))))
    return h


def f32(t):
    return np.asarray(t, dtype=np.float32)


def rms(x, w):
    x = f32(x)
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * f32(w).reshape(-1)


def inv_freq():
    return THETA ** (-np.arange(0, D, 2, dtype=np.float32) / D)


def rope(x, pos):
    ang = float(pos) * inv_freq()
    c, s = np.cos(ang), np.sin(ang)
    x1, x2 = x[..., : D // 2], x[..., D // 2:]
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], -1)


def step_inputs(t, x):
    ang = float(t) * inv_freq()
    page = 1 + t // BLK
    pages = 1 + np.arange(NB_SEQ, dtype=np.int32)
    return {
        "x": np.asarray(x, BF16).reshape(B, 1, H),
        "pos_ids": np.full((B, 1), t, np.float32),
        "cos": np.cos(ang)[:, None, None].astype(BF16), "sin": np.sin(ang)[:, None, None].astype(BF16),
        # per-head tables, num_blocks*kv_heads addressing into the head-major cache
        "block_tables": (pages[None, None, :] * HKV + np.arange(HKV, dtype=np.int32)[None, :, None]).astype(np.int32),
        "mask": np.ones((1, B, HQ, 1), np.uint8),
    }, (page, t % BLK)


def compile_neff():
    z = {k: np.zeros(v.shape, v.dtype) for k, v in step_inputs(0, np.zeros(H))[0].items()}
    shapes = {"ln1": (1, H), "wqkv": (H, (HQ + 2 * HKV) * D), "q_norm": (1, D), "k_norm": (1, D),
              "wo": (HQ * D, H), "ln2": (1, H), "w_gate": (H, F), "w_up": (H, F), "w_down": (F, H)}
    for k, s in shapes.items():
        z[k] = np.zeros(s, BF16)
    z["k_cache"] = np.zeros((NBLOCKS, HKV, BLK, D), BF16)
    z["v_cache"] = np.zeros((NBLOCKS, HKV, BLK, D), BF16)
    execute = getattr(nki, "execute")  # noqa: B009  NKI 0.8 API
    part = os.environ.get("QWEN3_PART", "attn")
    if part == "attn":
        kernel, args = qwen3_attn, STEP_INPUTS + ["ln1", "wqkv", "q_norm", "k_norm", "wo", "k_cache", "v_cache"]
    else:
        z["a"] = np.zeros((B, 1, H), BF16)
        kernel, args = qwen3_mlp, ["a", "x", "ln2", "w_gate", "w_up", "w_down"]
    try:
        execute(kernel, *[z[k] for k in args])
    except ImportError as e:  # NKI's own runtime (nrtpy) is not in the image; the driver runs the NEFF
        neff = os.path.join(os.environ.get("NKI_ARTIFACTS_DIR", ""), "kernel.neff")
        if not os.path.exists(neff):
            raise
        print(f"compiled {part}: {neff} ({e.__cause__ or e})")


def load_hf(model_dir):
    import torch
    from safetensors.torch import load_file
    sd = {}
    for f in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        sd.update(load_file(f))
    return {k: v.to(torch.float32).numpy() for k, v in sd.items()}


def layer_weights(sd, i):
    p = f"model.layers.{i}."
    return {
        "ln1": sd[p + "input_layernorm.weight"][None],
        "wqkv": np.concatenate([sd[p + "self_attn.q_proj.weight"], sd[p + "self_attn.k_proj.weight"],
                                sd[p + "self_attn.v_proj.weight"]], 0).T,
        "q_norm": sd[p + "self_attn.q_norm.weight"][None], "k_norm": sd[p + "self_attn.k_norm.weight"][None],
        "wo": sd[p + "self_attn.o_proj.weight"].T, "ln2": sd[p + "post_attention_layernorm.weight"][None],
        "w_gate": sd[p + "mlp.gate_proj.weight"].T, "w_up": sd[p + "mlp.up_proj.weight"].T,
        "w_down": sd[p + "mlp.down_proj.weight"].T,
    }


def reference(sd, tokens):
    """NumPy fp32 forward over the prompt with a KV cache, bf16-rounded weights as on device.
    Layer-outer: every token passes layer i (causally) before layer i + 1."""
    hs = [f32(sd["model.embed_tokens.weight"][tok].astype(BF16)) for tok in tokens]
    for i in range(LAYERS):
        w = {k: f32(np.asarray(v).astype(BF16)) for k, v in layer_weights(sd, i).items()}
        ks, vs = [], []
        for t in range(len(tokens)):
            h = hs[t]
            n = rms(h, w["ln1"])
            qkv = n @ w["wqkv"]
            q = rope(rms(qkv[: HQ * D].reshape(HQ, D), w["q_norm"]), t)
            ks.append(rope(rms(qkv[HQ * D:(HQ + HKV) * D].reshape(HKV, D), w["k_norm"]), t))
            vs.append(qkv[(HQ + HKV) * D:].reshape(HKV, D))
            K, Vv = np.stack(ks, 1), np.stack(vs, 1)  # [HKV, t+1, D]
            att = np.empty((HQ, D), np.float32)
            for hh in range(HQ):
                g = hh // (HQ // HKV)
                sc = K[g] @ q[hh] / np.sqrt(D)
                p_ = np.exp(sc - sc.max())
                att[hh] = (p_ / p_.sum()) @ Vv[g]
            h2 = h + att.reshape(-1) @ w["wo"]
            x2 = rms(h2, w["ln2"])
            gt, up = x2 @ w["w_gate"], x2 @ w["w_up"]
            hs[t] = h2 + ((gt / (1 + np.exp(-gt))) * up) @ w["w_down"]
    return hs


def head(sd, h):
    lm = sd["lm_head.weight"] if "lm_head.weight" in sd else sd["model.embed_tokens.weight"]
    return rms(h, sd["model.norm.weight"]) @ f32(lm.astype(BF16)).T


def export(d, model_dir, tokens):
    sd = load_hf(model_dir)
    for i in range(LAYERS):
        os.makedirs(os.path.join(d, f"l{i}"), exist_ok=True)
        for k, v in layer_weights(sd, i).items():
            np.ascontiguousarray(v.astype(BF16)).tofile(os.path.join(d, f"l{i}", f"{k}.bin"))
    writes = []
    for t, tok in enumerate(tokens):
        sdir = os.path.join(d, f"step{t}")
        os.makedirs(sdir, exist_ok=True)
        inp, (page, off) = step_inputs(t, sd["model.embed_tokens.weight"][tok])
        for k, v in inp.items():
            np.ascontiguousarray(v).tofile(os.path.join(sdir, f"{k}.bin"))
        writes.append({"page": int(page), "off": int(off)})
    meta = {"tokens": tokens, "writes": writes, "layers": LAYERS, "hkv": HKV, "blk": BLK, "d": D, "h": H}
    with open(os.path.join(d, "meta.json"), "w") as fh:
        json.dump(meta, fh)
    print(f"exported {LAYERS} layers and {len(tokens)} steps to {d}; computing the NumPy reference ...")
    hs = reference(sd, tokens)
    np.save(os.path.join(d, "ref_hidden.npy"), np.stack(hs))
    np.save(os.path.join(d, "ref_logits_last.npy"), head(sd, hs[-1]))
    print("reference done")


def check(d, model_dir):
    ref_h = np.load(os.path.join(d, "ref_hidden.npy"))
    with open(os.path.join(d, "meta.json")) as fh:
        meta = json.load(fh)
    T = len(meta["tokens"])
    got = np.stack([f32(np.fromfile(os.path.join(d, f"h_final_{t}.bin"), BF16)) for t in range(T)])
    for t in range(T):
        e = np.abs(got[t] - ref_h[t]).max() / np.abs(ref_h[t]).max()
        cos_sim = float(got[t] @ ref_h[t] / np.linalg.norm(got[t]) / np.linalg.norm(ref_h[t]))
        print(f"step {t}: final hidden max rel err {e:.2e}, cosine {cos_sim:.6f}")
    sd = load_hf(model_dir)
    ref_l = np.load(os.path.join(d, "ref_logits_last.npy"))
    dev_l = head(sd, got[-1])
    top_r, top_d = np.argsort(-ref_l)[:5], np.argsort(-dev_l)[:5]
    e = np.abs(dev_l - ref_l).max() / np.abs(ref_l).max()
    print(f"last-token logits max rel err {e:.2e}")
    print(f"top-5 reference {top_r.tolist()} device {top_d.tolist()}")
    try:
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        print("prompt:", repr(tk.decode(meta["tokens"])))
        print("top-5 reference:", [tk.decode([int(i)]) for i in top_r])
        print("top-5 device:   ", [tk.decode([int(i)]) for i in top_d])
    except Exception as ex:  # noqa: BLE001  decoding is informational only
        print(f"(no tokenizer decode: {ex})")
    ok = top_r[0] == top_d[0] and e < 5e-2
    print("QWEN3 DEVICE PASSED" if ok else "QWEN3 DEVICE FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["compile", "export", "check"])
    ap.add_argument("dir", nargs="?")
    ap.add_argument("--model", default=os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-8B/snapshots"))
    ap.add_argument("--tokens", default="")
    a = ap.parse_args()
    model = a.model
    if os.path.basename(model) == "snapshots":
        model = max(glob.glob(os.path.join(model, "*")))
    if a.mode == "compile":
        compile_neff()
        return
    if a.mode == "export":
        if a.tokens:
            tokens = [int(t) for t in a.tokens.split(",")]
        else:
            from tokenizers import Tokenizer
            tokens = Tokenizer.from_file(os.path.join(model, "tokenizer.json")).encode(
                "The capital of France is").ids
        export(a.dir, model, tokens)
        return
    raise SystemExit(0 if check(a.dir, model) else 1)


if __name__ == "__main__":
    main()
