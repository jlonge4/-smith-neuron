"""Qwen3-8B on device: the whole decode step as a chain of NEFFs built from nkilib kernels.

TP1, B=1, one NeuronCore at LNC1 (serve with NEURON_LOGICAL_NC_CONFIG=1). Two build modes, run by the
Rust `nrt` executor with activations passed between NEFFs in shared device buffers:

* ``mega`` (default), 3 NEFFs per step:
    prep   : embedding gather (tokens), RoPE cos/sin gather (positions)                 -> x0, cos, sin
    layers : all 36 decoder layers in one NEFF (stacked weights): rmsnorm, qkv, qk-norm, rope,
             paged GQA attention with the KV slot written in-kernel, o_proj, residual, rmsnorm,
             SwiGLU, residual. Uses the DMA-named attention_block_tkg fork from nkilib's gpt_oss
             giga kernel and per-layer name scopes (kernels/step.py:layers).            -> x1
    head   : final rmsnorm + lm_head (qkv kernel as norm + linear), argmax              -> next_tokens
* ``split``, 74 NEFFs per step: prep, 36 x {attention, MLP (+ KV write by indirect DMA)}, head.

  python -m engines.qwen3_8b.device build --model-path DIR -o build/qwen3_device [--mode split]
"""
from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

H, HQ, HKV, D, F, V, LAYERS = 4096, 32, 8, 128, 12288, 151936, 36
EPS, THETA = 1e-6, 1e6
B = 1
PAGE, MAX_PAGES, NUM_PAGES = 32, 64, 257  # 2048-token context; page 0 is the engine's scratch page
MAX_POS = PAGE * MAX_PAGES
SBUF_KIB = 200  # explicit SBUF manager size for attention and MLP inside the all-layers kernel
C_PREFILL = 64        # prefill chunk size (B * C < 128 = pmax, so qkv_tkg SBUF path is used)
SBUF_KIB_PREFILL = 200   # attention manager for prefill; must be < hardware SBUF per partition
# (trn2 partition SBUF = 212984 bytes ≈ 207 KiB; alloc_heap places tiles at manager_end-4, so
# manager_end = 200*1024 = 204800 <= 212984; same as decode SBUF_KIB=200 which is confirmed safe)
SBUF_KIB_MLP_PREFILL = 207  # MLP manager for prefill (C=64 uses more SBUF than decode C=1);
# 207*1024 = 212016 ≤ 212984 (hardware per-partition SBUF); heap tile at 212016-2 = 212014 < 212984
PARTS = {"split": ("prep", "attn", "mlp", "head"), "mega": ("prep", "layers", "head"),
         "mega_prefill": ("prep", "layers", "prefill_prep", "prefill_layers", "head")}
LAYER_WEIGHTS = ("ln1", "wqkv", "q_norm", "k_norm", "wo", "ln2", "w_gate", "w_up", "w_down")


def bf16():
    import ml_dtypes
    return ml_dtypes.bfloat16


def example_args(part):
    """Zero arrays with each kernel's argument shapes, in argument order (for compiling)."""
    bt, z = bf16(), np.zeros
    cache = z((NUM_PAGES, HKV, PAGE, D), bt)
    return {
        "prep": [z(B, np.int32), z(B, np.int32), z((V, H), bt), z((MAX_POS, D // 2), bt), z((MAX_POS, D // 2), bt)],
        "prefill_prep": [z(C_PREFILL, np.int32), z(C_PREFILL, np.int32), z((V, H), bt), z((MAX_POS, D // 2), bt), z((MAX_POS, D // 2), bt)],
        "attn": [z((B, H), bt), z((B, 1), np.float32), z((B, D // 2), bt), z((B, D // 2), bt),
                 z((B, HKV, MAX_PAGES), np.int32), z((1, B, HQ, 1), np.uint8), z((1, H), bt),
                 z((H, (HQ + 2 * HKV) * D), bt), z((1, D), bt), z((1, D), bt), z((HQ * D, H), bt), cache, cache.copy()],
        "mlp": [z((B, 1, H), bt), z((B, H), bt), z((1, H), bt), z((H, F), bt), z((H, F), bt), z((F, H), bt),
                z((D, B, HKV, 1), bt), z((B, HKV, 1, D), bt), z(B * HKV, np.int32), cache, cache.copy()],
        "head": [z((B, H), bt), z((1, H), bt), z((H, V), bt)],
        "layers": [z((B, H), bt), z((B, 1), np.float32), z((B, D // 2), bt), z((B, D // 2), bt),
                   z((B, HKV, MAX_PAGES), np.int32), z((1, B, HQ, 1), np.uint8), z((B * HKV, 1), np.uint32),
                   z((LAYERS, 1, H), bt), z((LAYERS, H, (HQ + 2 * HKV) * D), bt), z((LAYERS, 1, D), bt),
                   z((LAYERS, 1, D), bt), z((LAYERS, HQ * D, H), bt), z((LAYERS, 1, H), bt),
                   z((LAYERS, H, F), bt), z((LAYERS, H, F), bt), z((LAYERS, F, H), bt),
                   *[cache.copy() for _ in range(2 * LAYERS)]],
        # prefill: C tokens per step, kv_rows head-major [B, HKV, C], causal mask [C, B, HQ, C]
        "prefill_layers": [z((B * C_PREFILL, H), bt),
                           z((B, C_PREFILL), np.float32), z((D // 2, B, C_PREFILL), bt), z((D // 2, B, C_PREFILL), bt),
                           z((B, HKV, MAX_PAGES), np.int32), z((C_PREFILL, B, HQ, C_PREFILL), np.uint8),
                           z((B, HKV, C_PREFILL), np.uint32),
                           z((LAYERS, 1, H), bt), z((LAYERS, H, (HQ + 2 * HKV) * D), bt), z((LAYERS, 1, D), bt),
                           z((LAYERS, 1, D), bt), z((LAYERS, HQ * D, H), bt), z((LAYERS, 1, H), bt),
                           z((LAYERS, H, F), bt), z((LAYERS, H, F), bt), z((LAYERS, F, H), bt),
                           *[cache.copy() for _ in range(2 * LAYERS)]],
    }[part]


STEP_ARGS = ("x", "pos_ids", "cos", "sin", "block_tables", "mask", "kv_rows")


def layers_source(n_layers):
    """Source of the all-layers kernel: stacked weights, and each layer's KV cache as its own argument
    (k_cache_<i>, v_cache_<i>), returned so NKI updates them in place. Generated because the cache
    count is a signature property and NKI kernels take no variadic or list arguments."""
    caches = [f"{c}_{i}" for c in ("k_cache", "v_cache") for i in range(n_layers)]
    sig = ", ".join((*STEP_ARGS, *LAYER_WEIGHTS, *caches))
    body = [f"    h = decoder_layer({i}, h, {', '.join(STEP_ARGS[1:])}, {', '.join(LAYER_WEIGHTS)}, "
            f"k_cache_{i}, v_cache_{i})" for i in range(n_layers)]
    return "\n".join([
        "# AUTO-GENERATED by engines.qwen3_8b.device.layers_source; do not edit.",
        "import nki",
        "from engines.qwen3_8b.kernels.step import decoder_layer, store_out",
        "", "",
        "@nki.jit",
        f"def layers({sig}):",
        "    h = x",
        *body,
        f"    return (store_out(h), {', '.join(caches)})",
        "",
    ])


PREFILL_STEP_ARGS = ("x", "pos_ids", "cos", "sin", "block_tables", "mask", "kv_rows")


def prefill_layers_source(n_layers, c):
    """Source for the all-layers prefill kernel: C tokens per step (S_tkg=C).
    Processes all 36 layers in one NEFF and returns the last token's hidden state [B, H]."""
    caches = [f"{c_}_{i}" for c_ in ("k_cache", "v_cache") for i in range(n_layers)]
    sig = ", ".join((*PREFILL_STEP_ARGS, *LAYER_WEIGHTS, *caches))
    body = [f"    h = prefill_decoder_layer({i}, h, C, {', '.join(PREFILL_STEP_ARGS[1:])}, "
            f"{', '.join(LAYER_WEIGHTS)}, k_cache_{i}, v_cache_{i})" for i in range(n_layers)]
    return "\n".join([
        "# AUTO-GENERATED by engines.qwen3_8b.device.prefill_layers_source; do not edit.",
        f"C = {c}",
        "import nki",
        "from engines.qwen3_8b.kernels.step import prefill_decoder_layer, store_out_prefill_last",
        "", "",
        "@nki.jit",
        f"def prefill_layers({sig}):",
        "    h = x",
        *body,
        f"    return (store_out_prefill_last(h, C), {', '.join(caches)})",
        "",
    ])


def _kernel(part, out_dir):
    if part not in ("layers", "prefill_layers"):
        from .kernels import step
        return getattr(step, part)
    import importlib.util
    if part == "layers":
        src = Path(out_dir) / "layers_kernel.py"
        src.write_text(layers_source(LAYERS))
        mod_name = "qwen3_layers_kernel"
    else:
        src = Path(out_dir) / "prefill_layers_kernel.py"
        src.write_text(prefill_layers_source(LAYERS, C_PREFILL))
        mod_name = "qwen3_prefill_layers_kernel"
    spec = importlib.util.spec_from_file_location(mod_name, src)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {src}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fn_name = "prefill_layers" if part == "prefill_layers" else "layers"
    return getattr(mod, fn_name)


def compile_part(part, out_dir):
    """Compile one kernel to `out_dir/kernel.neff` (NKI_ARTIFACTS_DIR must be `out_dir`)."""
    import nki
    execute = getattr(nki, "execute")  # noqa: B009  NKI 0.8 API
    try:
        execute(_kernel(part, out_dir), *example_args(part))
    except ImportError as e:  # NKI's own runtime (nrtpy) is not in the image; the Rust executor runs the NEFF
        if not (Path(out_dir) / "kernel.neff").exists():
            raise
        print(f"compiled {part} ({e.__cause__ or e})")


# ------------------------------------------------------------------ weights and manifest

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


def global_weights(sd):
    ang = np.arange(MAX_POS, dtype=np.float32)[:, None] * THETA ** (-np.arange(0, D, 2, dtype=np.float32) / D)
    lm = sd["lm_head.weight"] if "lm_head.weight" in sd else sd["model.embed_tokens.weight"]
    # Causal prefill mask: [C, B, HQ, C], lower-triangular (token i attends to 0..i).
    causal = np.tril(np.ones((C_PREFILL, C_PREFILL), np.uint8))
    prefill_mask = np.broadcast_to(causal[:, None, None, :], (C_PREFILL, B, HQ, C_PREFILL)).copy()
    return {"embed": sd["model.embed_tokens.weight"], "cos_table": np.cos(ang), "sin_table": np.sin(ang),
            "mask": np.ones((1, B, HQ, 1), np.uint8),
            "prefill_mask": prefill_mask,
            "norm": sd["model.norm.weight"][None], "lm_head": lm.T}


def calls_mega():
    """prep -> all layers in one NEFF (stacked weights, in-kernel KV write) -> head."""
    return [{"neff": "prep", "bind": {"output_0": "x0", "output_1": "cos", "output_2": "sin"}},
            {"neff": "layers", "bind": {"x": "x0", "pos_ids": "positions_f32", "block_tables": "block_tables_hm",
                                        "output_0": "x1",
                                        **{f"{c}_{i}": f"l{i}.{c}" for i in range(LAYERS) for c in ("k_cache", "v_cache")}}},
            {"neff": "head", "bind": {"x": "x1", "output_0": "next_tokens"}}]


def calls_prefill_mega():
    """prefill_prep -> prefill_layers (all 36 layers, C tokens) -> head (last token only)."""
    return [{"neff": "prefill_prep", "bind": {"output_0": "px0", "output_1": "pcos", "output_2": "psin"}},
            {"neff": "prefill_layers",
             "bind": {"x": "px0", "pos_ids": "positions_f32",
                      "cos": "pcos", "sin": "psin",
                      "block_tables": "block_tables_hm",
                      "mask": "prefill_mask",
                      "kv_rows": "kv_rows",
                      "output_0": "x1",
                      **{f"{c}_{i}": f"l{i}.{c}" for i in range(LAYERS) for c in ("k_cache", "v_cache")}}},
            {"neff": "head", "bind": {"x": "x1", "output_0": "next_tokens"}}]


def calls():
    """Split mode: per layer an attention and an MLP NEFF (74 calls per step)."""
    out = [{"neff": "prep", "bind": {"output_0": "x0", "output_1": "cos", "output_2": "sin"}}]
    for i in range(LAYERS):
        xi, xo = f"x{i % 2}", f"x{(i + 1) % 2}"
        lw = {w: f"l{i}.{w}" for w in ("ln1", "wqkv", "q_norm", "k_norm", "wo", "ln2", "w_gate", "w_up", "w_down",
                                       "k_cache", "v_cache")}
        out.append({"neff": "attn", "bind": {**lw, "x": xi, "pos_ids": "positions_f32",
                                             "block_tables": "block_tables_hm",
                                             "output_0": "a", "output_1": "k_new", "output_2": "v_new"}})
        out.append({"neff": "mlp", "bind": {**lw, "x": xi, "output_0": xo}})
    out.append({"neff": "head", "bind": {"x": f"x{LAYERS % 2}", "output_0": "next_tokens"}})
    return out


def _eos(model_path):
    import json
    e = json.loads((Path(model_path) / "config.json").read_text()).get("eos_token_id")
    return e[0] if isinstance(e, list) else e


def build(model_path, out, reuse_neffs=False, mode="mega"):
    from usmith.runtime.export import export_staged
    out = Path(out)
    procs = []
    parts = PARTS[mode]
    for part in parts:  # each compile needs its own NKI_ARTIFACTS_DIR, so one process per kernel
        d = out / "neff" / part
        if reuse_neffs and (d / "kernel.neff").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        log = open(d / "compile.log", "w")  # noqa: SIM115  closed after the compile exits
        # LNC1: the kernels are written for one physical core (gather needs B divisible by the LNC degree)
        env = {**os.environ, "NKI_ARTIFACTS_DIR": str(d), "NEURON_LOGICAL_NC_CONFIG": "1"}
        procs.append((part, log, subprocess.Popen([sys.executable, "-m", "engines.qwen3_8b.device", "compile", part, str(d)],
                                                  env=env, stdout=log, stderr=subprocess.STDOUT)))
    print("exporting weights ...")
    sd = load_hf(model_path)
    weights = global_weights(sd)
    if mode in ("mega", "mega_prefill"):  # stacked [L, ...] in bf16, built layer by layer to bound host memory
        per = {w: [] for w in LAYER_WEIGHTS}
        for i in range(LAYERS):
            for k, v in layer_weights(sd, i).items():
                per[k].append(np.asarray(v).astype(bf16()))
        weights.update({k: np.stack(v) for k, v in per.items()})
        del per
    else:
        for i in range(LAYERS):
            weights.update({f"l{i}.{k}": v for k, v in layer_weights(sd, i).items()})
    state = {f"l{i}.{c}": ((NUM_PAGES, HKV, PAGE, D), "bf16") for i in range(LAYERS) for c in ("k_cache", "v_cache")}
    dtypes = {k: ("uint8" if k in ("mask", "prefill_mask") else "bf16") for k in weights}
    bad = []
    for part, log, p in procs:
        if p.wait() != 0 or not (out / "neff" / part / "kernel.neff").exists():
            bad.append(part)
        log.close()
    if bad:
        raise SystemExit(f"compile failed for {bad}; see {out}/neff/<part>/compile.log")
    decode_calls = calls_mega() if mode in ("mega", "mega_prefill") else calls()
    p_calls = calls_prefill_mega() if mode == "mega_prefill" else None
    m = export_staged(
        out, weights, dtypes, state,
        neffs={p: f"neff/{p}/kernel.neff" for p in parts}, calls=decode_calls,
        layout={"page_size": PAGE, "num_pages": NUM_PAGES, "max_pages_per_seq": MAX_PAGES},
        paged_kv={"heads": HKV, "page_size": PAGE}, vocab=V, eos_id=_eos(model_path),
        tokenizer=str(Path(model_path) / "tokenizer.json"),
        prefill_calls=p_calls,
    )
    n = len(m["programs"]["decode:1"]["calls"])
    print(f"wrote {out}/manifest.json ({mode}): {len(m['resident'])} resident tensors, {n} calls per decode step")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compile")
    c.add_argument("part", choices=sorted({p for ps in PARTS.values() for p in ps}))
    c.add_argument("out")
    b = sub.add_parser("build")
    b.add_argument("--model-path", required=True)
    b.add_argument("-o", "--out", required=True)
    b.add_argument("--mode", choices=sorted(PARTS), default="mega")
    b.add_argument("--reuse-neffs", action="store_true", help="keep existing out/neff/<part>/kernel.neff")
    a = ap.parse_args(argv)
    if a.cmd == "compile":
        compile_part(a.part, a.out)
    else:
        model = a.model_path
        if os.path.basename(model.rstrip("/")) == "snapshots":
            model = max(glob.glob(os.path.join(model, "*")))
        build(model, a.out, a.reuse_neffs, a.mode)


if __name__ == "__main__":
    main()
