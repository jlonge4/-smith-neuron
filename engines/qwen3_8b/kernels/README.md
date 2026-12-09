# NKI kernels for the Qwen3-8B engine

This folder is empty on purpose. The agents write every kernel here, starting in Phase 0 of
`campaigns/qwen3-8b-latency` (see `methodology/KERNELS.md`).

The v0 program needs one NKI kernel per reference op. For each, the specialized shapes at TP4 are:

| kernel | reference (`usmith/kernels/reference.py`) | decode B=1 shapes per rank | starting point |
|---|---|---|---|
| `embed` | row gather | tokens[B] -> [B, 4096] from [151936, 4096] | DMA gather |
| `rmsnorm` | RMSNorm, fp32 math | [B, 4096] | NKI Library RMSNorm |
| `linear` | x @ W, W stored [in, out] | qkv 4096->1536, o 1024->4096, gate_up 4096->6144, down 3072->4096, lm_head 4096->37984 | NKI Library matmul / MLP |
| `qk_norm_rope` | split qkv, per-head RMSNorm on q and k, RoPE (theta 1e6) | [B, 1536] -> q[B,8,128], k,v[B,2,128] | new |
| `kv_write` | scatter K/V rows into slot array | [B,2,128] -> [266240, 2, 128] in place | DMA scatter |
| `attn_decode` | paged GQA decode | q[B,8,128] vs L tokens | NKI Library decode attention |
| `attn_prefill` | paged causal prefill | C in {256, 1024} | NKI Library flash attention |
| `add`, `silu_mul` | elementwise | [B, 4096], [B, 6144] -> [B, 3072] | new |
| `all_reduce`, `all_gather` | TP collectives | [B, 4096], [B, 37984] | `nki.collectives` |
| `argmax`, `take_last` | greedy sample, last row | [B, 151936] | new |

Calling convention: `fn(*reads, *writes, tag, **attrs)`, with instructions named `f"{tag}::..."`.
Register each kernel in `NKI_KERNELS` in `../engine.py`.
