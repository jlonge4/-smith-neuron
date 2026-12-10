# TACTICS

The optimization log. Append entries with `usmith tactic add`. Never edit past entries.
Every direction tried is logged, kept or dropped, with its prediction, its
measurement and the lesson. Read it before proposing anything.

## T001 [kernel] In-kernel block KV write (attention_block_tkg update_cache=True) -- **dropped**
- when: 2026-12-09T22:57:29+00:00, commit `e177fbf`
- lesson: Fails to compile with neuronxcc 2.29 + container nkilib: NCC_IBIR158 access pattern out of bounds on the vector_offset V-cache write, for any cache size, uint32/int32 slots, stacked or not. update_cache=False + host slot write works.
- evidence: `scripts/probe/toy_decode.py`

## T002 [between] Whole decoder layer (attention + MLP) in one NEFF at Qwen3-8B shapes -- **dropped**
- when: 2026-12-09T22:57:29+00:00, commit `6120fe0`
- lesson: NCC_EGCA111 SBUF allocation failure (no spilling) with F=12288; split into attention and MLP NEFFs. Multiple layers per NEFF also blocked by mainline nkilib's hardcoded DMA op names.
- evidence: `scripts/probe/qwen3_layer.py`

## T003 [deployment] LNC2 build of the attention and MLP NEFFs at B=1 -- **dropped**
- when: 2026-12-09T22:57:29+00:00, commit `6120fe0`
- decode device exec ms/token: 44.6 -> 45.0 (+0.9%)
- lesson: Correct (logits 4.9e-3) but no faster at B=1: nkilib's LNC2 sharding does not add usable bandwidth for this shape as called.
- evidence: `scripts/probe/qwen3_layer.py`

## T004 [between] All 36 decoder layers in one NEFF (prep + layers + head = 3 NEFFs per token) -- **kept**
- when: 2026-12-10T01:19:35+00:00, commit `b30addb`
- decode step ms: 49.6 -> 42.2 (-14.9%)
- lesson: Recipe: gpt_oss giga-kernel fork of attention_block_tkg (DMA names, in-kernel KV write); per-layer set_dma_name_scope + SBUF/HBM name prefixes (mlp gets its own prefixed SbufManager); explicit-address 200 KiB SBUF managers for attention and MLP; per-layer KV cache kernel arguments (generated signature); reset_trace_state() per layer, since the fork memoizes block-table index tiles in SBUF that the next layer overwrites (out-of-bounds indirect DMA on device otherwise). 74 launches -> 3 saved 7.4 ms, more than the ~4 ms launch overhead estimate.
- evidence: `engines/qwen3_8b/kernels/step.py`, `campaigns/qwen3-8b-latency/bench/v1_mega_tp1.jsonl`

## T005 [kernel] Compiler-allocated (auto) SBUF for attention next to mlp in one kernel -- **dropped**
- when: 2026-12-10T01:19:35+00:00, commit `b30addb`
- lesson: NCC_EGCA111 SBUF overflow even at one layer: mainline mlp pins a fixed-address 200 KiB SbufManager. An explicit manager for attention over the full SBUF fails too (NCC_INLA001: no room for the compiler's identity tile); capping both at 200 KiB works.
- evidence: `scripts/probe/qwen3_mega.py`

## T006 [kernel] Pass the stacked [L, ...] KV cache and slice k_cache[i] per layer -- **dropped**
- when: 2026-12-10T01:19:35+00:00, commit `b30addb`
- lesson: Out-of-bounds indirect DMA from layer 2 on. Per-layer cache arguments alone did not fix it; the cause was the fork's per-trace block-table memo (fixed by reset_trace_state per layer). Per-layer cache arguments are kept; stacked slicing with the memo reset was not retested.
- evidence: `scripts/probe/qwen3_mega.py`
