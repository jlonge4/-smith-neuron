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
