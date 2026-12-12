# STATUS: qwen3-8b-latency

The coordinator keeps this file current. It rereads it after every context compaction.

## Phase
Phase 0: in progress. v1 serves the whole model on device through `usmith-serve` (trn2.3xlarge,
2026-12-10), at TP1 on one core, not yet the campaign's TP4 configuration.

## On device (TP1, B=1, LNC1, one NeuronCore, trn2.3xlarge)
`python -m engines.qwen3_8b.device build --model-path <HF snapshot> -o <dir> [--mode mega|split]`
compiles the NEFFs from container nkilib kernels and exports weights + a staged manifest;
`usmith-serve --executor nrt` runs it (serve with `NEURON_LOGICAL_NC_CONFIG=1`). Everything runs on
device; activations pass between NEFFs in shared device buffers.

* **v1 `mega` (current), 3 NEFFs per token:** prep (embedding + RoPE gathers) -> all 36 decoder layers
  in one NEFF (KV slot written in-kernel) -> head (final norm, lm_head, argmax). Decode step p50
  42.2 ms. Benchmark (`bench/v1_mega_tp1.jsonl`): interactivity p90 22.78, 22.79 tok/s, TTFT p90 44.9, 44.7 s (repeat 3 running).
  Greedy tokens identical to v0 for 64 tokens on 3 of the 4 gate prompts; "Trainium is" diverges at
  token 19 (different bf16 kernels; see the logit gate below).
  How the 36 layers fit in one NEFF (each step was a compile or device failure first; TACTICS):
  nkilib's gpt_oss giga-kernel fork of attention_block_tkg (names its DMAs, writes the KV slot);
  per layer a DMA name scope plus SBUF and HBM name prefixes (mlp gets its own prefixed manager);
  explicit-address 200 KiB SBUF managers for attention and MLP (auto-allocated attention overflows
  SBUF next to mlp's fixed-address 200 KiB); each layer's KV cache its own kernel argument (generated
  signature, `device.layers_source`); and the fork's block-table memos reset per layer (they hold SBUF
  tiles the next layer's managers overwrite: out-of-bounds indirect DMA on device otherwise).
* **v0 `split`, 74 NEFFs per token:** prep -> 36 x {attention, MLP + KV slot write by indirect DMA}
  -> head. Decode step p50 49.6 ms. Benchmark (`bench/v0_device_tp1*.json*`): interactivity p90
  19.92 tok/s (19.92, 20.05, 19.90), TTFT p90 51.4 s.
* Prefill runs one token per step (no prefill kernel yet), so TTFT at ISL 1024 is ~43-51 s.
* Measured HBM roof (`scripts/probe/hbm_roof.py`, copy kernel): 648 GB/s at LNC1. Decode floor
  23.8 ms (`usmith entitle ... --hardware trn2-lnc1 --tp 1`: 15.44 GB mandatory reads at 648 GB/s);
  v1 runs at 56% of it.
* Logit gate (`scripts/logit_gate.py`, v0 engine): FAILED, exact greedy match false, top-1 agreement
  0.824. Rerun with per-prompt divergence report in progress (`--ref-cache`).
* Not comparable to the campaign goal yet: 1 core at TP1, and the baselines are not measured.

## Current best
| version | commit | decode step (us) | ideal floor (us) | interactivity p90 (tok/s) | TTFT p90 (s) |
|---|---|---|---|---|---|
| v0 (reference program) | - | - | 6576 (spec roofs, trn3, kv 2048) | - | - |
| v0 split, TP1 1 core (not the TP4 config) | 2026-12-09 | 49600 | 23826 (measured roof, LNC1) | 19.92 (median of 3; 19.92, 20.05, 19.90) | 51.4 (prefill one token per step) |
| v1 mega, TP1 1 core (not the TP4 config) | (this commit) | 42200 | 23826 (measured roof, LNC1) | 22.78 (2 repeats: 22.78, 22.79) | 44.9 |
| v2 TP4 LNC1, 4 cores: decode 36 layers in one NEFF, prefill one NEFF per bucket | 03331ca | 18300 | 5930 (`usmith entitle --tp 4`) | 54.33 (1 run, 32 requests) | 0.106 (ISL 1024) |
| v2 TP4 LNC1, 4096-token context, ISL 3500 / OSL 512 | e08d451 | 18823 | 5930 | 53.04 (1 run, 31 requests) | 0.368 (ISL 3500; prefill step 366.6 ms at C=3584) |
| v8 TP8 LNC1: v7 + decode context 2048 + attention and MLP all-reduce inputs in SBUF (T033, T035, T036), ISL 1024 / OSL 512 | 76365e5 | 8040 | 6179 (`usmith entitle --tp 8`, 311 GB/s all-core roof) | 124.41 (1 run; p50 124.60) | 0.065 (ISL 1024); c=8: 92.2 tok/s p50, 0.150 s TTFT p90, 719 tok/s |
| (rows below: floors computed with the old one-core 648 GB/s roof; at 311 GB/s the TP8 floor is 6179 us) | | | | | |
| v7 TP8 LNC1 (chunked-prefill): v6 + persistent rank threads + 1024-token chunk bucket, ISL 1024 / OSL 512 | fa8bd3b | 8702 | 2981 (`usmith entitle --tp 8`) | 114.83 (1 run; p50 115.11) | 0.066 (ISL 1024); c=8: 79.0 tok/s p50, 0.150 s TTFT p90, 618 tok/s |
| v6 TP8 LNC1, v5 + SBUF residual add + no hp copy, ISL 1024 / OSL 512 | 225193a | 8869 | 2981 (`usmith entitle --tp 8`) | 112.40 (median of 3: 109.99, 112.40, 112.45) | 0.065 (ISL 1024) |
| v5 TP8 LNC1, one NEFF per step + SBUF all-reduce, 4096-token context, ISL 3500 / OSL 512 | b4cf6de | 9188 | 2981 (`usmith entitle --tp 8`) | 107.22 (1 run, 61 requests) | 0.215 (ISL 3500) |
| v4 TP8 LNC1, one NEFF per step (step_tp), 4096-token context, ISL 3500 / OSL 512 | c67a6bb | 9432 | 2981 (`usmith entitle --tp 8`) | 105.69 (1 run, 60 requests) | 0.215 (ISL 3500) |
| v3 TP8 LNC1, vocab-sharded head (head_tp), 4096-token context, ISL 3500 / OSL 512 | d072d1e | 10296 | 2981 (`usmith entitle --tp 8`) | 96.17 (1 run, 55 requests) | 0.215 (ISL 3500; prefill step 214.0 ms at C=3584) |
| v2 TP8 LNC1, 8 cores, 4096-token context, ISL 3500 / OSL 512 | da0454d | 13803 | 2981 (`usmith entitle --tp 8`) | 71.87 (1 run, 42 requests) | 0.216 (ISL 3500; prefill step 214.7 ms at C=3584) |

## Correctness checks (device against NumPy)
| config | check | result |
|---|---|---|
| TP4 LNC1 decode | 1 layer, real layer-0 weights, nonzero cache and position | rel err 0.0061 on all 4 ranks, 3 identical runs |
| TP4 LNC1 decode | 36 layers, greedy tokens | identical over 4 runs; same text as TP1 for "The capital of France is" |
| TP4 LNC1 prefill | 1 layer, C=256 and C=1024 | out rel <= 0.0095, K/V rel <= 0.009, all ranks, 3 runs |
| TP4 LNC1 prefill | 1 layer, 200 tokens front-padded into C=256 | next token 193 equals NumPy top-1 on all 4 ranks |
| TP4 LNC1 prefill | 36 layers in the server | greedy text identical to one-token prefill; recall of a planted word at 146, 626 and 1346 prompt tokens |
| TP4 LNC1, 4096 context | 36 layers in the server, C=3584 | recall of a planted word at 2007, 3006, 3492 prompt tokens; greedy text unchanged vs 2048 build |
| TP4 LNC1 prefill | production prefill NEFF, 1 layer, real layer-0 weights, 200 tokens front-padded into C=256 | next token 113665 equals NumPy top-1 on all 4 ranks; K/V rel <= 0.0050 |
| TP8 LNC1 prefill | same check at TP8 | next token 113665 equals NumPy top-1 on all 8 ranks; K/V rel <= 0.0050 |
| TP8 LNC1 decode | 1 layer (`layers_tp4_1L` at USMITH_TP=8), nonzero cache, positions 37 and 3000 | out rel 0.0060 and 0.0054 on all 8 ranks; K write rel <= 0.0078 |
| TP8 LNC1 decode, batch 8 | 36 layers in the server, 8 prompts batched vs one at a time | greedy text identical for all 8; recall at 1008 and 3492 tokens |
| TP8 LNC1 decode | 36 layers in the server | greedy text identical to TP4 ("The capital of France is" -> " Paris. The capital of Italy is Rome. ...") |
| TP8 LNC1 (batch-8 build, single requests) | logit gate vs fp32 HuggingFace, 4 prompts x 64 tokens, teacher-forced (`logit_gate.py --forced`) | top-1 agreement 0.9922 (2 of 256 positions differ, both in "Trainium is"); passes at --min-top1 0.98 |
| TP8 LNC1 | same, free-running greedy | 3 of 4 prompts identical for 64 tokens; "Trainium is" diverges at token 5 ("developed by" vs "from"), after which every token differs |
| TP8 LNC1 head_tp | head_tp NEFF vs replicated head NEFF vs NumPy argmax, 5 random inputs | same token on all 8 ranks, 5 of 5 |
| TP8 LNC1 head_tp engine | logit gate forced and free, recall at 2007/3006/3492 | forced 0.9922, free 3 of 4 identical (same as before); recall passes |
| TP1 v0 | logit gate, free-running | top-1 agreement 0.824 (free-running agreement counts every token after the first divergence as a miss) |

## Baselines (tuned)
| engine | config | interactivity p90 | TTFT p90 | notes |
|---|---|---|---|---|
| vllm-neuron 0.24 | TP4 LNC2 (8 physical cores), ISL 3500 | TPOT p50 70.9 ms | TTFT p50 242 ms | reported by the human (untuned, older SDK); OSL and run count not recorded |
| sglang-neuron | - | - | - | |

## Plan
- [x] Phase 0.1 install the skills (`scripts/install_skills.sh`)
- [x] Phase 0.2 measure roofs -> roofs.json, re-entitle. HBM measured (648 GB/s); TE peaks are still spec.
- [ ] Phase 0.3 baselines: bring up, tune, benchmark, profile, attribute. Not started.
- [ ] Phase 0.4 v0 NKI kernels + lowering validated + Rust `nrt` executor on device + gates. Kernels and
  the executor run on device. Open: the kernels come from `engines/qwen3_8b/device.py`, not
  `usmith lower`, and the logit gate fails.
- [x] Phase 0.5 v0 benchmark + ranked directions (`bench/v1_mega_tp1.jsonl`, "Open directions" below)

## One-layer decode profile (v1 mega kernel, 1 layer, LNC1)
Source: production `device.py` build at 1 layer, neuron-explorer profile, see `engines/qwen3_8b/NOTES.md`.
- Layer: 1064.2 us, 394 MB read, all attributed, bytes equal Q: 371 GB/s = 57% of the 648 GB/s roof.
- Attention (wqkv, attention, o_proj) ends at about 257 us (92.3 MB). Floor 142.5 us.
- MLP weight loads run from about 11 us to 1045 us (302 MB). The MLP after attention ends takes
  about 788 us against its 466 us floor.
- KV slot write inside attention: 2 x about 1.2 us. Glue after the MLP: about 19 us.

Unverified leads (agent reports, not yet checked against the raw profile rows):
- throttle_activity_1 at a 50% limit for 63% (MLP probe) and 67% (attention probe) of the run.
  The MLP probe's profile reports nc_idx=4 although it ran with NEURON_RT_VISIBLE_CORES=0.
  Check the counter's meaning in the profile schema before acting on it.
- Attention: o_proj loads on the hardware DGE while wqkv and KV load on software DMA, concurrently.

Directions tried and dropped this round: T007 to T013 (transposed_in needs LNC2, o_proj load
flags are no-ops, SbufManager above 200 KiB does not compile, no column tiling, h2 in SBUF).

## Plan from here (human, 2026-12-10)
1. **Base works first.** TP4 decode: 36 layers in one NEFF, numerics within 2e-2 relative per layer,
   measured step time and greedy tokens matching the TP1 engine. TP4 prefill: one composed prefill layer
   per NEFF, stacked 36 times, writing the KV cache the decode NEFF reads; measured TTFT at ISL 1024.
2. **Then specialize every kernel to this model's TP4 shard shapes** (per rank: H=4096, 8 Q heads,
   2 KV heads, head_dim 128, F_shard=3072, decode B=1, prefill C=1024), ranked by measured gap vs floor
   (`usmith attribute`): profile each nkilib kernel at these shapes and remove its losses largest first,
   in vendored copies (methodology/KERNELS.md "Specializing a library kernel to the model's shapes").

3. **One LNC setting per engine:** prefill and decode NEFFs run in one process, so both use the same LNC.
   The base stays at LNC1 (TP4 decode and the prefill NEFFs are LNC1). LNC2 for the whole engine is a
   direction after the base (vllm-neuron's recipe; native shared HBM; transposed_in). The LNC2 HBM roof
   is not measured yet (`trn2-lnc2` uses the 716 GB/s spec).
4. **Deployment directions after the base:** LNC1 vs LNC2 (human, 2026-12-10: try both, keep the faster).
   Known so far: at LNC2 nkilib's gather fails at B=1 (DEVICE.md); transposed_in for attention_block_tkg
   needs LNC2 (T007, T010), so LNC2 may unlock it. Compare at equal hardware (same physical cores) and
   record both in TACTICS.

Measured so far at the TP4 shard (trn2-lnc1, one core per rank):
| path | node | measured us | floor us | ratio | source |
|---|---|---|---|---|---|
| decode | whole layer (1 layer NEFF, 4 ranks) | 627.4 | ~150 + 2 all-reduces | ~4x | probe6 /dev/shm/nrt_time_tp4_1layer.txt |
| prefill C=1024 | ln1+qkv | 286 | 190 | 1.5x | prefill agent (LNC1 raw files pending) |
| prefill C=1024 | attention_cte | 238 | 27 | 8.7x | same |
| prefill C=1024 | o_proj | 179 | 109 | 1.6x | same |
| prefill C=1024 | ln2 (decode rmsnorm kernel) | 292 | 26 | 11x | same |
| prefill C=1024 | mlp | 1114 | 1013 | 1.10x | same |
Open on the base: TP4 decode numerics (77% relative error per layer in simulation), 36-layer TP4
compile (duplicate DMA names with mainline attention_block_tkg).

## Open directions (TP1 attribution, before the plan above)
Gap at TP1/B=1: 42.2 ms measured vs a 23.8 ms bound at the one-core 648 GB/s roof (`usmith entitle --hardware trn2-lnc1 --tp 1`).
1. MLP: about 322 us/layer over its floor (1.69x), about 11.6 ms/step. Two nkilib-argument
   directions dropped (T011, T012); a from-scratch TP4 MLP was dropped (T014). Next: profile nkilib's
   MLP at the TP4 shard (445 us vs 116 us floor) and remove its losses in a vendored copy.
2. Attention: about 115 us/layer over its floor (1.80x), about 4 ms/step. Three nkilib-argument
   directions dropped (T008 to T010). Next: profile nkilib's attention block at the TP4 shard and remove
   its losses in a vendored copy (candidate: prefetch wqkv[i+1] during MLP[i]).
3. Prefill: one token per step today. A prefill NEFF from the vllm-neuron CTE kernels is in progress.
4. TP4 (the campaign's layout) with in-kernel all-reduce is in progress.
5. lm_head: blocked layout and a streaming head kernel (`kernels/head_stream.py`) simulate; device
   timing not recorded yet.
6. The all-layers kernel is generated by `engines/qwen3_8b/device.py`, not yet by `usmith lower`.

## Changes approved by the human
- 2026-12-10: target hardware is Trn2 (trn2.3xlarge), not Trn3; LNC1 vs LNC2 is a direction to measure. GOAL.md and campaign.yaml
  `hardware` updated; success criteria unchanged.
- 2026-12-09: serving moved to the Rust engine (`rust/usmith-serve`); `NrtpyExecutor` and the Python
  server were removed. The logit gate's command now targets the running engine
  (`--url http://127.0.0.1:8000`) instead of `--executor nrtpy`; its criteria are unchanged. Its CPU
  reference now runs at TP1 on the full checkpoint (it used rank 0's TP shard before).

## Questions for the human
- Core budget at LNC1 vs LNC2: GOAL gives every engine 4 NeuronCores. The engine runs TP4 on 4 physical
  cores (LNC1). vllm-neuron's TP4 default on Trn2 is LNC2, where 4 logical cores are 8 physical cores
  (the whole trn2.3xlarge). Should the baselines run at TP4 LNC1 on 4 physical cores, or should the
  engine get 8 physical cores (TP8 at LNC1) to match a TP4 LNC2 baseline?

## 2026-12-10 end of session (trn2.3xlarge, LNC1)

Prefill stage medians at the TP4 shard, 4 ranks on cores 0-3, 50 runs each (`nrt_time_tp`):

| stage | C=1024 (us) | C=256 (us) | floor C=1024 (us) |
|---|---|---|---|
| A ln1+qkv | 443 | 242 | 190 |
| B attention | 335 | 182 | 27 |
| C o_proj+ln2 | 900 | 405 | ~135 |
| D MLP | 2373 | 814 | 1013 |
| layer | 4051 | 1643 | |

Estimated 36-layer prefill: ~146 ms per 1024 chunk, ~560 ms for 3500 tokens (excludes prep, head, launch).
Reference: vllm-neuron 0.24, TP4 at LNC2 (all 8 physical cores), TTFT p50 242 ms and TPOT p50 70.9 ms at
3500 in, concurrency 1 (untuned, older SDK). Our LNC1 TP4 uses 4 of 8 physical cores.

TP4 decode on device: output still wrong and nondeterministic across identical requests on a fresh
server. Ruled out: exported weights (all equal HF exactly at layer 0), the manifest `ranks` field (the
executor always ran all ranks; the agent's ranks commit is a no-op), state carried over between requests
(first request already wrong), and an all-reduce race between HBM-pair cores (chained 8x all-reduce with
rank-distinct inputs exact in 30/30 runs on cores 0-3 and 4-7). Ranks on cores 0,2,4,6 hang the collective.
The TP4 simulation test never compared against a reference (rank agreement and nonzero only, zero
inputs), so the layer was never validated. Next: 1-layer TP4 NEFF on device with real layer-0 weights,
nonzero cache and position, against a NumPy reference; then decide LNC2 for the whole engine.

Changes approved by the human, 2026-12-10: the base stays at LNC1 for now (human: "we should've stayed
on LNC1" because TP4 decode was LNC1), replacing the LNC2 main path recorded at 8c33955. LNC2 for the
whole engine remains the next deployment direction.

Next session (issue #1): compile `layers_tp4_1L` twice and compare `kernel.neff` hashes (threaded
multi-rank tracing sharing the gpt_oss fork's block-table memo). If they differ, serialize the attention
trace per rank, then verify: hashes equal, 1-layer sim vs NumPy < 2e-2, 1-layer device vs NumPy with real
weights and nonzero cache and position, 36-layer tokens equal TP1. Branches: tp4-decode-wip, prefill-staged-wip.

## 2026-12-10 TP4 decode works (branch tp4-decode-wip)

Root cause of the wrong TP4 tokens: at LNC1 a `nl.shared_hbm` tensor is one buffer for both cores of an HBM
pair, and nkilib (gpt_oss attention fork, mlp, qkv, cascaded_max) keeps intermediates there, so the two ranks
of a pair overwrote each other. Fix: trace those calls with `shared_hbm` mapped to private `nl.hbm`
(`_private_shared_hbm` in kernels/step.py). Found with a 1-layer per-rank device runner against NumPy
(methodology/LOOP.md "Prove small, tune, then scale").

Measured on trn2.3xlarge, TP4 at LNC1 (cores 0-3), 36-layer single NEFF: greedy tokens coherent and
identical over 4 repeats; decode step exec p50 18.3 ms, against 42.2 ms at TP1 and a 5.93 ms bound at the old one-core roof. Prefill still runs
one token per step through the decode NEFF. Benchmark JSON not captured yet.

## 2026-12-10 TP4 prefill works (merged into rust-serving-engine)

One NEFF per prefill bucket (`engines/qwen3_8b/kernels/prefill_tp4.py`; `device compile-prefill-tp4`,
`device add-prefill-tp4`). Buckets 256, 1024, 2048: every prompt that fits the 2048-token context runs
as one chunk, so no prior-chunk attention is needed yet. Front padding is handled with attention_cte
bounds computed on device. TACTICS T015 to T018.

Measured on trn2.3xlarge, TP4 at LNC1: 36-layer prefill 88.9 ms at C=1024, 25.7 ms at C=256 (kernel,
median of 10); server prefill step p50 32.3 ms at C=256; TTFT for a 201-token prompt 0.033 s (was 3.71 s);
greedy text identical to the one-token path. Decode unchanged at 18.3 ms. No benchmark JSON yet.

Next:
1. Serve with all three buckets; `usmith bench` 3 repeats at ISL 1024 / OSL 512 and at 3500 in.
2. 3500 in: grow the context past 2048 (MAX_PAGES_TP4, decode block tables), add attention over earlier
   chunks (attention_cte k_prior/v_prior gathered from the paged cache).
3. TP8 at LNC1: verify the layer against NumPy, time decode; pick TP4 or TP8 for the benchmark.
4. Generation runs past the end of a chat reply in some prompts: compare with the HF reference.

## 2026-12-10 4096-token context (USMITH_TP4_CONTEXT=4096)

Decode 18.8 ms at 4096 context (18.3 ms at 2048; longer block table). Prefill bucket 3584: 366.6 ms server
step p50. `usmith bench` ISL 3500 / OSL 512, 1 run: interactivity p90 53.04 tok/s, TTFT p90 0.368 s
(`bench/tp4_lnc1_ctx4096_isl3500_osl512.jsonl`). vllm-neuron 0.24 reference (TP4 LNC2, 8 physical cores):
TPOT 70.9 ms, TTFT 242 ms. Prefill at 3584 is 4.1x the 1024 time (attention grows with C^2).
Box note: the first 4096 build ran out of host memory (models and engines in /dev/shm plus parallel
compiles); builds now run on NVMe, one prefill compile at a time.

Next: prefill time at long prompts. TP8 at LNC1 measured 1.5x faster prefill per layer at C=1024 (T018,
not yet checked against NumPy): verify the layer, then a TP8 prefill NEFF; or profile the C=3584 prefill
and attribute it against entitlement first.

## 2026-12-10 TP8 at LNC1 (USMITH_TP=8, all 8 cores)

TP8 decode and prefill layers match NumPy on every rank (Correctness checks above). 36-layer decode
13.8 ms against a 2.98 ms bound at the old one-core roof; TP4 decode is 18.8 ms. Prefill at C=3584: 214.7 ms server step p50 (TP4 366.6 ms).
`usmith bench` ISL 3500 / OSL 512, 1 run: interactivity p90 71.87 tok/s, TTFT p90 0.216 s
(`bench/tp8_lnc1_isl3500_osl512.jsonl`). vllm-neuron 0.24 reference: TPOT 70.9 ms, TTFT 242 ms (TP4 LNC2,
8 physical cores). Only the 3584 prefill bucket is compiled at TP8, so shorter prompts pad to 3584.

Next: TP8 prefill buckets 256/1024/2048 and an ISL 1024 bench at TP8; repeat runs (3) for both configs;
then kernel specialization (decode at 4.6x its TP8 floor; MLP first, T014).

## 2026-12-10 Decode batch 8 (USMITH_DECODE_B=8, TP8 LNC1)

First build gave wrong text even for one request: the decode kernels viewed prep's cos/sin [B, D/2] as
[D/2, B, 1] with a reshape, which mixes rows for B > 1. prep now writes [D/2, B] (device output equals
table[pos].T exactly); B=1 bytes are unchanged. After the fix: batched text equals one-at-a-time text for 8
prompts, recall passes. Decode step 16.9 ms at batch 8 (13.8 ms at batch 1).
`usmith bench`, OSL 512, 1 run each: c=8 ISL 1024: interactivity p90 56.0 tok/s, 445.5 output tok/s, TTFT
p90 0.51 s; c=8 ISL 3500: 50.3 tok/s, 394.8 output tok/s, TTFT p90 1.70 s; c=1 ISL 1024: 59.0 tok/s, TTFT
0.065 s. Not checked layer by layer against NumPy at batch 8 yet.

Next for concurrency: chunked prefill (prefill pauses all decodes today), decode buckets 1..128 in one
manifest (the mask weight is per batch size), KV pool sized from free HBM, NumPy check at batch > 1.

## 2026-12-10 Profile, bounds and the vocab-sharded head (TP8 LNC1, B=1)

Device profiles (DGE capture, `neuron-nki-profile-querying` bounds) of the TP8 decode NEFFs:
the replicated head took 4.43 ms, DMA-bound, reading the full 1245 MB lm_head on every rank (floor
2.86 ms at 435 GB/s); one decoder layer takes 265 us against a 116 us DMA floor. head_tp gives each
rank V/8 lm_head columns and all-gathers (max, index): head NEFF 4583 -> 1045 us, decode step
13.80 -> 10.30 ms, ISL 3500 interactivity p90 71.9 -> 96.2 tok/s, TTFT p90 0.215 s (T022).

Per layer: 87 us DMA idle (the first all-reduce 44.7 us, the second 11.2 us at the same 8 KB, so rank
skew before it), 61 us DMA below peak (most bytes in 8 to 32 KB transfers).

Next: cut the per-layer all-reduce cost (SBUF collectives instead of HBM round trips; find the rank skew
before the first one), then DMA transfer sizes in the attention and MLP weight loads.

## 2026-12-10 One NEFF per decode step (TP8 LNC1, B=1)

prep, the 36 layers and head_tp now compile into one NEFF (step_tp, default with head_tp). Each collective
NEFF launch cost 0.4 to 0.6 ms over its device time; removing two launches took the step from 10.30 to
9.43 ms, ISL 3500 interactivity p90 96.2 -> 105.7 tok/s (T024). Gates unchanged. Dropped: separate SBUF
ranges for attention and MLP (T023). SBUF all-reduce (default): 9.43 -> 9.19 ms, 107.2 tok/s p90 (T025). Next: the 87 us
per-layer DMA idle and the wqkv / wo load efficiency (203 and 211 GB/s).

## 2026-12-11 Primary metric (GOAL: ISL 1024 / OSL 512, concurrency 1, median of 3)

TP8 LNC1 v5 (one NEFF per step, vocab-sharded head, SBUF all-reduce): p90 interactivity 107.32, 108.15,
107.98 tok/s (median 107.98, spread 0.84); TTFT p90 0.066 s; decode exec p50 9212 us over 98116 steps
(`bench/tp8_v5_lnc1_ctx4096_isl1024_osl512_r{1,2,3}.jsonl`). Fresh-subagent review of T022/T024/T025: no
correctness bugs (one note: tie order on exactly equal logits can differ from the old head; docstring fixed).
Load-engine knob sweep dropped (T026).

Gate status: free-running logit gate fails on "Trainium is" (diverges at token 5), as it did before these
changes; teacher-forced top-1 0.9922 over 256 positions (GOAL asks for 2,048). No tuned vllm-neuron or
sglang-neuron baseline at ISL 1024 is recorded yet (only vllm-neuron 0.24 at ISL 3500: 70.9 ms per token).

Questions for the human:
* The free-running gate needs identical greedy tokens for 64 tokens on every gate prompt; "Trainium is"
  diverges at a near-tie at token 5 against the fp32 HuggingFace reference. Keep fp32 as the reference, or
  use a bf16 reference?
* GOAL's budget is 4 NeuronCores; TP8 at LNC1 uses 8 physical cores, the same hardware as TP4 at LNC2.
  Count TP8 LNC1 as within budget?

v6 (T027): SBUF residual add and no private copy of h (issue #2 item 2): decode 9.21 -> 8.87 ms, primary metric
median 107.98 -> 112.40 tok/s p90. Issue #1 (TP4 wrong tokens) is outdated: fixed by private HBM intermediates.

## 2026-12-11 Continuous batching (branch chunked-prefill, TP8 LNC1, T028)

One manifest (`device` build at USMITH_DECODE_B=8, USMITH_KV_SEQS=8, 4096 context) with four programs on
shared KV caches: decode:1 (the v6 fused step), decode:8, prefill:256 (chunked: attention over the cached
prefix, back-padded) and mixed:8 (one 256-row chunk plus 8 decode rows per step, shared all-reduce + MLP,
`kernels/mixed_tp.py`). The engine runs a mixed step whenever a prompt waits, requests decode and a slot is
free; finished prompts join the decode rows on the next step.

c=8, ISL 1024 / OSL 512, 300 s, one run: TTFT p90 0.512 -> 0.184 s, interactivity p90 56.0 -> 75.7 tok/s,
output 445.5 -> 592.0 tok/s (vs T021). Step p50: decode B=8 11.8 ms, mixed 36.7 ms, chunk alone 31.3 ms.
Checks: 1-layer device vs NumPy for chunked prefill and the mixed step (all ranks); recall 1008..3492 alone
and 4 at once; forced 0.9883 (3 of 256). Batched vs alone differs on 2-3 of 8 prompts, at bf16 near-ties
only (fp32 top-1/top-2 gaps 0.008-0.097).

Next:
1. Median of 3 at c=8; c=1 on this manifest (should stay at the v6 112.4 tok/s path: prefill:256 + decode:1).
2. Prefix-length buckets for the chunk attention (the fixed 3840-position prior is ~8 ms of each chunk).
3. 8192 context (ISL 5k / OSL 1k), then 512 / 1024 chunk buckets picked per step.
4. Mixed v2: one qkv / o_proj over all rows (attention_tkg directly for the decode rows).

## 2026-12-11 Prefix variants, rank threads, 1024 chunk, parity, step profiles (T029 to T032)

Manifest `manifest_pv2` on the box: decode:1, decode:8, prefill:256 and prefill:1024 (chunked, with @p128 /
@p1024 prefix-buffer variants), mixed:8 (+ @p1024). Server with persistent rank threads (T030).

* c=1 ISL 1024 / OSL 512: 115.1 tok/s p50, TTFT p90 0.066 s (best c=1 so far, 1 run). c=8: 79.0 tok/s
  p50, TTFT p90 0.150 s, 618 tok/s (1 run). Step p50: decode B=1 8.70 ms, B=8 11.85 ms, mixed 30.2 ms.
* Parity with vLLM's client (`vllm bench serve`, random 1024 / 256, before T031, 2 runs each): median TPOT
  8.90 ms, TTFT 108 ms at c=1; 13.8 ms, 151 ms at c=8 (median ITL 11.87 ms). vLLM PR #64979 on one H200:
  6.01 / 6.40 ms median TPOT (stock nightly, bf16, same lengths). To reach 6 ms at c=1 the step must lose
  about 2.9 ms.
* Accuracy: forced gate 0.9883 (below GOAL's 0.99); `logit_gate --fp32-gaps` puts every miss at an fp32
  top-1/top-2 gap of 0.016 to 0.074 logits, below one bf16 step at those logit values. Batched vs alone
  differs on 4 of 8 prompts (all near-ties where measured).
* Step profiles (rank 0, DGE capture, zero inputs): B=1 8638 us (DMA 6788 us, ideal-efficiency 4533 us,
  1.97 GB read); B=8 12868 us (DMA 10631 us, 5808 us ideal, 2.51 GB). All-reduce after attention 21 to 26 us
  p50, after MLP 12 to 13 us. The B=8 extra 540 MB is the KV of all 4096 positions for 8 rows: the decode
  kernel walks every block-table page whatever the sequence length.
* Weight pre-tiling sized at about 0.25 ms per token (T032), so it waits.
* nrt async API exists (`nrta_execute_schedule`, `nrta_is_completed` in nrt/nrt_async.h);
  `USMITH_NRTA=1` (fa8bd3b) schedules every rank from one thread. A/B pending.

Next:
1. Decode context variants (0011f08): decode:<b>@c1536 / @c2048 walk fewer block-table pages; predicted
   about 2 ms off the B=8 step and 0.2 ms at B=1 for ISL 1024 / OSL 512. Compiling.
2. Same variants for the mixed step's decode rows.
3. USMITH_NRTA A/B, then step N+1 queued behind N with device-side token feedback.
4. The B=1 gap left after (1): DMA below ideal efficiency (about 2.3 ms) and DMA idle (about 1.85 ms).

## Paused 2026-12-11 04:45 UTC (box stopped)

Resume from branch `chunked-prefill` at `0011f08` or later. Interrupted, not measured:
* USMITH_NRTA=1 A/B: the server started; gates and the 120 s bench did not finish.
* Decode context variants: step_tp / step_tp_b1 at USMITH_DECODE_CTX=1536 and 2048 were not compiled yet.
To rebuild on a fresh box: the B=8 build (USMITH_TP=8 USMITH_DECODE_B=8 USMITH_KV_SEQS=8
USMITH_TP4_CONTEXT=4096), step_tp_b1 (add-decode-step-tp), prefill 256c / 1024c with --chunked and the
@p128 / @p1024 variants, mixed_256 (+ --prior 1024), then add_prefill_tp4 / add_mixed_tp4 /
add_prior_variants / add_decode_ctx_variants; list only programs whose NEFF exists (T031 lesson).

## 2026-12-11 Decode context variants, GOAL gate at 2,048 positions, floor correction (T033, T034)

New box (same image), rebuilt from the recipe above.
* T033 kept: `decode:<b>@c2048`. Same-box c=8 1024/512: 79.3 -> 88.6 tok/s per user, 620 -> 691 tok/s;
  c=1 114.9 -> 115.3. Standalone B=8 step 13.21 -> 10.95 ms. The 1536 variant is slower at B=8 (12.35 ms) and is
  not served; at B=1 it is the fastest (8.64 ms). Cause open.
* GOAL gate: `logit_gate.py --ref hf --tokens 512 --forced --fp32-gaps` (4 prompts x 512 = 2,048 positions, HF fp32
  reference) gives 0.9922, 16 misses, all fp32 near-ties (top-1/top-2 gap 0.016 to 0.160). This passes GOAL's
  ">= 99% over 2,048 positions"; the old 256-position run (0.9883) could not resolve 99%. The free-running
  64-token exact match still fails on "Trainium is" (token 5), as on main.
* T034 dropped for now: USMITH_NRTA=1 deadlocks in the 8-rank collective bootstrap on the first request.
* Roof correction: the 2.98 ms decode bound used roofs.json's 648 GB/s, measured on one core with its HBM
  neighbor idle. Eight cores at that rate would need 5.2 TB/s; the chip spec is 2.9 TB/s (about 362 GB/s per core),
  so the B=1 bound is at least 5.3 ms at spec (measured below: 6.18 ms) plus collectives. Stream probe (load + sum, 512 MiB per core): 224 GB/s on 1
  core, 213 GB/s per core with all 8 at once (1.70 TB/s total), limited by the kernel, not HBM. An 8-core copy
  probe is needed to replace roofs.json.
* Reference logits caches (ref64.json, ref512hf.json) are kept off the repo with the box scripts.
* 8-core copy probe (512 MiB HBM->HBM per core): 1 core 1.724 ms (622 GB/s read + write), 2 cores of a pair
  3.358 ms (320 GB/s each), 4 cores 3.367 ms, 8 cores 3.447 ms (311 GB/s each, 2.49 TB/s for the chip). A core's
  bandwidth halves when its HBM pair neighbor is busy. roofs.json now holds 311 GB/s. Decode floor at TP8, B=1,
  kv 1536: 6.18 ms (`usmith entitle ... --tp 8`); at B=8 with the KV of 8 rows at about 1280 positions it is about
  6.8 ms. vLLM PR #64979 reports 6.01 ms (c=1) and 6.40 ms (c=8) median TPOT on one H200; both are below these
  floors, so at bf16 weights and one token per step this chip cannot reach them. Fewer bytes per token is the
  only way under: several tokens per weight read (speculative decoding with greedy verification), or smaller
  weights (a GOAL question).
* Parity, `vllm bench serve` 1024/256, T033 build, 2 runs each: c=1 median TPOT 8.68 / 8.67 ms, median TTFT
  69.4 / 68.0 ms, 108.4 / 108.7 tok/s; c=8 median TPOT 12.34 / 12.35 ms, median ITL 10.25 / 10.26 ms, median
  TTFT 149.5 / 149.5 ms (p90 220 / 180), 604 / 605 tok/s.

## Paused 2026-12-11 18:25 UTC until next week (box stopped)

Branch `chunked-prefill`. Not merged to main yet: GOAL's fresh-subagent review has not run.
On a new box: rebuild the engine (about 25 min of compiles) and restore the cached reference logits so the
gates skip the reference build. The vllm bench venv needs `transformers<4.57` with vllm 0.11.0.
Next, in order:
1. Fresh-subagent review of chunked-prefill, `usmith gates` on the box, then merge to main if both pass.
2. The floors say bf16 at one token per step cannot reach the H200 numbers on this chip (6.18 ms floor at c=1
   vs 6.01 ms). Decide with the human between speculative decoding (greedy-verified, several tokens per weight
   read) and smaller weights (a GOAL question) before more single-step work.
3. Remaining single-step gaps (c=1 8.67 ms vs 6.18 ms floor): NRTA with a threaded first execution (T034), the
   all-reduce / w_gate prefetch overlap (issue #2 item 4, 73 all-reduces at about 1.2 to 1.35 ms per step), and
   the slow B=8 1536-context variant (12.35 vs 10.95 ms at 2048).

Found on the Mac after the pause (no device):
* Why decode:8@c1536 is slow: attention_tkg's block-KV path needs blocks per row to be a multiple of 128
  partitions, and `resize_cache_block_len_for_attention_tkg_kernel` (nkilib attention_tkg_utils) shrinks the
  16-token page to gcd(16, ctx / 2048 * 16): block length 4 at 1536 (4x the blocks, 1 KB DMAs, DMA transpose off
  below 8). Block length per context at page 16, LNC1: 1024 -> 8, 1280 -> 2, 1536 -> 4, 2048 -> 16, 2560 -> 4,
  3072 -> 8, 4096 -> 16. Context variants are only worth building at 2048 and 4096 (and 1024 / 3072 at half
  block length). At B=1 the KV bytes are small enough that 1536 still wins.
* Issue #3 "logits only for producing rows" is already true: the mixed step's head scores B + 1 rows (the chunk's
  last real row and the decode rows), kernels/mixed_tp.py.

Kernel track (next box, after the merge review): vendor the image's nkilib kernels used by the step (attention_block_tkg
from c128_giga_kernel, attention_tkg, qkv, mlp, gather and their utils) into engines/qwen3_8b/kernels/vendor; rebuild and
check a no-op (B=8 c2048 10.95 ms, B=1 c2048 8.82 ms, 2,048-position gate 0.9922); replace the trace-time patches with
source edits; then specialize largest loss first: weight-load DMA efficiency (about 2 ms below ideal at B=1), all-reduce
overlap with the next weight prefetch (73 per step, 1.2 to 1.35 ms), 16-token blocks at 1536 context. Upstream main
(7c9c531) no longer has c128_giga_kernel, so vendoring the image's copy is also what keeps the build reproducible.

## 2026-12-12 SBUF all-reduce inputs (T035, T036), review fixes

* Per-layer isolation (`USMITH_STEP_LAYERS`, `usmith timeline`) found two HBM round trips per layer before
  the all-reduces. nkilib options removed both: MLP `store_output_in_sbuf`, attention `out_in_sb`. 36-layer
  step: B=1 8.83 -> 8.23 ms, B=8 10.93 -> 10.46 ms. c=1 124.4 tok/s p90 (was 115.3), c=8 92.2 tok/s per user
  and 719 tok/s (was 88.6 and 691). Gates unchanged (forced 0.9922 over 2048, recall 4/4).
* Fresh-subagent review of everything not on main: fixed prefill bucket choice by chunk start (a long
  prompt could fail every request), prefix-0 chunked buckets, and mixed chunks past the mixed prefix buffer.
  Known, not fixed: the opt-in `USMITH_NRTA` path returns after a 60 s timeout while the device may still
  write its return slots (T034 dropped that path); a panic in rank 0 of `RankPool::run` could leave workers
  with dangling pointers (execute returns `Result`, so no known trigger).
* Next: all-reduce contention with weight prefetch (about 20 us per layer), wqkv/wo load rate, 512-token
  mixed chunk (running), B=16.
* T037: the mixed program is built at C=512 (`compile-mixed-tp4 512`, plus `--prior 1024` for the short-prefix
  variant; manifest `add_mixed_tp4(m, out, 512)`). c=8: TTFT p90 0.150 -> 0.130 s, 92.2 -> 94.0 tok/s per user,
  719 -> 735 tok/s (2 runs). Open: batched-vs-alone check on the 512 build. Same-box controls for T036:
  c=1 115.4 -> 124.4 tok/s p90, c=8 88.7 -> 92.2 tok/s per user.
