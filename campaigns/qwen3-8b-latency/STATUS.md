# STATUS: qwen3-8b-latency

The coordinator keeps this file current. It rereads it after every context compaction.

## Phase
Phase 0: in progress. First device bring-up done on trn2.3xlarge (2026-12-09), on the probe path
below, not yet on the campaign's TP4 configuration or through `usmith-serve`.

## Device results so far (probe path, not the campaign config)
trn2.3xlarge, one NeuronCore, LNC1, TP1, B=1 decode, bf16 HF Qwen3-8B, nkilib kernels from the
container, `scripts/probe/qwen3_layer.py` + `examples/qwen3_decode` (36 layers x {attention, MLP} NEFFs,
embedding and final norm + lm_head on the host):

* Logits vs NumPy fp32 reference: last-token max rel err 6.2e-3, top-5 identical (' Paris', ...),
  final-hidden cosine >= 0.99987 every step. LNC2 build also correct (4.9e-3), same speed.
* Decode step: 44.6 ms device exec (attention 388 us + MLP 939 us per layer), ~48 ms wall with host I/O.
* Measured HBM roof (`scripts/probe/hbm_roof.py`, 512 MiB HBM->HBM copy, read+write): 648 GB/s at LNC1.
  Weight floor 13.89 GB / 648 GB/s = 21.4 ms, so the step runs at 48% of the measured roof
  (MLP 321 GB/s = 50%, attention 216 GB/s = 33%). LNC2 roof not measured yet (copy kernel not sharded).

## Current best
| version | commit | decode step (us) | ideal floor (us) | interactivity p90 (tok/s) | TTFT p90 (s) |
|---|---|---|---|---|---|
| v0 (reference program) | - | - | 6576 (spec roofs, trn3, kv 2048) | - | - |

## Baselines (tuned)
| engine | config | interactivity p90 | TTFT p90 | notes |
|---|---|---|---|---|
| vllm-neuron | - | - | - | |
| sglang-neuron | - | - | - | |

## Plan
- [ ] Phase 0.1 install the skills
- [ ] Phase 0.2 measure roofs -> roofs.json, re-entitle
- [ ] Phase 0.3 baselines: bring up, tune, benchmark, profile, attribute
- [ ] Phase 0.4 v0 NKI kernels + lowering validated + Rust `nrt` executor on device + gates
- [ ] Phase 0.5 v0 benchmark + ranked directions

## Open directions (ranked by attributed gap)
Gap at TP1/B=1 on the probe path: 44.6 ms measured vs 21.4 ms measured-roof floor.
1. MLP at 50% of roof (939 us/layer vs 466 us floor): ~17 ms of the gap. Execution: profile mlp_tkg.
2. Attention block at 33% of roof (388 us/layer vs 130 us floor): ~9 ms. Execution: profile.
3. Host round trips between the 72 NEFFs per token: ~3.5 ms wall. One NEFF per step needs nkilib's
   per-layer DMA name scoping (gpt_oss mega kernel copy) and an attention+MLP split that fits SBUF.
4. In-kernel block KV write (`update_cache=True`) fails to compile (NCC_IBIR158); the host writes the
   slot today.
5. TP4 (the campaign's layout) and LNC2 sharding are not exercised yet.

## Changes approved by the human
- 2026-12-09: serving moved to the Rust engine (`rust/usmith-serve`); `NrtpyExecutor` and the Python
  server were removed. The logit gate's command now targets the running engine
  (`--url http://127.0.0.1:8000`) instead of `--executor nrtpy`; its criteria are unchanged. Its CPU
  reference now runs at TP1 on the full checkpoint (it used rank 0's TP shard before).

## Questions for the human
(none yet)
