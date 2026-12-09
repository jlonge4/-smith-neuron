# STATUS: qwen3-8b-latency

The coordinator keeps this file current. It rereads it after every context compaction.

## Phase
Phase 0: not started.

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
(none yet)

## Changes approved by the human
- 2026-12-09: serving moved to the Rust engine (`rust/usmith-serve`); `NrtpyExecutor` and the Python
  server were removed. The logit gate's command now targets the running engine
  (`--url http://127.0.0.1:8000`) instead of `--executor nrtpy`; its criteria are unchanged. Its CPU
  reference now runs at TP1 on the full checkpoint (it used rank 0's TP shard before).

## Questions for the human
(none yet)
