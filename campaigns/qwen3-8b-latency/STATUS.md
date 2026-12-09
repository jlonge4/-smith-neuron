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
- [ ] Phase 0.4 v0 NKI kernels + lowering validated + NrtpyExecutor + gates
- [ ] Phase 0.5 v0 benchmark + ranked directions

## Open directions (ranked by attributed gap)
(none yet)

## Questions for the human
(none yet)
