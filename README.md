# µSmith for Trainium (usmith-neuron)

A factory for **serving engines built for one model on one AWS Trainium target**, after
[µSmith: An Agentic Factory for the Fastest Specialized LLM Serving Engines](https://arxiv.org/abs/2612.02898)
(Ding, Su, et al., NVIDIA / University of Toronto, 2026).

vllm-neuron and sglang-neuron are general: the same engine serves many models. µSmith instead has
coding agents build one engine for **one model, one hardware target and one workload**, then optimize
it across every layer of the stack. This repo applies that method to Neuron. Each decision starts from
**hardware entitlement**: compute how fast a step could run from the bytes it must move and the work it
must do, measure how fast it runs, and attribute the difference. The method follows the
[Hardware Entitlement to Roofline curriculum](https://groundedai.tech/blog/hardware-entitlement-roofline-curriculum/)
and uses the [Neuron agentic development skills](https://github.com/aws-neuron/neuron-agentic-development).

First target: **Qwen/Qwen3-8B**, bf16, single-user decode latency, against tuned vllm-neuron and
sglang-neuron (`campaigns/qwen3-8b-latency/GOAL.md`).

## Status

Qwen3-8B bf16, batch 1, one trn2.3xlarge, LNC1. The whole forward pass runs on device, served by the
Rust engine over its OpenAI-compatible API. Raw results: `campaigns/qwen3-8b-latency/bench/`; details,
correctness checks and next steps: `campaigns/qwen3-8b-latency/STATUS.md`; everything tried: `TACTICS.md`.

### Decode (one token)

| config | NEFFs per token | step time | floor (`usmith entitle`) |
|---|---|---|---|
| TP8, 8 cores, whole step in one NEFF, vocab-sharded head, SBUF all-reduce and residual, 4096-token context | 1 | 8.87 ms | 2.98 ms |
| TP8, 8 cores, whole step in one NEFF, vocab-sharded head, SBUF all-reduce, 4096-token context | 1 | 9.19 ms | 2.98 ms |
| TP8, 8 cores, whole step in one NEFF, vocab-sharded head, 4096-token context | 1 | 9.43 ms | 2.98 ms |
| TP8, 8 cores, 36 layers in one NEFF, vocab-sharded head, 4096-token context | 3 | 10.3 ms | 2.98 ms |
| TP8, 8 cores, same with every rank reading the full lm_head | 3 | 13.8 ms | 2.98 ms |
| TP4, 4 cores, 36 layers in one NEFF, 4096-token context | 3 | 18.8 ms | 5.93 ms |
| TP4, 4 cores, 36 layers in one NEFF, 2048-token context | 3 | 18.3 ms | 5.93 ms |
| TP1, 1 core, 36 layers in one NEFF | 3 | 42.2 ms | 23.8 ms |
| TP1, 1 core, one NEFF per attention / MLP | 74 | 49.6 ms | 23.8 ms |

### Prefill (one NEFF per bucket)

| prompt bucket | TP4, 4 cores | TP8, 8 cores |
|---|---|---|
| 256 tokens | 25.7 ms | |
| 1024 tokens | 88.9 ms | |
| 3584 tokens | 366.6 ms | 214.7 ms |

256 and 1024: kernel time, median of 10. 3584: server step p50 during the benchmark (35 and 46 steps).

### End to end (`usmith bench`, ISL 1024 / OSL 512, concurrency 1)

| config | interactivity p90 | time per token | TTFT p90 | runs |
|---|---|---|---|---|
| TP8, 8 cores, one NEFF per step, layer glue in SBUF | 112.4 tok/s (110.0 to 112.4) | 8.87 ms | 0.065 s | 3 (300 s each, 65 to 66 requests) |
| TP8, 8 cores, one NEFF per step | 108.0 tok/s (107.3 to 108.2) | 9.21 ms | 0.066 s | 3 (300 s each, 63 requests each) |
| TP4, 4 cores | 54.3 tok/s | 18.4 ms | 0.106 s | 1 (304 s, 32 requests) |
| TP1, 1 core (prefill one token per step) | 22.8 tok/s | 43.9 ms | 44.9 s | 2 |

### Concurrency (TP8, LNC1, decode batch 8, OSL 512)

| concurrency | ISL | interactivity p90 | output tok/s (all users) | TTFT p50 / p90 |
|---|---|---|---|---|
| 8 | 1024 | 56.0 tok/s | 445.5 | 0.29 / 0.51 s |
| 8 | 3500 | 50.3 tok/s | 394.8 | 0.96 / 1.70 s |
| 1 | 1024 | 59.0 tok/s | 58.7 | 0.065 s |

Decode step at batch 8: 16.9 ms (13.8 ms at batch 1). Batched greedy text equals one-at-a-time text for 8
prompts; recall passes at 1008 and 3492 tokens. One ~300 s run each (`bench/tp8_b8_*.jsonl`). TTFT at
concurrency 8 includes queueing: prefills run one request at a time and pause decode (no chunked prefill yet).

### 3500 input tokens, concurrency 1

| engine | config | time per output token p50 | TTFT p50 |
|---|---|---|---|
| vllm-neuron 0.24 | TP4, LNC2 (8 physical cores), older SDK | 70.9 ms | 242 ms |
| usmith | TP8, LNC1 (8 physical cores), 4096-token context, one NEFF per step, SBUF all-reduce, OSL 512 | 9.19 ms (108.2 tok/s) | 215 ms |
| usmith | TP8, LNC1, one NEFF per step | 9.43 ms (105.8 tok/s) | 215 ms |
| usmith | TP8, LNC1, same with three NEFFs per step | 10.3 ms (96.7 tok/s) | 215 ms |
| usmith | TP8, LNC1, same with the replicated head | 13.8 ms (72.3 tok/s) | 216 ms |
| usmith | TP4, LNC1 (4 physical cores), 4096-token context, OSL 512 | 18.8 ms (53.1 tok/s) | 368 ms |

usmith rows: one ~300 s `usmith bench` run each (SBUF all-reduce: 61 requests,
`bench/tp8_arsbuf_lnc1_ctx4096_isl3500_osl512.jsonl`; one NEFF per step: 60,
`bench/tp8_fused_lnc1_ctx4096_isl3500_osl512.jsonl`; three NEFFs: 55,
`bench/tp8_headtp_lnc1_ctx4096_isl3500_osl512.jsonl`; TP8: 42; TP4: 31;
`bench/tp{8,4}_lnc1_ctx4096_isl3500_osl512.jsonl`). On both, a recall prompt returns a word planted at
the start at 2007, 3006 and 3492 tokens, and TP8 layers match NumPy on every rank (STATUS).

### Where the TP8 decode step goes (device profile, B=1)

| part | before | now | floor |
|---|---|---|---|
| head (final norm, lm_head, argmax) | 4.58 ms | 1.05 ms | 0.36 ms (155 MB per rank) |
| NEFF launches per step | 3 | 1 | |
| one decoder layer (x36) | 265 us | 265 us | 116 us (50.5 MB per rank) |

Each layer is DMA-bound: 87 us with DMA idle (the first all-reduce alone takes 44.7 us), 61 us of DMA below
peak bandwidth. Bounds from `neuron-explorer` profiles (TACTICS T022).

Not done yet: TP8 prefill buckets below 3584, chunked prefill past one bucket, and the per-layer gaps above.

## How a decode step runs on device

```
host (Rust, usmith-serve)                       device (one NeuronCore)
  tokens, positions, slots, block table  --->  prep    embedding gather, RoPE cos/sin gather
  + derived: positions as f32,                  layers  36 x [rmsnorm, QKV, QK-norm, RoPE, paged GQA
    per-KV-head block table, KV rows                     attention, KV slot write, o_proj, residual,
                                                         rmsnorm, SwiGLU MLP, residual]
  next token (4 bytes)                   <---  head    rmsnorm, lm_head, argmax
```

* The kernels come from the NKI Library (nkilib) in the Neuron container. The all-layers kernel uses
  the attention block from nkilib's gpt_oss "giga kernel", which names its DMA instructions per layer
  and writes the KV cache in-kernel. That is what lets 36 copies of the layer live in one NEFF
  (recipe and failed attempts: `TACTICS.md`, entries 4 to 6).
* The manifest describes a step as an ordered list of NEFF calls. Each call binds NEFF tensor names to
  resident tensors (weights, KV cache), step inputs, or activations that stay in device memory between
  calls (`rust/usmith-serve/src/executor/staged.rs`). Weights and the KV cache are loaded once and stay
  on device; per step the host writes a few small inputs and reads back the next token.

## Quickstart

CPU only (no Trainium needed):

```bash
pip install -e ".[test,hf]"
python -m pytest -q tests                                   # factory tests
usmith programs campaigns/qwen3-8b-latency                  # verify every bucket program
usmith entitle  campaigns/qwen3-8b-latency --phase decode --bucket 1 --kv-len 2048

# Rust engine on CPU: reference kernels through the Python step worker (toy model)
(cd rust/usmith-serve && USMITH_PYTHON=$(which python) cargo test -- --include-ignored)
(cd rust/usmith-serve && cargo run --release -- --repo ../.. --campaign campaigns/qwen3-8b-latency --toy --port 8000) &
usmith bench --url http://127.0.0.1:8000 --label toy --cores 1 --concurrency 1 --isl 64 --osl 16 --vocab 512 --duration 10
```

On a trn2 host with the Neuron SDK container (NKI 0.8, nkilib, libnrt):

```bash
export NEURON_LOGICAL_NC_CONFIG=1
# compile prep / layers / head and export weights + manifest (~16 GB; put it on local disk or /dev/shm)
python -m engines.qwen3_8b.device build --model-path /path/to/Qwen3-8B -o /dev/shm/qwen3
(cd rust/usmith-serve && cargo build --release --features neuron)
NEURON_RT_VISIBLE_CORES=0 rust/usmith-serve/target/release/usmith-serve \
    --executor nrt --manifest /dev/shm/qwen3/manifest.json --port 8000
curl -s 127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
    -d '{"prompt": "The capital of France is", "max_tokens": 24, "temperature": 0}'
usmith bench --url http://127.0.0.1:8000 --label usmith --cores 1 --concurrency 1 --isl 1024 --osl 512 --duration 300
python scripts/logit_gate.py --campaign campaigns/qwen3-8b-latency --url http://127.0.0.1:8000
```

TP4 (4 NeuronCores):

```bash
export NEURON_LOGICAL_NC_CONFIG=1 NKI_LNC1_SHARED_HBM=1
python -m engines.qwen3_8b.device build-tp4 --model-path /path/to/Qwen3-8B -o /dev/shm/qwen3_tp4
for c in 256 1024 2048; do d=/dev/shm/qwen3_tp4/neff/prefill_$c; mkdir -p $d  # USMITH_TP4_CONTEXT=4096 adds 3584 4096
  NKI_ARTIFACTS_DIR=$d python -m engines.qwen3_8b.device compile-prefill-tp4 $c $d; done
python -m engines.qwen3_8b.device add-prefill-tp4 /dev/shm/qwen3_tp4/manifest.json
NEURON_RT_ROOT_COMM_ID=127.0.0.1:62182 NEURON_RT_VISIBLE_CORES=0-3 rust/usmith-serve/target/release/usmith-serve \
    --executor nrt --manifest /dev/shm/qwen3_tp4/manifest.json --port 8000
```

The server binds 127.0.0.1 only and has no authentication. To reach it from another machine, use an
SSH tunnel: `ssh -L 8000:127.0.0.1:8000 <host>`.

To run a campaign with Claude Code, start it at the repo root on a Trainium host:
"Run campaign qwen3-8b-latency". `CLAUDE.md` and the campaign's `GOAL.md` define the loop and the
success criteria.

## The method, mapped from the paper to Neuron

| µSmith (GPU) | here (Trainium) | state |
|---|---|---|
| Agent loop: GOAL, STATUS, LOOP, TACTICS; keep a change only if faster and every gate passes | `campaigns/<c>/`, `methodology/LOOP.md`, `usmith tactic`, `usmith gates` | in use |
| Entitlement (implicit in the paper) | `usmith entitle`: ideal floor vs as-written floor vs measured, per kernel, step, deployment | in use |
| Static graph IR, verifier, memory planner | `usmith/graph/`: derived data edges, explicit schedule edges (NKI `with_schedule`), verifier, planner | CPU only |
| Kernels written from source | NKI kernels; on device today, nkilib kernels composed in `engines/qwen3_8b/kernels/step.py` | in use |
| One CUDA graph per step | one NEFF per step; today 3 NEFFs per token (prep, all layers, head) | partly |
| Communication inside compute kernels | in-kernel collectives for TP | not yet |
| Benchmark and Pareto frontier vs tuned baselines | `usmith bench`, `usmith pareto` | engine only, no baselines yet |

## Layout

```
usmith/              the factory, shared by every engine
  hw.py, roofline.py, entitle.py   roofs, W/Q tables, entitlement and gap reports
  graph/             step-graph IR, verifier, memory planner, NKI lowering
  kernels/           kernel registry and NumPy reference kernels (the correctness oracle)
  models/qwen3.py    reference step programs, HF weight mapping, safetensors reader
  runtime/           CPU reference engine, step worker for the Rust engine, export (manifests, weights)
  bench/, loop/      benchmark client and Pareto comparison; TACTICS log and gates
rust/usmith-serve/   the serving engine: HTTP server, scheduler, KV pages, step loop
  src/executor/      pyref (CPU reference via Python), nrt (libnrt on NeuronCores), staged (step plans)
  examples/          device probes: single NEFF runner, TP all-reduce probe
engines/qwen3_8b/    the Qwen3-8B engine (agents own it): device.py builds and exports the device step
campaigns/           qwen3-8b-latency (active), qwen3-8b-frontier
methodology/         LOOP, ENTITLEMENT, KERNELS, RUNTIME, SKILLS
scripts/             logit and GSM8K gates, baseline launchers, device probes (scripts/probe)
```
