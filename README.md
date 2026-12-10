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

Measured on one trn2.3xlarge, Qwen3-8B, TP1, batch 1, one NeuronCore at LNC1. The whole forward pass
runs on device and is served by the Rust engine over its OpenAI-compatible API.

| engine version | NEFFs per token | decode step | interactivity p90 (ISL 1024 / OSL 512) | TTFT p90 |
|---|---|---|---|---|
| v1: all 36 layers in one NEFF | 3 | 42.2 ms | 22.8 tok/s | 44.8 s |
| v0: one NEFF per attention / MLP | 74 | 49.6 ms | 19.9 tok/s | 51.4 s |
| floor at the measured HBM roof (648 GB/s copy kernel, `usmith entitle`) | | 23.8 ms | | |

Greedy output is coherent ("The capital of France is" -> " Paris. The capital of Italy is Rome. ...").
Raw results: `campaigns/qwen3-8b-latency/bench/`. Details and the ranked list of next steps:
`campaigns/qwen3-8b-latency/STATUS.md`. Everything tried, kept or dropped: `TACTICS.md` there.

Not done yet:
* **Correctness gate:** the logit gate against the fp32 CPU reference does not pass (top-1 agreement
  0.82; the gate requires identical greedy tokens for 64 steps and 99% agreement).
* **TP4:** the campaign's budget is 4 NeuronCores; everything above uses one.
* **Prefill:** prompts run one token per step, which is why TTFT is ~45 s.
* **Kernel efficiency:** the step runs at ~55% of the measured HBM roof.
* **Baselines:** vllm-neuron and sglang-neuron are not benchmarked yet, so there is no comparison.
* **Generation from the step graph:** the device kernels are written in `engines/qwen3_8b/device.py`;
  `usmith lower` (step graph -> one NKI step kernel) is not used on device yet.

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
