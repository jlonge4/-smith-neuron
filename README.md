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

Measured on one trn2.3xlarge, Qwen3-8B, batch 1, at LNC1. The whole forward pass runs on device and is
served by the Rust engine over its OpenAI-compatible API.

### TP4 (4 NeuronCores), current

| | measured | notes |
|---|---|---|
| decode step (36 layers in one NEFF) | 18.3 ms exec p50 | floor 5.93 ms (`usmith entitle --tp 4`) |
| prefill, 1024 tokens (36 layers in one NEFF) | 88.9 ms | kernel time, median of 10 |
| prefill, 256 tokens | 25.7 ms | kernel time; 32.3 ms step in the server |
| TTFT, 201-token prompt | 0.033 s | was 3.71 s with one token per step |
| `usmith bench` ISL 1024 / OSL 512, concurrency 1 | 54.3 tok/s interactivity p90 (18.4 ms/token), TTFT p90 0.106 s | one 304 s run, 32 requests (`campaigns/qwen3-8b-latency/bench/tp4_lnc1_isl1024_osl512.jsonl`) |

Decode is 2.3x faster than TP1. Greedy output matches the one-token-per-step path ("The capital of France is" -> " Paris. The capital of
Italy is Rome. ...").
For reference, vllm-neuron 0.24 at TP4, LNC2 (8 physical cores) measured TPOT 70.9 ms and TTFT 242 ms
at 3500 input tokens: usmith decode is 3.9x faster on half the physical cores. The 3500-token TTFT
comparison needs the 4096-token context build (`USMITH_TP4_CONTEXT=4096`), in progress.

How TP4 works at LNC1: at LNC1 an `nl.shared_hbm` tensor is one buffer shared by the two cores of an
HBM pair, and nkilib keeps intermediates there, so the engine traces nkilib calls with `shared_hbm`
mapped to private HBM (`_private_shared_hbm`, `engines/qwen3_8b/kernels/step.py`). Prefill is one NEFF
per chunk bucket (`engines/qwen3_8b/kernels/prefill_tp4.py`): embedding gather, 36 x [qkv_cte,
attention_cte, o_proj, all-reduce, mlp_cte, all-reduce], and the head on the last row. It writes the
same resident KV cache that decode reads.

### TP1 (1 NeuronCore), earlier

| engine version | NEFFs per token | decode step | interactivity p90 (ISL 1024 / OSL 512) | TTFT p90 |
|---|---|---|---|---|
| v1: all 36 layers in one NEFF | 3 | 42.2 ms | 22.8 tok/s | 44.8 s |
| v0: one NEFF per attention / MLP | 74 | 49.6 ms | 19.9 tok/s | 51.4 s |
| floor at the measured HBM roof (648 GB/s copy kernel, `usmith entitle`) | | 23.8 ms | | |

Raw results: `campaigns/qwen3-8b-latency/bench/`. Details and the ranked list of next steps:
`campaigns/qwen3-8b-latency/STATUS.md`. Everything tried, kept or dropped: `TACTICS.md` there.

Not done yet:
* **Benchmark at TP4:** `usmith bench` against vllm-neuron at 3500 input tokens. This needs a context
  longer than 2048 and attention over earlier chunks (prompts up to 2048 run as one chunk today).
* **Correctness gate:** the logit gate against the fp32 CPU reference does not pass yet (TP1 run:
  top-1 agreement 0.82).
* **Kernel efficiency:** decode runs at about 3x its TP4 floor; the MLP is the largest gap (TACTICS T014).
* **TP8 and LNC2:** TP8 at LNC1 prefill is 1.5x faster than TP4 at 1024 tokens (2-layer timing); not
  verified or wired.
* **Generation from the step graph:** the device kernels are written in `engines/qwen3_8b/`;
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

TP4 (4 NeuronCores):

```bash
export NEURON_LOGICAL_NC_CONFIG=1 NKI_LNC1_SHARED_HBM=1
python -m engines.qwen3_8b.device build-tp4 --model-path /path/to/Qwen3-8B -o /dev/shm/qwen3_tp4
for c in 256 1024 2048; do d=/dev/shm/qwen3_tp4/neff/prefill_$c; mkdir -p $d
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
