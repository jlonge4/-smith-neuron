# µSmith for Trainium (usmith-neuron)

An agentic factory for **made-to-order serving engines on AWS Trainium**, after
[µSmith: An Agentic Factory for the Fastest Specialized LLM Serving Engines](https://arxiv.org/abs/2612.02898)
(Ding, Su, et al., NVIDIA / University of Toronto, 2026).

General-purpose engines like vllm-neuron and sglang-neuron are built from shared parts so they can
serve many models. µSmith's bet is that coding agents can drop that generality: they can build and
then relentlessly optimize one engine for **one model, one hardware target and one workload**, across
every abstraction boundary. This repo ports the method to Neuron. Every decision is driven by
**hardware entitlement**: derive how fast a step can run, measure how fast it does run, and explain the
gap. The method follows the
[Hardware Entitlement to Roofline curriculum](https://groundedai.tech/blog/hardware-entitlement-roofline-curriculum/)
and uses the [Neuron agentic development skills](https://github.com/aws-neuron/neuron-agentic-development).

First target: **Qwen/Qwen3-8B**, to beat tuned **vllm-neuron** and **sglang-neuron** deployments.

## The method, mapped from the paper to Neuron

| µSmith (GPU) | here (Trainium) |
|---|---|
| Agentic loop: GOAL.md, STATUS.md, LOOP.md, TACTICS.md; coordinator + subagents; keep only if faster and gated | same: `campaigns/<c>/`, `methodology/LOOP.md`, `usmith tactic`, `usmith gates` |
| Graph IR: explicit static graph of kernels; edges derived from reads/writes; completion vs programmatic (PDL) edges | `usmith/graph/ir.py`: derived data edges, plus explicit `runtime` / `schedule` edges, which map to NKI `with_schedule` dependency kinds |
| Verifier + memory planner that never adds an edge | `graph/verify.py` (also enforces NKI's "no schedule dep across data flow" rule), `graph/memplan.py` |
| Kernels from source (CUDA/PTX, CuTe DSL, CAKE) | NKI, compiled by the NKI compiler, which keeps the author's execution order and allocation; `methodology/KERNELS.md` |
| One CUDA graph per step, no host sync | one NKI step kernel, so one NEFF per bucket (`usmith lower`); runtime work on per-NEFF scheduling and teardown, async NRT, device-side tokens (`methodology/RUNTIME.md`) |
| Comm written into compute kernels | `nki.collectives` inside the step kernel, ordered with schedule edges |
| Profiling at the level of the gain | request path (`/stats`), step (per-node times via `<node>::` instruction names), kernel (engine timeline); Neuron Explorer via the skills |
| (implicit) | **Entitlement** at kernel, step and deployment level (`usmith entitle`): ideal floor vs as-written floor vs measured |
| AgentX benchmark, Pareto frontier vs InferenceX | `usmith bench` (same metrics: interactivity excluding TTFT, throughput per core) and `usmith pareto` vs tuned baselines |

## What works today (tested on CPU: `python -m pytest -q tests`, and `cargo test` in `rust/usmith-serve`)

* **Entitlement arithmetic** reproduces every worked number in the curriculum (Days 1-6, including the
  LNC=2 per-physical-core loads).
* **Qwen3 step programs** (prefill and decode, paged KV, TP layout) built from reference kernels. They
  **match HuggingFace `Qwen3ForCausalLM` logits** and greedy generation, including scattered pages,
  chunked prefill with prefix reuse, and concurrent batched requests with padding.
* **Graph IR:** derived edges, verifier, `fuse` edits that stay equivalent, a memory planner with a
  proof check, and critical path.
* **Reference runtime + benchmark:** the Python engine (continuous batching with buckets, the oracle the
  Rust engine must match), a fixed-concurrency client and Pareto comparison.
* **Loop tooling:** the TACTICS log, gate runner and NKI step-kernel lowering (source generation).
* **Rust serving engine** (`rust/usmith-serve`): OpenAI-compatible server, continuous batching, KV pages
  and the step loop. On CPU it drives the reference kernels through the Python step worker and matches
  the Python engine token for token (`tests/parity.rs`). The `nrt` executor (feature `neuron`) loads one
  NEFF per bucket per rank with libnrt, or a staged step: an ordered list of NEFF calls that pass
  activations in device buffers (`executor/staged.rs`).

**On hardware so far** (trn2.3xlarge): `usmith-serve` serves Qwen3-8B with the whole forward pass on
device (TP1, B=1, one NeuronCore at LNC1; `engines/qwen3_8b/device.py`, nkilib kernels) as 3 NEFF
calls per token: embedding + RoPE gathers, all 36 decoder layers in one NEFF (KV written in-kernel),
and final norm + lm_head + argmax. The decode step is 42.2 ms against a ~23.4 ms floor from a measured
648 GB/s HBM copy roof. Prefill runs one token per step, so TTFT at ISL 1024 is ~43 s. The logit gate
does not pass yet. Not yet on device: the campaign's TP4 layout, a prefill kernel, generating the
all-layers kernel from the step graph (`usmith lower`), and any benchmark against the baselines.
Details: `campaigns/qwen3-8b-latency/STATUS.md`.

## Quickstart

```bash
pip install -e ".[test,hf]"
python -m pytest -q tests                                   # factory tests (CPU)
usmith programs campaigns/qwen3-8b-latency                  # verify every bucket program
usmith entitle  campaigns/qwen3-8b-latency --phase decode --bucket 1 --kv-len 2048

# Serving engine (Rust). On CPU it runs the reference kernels through the Python step worker.
(cd rust/usmith-serve && USMITH_PYTHON=$(which python) cargo test -- --include-ignored)   # unit, server, parity
(cd rust/usmith-serve && cargo run --release -- --repo ../.. --campaign campaigns/qwen3-8b-latency --toy --port 8000) &
usmith bench --url http://127.0.0.1:8000 --label toy --cores 1 --concurrency 1 2 --isl 64 --osl 16 --vocab 512 --duration 10
# Neuron host: usmith lower + compile one NEFF per bucket, then
#   usmith export campaigns/qwen3-8b-latency --model-path /models/Qwen3-8B -o build/
#   cargo run --release --features neuron -- --executor nrt --manifest build/manifest.json
```

On a Trainium host, start a campaign with Claude Code at the repo root:
"Run campaign qwen3-8b-latency". `CLAUDE.md` and the campaign's `GOAL.md` take it from there.

## Layout

```
usmith/            the factory (shared by every engine)
  hw.py            roofs: spec vs measured, per logical core, LNC-scoped
  roofline.py      W, Q tables, T_best/T_worst, gap report (the curriculum)
  entitle.py       step-level entitlement + structure/execution gap split
  graph/           IR, verifier, memory planner, NKI step-kernel lowering
  kernels/         registry + NumPy reference kernels (the correctness oracle)
  models/qwen3.py  v0 step programs + HF weight mapping
  runtime/         CPU reference executor, reference engine (scheduler, pages), stepworker (CPU steps
                   for Rust), export (manifest + per-rank weights for Rust)
rust/usmith-serve/ the serving engine: server, scheduler, KV pages, step loop; executors pyref and nrt
  bench/           benchmark client, Pareto comparison
  loop/            TACTICS log, gates
engines/qwen3_8b/  the made-to-order engine; the agents own it
campaigns/         qwen3-8b-latency (first), qwen3-8b-frontier
methodology/       LOOP, ENTITLEMENT, KERNELS, RUNTIME, SKILLS
scripts/           baselines (vllm-neuron, sglang-neuron), GSM8K and logit gates, skill install
```
