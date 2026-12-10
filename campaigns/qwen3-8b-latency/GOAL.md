# GOAL: Qwen3-8B, single-user decode latency on Trainium

Machine-readable details: `campaign.yaml`. This file is the definition of
success for the whole campaign. Agents do not change it. Propose changes under
"Questions for the human" in `STATUS.md`.

## Objective

Build a serving engine specialized for **Qwen/Qwen3-8B (bf16)** on **Trainium**
that serves **one user faster than the best tuned vllm-neuron and sglang-neuron
deployments on the same NeuronCores**.

* **Primary metric:** p90 interactivity (output tok/s per user, TTFT excluded) at concurrency 1,
  ISL 1024 / OSL 512, 300 s window, median of 3 repeats (`usmith bench`).
* **Secondary metrics:** p90 TTFT at concurrency 1 (report it; it must not regress by more than 20%
  versus the best baseline), and decode step time against the ideal floor (`usmith entitle`).
* **Success:** the primary metric beats the best baseline by a margin larger than the run-to-run spread
  of both, with every gate passing.
* **Stretch:** decode step within 15% of the measured-roof ideal floor.

## Hardware and budget

* **Hardware:** Trn2 (trn2.3xlarge). LNC1 or LNC2 is a deployment choice: measure both and keep the
  faster (`hardware: trn2-lnc1` is the current setting). Changed from Trn3 by the human
  on 2026-12-10 (STATUS, "Changes approved by the human"). Confirm that sglang-neuron's Trn2 support
  covers Qwen3-8B before using it as a baseline.
* **Budget:** 4 NeuronCores for the engine and for each baseline (both baselines' Qwen3-8B recipes use
  TP4). Changing the core count is a GOAL change.
* **Time budget:** 7 days.

## Rules

* **Same model math.** bf16 weights and activations, fp32 accumulation. Any lower precision is out of
  scope for this campaign.
* **No speculative decoding.** Wins must be engine wins. Campaign 2 may add speculation if both
  baselines run it too.
* **Greedy decoding** (temperature 0) for every engine in every measurement.
* **Fair baselines.** Each baseline gets a documented tuning budget before any comparison: its
  published Qwen3-8B recipe, plus a sweep of TP in {4} (budget-bound), max running requests, prefill
  chunk size, and whatever async or overlap options the framework documents. Record the configs and
  their results in `baselines/`. The best configuration of each is the baseline.
* **Correctness gates** (all must pass for a change to be kept): unit tests, kernel tests against the
  reference at every bucket shape, the real-checkpoint logit gate (greedy tokens identical to the
  reference for the first 64 tokens on the gate prompts; top-1 agreement >= 99% over 2,048 positions),
  and a fresh-subagent review. At milestones: GSM8K accuracy within 1.0 point of the best baseline.

## Phases

### Phase 0: bring-up (the factory on this host)
1. Install the Neuron agentic development skills (`scripts/install_skills.sh`).
2. **Measure the roofs** (ENTITLEMENT.md, Day 4): copy-kernel HBM bandwidth, resident-matmul TE peak, and
   small-collective latency at TP4. Write `roofs.json`, then run `usmith entitle` for decode B=1.
3. **Baselines:** bring up vllm-neuron and sglang-neuron per their recipes, tune them per the rules,
   then benchmark and record. Profile one decode step of each (the vllm-neuron profiling skills) and
   attribute their gap against the same ideal floor. That tells us where the baselines lose time.
4. **v0 engine on device:** write NKI kernels for every op in the v0 program (start from NKI Library
   kernels), test each against the reference, validate the `usmith lower` calling convention, compile
   one NEFF per bucket, and run with the Rust engine (`rust/usmith-serve`, executor `nrt`). Pass every gate.
5. First benchmark of v0, entitlement and gap attribution, and the first ranked list of directions in
   STATUS.

### Phase 1: the loop (methodology/LOOP.md) until success or budget.
