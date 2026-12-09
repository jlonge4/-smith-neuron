# GOAL: Qwen3-8B, the whole throughput/interactivity frontier

Starts after `qwen3-8b-latency` reaches success or its budget. **Read
`../qwen3-8b-latency/TACTICS.md` and `STATUS.md` first.** Kernels, program edits and lessons carry over.

## Objective

Push the Pareto frontier of **throughput per NeuronCore** against **p90
interactivity** for Qwen3-8B (bf16) above the frontier of the best tuned
vllm-neuron and sglang-neuron deployments.

* **Workload:** ISL 1024 / OSL 512, closed-loop users at concurrency {1, 2, 4, 8, 16, 32, 64},
  300 s windows (`usmith bench`), greedy.
* **Success:** at every interactivity level of the best baseline frontier, the engine delivers more
  throughput per core (`usmith pareto ... --engine usmith --baselines vllm-neuron sglang-neuron` reports
  `beats_everywhere: true`), with all gates passing.
* **Deployments:** each frontier point may use its own deployment: TP 1/2/4/8, aggregated or
  prefill/decode disaggregated (on one instance), any bucket set, with at most 8 NeuronCores per
  deployment. Throughput is per core, so a smaller deployment that is more efficient wins on its own.

## Rules

Same as the latency campaign (same model math, no speculative decoding, greedy, fair baselines tuned
over the same deployment space, gates including GSM8K at milestones), plus:

* The baselines get the same deployment freedom: their documented TP options, disaggregated serving
  where the framework supports it, and batch and chunk settings.
* Decode at batch > 1 moves toward the ridge. Re-entitle at every bucket. Directions that win at B=1
  (bandwidth) and at B=64 (compute and attention KV traffic) differ, so record which bucket each tactic
  targets.
