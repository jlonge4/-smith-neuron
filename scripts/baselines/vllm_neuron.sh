#!/usr/bin/env bash
# vllm-neuron baseline for Qwen3-8B. Flags follow the vLLM Neuron plugin docs;
# check the current Qwen3 recipe for your SDK before tuning
# (awsdocs-neuron.readthedocs-hosted.com -> vLLM Neuron -> Model Recipes).
# Tune per GOAL.md; record every config under campaigns/<c>/baselines/vllm-neuron/.
set -euo pipefail
MODEL=${MODEL:-/models/Qwen3-8B}
PORT=${PORT:-8001}
TP=${TP:-4}
MAX_SEQS=${MAX_SEQS:-1}
CTX=${CTX:-4096}
export NEURON_RT_VISIBLE_CORES=${CORES:-0-3}
export VLLM_NEURON_COMPILATION_TIMEOUT=${VLLM_NEURON_COMPILATION_TIMEOUT:-1800}

vllm serve "$MODEL" --tensor-parallel-size "$TP" --max-num-seqs "$MAX_SEQS" --max-model-len "$CTX" \
  --dtype bfloat16 --host 127.0.0.1 --port "$PORT" ${EXTRA_ARGS:-} &
echo $! > /tmp/vllm_neuron.pid
until curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; do sleep 10; done
echo "vllm-neuron up on :$PORT  ->  usmith bench --url http://127.0.0.1:$PORT --label vllm-neuron --cores 4 ..."
