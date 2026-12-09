#!/usr/bin/env bash
# sglang-neuron baseline for Qwen3-8B (from the sglang-neuron v0.1.0 README recipe).
# Tune per GOAL.md: record every config you try under campaigns/<c>/baselines/sglang-neuron/.
# Requires the sglang-neuron container image or a from-source install (Neuron SDK 2.33).
set -euo pipefail
MODELS=${MODELS:-/models}
CACHE=${CACHE:-/cache}
IMAGE=${IMAGE:-public.ecr.aws/neuron/pytorch-inference-sglang-neuron:v0.1.0-neuron-py314-sdk-2.33.0-ubuntu26.04}
PORT=${PORT:-30000}
TP=${TP:-4}
MAX_RUNNING=${MAX_RUNNING:-64}
CHUNK=${CHUNK:-2048}
CTX=${CTX:-4096}
CORES=${CORES:-0-3}   # pin to the campaign's NeuronCores; the engine runs on the same cores in its own runs

DEVICES=$(for d in /dev/neuron*; do printf -- "--device %s " "$d"; done)
docker run -d --name sglang-qwen3 --init --ipc=host --cap-add SYS_NICE -p 127.0.0.1:${PORT}:${PORT} $DEVICES \
  -v "$MODELS":/models:ro -v "$CACHE":/cache \
  -e NEURON_RT_VISIBLE_CORES="$CORES" \
  -e TORCH_NEURONX_NEFF_CACHE_DIR=/cache/neff -e TORCH_NEURONX_HLO_CACHE_DIR=/cache/hlo \
  -e NKI_COMPILE_CACHE_URL=/cache/nki \
  "$IMAGE" python3 -m sglang.launch_server --model-path /models/Qwen3-8B --tp-size "$TP" \
  --context-length "$CTX" --chunked-prefill-size "$CHUNK" --max-running-requests "$MAX_RUNNING" \
  --max-total-tokens 266240 --mem-fraction-static 0.6 --host 0.0.0.0 --port "$PORT"

echo "waiting for /health (first start compiles every graph)"
until curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null; do sleep 10; done
echo "sglang-neuron up on :$PORT  ->  usmith bench --url http://127.0.0.1:$PORT --label sglang-neuron --cores 4 ..."
