"""Real-checkpoint logit gate: the engine (any executor) vs the CPU reference
programs on the same weights.

Checks, on fixed prompts: greedy tokens identical for the first --tokens steps,
and top-1 agreement >= --min-top1 over all positions. The CPU reference itself
is gated against HuggingFace in tests/test_qwen3_equivalence.py, so this
compares the Neuron engine to a trusted oracle without needing HF at gate time.

  python scripts/logit_gate.py --campaign campaigns/qwen3-8b-latency --executor nrtpy --manifest build/manifest.json
"""
import argparse
import sys

import numpy as np

from usmith.campaign import load
from usmith.models.qwen3 import QWEN3_8B, Qwen3Config, load_hf_checkpoint
from usmith.runtime.engine import Engine
from usmith.runtime.executor import CpuExecutor, NrtpyExecutor

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "Explain the difference between a mutex and a semaphore in two sentences.",
    "Trainium is",
]


def generate(executor, camp, prompts_ids, n):
    eng = Engine(executor, camp.layout, camp.decode_buckets(), camp.prefill_buckets(), max_running=1)
    outs = []
    for ids in prompts_ids:
        r = eng.submit(ids, n)
        eng.run_until_idle()
        outs.append(r.output)
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--executor", choices=["cpu", "nrtpy"], default="nrtpy")
    ap.add_argument("--manifest")
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--min-top1", type=float, default=0.99)
    a = ap.parse_args()
    camp = load(a.campaign)
    path = camp.cfg["model_path"]
    mcfg = Qwen3Config.from_hf(path) if path else QWEN3_8B
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    ids = [tok.encode(p) for p in PROMPTS]
    weights = load_hf_checkpoint(path, mcfg, camp.layout)
    progs = camp.programs(mcfg)
    ref = generate(CpuExecutor(progs, weights), camp, ids, a.tokens)
    if a.executor == "cpu":
        got = ref
    else:
        import json
        got = generate(NrtpyExecutor(progs, json.load(open(a.manifest)), weights), camp, ids, a.tokens)
    agree = np.mean([x == y for r, g in zip(ref, got) for x, y in zip(r, g)])
    exact = all(r == g for r, g in zip(ref, got))
    print(f"exact greedy match: {exact}; top-1 agreement {agree:.4f}")
    sys.exit(0 if exact and agree >= a.min_top1 else 1)


if __name__ == "__main__":
    main()
