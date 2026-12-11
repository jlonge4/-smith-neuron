"""Real-checkpoint logit gate: the running engine vs the CPU reference programs
on the same weights.

Checks, on fixed prompts: greedy tokens identical for the first --tokens steps,
and top-1 agreement >= --min-top1 over all positions. Free-running agreement stops meaning anything after
the first divergence (every later token has a different prefix), so --forced instead feeds the engine the
prompt plus the reference continuation up to each position and compares its next token with the
reference's (teacher forcing): one 1-token request per position. The CPU reference itself
is gated against HuggingFace in tests/test_qwen3_equivalence.py, so this
compares the Neuron engine to a trusted oracle without needing HF at gate time.

The engine under test is the Rust server (``rust/usmith-serve``), queried over
its completions API one prompt at a time. The reference runs the campaign's
programs at TP1 on the full checkpoint, so it is the whole model whatever the
campaign's TP degree.

  python scripts/logit_gate.py --campaign campaigns/qwen3-8b-latency --url http://127.0.0.1:8000
"""
import argparse
import json
import sys
import urllib.request
from dataclasses import replace
from pathlib import Path

import numpy as np

from usmith.campaign import load
from usmith.models.qwen3 import Qwen3Config, load_hf_checkpoint
from usmith.runtime.engine import Engine
from usmith.runtime.executor import CpuExecutor

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "Explain the difference between a mutex and a semaphore in two sentences.",
    "Trainium is",
]


def reference(camp, mcfg, path, prompts_ids, n):
    camp.layout = replace(camp.layout, tp=1)
    weights = load_hf_checkpoint(path, mcfg, camp.layout, rank=0)
    eng = Engine(CpuExecutor(camp.programs(mcfg), weights), camp.layout, camp.decode_buckets(),
                 camp.prefill_buckets(), max_running=1)
    outs = []
    for ids in prompts_ids:
        r = eng.submit(ids, n)
        eng.run_until_idle()
        outs.append(r.output)
    return outs


def reference_hf(path, prompts_ids, n):
    """Greedy continuations from HuggingFace in fp32 on CPU (torch): much faster than the NumPy CPU executor, so
    GOAL's 2,048 forced positions (--tokens 512 on the 4 prompts) are practical. Same oracle family as
    tests/test_qwen3_equivalence.py, which checks the CPU executor against HF."""
    import torch
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32)
    m.eval()
    outs = []
    with torch.no_grad():
        for ids in prompts_ids:
            g = m.generate(torch.tensor([ids]), max_new_tokens=n, min_new_tokens=n, do_sample=False,
                           attention_mask=torch.ones(1, len(ids), dtype=torch.long))
            outs.append(g[0, len(ids):].tolist())
    return outs


def engine_tokens(url, prompts_ids, n):
    outs = []
    for ids in prompts_ids:
        body = json.dumps({"prompt": ids, "max_tokens": n, "temperature": 0, "return_token_ids": True}).encode()
        req = urllib.request.Request(f"{url}/v1/completions", data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as resp:
            outs.append(json.load(resp)["choices"][0]["token_ids"])
    return outs


def forced_tokens(url, prompts_ids, ref):
    """Engine's next token after prompt + ref[:k], for every k (teacher forcing)."""
    outs = []
    for ids, r in zip(prompts_ids, ref):
        outs.append([engine_tokens(url, [ids + r[:k]], 1)[0][0] for k in range(len(r))])
    return outs


def fp32_gaps(path, prompts_ids, ref, got, miss):
    """HF fp32 logits at each forced miss: one forward per prompt over prompt + reference continuation."""
    import torch
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.float32)
    m.eval()
    out = {}
    for p, ids, r, g in zip(PROMPTS, prompts_ids, ref, got):
        ks = [k for q, k in miss if q == p]
        if not ks:
            continue
        with torch.no_grad():
            lg = m(torch.tensor([ids + r])).logits[0]
        for k in ks:
            row = lg[len(ids) + k - 1]
            top2 = torch.topk(row, 2).values
            out[(p, k)] = (f": fp32 logit ref token {row[r[k]]:.3f}, engine token {row[g[k]]:.3f} "
                           f"(gap {row[r[k]] - row[g[k]]:.3f}); fp32 top-1/top-2 gap {top2[0] - top2[1]:.3f}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", required=True)
    ap.add_argument("--url", required=True, help="the engine under test (usmith-serve)")
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--min-top1", type=float, default=0.99)
    ap.add_argument("--ref", choices=["cpu", "hf"], default="cpu",
                    help="reference: the campaign programs on the NumPy CPU executor, or HF fp32 (torch)")
    ap.add_argument("--ref-cache", help="JSON file for the reference tokens: read if present, else written")
    ap.add_argument("--model-path", help="HF snapshot (default: campaign.yaml model_path)")
    ap.add_argument("--forced", action="store_true", help="teacher-forced per-position agreement (see above)")
    ap.add_argument("--fp32-gaps", action="store_true",
                    help="with --forced: at each miss, print the HF fp32 logits of the reference and engine tokens "
                         "(needs torch + transformers), so a near-tie is measured, not assumed")
    a = ap.parse_args()
    camp = load(a.campaign)
    path = a.model_path or camp.cfg["model_path"]
    camp.cfg["model_path"] = path
    mcfg = Qwen3Config.from_hf(path)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(f"{path}/tokenizer.json")
    ids = [tok.encode(p).ids for p in PROMPTS]
    cache = Path(a.ref_cache) if a.ref_cache else None
    key = {"prompts": ids, "tokens": a.tokens, **({"ref": "hf"} if a.ref == "hf" else {})}
    if cache and cache.exists() and json.loads(cache.read_text())["key"] == key:
        ref = json.loads(cache.read_text())["ref"]
    else:
        ref = (reference_hf(path, ids, a.tokens) if a.ref == "hf"
               else reference(camp, mcfg, path, ids, a.tokens))
        if cache:
            cache.write_text(json.dumps({"key": key, "ref": ref}))
    if a.forced:
        got = forced_tokens(a.url, ids, ref)
        miss = [(p, k) for p, r, g in zip(PROMPTS, ref, got) for k, (x, y) in enumerate(zip(r, g)) if x != y]
        agree = 1 - len(miss) / sum(len(r) for r in ref)
        gaps = fp32_gaps(path, ids, ref, got, miss) if a.fp32_gaps else {}
        for p, k in miss:
            print(f"{p[:40]!r}: position {k} differs{gaps.get((p, k), '')}")
        print(f"teacher-forced top-1 agreement {agree:.4f} ({len(miss)} of {sum(len(r) for r in ref)} positions differ)")
        sys.exit(0 if agree >= a.min_top1 else 1)
    got = engine_tokens(a.url, ids, a.tokens)
    for p, r, g in zip(PROMPTS, ref, got):
        first = next((i for i, (x, y) in enumerate(zip(r, g)) if x != y), None)
        where = "identical" if first is None else f"first divergence at token {first}"
        print(f"{p[:40]!r}: {where}")
        if first is not None:
            print(f"  reference: {tok.decode(r[max(0, first - 4):first + 8])!r}")
            print(f"  engine:    {tok.decode(g[max(0, first - 4):first + 8])!r}")
    agree = np.mean([x == y for r, g in zip(ref, got) for x, y in zip(r, g)])
    exact = all(r == g for r, g in zip(ref, got))
    print(f"exact greedy match: {exact}; top-1 agreement {agree:.4f}")
    sys.exit(0 if exact and agree >= a.min_top1 else 1)


if __name__ == "__main__":
    main()
