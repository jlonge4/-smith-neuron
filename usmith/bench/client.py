"""Fixed-concurrency benchmark against any OpenAI-compatible completions server
(this engine, vllm-neuron, sglang-neuron) with the AgentX-style metrics µSmith
reports:

* interactivity  = 1 / inter-token latency, where ITL = (t_last - t_first) /
  (output_tokens - 1); TTFT is excluded (reported separately).
* throughput per core = (input + output tokens) / wall span / NeuronCores used.

N simulated users each loop: send a request, wait for it to finish, send the
next (closed loop), for ``duration`` seconds. Prompts are random token ids so
every engine sees exactly ISL tokens; responses are forced to OSL tokens with
``ignore_eos``. Use the same ``--cores`` accounting for every engine.

For agentic multi-turn traces, use the AgentX replayer
(github.com/jlonge4/agentx-harness, aiperf-based) and feed its export to
``pareto.py`` -- but note Qwen3-8B's context window is far below AgentX's
~219K-token average request, so this synthetic load is the default here.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import time
from pathlib import Path

import aiohttp
import numpy as np


async def one_request(session, url, model, prompt_ids, osl, use_text):
    body = {"model": model, "prompt": prompt_ids, "max_tokens": osl, "stream": True, "temperature": 0,
            "ignore_eos": True, "stream_options": {"include_usage": True}}
    if use_text:
        body["prompt"] = " ".join(f"w{t}" for t in prompt_ids)
    t0 = time.perf_counter()
    t_first = t_last = None
    chunks = 0
    usage = None
    async with session.post(f"{url}/v1/completions", json=body) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}: {await resp.text()}")
        buf = b""
        async for raw in resp.content.iter_any():
            buf += raw
            while b"\n\n" in buf:
                ev, buf = buf.split(b"\n\n", 1)
                line = ev.decode().strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    continue
                msg = json.loads(data)
                if msg.get("usage"):
                    usage = msg["usage"]
                ch = msg.get("choices") or []
                if ch and ch[0].get("text"):
                    now = time.perf_counter()
                    t_first = t_first or now
                    t_last = now
                    chunks += 1
    n_out = (usage or {}).get("completion_tokens") or chunks
    n_in = (usage or {}).get("prompt_tokens") or len(prompt_ids)
    itl = (t_last - t_first) / (n_out - 1) if (t_first is not None and t_last is not None and n_out > 1) else None
    return {"t_start": t0, "ttft": (t_first - t0) if t_first else None, "itl": itl,
            "n_in": n_in, "n_out": n_out, "t_end": time.perf_counter(), "stream_chunks": chunks}


async def run(url, model, concurrency, duration, isl, osl, vocab, use_text=False, warmup=1, seed=0):
    """Warm every user (unmeasured), then run all users closed-loop for ``duration`` s."""
    rng = random.Random(seed)
    results = []
    timeout = aiohttp.ClientTimeout(total=None)

    def prompt():
        return [rng.randrange(vocab) for _ in range(isl)]

    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0)) as s:
        await asyncio.gather(*(one_request(s, url, model, prompt(), osl, use_text)
                               for _ in range(concurrency * warmup)))
        deadline = time.perf_counter() + duration

        async def user(uid):
            while time.perf_counter() < deadline:
                r = await one_request(s, url, model, prompt(), osl, use_text)
                r["user"] = uid
                results.append(r)

        await asyncio.gather(*(user(i) for i in range(concurrency)))
    return results


def summarize(results, cores, label, concurrency):
    done = [r for r in results if r["itl"]]
    if not done:
        raise RuntimeError("no completed requests in the window")
    span = max(r["t_end"] for r in results) - min(r["t_start"] for r in results)
    inter = np.array([1.0 / r["itl"] for r in done])
    ttft = np.array([r["ttft"] for r in done])
    toks = sum(r["n_in"] + r["n_out"] for r in results)
    out_toks = sum(r["n_out"] for r in results)
    single_token_chunks = np.mean([r["stream_chunks"] >= r["n_out"] - 1 for r in done])
    return {
        "label": label, "concurrency": concurrency, "requests": len(results), "cores": cores,
        "span_s": span,
        "interactivity_p50": float(np.percentile(inter, 50)),
        "interactivity_p90": float(np.percentile(inter, 10)),  # p90 *latency* = 10th pct of rate
        "ttft_p50_s": float(np.percentile(ttft, 50)), "ttft_p90_s": float(np.percentile(ttft, 90)),
        "throughput_per_core": toks / span / cores,
        "output_tok_s": out_toks / span,
        "note": "" if single_token_chunks > 0.9 else "server batches tokens per SSE chunk; usage counts used",
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--label", required=True, help="engine label, e.g. usmith-v3 / vllm-neuron / sglang-neuron")
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1])
    ap.add_argument("--duration", type=float, default=120)
    ap.add_argument("--isl", type=int, default=1024)
    ap.add_argument("--osl", type=int, default=256)
    ap.add_argument("--vocab", type=int, default=151000)
    ap.add_argument("--cores", type=int, required=True, help="NeuronCores the deployment occupies")
    ap.add_argument("--text-prompts", action="store_true", help="send text instead of token ids")
    ap.add_argument("--out", default="bench_results.jsonl")
    a = ap.parse_args(argv)
    for c in a.concurrency:
        res = asyncio.run(run(a.url, a.model, c, a.duration, a.isl, a.osl, a.vocab, a.text_prompts))
        s = summarize(res, a.cores, a.label, c)
        s.update({"isl": a.isl, "osl": a.osl})
        print(json.dumps(s))
        with Path(a.out).open("a") as f:
            f.write(json.dumps(s) + "\n")


if __name__ == "__main__":
    main()
