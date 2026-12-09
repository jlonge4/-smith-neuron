"""GSM8K accuracy gate (milestones): greedy 5-shot on an OpenAI-compatible
completions endpoint, compared with the best baseline's saved score.

  python scripts/gsm8k_gate.py --url http://127.0.0.1:30000 --save baselines/gsm8k.json   # baseline
  python scripts/gsm8k_gate.py --url http://127.0.0.1:8000 --baseline baselines/gsm8k.json --max-drop 1.0
"""
import argparse
import asyncio
import json
import re
import sys

import aiohttp


def load_gsm8k(limit):
    from datasets import load_dataset  # pip install datasets (campaign host)
    ds = load_dataset("openai/gsm8k", "main")
    return list(ds["train"].select(range(5))), list(ds["test"].select(range(limit)))


def answer(text):
    m = re.findall(r"-?\d[\d,]*\.?\d*", text.split("Question:")[0])
    return m[-1].replace(",", "").rstrip(".") if m else None


async def main_async(a):
    shots, test = load_gsm8k(a.limit)
    prefix = "".join(f"Question: {s['question']}\nAnswer: {s['answer']}\n\n" for s in shots)
    sem = asyncio.Semaphore(a.concurrency)
    correct = 0

    async def one(s, ex):
        nonlocal correct
        async with sem:
            body = {"model": a.model, "prompt": prefix + f"Question: {ex['question']}\nAnswer:",
                    "max_tokens": 256, "temperature": 0, "stop": ["Question:"]}
            async with s.post(f"{a.url}/v1/completions", json=body) as r:
                out = (await r.json())["choices"][0]["text"]
        gold = ex["answer"].split("####")[-1].strip().replace(",", "")
        correct += answer(out) == gold

    async with aiohttp.ClientSession() as s:
        await asyncio.gather(*(one(s, ex) for ex in test))
    return 100.0 * correct / len(test)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--limit", type=int, default=1319)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--save")
    ap.add_argument("--baseline")
    ap.add_argument("--max-drop", type=float, default=1.0)
    a = ap.parse_args()
    acc = asyncio.run(main_async(a))
    print(f"gsm8k accuracy: {acc:.2f}%")
    if a.save:
        with open(a.save, "w") as f:
            json.dump({"accuracy": acc, "url": a.url, "limit": a.limit}, f)
    if a.baseline:
        with open(a.baseline) as f:
            base = json.load(f)["accuracy"]
        ok = acc >= base - a.max_drop
        print(f"baseline {base:.2f}% -> {'PASS' if ok else 'FAIL'} (max drop {a.max_drop})")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
