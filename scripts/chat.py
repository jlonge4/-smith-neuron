"""Interactive multi-turn chat with a local usmith-serve (Qwen3 chat template, thinking off, greedy).

    python scripts/chat.py [--url http://127.0.0.1:8040] [--max-tokens 512]

Replies stream token by token and stop at end of turn (the server defaults ignore_eos to true for
benchmarks). A pasted block of several lines is one message. When the history plus the reply budget
would pass the context, the oldest turns are dropped. Commands: /reset clears the history, /quit exits.
"""

import argparse
import json
import os
import select
import sys
import time
import urllib.request


def read_message():
    """One message: everything typed or pasted until input pauses for 50 ms. Reads the raw file descriptor
    because Python's buffered stdin would hide the rest of a paste from select."""
    print("\nyou> ", end="", flush=True)
    fd, buf = sys.stdin.fileno(), b""
    while True:
        chunk = os.read(fd, 65536)
        if not chunk:
            if not buf:
                raise EOFError
            break
        buf += chunk
        if buf.endswith(b"\n") and not select.select([fd], [], [], 0.05)[0]:
            break
    return buf.decode(errors="replace").strip()


def counter(path):
    """Token counter for the context check: the model's tokenizer if available, else ~3 chars per token."""
    try:
        from tokenizers import Tokenizer

        t = Tokenizer.from_file(path)
        return lambda text: len(t.encode(text).ids)
    except Exception:  # noqa: BLE001
        return lambda text: len(text) // 3 + 1


def prompt(hist):
    p = "".join(f"<|im_start|>{role}\n{text}<|im_end|>\n" for role, text in hist)
    return p + "<|im_start|>assistant\n<think>\n\n</think>\n\n"


def stream(url, text, max_tokens):
    """Yield text pieces as the server produces them; returns (n_tokens, ttft_s, total_s) via StopIteration."""
    body = json.dumps({"prompt": text, "max_tokens": max_tokens, "temperature": 0, "stream": True, "ignore_eos": False}).encode()
    req = urllib.request.Request(f"{url}/v1/completions", data=body, headers={"Content-Type": "application/json"})
    t0, ttft, n = time.time(), None, 0
    with urllib.request.urlopen(req, timeout=900) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"):
                continue
            d = json.loads(line[5:])
            if "error" in d:
                raise RuntimeError(d["error"])
            if d["choices"][0].get("finish_reason") is not None:  # final event, carries no token
                continue
            piece = d["choices"][0].get("text", "")
            n += 1
            if ttft is None:
                ttft = time.time() - t0
            yield piece
    return n, ttft or 0.0, time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8040")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--context", type=int, default=2048, help="server context length (prompt + reply)")
    ap.add_argument("--tokenizer", default="/dev/shm/models/Qwen3-8B/tokenizer.json")
    a = ap.parse_args()
    count = counter(a.tokenizer)
    hist = []
    while True:
        try:
            msg = read_message()
        except (EOFError, KeyboardInterrupt):
            break
        if not msg:
            continue
        if msg == "/quit":
            break
        if msg == "/reset":
            hist.clear()
            print("(history cleared)")
            continue
        hist.append(("user", msg))
        dropped = 0
        while len(hist) > 1 and count(prompt(hist)) + a.max_tokens > a.context:
            hist.pop(0)
            dropped += 1
        if count(prompt(hist)) + a.max_tokens > a.context:
            hist.pop()
            print(f"(message too long: over {a.context - a.max_tokens} tokens with a {a.max_tokens}-token reply budget)")
            continue
        if dropped:
            print(f"(dropped {dropped} oldest turn(s) to fit the {a.context}-token context)")
        print("\nqwen> ", end="", flush=True)
        reply, gen = [], stream(a.url, prompt(hist), a.max_tokens)
        try:
            while True:
                piece = next(gen)
                reply.append(piece)
                print(piece, end="", flush=True)
        except StopIteration as done:
            n, ttft, total = done.value
        except Exception as e:  # noqa: BLE001  keep the session alive on a failed request
            hist.pop()
            print(f"\n(request failed: {e})")
            continue
        hist.append(("assistant", "".join(reply).strip()))
        tpot = (total - ttft) / max(n - 1, 1) * 1000
        cap = f", stopped at the {a.max_tokens}-token cap (--max-tokens)" if n >= a.max_tokens else ""
        print(f"\n[{n} tokens, first token {ttft * 1000:.0f} ms, {tpot:.1f} ms/token after{cap}]")


if __name__ == "__main__":
    main()
