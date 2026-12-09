"""Minimal OpenAI-compatible completions server for an Engine.

POST /v1/completions  {prompt: str | [int], max_tokens, stream, ignore_eos, temperature}
GET  /health
GET  /stats           per-phase host vs exec time, padding fraction

Greedy only (the step program samples with argmax on device); a request with
temperature > 0 is rejected rather than silently answered greedily.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time

from aiohttp import web

from .engine import Engine


class ByteTokenizer:
    """Fallback tokenizer for tests and toy models."""

    def __init__(self, vocab: int):
        self.vocab = vocab

    def encode(self, text: str) -> list:
        return [b % self.vocab for b in text.encode()] or [0]

    def decode(self, ids: list) -> str:
        return "".join(chr(32 + (i % 95)) for i in ids)


def make_app(engine: Engine, tokenizer, model_name: str = "usmith") -> web.Application:
    app = web.Application()
    stop = threading.Event()
    thread = threading.Thread(target=engine.serve_forever, args=(stop,), daemon=True)

    async def on_start(_):
        thread.start()

    async def on_stop(_):
        stop.set()
        thread.join(timeout=5)

    app.on_startup.append(on_start)
    app.on_cleanup.append(on_stop)

    async def health(_):
        return web.json_response({"status": "ok"})

    async def stats(_):
        return web.json_response(engine.stats())

    async def completions(req: web.Request):
        body = await req.json()
        if float(body.get("temperature", 0) or 0) > 0:
            return web.json_response({"error": "greedy only: set temperature to 0"}, status=400)
        prompt = body.get("prompt", "")
        ids = prompt if isinstance(prompt, list) else tokenizer.encode(prompt)
        max_tokens = int(body.get("max_tokens", 16))
        loop = asyncio.get_running_loop()
        q: asyncio.Queue = asyncio.Queue()

        def on_token(tok):
            loop.call_soon_threadsafe(q.put_nowait, tok)

        try:
            r = engine.submit(ids, max_tokens, ignore_eos=bool(body.get("ignore_eos", True)), on_token=on_token)
        except ValueError as e:
            return web.json_response({"error": str(e)}, status=400)
        rid = f"cmpl-{r.rid}"
        created = int(time.time())
        if not body.get("stream", False):
            toks = []
            while (t := await q.get()) is not None:
                toks.append(t)
            return web.json_response({
                "id": rid, "object": "text_completion", "created": created, "model": model_name,
                "choices": [{"index": 0, "text": tokenizer.decode(toks), "finish_reason": "length"}],
                "usage": {"prompt_tokens": len(ids), "completion_tokens": len(toks),
                          "total_tokens": len(ids) + len(toks)},
            })
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"})
        await resp.prepare(req)
        n = 0
        while (t := await q.get()) is not None:
            n += 1
            chunk = {"id": rid, "object": "text_completion", "created": created, "model": model_name,
                     "choices": [{"index": 0, "text": tokenizer.decode([t]), "finish_reason": None}]}
            await resp.write(f"data: {json.dumps(chunk)}\n\n".encode())
        final = {"id": rid, "object": "text_completion", "created": created, "model": model_name,
                 "choices": [{"index": 0, "text": "", "finish_reason": "length"}],
                 "usage": {"prompt_tokens": len(ids), "completion_tokens": n, "total_tokens": len(ids) + n}}
        await resp.write(f"data: {json.dumps(final)}\n\ndata: [DONE]\n\n".encode())
        await resp.write_eof()
        return resp

    app.router.add_get("/health", health)
    app.router.add_get("/stats", stats)
    app.router.add_post("/v1/completions", completions)
    return app
