"""Serving runtime: requests, KV pages, bucketed steps.

Default policy (a campaign may replace any of it):

* KV pages from a free list; page 0 is a scratch page that padded rows write to.
* Prefill priority with chunking: while a request is waiting and pages allow,
  run one prefill chunk (one request per step, front-padded to a bucket so the
  last real token is the last row). Otherwise decode every running request in
  one step, padded to a decode bucket.
* Greedy sampling on device (argmax node); EOS optional.

Every step records host time and executor time, so a campaign can see how much
of a step is runtime overhead (scheduling, input prep, per-NEFF submit and
teardown) versus device work.
"""
from __future__ import annotations

import bisect
import itertools
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from ..models.qwen3 import Layout
from .executor import StepExecutor


class PageAllocator:
    def __init__(self, num_pages: int):
        self.free = deque(range(1, num_pages))  # page 0 = scratch

    def alloc(self, n: int) -> list | None:
        if n > len(self.free):
            return None
        return [self.free.popleft() for _ in range(n)]

    def release(self, pages: list) -> None:
        self.free.extend(pages)


@dataclass
class Request:
    rid: int
    prompt: list
    max_tokens: int
    ignore_eos: bool = True
    on_token: object = None  # callable(token_id or None at end)
    pages: list = field(default_factory=list)
    prefilled: int = 0  # prompt tokens with KV written
    output: list = field(default_factory=list)
    done: bool = False
    t_submit: float = field(default_factory=time.perf_counter)
    t_first: float | None = None
    t_last: float | None = None

    @property
    def kv_len(self) -> int:  # tokens whose KV is in cache
        return self.prefilled + max(0, len(self.output) - 1)


@dataclass
class StepRecord:
    kind: str
    bucket: int
    real: int
    t_host_us: float
    t_exec_us: float


class Engine:
    def __init__(self, executor: StepExecutor, layout: Layout, decode_buckets: list, prefill_buckets: list,
                 max_running: int | None = None, eos_id: int | None = None, max_model_len: int | None = None):
        self.ex = executor
        self.lay = layout
        self.decode_buckets = sorted(decode_buckets)
        self.prefill_buckets = sorted(prefill_buckets)
        self.max_running = min(max_running or self.decode_buckets[-1], self.decode_buckets[-1])
        self.eos_id = eos_id
        self.max_model_len = max_model_len or layout.page_size * layout.max_pages_per_seq
        self.pages = PageAllocator(layout.num_pages)
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self.records: list[StepRecord] = []
        self._ids = itertools.count()
        self._lock = threading.Lock()
        self._wake = threading.Event()

    # ------------------------------------------------------------ API
    def submit(self, prompt: list, max_tokens: int, ignore_eos: bool = True, on_token=None) -> Request:
        if not prompt:
            raise ValueError("empty prompt")
        if len(prompt) + max_tokens > self.max_model_len:
            raise ValueError(f"prompt+max_tokens exceeds max_model_len={self.max_model_len}")
        r = Request(next(self._ids), list(prompt), max_tokens, ignore_eos, on_token)
        with self._lock:
            self.waiting.append(r)
        self._wake.set()
        return r

    def idle(self) -> bool:
        return not self.waiting and not self.running

    # ------------------------------------------------------------ helpers
    def _slot(self, r: Request, pos: int) -> int:
        return r.pages[pos // self.lay.page_size] * self.lay.page_size + pos % self.lay.page_size

    def _ensure_pages(self, r: Request, upto_tokens: int) -> bool:
        need = -(-upto_tokens // self.lay.page_size) - len(r.pages)
        if need <= 0:
            return True
        got = self.pages.alloc(need)
        if got is None:
            return False
        r.pages.extend(got)
        return True

    def _block_table(self, r: Request) -> np.ndarray:
        bt = np.zeros(self.lay.max_pages_per_seq, np.int32)
        bt[: len(r.pages)] = r.pages
        return bt

    def _emit(self, r: Request, tok: int):
        now = time.perf_counter()
        r.output.append(tok)
        r.t_first = r.t_first or now
        r.t_last = now
        if r.on_token:
            r.on_token(tok)
        if len(r.output) >= r.max_tokens or (not r.ignore_eos and self.eos_id is not None and tok == self.eos_id):
            self._finish(r)

    def _finish(self, r: Request):
        r.done = True
        self.pages.release(r.pages)
        r.pages = []
        if r in self.running:
            self.running.remove(r)
        if r.on_token:
            r.on_token(None)

    # ------------------------------------------------------------ steps
    def step(self) -> StepRecord | None:
        t0 = time.perf_counter()
        with self._lock:
            cand = self.waiting[0] if self.waiting else None
        if cand is not None and len(self.running) < self.max_running:
            rec = self._prefill_step(cand, t0)
            if rec:
                return rec
        if self.running:
            return self._decode_step(t0)
        return None

    def _prefill_step(self, r: Request, t0: float) -> StepRecord | None:
        remaining = len(r.prompt) - r.prefilled
        i = bisect.bisect_left(self.prefill_buckets, remaining)
        bucket = self.prefill_buckets[min(i, len(self.prefill_buckets) - 1)]
        n = min(remaining, bucket)
        if not self._ensure_pages(r, r.prefilled + n + 1):
            return None  # wait for pages to free up
        start = r.prefilled
        pad = bucket - n
        pos_real = np.arange(start, start + n, dtype=np.int32)
        tokens = np.zeros(bucket, np.int32)
        tokens[pad:] = r.prompt[start:start + n]
        positions = np.full(bucket, start, np.int32)
        positions[pad:] = pos_real
        slots = np.zeros(bucket, np.int32)  # padded rows -> scratch slot 0
        slots[pad:] = [self._slot(r, p) for p in pos_real]
        inputs = {"tokens": tokens, "positions": positions, "slots": slots, "block_table": self._block_table(r)}
        t1 = time.perf_counter()
        out = self.ex.run(("prefill", bucket), inputs)
        t2 = time.perf_counter()
        r.prefilled += n
        if r.prefilled == len(r.prompt):
            with self._lock:
                self.waiting.popleft()
            self.running.append(r)
            self._emit(r, int(out["next_tokens"][0]))
        rec = StepRecord("prefill", bucket, n, (t1 - t0 + time.perf_counter() - t2) * 1e6, (t2 - t1) * 1e6)
        self.records.append(rec)
        return rec

    def _decode_step(self, t0: float) -> StepRecord | None:
        batch = []
        for r in list(self.running):
            if self._ensure_pages(r, r.kv_len + 1):
                batch.append(r)
        if not batch:
            return None
        bucket = self.decode_buckets[bisect.bisect_left(self.decode_buckets, len(batch))]
        B = len(batch)
        tokens = np.zeros(bucket, np.int32)
        positions = np.zeros(bucket, np.int32)
        slots = np.zeros(bucket, np.int32)
        bts = np.zeros((bucket, self.lay.max_pages_per_seq), np.int32)
        lens = np.ones(bucket, np.int32)
        for j, r in enumerate(batch):
            p = r.kv_len
            tokens[j] = r.output[-1]
            positions[j] = p
            slots[j] = self._slot(r, p)
            bts[j] = self._block_table(r)
            lens[j] = p + 1
        t1 = time.perf_counter()
        out = self.ex.run(("decode", bucket), {"tokens": tokens, "positions": positions, "slots": slots,
                                               "block_tables": bts, "seq_lens": lens})
        t2 = time.perf_counter()
        nxt = out["next_tokens"]
        for j, r in enumerate(batch):
            self._emit(r, int(nxt[j]))
        rec = StepRecord("decode", bucket, B, (t1 - t0 + time.perf_counter() - t2) * 1e6, (t2 - t1) * 1e6)
        self.records.append(rec)
        return rec

    # ------------------------------------------------------------ loop
    def run_until_idle(self, max_steps: int = 1_000_000):
        for _ in range(max_steps):
            if self.idle():
                return
            if self.step() is None and self.idle():
                return

    def serve_forever(self, stop: threading.Event):
        while not stop.is_set():
            if self.idle():
                self._wake.wait(0.05)
                self._wake.clear()
                continue
            self.step()

    def stats(self) -> dict:
        out = {}
        for kind in ("prefill", "decode"):
            rs = [r for r in self.records if r.kind == kind]
            if rs:
                h = np.array([r.t_host_us for r in rs])
                e = np.array([r.t_exec_us for r in rs])
                out[kind] = {"steps": len(rs), "host_us_p50": float(np.median(h)), "exec_us_p50": float(np.median(e)),
                             "host_fraction": float(h.sum() / (h.sum() + e.sum())),
                             "pad_fraction": float(1 - sum(r.real for r in rs) / sum(r.bucket for r in rs))}
        return out
