"""Step worker: runs bucket programs on the CPU reference executor for the Rust
serving engine (``rust/usmith-serve``, executor ``pyref``).

Protocol (one JSON object per line):

* On start the worker prints a header:
  ``{"layout": {...}, "decode_buckets": [...], "prefill_buckets": [...], "vocab": V, "eos_id": null}``
* Then for each request line ``{"phase": "decode"|"prefill", "bucket": B, "inputs": {name: flat int list}}``
  it replies ``{"next_tokens": [...]}`` or ``{"error": "..."}``.

``--reference FILE`` runs the Python ``Engine`` instead, on the requests in FILE
(``[{"prompt": [ids], "max_tokens": n}, ...]``, all submitted before the first
step), prints ``{"outputs": [[ids], ...]}`` and exits. The Rust parity test
compares its own engine against this.

    python -m usmith.runtime.stepworker CAMPAIGN --toy [--seed 0] [--reference reqs.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

import numpy as np

from ..campaign import load
from .executor import CpuExecutor


def _build(a):
    c = load(a.campaign)
    if a.toy:
        from .toy import toy_setup
        mcfg, weights = toy_setup(c, seed=a.seed)
    else:
        from ..models.qwen3 import Qwen3Config, load_hf_checkpoint
        if c.layout.tp != 1:
            raise SystemExit("the CPU step worker runs TP1 only; use --toy or a tp=1 campaign")
        mcfg = Qwen3Config.from_hf(a.model_path)
        weights = load_hf_checkpoint(a.model_path, mcfg, c.layout, rank=0)
    return c, mcfg, CpuExecutor(c.programs(mcfg), weights)


def _reference(c, ex, path):
    from .engine import Engine
    with open(path) as f:
        reqs = json.load(f)
    eng = Engine(ex, c.layout, c.decode_buckets(), c.prefill_buckets())
    rs = [eng.submit(r["prompt"], r["max_tokens"]) for r in reqs]
    eng.run_until_idle()
    print(json.dumps({"outputs": [[int(t) for t in r.output] for r in rs]}), flush=True)


def _serve(c, mcfg, ex):
    out = sys.stdout
    header = {"layout": asdict(c.layout), "decode_buckets": c.decode_buckets(),
              "prefill_buckets": c.prefill_buckets(), "vocab": mcfg.vocab, "eos_id": None}
    out.write(json.dumps(header) + "\n")
    out.flush()
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
            key = (req["phase"], int(req["bucket"]))
            prog = ex.programs[key]
            inputs = {}
            for name, t in prog.tensors.items():
                if t.kind == "input":
                    inputs[name] = np.asarray(req["inputs"][name], np.int32).reshape(t.shape)
            res = ex.run(key, inputs)
            reply = {"next_tokens": [int(x) for x in np.asarray(res["next_tokens"]).reshape(-1)]}
        except Exception as e:  # noqa: BLE001  any step failure goes back to the engine; the worker stays up
            reply = {"error": f"{type(e).__name__}: {e}"}
        out.write(json.dumps(reply) + "\n")
        out.flush()


def main(argv=None):
    ap = argparse.ArgumentParser(prog="usmith.runtime.stepworker")
    ap.add_argument("campaign")
    ap.add_argument("--toy", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model-path")
    ap.add_argument("--reference", help="run the Python Engine on these requests and print outputs")
    a = ap.parse_args(argv)
    if not a.toy and not a.model_path:
        ap.error("need --toy or --model-path")
    c, mcfg, ex = _build(a)
    if a.reference:
        _reference(c, ex, a.reference)
    else:
        _serve(c, mcfg, ex)


if __name__ == "__main__":
    main()
