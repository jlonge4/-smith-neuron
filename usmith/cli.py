"""usmith command line.

  usmith programs CAMPAIGN                       verify + summarize every bucket program
  usmith entitle  CAMPAIGN --phase decode --bucket 1 --kv-len 2048 [--measured-us X] [--node-times f.json]
  usmith lower    CAMPAIGN --phase decode --bucket 1 -o step_decode_b1.py
  usmith serve    CAMPAIGN [--toy | --model-path DIR] [--executor cpu|nrtpy --manifest m.json] [--port 8000]
  usmith tactic   add|search ...                 the optimization log
  usmith gates    CAMPAIGN [--milestone]         correctness gates
  usmith bench    ...                            fixed-concurrency benchmark (any OpenAI server)
  usmith pareto   results.jsonl ... --engine usmith --baselines vllm-neuron sglang-neuron
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace


def _campaign(path):
    from .campaign import load
    return load(path)


def cmd_programs(a):
    from .graph.memplan import plan
    from .graph.verify import verify
    c = _campaign(a.campaign)
    for k, p in c.programs().items():
        warns = verify(p)
        print(f"{k}: {p.summary()}  {plan(p).report()}" + (f"  warnings={len(warns)}" if warns else ""))


def cmd_entitle(a):
    from .entitle import entitle, gap
    c = _campaign(a.campaign)
    p = c.programs()[(a.phase, a.bucket)]
    ctx = {"kv_len": a.kv_len} if a.phase == "decode" else {"prefix": a.prefix}
    e = entitle(p, c.hw, ctx)
    print(c.hw.describe())
    print(e.report())
    print(f"  => decode ceiling {1/e.floor_ideal:.1f} tok/s per request" if a.phase == "decode" else "")
    if a.measured_us or a.node_times:
        nt = None
        if a.node_times:
            nt = {k: v * 1e-6 for k, v in json.load(open(a.node_times)).items()}  # file holds microseconds
        m = a.measured_us * 1e-6 if a.measured_us else sum(nt.values())
        print(json.dumps(gap(e, m, nt), indent=2)[:6000])
    if a.json:
        json.dump(e.to_dict(), open(a.json, "w"), indent=2)


def cmd_lower(a):
    from .graph.lower_nki import lower
    c = _campaign(a.campaign)
    p = c.programs()[(a.phase, a.bucket)]
    src = lower(p, c.engine_module.NKI_KERNELS, func_name=f"step_{a.phase}_{a.bucket}")
    open(a.out, "w").write(src)
    print(f"wrote {a.out} ({len(p.nodes)} kernel calls)")


def cmd_serve(a):
    from aiohttp import web

    from .models.qwen3 import QWEN3_8B, Qwen3Config, load_hf_checkpoint, random_weights
    from .runtime.engine import Engine
    from .runtime.executor import CpuExecutor, NrtpyExecutor
    from .runtime.server import ByteTokenizer, make_app

    c = _campaign(a.campaign)
    if a.toy:
        mcfg = Qwen3Config(hidden=64, layers=2, heads=4, kv_heads=2, head_dim=16, intermediate=128, vocab=512)
        lay = replace(c.layout, tp=1, num_pages=512, dtype="fp32", kv_dtype="fp32")
        c.layout = lay
        weights = random_weights(mcfg, lay)
        tok = ByteTokenizer(mcfg.vocab)
    else:
        mcfg = Qwen3Config.from_hf(a.model_path) if a.model_path else QWEN3_8B
        weights = load_hf_checkpoint(a.model_path, mcfg, c.layout, rank=0)
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.model_path)
    progs = c.programs(mcfg)
    if a.executor == "cpu":
        ex = CpuExecutor(progs, weights)
    else:
        ex = NrtpyExecutor(progs, json.load(open(a.manifest)), weights)
    eng = Engine(ex, c.layout, c.decode_buckets(), c.prefill_buckets(), max_running=a.max_running)
    web.run_app(make_app(eng, tok, a.served_name), host=a.host, port=a.port)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] in ("tactic", "gates", "bench", "pareto"):
        mod = {"tactic": "usmith.loop.tactics", "gates": "usmith.loop.gates", "bench": "usmith.bench.client",
               "pareto": "usmith.bench.pareto"}[argv[0]]
        import importlib
        return importlib.import_module(mod).main(argv[1:])
    ap = argparse.ArgumentParser(prog="usmith", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("programs")
    p.add_argument("campaign")
    p.set_defaults(fn=cmd_programs)
    e = sub.add_parser("entitle")
    e.add_argument("campaign")
    e.add_argument("--phase", choices=["decode", "prefill"], default="decode")
    e.add_argument("--bucket", type=int, required=True)
    e.add_argument("--kv-len", type=int, default=2048)
    e.add_argument("--prefix", type=int, default=0)
    e.add_argument("--measured-us", type=float)
    e.add_argument("--node-times", help="JSON {node: microseconds} from the profile")
    e.add_argument("--json")
    e.set_defaults(fn=cmd_entitle)
    lo = sub.add_parser("lower")
    lo.add_argument("campaign")
    lo.add_argument("--phase", choices=["decode", "prefill"], default="decode")
    lo.add_argument("--bucket", type=int, required=True)
    lo.add_argument("-o", "--out", required=True)
    lo.set_defaults(fn=cmd_lower)
    s = sub.add_parser("serve")
    s.add_argument("campaign")
    s.add_argument("--toy", action="store_true", help="tiny random model, CPU (smoke test the stack)")
    s.add_argument("--model-path")
    s.add_argument("--executor", choices=["cpu", "nrtpy"], default="cpu")
    s.add_argument("--manifest")
    s.add_argument("--max-running", type=int)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--served-name", default="usmith")
    s.set_defaults(fn=cmd_serve)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
