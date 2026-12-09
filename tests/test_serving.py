"""End-to-end on CPU: runtime (batching, padding, chunked prefill, paging)
must reproduce HuggingFace greedy generation exactly; the server + benchmark
client must produce sane metrics."""
import asyncio
import socket
import threading

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from usmith.bench import client, pareto
from usmith.models.qwen3 import Layout, Qwen3Config, build_decode, build_prefill, weights_from_hf_state_dict
from usmith.runtime.engine import Engine
from usmith.runtime.executor import CpuExecutor

DEC, PRE = [1, 2, 4], [4, 8]


@pytest.fixture(scope="module")
def hf():
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                                   max_position_embeddings=512, tie_word_embeddings=False)
    return transformers.Qwen3ForCausalLM(cfg).eval()


def make_engine(hf, num_pages=40):
    cfg = Qwen3Config.from_hf(hf.config)
    lay = Layout(tp=1, page_size=4, num_pages=num_pages, max_pages_per_seq=16, dtype="fp32", kv_dtype="fp32")
    progs = {("decode", b): build_decode(cfg, lay, b) for b in DEC}
    progs.update({("prefill", c): build_prefill(cfg, lay, c) for c in PRE})
    ex = CpuExecutor(progs, weights_from_hf_state_dict(hf.state_dict(), cfg, lay))
    return Engine(ex, lay, DEC, PRE), cfg


def hf_greedy(m, prompt, n):
    with torch.no_grad():
        out = m.generate(torch.tensor([prompt]), max_new_tokens=n, do_sample=False, min_new_tokens=n)
    return out[0, len(prompt):].tolist()


def test_concurrent_requests_match_hf_greedy(hf):
    eng, cfg = make_engine(hf)
    rng = np.random.default_rng(3)
    prompts = [rng.integers(0, cfg.vocab, n).tolist() for n in (3, 11, 8, 17, 5)]
    reqs = [eng.submit(p, 7) for p in prompts]
    eng.run_until_idle()
    for p, r in zip(prompts, reqs):
        assert r.done
        assert r.output == hf_greedy(hf, p, 7), f"mismatch for prompt len {len(p)}"
    st = eng.stats()
    assert st["decode"]["steps"] > 0 and st["prefill"]["steps"] >= 5
    assert len(eng.pages.free) == eng.lay.num_pages - 1  # every page returned


def test_page_pressure_queues_instead_of_failing(hf):
    eng, cfg = make_engine(hf, num_pages=9)  # 8 usable pages of 4 tokens
    prompts = [[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]] * 3  # each needs >= 4 pages
    reqs = [eng.submit(p, 4) for p in prompts]
    eng.run_until_idle()
    want = hf_greedy(hf, prompts[0], 4)
    assert all(r.done and r.output == want for r in reqs)


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_server_and_benchmark(hf, tmp_path):
    from aiohttp import web

    from usmith.runtime.server import ByteTokenizer, make_app

    eng, cfg = make_engine(hf)
    app = make_app(eng, ByteTokenizer(cfg.vocab))
    port = free_port()
    loop = asyncio.new_event_loop()
    runner = web.AppRunner(app)

    def serve():
        asyncio.set_event_loop(loop)
        loop.run_until_complete(runner.setup())
        loop.run_until_complete(web.TCPSite(runner, "127.0.0.1", port).start())
        loop.run_forever()

    th = threading.Thread(target=serve, daemon=True)
    th.start()
    import time
    time.sleep(0.5)
    try:
        url = f"http://127.0.0.1:{port}"
        rows = []
        for c in (1, 3):
            res = asyncio.run(client.run(url, "toy", c, 2.0, isl=6, osl=5, vocab=cfg.vocab))
            s = client.summarize(res, cores=1, label="usmith", concurrency=c)
            assert s["requests"] >= c and s["interactivity_p50"] > 0 and s["throughput_per_core"] > 0
            rows.append(s)
        rows.append({"label": "base", "interactivity_p90": rows[0]["interactivity_p90"] / 2,
                     "throughput_per_core": rows[0]["throughput_per_core"] / 2})
        cmp = pareto.compare(rows, "usmith", ["base"])
        assert cmp["beats_everywhere"] and cmp["single_user"]["speedup"] == pytest.approx(2.0)
    finally:
        loop.call_soon_threadsafe(loop.stop)
        th.join(timeout=5)


def test_frontier():
    f = pareto.frontier([(10, 5), (20, 3), (15, 1), (5, 6), (20, 2)])
    assert f == [(5, 6), (10, 5), (20, 3)]
    assert pareto.throughput_at(f, 12) == 3
