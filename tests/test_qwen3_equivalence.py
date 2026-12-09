"""Gate: the v0 engine programs match HuggingFace Qwen3 logits on CPU.

Uses a tiny random Qwen3 config so it runs in seconds. Paging is exercised
with non-contiguous pages and a prefill split into two chunks (prefix reuse).
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from usmith.models.qwen3 import (
    Layout,
    Qwen3Config,
    build_decode,
    build_prefill,
    weights_from_hf_state_dict,
)
from usmith.runtime.executor import CpuExecutor


@pytest.fixture(scope="module")
def hf_model():
    torch.manual_seed(0)
    cfg = transformers.Qwen3Config(
        vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=512,
        rope_theta=1e6, rms_norm_eps=1e-6, tie_word_embeddings=False,
    )
    m = transformers.Qwen3ForCausalLM(cfg).eval()
    return m


def hf_logits(m, ids):
    with torch.no_grad():
        return m(torch.tensor([ids])).logits[0].float().numpy()


def make_engine(m, page_size=4):
    cfg = Qwen3Config.from_hf(m.config)
    lay = Layout(tp=1, page_size=page_size, num_pages=16, max_pages_per_seq=8, dtype="fp32", kv_dtype="fp32")
    w = weights_from_hf_state_dict(m.state_dict(), cfg, lay)
    progs = {("prefill", 6): build_prefill(cfg, lay, 6), ("prefill", 5): build_prefill(cfg, lay, 5),
             ("prefill", 11): build_prefill(cfg, lay, 11), ("decode", 1): build_decode(cfg, lay, 1)}
    return cfg, lay, CpuExecutor(progs, w)


def slots_for(pages, positions, ps):
    return np.array([pages[p // ps] * ps + p % ps for p in positions], np.int32)


def test_prefill_and_decode_match_hf(hf_model):
    cfg, lay, ex = make_engine(hf_model)
    rng = np.random.default_rng(1)
    prompt = rng.integers(0, cfg.vocab, 11).tolist()
    pages = [5, 2, 9, 14, 0, 7, 3, 11]  # deliberately scattered
    bt = np.array(pages, np.int32)

    # prefill in two chunks: 6 tokens, then 5 more that attend to the cached prefix
    out = None
    for start, n in ((0, 6), (6, 5)):
        pos = np.arange(start, start + n, dtype=np.int32)
        out = ex.run(("prefill", n), {"tokens": np.array(prompt[start:start + n], np.int32), "positions": pos,
                                      "slots": slots_for(pages, pos, lay.page_size), "block_table": bt})
    ref = hf_logits(hf_model, prompt)[-1]
    np.testing.assert_allclose(out["logits"][0], ref, rtol=2e-4, atol=2e-4)

    seq = prompt + [int(out["next_tokens"][0])]
    for _ in range(4):
        p = len(seq) - 1
        o = ex.run(("decode", 1), {
            "tokens": np.array([seq[-1]], np.int32), "positions": np.array([p], np.int32),
            "slots": slots_for(pages, [p], lay.page_size), "block_tables": bt[None, :],
            "seq_lens": np.array([p + 1], np.int32)})
        ref = hf_logits(hf_model, seq)[-1]
        np.testing.assert_allclose(o["logits"][0], ref, rtol=2e-4, atol=2e-4)
        assert int(o["next_tokens"][0]) == int(np.argmax(ref))
        seq.append(int(o["next_tokens"][0]))


def test_single_chunk_prefill_matches_two_chunks(hf_model):
    _, lay, ex = make_engine(hf_model)
    prompt = list(range(3, 14))
    pages = list(range(8))
    pos = np.arange(11, dtype=np.int32)
    out = ex.run(("prefill", 11), {"tokens": np.array(prompt, np.int32), "positions": pos,
                                   "slots": slots_for(pages, pos, lay.page_size),
                                   "block_table": np.array(pages, np.int32)})
    np.testing.assert_allclose(out["logits"][0], hf_logits(hf_model, prompt)[-1], rtol=2e-4, atol=2e-4)


def test_qwen3_8b_param_count():
    from usmith.models.qwen3 import QWEN3_8B
    # Qwen3-8B: 8.2B parameters (incl. untied embeddings)
    assert 8.1e9 < QWEN3_8B.param_count() < 8.3e9
