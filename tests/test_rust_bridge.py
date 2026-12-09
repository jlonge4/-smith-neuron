"""The Python side of the Rust serving engine: step worker protocol and export."""
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from usmith.campaign import load
from usmith.models.qwen3 import random_weights
from usmith.runtime.export import export
from usmith.runtime.toy import TOY, toy_setup

ROOT = Path(__file__).resolve().parents[1]
LATENCY = ROOT / "campaigns" / "qwen3-8b-latency"


def test_stepworker_header_step_and_error():
    p = subprocess.Popen([sys.executable, "-m", "usmith.runtime.stepworker", str(LATENCY), "--toy"], cwd=ROOT,
                         stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert p.stdin is not None and p.stdout is not None
    try:
        header = json.loads(p.stdout.readline())
        assert header["layout"]["tp"] == 1 and header["vocab"] == TOY.vocab
        assert header["decode_buckets"] == [1] and header["prefill_buckets"] == [256, 1024]
        mpp = header["layout"]["max_pages_per_seq"]
        bt = [1] + [0] * (mpp - 1)
        step = {"phase": "decode", "bucket": 1,
                "inputs": {"tokens": [5], "positions": [0], "slots": [32], "block_tables": bt, "seq_lens": [1]}}
        p.stdin.write(json.dumps(step) + "\n")
        p.stdin.flush()
        r = json.loads(p.stdout.readline())
        assert len(r["next_tokens"]) == 1 and 0 <= r["next_tokens"][0] < TOY.vocab
        p.stdin.write(json.dumps({"phase": "decode", "bucket": 3, "inputs": {}}) + "\n")
        p.stdin.flush()
        assert "error" in json.loads(p.stdout.readline())  # no such bucket: reported, worker stays up
    finally:
        p.kill()
        p.wait()


def test_export_toy_manifest_matches_programs(tmp_path):
    c = load(LATENCY)
    mcfg, w = toy_setup(c)
    m = export(c, c.programs(mcfg), [w], tmp_path, vocab=mcfg.vocab)
    assert m["tp"] == 1 and set(m["programs"]) == {"decode:1", "prefill:256", "prefill:1024"}
    dec = m["programs"]["decode:1"]
    assert [t["name"] for t in dec["inputs"]] == ["tokens", "positions", "slots", "block_tables", "seq_lens"]
    assert {t["name"] for t in dec["outputs"]} == {"logits", "next_tokens"}
    # NKI names fresh NEFF outputs by return position (checked on trn2, NKI 0.8).
    assert [t["neff_name"] for t in dec["outputs"]] == [f"output_{i}" for i in range(len(dec["outputs"]))]
    names = {r["name"] for r in m["resident"]}
    assert "l0_wqkv" in names and "l0_k_cache" in names  # NEFF names: ident() of program names
    for r in m["resident"]:
        if r["kind"] == "weight":
            assert (tmp_path / r["files"][0]).stat().st_size == r["bytes"]
        else:
            assert r["files"] == []
    assert json.loads((tmp_path / "manifest.json").read_text()) == m


def test_export_bf16_per_rank(tmp_path):
    pytest.importorskip("ml_dtypes")
    c = load(LATENCY)
    c.layout = replace(c.layout, tp=2, num_pages=64)
    progs = c.programs(TOY)
    ranks = [random_weights(TOY, c.layout, seed=s) for s in (0, 1)]
    m = export(c, progs, ranks, tmp_path)
    emb = next(r for r in m["resident"] if r["name"] == "embed")
    assert emb["dtype"] == "bf16" and emb["files"] == ["rank0/embed.bin", "rank1/embed.bin"]
    raw = np.fromfile(tmp_path / "rank1/embed.bin", dtype=np.uint16)
    assert raw.size * 2 == emb["bytes"]
    import ml_dtypes
    back = raw.view(ml_dtypes.bfloat16).astype(np.float32).reshape(emb["shape"])
    np.testing.assert_allclose(back, ranks[1]["embed"], rtol=1e-2, atol=1e-3)
