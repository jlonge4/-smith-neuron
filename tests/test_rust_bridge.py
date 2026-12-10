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


def test_export_staged_manifest(tmp_path):
    from usmith.runtime.export import export_staged
    w = {"embed": np.arange(6, dtype=np.float32).reshape(2, 3), "mask": np.ones((1, 2), np.uint8)}
    calls = [{"neff": "prep", "bind": {"output_0": "x0"}}, {"neff": "head", "bind": {"output_0": "next_tokens"}}]
    m = export_staged(tmp_path, w, {"embed": "fp32", "mask": "uint8"}, {"l0.k_cache": ((4, 2), "bf16")},
                      neffs={"prep": "neff/prep.neff", "head": "neff/head.neff"}, calls=calls,
                      layout={"page_size": 2, "num_pages": 4, "max_pages_per_seq": 2},
                      paged_kv={"heads": 1, "page_size": 2}, vocab=3)
    assert m["programs"]["decode:1"]["calls"] == calls
    assert m["programs"]["prefill:1"] == {"same_as": "decode:1"}
    res = {r["name"]: r for r in m["resident"]}
    assert res["embed"]["bytes"] == 24 and (tmp_path / "rank0/embed.bin").stat().st_size == 24
    assert res["mask"]["dtype"] == "uint8" and res["l0.k_cache"] == {
        "name": "l0.k_cache", "kind": "state", "shape": [4, 2], "dtype": "bf16", "bytes": 16, "files": []}
    with pytest.raises(KeyError):
        export_staged(tmp_path, {}, {}, {}, neffs={}, calls=calls, layout={})


def test_export_staged_ranks_validation(tmp_path):
    """export_staged raises ValueError when a call's ranks field != manifest tp."""
    from usmith.runtime.export import export_staged
    w = {"embed": np.zeros((2, 3), dtype=np.float32)}
    neffs = {"prep": "neff/prep.neff", "head": "neff/head.neff"}
    layout = {"page_size": 2, "num_pages": 4, "max_pages_per_seq": 2}
    dtypes = {"embed": "fp32"}
    state: dict = {}
    # ranks=0 (omitted) is always valid regardless of tp
    calls_no_ranks = [{"neff": "prep", "bind": {}}, {"neff": "head", "bind": {"output_0": "next_tokens"}}]
    export_staged(tmp_path, w, dtypes, state, neffs=neffs, calls=calls_no_ranks, layout=layout, tp=1)
    # ranks equal to tp is valid
    calls_ranks_ok = [{"neff": "prep", "ranks": 4, "bind": {}},
                      {"neff": "head", "ranks": 4, "bind": {"output_0": "next_tokens"}}]
    export_staged(tmp_path, w, dtypes, state, neffs=neffs, calls=calls_ranks_ok, layout=layout, tp=4,
                  extra_rank_weights=[w, w, w])
    # ranks != tp must raise
    calls_bad = [{"neff": "prep", "ranks": 1, "bind": {}},
                 {"neff": "head", "ranks": 1, "bind": {"output_0": "next_tokens"}}]
    with pytest.raises(ValueError, match="ranks=1"):
        export_staged(tmp_path, w, dtypes, state, neffs=neffs, calls=calls_bad, layout=layout, tp=4,
                      extra_rank_weights=[w, w, w])


def test_calls_mega_tp4_has_ranks():
    """calls_mega_tp4 and calls_split_tp4 include ranks=TP4 on every call."""
    from engines.qwen3_8b.device import TP4, calls_mega_tp4, calls_split_tp4
    for calls, name in [(calls_mega_tp4(), "mega"), (calls_split_tp4(), "split")]:
        for c in calls:
            assert c.get("ranks") == TP4, f"{name} call '{c['neff']}' missing ranks=TP4"


def test_qwen3_device_calls_chain():
    from engines.qwen3_8b import device as dv
    calls = dv.calls()
    assert [c["neff"] for c in calls] == ["prep"] + ["attn", "mlp"] * dv.LAYERS + ["head"]
    written = {"x0"}  # prep
    for i in range(dv.LAYERS):
        a, mm = calls[1 + 2 * i]["bind"], calls[2 + 2 * i]["bind"]
        assert a["x"] in written and a["x"] == mm["x"] and mm["output_0"] != mm["x"]
        assert a["k_cache"] == mm["k_cache"] == f"l{i}.k_cache"
        written.add(mm["output_0"])
    assert calls[-1]["bind"]["x"] == calls[-2]["bind"]["output_0"]


def test_qwen3_device_mega_calls():
    from engines.qwen3_8b import device as dv
    calls = dv.calls_mega()
    assert [c["neff"] for c in calls] == list(dv.PARTS["mega"])
    assert calls[1]["bind"]["x"] == calls[0]["bind"]["output_0"]
    assert calls[2]["bind"]["x"] == calls[1]["bind"]["output_0"] != calls[1]["bind"]["x"]
    assert calls[2]["bind"]["output_0"] == "next_tokens"


def test_qwen3_layers_source_per_layer_caches():
    import ast

    from engines.qwen3_8b import device as dv
    fn = next(n for n in ast.parse(dv.layers_source(3)).body if isinstance(n, ast.FunctionDef))
    args = [a.arg for a in fn.args.args]
    assert args[-6:] == ["k_cache_0", "k_cache_1", "k_cache_2", "v_cache_0", "v_cache_1", "v_cache_2"]
    ret = fn.body[-1]
    assert isinstance(ret, ast.Return) and isinstance(ret.value, ast.Tuple) and len(ret.value.elts) == 7
    bind = dv.calls_mega()[1]["bind"]
    assert bind["k_cache_35"] == "l35.k_cache" and bind["v_cache_0"] == "l0.v_cache"
