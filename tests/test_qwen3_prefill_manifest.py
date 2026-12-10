"""TP4 prefill programs added to a decode manifest (CPU, no device)."""
from engines.qwen3_8b import device as dev


def _decode_manifest():
    return {"neffs": {"layers_tp4": "neff/layers_tp4/kernel.neff"},
            "programs": {"decode:1": {"calls": [{"neff": "layers_tp4"}]}, "prefill:1": {"same_as": "decode:1"}},
            "prefill_buckets": [1], "decode_buckets": [1]}


def test_add_prefill_binds_resident_caches_and_next_token():
    m = dev.add_prefill_tp4(_decode_manifest(), buckets=(256, 1024))
    assert m["prefill_buckets"] == [1, 256, 1024]
    assert m["programs"]["prefill:1"] == {"same_as": "decode:1"}
    assert m["programs"]["decode:1"] == {"calls": [{"neff": "layers_tp4"}]}
    p = m["programs"]["prefill:1024"]
    (call,) = p["calls"]
    assert m["neffs"][call["neff"]] == "neff/prefill_1024/kernel.neff"
    assert call["ranks"] == dev.TP4
    assert call["bind"]["output_0"] == "next_tokens"
    assert call["bind"]["k_cache_35"] == "l35.k_cache" and call["bind"]["v_cache_0"] == "l0.v_cache"
    assert p["paged_kv"] == {"heads": dev.HKV_PER_RANK, "page_size": dev.PAGE_TP4}


def test_add_prefill_replaces_old_prefill_programs():
    m = _decode_manifest()
    m["programs"]["prefill:64"] = {"same_as": "decode:1"}
    out = dev.add_prefill_tp4(m, buckets=(256,))
    assert "prefill:64" not in out["programs"] and out["prefill_buckets"] == [1, 256]


def test_eos_lists_every_end_token(tmp_path):
    import json
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": [151645, 151643]}))
    (tmp_path / "config.json").write_text(json.dumps({"eos_token_id": 151645}))
    assert dev._eos(tmp_path) == [151645, 151643]
