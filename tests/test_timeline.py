from usmith.profile.timeline import (
    collective_contention,
    idle_gaps,
    per_layer,
    weight_runs,
)


def _dma(var, s_us, e_us, mb, source="[[INPUT]]"):
    return {"variable": var, "start_ts": s_us * 1e3, "end_ts": e_us * 1e3, "read_bytes": mb * 1e6, "source": source}


ROWS = [
    _dma("wqkv", 0, 10, 3.0),
    _dma("wqkv", 12, 20, 3.0),          # merged with the first (gap 2 us)
    _dma("h_L0", 21, 22, 0.01, "[[SB]]"),  # not an input read: ignored
    _dma("w_gate", 40, 60, 6.0),        # 20 us with no input DMA before it
    _dma("w_up", 61, 101, 12.4),
]


def test_weight_runs_merge_and_rate():
    runs = weight_runs(ROWS)
    assert [r["variable"] for r in runs] == ["wqkv", "w_gate", "w_up"]
    assert runs[0]["bytes"] == 6e6 and runs[0]["end_us"] == 20
    assert abs(runs[2]["gbps"] - 310) < 1


def test_idle_gaps_skip_non_input_rows():
    assert idle_gaps(ROWS, 5) == [(20.0, 20.0)]


def test_collective_contention_prorates_bytes():
    cc = [{"start_ts": 25e3, "end_ts": 35e3}, {"start_ts": 50e3, "end_ts": 60e3}]
    out = collective_contention(ROWS, cc)
    assert out[0]["concurrent_mb"] == 0
    assert abs(out[1]["concurrent_mb"] - 3.0) < 1e-6  # half of w_gate's 6 MB window
    assert out[1]["us"] == 10


def test_per_layer_from_two_builds():
    r = per_layer(1640.9, 2190.1, 2)
    assert abs(r["per_layer_us"] - 274.6) < 0.1 and abs(r["fixed_us"] - 1091.7) < 0.1
