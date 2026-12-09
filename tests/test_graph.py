import numpy as np
import pytest

from usmith.graph.ir import Program
from usmith.graph.memplan import check, plan
from usmith.graph.verify import VerifyError, verify
from usmith.kernels import reference  # noqa: F401
from usmith.models.qwen3 import Layout, Qwen3Config, build_decode, random_weights
from usmith.runtime.executor import CpuExecutor

TINY = Qwen3Config(hidden=32, layers=2, heads=4, kv_heads=2, head_dim=8, intermediate=64, vocab=97)
LAY = Layout(tp=1, page_size=4, num_pages=8, max_pages_per_seq=4, dtype="fp32", kv_dtype="fp32")


def small():
    p = Program("t")
    p.input("x", (2, 8), "fp32")
    p.weight("w", (8, 8), "fp32")
    p.weight("g", (8,), "fp32")
    (a,) = p.call("linear", ["x", "w"], name="mm1")
    (b,) = p.call("rmsnorm", [a, "g"], name="n1")
    (c,) = p.call("linear", [b, "w"], name="mm2")
    (d,) = p.call("add", [c, a], name="res")
    p.call("rmsnorm", [d, "g"], name="n2", outs=["y"], out_kinds=["output"])
    return p


def test_data_edges_are_derived():
    p = small()
    e = {(x.src, x.dst) for x in p.edges() if x.kind == "data"}
    assert ("mm1", "n1") in e and ("mm1", "res") in e and ("mm2", "res") in e
    assert ("n1", "mm2") in e
    verify(p)


def test_verifier_rejects_bad_programs():
    p = small()
    p.nodes[1].reads = ["nope", "g"]
    with pytest.raises(VerifyError):
        verify(p)
    p = small()
    p.nodes.append(p.nodes[0].__class__("bad", "add", ["x", "x"], ["x"], {}))
    with pytest.raises(VerifyError, match="writes input"):
        verify(p)
    p = small()
    p.tensors["mm1:0"].shape = (2, 9)
    with pytest.raises(VerifyError, match="infers"):
        verify(p)


def test_schedule_edge_requires_no_data_flow():
    p = small()
    p.schedule_edge("mm2", "mm1")  # data flows mm1 -> n1 -> mm2
    with pytest.raises(VerifyError, match="schedule edge"):
        verify(p)
    p = small()
    p.runtime_edge("mm2", "mm1")  # legal (redundant) completion edge
    verify(p)
    p = small()
    p.runtime_edge("mm1", "n2")  # backwards
    with pytest.raises(VerifyError, match="precede"):
        verify(p)


def test_independent_nodes_allow_schedule_edge_and_overlap():
    p = Program("par")
    p.input("x", (2, 8), "fp32")
    p.weight("w1", (8, 8), "fp32")
    p.weight("w2", (8, 8), "fp32")
    (a,) = p.call("linear", ["x", "w1"], name="A")
    (b,) = p.call("linear", ["x", "w2"], name="B")
    p.call("add", [a, b], name="C", outs=["y"], out_kinds=["output"])
    p.schedule_edge("B", "A", "overlap B with A on another engine")
    verify(p)
    total, path = p.critical_path({"A": 1.0, "B": 1.0, "C": 0.5})
    assert total == pytest.approx(1.5)  # A and B overlap
    p.runtime_edge("B", "A")
    total, _ = p.critical_path({"A": 1.0, "B": 1.0, "C": 0.5})
    assert total == pytest.approx(2.5)


def test_memplan_reuses_only_proven_free_slots():
    p = build_decode(TINY, LAY, 2)
    pl = plan(p)
    check(p, pl)
    assert pl.arena_bytes < pl.naive_bytes / 4
    # Two independent branches: no completion path -> slots must not be shared
    q = Program("par")
    q.input("x", (4, 8), "fp32")
    q.weight("w1", (8, 8), "fp32")
    q.weight("w2", (8, 8), "fp32")
    (a,) = q.call("linear", ["x", "w1"], name="A")
    (b,) = q.call("linear", ["x", "w2"], name="B")
    q.call("add", [a, b], name="C", outs=["y"], out_kinds=["output"])
    pq = plan(q)
    check(q, pq)
    assert pq.offsets[a] != pq.offsets[b]


def test_fuse_add_rmsnorm_is_equivalent():
    prog = build_decode(TINY, LAY, 2)
    fused = prog
    for i in range(TINY.layers):
        fused = fused.fuse([f"l{i}.res1", f"l{i}.ln2"], "add_rmsnorm", name=f"l{i}.res1_ln2", eps=TINY.rms_eps)
    verify(fused)
    assert len(fused.nodes) == len(prog.nodes) - TINY.layers
    w = random_weights(TINY, LAY)
    rng = np.random.default_rng(0)
    inputs = {
        "tokens": rng.integers(0, TINY.vocab, 2).astype(np.int32),
        "positions": np.array([0, 0], np.int32),
        "slots": np.array([0, 4], np.int32),
        "block_tables": np.array([[0, 2, 3, 5], [1, 4, 6, 7]], np.int32),
        "seq_lens": np.array([1, 1], np.int32),
    }
    a = CpuExecutor({"k": prog}, w).run("k", inputs)
    b = CpuExecutor({"k": fused}, w).run("k", inputs)
    np.testing.assert_allclose(a["logits"], b["logits"], rtol=1e-5, atol=1e-5)


def test_fuse_rejects_wrong_kernel_contract():
    prog = build_decode(TINY, LAY, 1)
    with pytest.raises(ValueError):
        prog.fuse(["l0.ln1", "l0.qkv"], "add_rmsnorm")
