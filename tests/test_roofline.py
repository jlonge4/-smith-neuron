"""Roofline arithmetic checked against the worked numbers in the Hardware
Entitlement curriculum (groundedai.tech/blog/hardware-entitlement-roofline-curriculum)."""

import pytest

from usmith import roofline as rl
from usmith.hw import TRN2_LNC1, TRN3_LNC1, Hardware, Roof

MiB = 1 << 20


def toy_hw(P, BW, lnc=1):
    return Hardware("toy", lnc, {"bf16": Roof(P, "spec")}, Roof(BW, "spec"))


def test_day1_check():
    hw = toy_hw(1e12, 100e9)
    op = rl.OpCost("x", 2e9, [rl.Transfer("q", 400e6)])
    assert op.intensity() == pytest.approx(5)
    assert hw.ridge("bf16") == pytest.approx(10)
    assert op.bound(hw) == "memory"
    assert op.t_best(hw) == pytest.approx(4e-3)
    assert op.t_worst(hw) == pytest.approx(6e-3)
    assert op.entitled_rate(hw) == pytest.approx(0.5e12)


def test_day2_decode_and_prefill_linear():
    hw = TRN2_LNC1
    dec = rl.linear(1, 4096, 4096)
    assert dec.flops == pytest.approx(33.55e6, rel=1e-3)
    assert dec.q_bytes() == pytest.approx(33.57e6, rel=1e-3)
    assert dec.intensity() == pytest.approx(1.0, rel=1e-3)
    assert dec.t_best(hw) * 1e6 == pytest.approx(89.5, rel=2e-3)
    assert dec.t_compute(hw) * 1e6 == pytest.approx(0.43, rel=1e-2)
    pre = rl.linear(2048, 4096, 4096)
    assert pre.flops == pytest.approx(68.72e9, rel=1e-3)
    assert pre.q_bytes() == pytest.approx(67.11e6, rel=1e-3)
    assert pre.intensity() == pytest.approx(1024, rel=1e-3)
    assert pre.t_best(hw) * 1e6 == pytest.approx(874, rel=2e-3)


def test_day2_crossover_batch():
    # I = BD/(2B+D) for D=F in bf16; I = 210 -> B ~ 234 at D=4096
    D = 4096
    B = next(b for b in range(1, 4096) if rl.linear(b, D, D).intensity() >= 210)
    assert abs(B - 234) <= 1
    # 2048x2048 projection crosses at B ~ 264
    B2 = next(b for b in range(1, 4096) if rl.linear(b, 2048, 2048).intensity() >= 210)
    assert abs(B2 - 264) <= 2


def test_day3_trn1_ridge():
    hw = toy_hw(128 * 128 * 2 * 2.8e9, 410e9)
    assert hw.peak("bf16") / 1e12 == pytest.approx(91.75, rel=1e-3)
    assert hw.ridge("bf16") == pytest.approx(224, rel=5e-3)


def test_day5_matmul_and_mlp_fusion():
    mm = rl.matmul(1024, 1024, 1024)
    assert mm.intensity() == pytest.approx(341.3, rel=1e-3)
    hw = TRN2_LNC1
    unfused = rl.mlp(2048, 1024, 4096, k=4)
    fused = rl.mlp(2048, 1024, 4096, k=0)
    assert unfused.flops == pytest.approx(34.36e9, rel=1e-3)
    assert unfused.q_bytes() == pytest.approx(92.27e6, rel=1e-3)
    assert unfused.intensity() == pytest.approx(372, rel=2e-3)
    assert unfused.t_worst(hw) * 1e6 == pytest.approx(683.2, rel=2e-3)
    assert fused.q_bytes() == pytest.approx(25.17e6, rel=1e-3)
    assert fused.intensity() == pytest.approx(1365, rel=2e-3)
    assert fused.t_worst(hw) * 1e6 == pytest.approx(504.2, rel=2e-3)
    assert fused.t_best(hw) * 1e6 == pytest.approx(437.1, rel=2e-3)
    assert unfused.t_best(hw) == pytest.approx(fused.t_best(hw))


def test_day5_attention_check():
    L, d = 4096, 128
    un = rl.attention_prefill(L, 0, 1, 1, d, fused=False)
    fu = rl.attention_prefill(L, 0, 1, 1, d, fused=True)
    # curriculum uses full (non-causal) L^2: W = 4 L^2 d. Our causal count is ~half.
    assert fu.flops == pytest.approx(4 * L * (L + 1) / 2 * d)
    assert fu.intensity() > un.intensity() * 10


def test_day6_lnc2_per_physical_core_loads():
    op = rl.linear(2048, 1024, 4096, weights_per_physical_core=True)
    assert op.q_bytes(2) == pytest.approx(36 * MiB)
    assert op.intensity(2) == pytest.approx(455, rel=5e-3)
    assert op.intensity(1) == pytest.approx(585, rel=5e-3)  # W counted once overstates I by ~29%


def test_gap_report_flags_more_than_2x():
    hw = TRN2_LNC1
    op = rl.linear(1, 4096, 4096)
    r = rl.gap_report(op, hw, 3 * op.t_best(hw))
    assert "2x" in r["diagnosis"]
    r = rl.gap_report(op, hw, 0.5 * op.t_best(hw))
    assert "wrong" in r["diagnosis"]
    r = rl.gap_report(op, hw, 1.2 * op.t_best(hw))
    assert r["bound"] == "memory" and "fix Q" in r["diagnosis"]


def test_measured_override(tmp_path):
    p = tmp_path / "roofs.json"
    p.write_text('{"hbm_bw": 3.355e11, "note": "copy kernel"}')
    hw = TRN2_LNC1.with_overrides(p)
    assert hw.hbm_bw.source == "measured"
    assert hw.hbm_bw.value == pytest.approx(335.5e9)
    assert hw.te_peak["bf16"].source == "spec"


def test_override_collectives_and_hardware_guard(tmp_path):
    p = tmp_path / "roofs.json"
    p.write_text('{"hardware": "trn2-lnc1", "hbm_bw": 6.48e11, "collective_latency": {"all_reduce": 1.24e-5}}')
    hw = TRN2_LNC1.with_overrides(p)
    assert hw.hbm_bw.value == pytest.approx(648e9)
    assert hw.collective_latency["all_reduce"].value == pytest.approx(12.4e-6)
    assert hw.collective_latency["all_reduce"].source == "measured"
    # roofs measured on trn2 never override another target
    other = TRN3_LNC1.with_overrides(p)
    assert other is TRN3_LNC1
