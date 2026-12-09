"""Kernel tests: every NKI kernel registered in NKI_KERNELS against the NumPy
reference, at every bucket shape the campaign compiles. Runs on a Neuron host;
skipped elsewhere.

Agents: add one parametrized case per kernel as it lands. The harness below
compiles a single-kernel step with usmith.graph.lower_nki semantics, runs it
with nrtpy, and compares with the reference (bf16 tolerances).
"""
import importlib

import numpy as np
import pytest

nki = pytest.importorskip("nki", reason="needs the Neuron SDK (NKI) on a Trainium host")

from engines.qwen3_8b.engine import NKI_KERNELS  # noqa: E402
from usmith.kernels import registry  # noqa: E402

BF16_RTOL, BF16_ATOL = 2e-2, 2e-2


def load_impl(name):
    mod, fn = NKI_KERNELS[name].split(":")
    return getattr(importlib.import_module(mod), fn)


@pytest.mark.parametrize("name", sorted(NKI_KERNELS) or ["<none>"])
def test_kernel_matches_reference(name):
    if name == "<none>":
        pytest.skip("no NKI kernels registered yet (Phase 0)")
    impl = load_impl(name)
    spec = registry.get(name)
    assert spec.ref is not None and impl is not None
    pytest.skip(f"{name}: write its shape cases and device runner (see methodology/KERNELS.md)")


def assert_close(got, want):
    np.testing.assert_allclose(np.asarray(got, np.float32), np.asarray(want, np.float32), rtol=BF16_RTOL,
                               atol=BF16_ATOL)
