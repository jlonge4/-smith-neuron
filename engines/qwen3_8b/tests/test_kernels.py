"""Kernel tests: every NKI kernel registered in NKI_KERNELS against the NumPy
reference, at every bucket shape the campaign compiles. Needs NKI; skipped
without it.

Agents: add one parametrized case per kernel as it lands. Run each case in the
NKI CPU simulator (``nki.simulate``, see methodology/SKILLS.md) and, on a Neuron
host, on the device; compare with the reference at bf16 tolerances.
"""
import importlib

import pytest

pytest.importorskip("nki", reason="needs NKI (the Neuron SDK, or the NKI CPU simulator)")

from engines.qwen3_8b.engine import NKI_KERNELS
from usmith.kernels import registry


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
