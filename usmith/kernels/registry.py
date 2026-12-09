"""Kernel registry.

A kernel is registered once with:

* ``infer``   -- output (shape, dtype) for each write, from read specs + attrs.
                 The verifier uses it to check every call in a program.
* ``ref``     -- a NumPy reference implementation (fp32). The CPU executor
                 runs programs with it; it is the correctness oracle every
                 Neuron implementation is tested against.
* ``cost``    -- W and Q (an ``OpCost``) for one call, used for entitlement.
                 Q must count what the kernel actually moves, so a fused
                 kernel registers its own, smaller, Q.
* ``neuron``  -- optional: dotted path of the NKI implementation
                 (``engines/<engine>/kernels/<file>.py:<function>``). Agents
                 fill this in.

Agents add kernels by registering them (usually in ``engines/<engine>/``).
Every kernel is written from source -- nothing here is a closed library call.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

_REGISTRY: dict[str, "KernelSpec"] = {}


@dataclass
class KernelSpec:
    name: str
    infer: Callable
    ref: Callable
    cost: Callable | None = None
    neuron: str | None = None
    inplace_writes: bool = False  # writes existing (state) tensors rather than producing temps
    doc: str = ""
    meta: dict = field(default_factory=dict)


def register(name: str, *, infer: Callable, ref: Callable, cost: Callable | None = None,
             neuron: str | None = None, inplace_writes: bool = False, doc: str = "",
             replace: bool = False) -> KernelSpec:
    if name in _REGISTRY and not replace:
        raise KeyError(f"kernel {name!r} already registered (pass replace=True to override)")
    spec = KernelSpec(name, infer, ref, cost, neuron, inplace_writes, doc)
    _REGISTRY[name] = spec
    return spec


def get(name: str) -> KernelSpec:
    try:
        return _REGISTRY[name]
    except KeyError as e:
        raise KeyError(f"unknown kernel {name!r}; registered: {sorted(_REGISTRY)}") from e


def has(name: str) -> bool:
    return name in _REGISTRY


def all_kernels() -> dict[str, KernelSpec]:
    return dict(_REGISTRY)


def set_neuron_impl(name: str, path: str) -> None:
    get(name).neuron = path
