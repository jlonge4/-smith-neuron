"""Step executors: run one program (one bucket) per serving step.

``CpuExecutor``    runs programs with the NumPy reference kernels. It is the
                   correctness oracle and lets the whole serving stack (runtime,
                   server, benchmark) run on a laptop with a tiny config.
``NrtpyExecutor``  runs one compiled NEFF per bucket through ``nrtpy``
                   (synchronous). It is the simplest correct Neuron path and the
                   v0 baseline for the runtime-layer work: per-NEFF scheduling
                   and teardown, async submission (NRT async mode / a native
                   loop), device-side token feedback. Validate it in Phase 0.

Both share state (KV cache) across all bucket programs by tensor name.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ..graph.ir import Program
from ..graph.verify import verify
from ..kernels import registry

_NP = {"bf16": np.float32, "fp16": np.float32, "fp32": np.float32, "fp8": np.float32, "int8": np.int8,
       "int32": np.int32}


class StepExecutor:
    programs: dict

    def run(self, key, inputs: dict) -> dict:  # pragma: no cover - interface
        raise NotImplementedError


class CpuExecutor(StepExecutor):
    def __init__(self, programs: dict, weights: dict, record_node_times: bool = False):
        self.programs = programs
        for p in programs.values():
            verify(p)
        self.weights = weights
        self.state = {}
        any_prog = next(iter(programs.values()))
        for t in any_prog.tensors.values():
            if t.kind == "state":
                self.state[t.name] = np.zeros(t.shape, _NP[t.dtype])
            if t.kind == "weight" and t.name not in weights:
                raise KeyError(f"missing weight {t.name}")
        self.record_node_times = record_node_times
        self.last_node_times: dict = {}

    def run(self, key, inputs: dict) -> dict:
        prog: Program = self.programs[key]
        env = {}
        for name, t in prog.tensors.items():
            if t.kind == "weight":
                env[name] = self.weights[name]
            elif t.kind == "state":
                env[name] = self.state[name]
            elif t.kind == "input":
                a = np.asarray(inputs[name])
                if a.shape != t.shape:
                    raise ValueError(f"input {name}: expected {t.shape}, got {a.shape}")
                env[name] = a
        times = {}
        for n in prog.nodes:
            spec = registry.get(n.kernel)
            ins = [env[r] for r in n.reads]
            outs = [env.get(w) for w in n.writes]
            t0 = time.perf_counter()
            res = spec.ref(n.attrs, ins, outs)
            if self.record_node_times:
                times[n.name] = time.perf_counter() - t0
            for w, r in zip(n.writes, res):
                env[w] = r
                if prog.tensors[w].kind == "state":
                    self.state[w] = r
        self.last_node_times = times
        return {name: env[name] for name, t in prog.tensors.items() if t.kind == "output"}


class NrtpyExecutor(StepExecutor):  # pragma: no cover - needs Neuron hardware
    """One NEFF per bucket, loaded once; weights and KV resident on device.

    ``manifest`` maps bucket key -> NEFF path. Each step NEFF takes the
    program's inputs, weights and state tensors by name. KV state must be
    updated in place by the step kernel (the NEFF writes into the state
    buffers it is given); confirm the aliasing semantics with nrtpy in Phase 0
    before trusting decode output.
    """

    def __init__(self, programs: dict, manifest: dict, weights: dict, core_id: int = 0, rank: int = 0,
                 world: int = 1):
        import nrtpy
        from nrtpy import NrtpyModel, NrtpyTensor

        self._T = NrtpyTensor
        self.programs = programs
        self.models = {
            k: NrtpyModel.load_from_neff(str(Path(manifest[k])), core_id=core_id, cc_enabled=world > 1,
                                         rank_id=rank, world_size=world)
            for k in programs
        }
        any_prog = next(iter(programs.values()))
        self.resident = {}
        for t in any_prog.tensors.values():
            if t.kind == "weight":
                self.resident[t.name] = NrtpyTensor.from_numpy(np.ascontiguousarray(weights[t.name]), name=t.name)
            elif t.kind == "state":
                self.resident[t.name] = NrtpyTensor.from_numpy(np.zeros(t.shape, _NP[t.dtype]), name=t.name)
        del nrtpy

    def run(self, key, inputs: dict) -> dict:
        prog = self.programs[key]
        model = self.models[key]
        feed = {}
        for name, t in prog.tensors.items():
            if t.kind in ("weight", "state"):
                feed[name] = self.resident[name]
            elif t.kind == "input":
                feed[name] = self._T.from_numpy(np.ascontiguousarray(inputs[name]), name=name)
        outs = model(inputs=feed)
        return {k: v.to_numpy() if hasattr(v, "to_numpy") else v for k, v in outs.items()}
