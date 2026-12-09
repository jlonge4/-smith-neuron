"""Thin glue between the loop and Neuron profiling.

Capture and querying are owned by the neuron-agentic-development skills
(neuron-nki-profiling, neuron-nki-profile-querying, neuron-explorer-profile-
schema, neuron-framework-profiling-vllm-neuron). This module only:

* builds the env for a runtime-inspected run,
* turns per-instruction rows (from a profile query) into per-node times using
  the ``<node>::<instr>`` naming convention from ``graph.lower_nki``,
* feeds them to ``entitle.gap``.

Look the table/column names up with the neuron-explorer-profile-schema skill
before writing the query; do not guess them.
"""
from __future__ import annotations

import os
from collections import defaultdict


def inspect_env(outdir: str) -> dict:
    env = dict(os.environ)
    env.update({"NEURON_RT_INSPECT_ENABLE": "1", "NEURON_RT_INSPECT_DEVICE_PROFILE": "1",
                "NEURON_RT_INSPECT_OUTPUT_DIR": outdir})
    return env


def node_times(rows, name_key="name", start_key="start_ns", end_key="end_ns") -> dict:
    """rows: iterable of dicts with an instruction name and start/end timestamps
    (ns). Returns node -> seconds from first to last instruction of that node
    (wall span on the timeline, which is what the step pays)."""
    first, last = {}, defaultdict(float)
    for r in rows:
        name = str(r[name_key])
        if "::" not in name:
            continue
        node = name.split("::", 1)[0]
        s, e = float(r[start_key]), float(r[end_key])
        first[node] = min(first.get(node, s), s)
        last[node] = max(last[node], e)
    return {n: (last[n] - first[n]) * 1e-9 for n in first}
