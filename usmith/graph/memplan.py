"""Memory planner for a program's temporaries.

All temps live in one arena. A slot is reused only when *completion* edges
(data or runtime -- never schedule) prove that every user of its old value has
finished before the new value's writer starts. So the planner never adds an
edge and never serializes the engine: if it cannot prove a slot is free, it
allocates a new one.
"""
from __future__ import annotations

from dataclasses import dataclass

from .ir import Program


@dataclass
class Plan:
    offsets: dict  # temp name -> byte offset
    sizes: dict
    arena_bytes: int
    naive_bytes: int

    def report(self) -> str:
        return (
            f"arena {self.arena_bytes/1e6:.2f} MB for {len(self.offsets)} temps "
            f"(no reuse: {self.naive_bytes/1e6:.2f} MB)"
        )


def _align(x, a):
    return (x + a - 1) // a * a


def plan(prog: Program, align: int = 512) -> Plan:
    anc = prog.completion_ancestors()
    readers = prog.readers()
    writers = prog.writers()
    temps = [n for n in prog.tensors.values() if n.kind == "temp"]
    order = prog.index()
    temps.sort(key=lambda t: order[writers[t.name][0]] if writers[t.name] else 0)

    placed: list[tuple] = []  # (offset, size, tensor name)
    offsets, sizes = {}, {}
    for t in temps:
        size = _align(t.nbytes(), align)
        sizes[t.name] = size
        w = writers[t.name][0]
        w_anc = anc[w]

        def free_for_me(other, w_anc=w_anc):
            users = set(writers[other]) | set(readers[other])
            return all(u in w_anc for u in users)

        busy = sorted((o, s) for (o, s, name) in placed if not free_for_me(name))
        cursor = 0
        for o, s in busy:  # first fit in the gaps between busy slots
            if cursor + size <= o:
                break
            cursor = max(cursor, _align(o + s, align))
        offsets[t.name] = cursor
        placed.append((cursor, size, t.name))
    arena = max((o + s for o, s, _ in placed), default=0)
    return Plan(offsets, sizes, arena, sum(sizes.values()))


def check(prog: Program, p: Plan) -> None:
    """Assert no two temps that may be live at once overlap."""
    anc = prog.completion_ancestors()
    readers, writers = prog.readers(), prog.writers()
    names = list(p.offsets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            oa, sa, ob, sb = p.offsets[a], p.sizes[a], p.offsets[b], p.sizes[b]
            if oa < ob + sb and ob < oa + sa:
                ua = set(writers[a]) | set(readers[a])
                ub = set(writers[b]) | set(readers[b])
                a_then_b = all(u in anc[writers[b][0]] for u in ua)
                b_then_a = all(u in anc[writers[a][0]] for u in ub)
                if not (a_then_b or b_then_a):
                    raise AssertionError(f"temps {a} and {b} overlap in the arena but may be live together")
