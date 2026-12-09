"""Program verifier. Runs after every edit; a program that fails never runs."""
from __future__ import annotations

from ..kernels import registry
from .ir import EDGE_KINDS, Program


class VerifyError(Exception):
    def __init__(self, problems):
        self.problems = problems
        super().__init__("program failed verification:\n  - " + "\n  - ".join(problems))


def verify(prog: Program, strict_unused: bool = False) -> list[str]:
    """Return warnings; raise VerifyError on errors."""
    errors, warnings = [], []
    idx = prog.index()
    written = set()
    writers = prog.writers()

    for n in prog.nodes:
        if not registry.has(n.kernel):
            errors.append(f"{n.name}: unknown kernel {n.kernel}")
            continue
        spec = registry.get(n.kernel)
        for r in n.reads:
            if r not in prog.tensors:
                errors.append(f"{n.name}: reads unknown tensor {r}")
                continue
            t = prog.tensors[r]
            if t.kind in ("temp", "output") and r not in written:
                errors.append(f"{n.name}: reads {r} before any node writes it")
        try:
            out_specs = spec.infer(n.attrs, *[(prog.tensors[r].shape, prog.tensors[r].dtype) for r in n.reads])
        except (ValueError, TypeError, KeyError, IndexError) as e:  # shape/dtype contract violated
            errors.append(f"{n.name}: {n.kernel}.infer rejected its inputs: {e}")
            out_specs = None
        if out_specs is not None and len(out_specs) != len(n.writes):
            errors.append(f"{n.name}: {n.kernel} produces {len(out_specs)} outputs, node writes {len(n.writes)}")
        for i, w in enumerate(n.writes):
            if w not in prog.tensors:
                errors.append(f"{n.name}: writes unknown tensor {w}")
                continue
            t = prog.tensors[w]
            if t.kind in ("weight", "input"):
                errors.append(f"{n.name}: writes {t.kind} tensor {w}")
            if t.kind == "state" and not spec.inplace_writes:
                errors.append(f"{n.name}: writes state {w} but {n.kernel} is not in-place")
            if out_specs is not None and i < len(out_specs):
                shape, dt = out_specs[i]
                if tuple(shape) != t.shape or dt != t.dtype:
                    errors.append(f"{n.name}: output {w} declared {t.shape}/{t.dtype}, kernel infers {tuple(shape)}/{dt}")
            written.add(w)

    if errors:  # later checks assume every referenced tensor exists
        raise VerifyError(errors)
    for name, ws in writers.items():
        t = prog.tensors[name]
        if t.kind == "temp" and len(ws) > 1:
            errors.append(f"temp {name} written by {ws}; temps are single-assignment")
        if t.kind == "output" and not ws:
            errors.append(f"output {name} is never written")

    readers = prog.readers()
    for name, t in prog.tensors.items():
        if t.kind == "temp" and not readers[name]:
            (errors if strict_unused else warnings).append(f"temp {name} is written but never read")

    for e in prog.extra_edges:
        if e.kind not in EDGE_KINDS or e.kind == "data":
            errors.append(f"explicit edge {e} must be runtime or schedule")
            continue
        if e.src not in idx or e.dst not in idx:
            errors.append(f"edge {e.src}->{e.dst}: unknown node")
            continue
        if idx[e.src] >= idx[e.dst]:
            errors.append(f"edge {e.src}->{e.dst} ({e.kind}): producer must precede consumer in program order")
    if not errors:
        # schedule edges are only legal when no data flows between the two nodes
        data_only = {n.name: [] for n in prog.nodes}
        for e in prog.edges():
            if e.kind == "data":
                data_only[e.dst].append(e.src)
        anc = {}
        for n in prog.nodes:
            s = set()
            for p in data_only[n.name]:
                s.add(p)
                s |= anc[p]
            anc[n.name] = s
        for e in prog.extra_edges:
            if e.kind == "schedule" and e.src in anc[e.dst]:
                errors.append(
                    f"schedule edge {e.src}->{e.dst}: data already flows between them; "
                    "NKI schedule deps are only legal without data flow (use runtime or drop it)"
                )
    if errors:
        raise VerifyError(errors)
    return warnings
