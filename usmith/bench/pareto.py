"""Pareto frontiers of throughput per core vs p90 interactivity, and the
speedup of one engine over the best baseline at equal interactivity.

Input: JSONL rows from ``bench.client`` (label, interactivity_p90,
throughput_per_core). Runs that no other run of the same label beats on both
metrics form that label's frontier.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def frontier(points: list[tuple]) -> list[tuple]:
    """points: (interactivity, throughput). Returns frontier sorted by interactivity."""
    pts = sorted(set(points), key=lambda p: (-p[0], -p[1]))
    out, best_tp = [], -1.0
    for x, y in pts:  # walk from most interactive down; keep strictly better throughput
        if y > best_tp:
            out.append((x, y))
            best_tp = y
    return sorted(out)


def throughput_at(front: list[tuple], x: float) -> float | None:
    """Best throughput the frontier offers at interactivity >= x (step function:
    a deployment that is at least that interactive)."""
    ys = [y for (xi, y) in front if xi >= x]
    return max(ys) if ys else None


def compare(rows: list[dict], engine: str, baselines: list[str]) -> dict:
    by = {}
    for r in rows:
        by.setdefault(r["label"], []).append((r["interactivity_p90"], r["throughput_per_core"]))
    fronts = {k: frontier(v) for k, v in by.items()}
    if engine not in fronts:
        raise KeyError(f"no rows for {engine}")
    base_pts = sorted({p for b in baselines for p in fronts.get(b, [])})
    best_base = frontier(base_pts)
    eng = fronts[engine]
    speedups = []
    for x, y in best_base:
        e = throughput_at(eng, x)
        speedups.append({"interactivity": x, "baseline_tp_per_core": y, "engine_tp_per_core": e,
                         "speedup": (e / y) if e else None})
    single_user = {
        "engine_max_interactivity": max(x for x, _ in eng),
        "baseline_max_interactivity": max(x for x, _ in best_base) if best_base else None,
    }
    if single_user["baseline_max_interactivity"]:
        single_user["speedup"] = single_user["engine_max_interactivity"] / single_user["baseline_max_interactivity"]
    covered = [s for s in speedups if s["speedup"]]
    return {
        "fronts": fronts,
        "vs_best_baseline": speedups,
        "beats_everywhere": bool(covered) and len(covered) == len(speedups) and all(s["speedup"] > 1 for s in covered),
        "max_speedup": max((s["speedup"] for s in covered), default=None),
        "single_user": single_user,
    }


def plot(fronts: dict, path: str):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, f in sorted(fronts.items()):
        xs, ys = zip(*f)
        ax.plot(xs, ys, marker="o", label=label)
    ax.set_xlabel("p90 interactivity (tok/s/user)")
    ax.set_ylabel("throughput per NeuronCore (tok/s)")
    ax.set_yscale("log")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    return True


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--engine", required=True)
    ap.add_argument("--baselines", nargs="+", required=True)
    ap.add_argument("--plot")
    a = ap.parse_args(argv)
    rows = [json.loads(line) for p in a.results for line in Path(p).read_text().splitlines() if line.strip()]
    res = compare(rows, a.engine, a.baselines)
    if a.plot:
        plot(res["fronts"], a.plot)
    res["fronts"] = {k: [list(p) for p in v] for k, v in res["fronts"].items()}
    print(json.dumps(res, indent=2, default=float))


if __name__ == "__main__":
    main()
