"""Check the campaign record before saying it is captured.

  usmith audit CAMPAIGN [--docs README.md ...] [--config trn2-lnc1:1 ...] [--repo .]

Reports:
* TACTICS: ids in tactics.jsonl unique and 1..N, and every id has its TACTICS.md heading.
* Floors: every "<n> ms" next to the word "floor" in the docs matches a factory floor
  (``entitle`` at the campaign config or a ``--config hardware:tp``) within 1%.
* Unmerged work: commits on other local branches and worktrees that HEAD does not contain.
* Stop rule (warning, does not fail): the last TACTICS entries in a row that were not kept.
Exit code 1 when any check fails.
"""
from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

from ..campaign import load
from ..entitle import entitle
from . import tactics

_FLOOR = re.compile(r"floor[^.\n|]{0,80}?(\d+(?:\.\d+)?)\s*ms|(\d+(?:\.\d+)?)\s*ms[^.\n|]{0,20}floor", re.IGNORECASE)


def check_tactics(campaign) -> list:
    ids = [e["id"] for e in tactics.read(campaign)]
    errs = []
    if ids != list(range(1, len(ids) + 1)):
        errs.append(f"tactics.jsonl ids are not 1..{len(ids)}: {ids}")
    md = Path(campaign) / "TACTICS.md"
    heads = re.findall(r"^## T(\d+) ", md.read_text(), re.MULTILINE) if md.exists() else []
    if sorted(int(h) for h in heads) != sorted(ids):
        errs.append(f"TACTICS.md headings {heads} do not match tactics.jsonl ids {ids}")
    return errs


def factory_floors_ms(campaign, configs: list, kv_len: int | None = None) -> dict:
    c0 = load(campaign)
    b = c0.cfg.get("benchmark", {})
    kv = kv_len or (int(b.get("isl", 0)) + int(b.get("osl", 0))) or 2048
    out = {}
    for hw, tp in [(None, None)] + configs:
        c = load(campaign, hw, tp)
        bucket = c.decode_buckets()[0]
        for k in sorted({kv, 2048}):
            e = entitle(c.programs()[("decode", bucket)], c.hw, {"kv_len": k})
            out[f"{c.hw.name} TP{c.layout.tp} kv{k}"] = e.floor_ideal * 1e3
    return out


def check_floors(paths: list, floors: dict) -> list:
    errs = []
    for p in paths:
        p = Path(p)
        if not p.exists():
            continue
        for i, line in enumerate(p.read_text().splitlines(), 1):
            for m in _FLOOR.finditer(line):
                v = float(m.group(1) or m.group(2))
                if not any(abs(v - f) <= 0.01 * f or abs(v - round(f, 1)) < 0.051 for f in floors.values()):
                    errs.append(f"{p}:{i}: floor {v} ms matches no factory floor {sorted({round(f, 2) for f in floors.values()})}")
    return errs


def unmerged(repo=".") -> list:
    def git(*a):
        return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True, check=False).stdout
    out = []
    for b in git("for-each-ref", "--format=%(refname:short)", "refs/heads").split():
        n = git("rev-list", "--count", f"HEAD..{b}").strip()
        if n and n != "0":
            out.append(f"branch {b}: {n} commits not in HEAD")
    for line in git("worktree", "list", "--porcelain").split("\n\n"):
        wt = next((x[9:] for x in line.splitlines() if x.startswith("worktree ")), None)
        if wt and Path(wt).resolve() != Path(repo).resolve():
            dirty = subprocess.run(["git", "-C", wt, "status", "--porcelain", "--untracked-files=no"],
                                   capture_output=True, text=True, check=False).stdout.strip()
            if dirty:
                out.append(f"worktree {wt}: uncommitted changes")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="usmith audit", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("campaign")
    ap.add_argument("--docs", nargs="*", help="default: README.md, the campaign's STATUS.md, engines/*/NOTES.md")
    ap.add_argument("--config", nargs="*", default=[], help="hardware:tp pairs the docs also quote, e.g. trn2-lnc1:1")
    ap.add_argument("--repo", default=".")
    a = ap.parse_args(argv)
    configs = [(h, int(t)) for h, _, t in (c.partition(":") for c in a.config)]
    docs = a.docs if a.docs is not None else (
        ["README.md", str(Path(a.campaign) / "STATUS.md")] + [str(p) for p in Path("engines").glob("*/NOTES.md")])
    floors = factory_floors_ms(a.campaign, configs)
    errs = check_tactics(a.campaign) + check_floors(docs, floors)
    pending = unmerged(a.repo)
    for k, v in floors.items():
        print(f"factory floor {k}: {v:.2f} ms")
    for e in errs:
        print("FAIL", e)
    for p in pending:
        print("UNMERGED", p)
    stop = tactics.stop_message(a.campaign)
    if stop:
        print("WARN", stop)
    if not errs and not pending:
        print("audit: ok")
    return 1 if errs or pending else 0
