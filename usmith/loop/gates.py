"""Correctness gates. A change is kept only if it is faster AND passes them.

Gates are shell commands listed in the campaign's ``campaign.yaml``::

    gates:
      - name: unit
        cmd: python -m pytest -q tests
        timeout: 900
      - name: gsm8k
        cmd: python scripts/gsm8k_gate.py --url http://127.0.0.1:8000 --min-acc-vs baselines/gsm8k_vllm.json
        milestone: true

Fast gates run on every candidate; ``milestone: true`` gates run at
milestones (``--milestone``). Results go to ``<campaign>/gates/<time>.json``.
The fresh-subagent review gate is procedural (see methodology/LOOP.md) and is
recorded with ``--review-passed`` / ``--review-notes``.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml


def load(campaign: Path) -> dict:
    return yaml.safe_load((campaign / "campaign.yaml").read_text())


def run(campaign: str | Path, milestone: bool = False, only: list | None = None, cwd: str | Path = ".",
        review_passed: bool | None = None, review_notes: str = "") -> dict:
    camp = Path(campaign)
    cfg = load(camp)
    results = []
    for g in cfg.get("gates", []):
        if only and g["name"] not in only:
            continue
        if g.get("milestone") and not milestone:
            continue
        t0 = time.time()
        try:
            p = subprocess.run(g["cmd"], shell=True, cwd=cwd, capture_output=True, text=True, check=False,
                               timeout=g.get("timeout", 1800))
            ok, tail = p.returncode == 0, (p.stdout + p.stderr)[-4000:]
        except subprocess.TimeoutExpired:
            ok, tail = False, "TIMEOUT"
        results.append({"name": g["name"], "ok": ok, "seconds": round(time.time() - t0, 1), "tail": tail})
    if review_passed is not None:
        results.append({"name": "fresh-subagent-review", "ok": review_passed, "seconds": 0, "tail": review_notes})
    out = {"time": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"), "milestone": milestone,
           "passed": all(r["ok"] for r in results) and bool(results), "results": results}
    gdir = camp / "gates"
    gdir.mkdir(exist_ok=True)
    (gdir / f"{out['time'].replace(':', '')}.json").write_text(json.dumps(out, indent=2))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="usmith gates")
    ap.add_argument("campaign")
    ap.add_argument("--milestone", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--review-passed", choices=["yes", "no"])
    ap.add_argument("--review-notes", default="")
    a = ap.parse_args(argv)
    rp = None if a.review_passed is None else a.review_passed == "yes"
    out = run(a.campaign, a.milestone, a.only, review_passed=rp, review_notes=a.review_notes)
    for r in out["results"]:
        print(f"{'PASS' if r['ok'] else 'FAIL'} {r['name']} ({r['seconds']}s)")
        if not r["ok"]:
            print("   " + r["tail"][-1500:].replace("\n", "\n   "))
    print("ALL GATES PASSED" if out["passed"] else "GATES FAILED")
    sys.exit(0 if out["passed"] else 1)


if __name__ == "__main__":
    main()
