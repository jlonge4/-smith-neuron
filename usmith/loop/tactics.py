"""The optimization log (TACTICS.md + tactics.jsonl).

Every direction the agents try is recorded -- kept or dropped -- with its
measured effect and the lesson. Later proposals (and later campaigns) read the
log to reuse what worked and avoid what failed. The markdown is for humans and
agents; the JSONL is for search and plots.

Categories follow µSmith's four classes:
  kernel      inside one kernel (algorithm, tiles, engine balance, layouts)
  between     kernel boundaries (fusion, schedule/runtime edges, collectives in compute)
  deployment  parallelism, prefill/decode split, buckets
  serving     scheduling, caching, runtime/front end, speculation
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
from pathlib import Path

CATEGORIES = ("kernel", "between", "deployment", "serving")
OUTCOMES = ("kept", "dropped", "reverted", "inconclusive")


def add(campaign: str | Path, *, direction: str, category: str, outcome: str, metric: str = "",
        before: float | None = None, after: float | None = None, entitlement: str = "", lesson: str = "",
        evidence: list | None = None, commit: str = "") -> dict:
    if category not in CATEGORIES:
        raise ValueError(f"category must be one of {CATEGORIES}")
    if outcome not in OUTCOMES:
        raise ValueError(f"outcome must be one of {OUTCOMES}")
    if outcome == "kept" and (before is None or after is None):
        raise ValueError("a kept change needs a measured before and after")
    camp = Path(campaign)
    rows = list(read(camp))
    entry = {
        "id": len(rows) + 1,
        "time": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "direction": direction, "category": category, "outcome": outcome, "metric": metric,
        "before": before, "after": after,
        "delta_pct": (100.0 * (after - before) / before) if (before and after is not None) else None,
        "entitlement": entitlement, "lesson": lesson, "evidence": evidence or [], "commit": commit,
    }
    with (camp / "tactics.jsonl").open("a") as f:
        f.write(json.dumps(entry) + "\n")
    md = camp / "TACTICS.md"
    if not md.exists():
        md.write_text("# TACTICS\n\nOptimization log. Append with `usmith tactic add`; never edit past entries.\n")
    delta = f" ({entry['delta_pct']:+.1f}%)" if entry["delta_pct"] is not None else ""
    lines = [
        f"\n## T{entry['id']:03d} [{category}] {direction} -- **{outcome}**",
        f"- when: {entry['time']}" + (f", commit `{commit}`" if commit else ""),
    ]
    if metric:
        lines.append(f"- {metric}: {before} -> {after}{delta}")
    if entitlement:
        lines.append(f"- entitlement: {entitlement}")
    if lesson:
        lines.append(f"- lesson: {lesson}")
    if evidence:
        lines.append("- evidence: " + ", ".join(f"`{e}`" for e in evidence))
    with md.open("a") as f:
        f.write("\n".join(lines) + "\n")
    return entry


def read(campaign: str | Path):
    p = Path(campaign) / "tactics.jsonl"
    if p.exists():
        for line in p.read_text().splitlines():
            if line.strip():
                yield json.loads(line)


def search(campaign: str | Path, term: str = "", category: str | None = None, outcome: str | None = None):
    t = term.lower()
    for e in read(campaign):
        if category and e["category"] != category:
            continue
        if outcome and e["outcome"] != outcome:
            continue
        if t and t not in (e["direction"] + " " + e["lesson"]).lower():
            continue
        yield e


STOP_AFTER = 3


def unkept_streak(campaign: str | Path) -> int:
    """Number of most recent entries in a row whose outcome is not "kept" (the stop rule in
    methodology/LOOP.md: at STOP_AFTER, re-profile and re-rank the gaps before the next direction)."""
    n = 0
    for e in reversed(list(read(campaign))):
        if e.get("outcome") == "kept":
            break
        n += 1
    return n


def stop_message(campaign: str | Path) -> str | None:
    n = unkept_streak(campaign)
    if n < STOP_AFTER:
        return None
    return (f"STOP RULE: the last {n} directions were not kept. Re-profile the current best build, re-rank the "
            "gaps and write the new ranking to STATUS before proposing another direction (methodology/LOOP.md).")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="usmith tactic")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("campaign")
    a.add_argument("--direction", required=True)
    a.add_argument("--category", required=True, choices=CATEGORIES)
    a.add_argument("--outcome", required=True, choices=OUTCOMES)
    a.add_argument("--metric", default="")
    a.add_argument("--before", type=float)
    a.add_argument("--after", type=float)
    a.add_argument("--entitlement", default="")
    a.add_argument("--lesson", default="")
    a.add_argument("--evidence", nargs="*")
    a.add_argument("--commit", default="")
    s = sub.add_parser("search")
    s.add_argument("campaign")
    s.add_argument("term", nargs="?", default="")
    s.add_argument("--category", choices=CATEGORIES)
    s.add_argument("--outcome", choices=OUTCOMES)
    args = ap.parse_args(argv)
    if args.cmd == "add":
        e = add(args.campaign, direction=args.direction, category=args.category, outcome=args.outcome,
                metric=args.metric, before=args.before, after=args.after, entitlement=args.entitlement,
                lesson=args.lesson, evidence=args.evidence, commit=args.commit)
        print(json.dumps(e))
        msg = stop_message(args.campaign)
        if msg:
            print(msg)
    else:
        for e in search(args.campaign, args.term, args.category, args.outcome):
            print(f"T{e['id']:03d} [{e['category']}/{e['outcome']}] {e['direction']} :: {e['lesson']}")


if __name__ == "__main__":
    main()
