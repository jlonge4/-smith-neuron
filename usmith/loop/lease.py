"""NeuronCore and port leases for agents sharing one host.

A lease file (default ``/dev/shm/usmith_leases.json``) maps an owner to cores, a port and an expiry.
``acquire`` fails if any core or the port is held by another owner's unexpired lease. Run scripts
call ``check`` with the cores they are about to use (``NEURON_RT_VISIBLE_CORES``) before touching
the device. Cores share HBM in pairs, so a lease on one core of a pair also reserves its neighbour.

Host memory: ``/dev/shm`` is RAM and counts toward the host's memory cap with every process. Going
over the cap kills the whole host (``MemoryCapExceeded``). A lease with ``mem_gb`` (the peak RSS of
the job: a weight export, a build) is refused when the leased total plus the current ``/dev/shm``
usage would pass ``USMITH_MEM_CAP_GB`` (default 100, under a trn2.3xlarge's 117.9 GiB cap).

  usmith lease acquire --cores 2-3 --port 8050 --owner own-mlp [--hours 12] [--mem-gb 50]
  usmith lease check   --cores 2-3 --owner own-mlp
  usmith lease release --owner own-mlp
  usmith lease show
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import sys
import time
from pathlib import Path

DEFAULT = os.environ.get("USMITH_LEASES", "/dev/shm/usmith_leases.json")


def mem_cap_gb() -> float:
    return float(os.environ.get("USMITH_MEM_CAP_GB", "100"))


def shm_used_gb(path: str = "/dev/shm") -> float:
    import shutil
    try:
        return shutil.disk_usage(path).used / 2**30
    except OSError:
        return 0.0


def parse_cores(spec: str) -> set:
    """'2-3', '2,3', '4-7' -> {2, 3} etc."""
    out: set = set()
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            continue
        lo, _, hi = part.partition("-")
        out |= set(range(int(lo), int(hi or lo) + 1))
    return out


def with_pairs(cores: set) -> set:
    return cores | {c ^ 1 for c in cores}


@contextlib.contextmanager
def _locked(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        text = f.read()
        data = json.loads(text) if text.strip() else {}
        now = time.time()
        data = {k: v for k, v in data.items() if v["expires"] > now}
        yield data
        f.seek(0)
        f.truncate()
        json.dump(data, f, indent=1)


def conflicts(data: dict, owner: str, cores: set, port: int | None = None) -> list:
    want = with_pairs(cores)
    out = []
    for o, v in data.items():
        if o == owner:
            continue
        shared = want & with_pairs(set(v["cores"]))
        if shared:
            out.append(f"cores {sorted(shared)} (with pair neighbours) held by {o}")
        if port is not None and v.get("port") == port:
            out.append(f"port {port} held by {o}")
    return out


def acquire(owner: str, cores: str, port: int | None = None, hours: float = 12.0, path: str | Path = DEFAULT,
            mem_gb: float = 0.0, shm_gb: float | None = None) -> dict:
    cs = parse_cores(cores)
    with _locked(Path(path)) as data:
        bad = conflicts(data, owner, cs, port)
        others = sum(v.get("mem_gb", 0.0) for o, v in data.items() if o != owner)
        shm = shm_used_gb() if shm_gb is None else shm_gb
        if mem_gb and others + shm + mem_gb > mem_cap_gb():
            bad.append(f"memory: {mem_gb:.0f} GB + leased {others:.0f} GB + /dev/shm {shm:.0f} GB "
                       f"> cap {mem_cap_gb():.0f} GB")
        if bad:
            raise RuntimeError("lease refused: " + "; ".join(bad))
        data[owner] = {"cores": sorted(cs), "port": port, "mem_gb": mem_gb, "expires": time.time() + hours * 3600}
        return dict(data[owner])


def check(owner: str, cores: str, path: str | Path = DEFAULT) -> None:
    """Raise unless ``owner`` holds a lease on ``cores`` and nobody else holds them or their pairs."""
    cs = parse_cores(cores)
    with _locked(Path(path)) as data:
        mine = set(data.get(owner, {}).get("cores", []))
        if not cs <= mine:
            raise RuntimeError(f"{owner} holds no lease on cores {sorted(cs - mine)}; run `usmith lease acquire`")
        bad = conflicts(data, owner, cs)
        if bad:
            raise RuntimeError("cores in use: " + "; ".join(bad))


def release(owner: str, path: str | Path = DEFAULT) -> None:
    with _locked(Path(path)) as data:
        data.pop(owner, None)


def show(path: str | Path = DEFAULT) -> dict:
    with _locked(Path(path)) as data:
        return dict(data)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="usmith lease", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["acquire", "check", "release", "show"])
    ap.add_argument("--owner")
    ap.add_argument("--cores", default=os.environ.get("NEURON_RT_VISIBLE_CORES", ""))
    ap.add_argument("--port", type=int)
    ap.add_argument("--hours", type=float, default=12.0)
    ap.add_argument("--mem-gb", type=float, default=0.0, help="peak host RAM of the job (export, build)")
    ap.add_argument("--file", default=DEFAULT)
    a = ap.parse_args(argv)
    try:
        if a.action == "acquire":
            print(json.dumps(acquire(a.owner, a.cores, a.port, a.hours, a.file, a.mem_gb)))
        elif a.action == "check":
            check(a.owner, a.cores, a.file)
            print("ok")
        elif a.action == "release":
            release(a.owner, a.file)
        else:
            print(json.dumps(show(a.file), indent=1))
    except RuntimeError as e:
        print(e, file=sys.stderr)
        return 1
    return 0
