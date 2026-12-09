"""Device probe for the Rust nrt executor (no model math).

``probe(tokens, state)``: next_tokens = tokens + 1, and ``state += 1`` in place.
Returning ``state`` makes NKI alias it (the NEFF gets input
``state.must_alias_input`` and output ``state``). If the Rust executor binds one
resident device tensor under both names, after k executions ``state == k``
without any host copy. That is how the step kernel will update the KV cache.

  python scripts/probe/probe_kernel.py --simulate         # NKI CPU simulator
  NKI_ARTIFACTS_DIR=~/usmith-probe/art python scripts/probe/probe_kernel.py   # compile; keeps kernel.neff

The compile path uses ``nki.execute`` (NKI 0.8+), which compiles the NEFF and
then executes it with NKI's own runtime. That runtime needs the ``nrtpy``
package; without it only the execution step fails, after the NEFF is written.
The Rust probe (rust/usmith-serve/examples/nrt_probe.rs) does the execution.
"""
import argparse
import os

import nki
import nki.language as nl
import numpy as np

B, P, F = 8, 128, 512


@nki.jit
def probe(tokens, state):
    nxt = nl.ndarray(tokens.shape, dtype=tokens.dtype, buffer=nl.shared_hbm)
    nl.store(nxt, value=nl.add(nl.load(tokens), 1))
    nl.store(state, value=nl.add(nl.load(state), 1.0))
    return nxt, state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulate", action="store_true")
    a = ap.parse_args()
    tokens = np.arange(B, dtype=np.int32).reshape(1, B)
    state = np.zeros((P, F), np.float32)
    if not a.simulate:
        execute = getattr(nki, "execute")  # noqa: B009  NKI 0.8+ only; ty checks against the older local wheel
        try:
            nxt, st = execute(probe, tokens, state)
        except ImportError as e:  # nki.runtime needs nrtpy; the NEFF is already compiled
            neff = os.path.join(os.environ.get("NKI_ARTIFACTS_DIR", ""), "kernel.neff")
            if not os.path.exists(neff):
                raise
            print(f"compiled {neff} (NKI runtime unavailable: {e.__cause__ or e}); run it with nrt_probe")
            return
    else:
        nxt, st = nki.simulate(probe)(tokens, state)
    assert np.array_equal(nxt, tokens + 1), nxt
    assert np.all(np.asarray(st) == 1.0), "state not incremented"
    print("probe ok:", "simulator" if a.simulate else "device", nxt.tolist())


if __name__ == "__main__":
    main()
