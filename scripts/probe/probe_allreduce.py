"""TP probe: a 2-rank all-reduce, compiled to one NEFF that every rank loads.

Checks the `nrt` executor's TP path (nrt_load_collectives, one rank per
NeuronCore, ranks executing concurrently). Rank r's input is filled with r;
every rank's output must be 0 + 1 = 1.

  python scripts/probe/probe_allreduce.py --simulate          # multi-rank CPU simulator
  NKI_ARTIFACTS_DIR=~/usmith-probe/ar python scripts/probe/probe_allreduce.py   # compile; keeps kernel.neff
  NEURON_RT_ROOT_COMM_ID=127.0.0.1:62182 NEURON_RT_VISIBLE_CORES=0-1 \
  cargo run --release --features neuron --example nrt_probe_tp -- ~/usmith-probe/ar/kernel.neff
"""

import argparse
import os

import nki
import nki.collectives as ncc
import nki.isa as nisa
import nki.language as nl
import numpy as np

TP = 2
SHAPE = (128, 512)


@nki.jit
def allreduce(x, replica_group):
    # The LNC2 simulator requires src and dst in the same buffer kind.
    src = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    out = nl.ndarray(x.shape, dtype=x.dtype, buffer=nl.shared_hbm)
    nisa.dma_copy(dst=src, src=x)
    ncc.all_reduce(srcs=[src], dsts=[out], replica_group=replica_group, op=nl.add)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--simulate", action="store_true")
    a = ap.parse_args()
    # NKI 0.8 APIs (the box); the local 0.7 wheel that ty checks against lacks them.
    group = getattr(ncc, "ReplicaGroup")([list(range(TP))])  # noqa: B009
    inputs = [((np.full(SHAPE, r, dtype=np.float32),), {"replica_group": group}) for r in range(TP)]
    if a.simulate:
        simulate = getattr(nki, "multi_rank_simulate")  # noqa: B009
        outs = simulate(allreduce, world_size=TP, per_rank_inputs=inputs)
        for out in outs:
            np.testing.assert_allclose(out, sum(range(TP)))
        print(f"probe ok: simulator, {TP} ranks, all == {sum(range(TP))}")
        return
    execute = getattr(nki, "multi_rank_execute")  # noqa: B009
    try:
        execute(allreduce, world_size=TP, per_rank_inputs=inputs)
    except ImportError as e:  # NKI's own runtime (nrtpy) is not in the image; the NEFF is what we need
        neff = os.path.join(os.environ.get("NKI_ARTIFACTS_DIR", ""), "kernel.neff")
        if not os.path.exists(neff):
            raise
        print(f"compiled {neff} (NKI runtime unavailable: {e.__cause__ or e}); run it with nrt_probe_tp")


if __name__ == "__main__":
    main()
