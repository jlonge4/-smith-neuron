# Entitlement: the measuring stick for every decision

This is the [Hardware Entitlement to Roofline curriculum](https://groundedai.tech/blog/hardware-entitlement-roofline-curriculum/)
applied at three levels: a kernel, a serving step, and a deployment. Every
proposal in the loop starts from an entitlement and ends with a measured point
that is explained against it.

> Take an op and a chip, derive from documentation how fast the op can run (its
> **entitlement**), measure how fast it does run, and explain the gap.

## Core model

```
T_best  = max(W/P, Q/BW)        full overlap
T_worst = W/P + Q/BW            no overlap
W/T    <= min(P, I*BW),  I = W/Q,  ridge I* = P/BW
```

* **W** comes from shapes, **P** and **BW** come from docs, and **Q** comes from the code. Most errors are in Q.
* Q counts every crossing of the slow link, HBM to SBUF, including stores and reloads. Keep it as a
  table of transfers (`usmith.roofline.Transfer`), never as a sum of tensor sizes.
* Missing overlap can at most double the time. A kernel that is **more than 2x under its roof** is losing
  time to something else (see the checklist below).
* "Low entitlement means fix Q; high entitlement with a large measured gap means fix execution."

`usmith/roofline.py` implements this. `tests/test_roofline.py` reproduces every
worked number in the curriculum (Days 1-6), so the tool and the method agree.

## Roofs: spec vs measured (Phase 0, curriculum Day 4)

Every roof in `usmith/hw.py` is labelled `spec` or `measured`. Before the first
proposal, measure the roofs on the campaign host and write them to
`campaigns/<c>/roofs.json`:

* **Bandwidth roof:** run an NKI copy kernel HBM -> SBUF -> HBM, compute BW = bytes moved / time,
  sweep the transfer size, and find where BW flattens. Compare one core against all the cores that
  share an HBM bank.
* **Compute roof:** loop a resident bf16 matmul with its operands already in SBUF:
  P = 2MNK x loops / time.
* **Collective latency:** run small all-reduce and all-gather at the campaign's TP size (nccom-test or an
  in-kernel `nki.collectives` microbench). Decode collectives are latency-bound.
* If a measurement beats a spec roof, a spec input is wrong (often the clock). Fix the roof, not the
  measurement.

```json
{"hbm_bw": 5.9e11, "te_peak": {"bf16": 8.1e13}, "link_bw": 3.0e11,
 "note": "copy-kernel sweep + resident matmul, trn3 host <id>, SDK <ver>, 2026-12-xx"}
```

The Trn2 HBM figure (375 GB/s per physical core) is flagged in the curriculum
as the weakest number on the sheet. The Trn3 numbers are equal shares of per-chip
ceilings. Neither should be trusted for a ridge before it has been measured.

**Scope (LNC):** a roof belongs to one logical core at one LNC setting. With
LNC=2, loads that both physical cores issue unconditionally count once per
physical core (`Transfer(per_physical_core=True)`). Counting them once
overstates I by about 29% in the curriculum's Day-6 example.

## Level 1: a kernel (curriculum Day 7, verbatim procedure)

1. Write the shapes and dtype as numbers.
2. Count W from the shapes.
3. Count Q as a table of every transfer (size x count), stores included. Confirm that resident data fits
   in SBUF (28 MiB per NeuronCore-v3) and that PSUM tiles fit (2 MiB, 8 banks of 128x512 fp32).
4. Compute I, T_best and T_worst.
5. Profile with Neuron Explorer, skipping the first run. Take T_measured from the device timeline.
   (Skills: `neuron-nki-profiling`, `neuron-nki-profile-querying`.)
6. Compare against the profiler's summary: Raw Flops, HBM read + write bytes, Mm Arithmetic Intensity.
   Tensor Engine transposes add to Raw Flops but not to Mm intensity.
7. Plot the roof, the ridge, the entitlement point and the measured point. The measured point should sit
   directly below the entitlement point.
8. Attribute the gap on the timeline. The parts must sum to the whole gap.
9. Change the tiling once, predict the new point, measure, and explain any miss through Q.

### Gap causes checklist

1. **Tensor Engine idle:** gaps between matmul instructions.
2. **No overlap:** DMA and matmul run serially.
3. **Extra bytes:** the profiler's DMA bytes exceed your Q.
4. **Slower engine:** a Vector or Scalar op stalls the Tensor Engine.
5. **Fixed cost:** time before the first matmul and after the last.
6. **Busy but slow:** the TE row is solid, but W / busy time is below P. Check the tile sizes and the
   Throttling row.

### Common mistakes

| Mistake | Effect | Catch it |
|---|---|---|
| Counting tensor sizes, not bytes moved | Overstates I | Walk the loop nest; count transfer x reload times |
| Spec BW the access pattern can't reach | Overstates entitlement left of the ridge | Measure BW with a copy kernel |
| Whole-model latency vs one op's roof | Includes other ops and host time | Entitle and measure one op from the device timeline |
| Calling a gap wasted compute when another engine binds | The binding roof isn't on the plot | Entitle each step against its own engine |
| Wrong LNC scope | Wrong roof; per-core loads miscounted | Check LNC; count per-core loads per physical core |

## Level 2: a serving step (`usmith entitle`)

Each node in the step program registers its own W/Q, so the whole step can be
entitled before anything runs:

```
usmith entitle campaigns/qwen3-8b-latency --phase decode --bucket 1 --kv-len 2048
```

* `floor_ideal = max(sum W / P, mandatory Q / BW) + collectives`. Mandatory Q is the bytes no program
  structure can avoid: weights, KV cache and embedding rows. Every intermediate stays on chip. This is
  the target.
* `floor_as_written` = the sum of the node floors. It is the best this program structure can do if every
  kernel hits its roof but nothing overlaps across nodes.
* With a measured step (and per-node times from the profile, grouped by the `<node>::` instruction-name
  prefix):

```
measured - ideal = (as_written - ideal)      structure: fix Q (fuse, keep resident, fewer bytes)
                 + (measured - as_written)   execution: fix overlap, utilization, runtime overhead
```

The per-node table, ranked by gap, is where the next proposal comes from.

**Qwen3-8B decode, B=1, TP4** (spec roofs; re-run with measured roofs):

| hardware | ideal floor | of which collectives | per-request ceiling |
|---|---|---|---|
| trn3-lnc1 | 6.58 ms | 0.27 ms (72 x all_reduce at ~3.7 us) | ~152 tok/s |
| trn2-lnc2 | 5.97 ms | 0.58 ms (72 x all_reduce at ~8 us) | ~167 tok/s |

At B=1 the step is about 98% weight bandwidth. The levers are therefore (a) execution: get the measured
step onto the weight-streaming roof, with HBM never idle at kernel boundaries (the µSmith single-user
campaign); (b) fewer bytes per token (fp8 weights roughly halve the floor; this needs an accuracy gate);
(c) fewer or cheaper collectives: 72 standalone all-reduces are 4-10% of the floor, which makes in-kernel
`nki.collectives` with schedule edges, or a different TP, real directions.

## Level 3: a deployment

The ideal floor at each decode batch size and context gives the throughput
ceiling per core. Pareto points (benchmark) are compared against it, as well as
against the baselines. The `neuron-parallelism-planner` and
`neuron-hardware-entitlement` skills cover TP/CP and bucket choices with their
own analytic engine. Use them to cross-check `usmith entitle` when choosing a
deployment.
