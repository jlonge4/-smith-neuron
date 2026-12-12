# Writing kernels for the engine

Every kernel is written from source in NKI. The NKI compiler is separate from
the Neuron graph compiler and keeps the execution order and memory allocation
the author specifies, so what the agent writes is what runs.

## Workflow per kernel

1. **Spec:** the reference implementation in `usmith/kernels/reference.py` (or a new reference for a
   fused kernel, registered next to it) defines the semantics: inputs, outputs, layouts and dtypes.
2. **Entitle first:** W, the Q table, the binding roof and T_best for the bucket shapes this engine uses
   (`methodology/ENTITLEMENT.md`, Level 1). Write the numbers in the kernel's docstring.
3. **Start from the NKI Library** when it has the op (RMSNorm, attention, MLP, etc.:
   `aws-neuron/nki-library`). Specialize it to this model's exact shapes. Generality is what we are
   removing. **Copy the call sites first:** when a baseline (vllm-neuron, sglang-neuron) already serves
   the model, its calls into nkilib give arguments, layouts and kernel choices (prefill CTE vs decode TKG,
   TP sharding) that are known to work on device. Start from those, then specialize. Using a decode
   (TKG) kernel for prefill shapes, or working out arguments by trial, costs a device compile per
   mistake. The library kernel is where specialization starts. See "Specializing a library kernel to
   the model's shapes" below.
4. **Author** with the `neuron-nki-writing` skill. It reads `references/nki-language-constraint.md`
   before writing any NKI. Fix compile errors with `neuron-nki-debugging` (an index of the NCC error
   codes). Look up APIs with `neuron-nki-docs`.
5. **Test** against the reference on the target instance, at every bucket shape, with bf16 tolerances
   (`engines/<engine>/tests/`). The debugging skill checks compilation, not numerics. The test is
   mandatory.
6. **Profile and explain** (`neuron-nki-profiling`, `neuron-nki-profile-querying`): the measured point
   against the entitlement point, with the gap attributed by the six-cause checklist.
7. **Register:** add `kernel name -> "engines.<engine>.kernels.<file>:<function>"` to `NKI_KERNELS` in
   `engines/<engine>/engine.py`.

## Specializing a library kernel to the model's shapes

Once the base engine runs on library kernels, the work is: take the model's exact shapes, profile
where each library kernel loses time at those shapes, and remove those losses one at a time, largest
first. Do not start a kernel from scratch: a from-scratch decode MLP was 7.8x slower than the library
kernel it was meant to replace (campaign TACTICS). Steps:

1. Rank nodes by measured gap (`usmith attribute`: span minus floor). Take the largest.
2. Profile that kernel alone at the engine's shapes (`neuron-nki-profiling`,
   `neuron-nki-profile-querying`): DMA count and bytes per DMA, queues used, engine busy and idle time,
   waits between load and compute. Name the loss and the instructions (NKI source lines) that cause it.
3. If a library argument removes the loss, use it. Otherwise vendor the library kernel into
   `engines/<engine>/kernels/` and change only what removes that loss (tile sizes for these shapes, DMA
   size and queue assignment, prefetch order, dropped generality). Keep its numerics test passing.
4. Measure the kernel and the step. Keep the change only if both improve. Log it in TACTICS with the
   loss it removed and the numbers. Repeat from step 1.

Look for options that already remove the loss before writing code. HBM round trips between composed
kernels (one kernel stores to HBM, the next reloads the same tile) often have an output-in-SBUF option
(`store_output_in_sbuf`, `out_in_sb`): keeping the MLP's all-reduce input in SBUF saved 1.6% (B=1) and 2.0% (B=8)
of a decode step. Trace-time patches (monkeypatching a library function, swapping buffer kinds) are a sign the kernel
should be vendored: a vendored source edit is visible, testable and diffable; a patch is not.

Arguments and flags come first because they are cheap. When two of them on a node are dropped or
inconclusive, or the loss is something they cannot reach, go to the vendored copy.

## Engine contract for fast iteration

* A short-step build: the decode step NEFF with N layers instead of all, at the same per-rank shapes,
  selected at compile time (one knob, documented in the engine's NOTES). It is not servable; it exists so
  that a kernel change is timed and profiled in about a minute (LOOP.md step 1).
* A per-rank 1-layer device runner against NumPy for every decode batch size the server runs.

## Calling convention (needed by `usmith lower`)

```python
def <kernel>(*reads, *writes, tag: str, **attrs) -> None
```

* This is destination passing: the step kernel allocates every buffer, and the kernel writes into the
  `writes` it is given. State (the KV cache) is passed as a write and updated in place.
* Name every `nisa` instruction `f"{tag}::<what>"`. Name the first one `f"{tag}::first"` and the last
  one `f"{tag}::last"`. Node-level `runtime`/`schedule` edges map onto these names, and profile rows
  group by `tag` to give per-node times.

**Unverified on hardware:** the lowering (`usmith/graph/lower_nki.py`) and this
convention must be validated in Phase 0. That covers buffer kinds for
temporaries, calling sub-kernels inside one `@nki.jit` step, and instruction
naming. Fix the lowering, not every kernel, if they need to change.

## Between kernels: what the IR can express and how it lowers

| IR | NKI | Meaning |
|---|---|---|
| data edge (derived) | tile dependencies / semaphores | consumer waits for the data it reads |
| `runtime_edge(c, p)` | `with_schedule([...], kind=nisa.dependency.runtime)` | hardware semaphore wait, no data needed |
| `schedule_edge(c, p)` | `kind=nisa.dependency.schedule` | ordering only, may overlap on another engine; illegal if data flows |
| `prog.fuse([...], kernel)` | one kernel | intermediates never cross HBM |
| `all_reduce` / `all_gather` node | `nki.collectives.*` inside the step | named collectives can take schedule edges |

The µSmith appendix found that fusion has to preserve useful parallelism. A
persistent fused expert-GEMM kernel was slower than two kernels where the
second's blocks exit early to recover overlap. Test fusion against
"two kernels plus a schedule edge" rather than assuming the megakernel wins.

## Numerics

* bf16 weights and activations with fp32 accumulation in PSUM are the default. Any lower precision
  (fp8 weights or KV) is a direction with an accuracy gate, never a silent change.
* Greedy outputs should not depend on the batch bucket a request lands in. Making kernels batch-invariant
  (fixed K-tile order and reduction order across buckets) makes the logit gate exact and debugging much
  easier. Treat it as a goal for every kernel that reduces over K.
