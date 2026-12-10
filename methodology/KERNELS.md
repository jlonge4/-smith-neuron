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
   mistake. The library is the starting point for v0, not the engine. See "When to write your own
   kernel" below.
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

## When to write your own kernel

An engine that runs the same library kernels as a baseline can only beat it on launches and glue. The
large gains come from kernels written for one model's exact shapes. Stop tuning a library kernel and
write an engine-owned one for a node when both hold:

1. `usmith attribute` puts the node at more than 1.3x its floor, and the node's gap is one of the two
   largest in the step.
2. Either two directions that only change the library kernel's arguments or flags on that node are
   logged dropped or inconclusive in TACTICS, or the attributed cause is something the library's
   arguments do not control (DMA queue choice, tile order, layout, prefetch across a kernel boundary).

The engine-owned kernel goes in `engines/<engine>/kernels/`. It is specialized to the engine's bucket
shapes and TP shard only, follows the workflow above (spec, entitlement in the docstring, simulator
test, device test), and is kept only if it beats the library kernel on device at every bucket it
serves. Copying the library kernel as the first version is allowed. The direction's TACTICS entry
names the library directions that triggered it.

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
