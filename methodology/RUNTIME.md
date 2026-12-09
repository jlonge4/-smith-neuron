# The runtime layer on Neuron

On GPUs, µSmith replays one CUDA graph per step with no host synchronization.
On Neuron the cost to drive down is different: the runtime's per-NEFF
scheduling and teardown around each execution, host-side input prep, and
program switches between buckets and phases.

## Measure it first

`engine.stats()` (and `GET /stats` on the server) splits every step into host
time and executor time per phase, plus the padding fraction. Compare the step's
device time (profile) with its wall time. The difference is runtime overhead.

## v0 -> better (each is a direction to entitle, try and log)

1. **One NEFF per step and bucket** (`usmith lower`): the whole step, sampling included, is one
   submission. Never one NEFF per kernel.
2. **Async submission:** v0 is the Rust host (`rust/usmith-serve`, executor `nrt`): synchronous
   `nrt_execute` on every rank, one scoped thread per rank per step. Next steps are persistent
   per-rank threads, then NRT async (`nrt_async.h`, `NEURON_RT_ASYNC_EXEC_MAX_INFLIGHT_REQUESTS`,
   hard limit 63 in flight). Keep a bounded number of steps in flight and never wait on the device for
   anything the next step doesn't need.
3. **Device-side token feedback:** the sampled token of step n is the input of step n+1 on the device.
   Only tokens to stream cross to the host.
4. **Program switches:** prefill/decode alternation in one process costs a program switch. Measure it.
   Options are fewer switches (batched prefill windows), disaggregation (a prefill role and a decode
   role), or co-scheduling.
5. **Host work off the critical path:** scheduling, page allocation, detokenization and HTTP on other
   threads. µSmith's agents found I/O-thread and tokenizer fixes on the request path.

## The baseline to beat is already async

sglang-neuron v0.1.0 runs every LLM on one asynchronous runtime: uploads overlap the previous step, two
launches are in flight, sampling runs on the device, and decode steps run back to back. vllm-neuron has
async scheduling with device-to-device token feedback. A specialized engine wins on Trainium by doing
the same and more, for one model and one deployment, not by assuming the baselines are naive.

## Language

Serving runs in Rust (`rust/usmith-serve`): server, continuous batching, KV page allocation and the
step loop, calling libnrt directly. Python stays at build time (programs, NKI kernels, lowering,
`usmith export`) and as the oracle: the `pyref` executor drives the NumPy reference kernels through
`python -m usmith.runtime.stepworker`, and `tests/parity.rs` requires the Rust engine to produce the
same tokens as `usmith/runtime/engine.py`. Any change to the scheduling policy goes into both engines,
or the parity test fails.
