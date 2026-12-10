# Device facts and rules (trn2)

Facts measured or observed on a trn2.3xlarge with the Neuron SDK 2.34 container (NKI 0.8, nkilib).
Each fact names its evidence. An entry without evidence does not go here. It goes in STATUS
under open questions.

## Host and runtime

| Fact | Evidence |
|---|---|
| Compile and serve at LNC1: `NEURON_LOGICAL_NC_CONFIG=1`. At the default LNC2, nkilib's gather fails at B=1: `index size (1) must be divisible by num_shards (2)`. | compile error, 2026-12-09 |
| LNC1 exposes 8 NeuronCores. Cores share HBM capacity in pairs: core 1 failed to allocate while core 0 held 17 GB; core 4 worked. | serve logs, 2026-12-09 |
| HBM roof: 648 GB/s for one core, counting read + write bytes, with its pair neighbor idle. Whether the two cores of a pair split this bandwidth is not measured. Measure it before placing TP ranks on both cores of a pair. | `scripts/probe/hbm_roof.py`, `campaigns/qwen3-8b-latency/roofs.json` |
| `nki.execute` writes `$NKI_ARTIFACTS_DIR/kernel.neff`, then raises ImportError because nrtpy is not in the image. That is expected: the Rust `nrt` executor runs the NEFF. | `engines/qwen3_8b/device.py:compile_part` |
| NKI parses kernel source from a file. A generated kernel (for example one with a per-layer argument list) must be written to a `.py` file and imported. | `device.py:layers_source` |
| libnrt refuses a collective NEFF unless `NEURON_RT_ROOT_COMM_ID` is set. On one node use `127.0.0.1:<port>`. | commit d8918d5 |
| Host time per decode step in usmith-serve: 6.9 µs (p50), 0.14% of a 42.25 ms step. Kernel work, not the host, sets the step time. | `campaigns/qwen3-8b-latency/bench/v1_mega_tp1_stats.json` |
| Going from 74 NEFF launches per token to 3 saved 7.4 ms (49.6 to 42.2 ms). | TACTICS T004 |

## Entitlement on the host you run on

The campaign target (`campaign.yaml: hardware`) can differ from the Phase 0 host. Compute floors
for the host you run on, from the factory. Do not do this math by hand:

```
usmith entitle campaigns/<c> --bucket 1 --kv-len 2048 --hardware trn2-lnc1 --tp 1
```

`roofs.json` names the hardware it was measured on. It applies only to that hardware.

Attribute a 1-layer profile from the factory too (`usmith attribute`, `engines/qwen3_8b/profile_map.py`).
On the production 1-layer decode NEFF (1064.2 µs) it attributes 394.27 of 394.35 MB read. Every
node's bytes equal its Q within 0.1%, so the decode gap is bandwidth achieved (394 MB / 1064 µs =
371 GB/s against 648), not extra traffic.

## Composing nkilib kernels in one NEFF

All 36 Qwen3-8B decoder layers run in one NEFF (TACTICS T004 to T006, `kernels/step.py`).

| Fact | Evidence |
|---|---|
| Mainline `attention_block_tkg` uses fixed DMA names (for example `qkv_w_sb_block_0`), and mainline mlp uses the fixed prefix `mlp_`. Two layers in one kernel give duplicate-name errors. The gpt_oss giga-kernel fork (`nkilib.models.gpt_oss.c128_giga_kernel`) names DMAs through `set_dma_name_scope`. | T004 |
| A compiler-allocated (auto) SBUF manager for attention next to mlp's fixed 200 KiB manager gives `NCC_EGCA111` at one layer. An explicit manager over all of SBUF gives `NCC_INLA001`. Capping both attention and mlp at an explicit `SbufManager(0, 200 KiB)` compiles. | T005 |
| The fork memoizes block-table index tiles in SBUF (`_ABT_CACHE`). The next layer's managers overwrite them. Without `reset_trace_state()` at the start of each layer, layer 2 onward does an out-of-bounds indirect DMA on device. | T006 |
| The fork's in-kernel KV write takes `kv_cache_update_idx` of shape (B*HKV, 1), uint32: per-head rows into the cache viewed as `[pages*heads*page_size, d]` (the executor's derived `kv_rows`). | `staged.rs` DERIVED_INPUTS, T004 |
| The attention block returns `(1, 4096)`. mlp needs `a.reshape((B, 1, H))`. | `step.py:decoder_layer` |
| For a 2048-token bucket the kernel prints `reducing block length 32->16` and halves its block length internally. | compile log |
| In the fork, `_rearrange_indices_for_batched_dma` names its DMA `v_idx_deinterleave_store_g{G}_n{N}` with no per-call index. At a 64-token prefill chunk it runs more than once per layer, so the names collide. Wrap it only around the prefill trace. Never patch site-packages. | fork source; prefill commit ad7fade |

## Rules for agents on a shared host

* Agent worktrees are created from `main`. Before working, check out the campaign branch head
  (`git checkout -B <name> <sha>`).
* Run every kernel in the NKI simulator on the host first (`nki.simulate(kernel)(*numpy_args)`, or
  the multi-rank simulator for collectives), checked against NumPy, before compiling it for the device.
  A device compile takes 2 to 10 minutes. The simulator catches shape, dtype, naming and SBUF errors.
  Simulate 1 and 2 layers at real shapes, not 36: full-size CPU simulation is slow.
* Never modify site-packages or a clone that other agents copy from. Vendor any patched module
  into your own working copy.
* Each agent gets named NeuronCores (`NEURON_RT_VISIBLE_CORES`) and its own server port. Cores
  share HBM in pairs (above), so give an agent both cores of a pair or neither.
* `pkill -f` / `pgrep -f` match the shell command that runs them. Use a bracket pattern
  (`"manifest[.]json"`) so the command does not match itself.
* Large files (weights, NEFF directories, logs over a few MB) go on local disk or `/dev/shm`, not in a
  home directory that syncs to object storage. `/dev/shm` is lost when the host goes away, so commit
  code and copy small results off the host as you go.
* Verify every number an agent reports against its primary evidence (profile row, benchmark JSON,
  timing output) before recording it. A per-phase table must sum to the measured total.
