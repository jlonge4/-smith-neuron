# Subagent brief (LOOP.md step 4)

The coordinator fills this in for every direction. A subagent knows only its brief. Generate the
header with `usmith brief <c> --direction ... --class ... --nodes ... --base <sha> --host ... --cores ...
--port ... --owns ... [--attribution attr.json] [--hardware <host hw>]`. It takes the target TP, shapes
and floors from campaign.yaml and `entitle`. Measuring at another TP needs `--tp N --override-reason`,
and the brief then prints both configs; the kernel is still written for the target shard. Never paste
numbers worked out by hand: hand math and a TP1 brief for a TP4 campaign both sent agents the wrong
way (2026-12-10).

```
DIRECTION: <one line>. Class: kernel | between | deployment | serving.
GAP IT REMOVES: <node(s)>, from `usmith attribute` (attach the JSON rows): span, floor, bytes, % of roof.
PREDICTION: step time after the change, <X> ms, from <the arithmetic on the rows above>.
BASE: `git checkout -B <name> <sha>` first (worktrees are created from main).
HOST / CORES / PORT: <host>, NEURON_RT_VISIBLE_CORES=<pair>, port <p>. Work in /dev/shm/<name>.
OWNERSHIP: you may edit <files>. You may not edit <files other agents own>.
READ: CLAUDE.md, methodology/LOOP.md, methodology/DEVICE.md (facts and rules), the TACTICS entries <ids>.
```

## What the subagent does, in order

1. **Reproduce the baseline** on your cores: the NEFF or step you will change, median of at least 5
   runs after warmup. Keep the raw timing output.
2. **Simulate first.** Run the changed kernel in the NKI simulator (`nki.simulate`, or the multi-rank
   simulator) for 1 and 2 layers at real shapes, with realistic random inputs (zeros make RMSNorm
   divide by zero), compared against the NumPy reference with a stated tolerance. The tolerance is
   relative: max |out - ref| / max |ref| <= 2e-2 for bf16 over one layer. An absolute tolerance near the
   output's own scale passes wrong kernels (a 77% error passed an absolute 0.5, 2026-12-10). Every input
   that changes the output (weights, KV cache, positions) is nonzero. A test passes only if that
   comparison passes. When it fails, localize the error with `nl.device_print(prefix, tile)`, which
   prints immediately under `nki.simulate`: print every intermediate between library calls (per rank for
   multi-rank kernels), compare each with the same NumPy intermediate, and fix the first stage over
   tolerance. To print inside a library kernel, vendor a copy. An exception is a failure. Never time a kernel in another mode (decode for prefill)
   and add it to a total.
   **Simulation passes but device output is wrong: read before you build.** First read what the engine
   actually loads and runs: the manifest (per-call NEFF, ranks, binds), the step inputs the executor
   derives, and the code path that shards weights for the sim and for the export. Diff these against the
   sim. Write a new device harness only when reading cannot explain the difference. Check each read against the code before acting on it: a
   finding from reading is a hypothesis until a test confirms it. (2026-12-10: a reported `ranks=1`
   manifest cause turned out to be a no-op; the executor always ran every rank.)
3. **Compile and measure** on device: the same measurement as step 1.
4. **Attribute** a 1-layer profile before and after with `usmith attribute`. Explain the result
   against the prediction. If you missed it, say why in terms of Q, overlap or bandwidth.
5. **Gates:** `python -m pytest -q tests`, the kernel test against the reference, and `usmith gates <c>`.
   On the laptop: `ruff check .`, `ty check`, `uvx vulture usmith engines scripts tests --min-confidence 80`.
6. **Log:** `usmith tactic add` with outcome kept | dropped | inconclusive, the before and after
   numbers, the prediction and the miss. A failed direction is logged too.
7. **Commit** in your worktree. Do not push.

## Report (under 300 words)

Baseline and result (median, spread, raw output path), prediction vs actual, the attribution rows
before and after, gate results, the TACTICS id, the commit, and the next step. Every number names
the file it came from.

## Hard rules (from DEVICE.md)

* Never modify site-packages or a shared clone. Vendor any patched library module into your copy,
  applied only where you need it.
* Never disable a library assert to get past it. Find what it guards. If the guard itself is wrong,
  fix the computation in a vendored copy and keep the assert.
* Large files go on local disk or /dev/shm, never in a synced home directory.
* `pkill -f` patterns need brackets so they do not match their own command.
