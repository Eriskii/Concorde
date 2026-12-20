# GPU Round-Trip Latency & Keep-Awake Leases

Concorde's GPU stages lose to CPU/GPU round trips, not to GPU throughput (`SPEED.md`, `TYPES.md`). Hardware
measurements on Apple M5 Pro (20 GPU cores, macOS 26.4) established what a round trip costs and how to eliminate it.
The resulting runtime primitives — bounded single-command-buffer `CommandBatch` chains with GPU-resident indirect counts
(`concorde_gpu::Len::device`) and the bounded keep-awake lease (`concorde_gpu::awake::Awake`) — live directly in
`crates/concorde-gpu`.

## Hardware verdict (M5 Pro, macOS 26.4)

1. **Live CPU/GPU communication through shared memory does not work on this hardware.** Across all 36 shader/buffer
   combinations (`coherent(device)`, `seq_cst` device fences, atomic RMWs, untracked/write-combined/wrapped buffers), a
   running kernel never sees CPU writes made after its command buffer starts, and the CPU never sees a running kernel's
   writes until ~15 us after `GPUEndTime`. GPU caches flush/invalidate only at command-buffer boundaries.
2. **Round-trip latency is dominated by GPU startup, not commit/event mechanics.** Cold commit-to-store-seen takes
   95-129 us (57-78 us waiting for `GPUStartTime`, 2-4 us kernel run, ~15 us flush); event-gated Metal 3 (100 us) and
   Metal 4 (122 us) pay the same startup latency.
3. **A one-thread keep-awake lease (`concorde_gpu::awake::Awake`) cuts boundary latency 2-3x.** Spinning one resident
   thread on its own queue in bounded <= 10 ms leases drops GPU startup from 57-103 us to **10-18 us**: commit-to-store
   **29-31 us** (was 95), `waitUntilCompleted` **54-57 us** (was 107-117), event-gated **31-33 us** (was 100-122), with
   no measurable throughput loss.
4. **Dependent steps on the GPU cost ~1 us.** Dependent indirect dispatches inside one command buffer (**1.3 us** GPU)
   and in-GPU queue steps (0.26-0.86 us/step with required device fences) are 30-100x faster than host round trips.
5. **Co-residency is not guaranteed.** Dynamic caching gives 240 groups of 256 threads at 0 KiB TG memory, 140-235 at
   16 KiB, and 60 at 32 KiB (or 51-60 at 1,024 threads), varying with competing workloads. Designs assuming co-residency
   can deadlock; all cross-group coordination must be fueled or serialized via command-buffer/queue ordering.

**Architecture choice:** chain dependent rounds inside a single bounded `CommandBatch` with `Len::device` indirect
dispatches (~1.3 us/step), cross to the CPU only at stage boundaries, and hold `concorde_gpu::awake::Awake` across
boundaries that wait on the GPU. (This replaced both the old 86-buffer boot FMA clock pump and the standalone stage
interpreter prototype retired in Wave 49 cleanup.)

## Key measurements (under load 12-24)

| operation | median | p99 | notes |
| --- | ---: | ---: | --- |
| tiny command buffer: commit -> CPU sees store | 95 us | 169-217 us | GPU start 57-78 us, run 2-4 us, flush ~15 us |
| tiny command buffer: commit -> `waitUntilCompleted` | 107-112 us | 222-277 us | `CommandBatch::wait` 113-117 us |
| encode command buffer (raw / `CommandBatch`) | 2.0-2.4 us | | watch adds 3-5 us to `wait` |
| **with `Awake` lease:** commit -> CPU sees store | **29-31 us** | 46-99 us | GPU start 10-16 us |
| **with `Awake` lease:** `waitUntilCompleted` / Metal 4 gated | **54-57 / 31 us** | 91-157 / 59-63 us | tightest tail on Metal 4 |
| dependent dispatches in one command buffer | **1.3 us GPU** | | 1.5 us wall (4,000 dispatches) |
| GPU VM step (1 core / 2-core chain / 8-core graph) | 0.86 / 0.65 / 0.26 us | 0.89 / 0.67 / 0.30 us | device fences required (0/30 wrong vs 30/30 wrong without) |
| running kernel poll of shared word | 36-175 ns | | plain 36, volatile 58, atomic 115, fenced 167 |

## Live runtime primitives (`crates/concorde-gpu/src/awake.rs`, `context.rs`, `len.rs`)

- **`concorde_gpu::awake::Awake`** (`tests/awake.rs`): holds a non-blocking keep-awake lease across stage boundaries
  (`concorde-front` and back-end GPU stages), running bounded 10,000-step leases (`<= 10 ms` worst case, `~4 ms` real,
  2 in flight), respecting `release_lock_when_idle`, and stopping cleanly on drop.
- **Single-buffer indirect chaining (`CommandBatch` + `Len::device`)**: keeps dependent dispatches (scans, compaction,
  resolution import rounds, type collection passes, body path passes, and compacted codegen) inside one command buffer
  with GPU-resident counts and `ops_plan_chain` clamping, eliminating host round trips without a separate interpreter
  layer.

## Safety design (`docs/GPU-SAFETY.md`)

- **Fuel on every loop** set by the host; polling steps are charged 1 us (`POLL_STEP_NS`, 2x branchy class).
- **Bounded leases & command buffers:** every command buffer's worst-case cost is checked against `safety::TARGET_MS`
  (50 ms) before commit. `Awake` runs 10,000-step leases (10 ms worst case, ~4 ms real, 2 in flight) and stops cleanly
  on drop.
- **No co-residency assumptions** and **device fences around every cross-group signal/wait**.
- **Guard & limits:** `WaitWatch` guards every wait (`flight::MAX_LIVE = 16` in-flight cap), first runs start tiny at
  `CONCORDE_GPU_MAX_MS=100`, and `concorde-gpu.tripped` is checked before and after every run.

## Open extensions

1. **Deeper single-buffer chaining** across front-end resolve/collect and `gpu2::co_check` to minimize remaining host
   stage boundaries while staying strictly under `safety::TARGET_MS`.
2. **Metal 4 queues under `Awake`** for tighter p99 completion tails (`31 us` median / `59-63 us` p99).
