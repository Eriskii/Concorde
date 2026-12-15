# GPU Stage Interpreter & Keep-Awake Leases

Concorde's GPU stages lose to CPU/GPU round trips, not to GPU throughput (`SPEED.md`, `TYPES.md`). Hardware
measurements on Apple M5 Pro (20 GPU cores, macOS 26.4) established what a round trip costs and how to eliminate it.
The resulting runtime — the bounded GPU stage interpreter (`concorde_gpu::stage`) and keep-awake lease
(`concorde_gpu::awake`) — lives directly in `crates/concorde-gpu`.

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
4. **Dependent steps on the GPU cost ~1 us.** Both an in-GPU queue VM (0.65-0.86 us/step with required device fences;
   0.26-0.29 us/step across 8 cores) and dependent indirect dispatches inside one command buffer (**1.3 us** GPU) are
   30-100x faster than host round trips.
5. **Co-residency is not guaranteed.** Dynamic caching gives 240 groups of 256 threads at 0 KiB TG memory, 140-235 at
   16 KiB, and 60 at 32 KiB (or 51-60 at 1,024 threads), varying with competing workloads. Designs assuming co-residency
   can deadlock; all cross-group coordination must be fueled or serialized via command-buffer/queue ordering.

**Architecture choice:** keep dependent rounds inside GPU-only bounded `concorde_gpu::stage` leases (~1 us/step), cross
to the CPU only at stage boundaries, and hold `concorde_gpu::awake::Awake` across boundaries that wait on the GPU.
(This also replaced the old 86-buffer boot FMA clock pump, which burned 20.8 ms polling a CPU flag kernels could never
see.)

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

## The stage interpreter (`crates/concorde-gpu/src/stage.rs`, `shaders/stage.metal`)

Tested against its bit-identical CPU twin in `crates/concorde-gpu/tests/stage.rs`:

- **Program ops:**
  - `Op::Run { kernel, set, items, cap }`: runs registered `kernel` over `0..n` with buffer set `set`, where `items` is
    `Items::Host(n)` or GPU-resident `Items::Word(w)` clamped to `cap`.
  - `Op::RunSplit`: splits independent items at a 256-byte cache-line boundary (`0..m` on GPU, `m..n` on CPU twin
    concurrently), joining at lease end.
  - `Op::Loop { body, word, max }`: repeats the next `body` ops while GPU count `word != 0` (at most `max` iterations;
    no nested loops).
- **Kernels:** ordinary `Len::device` Metal kernels registered as `Kernel { name, count_at, tg, steps, cpu }` with
  per-thread fuel `steps` (charged in the branchy class) and a Rust CPU twin `(item, count, &[&[AtomicU32]])`.
- **Bounded leases:** `Program::layout` unrolls straight ops and `Lease::unroll` loop iterations into slots inside one
  command buffer. Each slot runs a 1-thread `vm_gate` (`shaders/stage.metal`) and, if active, dispatches the kernel
  indirectly; converged slots execute an empty dispatch. Persistent GPU state (`pc`, iteration counters, `RAN`/`CAPPED`/
  `MAXED`) lets the host resume across leases until the program completes.
- **CPU twin (`Program::run_cpu`):** executes the exact same ops and `Program::gate` logic across CPU threads, verified
  word-for-word identical to Metal execution across single-lease, multi-lease, clamped, and `max`-bound runs.

## Safety design (`docs/GPU-SAFETY.md`)

- **Fuel on every loop** set by the host; polling steps are charged 1 us (`POLL_STEP_NS`, 2x branchy class).
- **Bounded leases:** every lease's worst-case cost (`sum(slot cap * steps)` in branchy class) is checked against
  `safety::TARGET_MS` (50 ms) before commit. `Awake` runs 10,000-step leases (10 ms worst case, ~4 ms real, 2 in flight)
  and stops cleanly on drop.
- **No co-residency assumptions** and **device fences around every cross-group signal/wait**.
- **Guard & limits:** `WaitWatch` guards every wait (`flight::MAX_LIVE = 16` in-flight cap), first runs start tiny at
  `CONCORDE_GPU_MAX_MS=100`, and `concorde-gpu.tripped` is checked before and after every run.

## Open extensions

1. **Multi-dispatch blocks & lease prologues** in `concorde_gpu::stage` (scans, interning rounds, per-lease fuel-region
   init) so `concorde-ty` lowering rounds, `concorde-resolve` import rounds, `concorde-syntax` parser levels, and
   `gpu2::co_check` run as single-program stage leases.
2. **Measured slot overhead & Metal 4 tail:** benchmark gate+indirect slot cost end-to-end and evaluate Metal 4 queues
   under `Awake` for tighter p99 tails.
