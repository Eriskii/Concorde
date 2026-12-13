# GPU Stage Interpreter & Keep-Awake Leases

Concorde's GPU stages lose to CPU/GPU round trips, not to GPU throughput (`SPEED.md`, `TYPES.md`). Hardware
measurements on Apple M5 Pro (20 GPU cores, macOS 26.4) established what a round trip costs and how to eliminate it.
The resulting runtime — the bounded GPU stage interpreter (`concorde_gpu::stage`) and keep-awake lease
(`concorde_gpu::awake`) — lives directly in `crates/concorde-gpu` (the standalone `concorde-mk` probe crate was
absorbed into `concorde-gpu` and deleted).

**Every number below was taken under load:** load averages 12-24 with other processes using the GPU. Medians are robust
to that; p99s and maxima reflect contention.

## The verdict

1. **Live CPU/GPU communication through shared memory does not work here, in either direction.** A running kernel
   never saw a CPU write made after its command buffer started, and the CPU never saw a running kernel's writes before
   the command buffer ended (plus about 15 us), in all 9 shader variants on all 4 kinds of buffer (36 combinations,
   `coherent(device)`, device fences and atomic read-modify-writes included), over windows of 1-3 ms (CPU to GPU) and
   8-10 ms (GPU to CPU). ArrowMetal's claim holds on this machine. The only sightings (2 in about 200 ping leases, and
   1-2 of 20,000 values per lease with a second queue committing tiny buffers beside it) look like cache lines evicted
   by other work: unbounded latency, not a mechanism. So design (A) is ruled out.
2. **The floor of a CPU -> GPU -> CPU step is the GPU starting work, not how the CPU hands it over.** A tiny command
   buffer, from commit to the CPU seeing the kernel's last store, takes 95 us (median); an event-gated command buffer
   committed ahead, from the CPU's signal, 100 us; the same on Metal 4, 122 us. In all three the GPU starts the work
   57-103 us after it is handed over and runs it in 2-4 us.
3. **A one-thread "keep-awake" lease cuts every round trip by 2-3x.** With a single resident thread spinning on its own
   queue (`concorde_gpu::awake::Awake`: leases of at most 10 ms by construction, two in flight), the GPU starts
   handed-over work after 10-18 us instead of 57-103: commit to the CPU seeing the store 29-31 us (was 95),
   `waitUntilCompleted` 54-57 us (was 107-117), an event-gated step 32 us (was 100), Metal 4 31 us with the tightest
   tail (p99 59-63 us). It costs no measurable throughput. This pays everywhere a stage waits for the GPU.
4. **On the GPU, a dependent step costs about 1 us.** A tiny VM (one threadgroup per core, instructions from a
   schedule or a shared queue, dependency counters with fuel) runs an instruction in 0.86 us, a step that waits for
   another core in 0.65-0.71 us (the cores overlap), 0.26-0.29 us per instruction on 8 cores of a random graph. The
   same chain as dependent dispatches in one command buffer: 1.3 us a dispatch. Either is about 30x below the best
   round trip with the CPU and 100x below today's.
5. **Residency is neither guaranteed nor fixed.** 240 groups of 256 threads are alive at once with no threadgroup
   memory, 140 with 16 KiB, 60 with 32 KiB; 60 groups of 1,024 threads. It moves with other work (a 1,024-thread run
   saw 51; 16 KiB groups 140-235): a grid barrier with fuel at exactly the measured capacity ran out in 1 run of 5, one
   group past it ran out in every run. A design that needs co-residency can deadlock here.

**Recommendation: (C), a GPU-only interpreter per stage whose schedule is made ahead of time, with the CPU at the
stage's boundaries only, and the keep-awake lease now for the boundaries that remain.** Reasons and payoff below.

## The measurements

| what | median | p99 | notes |
| --- | ---: | ---: | --- |
| tiny command buffer, commit -> CPU sees its last store (spin) | 95 us | 169-217 us | raw; concorde-gpu's `CommandBatch` the same |
| ... commit -> `waitUntilCompleted` returns | 107-112 us | 222-277 us | `CommandBatch::wait` 113-117 |
| ... commit -> completed handler runs | 116-117 us | 200-229 us | the woken thread 3-4 us later |
| ... commit -> spinning on the status sees it done | 115-119 us | 199-267 us | |
| ... commit -> GPU start (`GPUStartTime`) | 57-78 us | 126-184 us | GPU time of the kernel: 2-4 us |
| ... GPU end -> CPU sees the store | about 15 us | 24 us | the end-of-buffer flush |
| make and encode the command buffer (raw / `CommandBatch`, with its start event) | 2.0-2.4 / 2.1-2.4 us | | the flight record and watch add 3-5 us to `CommandBatch::wait` |
| **with the keep-awake lease:** commit -> CPU sees the store | **29-31 us** | 46-99 us | |
| ... `waitUntilCompleted` / completed handler | 54-57 / 50-54 us | 91-157 us | |
| ... commit -> GPU start | 10-16 us | 21-32 us | |
| event-gated, a command buffer per step: signal -> store seen | 101 us | 284-368 us | GPU start 85-87 us after the signal |
| event-gated, one buffer of gated encoders | 100-102 us | 185-964 us | |
| Metal 4 (`MTL4CommandQueue`, queue-level waits) | 122-124 us | 182-420 us | min 25 us, GPU start min 5 us |
| **the same three with the keep-awake lease** | **32 / 33 / 31 us** | 127-139 / 80-88 / 59-63 us | GPU start 17-19 us after the signal |
| a command buffer per dependent step (commit, wait), 200 steps | 141-145 us | | 58 us with the keep-awake lease |
| dependent dispatches in one command buffer | 1.3 us GPU, 1.5 us wall | | 4,000 one-instruction dispatches |
| VM instruction, 1 core, no waits | 0.86 us | 0.89 us | 0.97 us claiming from a queue |
| VM step waiting for another core (2-core chain) | 0.65 us | 0.67 us | 0.66 us from a queue, 0.69 us over 8 cores |
| VM, random graph of 4,000, 8 cores of 256 threads | 0.29 us | 0.30 us | 0.26 us from a queue |
| VM without its device fences | 0.6-0.7 us | | **wrong results in every cross-core run** (30 of 30 per case) |
| VM without `coherent(device)` (fences kept) | same | | 0 of 30 runs wrong per case |
| a running kernel's poll of a shared word | 36-175 ns | | plain 36, volatile 58, atomic 115, RMW 122, fenced 167 |
| CPU writes a running kernel saw (36 variant x buffer combinations) | 0 | | 1 sighting in about 200 leases |
| running kernel's writes the CPU saw before the buffer's end | 0 | | 1 echo in about 200 leases; 1-2 of 20,000 counter values with a second queue ticking |

Groups alive at once (arrival counter; `mk_resident`):

| threads per group | 0 KiB | 16 KiB | 32 KiB |
| ---: | ---: | ---: | ---: |
| 256 | 240 (always) | 140 (140-235) | 60 (60-80) |
| 1,024 | 60 | 60 | 60 (51-60) |

So 3,072 threads per core, and threadgroup memory that is shared with registers and cache (dynamic caching): how many
16 or 32 KiB groups fit depends on what else is resident. A fueled grid barrier (every group waits until all have
arrived, at most 500 steps): below capacity none ran out; at capacity 0 in 4 runs and 108 of 240 in one; one group
past capacity 19-137 ran out in every run; 256-thread groups with 32 KiB at 68 groups, 54 ran out in every run.

### What was tried for live visibility (probes 2 and 3)

`mk_live`: one thread polls a word the CPU rewrites every 2 us and echoes each new value into a word the CPU polls; a
second kernel publishes a rising counter. Leases of 0.5-20 ms of budget (0.07-10 ms real). Shader variants: relaxed
atomics; `coherent(device)` atomics; atomics with `atomic_thread_fence(mem_device, seq_cst, thread_scope_device)`
around every access; both; atomic RMWs (`fetch_or 0` to read, `exchange` to write); the same coherent; `volatile`
plain loads and stores; `coherent(device)` plain; plain (control). Buffers: Metal-allocated shared, shared with
untracked hazards, untracked write-combined (`CPUCacheModeWriteCombined`), CPU pages wrapped with `wrap_pages`. Also:
a second queue committing tiny command buffers back to back during the lease (they ran concurrently: 491 of 497
inside the leases), to see whether their cache maintenance reaches the running kernel. It does not, in either
direction. What MSL accepts on this OS (`mk_msl`): `coherent(device)` in both spellings, `seq_cst` and `relaxed`
device-scope fences; not `acquire`/`release`/`acq_rel` orders, not `thread_scope_system`, not `seq_cst` atomic loads.

The kernel reads the value memory held when its command buffer started (its first poll) and then that value forever;
the CPU sees the kernel's stores 12-24 us after `GPUEndTime`. That fits GPU caches that are not coherent with the CPU
while a command buffer runs and are flushed and invalidated at its boundaries; nothing a shader can say changes it.

## Why (C), and not (A) or (B)

- **(A)**, live co-processing between a resident GPU VM and CPU workers, needs the visibility that is not there.
- **(B)**, event-chained pre-committed command buffers, works (about 3,000 gated steps, none lost, on Metal 3 and 4)
  but buys nothing over committing when the work is ready: 100 us against 95, and 32 against 29-31 with the keep-awake
  lease. The GPU's start, not the CPU's commit, is the cost, and a pre-committed buffer pays it too. It also gives the
  guard a harder job (buffers committed but waiting on the CPU). Its one use is Metal 4's tighter tail with the lease.
- **(C)** keeps every dependent step of a stage on the GPU, where a step costs about 1 us, and crosses to the CPU once
  per stage (or per wave) at 30-55 us with the lease. Within the GPU, cross-threadgroup communication through device
  atomics and fences works and is fast (the VM equals its CPU twin on every run with its fences, and fails without).
  This is Hazy's design (schedule made on the CPU, an interpreter per core, counters in global memory), minus the
  persistent residency it assumes: on this GPU leases must be bounded, and the work must not depend on co-residency.

The VM's two schedules differ there. Per-core streams (Hazy) can deadlock when a core waits for one that is not
resident; fuel ends it (`ST_FUEL`, tested). A queue the cores claim from in order, with dependencies only backwards
(Whippletree's shape), cannot: the lowest unfinished instruction was claimed by a running core and its inputs are
done, so any number of resident cores makes progress. A stage interpreter should use the queue.

What (C) does not change: the GPU work itself. Where a stage lost on the GPU's own time (the checker's drains, long
lanes at 0.5-1.5 us a step, `TYPES.md`), it still loses; (C) only removes the transport around it.

## Estimated payoff

**Everywhere a stage waits for the GPU (now).** Each wait whose result the CPU needs before its next commit pays the
GPU's start latency. The keep-awake lease takes 60-80 us off each (95-117 -> 29-57 us for a tiny buffer, 141 -> 58 us
per commit-and-wait step). A std hello build has a few tens of such waits on its critical path in the front (the
parser's batches, the resolver's and collect's chains, the body paths, the type stage's two buffers): about 1-3 ms of
the front's wall, for one resident thread. Not yet measured in the driver (the stages are about to be reworked).

**The GPU-first type checker (`docs/GPU-FIRST.md`).** With (C), resident rounds: about 5 dependent GPU steps a round
(unify, decide, apply by prefix sums, normalize, goals) at about 1-1.3 us of fixed cost each: 0.15-0.2 ms of transport
for a 29-round chunk instead of 7-16 ms of host round trips, and the chunks of a wave run side by side in one lease.

**Why the old boot FMA clock pump was deleted.** The boot pump submitted 86 full-width FMA command buffers (20.8 ms of
GPU time) hoping to ramp clocks, and polled a CPU stop flag that a running kernel could never see. `concorde_gpu::awake`
replaces it cleanly with one-thread bounded keep-awake leases only when needed.

## The stage interpreter (`crates/concorde-gpu/src/stage.rs`, `shaders/stage.metal`)

Built directly into `concorde-gpu` (`concorde_gpu::stage`), tested against its CPU twin in
`crates/concorde-gpu/tests/stage.rs`:

- **A program** is a list of ops. `Op::Run { kernel, set, items, cap }`: registered kernel `kernel` over items
  `0..n` with buffer set `set` (indices into the run's buffer table, bound at 0..), where `items` is
  `Items::Host(n)` or `Items::Word(w)`, word `w` of the program's counts buffer as an earlier kernel left it on the
  GPU, clamped to `cap`. `Op::Loop { body, word, max }`: the next `body` run ops again while counts word `word` is
  non-zero, at most `max` times in all: the convergence test on the GPU. Loops do not nest (`Program::check`).
- **Kernels are ordinary Metal kernels**, registered as `Kernel { name, count_at, tg, steps, cpu }`: the pipeline's
  name, the buffer index of its `constant uint&` item count, threads per group, the most steps one thread takes (its
  fuel, charged in the branchy class), and its CPU twin `(item, count, &[&[AtomicU32]])`. A kernel written for
  `Len::device` (count bound from a buffer, `if (i >= n) return;`) runs unchanged.
- **A lease** is one command buffer of slots, laid out by the host from the program counter (`Program::layout`):
  straight ops once, a loop's body `Lease::unroll` times behind its loop op, then the loop op again to leave it.
  Slot s is a one-thread gate (`vm_gate`, `shaders/stage.metal`) and, for a run op, its kernel dispatched indirectly
  from `args[4s..]`, its count bound at `args[4s + 3]`. The gate runs the op only if the program counter is at it, so
  the slots past a converged loop cost an empty dispatch. The program counter, the loop's iterations and the counters
  (`RAN`, `CAPPED`, `MAXED`) live in a state buffer that persists across leases; when the slots (the lease's fuel) end
  before the program does, the host lays out the next lease from the program counter, inside a loop body if that is
  where it stopped. Every lease's worst case is the sum of its slots' (a gate one poll step, a run op its kernel's
  `steps` at its `cap`, branchy class), checked against 50 ms before the commit, whatever the counts the GPU computes.
- **Order**: ops run one after another (a serial compute encoder; a dispatch sees every earlier one's writes), so
  there are no dependency counters between ops yet.
- **The CPU twin** (`Program::run_cpu`) runs the same ops through the gate's Rust twin (`Program::gate`) on CPU
  threads, each run op's items in chunks, joined between ops. `tests/stage.rs`: the twin against the expected result
  (one thread and several), the layout (resuming inside a loop, slots as fuel, a lease that cannot fit refused), the
  checker, and the GPU against the twin on every buffer word and the state, in one lease and across many (leases of 4
  and of 1 iteration), with clamped counts and a loop left at its `max`. The GPU tests ran at
  `CONCORDE_GPU_MAX_MS=100` (the very first run, at the default limit, by a test filter that matched them; each
  lease was within about 1 ms by construction); no tripwire.

Not built yet, in the order they are needed:
1. **Blocks**: a run op that is a fixed sequence of dispatches behind one gate (a scan, an interning round), so a
   round is a few slots, not one per dispatch; and kernels whose other parameters are `setBytes` constants (put them
   in a buffer of the set).
2. **A lease prologue**: dispatches the host encodes at the start of every lease (concorde-ty's `ty_fuel_init` of its
   per-command-buffer fuel region, a pool armed per lease).
3. **The CPU's share**: an op's items cut at m, the GPU taking `0..m` while CPU threads run the twin on `m..n`; they
   meet at the lease's end (neither sees the other's writes before), so only ops whose items are independent across
   the cut, up to the next lease boundary.
4. The cost per slot (gate plus indirect dispatch, about 1-1.5 us expected from probe 6) is not measured yet.

**How the next users map onto it** (none of these is ported; their owners' files were not touched):
- **The type stage's lowering rounds** (concorde-ty `pipeline.rs`, `rounds.rs`): one program instead of up to four
  host-checked batches. Ops: the preparation, instances, binders and generics as run ops over `Items::Word` of the W,
  parameter and owner counts (`cw`, `cp`, `co`, today's `Len::device`); then `Loop { word: unset, max: 64 }` (16 x
  `MAX_BATCHES`, today's limit; the tables should stay the same, since a round past convergence changes nothing, but
  that is unverified) over a block per round: zero the unset word, `ty_step_a`, the list interning round,
  `ty_step_b`, the type interning round, `ty_finish`, `ty_unset_count` (written into the counts buffer instead of
  `status[1]`); then the predicates, the impl index, and the final unset count. Needs blocks (the
  interning rounds have their own scans and `IParams` constants) and the lease prologue (fuel regions per command
  buffer). The rounds after convergence then cost an empty slot each instead of a full round, and an input that needs
  more than 16 rounds no longer waits for the host or repeats the predicates and the index.
- **The borrow checker's GPU pipeline** (agent borrowck: fact building and every pass on the GPU): one program per
  wave of bodies. Fact building as run ops over a GPU count of MIR statements and of facts (each a measure, scan and
  emit block); each fixpoint pass (liveness, the loan dataflow, the subset closure) as a `Loop` whose word is the
  number of facts that changed in the last iteration (a kernel zeroes it, the pass adds to it), `max` from the pass's
  bound on legal input; the error extraction last. The CPU steps between today's two batches become ops or move to
  the end.
- **The GPU-first type checker's rounds** (`docs/GPU-FIRST.md`): generation as run ops;
  then `Loop { word: live items, max: 32 }` over the round's block: `punify`, decide (per item kind, over
  `Items::Word` of each kind's compacted count), apply by prefix sums, bulk interning (`gpu2::intern`), method probing
  (`gpu2::probe`), and trait goals.
- **GPU lowering**: batches of functions over build-wide layout & instance tables (`docs/LOWER.md`), each lease cut
  so `cap` x `steps` fits within 50 ms.

## Safety design

- **Fuel on every loop**, set by the host (`concorde_gpu::safety`). A polling step is charged 1 us (`POLL_STEP_NS`,
  twice the branchy class; measured 36-175 ns).
- **Leases.** A lease runs at most 50 ms by construction (checked before every commit) and ends cleanly when its slots
  or fuel finish; the host relaunches the next lease from the saved program counter. `concorde_gpu::awake::Awake` runs
  10,000-step leases (10 ms by construction, ~4 ms real), two in flight, stopped by dropping its handle.
- **No co-residency assumption.** No kernel waits for another group of its dispatch without fuel and an exit.
- **Device fences around every cross-group signal and wait** (required: without them results were wrong in every run).
- **The guard watches every wait** (`concorde_gpu::WaitWatch`), with at most `flight::MAX_LIVE` (16) command buffers in
  flight per process.
- **First runs tiny** at `CONCORDE_GPU_MAX_MS=100`, the tripwire checked before and after every run.

## Next steps

1. **Wire `concorde_gpu::awake::Awake`** around GPU-waiting front phases and measure std hello A/B.
2. **Add multi-dispatch blocks & lease prologues** to `concorde_gpu::stage` (scans, interning rounds, fuel-region init).
3. **Port stages with dependent rounds**: `concorde-ty` lowering rounds, `concorde-resolve` import rounds, `concorde-syntax`
   parser levels, and the GPU-first checker (`docs/GPU-FIRST.md`).

## Open questions

- Whether the keep-awake effect holds when another process keeps the GPU busy anyway (our runs had other agents' GPU
  work; the effect was 2-3x all the same), and whether a lease in one process helps another.
- Whether the one-thread lease holds the GPU's clocks up the way the pump does (not measurable under this load).
- Why Metal 4's queue-level waits have the tightest tail with the lease (p99 59-63 us against 80-139 for Metal 3).
- `coherent(device)` was not needed for correctness once the fences were there (0 of 30 runs wrong per case); whether
  that holds on other access patterns is unknown, so the VM keeps both.
- The 0.86 us per VM instruction is mostly fences and L2 round trips (0.6-0.7 us without fences); a leaner encoding
  (one fence per batch of instructions, instructions cached in threadgroup memory) was not tried.
