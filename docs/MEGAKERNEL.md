# Megakernel: what this machine can do while a kernel runs (phase 0, 2026-12-13, agent mk1)

The user asked whether a megakernel could help: a VM resident on the GPU that does our operations, talking to CPU
workers through unified memory with zero copies, the CPU working beside it. Concorde's GPU stages lose to CPU/GPU round
trips, not to GPU throughput (`SPEED.md`, `TYPES.md`), so the question is what a round trip costs here and what can
replace it. Phase 0 measured that on this machine (Apple M5 Pro, 20 GPU cores, macOS 26.4). The probes are in
`crates/concorde-mk` (its `README.md` lists them); everything below can be rerun from there.

**Every number here was taken under load:** load averages 12-24 from other agents' builds and gate runs, other
processes using the GPU, and our processes often waiting for the GPU lock first. Medians are robust to that; p99s and
maxima are not (a 2-4 ms maximum is another process's work on the GPU).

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
   queue (`base::Awake`: leases of at most 10 ms by construction, two in flight), the GPU starts handed-over work after
   10-18 us instead of 57-103: commit to the CPU seeing the store 29-31 us (was 95), `waitUntilCompleted` 54-57 us (was
   107-117), an event-gated step 32 us (was 100), Metal 4 31 us with the tightest tail (p99 59-63 us). It costs no
   measurable throughput. This is the one finding that pays today, everywhere a stage waits for the GPU.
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

**The GPU checker (`CONCORDE_CHECK_GPU=1`, lockstep).** Today a chunk takes up to 29 rounds (p50 9), each a round trip
of 0.25-0.55 ms (`TYPES.md`): 7-16 ms of a 29-round chunk's critical path is transport; std hello made 266 command
buffers.
- With the keep-awake lease alone: about 70 us less per round trip, 2 ms off a 29-round chunk, about 19 ms off the 177
  ms its workers wait summed. The lockstep path stays slower than the CPU check (83.6 against 31.4 ms), because its
  per-round CPU work (flat AST, uploads, applying records) is what loses, not the transport.
- With (C), resident rounds: about 5 dependent GPU steps a round (drain, decide, apply by prefix sums, normalize,
  drain) at about 1-1.3 us of fixed cost each: 0.15-0.2 ms of transport for a 29-round chunk instead of 7-16 ms, and
  the chunks of a wave run side by side in one lease. What is left is the GPU work: the drains alone took 3-6 ms per
  dispatch over all lanes (long lanes, `TYPES.md`), about 90 of them in a chain. So (C) is necessary for a GPU checker
  but not sufficient: the long lanes have to go (capped and drained on the CPU beside, or shortened) before it can beat
  31 ms.

**The front's clock pump (86 command buffers of 0.1 ms, 20.8 ms of GPU time, 12.9-40.9 ms).** Under (A) it would be
one resident kernel stopped by a CPU flag; that flag is never seen (`concorde-gpu/src/boot/pump.rs` recorded the same).
The keep-awake lease could replace its 86 full-width buffers with about 7 one-thread ones and keeps the start latency
low, but whether it holds the clocks up is not measured: under this load the GPU's clocks did not drop after 300 ms
idle (`mk_clock`: the same burst took 2.21 ms after idling, 2.10 after the lease, 2.36 after the pump). The pump is in
the boot window, off the critical path: expected wall payoff about 0, about 20 ms of GPU time freed.

## The hybrid runtime (prototype, `crates/concorde-mk/src/hybrid.rs`)

What the user's idea can be on this machine: one instruction graph, each instruction on the CPU or the GPU, run by CPU
worker threads and bounded GPU leases at the same time, meeting at lease boundaries only.

- The GPU's instructions are one queue that persists across leases. A lease (`shaders/hybrid.metal`) claims entries
  `lo..hi` in order, where `lo` is the first entry not done and `hi` the first whose CPU inputs were not done when the
  lease was committed (the CPU's words are visible to it because its command buffer started after they were written).
  Its cores wait for GPU inputs through done flags with fuel, run the entry, set its flag.
- CPU workers claim the CPU's entries in order and wait (bounded by a deadline) for their inputs. A GPU entry counts as
  done for them only once the scheduler saw its lease complete: then its results are visible.
- A lease that runs out of fuel just ends; the entries it claimed and did not run go to the next lease (instructions
  are single assignment and deterministic, so running one twice is harmless). No co-residency is needed: claims are in
  order and inputs point backwards.
- Its twin is sequential evaluation; `tests/hybrid.rs` checks every run against it (graphs with 0, 10, 50, 90 and 100%
  CPU instructions, both memory layouts, with and without the keep-awake lease, leases of 3 steps of fuel that end
  before their work does).

Measured (`mk_hybrid`, random graphs of 4,000 instructions, 4 GPU cores of 64 threads, 4 CPU workers, 5 runs each):

| CPU share | leases | wall ms | per lease | with keep-awake: wall ms | per lease |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | 1 | 1.4-2.5 | | 1.5-1.8 | |
| 10% | 114 | 18.4-18.8 | 162-164 us | 9.0-9.3 | 76-79 us |
| 50% | 229 | 34.4-35.5 | 152-154 us | 16.0 | 67-70 us |
| 90% | 140 | 20.3-20.7 | 147-148 us | 8.9-9.3 | 63-65 us |

Every run equal to the twin (80 in the table, and the tests). A crossing between the CPU and the GPU costs about 150
us, 65-80 us with the keep-awake lease, so the hybrid pays only when each lease does far more than that of GPU work
and the CPU's share is fed in large batches: the opposite of these toy graphs, whose instructions are single adds.
The CPU's and the GPU's results sharing cache lines (`Layout::Interleaved`) lost nothing in 40 runs and the tests; the
runtime still keeps them in separate 256-byte regions by default (`Layout::Split`), since the GPU's write-back
granularity is not documented.

## The stage interpreter (`crates/concorde-mk/src/stage.rs`, agent gpuvm, 2026-12-13: the core)

Step 2 below, built as a library; no stage uses it yet (the type stage's port was left out for the hand-back).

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
  `MAX_BATCHES`, today's limit; the tables are expected to stay the same, since a round past convergence changes nothing, but that is unverified) over a block per round: zero the unset word, `ty_step_a`, the list
  interning round, `ty_step_b`, the type interning round, `ty_finish`, `ty_unset_count` (written into the counts
  buffer instead of `status[1]`); then the predicates, the impl index, and the final unset count. Needs blocks (the
  interning rounds have their own scans and `IParams` constants) and the lease prologue (fuel regions per command
  buffer). The rounds after convergence then cost an empty slot each instead of a full round, and an input that needs
  more than 16 rounds no longer waits for the host or repeats the predicates and the index.
- **The borrow checker's GPU pipeline** (agent borrowck: fact building and every pass on the GPU): one program per
  wave of bodies. Fact building as run ops over a GPU count of MIR statements and of facts (each a measure, scan and
  emit block); each fixpoint pass (liveness, the loan dataflow, the subset closure) as a `Loop` whose word is the
  number of facts that changed in the last iteration (a kernel zeroes it, the pass adds to it), `max` from the pass's
  bound on legal input; the error extraction last. The CPU steps between today's two batches become ops or move to
  the end.
- **The GPU type checker's rounds** (agent gpucheck, `GPU-FIRST.md` "Rounds without the CPU"): generation as run ops;
  then `Loop { word: live items, max: 29-ish }` over the round's block: unify, decide (per item kind, over
  `Items::Word` of each kind's compacted count), apply by prefix sums, the goals; the per-body phase advance is a
  kernel in the body. The lockstep path's 266 command buffers on std hello become as many leases as the slots need.
- **GPU lowering** (agent lower, the flat lowering): batches of functions as run ops over `Items::Word` of each
  batch's function count, the batch cut so a run op's `cap` x `steps` fits a lease; functions that ran out of fuel
  counted into a word the host reads after the program, and lowered by the CPU twin then.

## Safety design (what every probe kernel follows, and what a stage interpreter must)

- **Fuel on every loop**, spin-waits included, set by the host. A polling step is charged 1 us (`budget::POLL_STEP_NS`,
  twice the branchy class; measured 36-175 ns): the probes' leases took 2-14% of their budgets.
- **Leases.** A resident kernel runs at most `budget::LEASE_MAX_MS` (25 ms) by construction and ends whether or not the
  CPU ever answers, writing a status word (done, out of fuel, bad instruction). The CPU relaunches it. The keep-awake
  lease is 10,000 steps (10 ms by construction, about 4 ms real), two in flight, stopped by dropping its handle.
- **Worst case checked before every commit** (`budget::check`, at most 50 ms): for the VM, every core's fuel as if the
  cores ran one after another (a core need not be resident while another waits for it); for the residency probe,
  every group's steps in waves of one group per core.
- **No co-residency assumption.** No kernel waits for another group of its dispatch without fuel and an exit; the
  residency probe's grid barrier is fueled. A stage interpreter claims from an ordered queue.
- **Device fences around every cross-group signal and wait** (required: without them results were wrong in every run).
- **The guard watches every wait**, including raw and Metal 4 ones: `concorde_gpu::WaitWatch` and
  `register_command_buffer` (made public for this; flagged for the cleanup agent). Event-gated chains signal past every
  step when dropped, so nothing committed is left waiting. At most 8 command buffers of a chain are in flight
  (`flight::MAX_LIVE` is 16 per process).
- **First runs tiny** at `CONCORDE_GPU_MAX_MS=100`, the tripwire checked before and after every run. No run tripped.

## Steps to build

1. **Keep-awake in concorde-gpu** (the cleanup agent's crate): a handle that runs `base::Awake`'s lease on its own
   queue while held, held by the driver around the phases that wait on the GPU (the front). Measure std hello's front
   and the whole build A/B, and the determinism gate. Check that it does not hold the GPU lock or the clocks of other
   processes in a way the user notices (one thread spinning; power).
2. **A stage interpreter for (C)** (the core is built: "The stage interpreter" above): `concorde-mk`'s VM is the seed, and its hybrid runtime the shape of the boundary
   (a queue that persists across leases, done flags, relaunch on fuel). An instruction becomes "run kernel K over items
   lo..hi of table T" (a whole threadgroup per instruction, so the 1 us fixed cost buys a few thousand items), the
   schedule is a queue the CPU writes before the lease, dependencies are counters with fuel, a lease runs as many
   instructions as its fuel allows and the CPU relaunches it for the rest. Build its CPU twin first (rule 0).
3. **First user: a stage with known dependent rounds**, where the rounds are GPU-only today but cut into command
   buffers by the CPU: the resolver's import rounds and header paths, the type stage's lowering rounds, the parser's
   levels. Measure against today's chains.
4. **The checker** only after its lanes are fixed (above): resident rounds as `TYPES.md` describes, on the interpreter.

## Open questions

- Whether the keep-awake effect holds when another process keeps the GPU busy anyway (our runs had other agents' GPU
  work; the effect was 2-3x all the same), and whether a lease in one process helps another.
- Whether the one-thread lease holds the GPU's clocks up the way the pump does (not measurable under this load).
- Why Metal 4's queue-level waits have the tightest tail with the lease (p99 59-63 us against 80-139 for Metal 3).
- `coherent(device)` was not needed for correctness once the fences were there (0 of 30 runs wrong per case); whether
  that holds on other access patterns is unknown, so the VM keeps both.
- The 0.86 us per VM instruction is mostly fences and L2 round trips (0.6-0.7 us without fences); a leaner encoding
  (one fence per batch of instructions, instructions cached in threadgroup memory) was not tried.
