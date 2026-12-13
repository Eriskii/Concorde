# Speed: the critical path of one build, and the road to under 51 ms

The metric (`ARCHITECTURE.md`): wall time of a fresh `concorde build main.rs` process, from start to a runnable signed
executable, with the whole std graph compiled from source on every run. The number to beat is rustc's std hello with its
precompiled std: 51 ms (`SIZING.md`). Everything here is std hello (`concorde scoreboard`) on the M5 Pro: 6 "Super"
cores, 12 "Performance" cores in two clusters, 48 GB, macOS shader cache warm. The machine is shared with three other
agents, so every number says what the load was.

## How to measure

- `CONCORDE_TRACE=<file> concorde scoreboard` writes the whole-process timeline (`concorde_cpu::trace`): spans of work
  per thread with the thread's user and system time inside each, every GPU command buffer (named after the span that
  committed it, with its time queued between commit and GPU start), and every 500 us the process's CPU time, system
  time and page reclaims. One clock, starting at `exec` (from the kernel's process start time). Off, a span costs one
  relaxed load.
- `python3 crates/concorde-driver/tools/timeline.py <file>` turns it into the tables below: stages on the driver thread
  with cores used, system time, page faults and GPU busy time inside each; a 5 ms binned timeline; span groups (count,
  summed wall, longest, user and system ms); GPU buffers per committing span.
- Spans exist for every driver stage, the front's stages and body step, the boot thread (device, library compiles,
  pipelines), pool jobs, check workers and chunks, the import, lowering shards (setup, drain, keys), phase A, the
  merge, codegen. `CONCORDE_POOL_SPIN_US` sets how long idle pool workers spin before they park (default 0, park at
  once; before 2026-12-10 night 20 ms of yielding; spinning counts as CPU).
- `CONCORDE_MEM=1` with `CONCORDE_TRACE` adds memory accounting (`concorde_cpu::mem`): allocation calls, bytes and
  bytes moved by `realloc` per span, every allocation, growth, free, mapping and Metal buffer of at least
  `CONCORDE_MEM_BIG` bytes (1 MiB) with its span and return addresses, resident memory by VM tag at the end (with
  `CONCORDE_MEM=vm` also every 16 ms, for the per-stage resident columns), footprint
  and live heap; idle pool workers and barrier waits are traced as such. `python3 crates/concorde-driver/tools/memory.py
  <file>` prints faults, system time (inside spans, idle workers, the rest), resident memory by kind and allocations per
  stage, and the large allocations by code site ("Memory" below). It slows the build by 10-20%. One such run tripped
  the GPU watchdog (2026-12-10, cause not known: the sampler's region walk took VM locks every 4 ms; the walk is now
  opt-in, `CONCORDE_MEM=vm`, and every 16 ms); use it sparingly.
- Wall from outside (`python3`, `time.perf_counter` around the process) is 26-34 ms more than the scoreboard's total
  at load 15-19: 3.6-4.3 ms before `main`, 1.6-2.1 ms of printing after the stages, and 21-26 ms of process teardown
  (2.2 GB resident). `CONCORDE_EXIT_STAMP=1` splits it exactly ("Exit" below).
- The type check alone: `CONCORDE_ENV_TABLE=first CONCORDE_CHECK_REPEAT=N[,threads..] concorde build hello.rs`
  checks copies of the prepared bodies N times per thread count before the real check and prints each run's wall and
  process CPU time and a hash of all its results (every field of every typed body, the verdicts, the interner), then
  the minimum and median. The front and its GPU lock are outside the timed runs; runs of one process vary less than
  whole builds. Without `CONCORDE_ENV_TABLE=first` (the default path, the check started before the param env table
  is built) the repeats hand the table over at a different moment each run (before the start, then after 1, 4, 9, ..
  ms) and must all print one hash ("[repeat beside] 1 distinct hashes").
- Lowering alone: `CONCORDE_LOWER_REPEAT=N[,shards..] concorde build hello.rs` lowers everything N times (per shard
  count given) from copies of its inputs before the real lowering and prints each run's wall, the shards' part, process
  CPU time and a hash of the merged module (one hash for every shard count above 1: one shard lowers on the driver's
  thread, another layout). `CONCORDE_LOWER_PROF=1` prints lowering's work by kind, summed over the shards (exclusive and
  inclusive time, calls; about 40 ns per span, so the small kinds are inflated: confirm with the repeat runs).
- Codegen alone: `CONCORDE_CODEGEN_REPEAT=N concorde build hello.rs` runs the CPU back end N times on the final module
  before the real run and prints each run's wall, a hash of the file it wrote, and the minimum and median.
- The windows after the front (tables, preparation, check, the gap to lowering's shards, lowering's tail, codegen), with
  the cores busy in each: `python3 crates/concorde-driver/tools/critpath.py TRACE...` (medians over several traces).
- The profile-guided compiler: `crates/concorde-driver/tools/pgo.sh` (about 3 minutes) builds `target/pgo/concorde`
  (round four: 4-10% less CPU in the check and lowering, the same executables).
- Determinism ("Determinism" below): `python3 crates/concorde-driver/tools/determinism.py [--set m4 [--only ..]]
  [prog.rs ..]` builds each program N times, some at a time, on several thread counts and QoS clamps, and compares the
  executables and every stage's hash (`CONCORDE_BODY_HASH=1`: the front's digest, the bodies' preparation, the check,
  the signature consts, lowering); `CONCORDE_CHAOS=<us>` puts random pauses where check workers and lowering shards
  take work (and makes shards take each other's claims), for the repeat aids above; `front_timing --bodies --defer
  --repeat N` runs the front N times in one process and counts distinct digests.

## Determinism (2026-12-13, agent "race")

Two builds of one input by one compiler must be byte-identical, at any thread count and under any load. What was
measured, and what broke it:

- **Stress and repeats, current main (f4b5db8 + fixes).** `tools/determinism.py` over the M4 set (158 programs, 4
  builds each on 1, 4, 16 and the default threads, crash reports on): every executable identical, every stage hash
  identical but one program's (below); M6, M8, M10, M11, M12 (3-4 builds each): identical but m12 p13's hosts (below);
  f12 and hello 60-160 builds each on all thread counts and QoS clamps, identical;
  the front 250 times in one process (`front_timing --repeat`), one digest; the check 84 times in one process (table
  first, and the table handed over at 0-63 ms), one hash; lowering at 1, 2, 3, 5, 7 and 16 shards, also under
  `CONCORDE_CHAOS` (a shard takes another's claim one time in four, pauses of up to 300 us), one hash per count above 1.
  No solver root overflows its step budget or depth in a std build (deepest goal stack 115 of 256), so no answer depends
  on what a solver's cache held.
- **The signature consts' closures (fixed).** The signature consts are checked on the check's import thread after the
  middle chunk's import, into the interner the chunks go into, while the workers still check: their closures took
  stand-in defs from the process-wide counter (how far the workers were) in the very range the import renumbers the
  chunks' closures to. m4 f34 (`Bar = (|x: i32| {}, 42).1`) had a different interner in every build, and such a
  closure could share its def with a std closure. They are now numbered from the import's next def (`Chk::closure_next`).
- **Builds dying before `main` (fixed).** About one build in 300 under load died with SIGSEGV or SIGBUS and nothing on
  stderr (even with `CONCORDE_CRASH_TRACE`); `run_m1.py` retried them as the machine's launch failures. macOS's crash
  reports (`~/Library/Logs/DiagnosticReports/concorde-*.ips`) show the cause: the boot constructor's threads ran
  `dlopen` of the GPU driver bundle and Open Directory's first use while dyld still ran image initializers on the main
  thread (a pointer-authentication trap in `runInitializersBottomUp`; a fault in dyld's allocator on a helper thread).
  The threads now wait for `main` (`concorde-gpu/src/boot/threads.rs`). Launches that end at `main`: 6 crashes in 54,000
  before, 0 in 50,000 after. The tests/ui sweep's compiler crash "on a worker thread" (sweep2, 2026-12-12 21:17, report
  `concorde-2026-12-12-211734.ips`, parent `concorde-testkit`) is this race: the main thread in dyld's initializers, the
  four helpers and the device thread at work, the confstr helper faulting in dyld's allocator.
- **A two-world macro host's scratch path (fixed).** m12 p13 (a host whose crates use proc macros of their own) built
  its hosts from a root in `$TMPDIR/concorde-pm-<pid>-<n>` and their panic locations named it: the hosts' modules
  differed in every build (the program's did not). The host's build now remaps that directory to `concorde_pm_host/`.
- **A thread-local count a caught panic left raised (fixed).** `fold_uneval_args` limits nested folds with a count per
  thread; a panic the checker caught left it raised on that worker.
- **Not reproduced.** tail1's f12 that built differently (its saved executable: `IndexRange::try_fold` with
  `NeverShortCircuit<()>` a trap stub, the `<NeverShortCircuit<T> as Try>::Residual` of three instances left a
  projection), and corpus2's f24 that trapped at run time (also a `brk` stub, per its crash report): 160 builds of f12
  with tail1's compiler (d37724c) and 300 runs of both f24 programs, all identical. Both are lowering failures of std
  instances (an instance lowered to a stub); what made them is not found. In the f12 executable the impl path of
  `<NeverShortCircuit<i8> as FromResidual>::from_residual` carries a trait argument that is not equal to the parameter's
  default (`FromResidual<_>` where the good build trims it), which points at the impl's trait ref or the default as the
  front (collect) and the facts give them, not at lowering, whose repeats under chaos never differed.

## Headline numbers

Interleaved A/B runs of `concorde scoreboard` (std hello), main (730843d) against this branch (1352182), medians of 7
(each binary's first run is an outlier: main's took 16 s compiling its shaders cold), load average 9-11 from other
agents:

| | main | this branch |
| --- | ---: | ---: |
| scoreboard total | 444.7 ms | 367.7 ms |
| external wall (process start to exit) | 469.6 | 396.7 |
| front | 187.7 | 186.6 |
| tables | 16.1 | 13.3 |
| bodies prep (flatten + records; param envs beside) | 38.2 | 39.0 |
| type check | 100.8 | 52.1 |
| lower | 70.4 | 46.6 |
| codegen + link + sign | 19.9 | 8.2 |

On a quieter machine (load 3-4) main measured 381 ms (3 interleaved runs, 8 threads) and the thread change alone
348-352 ms. Bodies prep did not move: with flattening gone from it, it is bound by the param-env table (about 38 ms:
16 interner copies, then a serial import of 483k clauses at one core for about 15 ms, `gpu/env.rs`).

## The timeline (main, 8 threads, load 3.7, one traced run: 397 ms exec to exit)

Cores: process CPU time over wall (user + system, idle pool spinning included). Sys: system time alone, in cores.
Faults: page reclaims (16 KB pages). GPU: GPU busy time inside the stage, excluding the clock pump. The sys and faults
columns come from a trace of eb570d3 (the same code on 16 threads, load about 5; the sampler recorded system time and
faults only from then on); the check and lower rows of those two columns are therefore 16-thread values.

| stage (driver thread) | start | end | wall | cores | sys | faults | GPU ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| exec .. main | 0.0 | 3.6 | 3.6 | 1.2 | 0.5 | 673 | 0 |
| front: load | 4.0 | 27.7 | 23.7 | 12.4 | 5.0-5.6 | 18.2k | 0 |
| front: adapt (an 80 MB copy) | 28.0 | 32.5 | 4.4 | 15.6 | 12.2 | 10.9k | 0 |
| front: expander start, early body batch | 32.9 | 38.0 | 5.1 | 15.6 | 9.6 | 7.3k | 0 |
| front: item expansion round 0 | 38.0 | 59.8 | 21.8 | 16.5 | 9.6 | 17.6k | 15.2 |
| front: item expansion rounds 1.. | 59.8 | 64.7 | 4.9 | 14.9 | 11.2 | 1.0k | 0 |
| front: bodies (parse + expand every body) | 64.8 | 122.5 | 57.7 | 15.9 | 8.8 | 23.3k | 4.5 |
| front: splice (one thread) | 122.6 | 133.4 | 10.9 | 16.6 | 8.9 | 12.1k | 0 |
| front: resolve | 133.6 | 137.3 | 3.7 | 16.3 | 8.9 | 10 | 2.0 |
| front: body paths | 137.3 | 155.6 | 18.2 | 3.2 | 1.8 | 605 | 14.6 |
| front: collect | 155.6 | 167.9 | 12.3 | 0.3 | 0.3 | 97 | 8.8 |
| tables (solver world, facts, BodySrc) | 168.9 | 183.5 | 14.7 | 2.6 | 0.5 | 6.7k | 0 |
| bodies prep (flatten, records; param envs beside) | 183.8 | 218.8 | 35.0 | 11.1 | 1.9 | 28.3k | 0 |
| type check (8 workers) | 219.2 | 307.6 | 88.4 | 6.7 | 0.6 | 18.6k | 0 |
| (session fill, show) | 307.6 | 312.0 | 4.4 | 1 | | | |
| signature consts | 312.0 | 313.7 | 1.7 | 0.6 | 0.2 | 157 | 0.2 |
| lower (8 shards; phase A beside) | 313.8 | 375.9 | 62.1 | 5.4 | 0.9 | 10.7k | 0 |
| codegen + link + sign | 378.3 | 395.0 | 16.7 | 8.1 | 5.2 | 3.5k | 0 |

The boot window: `boot: device + queue` 3.2-9.5 ms, every library compiled and every pipeline made by 13.6 ms (on
boot threads, beside the loader); the pump keeps the GPU busy from 12.9 to 40.9 ms (86 command buffers, 20.8 ms).

Binned (16 threads, branch at eb570d3, 355 ms): 5 ms bins, cores busy / span-busy threads / GPU:

```
  10 ##############....  13.7  load (12 loader threads; pump 43%)
  40 #################.  17.3  item expansion round 0 (11 threads busy, the rest spinning; GPU 49-100%: early body batch)
  70 ##################  17.6  bodies: plan + stage (8 busy)
  80 #################.  16.5  bodies: parse (4 busy; GPU 88%: late pieces)
  90 #################.  17.1  bodies: link (1-2 busy)
 100 #################.  17.2  bodies: expand macro calls (6-7 busy)
 120 ##################  17.6  splice (1 busy, 16 spinning)
 140 ..................   0.0  body paths (CPU idle, GPU 100%)
 160 ..................   0.0  collect (CPU idle, GPU 100%)
 170 #.................   1.4  tables (1 thread)
 190 #################.  17.2  bodies prep (flatten + param envs)
 210 #.................   1.0  bodies prep: the param envs' serial import (15 ms at 1 core)
 230 ################..  15.5  type check (16 workers)
 270 ###...............   2.9  check: serial import of the chunk deltas
 280 #.................   1.1  session fill
 290 #################.  16.5  lower: shards + phase A
 320 #.................   1.0  lower: the last shard (2x the mean) and phase A
 340 #######...........   6.6  codegen: libSystem lookups
```

## What the timeline says

**1. Everything is one serial chain of whole-graph stages.** front -> tables -> bodies prep -> check -> lower ->
codegen, each over all 54k bodies, each waiting for the previous one to finish. Inside them the work is parallel, but
every stage ends in a serial tail: the splice (11 ms, one thread), tables (15 ms, 1-2 cores), the param envs' import
(about 15 ms at one core), the check's delta import and rewrite (14 ms), the session fill (4 ms), the last lowering shard
(about 20 ms of one or two cores), libSystem lookups (11 ms). Those tails alone are about 90 ms of the 355.

**2. Work that is serialized and need not be:**

- CPU idle while the GPU runs: body paths and collect, 30 ms with the CPU at 0-3 cores. Nothing CPU-side ran there.
  *Branch:* flattening every body (about 170 ms of CPU) now runs in that window (`concorde_front::run_with`,
  `prep::preflat`).
- GPU idle while the CPU runs: the GPU did 48 ms of real work in 355 (early body batch 17, late body pieces 5, resolve
  2, body paths 15, collect 8) plus 21 ms of clock pump. Everything after collect is CPU only.
- Half the machine idle in the long stages: the type check and lowering ran on 8 threads (`CONCORDE_THREADS` default)
  on 18 cores. *Branch:* threads from the machine (16), 16 lowering shards.
- The check's import ran after the last worker. *Branch:* imported chunk by chunk beside the workers.
- Lowering's imbalance: one shard took 2-2.2x the mean (contiguous root ranges; std's range is expensive). *Branch:*
  blocks of 256 roots dealt by weight: 1.3-1.5x.
- 2,309 imports were looked up in libSystem (8-13 ms, 1,610 functions lowered only to be stubbed) because LLVM
  intrinsics were lowered as C calls. *Branch:* stubbed in lowering (codegen 16.7 -> 8.6 ms).
- Phase A (what `main` reaches, about 28 ms serial on the driver thread) duplicates work the shards do anyway (3.9k
  functions lowered twice) and is now as long as the largest shard.

**3. CPU use.** 3.6-4.0 s of CPU per build (user 2.2-2.5 s, system 1.0-1.5 s), 9-11 cores on average over the build. The
front shows 13-17 busy cores, but only 1-11 threads are in spans: the rest is idle pool workers spinning and yielding
(three pools of 8-18 threads, 20 ms spin each). Setting the spin to 0 cut system time 1.3 -> 1.0 s and did not change
wall time measurably (load 4-6).

**4. The kernel is the front's biggest consumer.** System time is 1.0-1.5 s per build, 160k page reclaims (2.6 GB of
16 KB pages zero-filled), and in the front's parallel phases it is more than half of all CPU: item expansion 9.6 of 16.5
cores, bodies 8.8 of 15.9, adapt 12.2 of 15.6 (adapt's driver thread: 0.7 ms user, 4.5 ms system for 5.5 ms wall: the
copy is all page faults). Every stage copies its input into fresh memory (loader columns -> expander input -> splice
columns -> Metal buffers -> corpus; flat bodies; per-worker interner copies; per-shard module copies), and the upper
bounds (splice columns sized for 4x the loaded nodes, 3.6x faulted in) make it worse. 2.6 GB at about 8 us per fault
under contention is about 1 s of CPU, and it slows the threads that fault (the critical ones). It is also the 24 ms
teardown at exit.

**5. Startup.** 3.5 ms from `exec` to `main` (dyld, Metal frameworks, the boot constructor starts at 3.2 ms). The device
and queue exist at 9.5 ms, all pipelines at 13.6 ms, well before the first GPU use (40 ms). The boot window is not on
the critical path; the loader is (23 ms, 12 threads, 5 of them in the kernel).

**6. Work against wall, per stage** (16 threads, CPU-ms from the thread spans; "ideal" is work / 16):

| stage | wall | CPU work | ideal on 16 | what bounds the wall |
| --- | ---: | ---: | ---: | --- |
| front | 160 | about 1,000 user + 1,100 system | 60-130 | dependent rounds, serial splice, GPU stages with the CPU idle |
| tables | 14 | about 30 | 2 | `SWorld::build` 4.4 + a serial tail 7 + `BodySrc` 5 |
| bodies prep | 35-43 | about 350 (flatten 170, param envs) | 22 | the param envs: 8,293 envs, then a serial import |
| type check | 55 | 640 | 40 | balanced workers (40.0-40.9 ms each), then 14 ms of serial import |
| lower | 47 | 370 (shards 300, phase A 30, setup 40) | 23 | the largest shard (38 vs mean 19) and phase A (30) |
| codegen | 17 | 160 (half of it system: dlsym) | 10 | libSystem lookups, then the back end (5-6 ms) |

## What this branch changed (measured)

| step | measured | how |
| --- | --- | --- |
| timeline tracing | - | `concorde_cpu::trace`, hooks in concorde-gpu (completion handler per command buffer, boot spans) |
| threads from the machine, 16 lowering shards | quiet: 381 -> 348-352 ms total (check 87 -> 57, lower 58 -> 47) | `main.rs` `default_threads` (cores - 2, at most 16); `LOWER_SHARDS` 16; output independent of the thread count |
| LLVM intrinsics stubbed in lowering | codegen + link + sign 16.7 -> 8.6 ms; 2,456 -> 147 imports | `call.rs` `llvm_intrinsic` (prog's file, one match arm) |
| bodies flattened beside the front | prep's flatten step 22 -> 11-13 ms under load (it now only takes and moves) | `run_with` + `side.rs` in the front; `prep/preflat.rs`; `CONCORDE_EARLY_FLATTEN=0` / `=check` |
| check import beside the workers | the tail after the last worker: 13.7 -> about 6 ms (2.3 import + 4 moving bodies in) | `concorde-check/src/typed_run.rs` |
| lowering blocks dealt by weight | largest shard 2.0-2.2x -> 1.4-1.5x the mean; lower 54 -> 46 ms (load 15) | `shards.rs` `partition` |
| param envs: the serial import cut to the clauses with a new top-level item, the rest rewritten on the workers | import 15 -> 4.8-5.6 ms at one core, rewrite 0.7 ms on 16 threads; bodies prep 35.9 -> 32.1 ms (7 interleaved runs, load 6-8) | `gpu/env.rs` (`fresh_clauses`), `gpu/import.rs` (`imported_*`) |
| tables: the anonymous-array-length scan on threads | serial tail 6.5-7.4 -> 4.2-4.4 ms; tables 11.6 -> 9.5 ms (same runs) | `prep/synth.rs` `anon_array_lens` |
| param envs: one worker also goes through the import | `CONCORDE_THREADS=1` gave other bytes than every other thread count (one more type, other ids); now the same | `gpu/env.rs` |
| lowering in rounds, every function once; phase A replaced by a replay of reference logs | functions lowered more than once 10,103 -> 585; phase A (about 30 ms of one core) gone; lower about equal under the load available (see below) | `shards.rs`, `refs.rs`, `merge.rs`, `canon.rs` (`decanon`) |
| the type check started beside the param env table (fifth round) | bodies prep 58.9 -> 41.0 ms, type check 87.3 -> 108.0 (it now starts earlier); their sum unchanged at load 55-60, where no core is idle to overlap into (7 interleaved runs); interner, envs and typed results byte-identical for `CONCORDE_ENV_TABLE` unset, `=first` and any thread count | `typed_run.rs` (`run_typed_beside`), `gpu/env.rs` (`build_beside`), `merge.rs` (`Delta::base`), concorde-ty `Solver::with_envs` |
| `TypeId` as a structural hash, not an interner id (fifth round) | std hello's bytes no longer depend on interner id order (`CONCORDE_ENV_TABLE=0` gives the same executable); shards could give two types one `TypeId` | `canon.rs` `type_hash`, one arm of `intrinsics.rs` |
| interner lists keyed by hash, no allocation per list (fifth round) | a copy of the interner: lowering shard setup 16.3 -> 2.5 ms of CPU summed over 16 shards, the check workers' solvers on the env table's interner 23.9 -> 2.8 (load 70-100) | concorde-ty `tcx.rs` (`lmap`, `lmore`) |
| lowering rounds as tasks; merged module's pages faulted during the rounds; ADT table shared; names on demand; blocks of 64 (fifth round) | shard setup 2.8 -> 0.4 ms each; merge op copy 1,811 -> 56 page faults; shard keys 12.5 -> 3.3 ms CPU summed; round 0's busiest shard 1.28 -> 1.14x the mean CPU; lower 105.1 -> 96.6 ms median (min 95.9 -> 78.5) at load about 60 | `shards.rs`, `merge.rs`, `worklist.rs` (`What`), concorde-layout `HeaderCx::with_table` |
| the check's results moved in and the session filled on threads (fifth round) | the driver's serial part: move 3.8 -> 0.6 ms CPU, fill about 4 -> 2 (the map inserts) | `typed_run.rs` `move_bodies_in`, `Session::fill_on` |

All of them give byte-identical executables run to run and for any thread count; the thread, flatten and import
changes give the same bytes as before them, the shard count, the dealing and the block size change the layout (same
functions, ops, stubs and reachable stubs); the `TypeId` change changes the 3 `TypeId::of` instances of std hello. M1 30/30 and M2 18/18 after each. The env import and the tables scan leave the interner,
the envs and the typed results byte-identical (`CONCORDE_BODY_HASH=1` now also prints hashes of those, from the
driver).

### Lowering in rounds (measured, 2026-12-10 evening, load 5-19 with swap full most of the time)

Std hello, 16 shards: round 0 lowers the 39.7k roots (and the starting worklist), then rounds deal 4,840, 3,253, 2,341,
1,651 and 1,258 new instances, then the free round (883 asks lowered where asked, with what they need: 3,784
functions). The reached set and the static list equal phase A's (3,084 functions, the same 31 of 78 statics in the
same order; `CONCORDE_LOWER_REACH=<file>` writes both, to compare with `CONCORDE_LOWER_SHARDS=1`). One traced run at a
calmer moment (16 threads, `CONCORDE_LOWER_TRACE=1`, lower 54.5 ms; the trace's per-function timing adds about 10%):

| part | wall ms |
| --- | ---: |
| start, partition, jobs | 1.2 |
| shard setup (`start_cx`: interner and ADT table copies; the module copy is 0.2) | 3.0 |
| round 0: roots (largest shard 15.4, mean 12.3) | 18.7 |
| rounds 1-5 (largest shard 3.3, 1.8, 1.4, 1.0, 0.8; deal 0.5-1.2 each on the driver) | 12 |
| free round (largest 5.2, mean 2.2) | 5.3 |
| shard keys and names (`Shard::finish`, parallel) | 1.5 |
| merge plan / write (16 shards, 1.8M ops copied on 16 threads) | 1.7 / 3.4 |
| replay (what `main` reaches) | 0.3 |

Interleaved A/B against the commit before, lower stage medians (5 runs each): 50.7 vs 61.9 ms at load 3-4 for an
early version (requester preference, canonical keys in the merge, no ledger, no free round); 49.9 vs 54.5 ms (min 47.8
vs 48.8) at load 18 with swap full (totals 1-1.5 s) for the committed version; single untraced runs of the ledger
version before the free round: 46.8-47.4 ms at load 6. Summed shard work is 330-390 ms, about what the 16 shards plus phase A did before (300 + 30 + 40 setup) with
10k fewer functions: instances dealt to a shard that did not lower the caller find its caches cold (`SLACK` 25 ->
10000, always an asker: rounds 1+ 93 -> 42 ms summed, worse balance). What would make it faster: round 0's balance
(blocks of 256 by node count; smaller blocks or better weights), the free round's balance, the merge write (in place
instead of a copy), the shard contexts' interner copies (2.4 ms each), and tuning `SLACK` / `FREE_BELOW` /
`CONCORDE_LOWER_BLOCK` on a quiet machine (the runs above were too noisy to choose).

### Lowering rounds, fifth round (2026-12-10 night, load 55-120: the user's jobs and a soak test)

No quiet machine was available, so the choices below were made on CPU time per shard and round from traces (user +
system inside each span, which load inflates but does not reorder) and checked with interleaved wall runs.

- **Shard setup**: was 2.5-3 ms per shard (16 at once), almost all copying the interner (its list map held a heap
  `Vec` per list: about 50k allocations a copy) and the ADT table (a deep copy of every ADT's fields, paths and
  discriminants). The list map is now keyed by hash (`tcx.rs`), the table is shared (`Arc`): 0.4 ms per shard.
- **Merge op copy**: was 2.7-3.4 ms, nearly all system time: 1,811 first-touch page faults on the merged module's
  fresh buffer from 16 threads at once. A thread faults those pages in during the rounds, as far as the shards' op
  counts (reported with their asks) say the merge will write (`Fault`): 56 faults left, 0.3-0.5 ms of copying.
- **Merge plan**: done shard by shard as each finishes its keys, while later shards still run (was 1.7 ms after the
  last one).
- **Names**: every lowered function was named (path built and copied) by its shard and by the driver, 60k strings for
  a build that names a handful (diagnostics only). Now a `What` (kind, def, closure owner) per function, named on
  demand: keys 12.5 -> 3.3 ms CPU summed.
- **Tasks instead of pinned shards**: each round is one task per shard, taken by any free thread, largest expected
  first (`by_load`); a shard's state moves with its task (`Parked`). With 16 shards on 16 threads this changes little;
  it allows more shards than threads. Measured (CPU critical path = per round, the shards' CPU dealt largest first to
  16 threads; medians of 3-5 traced runs): 16 shards 45.5-45.6 ms, 24 shards 41.4-43.2, 32 shards 39.6-41.3, 48 and
  64 no better; but summed CPU grows: 16 shards 490-502 ms, 32 shards 511-535, 48 587, 64 606. Blocks of 64 roots
  (instead of 256) with 16 shards: 42.1-44.1 ms at the same summed CPU (round 0's busiest shard 1.14x the mean instead
  of 1.28x): the default now. 16 shards stay (24 or 32 may win on a quiet machine: `CONCORDE_LOWER_SHARDS`).
- **`FREE_BELOW`**: 200 / 400 / 600 / 1,000 (default) / 2,500: 41.0 / 43.6 / 45.3 / 43.5 / 50.8 ms critical path with
  17 / 12 / 11 / 9 / 5 rounds; each round adds a barrier and a deal (0.3-0.8 ms quiet), so 1,000 stays. The free round
  is the worst balanced (busiest shard 2.9-3.5x the mean: one shard's asks pull in a long chain of instances, 1,070
  functions against 200-600 elsewhere).
- Std hello now takes 9 rounds (5,140 3,497 2,547 1,867 1,508 1,181 990 instances, then the free round with 959 asks)
  since prog's last merge.

Interleaved A/B runs against main (5c5a5ba), whole fifth round, medians (bodies prep / type check / lower, ms):

| load | runs | main | this branch |
| --- | ---: | --- | --- |
| about 60 | 7 | 58.9 / 87.3 / 105.1 | 41.0 / 108.0 / 96.6 |
| 30-65 | 9 | 56.6 / 82.2 / 96.0 | 33.2 / 96.3 / 90.5 |
| 13-18 | 9 | 47.2 / 71.0 / 79.0 (total 489.5) | 24.4 / 83.9 / 73.5 (total 465.5) |
| 18-24 | 11 | 54.2 / 82.6 / 87.1 | 31.6 / 88.4 / 81.2 |

Prep + check gains 9-17 ms when some core is idle (none at load 60); lower 6-9%. One traced run at a calmer moment
(load 15; front 179 ms, total 351.5): bodies prep 20.2, check 63.5, lower 52.2 = start and partition 0.6, setup
(beside round 0), round 0 19.7 (busiest shard 19.6 against a 16.6 mean), rounds 1-7 19.1 with their deals, the free
round 5.5 (5.5 against 2.1), keys 0.3, merge plan 3.1, merge write 1.8, replay and the rest 2.

Where lower stands (CPU, from the traces): round 0 is about 260-290 ms of shard CPU at load (16-18 ms a shard), the
rounds 1-7 about 230 ms summed with 1-4.5 ms per shard each, the free round 2.5-3 ms mean against 6-12 ms for the
busiest shard. Lower at or below 30 ms wall was not reached or verifiable at this load: the critical path of shard CPU
alone is 42-45 ms here (an estimate for a quiet machine, scaling by t9's round 0, 13.8 ms mean against 16-18 now: 31-34).
What is left: the free round's imbalance (5-9 ms), the work itself (round 0: 12-14 ms a shard quiet), and 9 barriers.

### Lowering without rounds (2026-12-12, load 8-9)

The rounds (above) waited at 9 barriers for the slowest shard (std hello at main: shards 42.8 ms against a 21.6 ms mean
shard), and the merge planned the shards one after another once all were done. Now (`shards.rs`, `shards/claim.rs`,
`merge.rs`, `merge_data.rs`; docs/LOWER.md, "Everything, once, without rounds"):

- **Claims instead of deals.** The first shard to need an instance claims it in a shared set keyed by canonical form
  and lowers it soon after (its own claims last first, while the caller's caches are warm); every other shard only
  declares it. No function is lowered twice (730 before); std hello claims 21.7k instances.
- **Taking work.** A shard with nothing left takes another's last root block (roots are queued in blocks of 16), else
  its oldest claim; idle shards sleep until work is queued. About 300 root blocks and 700 claims move per build, and
  all 16 shards end within 0.1-0.4 ms of each other (they also absorb the P/E core difference, which fixed deals did
  not).
- **The merge places by key.** Since which shard lowered what depends on timing, functions are laid out by what they
  are (base, roots in order, claims by canonical form) and data items by content, def or owning function
  (`merge_data.rs`). The executable is the same for any shard count above one and any thread count. Against the
  rounds, every function's ops are the same (by name, op codes, types and flags); rodata, data and relocations shrink
  by 30-40% (the shards' copies are merged).
- **The merge, faster** (SPEED item 10 by another road): the claims are put in order beside the work by the thread
  that waits for it, the shards hash their data items as they finish, the data is laid out while one thread per shard
  copies its ops, then each points its data addresses; the logs, claims and base copy are freed on the background
  thread. Merge 4.7 -> 2.5 ms (order 0.5, places 0.3, data and ops 1.4, keys 0.2).

Interleaved runs, std hello, main (b73935c) against this, medians of 15 (load 9.0-9.2):

| | main | no rounds |
|---|---|---|
| lower | 49.8 (min 42.6) | 36.0 (min 32.9) |
| of which shards | 42.8 | 31.8 |
| of which merge | 4.7 | 2.5 |
| total | 251.4 (min 230.4) | 235.6 (min 220.9) |

and per stage over 21 runs at load 8.6-9.5: lower 44.7 -> 32.8, total 234.7 -> 223.3, every other stage within noise.
What is left in lowering (one traced run, 31.6 ms): 1.3 ms before the shards start (partition 0.5, shard setup 0.5),
25 ms of work on 16 threads (busy throughout: about 400 ms of CPU against the rounds' 350, the price of all 16 running
at once on 6 P and 12 E cores), 0.2 ms keys, 0.5 order, 2.0 merge write, 0.4 replay, 0.7-1.4 the entry wrapper
(`build_entry`, on the merged module; its cost was there before).

### Code generation, measured (2026-12-12, load 6-9)

Std hello's module: 2,392,315 ops, 23.2 MB of text, a 24.0 MB executable. At main (4c454e2) the stage was 14.7 ms
(median of 21): the import check 1.5 ms (dlsym of 279 imports, then a serial scan of all ops for calls of the 30
missing ones), 2 ms unlinking the previous output (`remove_file` of 24 MB), then the CPU twin: image template 0.9,
measure + scan 1.7-2.5, layout + copy 0.4-1.0, emit (with relocations and unwind offsets) 2.5-3.5, page hashes
0.6-1.2, `write` 2.2-2.5 (`CONCORDE_CG_TIME=1` prints these).

The GPU back end on the same module (`CONCORDE_CG=gpu`; its libraries are then built at boot; the world now gives its
Metal context back, `World::into_parts`): worst case 25.3 ms by construction (under the 50 ms limit), 2.2-2.7 ms of
GPU time, byte-identical to the twin. Warm, the whole call is 8.6 ms (template 0.8, file 0.5, buffers 0.3, encode 1.4,
GPU wall 3.7-4.0, touching the written pages 1.5); the first command buffer of a process that binds the module's
buffers waits about 16 ms more, with no GPU time: the merged module's buffers are 512 MB of ops, 32 MB of block
starts and 4 MB of function starts in capacity, and binding them makes them resident (measured: a no-op dispatch that
only binds them costs those 16 ms, after which the compile's GPU wall is 3.7 ms). So the GPU path does not beat the
twin after the merge, and it stays off by default.

Overlapping code generation with lowering: lowering keeps all 16 threads busy to its end, so emitting functions on the
CPU while it runs moves the same CPU work onto the same cores (measure and emit are about 60-70 ms of CPU). The GPU is
idle then, but its share of the whole back end is 2.2 ms; emitting functions before they are placed needs a
position-independent `cg_emit` (calls and `adrp`s left as records to patch), batch buffers small enough to bind
cheaply (the shards' modules are 128 MB of capacity each), and still a copy, patch, hash and write after the merge
(about 4-5 ms). The most it could save is about 2.5 ms, for new kernels and their twin; not built.

Built instead (the same bytes): the image template on a thread of its own beside the measure pass; the import check
asked as soon as the merge has the imports (`Opts::import_check`, on a thread of its own), and the merge's list of
`CallExt` ops instead of a scan of all ops; the previous output renamed away and unlinked in the background. Codegen
14.7 -> 10.3 ms, total 255.6 -> 247.1 ms (interleaved, medians of 21, load 6-7). What is left: measure + scan (could be
folded into the merge's copy, which reads every op: about 1.5 ms), emit 2.3, hashes 0.6, and the write, 2.3 ms for
24 MB through the page cache (parallel `pwrite`s and a mapped file were not faster: the mapping's page faults cost
7.5 ms). Writing only what `main` can reach would shrink the file about 20 times, but that is the user's call
("compile everything"). (Done since, as `ld -dead_strip` does, everything still compiled: the file shrinks about 5
times, since `main` now reaches 10.8k functions; "Dead-stripping" below.)

### Dead-stripping, and code generation from the merge's measure (2026-12-12, agent "strip", load 9-15)

Everything is still compiled; only the image written to disk leaves out what nothing in it refers to, as `ld
-dead_strip` does (docs/ARCHITECTURE.md allows it; codegen `IR.md`, "Dead-stripping", has the rules):

- **What is kept** (`concorde-codegen/src/strip.rs`): from the entry, the personality and the relocations outside the
  listed data items, every function a kept one calls or takes the address of, and every data item it addresses with
  the functions its relocations point at. The data image, the GOT and the TLV templates are written whole. Std hello:
  10,786 of 62,391 functions (509k of 2.47M ops), 2,598 of 9,713 data items; text 23.9 -> 4.7 MB, file 24.7 -> 5.3 MB.
  That is what `main` reaches since unwinding and backtraces landed (lowering's replay finds 10,784 functions; with
  every data relocation a root 14,215, with none 2,957); the earlier estimate of 3k predates them.
- **Every function is still emitted and checked**: a left-out function's words go to scratch memory at the places they
  would have with every function kept. An op it cannot emit is reported like any other (`CpuTimes::dead_rejects`), but
  since the image does not need it no second back-end run follows: the driver stubs the function and reports it. Std
  hello has two such functions today (`compiler_builtins::...::sqrt_round`, not reached from `main`), which at main
  cost a second full run of the back end (about 10 ms) on every build.
- **From the merge's measure:** the merge's copy threads, which write every op anyway, add each op's words to its
  function's, note landing pads and record each function's references (calls, function addresses, merged data offsets),
  and list the data items they lay out (`ModuleBuf::measured`, `data_items`). The back end then reads no op before it
  emits it: the walk goes over the recorded references (breadth first, fetching each function's references a few
  functions ahead: 0.8-1.3 -> 0.55-0.65 ms), the functions' first words come from a prefix over their words, and each
  function, kept or not, works out its ops' places as it is emitted (calls and relocations use a table of first words
  by function id), so nothing indexed by op is filled or cleared (two zeroed 10 MB arrays alone cost 0.5-1.1 ms: the
  allocator clears a reused block). The merge measures no op column of its own for the same reason.
- **The import check** (driver): the 27 callers of missing libSystem symbols are found from the merge's list of
  `CallExt` ops without sorting all 62k functions (1.0-1.3 -> 0.05-0.09 ms).
- **The GPU path** (`CONCORDE_CG=gpu`, off by default) still writes every function: it does not beat the twin, its
  output is what the twin writes without stripping (`tests/cpu_twin.rs` compares those), and a zero-size rule there
  would need new kernels and their bounds for no gain.

Interleaved runs of std hello, main (88a6aca) against this branch, medians of 21 (min in parentheses), load 6-7 (a
quiet spell; at load 9-15 with other agents' builds holding the GPU the stage numbers moved the same way, the totals
by hundreds of ms):

| | main | this branch |
| --- | ---: | ---: |
| codegen + link + sign (stage) | 17.6 (13.1) | 5.8 (4.5) |
| back-end runs | 2 | 1 |
| import check | 0.61 | 0.05 |
| back end, one run: what is kept | - | 0.72 |
| image template (beside) | 1.62 | 0.54 |
| measure + scan (+ placing) | 1.30 | 0.20 |
| layout + copy | 0.15 | 0.33 |
| emit (+ relocations, unwind) | 2.28 | 2.47 |
| page hashes | 0.56 | 0.16 |
| write | 6.47 (2.02) | 0.49 (0.40) |
| merge (lowering) | 2.42 | 2.76 |
| type check: after the last worker | 1.16 | 0.80 |
| total (the compiler's) | 235.4 (213.3) | 213.2 (203.7) |
| external wall, exit included | 250.7 (229.7) | 238.7 (228.1) |

**The exit took part of it back.** The external wall gained less than the total because the kernel's teardown grew:
split from outside (`CONCORDE_EXIT_STAMP`, medians of 21-25, load 13-17), the teardown went 16.1 -> 23.3 ms and the
wall did not move (266.0 -> 266.3). The threads that free the front's world, the shards' graves and the large blocks'
reservations beside codegen (at `Background`, 10-20 ms each) used to end inside main's 24 ms of codegen (two back-end
runs); now codegen ends first and the kernel tears down what they had not freed (with all three off, the teardown is the
same for both, 43 ms). The driver's two of them now run at `Utility`: two rounds, wall 266.3 -> 264.4 and 257.5 ->
251.1 (main: 266.0 and 259.3), teardown 23.3 -> 20.1 and 23.2 -> 18.6. The rest belongs to the exit's design: free
earlier (the world's parts lowering does not read, during lowering) or less. (Done since: the allocator's memory is
unmapped on 8 threads before `_exit` and the GPU scratch freed during lowering: external wall 231.4 -> 222.4 ms, the
exit 15.9 -> 8.7 ms; "Exit", 2026-12-12.)

With `CONCORDE_STRIP=0` the same binary writes every function and needs two runs again (stage 21.4 ms). The merge's
measure costs 0.4 ms (its copy threads, 3-4 ms more CPU in all, now end after the data layout); the shards could record
each function's words where they already look up every op's stencil (`first_missing`), which would make it free. What
is left of code generation is the emit of every op (2.5-3.9 ms, 80% of it for functions the image leaves out); it is the
price of compiling everything. Overlapping it with the image's path needs the pool to run two jobs at once, or the
whole check emitted from the start of code generation beside the walk (about -1 ms, not built).

## The plan: under 51 ms

### The floor of the current design

The current algorithms do 2.2-2.5 s of user CPU per build. Spread perfectly over 18 cores that is 125-140 ms, before
any dependency between stages. So no amount of scheduling gets the current design under about 130 ms. Getting under
51 ms needs at the same time:

1. the CPU work cut 3-5x (to 0.5-0.7 s), mostly in the type check (640 ms), lowering (370), the front (about 1,000)
   and the kernel's 1+ s of page faults;
2. the stages overlapped instead of chained, so the wall is the longest path, not the sum;
3. the GPU (idle 85% of the build) taking the wide, simple work.

Pipelining by crate alone does not do it: core is 81% of the tokens of core + alloc + std and about two thirds of the
fns (`CENSUS.md`), so overlapping crates hides at most the other third of the back half. Checking a body only once per
syntactic shape (macro-made copies) was measured: 42,348 distinct of 54,093 bodies, 12% of the nodes: not worth it.

### An ideal schedule on the M5 Pro (target, not measured)

```
 0-4     exec, dyld; boot: device + queue by 10 (beside), pipelines by 14 (beside)
 0-10    load: read + lex + header parse, all 18 cores, no page faults (one prefaulted arena reused by every stage)
 10-22   item expansion (CPU, 16 threads) | GPU: early body parse
 18-30   body parse + expansion (CPU) | GPU: late body parse
 25-30   resolve + collect (GPU) | CPU: flatten, BodySrc, env table
 30-42   type check (16 threads, half the work per node) | lowering starts on finished chunks
 35-47   lowering (16 shards, dedup rounds, no phase A) | codegen of finished shards (GPU copy-and-patch)
 47-50   write + sign the mmapped output; exit with little memory to tear down
```

That needs every item below, and the type check at about 12 ms wall: 2x less CPU per node than today and overlapped
with lowering. That is the honest floor of a CPU checker: below about 12 ms the check has to move to the GPU.

### Items, ordered by payoff per effort

"Proven" means measured on this machine; "speculative" means estimated.

1. **Use the whole machine** (done: -30 ms quiet, proven). The env build's serial import (15 -> 5 ms) and the
   tables' anonymous-array scan (serial tail 7 -> 4.3 ms) are on threads (done, above: bodies prep -3.8 ms, tables
   -2.1 ms). Left there: the env workers (16 x 15-19 ms, each starting with a 1.2 ms interner copy), the contributor
   and key pass (2 ms, one thread), `synth_params` (1.3-1.9 ms, serial by nature), `BodySrc` (1.5 ms).
2. **Fill the GPU windows** (done for flatten). Also build `BodySrc` (5 ms: `fn_by_tok` over 2.5M nodes, a second CPU
   parser pool) in the side job; start the env table there too once resolve/collect produce the solver world earlier
   (collect before body paths: done, `concorde_front::Options::defer_body_paths`; the tables are built beside every
   body's paths, `prepare_world_beside`; the env table starts there too since the seventh round, `prepare_world_early`:
   it runs entirely inside the body-path window, and the check's workers take it at their first chunk; bodies prep
   -1.4 ms, total -3.4 ms at load 5). Speculative -20 ms. Eighth round: resolve, the header pass and collect as one
   chain of command buffers, every body's paths queued right behind collect ("The front, eighth round").
3. **Check overlapped with the env table** (done in the fifth round, byte-identical; no gain measurable at load 55-60,
   where no core is idle). Bodies prep is bound by the env
   table by about 15 ms after item 1 (prep's own steps end at 213-219 ms, the table at 229-238). The design keeps the
   results and the interner byte-identical: the table is built into a copy of the interner
   (`gpu::env::build_beside`); the check starts when the bodies are ready, its workers on the old interner building the
   envs they need, and each switches at its next chunk to a solver on the table's interner that reads the table
   (`Solver::with_envs`, a two-field change in concorde-ty); a chunk's delta names its own prefix (`Delta::base`), and
   the import (into a copy of the table's interner, after waiting for it) maps the env types a pre-table chunk carries
   onto the table's ids, so every id is what building the table first gives (unit test
   `merge::tests::a_delta_of_a_shorter_prefix_imports_to_the_same_ids`). Speculative -10 to -15 ms (the env workers
   then compete with the check workers for cores).
4. **Lowering in deduplicated rounds and without phase A** (done, above: every function once, phase A replaced by a
   replay of per-function reference logs that reproduces phase A's reached set and static order exactly). The wall
   time did not drop then: the round barriers cost the imbalance of each round. Done since (2026-12-12, "Lowering
   without rounds"): no rounds, instances claimed by the first shard to need them, idle shards take work from the
   others, and a merge that places everything by key: lower 49.8 -> 36.0 ms median at load 9.
5. **Memory: one arena, no copies, no upper bounds.** (Partly done, see "Memory": the process allocator, adapt without
   the copy, flat interner copies: std hello 430 -> 329 ms under load 5.) 160k page faults, 1.0-1.5 s of system time,
   24 ms of teardown.
   The loader's columns, the expander's, the splice's, the corpus and the Metal buffers are copies of each other; a
   world allocated once (prefaulted on the boot threads while dyld and device creation run) and appended to by every
   stage removes most of it. Proven cost, speculative gain: front -30 to -50 ms, exit -15 ms. Twelfth round: measured,
   the front's part is not there any more (the copies left run beside other work; the upper bounds' background
   prefaulting and wiring cost the expansion about 1.5 ms and save the splice and collect 12 ms); the exit's part is:
   the front's world freed beside codegen, exit 27 -> 20 ms ("The front, twelfth round").
6. **Check and lower overlapped.** Needs an interner both can append to while the other reads: a concurrent
   append-only interner with per-thread overflow ids (the design change; today every worker and shard copies the whole
   interner and the copies' ids collide). Then lowering starts on the chunks already imported. Measured since: what
   the overlap can remove is the serial tail between the last check worker and lowering's round 0, 11.6 ms in a trace
   (the rest would be two CPU-bound phases sharing the same 16 cores); a pipelined tail without the new interner gets
   most of it. Design and estimate in "Check and lower overlapped: design" below: -7 to -8 ms for the pipelined tail,
   -10 to -12 ms for the full overlap. The pipelined tail is done (seventh round, `6753af6`): the tail 13.8 -> 3.9 ms
   in a trace, total -11.2 ms at load 3 (below). Measured again after lowering without rounds (2026-12-12): what is
   left to overlap is about 4 ms; a pipelined start took the last chunk -> shards working from 4.1 to 2.2 ms, so the
   shared interner (design B) is not worth building ("What overlaps, measured", below).
7. **A cheaper checker per node.** The profile (`TYPES.md`) has no dominant category: solver `drive` 107 ms, typed
   results 75, `gen_all` 64, interning 1.6M calls about 50 ms, all summed. An allocation-free arena layout (node
   variables in a flat array, types built in a bump arena and interned once at chunk end, no `HashMap` per body)
   could halve it; speculative, large. Measured and trimmed without changing a rule (2026-12-12, `TYPES.md`, "The
   CPU check's machinery"): allocation is cheap here (per-thread free lists), the time is repeated work and memory
   reads; the typed results resolve each variable once, the export's memo is dense, the probe reuses its autoderef
   chain: check alone on 16 threads 32.9 -> 30.3 ms (CPU summed 493 -> 454), one thread 399 -> 356 ms, the real
   build's check stage 34.8 -> 32.3 ms (load 9-11). What is left is flat (solver about a quarter).
8. **The GPU-resident check round** (`TYPES.md` lockstep findings): the hybrid lost because each round went back to the
   host to apply records and run the solver-bound fires. A round entirely on the GPU (unify, decide, apply, with the
   solver's root cache on the GPU for the 99% of `Deref`/trait goals that need no new type) is the only way below about
   12 ms for the check. Speculative, very large. Measured and designed 2026-12-12 (`TYPES.md`, "The GPU-resident
   check"): the CPU check is 31.4 ms of 228.5 (the lockstep 83.6), 498 ms of work with no dominant category; rounds per
   chunk at most 29; variables never cross bodies, but results depend on a chunk's composition (`unify_now`), so the
   unit stays the chunk; the first piece, the drain one lane per body, is built and verified (twin and GPU against
   `Infer::drain` on every drain of std hello). Nothing pays before calls, the method probe and the solver are resident
   too.
9. **The front's body step** (55 ms, mine): stage 11 ms (move the transcription of the 13,480 deferred template bodies
   into item expansion, where the GPU is busy and the CPU half idle), macro-output parse 8.6 ms in 13 dependent rounds,
   builtins 4 ms serial. Speculative -15 ms. Seventh round: its serial parts cut, 50.3 -> 41.7 ms ("The front's body
   step" below). Eighth round: its page faults (rooms, recycled parser buffers) and the late pieces' split, 45.3 ->
   38.7 ms under load ("The front, eighth round"). Twelfth round: the body rounds' commits planned on the pool (builtins
   too), the parses read in place, fewer pool wakes: bodies about -2 ms, item expansion about -2 ms.
10. **Small, mine:** session fill as `Arc`s made by the importer (4 ms), moving bodies into typed results (4 ms), the
    merge writing each shard's ops as soon as it is planned (3 ms; done another way 2026-12-12: the merge is 2.5 ms,
    its ops copied on a thread per shard beside the data layout, "Lowering without rounds"), codegen of each shard as
    it is merged (5 ms).

### What cannot go below what, without a design change

- The type check cannot go below about 35 ms on 16 CPU threads with today's per-node cost (640 ms of work); item 7 or 8
  is the design change.
- The front cannot go below about 60 ms while it is a chain of whole-graph rounds that copy everything into fresh
  memory: item 5 and a GPU-resident world are the design change.
- Lowering cannot go below about 20 ms on the CPU (300 ms of shard work); GPU lowering (`LOWER.md`) is the design change.
  Its first part (emission on the GPU, `LOWER.md` "Flat lowering") is built and does not win: emission is 10-15% of
  lowering; the world queries the CPU walk still makes are the rest.
- Exit costs 4.7 ms per GB of resident memory on a quiet machine (10-15 ms at load 17), per touched page; unmapping it
  on 8 threads before `_exit` costs about 40% of that (`concorde_cpu::exit`), and only a launcher that does not wait
  for the build's own end takes it off the critical path entirely ("Exit", 2026-12-12).

## Memory (2026-12-10)

Measured with `CONCORDE_MEM=1` (std hello, M5 Pro, three other agents running: load 5-9, so the wall columns are
inflated; faults, bytes and resident memory are not). "Before" is main (7138716) with the accounting added
(348b211 without its allocator), "after" is this branch.

### Where the faults and the system time came from (before)

152k page reclaims (2.33 GiB of 16 KiB pages), 1.4-1.9 s of system time, 2.15 GiB peak footprint. At the end of the
build the resident memory was malloc's small regions 561 MB, malloc's large blocks 538 MB, Metal buffers 911 MB (tag
100, wired for the GPU), the loader's columns 257 MB (untagged mappings), `PageBuf`s 25 MB.

**System time is mostly not page faults.** With idle pool workers traced (`trace::Idle`), of 1.7-1.9 s: threads at
work (inside spans) 450-570 ms, of which 40-70 ms waiting at barriers; idle pool workers spinning, yielding and parking
700-950 ms (40-50%); the rest (untraced threads: the front's copy helpers, Metal's) 540-890 ms. In the front's parallel
stages the "sys" cores of the timeline are mostly idle workers: in the bodies stage 350-870 ms of system time, 86-204
of it in spans. The faults themselves cost about 3 us each under load (450 ms of span system time for 150k).

Faults by stage (before; the stage table of the timeline, 16 KiB pages):

| stage | faults | MB | what faulted |
| --- | ---: | ---: | --- |
| front: load | 19.8k | 310 | the loader's columns (untagged, 13 reservations of 256 MB) and per-file buffers |
| front: adapt | 10.3k | 161 | the 80 MB copy of the loader's columns into the expander's `Vec`s (with 2x room) |
| front: expander start, early batch | 10.3k | 160 | early body batch; Metal +685 MB resident: `concorde_ty::Reserve` (365 MB of upper-bound tables) wired by `make_resident` |
| front: item expansion round 0 | 10.1k | 158 | the splice columns (78 MB) and token columns (180 MB) prefaulted on helper threads |
| front: bodies | 17.7k | 277 | the expander's arena and token `Vec`s outgrowing their 2x room: 6 grow-moves of 21 -> 43 MB each (`write_planned`), the early parse's 67 MB |
| front: splice | 11.7k | 182 | `splice::Cx` output `Vec`s growing (90 MB of grow-moves) |
| front: resolve, body paths, collect | 21.1k | 330 | the flatten-ahead side job (110 MB of flat bodies), resolver and collect buffers |
| tables, bodies prep | 15.0k | 235 | solver world, facts, flat bodies, the env table's 16 interner copies |
| type check | 16.7k | 261 | 16 workers' interner copies and their growth (Tcx `mk`/`intern_list`: 250 MB of grow-moves), typed bodies |
| lower | 11.1k | 174 | 16 shards' interner copies, const-eval scratch (96 MB), Metal module copies |
| codegen | 1.1k | 17 | |

Allocations (before): 16.3M calls, 2.9 GiB inside spans; `realloc` moved 0.49 GiB. The type checker's workers made
9.35M of the calls (one per 68 ns of their CPU time), the lowering shards 4.6M (1M of them copying the interner's
`Vec<u32>` list keys). Large allocations by site: the loader 3.1 GB of reservations (touched only in part), lowering's
shard modules 2.2 GB of Metal buffers (`merge::fork`, CPU-only use, touched in part), the module 558 MB, the front's
Metal buffers 565 MB.

### What changed (measured)

| step | what | effect |
| --- | --- | --- |
| process allocator, large blocks | `concorde_cpu::mem::Counting` is the driver's global allocator. Blocks of at least 256 KiB get their own mapping reserved 8x larger (`concorde_cpu::big`): `realloc` within it records the size; freed blocks (up to 1 GiB) are reused (cleared only for `alloc_zeroed`, since 2026-12-10 night) | 0 bytes moved by `realloc` (was 0.49 GiB); splice 12.5 -> 9.4 ms; total 388 -> 357 ms (load 8) |
| adapt without the copy | `Loaded::take_columns` hands each loader column's mapping to the allocator (`Col::into_vec`, `big::adopt`); the expander appends in place | adapt 4.8-5.5 -> 2.3 ms, 10.3k -> 2.4k faults |
| small blocks | at most 32 KiB: per-thread free lists in 40 size classes over 1 MiB chunks (`concorde_cpu::small`), 3-5 ns per allocation and free against 17-28 ns for the system allocator; a thread that ends hands its lists to a depot | user time 2.9 -> 2.2 s; check 66 -> 57, lower 56 -> 50, bodies prep 40 -> 30 ms |
| flat interner copies | `Tcx::lmap` maps a list's 64-bit hash to its pool id (chain on collision) instead of a `Vec<u32>` key per list | copies of the interner are two flat tables; part of the bodies prep and check gains above |

Interleaved A/B, `concorde scoreboard`, medians of 7, load 5.4 (main = 7138716, then each step's binary):

| | main | large blocks + adapt | all four |
| --- | ---: | ---: | ---: |
| scoreboard total | 429.9 ms | 407.6 | 328.9 |
| external wall | 470.9 | 458.0 | 379.4 |
| user | 2.36 s | 2.37 | 1.69 |
| system | 1.71 s | 1.71 | 1.60 |
| page reclaims | 165.5k | 141.8k | 128.5k |
| peak footprint | 2.14 GiB | 2.16 | 2.18 |
| front | 213.1 | 207.2 | 187.4 |
| tables | 13.0 | 12.7 | 12.4 |
| bodies prep | 40.3 | 35.2 | 21.2 |
| type check | 60.3 | 59.1 | 45.7 |
| lower | 57.7 | 52.6 | 45.0 |
| codegen + link + sign | 9.8 | 9.9 | 8.4 |

The final binary gives byte-identical executables against main for hello and all 48 M1 and M2 programs; each earlier
step was checked on hello and three M1 programs. M1 30/30, M2 18/18, the oracle at 10,527 / 99.11% / 520 semantic
after each step. `CONCORDE_BIG_ALLOC=0` and `CONCORDE_SMALL_ALLOC=0` turn the two layers off.

After (the small-block binary before the last two fixes; trace under load): 136k faults, resident at the end small
blocks 423 MB, large blocks 522 MB, Metal 911 MB, the adopted loader columns 274 MB; live heap 0.79 GiB (was 1.05).

### The soak crashes are not the compiler's (2026-12-10 night)

The lead's interleaved soak (`soak.py`, 400 builds per binary) had main 400/400 and this branch 398 with two SIGSEGVs;
the previous memory agent had seen one in 490. They come from outside the process:

- **What crashes:** in soaks run from Python, both binaries die at about the same rate in the same hours (a busy
  stretch, load 70-110: main 7 compiler deaths and 3 deaths of the program it built, this branch 10, in 46 interleaved
  pairs of p01 builds), with SIGSEGV, SIGILL, SIGBUS, SIGABRT (`objc: task_restartable_ranges_register failed`) or
  SIGKILL, 21-800 ms after `exec`, and no signal handler of ours ever runs. Launched from zsh right after (the same
  binaries and program, `scratchpad/m2/soak.sh`, 21:56-22:06, load 56-103): main 150/150, this branch 150/150, every
  program run and its output checked.
- **Where:** `concorde_cpu::crash`'s Mach exception port (`CONCORDE_CRASH_TRACE=1`) catches them: the faulting thread is
  not a pthread, has `lr` and `fp` zero, and its `pc` and `sp` are the same absolute addresses in every process
  whatever the image's slide (`pc 0x1029047c0 sp 0x10293bf00` twice, inside `__eh_frame` in one process, unmapped in
  the other): a thread created from outside with another process's addresses.
- **Who:** ErisMacShell's root daemon (`/Library/Application Support/ErisMacShell/erismacshell daemon`, the user's
  own app in the monorepo) maps its payload into every new process of an app bundle and starts a thread in it.
  Homebrew's and Apple's `python3` run from `Python.app`, so the test runners and every child they fork are targets;
  when the child `exec`s the compiler while the daemon is injecting, the daemon's thread starts in the compiler with
  the Python image's addresses. `/Library/Logs/erismacshell.log` has an entry `loading into org.python.python (pid N)`
  at the second each of these crashes happened, for main's binary as for ours (37,817 Python entries since
  2026-11-04; 20 during the lead's soak, 20:56-21:04, whose two crashes left no pids to match). The macho agent's
  `childprobe.py` found the payload's strings (`liberismacshell.dylib`) in a forked Python child. This is also the "flaky crash before `main`" of `LOWER.md` (`run_m1.py` is Python).
- **What to do:** launch with `subprocess.run(..., close_fds=False)` (posix_spawn, no forked Python child; the macho
  agent measured 70k+ launches without the race, codegen `IR.md`, "Launch reliability"; `scratchpad/soak/soak.py` now
  does), from a shell (`scratchpad/m2/soak.sh`), or with a Python that is not an app bundle (uv's standalone CPython,
  which the daemon leaves alone); or have ErisMacShell leave Python out (the user's call: their app, root to reinstall).

With the soak's launches fixed (`close_fds=False`), on 7cb5a9a: the lead's `soak.py`, 1,500 rounds alternating std
hello and p01, main's binary and this branch's interleaved (22:14-22:41, load 15-25): main 1500/1500, this branch
1499/1500 with one SIGSEGV (round 917, p01; build wall medians 361 against 314 ms). That process died 3 ms after
`exec` by the kernel log, before its first log lines (which the boot helper threads write about 3 ms after `exec`),
and the daemon has no entry for it; `soak.py` keeps no stderr, so nothing more is known. Then 3,000 p01 builds of the
same binary launched the same way with `CONCORDE_CRASH_TRACE=1` and every crash's stderr kept
(`scratchpad/m2/soak_cap.py`, 22:41-23:01): 2,999 correct, no crash, and one process that stopped at start: 7
threads (main, the device thread, the four boot helpers, the exception port's), none with a millisecond of CPU time
after two minutes, no log line of its own, and three signals sent to it neither reported nor killed it (pending: a
suspended task, or threads that could not run); it was then killed. Neither incident shows code of ours at work, but
neither is explained.

### Idle workers and zeroing (2026-12-10 night)

- **Idle pool workers park right after a job** (`concorde_cpu::Pool`; `PoolConfig::spin` defaults to zero, and the
  loader's pool no longer asks for 500 us). They used to spin 20 ms, yielding after 256 pauses: the yields were the
  system calls behind 40-50% of the process's system time. Spinning without yields is worse, not better: several pools
  are idle at any time and their spinners take cores from the threads at work. Same binary, `CONCORDE_POOL_SPIN_US`,
  interleaved, medians of 7, load 20 (ms; user and system in s):

  | | old pool (20 ms, yields) | spin 0 | 50 us | 300 us | 2 ms |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | scoreboard total | 367.8 | 366.0 | 379.9 | 420.9 | 689.0 |
  | external wall | 404.5 | 406.7 | 425.4 | 461.8 | 728.1 |
  | front | 193.0 | 194.6 | 202.9 | 244.2 | 514.2 |
  | user | 1.82 | 1.68 | 1.81 | 2.31 | 5.36 |
  | system | 1.12 | 0.61 | 0.59 | 0.65 | 0.65 |

  In a trace, idle workers' system time went from 531 to 16 ms; waits at barriers inside jobs grew from 69 to 149 ms
  (the first barrier of a job now waits for parked workers to wake).
- **Reused large blocks are cleared only for `alloc_zeroed`** (`concorde_cpu::big::alloc`), and growth in place
  clears nothing: that was 405-422 MB of memset per std build. With `CONCORDE_ALLOC_POISON=2` (every fresh byte of
  every block 0xA5, freed blocks 0x5A) std hello and all 48 M1 and M2 programs build byte-identical to the plain
  build, so nothing relies on fresh memory reading as zero.
- **Small-block chunks are 8 MiB** (347 mappings at the end of a build instead of 650; 1,109 VM regions in all).

The three together, against the binary before them (fb68e0d), interleaved, medians of 11, load 18: scoreboard total
339.7 -> 341.4 ms, external wall 379.4 -> 377.0 (both within noise), user 1.75 -> 1.59 s, system 1.27 -> 0.58 s.
Note that the front's time includes waiting for the cross-process GPU lock, so A/B runs while other agents use the GPU
are noise (one set of 9 at load 19 had every front near 670 ms).

### Measured facts for the next steps

- **Exit costs about 7.5 ms per GB of resident anonymous memory plus 8-20 us per VM map entry** (a C program that maps,
  touches and `_exit`s, timed from outside: 1 GB in one mapping 18 ms, in 1024 mappings 26 ms; 4000 mappings of 64 MB
  with 256 KB touched each 88 ms). `_exit` instead of returning from `main` saves nothing measurable (atexit handlers
  are not the cost). The gap between external wall and scoreboard total grew from 41 to 50 ms with the large-block
  layer; its cache is not the reason: when lowering ends it holds 20-40 blocks (459 kept, 420 reused), and unmapping
  them then on a helper thread left the gap where it was (47.1 against 47.2 ms, medians of 9).
- **No superpages and no kernel prefault on arm64 macOS**: `mmap` with `VM_FLAGS_SUPERPAGE_SIZE_ANY` fails (EINVAL),
  `MADV_WILLNEED` on anonymous memory takes 13 ms for 64 MB and the pages still fault afterwards. Prefaulting means
  touching on another thread, as the front does.
- **First-touch faults on one mapping serialize** (`pages.rs`); the large blocks and small chunks are one mapping each,
  so threads fault them in parallel.
- **Every thread maps a small-block chunk of its own** (347 of the 1,109 VM regions at exit), however little it
  allocates: scoped threads are many. A thread that ends could hand its chunk's untouched rest to the depot with its
  free lists, for the next thread to carve.
- **Metal buffers the CPU alone uses cost what plain memory costs**: lowering's shard modules are 48
  `newBufferWithLength` buffers, 2.2 GB requested per std build (`merge::fork`), the base module 558 MB more. Measured
  with `concorde-gpu/examples/bench_buffers.rs` (48 buffers of 46 MB, 16 MB of each touched, 3 runs each): allocation
  0.15-0.22 ms against 0.02 ms for `mmap`, first touch 28-29 ms both, process wall 30-40 ms both. Backing them with plain
  memory would save nothing measurable.

### Design: one world, no copies (not implemented beyond the first steps)

1. **The front's columns end to end.** Step 1 is done: the loader's columns become the expander's `Vec`s. Next, the
   type stages' token buffers (`upload::TokBufs`, 180 MB copied and prefaulted during the splice) become no-copy Metal
   wraps (`newBufferWithBytesNoCopy`) of the expander's columns, which are now page-aligned mappings with whole pages
   (adopted columns and large blocks both are): that needs a point after which the expander no longer changes its
   token prefix (appending is fine), and the allocator must keep a wrapped block's mapping alive if the `Vec` moves
   (a pin count in `big::Block`). Then the splice writes the merged arena into large blocks wrapped the same way, and
   `compat::corpus` moves them. Saves about 15k faults and 250 MB of footprint (2 ms of exit).
2. **Upper bounds sized from counts.** `concorde_ty::Reserve` (365 MB) is wired by `make_resident` before the counts are
   known; the splice and token columns too. Sizing them after the item rounds (the counts of the bodies stage are
   predictable from the loaded counts within a few percent) or wiring only the used prefix cuts Metal's resident
   911 MB, which is torn down at exit with the rest.
3. **One shared interner.** Every checker worker, lowering shard and env builder copies the interner (now flat). A
   read-only base shared by all, with per-thread overflow ids (SPEED item 6), removes the copies and lets check and
   lower overlap.
4. **Exit.** Bigger small-block chunks are done (8 MiB: 347 mappings instead of 650; each new thread still maps one,
   and scoped threads are many). The large-block cache is nearly empty when lowering ends (releasing it then unmapped
   23 blocks and changed nothing measurable), so capping or releasing it is not worth doing: the 490 MB of large
   blocks resident at the end are live (the forgotten world and module). What remains is releasing the front's dead
   memory on a helper thread while lowering runs (it needs owners outside this area to drop or hand over their data).
5. **Idle workers**: done (park at once, "Idle workers and zeroing" below).


## Exit (2026-12-10 night, sixth round)

`CONCORDE_EXIT_STAMP=1` makes the process print the uptime clock (`CLOCK_UPTIME_RAW`, which Python reads as
`time.clock_gettime_ns(time.CLOCK_UPTIME_RAW)`) at `main`, at the end of the stages and right before `exit`; a parent
that reads the same clock around `posix_spawn` and `wait4` (`scratchpad/sp6/exitprobe.py`) splits the external wall.
Std hello, main 28f832e, load 15-19 (other agents; the front includes waits for the GPU lock), medians of 5:

| part | ms |
| --- | ---: |
| `posix_spawn` .. `main` | 3.6-4.3 |
| end of the stages .. `exit` (the scoreboard printed, the build thread joined, the temp dir removed) | 1.6-2.1 |
| `exit` .. the parent wakes: the kernel's teardown | 21.1-25.8 |
| external wall minus the scoreboard total | 26.5-32.0 |

`ab.py` (which launches through `/usr/bin/time -l`) gave 33.8 ms at the same load as 32.0 here: the 45-50 ms quoted at
the start of this round were not reproduced (an older binary or a busier machine).

**The teardown by kind of memory.** `CONCORDE_EXIT_PROBE=<tags>` unmaps every private region of the listed VM tags
right before an `_exit` (timed inside), and the teardown left is timed from outside (medians of 5, load 15):

| unmapped before the exit | resident | `munmap` inside | teardown left |
| --- | ---: | ---: | ---: |
| nothing | 2,220 MB | - | 21.2 ms |
| large blocks (tag 241, 239 regions) | 514 MB | 7.8 | 13.0 |
| small-block chunks (242, 312 regions) | 389 MB | 4.6 | 16.5 |
| the adopted loader columns (untagged, regions of 1 MiB and more) | 186 MB | 2.3 | 18.4 |
| all of the heap (241, 242, untagged, 240 `PageBuf`, malloc's) | about 1,160 MB | 14.2 | 6.8 |

So the heap is 14.4 ms of the 21.2; Metal's 970 MB (302 regions of tag 100: the type tables of `concorde_ty::Reserve`,
the front's columns, the base and shard modules) and the process's fixed cost are the other 6.8. Sizing `Reserve` and
the splice and token bounds from counts would shrink Metal's resident by a few hundred MB: at most 2-3 ms at this load,
so it was not done. Threads alive at the exit: 23-24 (the pools park their workers).

Measured outside the compiler (`concorde-gpu/examples/bench_exit.rs`, with a Metal device; every page touched by the
CPU; load 17, medians of 7): 1 GB as wired Metal buffers (made resident by a command buffer) 8.6 ms of teardown, as
CPU-only Metal buffers 10.2, as anonymous memory 10.2 (16 or 1,024 mappings: +0.7 ms); 64 GB of untouched reservations
1.2 ms (reservations are free). Without Metal (`scratchpad/sp6/cpuexit`, load 1, medians of 9): 1 GB in 16 or 239
mappings 4.7 ms; the same touched as 239 mappings each reserved 8x larger (the large-block layer's layout) 7.4;
`MADV_FREE` or `MADV_FREE_REUSABLE` before the exit change nothing (the pages stay resident); `munmap` before the
exit removes it all from the teardown and costs about 9 ms for 1 GB inside the process (twice the teardown). A thread
faulting 512 MB in took 17.3-18.1 ms alone and 18.2-19.1 ms while another thread unmapped 1 GB (in pieces of 1 MB to
1 GB; in 64 KB pieces 22 ms): unmapping on a helper thread does not hold up threads that fault meanwhile.

What follows for the next step: the heap's teardown can move off the critical path only by unmapping what is dead on a
helper thread while lowering and codegen run (with lowering at 10 of 18 cores, a core is free), at about twice its exit
cost in CPU. That needs to know which large blocks and small chunks are dead by then: the memory trace now records
block addresses and `memory.py` lists the large heap blocks live at the end by the site that made them (its first
run was stopped by the GPU tripwire). The large-block layer's 8x reservations add about 60% per GB at the exit (7.4
against 4.7 ms quiet: about 1.4 ms for its 514 MB). Detaching the teardown into a process that outlives
`concorde build` would remove all of it; that is the user's decision and is not proposed while the helper-thread route
is untried.

**Trimmed reservations (seventh round, `819532d`).** `concorde_cpu::big::trim` gives back the untouched end of every
large block's reservation (beyond 1.25x its high-water mark) and the cached free blocks, on a helper thread while
codegen runs (3.4 ms of system time on that thread); a thread that ends unmaps the untouched rest of its small-block
chunk. `exitprobe.py`, 11 interleaved runs, load 4.7: teardown 20.6 ms before, 17.3 after (17.6 with the large-block
trim alone; `CONCORDE_TRIM=0` / `CONCORDE_SMALL_TRIM=0` turn them off), external wall minus the total 25.0 -> 21.9.

**Dead lowering state freed before the exit (seventh round, `cf735ae`).** A memory trace (`CONCORDE_MEM=1`,
`memory.py`) had 369 MB of large heap blocks live at the end, 191 MB of them the lowering shards' (each shard's
interner copy, 43 blocks, and its const evaluator's 8 MiB interpreter stacks, 13 blocks), and the shards' modules
(Metal) left to the teardown too. A finished shard now hands its interner and const-eval scratch out of its context
(`Grave`, `shards.rs`); after the merge they and the shards' modules are freed on a thread of its own at background
QoS (`CONCORDE_LOWER_FREE_DEAD=0` leaves them), 1.6 ms of that thread beside codegen; the trim thread then also unmaps
the freed blocks the large-block cache took (5.8 ms on its thread instead of 3.4). Live large blocks at the end 369 ->
118 MB, `big` resident 431 -> 210 MB. `exitprobe.py`, 13 interleaved runs, load 6: teardown 20.8 -> 15.0 ms,
external wall minus total 25.0 -> 19.0. The cost: codegen +0.7 ms at load 6-8 (both helper threads unmapping while
codegen faults pages in; either alone +0.1-0.2), within the noise of the total (254.9 vs 254.3 ms, 15 runs).

What is left at the end (resident): Metal 931 MB (the merged module, 558 MB mapped, in use until codegen ends; the
front's and the tables' columns, which lowering reads), small-block chunks 399 MB, untagged 300 MB (the loader's
columns the expander adopted), large blocks 210 MB.

### What is left at the end, and the allocator given back on several threads (2026-12-12, agent "exit")

Std hello at main 2af0319, load 8-17 (other agents; a tests/ui sweep held the GPU lock most of the time, so most runs
first waited for it: the stages after the front, and everything after the stages, are not affected by that wait).

**What is resident at the end, by owner** (`CONCORDE_EXIT_PROBE=999 CONCORDE_EXIT_PROBE_LIST=1`: right before the
exit, the freeing threads still running; 1,310 MB in 845 regions, 24 threads):

| owner | resident | regions |
| --- | ---: | ---: |
| Metal buffers (tag 100) | 468 MB | 177 |
| small-block chunks (242) | 396 MB | 351 |
| large blocks (241) | 101 MB | 107 |
| untagged private (the loader's columns the expander did not adopt) | 74 MB | 13 |
| malloc's small regions (2) | 52 MB | 23 |
| files mapped (the images, the sources) | 205 MB | 22 |

With the freeing threads given 40 ms to finish, Metal is 314 MB in 151 regions, 243 MB of it the GPU scratch pool: 62
idle buffers the front's type stage leased (`concorde_ty::pipeline::begin_run`, `encode_preds` 56 MB, `Prep::generics`
40 MB, ...) and gave back to the context's pool, which nothing freed (`MetalContext::scratch_stats` after lowering: 62
buffers, 242,905,088 bytes). The module (its 512 MB ops buffer, 38 MB touched) is most of the rest.

**What the teardown costs:**

- Per touched page, not per mapping: 396 MB touched in 351 mappings of 8 MiB, in 44 of 64 MiB or in one of 400 MB, then
  `exit`, timed from outside (a C program, load 18, 9 runs): 5.3-6.3 ms whatever the layout (about 15 ms per GB at this
  load); 351 untouched 8 MiB mappings 0.28 ms. The per-entry cost noted on 2026-12-10 was the sparse reservations'
  page-table walk, which `big::trim` took away.
- In the process, 1 GB touched in 128 mappings (load 17): the kernel's teardown 20.5 ms; `munmap` of the same before
  `_exit` on 1, 2, 4, 8 or 16 threads 23.6, 13.2, 11.4, 8.4, 7.8 ms, after which the teardown is 0.4-0.5 ms. The
  kernel's page freeing stops scaling at about 8 threads.
- By kind in the build (`CONCORDE_EXIT_PROBE`: each kind unmapped right before an `_exit`, the rest timed from outside;
  7 runs, load 17, after the probe's own region walk of 9 ms): nothing unmapped 12.3 ms of teardown; the small-block
  chunks 4.9 (5.2 ms to unmap them inside); the large blocks 9.8 (1.5 inside); all of the heap 2.3. Metal's 468 MB and
  the process's fixed cost are those 2.3 ms.
- Metal objects: the 62 scratch buffers (243 MB) are released in 0.5-0.8 ms when nothing else frees memory, and in
  6-6.5 ms beside code generation and the other freeing threads: all of them share the kernel's page freeing, and
  running more of them at once (the front's world in parts, lowering's graves on 4 threads: tried) shortens each
  little.

**Built:**

1. **`concorde_cpu::exit::release_and_exit`** (`7ad5b29`). Once the executable is written and closed and the scoreboard
   printed, the driver starts 7 helper threads (raw pthreads that never allocate), suspends every other thread of the
   process (`thread_suspend`, until a listing shows no new one), lists the large blocks (live and cached) and the
   small-block chunks (a fixed table of them now, `small::each_chunk`) without their locks, unmaps them on 8 threads in
   pieces of 8 MiB, and calls `_exit`. Nothing but `munmap` and `_exit` runs once the others are stopped, so the
   threads that could still touch the heap (the freeing threads, parked pool workers waking on their timeout, the
   watchdogs, Metal's) never run again; a thread inside the kernel stops when it returns from it. Std hello: 23-26
   threads suspended in 30-250 us (once 4.4 ms: a thread inside a long `munmap`, so `big::trim` now unmaps one cached
   block at a time in 8 MiB pieces), 575-720 pieces, 3.2-4.2 ms of unmapping. `CONCORDE_EXIT_RELEASE=0` returns from
   `main` as before; `CONCORDE_EXIT_STAMP` adds `[stamp] released <ns> pieces .. bytes .. threads .. us <start>
   <suspend> <list> <unmap>`. Allocator memory must never be wrapped as a Metal buffer (none is: `wrap_pages` takes
   `PageBuf` memory), and every file the build writes is complete before (the previous output's unlinking is joined,
   `codegen::join_unlinks`).
2. **The freeing threads end before the process** (`0b726a7`): the GPU scratch pool is taken out of the context after
   the check (`MetalContext::take_scratch`; its last GPU use is the signature consts' preparation) and released on a
   thread of its own while lowering runs; the front's world is freed in its parts at once (`WorldRest::free`: corpus,
   resolver, type stage, expander and loader each on a thread; 4.6-6.6 ms beside codegen instead of 7.6-10.5); lowering's
   graves run at `Utility` instead of `Background` (under load they often had not started when the process ended).

**Measured** (interleaved, medians, minimums in parentheses; "wall - stages" is the external wall minus the build's
own main..end of stages, so the GPU-lock waits inside the build drop out: `exec .. main`, the printing, the release
and the teardown):

21 runs each, no run waited for the GPU lock but one of main's (two sets: load 7.4-8.4 against `0b726a7`, load
8.3-8.9 against `10d53b0`):

| | main | `0b726a7` | main | `10d53b0` |
| --- | ---: | ---: | ---: | ---: |
| external wall | 238.1 (229.5) | 229.8 (222.6) | 231.4 (225.6) | 222.4 (219.3) |
| main .. end of stages | 218.3 (209.7) | 217.4 (209.9) | 211.1 (205.8) | 211.4 (206.5) |
| release inside the process | - | 3.7 (3.4) | - | 3.65 (3.30) |
| teardown | 17.4 (15.6) | 5.1 (3.3) | 15.9 (14.1) | 4.9 (3.4) |
| wall - stages | 20.8 (19.1) | 12.4 (10.4) | 19.2 (17.2) | 11.9 (10.4) |
| codegen + link + sign | 6.05 (5.21) | 6.25 (5.29) | 5.72 (5.29) | 5.72 (5.18) |

15 runs, load 13-16, every run waited for the GPU lock (so only what follows lowering is compared):

| | main | release only (`7ad5b29`) | release + freeing threads (`0b726a7`) |
| --- | ---: | ---: | ---: |
| codegen + link + sign | 6.19 (5.29) | 6.13 (5.55) | 6.40 (5.40) |
| release inside the process | - | 3.93 (3.38) | 4.18 (3.64) |
| teardown | 18.45 (15.50) | 8.35 (3.31) | 5.40 (3.81) |
| codegen .. parent wakes | 24.87 (21.31) | 19.19 (15.82) | 16.25 (13.76) |

**A launcher that leaves the teardown behind** (`CONCORDE_DETACH=1`, an experiment, off by default): the process the
user starts only runs the build in a child (same executable, arguments and environment; its boot constructor leaves the
device to the child) and ends as soon as the child reports the build's end over a pipe (`concorde_cpu::exit::detach`,
`report`); the child then points its stdout and stderr at `/dev/null` (a reader of the launcher's output would
otherwise wait for it) and goes on to its release and teardown with nobody waiting. 21 runs, load 9-12 (wall - stages,
as above): main 23.8 (19.9), this branch 13.1 (11.0), detached 9.0 (7.6): `exec .. main` grows from 3.8 to 8.3 ms (two
launches and a spawn), the release and teardown leave the critical path (8.3 ms here). What it changes besides the
time: a process outlives `concorde build` for about 10 ms (nothing it does then can lose data: the output is closed
before the report); `time -l` and a parent's `wait4` see the launcher's resources, not the build's; the child keeps
the GPU lock until it ends, so a build started right after waits that long; killing the launcher does not stop the
build. Whether it becomes the default is the user's call.

**The pool's wake-up** (`concorde-cpu/examples/wake.rs`): with 18 threads the last worker starts 56-71 us after the
broadcast whether the 17 workers are unparked one by one (the `unpark` calls take 11 us, the workers then start about
3.5 us apart), in a tree (each woken worker unparks its two children: the last starts at 61-65 us) or all at once
(`os_sync_wait_on_address` and `os_sync_wake_by_address_all`, a single call that itself takes 43 us: 66-72 us). The
kernel puts woken threads on cores one after another, about 3.5 us each, whoever wakes them. In std hello (11
interleaved runs per variant, load 15, `--timings`) the tree moved no stage beyond noise (load 27.5 -> 26.4 ms, item
expansion 35.1 -> 35.5, bodies 32.5 -> 32.9, check 34.5 -> 34.7, lower 33.9 -> 34.0), and the single wake made the
front's bodies step 24 ms slower (32.5 -> 56.1, not investigated further); the pool keeps unparking one by one. A build
broadcasts 181 jobs on the shared pool, whose first-to-last worker starts spread 85-147 us per job (29-41 ms summed,
much of it overlapped by the workers that did start): fewer, longer jobs are the way to cut it, not a faster wake.

**Next:** the release unmaps about 500 MB in 3.2-4.2 ms, most of it the small-block chunks (396 MB, live to the end:
the world, the typed results, the interners); less of it, or of the Metal the end still holds (the module's 512 MB
ops buffer is 38 MB touched), is what is left to win in-process. The teardown left after the release (3-5 ms) is
Metal, malloc's regions, the threads and what a freeing thread had not finished.

## The front's body step (seventh round)

`CONCORDE_FRONT_ROUNDS=1` and trace spans (now inside staging, the early batch's assembly, the link and each macro
round: `bodies: resolve / plan / commit / parse macro outputs / link macro outputs`). Std hello, load 3, before:

| part | ms | of it |
| --- | ---: | --- |
| plan + stage | 8.5-9.5 | pieces 1.9 (serial), plan deferred 0.9, derived bodies 3.9 (generate, lex on 8 threads, serial intern), write 2.1 (25 of its 30 ms of CPU system time: page faults), record 0.4 |
| parse (early batch + late pieces) | 13.6-14.5 | late pieces on the CPU twin 3.9-4.3 (56 ms CPU, 38 of it system), wait for the late GPU pieces 2.5-2.9, early batch 0.5, assemble 4.0-4.5 (piece ranges 1.5 serial, an error map of 53k entries built with nothing in it 1.8) |
| link | 2.9-3.0 | roots 2.5 (serial scan of every new node, a binary search and a SipHash map insert per root), kill and scan 0.5 |
| macro calls | 21.6-21.9 | 14 rounds; the first three 8.4, 5.8, 4.2: resolve 1.2 / 0.8 / 0.2 (serial), plan 0.9 / 0.5 / 0.1, commit 1.7 / 1.5 / 0.8 (serial), parse outputs 3.6 / 2.6 / 2.8 (262k / 131k / 84k tokens; about half of their CPU time is page faults), link 0.7 / 0.5 / 0.3 |
| nested bodies (rounds 2-4) | 4.0 | |

Changed (`6b1e21b`, byte-identical: every `CONCORDE_BODY_HASH` hash, the executable, with `CONCORDE_EARLY_PARSE=0`,
`CONCORDE_STAGE_SERIAL=1`, `CONCORDE_BODY_PARSE=cpu` and 1 or 3 threads): the expander's per-node maps (`body_root`,
`exp_of`, `materialized`) on an Fx hasher (`concorde_cpu::FxMap`; their users sort before iterating); the early
batch's piece ranges found on the pool; the error map built only when there are errors; the roots of a body round and
of a macro round's outputs found on the pool and given their piece by a cursor (`Piece`, a search only for a root out
of order); the macro calls of a round resolved on the pool (`Found`). Pieces 1.9 -> 1.1 ms, assemble 4.5 -> 2.0,
link roots 2.5 -> 1.0, resolve 1.2 -> 0.4. A/B (15 runs, load 3-4): front bodies 50.3 -> 41.7 ms, front 128.9 ->
118.9, total 245.4 -> 237.4.

Left, by size: the macro rounds' parses (about 10 ms, half of their CPU in page faults: the CPU parser maps fresh
`PageBuf`s for every call and unmaps them after; recycling them, zeroed on a helper thread, or prefaulting each
round's parse while the round commits, `Syn::prefault_job`, would cut that), the serial commits (about 5 ms: builtins
and plan writes in node order; the parse of the first committed half could run while the second half commits), the
late pieces' CPU parse (4 ms, two thirds system time), staging's derived bodies (4 ms) and write (2 ms, faults).

Recycling the parser's buffers (written, `scratchpad/sp7/pagebuf-recycle.patch`, not verified: a GPU tripwire set by
another agent stopped the round; the patch was lost and redone in the eighth round, below): a dropped `PageBuf` zeroed in place with `madvise(MADV_ZERO)` on a thread of its own
and put back into the prefault cache. A first version cut the body step's page faults by a third (20.5k -> 13.9k) and
front bodies by 2-3 ms, but held up to 1 GiB resident until codegen, and with the machine short of free pages (the
user's GPU jobs wire 21 GB) lowering's page faults got slower (+5 to +7 ms); the patch caps it at 384 MB and unmaps it
after the front. The CPU twin's share of the late body pieces (`CONCORDE_LATE_CPU`, 30%) measured 1.7 ms better at
40% with the GPU busy with the user's jobs (13 runs, load 4); not changed, since the best share depends on how busy
the GPU is.

## The front, eighth round (2026-12-12)

Goal: a faster front on std hello, by overlapping GPU and CPU work and by removing page faults. Baseline: main at
e44ddbd. The machine was shared all session: other agents' builds and gate runs (load 4-12) and the user's own GPU jobs
(45-90% device utilization from other processes before most runs), so the GPU stages and every total below are
inflated and noisy; A/B runs were interleaved and compared by medians.

**What Metal runs at once** (`concorde-gpu/examples/queues.rs`). Two command buffers of one queue that share no buffer
one of them may write run concurrently: two latency-bound dispatches of 2.9 ms each take 5.9 ms in one command buffer
and 3.3 ms as two command buffers of one queue; a second queue changes nothing. A buffer bound non-`const` in either
(read then write, write then read, write then write) makes the second wait for the first. So command buffers can be
committed back to back without a CPU wait between them (their dependencies are kept), and independent work overlaps
on its own.

**Resolve -> header pass -> collect as one chain** (`concorde-front/src/chain.rs`; the APIs in
`concorde-resolve/src/chained.rs`, `resolve_headers_begin`, `lower_headers_begin`). The three are committed back to back
and waited for stage by stage; the header pass is one command buffer that reads the def count on the GPU, with room for
a bound the splice counts (12,593 records, exactly the count). Every body's paths are started there too: the counting
pass (arena only) is committed first and runs beside the resolver, the paths pass after the resolver's tables are
final, ordered after collect by reading collect's status words. Beside collect instead, both took 19-20 ms (collect
alone 8.5, body paths 15), which delayed the front's end by 10 ms and gave the tables 12 ms back: no gain, so collect
goes first. Measured: see the table.

**Page faults in the body step.** A trace with per-span faults (`CONCORDE_TRACE`, the `flt` samples summed over each
span) put 20.8k of the front's 82k faults in the bodies: the staged tokens (2.7k) and the parsed bodies' nodes (2.5k)
written by many threads into the expander's columns, whose first-touch faults serialize on one mapping, and the CPU
parser's fresh buffers in every round of macro outputs (6.1k for rounds 1-3). The columns' next pages are faulted in on
threads of their own while staging plans and the bodies parse (`adapt::room`), and the parser's dropped buffers are
zeroed in place (`MADV_ZERO`) and kept for the next parse (`concorde_cpu::recycle_start`, at most 256 MiB, from item
round 1 to the end of the bodies, unmapped after; the patch of the seventh round, lost in a reboot, redone with a cap
and a stop): the bodies' faults 18k -> 11.5k, the front's 80k -> 73k. The stages after the front fault as often as
before (check 13.1-14.0k, lower 9.6-10.0k either way).

**The splice on the cores but two** (`upload::workers`, 16 instead of 8): 8.3 -> 6.7 ms.

Before and after (std hello, `concorde build --timings`, medians of 15 interleaved runs, load 5.4-7.8, other
processes' GPU utilization 48-86% before the runs; ms):

| stage | e44ddbd | this round |
| --- | ---: | ---: |
| load | 19.1 | 19.4 |
| adapt | 1.4 | 1.4 |
| item expansion | 24.7 | 24.3 |
| bodies | 45.3 | 38.7 |
| splice | 9.5 | 8.1 |
| resolve | 4.7 | 5.5 |
| header paths | 7.3 | 3.7 |
| collect | 13.2 | 11.2 |
| front | 127.3 | 114.1 |
| tables (waits for every body's paths) | 22.4 | 17.9 |
| type check | 33.5 | 33.9 |
| lower | 36.2 | 37.9 |
| build total | 249.3 | 236.0 |

Resolve, header paths and collect are the three waits of the chain now (the resolver's completion is often seen late,
while the header pass already runs), so only their sum compares: 25.2 -> 20.4 ms. A second set of 15 in the other order
at load 7-8, with another agent holding the GPU lock for 220 ms of every run: front 389.6 -> 365.4 ms (bodies 58.0 ->
44.4), tables 23.6 -> 20.7, build total 541.5 -> 515.3. Type check and lower: +0.4 and +1.7 ms in the first set,
+0.2 and +0.7 in the second, within the noise of that load (their page faults are unchanged, above) but not shown to be
zero.
Steps, each measured against the one before (see the commits): the chain -7 ms of front (9 runs), every body's paths
queued behind collect -4.5 ms of tables, the splice's workers -1.6 ms, the rooms -1 ms of bodies, the recycling -2.9 ms
of bodies, the late pieces' split about -1 ms.

What is left in the front, by size (from the traces):

- The body step (about 40 ms) runs at 5-10 of 18 cores, the GPU idle but for the late pieces' parse (5 ms): staging's
  derived bodies (4-5 ms: generation on the pool, a lex on 8 threads, then 1.6 ms of serial interning), the late
  pieces' parse (11-12 ms: 1.4-2 ms matching, gathering and committing, the CPU twin 4 ms beside the GPU, then 3 ms
  waiting for the GPU, 1.5 ms assembling), the macro rounds (about 18 ms, of which 5 ms of serial commits). Committing the deferred
  bodies' parse during the item rounds (where the GPU is idle after the early batch) needs staging that does not
  write the expander's token buffer early, or the token layout (and the digest) changes.
- The chain (about 17 ms) is GPU-bound: resolve 2, the header pass 2.6, collect 8.5-10.5 ms of GPU, plus 0-3 ms gaps
  between dependent command buffers that come and go with the user's GPU jobs; the resolver's first buffer waits about
  2 ms for its fresh tables to be made resident (a reserve made resident during the bodies, like collect's, would
  hide it).
- After the front, the tables wait for every body's paths (15-21 ms of GPU, latency- and divergence-bound: one thread
  per body); body preparation needs their records only in its last step (2 ms), so the wait could move there (driver
  and check prep), and the side job (item nodes by token, then the flatten ahead, 15 ms on one thread) now ends only
  4-7 ms before collect: a faster chain makes it the front's end.
- Load (18 ms on 12 threads, CPU) and item round 0 (15 ms, the GPU busy with the early batch) did not change.

## The front, ninth round (2026-12-12)

Measured as in the eighth round (interleaved medians; load 6-14 from other agents, other processes using the GPU 37-95%,
and in some sets another agent holding the GPU lock for about 230 ms of every run, which inflates the fronts but not the
stages after them).

**Every body's paths waited for where they are used** (`prepare_world_tables`, `prepare_flat` / `resolve_flat`,
`Tables::add_body_records`; `CONCORDE_RECORDS_LATE=0` turns it off). The tables and body preparation need the records
only for the traits of block `use`s and for the last step of preparation; the driver now waits for them between the
flattening and that step. The bodies' GPU pass (15-21 ms) now ends about 10 ms before it is waited for, so it is off
the critical path for std hello (the body resolver's kernel redesign, item 3 of this round's list, would gain nothing
here until body preparation gets faster). Taking the bodies flattened ahead, then on the critical path, went 9.2 -> 5.2
ms (an Fx map and one vector), and the records' leaf index is built beside the block traits (2.2-2.9 -> 1.5 ms). Tables
19.5 -> 8.7 ms, build total 251.2 -> 244.5 (11 runs, load 7-8).

**Resolver reserve** (`concorde_resolve::reserve`): its 38 limit-sized tables made for an upper bound and made
resident right before the splice: the resolver's first command buffer waits 0.7-0.9 ms for the GPU instead of 1.9-2.0,
for 0.35-0.65 ms of allocation before the splice; resolve + header paths + collect 21.6 -> 20.6 ms (11 runs, load 13).

**Staging's derived bodies** (3.5 ms of 4-4.8): each text's symbols listed and looked up on the pool, the serial pass
only adds texts and new symbols; the lexer on up to 16 threads.

All of this round against 07e484f, 15 interleaved runs at load 6.2-6.4 with no other GPU lock holder: build total
235.7 -> 227.1 ms, front 114.1 -> 112.1, tables 18.1 -> 8.6, bodies prep 14.0 -> 14.4 (it now holds the wait), resolve
+ header paths + collect 19.9 -> 18.3, type check 35.5 -> 38.5 (it starts earlier, beside more of the param env
table's workers). A set of 15 with another agent holding the GPU lock: tables 18.4 -> 8.2, build total 478.4 -> 472.6.
Same executable, CONCORDE_BODY_HASH hashes and front digests; gates green (M1 30/30, M2 18/18, M3 9/9, oracle 10682 /
99.19% / 420, digest b2edfc6552e09ce2).

**The deferred and derived bodies' parse during the item rounds** (item 4), measured, not built. The first body
round's late pieces are 758k tokens in 23,283 pieces: 321k of deferred template bodies (13,487 pieces, 15,529 of the
16,890 deferred bodies exist after item round 0), 320k of derived bodies (2,995) and 117k of plain copies; the early
batch covers 29,853 pieces. Parsing the first two kinds on the GPU during item rounds 1.. (6.6 ms, GPU idle) would
leave about 117k late tokens (the late parse 9.5 -> about 3 ms), but planning the deferred bodies and generating and
lexing the derived ones then happens between item rounds (+5 ms on the driver thread: the expander is appended to by
the rounds, so it cannot run beside them), and it only pays (about -5 ms) if staging takes those plans and rows over
instead of making them again, and if the early tokens are checked against the staged ones before their nodes are taken.
Not done this round.

**`macro_rules!` on the GPU** (concorde-expand's `match.metal`, `plan.metal`, `write.metal`, `frag*.metal`,
`tables.metal`: one thread per invocation matching (a lockstep NFA over glued tokens), transcribing to a plan, then one
thread per plan op writing tokens; line-by-line ports of `matcher.rs`, `plan.rs`, `bindings.rs`, `frag/*.rs`, checked by
`tests/gpu_vs_cpu.rs`). They are not on the default path: the front calls `Expander::round` / `run` without a backend,
and since b46cd9b `GpuExpander::new` refuses to start without `CONCORDE_GPU_UNBOUNDED=1` (`exp_match` has no fuel,
`exp_plan` budgets 2^24 steps per job), so they were not run here. What they would replace, measured on the CPU (every
`plan_jobs` call of a std hello build, item rounds and body rounds): 13,624 invocations in 99 dependent waves, 3.9 ms of
wall and 20.9 ms of CPU summed. The waves are short and serial: the first holds 1,031 jobs (0.66 ms wall, 10.1 ms CPU,
the longest job 645 us for a 2,945-token argument), the next three 1,921 / 818 / 252 jobs (0.31 / 0.17 / 0.11 ms), the
body rounds' first 3,511 / 1,572 / 1,764 jobs (0.30 / 0.20 / 0.15 ms), and 80 of the 99 waves have under 70 jobs and
under 0.1 ms. On the GPU each wave pays a command buffer round trip (0.2 ms at least, about 1 ms with fresh buffers) and
a one-thread-per-job interpreter runs about 100 times slower per step than a CPU core (the branchy model: 500 ns per
step, against 3-5 ns per matcher step on the CPU), so the first wave's longest job alone would take tens of ms and the
typical wave's 5-30 us job 0.5-3 ms: well over the CPU's 3.9 ms in all. It does not win at this granularity, and the
rest of item expansion (parse of the outputs, derives, builtins, the serial merges) is not wide either: the CPU parser
does round 0's 1.4M output tokens in 4.5 ms on 12 cores, where the GPU parser, bound by its longest units, took 16 ms
for the early batch's bodies. What could fill the idle GPU in the front's CPU time is wide, wave-free work: the splice
(a tree re-numbering, 7-9 ms on 16 threads) and the bodies' late parse, not the expander's interpreters.

## The front, tenth round (2026-12-12)

**The deferred template bodies parsed beside staging** (`concorde-front/src/deferred.rs`, item 4 of the ninth round's
list). Staging is split (`Expander::plan_stage_part`, `plan_stage_rest`): the deferred bodies' plans exist before the
derived bodies are generated and lexed (3-4 ms of CPU), so the front writes their tokens from those plans into GPU
columns and commits their parse right then; `parse_staged` takes a piece's nodes from that batch when the staged tokens
are equal (kind, flags and symbols compared token by token) and parses the others with the late pieces. The plans are
made once (no second planning); the derived bodies cannot move this way (their lexing interns new symbols and adds text
in order, so doing it earlier would renumber them). What was learned: the late GPU parse is bound by its longest
units, not its tokens (5.8 ms for the 307k tokens left against 4.8 ms for all 531k), so the batch alone gained nothing;
with it the CPU twin takes the longest half of what is left (50%, was 30%) and the CPU twin plus the wait for the GPU
went 7.7 -> 3.8 ms. Front bodies 43.4 -> 41.5 ms (15 runs, load 9-10); another set: 39.9 (30%, no batch), 37.9 (40%, no
batch), 36.8 (batch, 50%) at load 8. The best share depends on how busy the GPU is (the user's jobs ran throughout).

**The splice in runs** (`splice/place.rs`): the old nodes whose subtree holds nothing the walk changes are marked
(`dirty`: dead, expanded, a body leaf with a body, an item, size 0, and their ancestors: 319k of 2.68M), the walk emits a
clean subtree as one run of old nodes and each file is walked once (656k rows, 230k of them runs standing for 2.08M of
the 2.51M nodes), then a pass writes the rows and runs in place. splice 8.3 -> 7.3 ms (15 runs, load 5-6): the walk 2.2 ->
1.7-2.0 ms, the writes 2.9 -> 2.6, the marking 0.5; ranks and the expansion table 1.3-1.6 ms before them.

**The splice on the GPU** (item 2), not built: this split is what it needs. The writes are now one pass over the nodes
reading their row (a node's row is a scan of row-start flags) and the old arena, with `cfg_attr`'s result for the 24k
`cfg_attr` attributes precomputed on the CPU: a wide kernel, about 80 MB written, which could be the first command
buffer of the resolve chain. Measured cost to remove: 2.6 ms of CPU writes, against about 1 ms of copying the rows
(23 MB) into a Metal buffer and well under 1 ms of GPU; the walk (1.7-2.0 ms) and the ranks (1.3-1.6) stay on the CPU.
The header pass's bound would then come from the walk (the type paths in runs under body leaves). Estimate -1.5 ms;
rule 0 applies (a CPU twin of the per-node pass in kernel shape, the branchy cost model, a GPU == twin test).

Gates green on this round's HEAD; same front digests, executable and CONCORDE_BODY_HASH hashes throughout.

## The front, eleventh round (2026-12-12)

**The side job's margin.** The front's side job (from the end of the splice to the end of collect) found the item nodes
by token (3-4 ms, one thread) and then flattened every body ahead (11-13 ms on the pool), one after the other, ending
3-7 ms before collect. The item nodes are now found on a thread of their own beside the flattening: the job ends about
9 ms before collect (traces), so the chain can get faster by that much before it waits for the job.

**The GPU splice write (not built; estimate revised).** After the tenth round the write pass is a gather, but the GPU
needs the walk's 656k rows (23.6 MB) in a Metal buffer, the `old` column (10 MB) back on the CPU for body preparation
(`World::merged_old`), and the header pass's bound before the chain is encoded (today counted over the written columns).
Costs per build: the rows copied into a buffer prefaulted during the bodies (about 0.3 ms on 16 threads), `old` written
on the CPU (about 0.5 ms), the bound from the walk (the type paths inside header runs under body leaves), and on the GPU
a mark of row starts, a scan and a per-node gather (2.5M threads, no loops: about 8 ms in the load model at worst, 0.5-1
ms measured-class) as the chain's first command buffer, which delays resolve by its GPU time. Against the 2.6 ms of CPU
writes that is about -1 to -1.5 ms. Needs `cfg_attr` attributes made splice points (rows) so runs are pure copies.

**The late pieces' split by unit length (not built).** The late GPU parse is bound by its longest units; the CPU
twin's share that balances it moved from 30% to 50% when the deferred bodies left the late set, and it moves again with
the user's GPU load (measured: 2.1 ms of GPU at 50%, 5.7 at 30%; the CPU twin 3.4 against 2.7 ms). A split by length
needs the GPU's cost per unit length under the current load; the early batch, parsed on the GPU during item round 0, is
the natural calibration (its GPU time is known before the late split), but no measured model maps a piece's length to its
deep units' GPU time yet.

## The front, twelfth round (2026-12-12, agent "front2")

Goal: the large items of the front (SPEED items 5 and 9, the load), measured first. The machine was shared all session
(load 4-19 from other agents' builds and tests, other processes' GPU use 30-73%, and at times another process holding
the GPU lock for about 200 ms of every run), so only interleaved medians are quoted, each with its load.

**The profile** (std hello, traced, load 5; ms on the driver thread; the trace adds about 10%):

| stage | wall | of it |
| --- | ---: | --- |
| load | 19.3 | 12 workers at 12-14 cores; the end is the four big `core_arch` files, which start at level 4 (about 11.9 ms) and take lex 2.4, delimiter trees 0.9, the walk on tokens 2.6 (serial on the owner), analyze 0.6 ms (`CONCORDE_LOAD_FILES=1`) |
| expander start + early batch | 4.7 | cfg and scan of the roots 3.1, the early batch's gather and commit 1.6 |
| item round 0 | 16.4 | macro_rules 6.5 (35 waves), builtins 0.9 (serial), derives 1.7, parse of the outputs 5.0 (of it 2.0 on the driver: copying the parse out, `iota`), link 0.7, cfg and scan 1.0 |
| item rounds 1.. | 6.9 | 70 small waves, each waking the pool up to three times |
| bodies | 41.9 | staging 8.3 (pieces 1.1 serial, derived bodies 3.6 with 1.7 serial), parse 8.8 (CPU twin 3.8, waits for the GPU 2.2, assembly 1.5), link 1.7, the macro rounds 18.1 (serial commits 5.4: builtins 3.0-3.3 and plan writes one call at a time; parses of outputs 7.2; link 1.6), nested body rounds 4.7 |
| splice | 8.8 | |
| chain | 21 | commits 3.6 on the driver (resolve's own and ty's buffers), then the GPU (resolve 2.6, header pass 3.9, collect 10.1); the CPU idles after the side job (it ends about 10 ms before collect) |

System time is about 30% of the driver thread's CPU time in the front's CPU stages (load 6.6 of 18.2 ms, round 0
5.7 of 15.3, bodies 13.0 of 38.2): page faults, and spinning and yielding at the barriers of short parallel jobs.
Parsing is the largest CPU piece of the critical path, about 18 ms: the CPU parser is an interpreter of the GPU's
grammar bytecode at 24 ns per token for item-level output (round 0: 33 ms of CPU for 1.4M tokens, well balanced) and
about 60 ns per token, 136 per node, for bodies; the body rounds' parses are bound by one long unit each (busy
1.47 ms on one worker against 0.85 on average; units are already claimed longest first).

**"One world, no copies" (item 5), measured.** The copies it was to remove are mostly gone or hidden: adapt takes the
loader's columns without a copy, the splice writes into prefaulted Metal buffers, and the 180 MB `TokBufs` copy runs
on worker threads during the splice (its wait after the splice is 0.2-0.3 ms). What is left is the background memory
work of the upper bounds during the expansion: prefaulting the splice's and the token stages' buffers and wiring the
type stage's tables (`make_resident`). Leaving it out (temporary switches, 11 interleaved runs, load 7-10) made item
expansion 0.5-0.9 ms and the bodies about 1 ms faster, but the splice 3.8 ms and collect 8.2 ms slower, so it stays.
The front's part of the estimate (-30 to -50 ms) is not there to take; its exit part is (below).

**Changed** (each byte-identical: front digest, `CONCORDE_BODY_HASH` hashes, executable; gates green):

1. **The bodies flattened ahead, taken on threads** (`prep::prepare_flat`, a24a125). The 54k bodies were taken one by
   one on the driver thread into a fresh vector and moved again into the batch (about 9 ms, much of it page faults):
   now taken (or flattened) on threads in blocks, and moved once into the batch's vector, which a helper thread
   faulted in meanwhile. flatten/take 10.2 -> 7.0 ms, bodies prep 16.0 -> 13.9 (11 runs, load 4). Bodies prep now
   waits about 2 ms for every body's paths (the GPU pass behind collect).
2. **The body rounds' commits** (9f959c0). Every builtin but the item-position ones records a `BuiltinPlan`
   (`EXPAND.md`), so a body round plans its builtins on the pool with the `macro_rules!` calls; the serial commit only
   begins expansions and applies effects in node order and places the outputs, written afterwards in parallel; the
   macro outputs' token pages are faulted in beside the parse (they lay past the staging room, so the parallel writes
   faulted them on one mapping). First body round 32.2 -> 30.5 ms, front bodies 36.3 -> 34.4 (11 runs, load 4-5);
   builtins 3.3 -> 1.0 ms, rules 4.5 -> 2.6.
3. **Parses read in place, item-round builtins planned, fewer pool wakes** (d38d6ee). `append_parsed` reads the CPU
   parser's columns where they are (round 0's parse glue 1.95 -> 0.71 ms on the driver); the item rounds' builtins go
   through the same plans; a body round plans rules and builtins in one pool job; `Expander::par` wakes the pool for
   64 jobs or more instead of 24 (round 0 and the rounds after it about 0.8 ms faster, `examples/expand_timing`, 11
   runs; 48 to 128 alike).
4. **The front's world freed beside codegen** (d857a26). Nothing reads it after lowering; it was forgotten and torn
   down with the process (the expander's columns, the corpus, the resolver's and the type stage's tables). Now a
   background thread drops all of it but the Metal context while codegen runs and trims what it put into the
   large-block cache. Resident Metal memory at the end 1,168 -> 595 MB; external wall minus the build total 27.2 ->
   20.0 ms, external wall 244.5 -> 237.4 (15 runs, load 6-8), codegen +0.4 ms. Split exactly (uptime clock around
   `posix_spawn` and the wait, `CONCORDE_EXIT_STAMP=1`, 13 interleaved runs, load 8): the kernel's teardown 24.4 ->
   16.4 ms; spawn to `main` 3.3 ms and the end of the stages to `exit` 0.05 ms unchanged.
5. **Staging's serial parts** (479e261): the staged leaves classified on the pool, the derived bodies' 320k token rows
   filled on the pool after the serial pass that adds their texts and interns their symbols, and the body root and
   expansion maps reserved instead of grown. Staging 9.1 -> 8.4 ms (11 runs, load 9), link roots 0.9 -> 0.55 ms.

**Altogether** (std hello, the round's base 2f9ccf7 against 479e261, 21 interleaved runs, load 10-12, other processes'
GPU use 60-70%; medians, minimums in brackets; ms):

| | before | after |
| --- | ---: | ---: |
| external wall | 288.4 (258.5) | 276.6 (252.8) |
| build total | 256.4 (230.7) | 252.3 (230.3) |
| front | 122.9 (111.4) | 117.5 (104.7) |
| item expansion | 27.5 | 25.0 |
| bodies | 41.3 | 37.7 |
| bodies prep (flatten/take) | 18.0 (10.5) | 15.9 (7.4) |
| codegen | 13.0 (11.1) | 14.4 (9.8) |
| external wall minus total (exit) | 32.0 | 24.3 |

Load, adapt, splice, resolve, header paths, collect, tables, check and lower are unchanged within the noise. Codegen's
median grew under this load (the world is freed beside it at background QoS; +0.4 ms at load 6-8).

**Tried and dropped** (measured, not kept):

- The load on 14 or 16 workers instead of 12: no change (`expand_timing`, 11 runs, load 9).
- The walk on tokens of a big file split at its parse pieces' cuts (each piece walked on any worker, falling back to
  the whole walk if a later piece found anything): used for all four big files, but the load did not end sooner
  (`bench_load ab`, 25 runs: 20.76 against 20.98 ms): helpers take pieces only between files, and at the load's end
  all 12 workers are busy, so the tail is throughput-bound, as `FORMAT.md` says.
- Unmapping the parser's recycled buffers after the splice instead of right after the bodies (where it runs beside the
  splice): splice 7.5 against 7.6 ms, no change.
- The token copies into the type stages' buffers moved out of the splice's window: they cost the splice about 1 ms
  (`CONCORDE_FRONT_SEQ=1`: splice 7.0 -> 6.0, but 2.2 ms of copies after it), so copying the 5.3M tokens that exist
  after item expansion during the bodies instead would gain under 1 ms; not done.
- Committing every body's counting pass after collect instead of first (its CPU preparation, 0.9 ms, delays the
  resolver's command buffer): resolve + header paths + collect 20.4 against 20.6 ms, no gain (the counting pass
  competes with the chain on the GPU either way).

**What is left, by size:**

- The chain (about 20 ms) is GPU-bound and other agents' (resolve, collect); the CPU idles for about 10 ms after the
  side job, and nothing after the front can run before collect's results.
- Parsing (about 18 ms of the critical path) is the CPU interpreter; a faster interpreter, or a native CPU parser with
  the same arena, is the lever there (and for the load's 23 ms of parse CPU).
- The body rounds: the derived bodies' serial pass (texts and new symbols, about 1 ms), the small macro waves' fixed
  costs (about 0.3 ms each, 10 of them), the nested body rounds (4.5 ms), and the deferred bodies' GPU batch, which the
  parse step waits for 1-1.5 ms when the user's jobs share the GPU.
- The load (18-19 ms): the discovery chain to level 4 (11.6-11.9 ms) and then throughput-bound.
- The exit: teardown 16.4 ms; small-block chunks (411 MB) and lowering's module (558 MB, read by codegen to the end)
  are most of what is resident at the end.

## The CPU parser's headroom (2026-12-12, agent "front2", measured only)

`concorde-front/examples/parse_cache.rs` writes the std graph's tokens, as the CPU loader lexes them, in
`cpu_bench`'s cache format (its own `make-cache` needs the gated GPU lexer); `cpu_bench profile FILE [--bodies]` then
measures the CPU parser on one thread with no Metal device. Std graph, 3.73M tokens, 1,038 files, load 5-6:

| | one thread |
| --- | --- |
| header parse, all phases | 30.4-33.6 ms: 8.2-9.0 ns per token (classify 3.7-3.9, parse 20.5-22.4, scans 1.8-2.0, relocate 3.2-3.9) |
| of it the interpreter (units) | 16.6-18.3 ms for 5.84M instructions: 2.84-3.13 ns per instruction, 1.57 instructions per token, 8.1 per node |
| every body (3 passes, 907k nodes) | 72.6-79 ms: pass 1 parse 26.1 ms (about 3.2 ns per instruction, 8.4M instructions in all, 9 per node), but relocation 12.6 + 12.8 + 11.6 ms and scans 7.5 ms: each body pass relocates the whole arena again, also when it adds 21 units |
| built with `-C target-cpu=native` | no change (3.10 against 3.12 ns per instruction) |

At about 12 cycles per instruction the interpreter's dispatch is not the outlier; the opcodes are high-level (IfN,
Switch, Call/Ret, If take 57% of header instructions). In the front, the parse phase proper is about 7 ms of the
about 18 ms the parse calls take on the critical path (round 0 2.1, the body rounds' outputs about 3.0, the late CPU
twin 0.8, the nested rounds 0.6, rounds 1.. 0.4, from `CONCORDE_CPU_MARKS=1`); the rest is per call and per pass:
classification of every token, the scans, relocation of everything after every pass, the body table, about ten
barriers per pass, allocation, and the glue. So, in order of payoff per risk: (1) relocate once per call instead of
after every pass (the body passes would then only append records); (2) fewer barriers for small calls (run small passes
on the calling thread end to end); (3) only then the interpreter (a 1.5x faster dispatch would take about 2.3 ms off
the front); (4) a native parser producing the same arena (perhaps 3-5x on those 7 ms, the largest risk: exact arenas
and diagnostics, with the bytecode interpreter kept as the GPU's twin).

## The CPU parser's calls (2026-12-12, agent "parse")

Goal: the front's CPU parse calls faster, same results. Measured on the calls themselves first:
`CONCORDE_PARSE_CAPTURE=DIR concorde build hello.rs` writes the input of every `CpuParser` call of a build (36 for std
hello: round 0's 1.4M tokens, the item rounds, the body rounds' macro outputs, the late pieces' CPU twin, the nested
rounds; 8 run on the 18-thread pool, 28 on one thread), and `concorde-syntax/examples/cpu_calls.rs bench DIR` replays
them with the front's memory handling (round 0 prefaulted, buffers recycled after it), no GPU.

**Where the time went** (marks per call, `CONCORDE_CPU_MARKS=1`, now one line per call with every job's marks):

- The parse phase did not scale: the seeds of a header pass (the files, or a round's thousands of macro-output pieces,
  36 tokens on average) were claimed one at a time from the unit queue, a compare-and-swap on one cache line per
  piece. Round 2's pieces (262k tokens, 7,334 pieces): 2.7 ms on one thread, 1.3-1.5 ms on 6, 12 or 18 (busy time
  per worker); round 0: 10.5 ms on one, 3.4-3.8 ms on 12-18.
- Every body pass relocated the whole arena and swept it twice for the next body table (one thread, all std bodies:
  81.8 ms, of it relocation three times). In the front the body passes are small (4-410 bodies) but each paid the
  relocation of everything (0.2-1.4 ms on 18 threads), a pool wake-up (about 70-90 us before the first barrier on
  18 threads, `Pool::broadcast` unparks the workers one by one) and ten barriers.
- Small calls are fixed costs: about 25 us for a call of under 100 tokens (20-odd buffer mappings, the stack).

**Changed** (each step: digests of all captured calls, all of rust-src (CPU lexer, all files at once and each alone,
with all bodies) and 3,000 soup corpora (valid, damaged, some with capacities small enough to force reruns) identical
to main's build, `examples/cpu_calls.rs digest*`; front digest, `CONCORDE_BODY_HASH` hashes and the std hello
executable identical; gates green; the CPU-vs-GPU tests pass):

1. **One relocation per call** (3693016). A call (`parse`, the new `parse_deep` = `parse` + `parse_all_bodies`,
   `parse_bodies`, `parse_all_bodies`) runs its passes over one record pool and one array of per-token node counts and
   makes the arena once. A pass finds the next pass's body leaves on the pool, as `syn_deep_queue` does on the GPU:
   among its own records and its seeds, a body record whose subtree by the relocation's formula is the record alone
   (a range sum of the counts that stops at the first child). Body passes under 16k tokens and arenas under 16k
   records run on the calling thread; the final body table is merged from per-worker sorted runs while the records are
   relocated. The seeds are claimed in chunks of about an eighth of a worker's share of the tokens
   (`UnitQueue::set_chunks`; spawned units 32 at a time instead of 8): round 2's parse phase 1.3-1.5 -> 0.4 ms,
   round 0's 3.8 -> 1.0-1.7 ms. One thread, all std bodies: 81.8 -> 43.2 ms.
2. **A file classified by the worker that runs it** (ae543a6): no classification phase and barrier before the parse;
   a file's token range is found by galloping from an interpolated guess.
3. **The header pass's job makes the arena** when the call ends there (60a6cdb): `parse` always, `parse_deep` when no
   body leaf is left, so those calls wake the pool once.

The front's `Syn` and `frags::cpu_parse_frags` call `parse_deep`. Captured calls, sum of all 36 per build (medians of
7, interleaved, load 5-12): main 15.6-16.8 ms, this branch 9.7-12.3 ms. In builds (three traced runs, load 8): the 8
pool calls 6.8-7.3 ms of wall in all (parse phases 3.5-3.8, relocation 0.9, the arena's wake-up 0.6), the 28
single-thread calls 1.8-2.1 ms.

Std hello, main (bc46f94) against this branch, 15 interleaved runs, load 7.7-9.0, other processes' GPU use 37-80%
(medians, minimums in brackets; ms):

| | main | branch |
| --- | ---: | ---: |
| external wall | 254.1 (239.8) | 248.3 (235.7) |
| build total | 232.9 (219.1) | 226.8 (214.9) |
| front | 115.0 (107.0) | 110.5 (104.3) |
| item expansion | 25.5 (22.6) | 24.4 (22.3) |
| bodies | 35.4 (33.3) | 31.9 (30.1) |

The other front stages and everything after the front are unchanged within the noise.

**Tried and dropped:**

- One broadcast per call with the workers waiting between its jobs (`crew.rs`, worker 0 driving): it saved the
  arena's wake-up (scan sums 60-90 -> 15-30 us) but the waiting workers spun and yielded through the inline passes,
  and the calls were not faster (11 interleaved bench sets: median of medians -5%, median of minimums +1%).
- Unchecked stack accesses in the interpreter's frames: no change (3.0-3.2 ns per instruction either way).

**Open:**

- The late pieces' CPU share (`early.rs`, `CPU_SHARE_DEFERRED`, 50%) was tuned for the slower twin. All late
  pieces on the CPU (`CONCORDE_LATE_CPU=100`) measured bodies 29.5 -> 28.6 ms (15 interleaved runs, load 8.5, the
  user's GPU jobs at about 75%); 50 against 75 was inconclusive at load 11. Not changed here (the front's constant, and
  the best share moves with the GPU's load).
- What is left of the parse calls is mostly the interpreter itself (about 3 ns, 12 cycles per instruction; 3.5-3.8 ms
  of parse phases on the pool and about 1 ms on one thread per build), then the pool's wake-up per job (unparking 17
  workers one by one: 66 us median until all run, 29 us for 8 workers) and the small calls' mappings.

## Speed round two (2026-12-12, agent "speed2")

**Measuring while other processes hold the GPU lock.** Two tests/ui sweeps and other agents' gates ran all session
(load 10-18, other processes' GPU use 40-90%), and every build waited for the cross-process GPU lock. The wait sits
in one place, the front's `ctx` (`MetalContext::empty`, after the load), and the process holds the lock from then to
its exit, so the stages after it are not affected by the wait (they are by the CPU load). So the numbers below are
the `--timings` stages and `total - ctx` / `wall - ctx`, interleaved medians (minimums in brackets), with every run
kept (`.worktrees/speed2-scratch/bench.py`; `BENCH_STRICT=1` drops locked runs, which left none).

**Re-measured, and a regression.** Today's main against the last speed round's numbers: the tables took 27.5 ms, not
8.6. A trace put 16.8 ms of it in one uninstrumented function on the critical path: the stability facts
(`facts_build::stability`, afe70a8: `#[unstable]` inherent methods and each crate's `#![feature]`s, read from the tokens
around every inherent method), which allocated a `String` per attribute token and called `contents()` on two Metal
buffers per token. Everything else matched the last numbers within the noise: main against d9bb548 (the checkfast
merge, 11 locked runs) and the expansion alone on the CPU against 8e4bb56 (`expand_timing`, 11 runs: round 0 24.4 /
22.7 ms, macro_rules 7.8 / 6.3, with 2.5% more expansions since) differ less than their spread at load 16-18.

**Changed** (each with the gates green, the same executable and `CONCORDE_BODY_HASH` hashes):

1. **The stability facts** (45dc5a1): token bytes from slices taken once, no `String` per token, on a thread of their
   own beside the facts (`Stability`): 16.8 -> 2 ms, off the critical path. Tables 27.5 -> 10.5 ms.
2. **Every body's paths split** (a23f479, `concorde_resolve::chained::BodySplit`). With the tables fast, body
   preparation waited 6-7 ms for every body's paths: one GPU thread per body behind collect, 21.6 ms of GPU time, bound
   by its longest walks (the CPU twin does all of them in 8.2 ms on 16 threads, 11 on 8, at load 16). Now the largest
   bodies, half of the body nodes (`CONCORDE_BODY_PATHS_CPU`, default 50), go to the twin on the driver thread's helpers
   right after the header pass, while the GPU runs collect and the CPU idles (2.3-3.3 ms against collect's 7-10), and
   the GPU pass gets the rest: 7.2 ms of GPU, done during the tables. The records are merged in body order on threads
   (`tests/chain.rs` compares them with `resolve_bodies` on the GPU). Body preparation also picks its bodies on threads,
   stages only the leaves the front did not parse (none in a build: 1.2-4 ms of a pool job over 54k leaves that each
   returned at once, competing with the param env workers) and indexes leaves for diagnostics only when there are new
   ones. Bodies prep 14.9 -> 10.8 ms.
3. **Records beside the tables** (5979717): the driver fetches every body's paths while the tables' solver world and
   serial tail run on a thread of their own (`prepare_world_tables_beside`), and the block traits and the leaf index
   are added beside the body preparation (`Tables::add_body_records_beside`): bodies prep 13.8 -> 11.5 ms (13 runs,
   load 15-17). `CONCORDE_RECORDS_LATE=wait` keeps the old order.
4. **The split's floor by a count per size** (b1bd517): the sort of 54k sizes before the resolver's
   first command buffer (0.3-0.5 ms) became a histogram.

**Altogether**, main (e719106) against this branch, 21 interleaved runs each, load 16.3-17.8, every run waited for the
lock (ms):

| | main | this round |
| --- | ---: | ---: |
| total - ctx | 266.7 (247.5) | 245.8 (227.1) |
| wall - ctx | 279.4 (259.2) | 258.1 (240.5) |
| front: load | 24.7 | 25.4 |
| front: expand | 40.7 | 41.2 |
| front: bodies | 39.6 | 38.1 |
| front: splice | 8.2 | 8.2 |
| front: resolve + header paths + collect | 21.1 | 22.4 |
| tables | 27.4 | 10.9 |
| bodies prep | 13.0 | 8.9 |
| type check | 32.8 | 33.7 |
| lower | 34.9 | 35.1 |
| codegen + link + sign | 7.2 | 7.2 |
| exit (wall - total) | 13.5 | 13.4 |

A first set of 21 at load 12.7-14 (before step 3): total - ctx 270.7 -> 246.7. The chain's sum moved +1.3 ms in one
set and +0.2 in the other (the twin's time is inside `header paths` now, collect's wait shorter by as much).

**Tried and dropped:**

- The body counting pass committed after collect's command buffers (its 0.8-1.5 ms of preparation delays the
  resolver's first one): Metal then started it only after collect, `body_paths_begin` waited for it on the driver
  thread, and the twin ran after collect: resolve -1.4 ms, header paths + collect +2 ms, no gain.
- The body roots looked up beside the flattening instead of in the serial "collect flat bodies" pass: no measurable
  change (the pass is the moves of the bodies, not the lookups).
- The late pieces' CPU share (`CONCORDE_LATE_CPU`) 50 / 75 / 100: front bodies 38.3 / 35.5 / 36.6 ms (9 runs, load
  13-14, the GPU 58-85% busy with other processes): within the noise, left at 50.

**What bounds the build now** (the traces of this round; quiet-machine figures from the rounds before):

- The front, about 105-135 ms: the load (19-25 ms, 12 workers, CPU-bound), item expansion (25-40, waves of
  `macro_rules!` at 2-6 cores), the body step (32-40), the splice (8) and the chain (about 20: commits 3-4 ms, then GPU
  resolve 4, header pass 3, collect 7-10). The CPU idles in the chain except for the side job and now the twin.
- After the front, all CPU: tables 9-10 (solver world 5 beside the facts, serial tail 4.5: anonymous consts 2, method
  indices 1), bodies prep 9-11 (the take of the flattened bodies and the records, beside 16 param env workers), the
  check 32-34 and lowering 35 (both CPU-bound on 16 threads, 450 and 360 ms of work), codegen 6-7, exit 13.
- Under this load every parallel stage gets 10-15 cores; on a quiet machine the same build is about 25 ms faster.

## Speed round three (2026-12-12, agent "speed3")

Measured as in round two (`total - ctx`, interleaved medians, every run kept; `.worktrees/speed3-scratch/bench.py`),
under load all session (12-20 from a tests/ui sweep and other agents' builds, other processes' GPU use 20-80%, and in
the earlier sets another process holding the GPU lock for 0.6-0.9 s of every run).

**The pool's threads ran at the utility class all build long.** `concorde_cpu::Pool` starts its workers at `Utility`
so that busy workers do not delay the Metal device's creation (`qos.rs`); `Pool::set_qos` was there to raise them once
the device is up, but nothing called it. So the expander's pool (the shared one, also codegen's), the item parser's,
the derive and staging lexers' and the loader's workers ran at `Utility` while the driver and the check and lowering
threads ran at `Default`: under load the scheduler gives their cores to other processes' threads first. Traces showed
it as pool jobs whose workers sat in their share with a tenth of its wall in CPU time.

- **Raised once the device is up** (3f620ce): the front puts the shared pool and the item parser's pool at
  `UserInitiated` after its context (`Pool::set_qos_others`; the calling thread keeps its class). Default, initiated and
  interactive measured alike (11 runs each, load 14-18: total - ctx 217.2, 217.0, 214.9 against 228.8 at utility).
- **The boot noted done** (a719df0): `concorde_gpu::boot` notes it when the libraries registered at start are built
  (`concorde_cpu::note_boot_done`); pools made from then on start at `UserInitiated` (`concorde_cpu::after_boot`, the
  default of `PoolConfig::qos`), and the loader's workers go up at their next file. `CONCORDE_POOL_QOS=utility` keeps
  everything at utility. Against everything at utility (11 runs, load 18-20): the load 23.7 -> 21.9 ms, item expansion
  30.5 -> 26.4, the body step 37.0 -> 29.3, codegen 6.6 -> 5.3, total - ctx 227.2 -> 203.5.

**Claimed pool jobs** (7ef05da, 46892ea, ce86ff7). A broadcast returns when every worker has run its share, and the last
workers start 60-70 us after it on a quiet machine, much later under load: with a span around the broadcaster's wait,
the front's callers waited 7.3 ms after their own share, 4.4 ms of it for workers that started only after the others
were done (load 13). `Pool::run_claimed` is for jobs whose threads take their work from a shared queue (every job of the
expander and of the front but the parser's, which use barriers): the job is closed when the calling thread's share
returns, workers that start later skip it, and the call waits only for the workers inside it (a counter in the job's
entry word, tagged with its generation, so a worker that wakes after the next job started never enters the old one).
Body preparation's and the tables' parallel helpers (`prep::par_map`, `par_blocks`, `par_map_mut`, the move of the taken
bodies) spawned 16 scoped threads per call (15-30 us each to start); they run on the shared pool now. With the take on
the pool (2.2 ms of 17 threads' real work), the one thread that faults in the batch's vector (22 MB) became the end of
the take's scope; it is four threads now: the take 4.5 -> 2.4-2.7 ms (traces, load 15).

**Tables** (8759fb4, 9be0a0f). The solver world's per-def facts and its lang-item scan in six pieces on threads (one
thread took 3-5 ms, much of it the page faults of the fresh columns); the method indices made from the dump on threads
of their own beside the solver world (`facts_build::method_indices`, in four shards by parent: the same impl records and
associated items `World::build` reads; `CONCORDE_METHODS_CHECK=1` compares them with the old path's), 1 ms off the
serial tail; the facts' `has_self` walks in pieces and the three site scans on threads of their own (one after the other
they ended after the facts); the body sources (`BodySrc`: the parsers and the item nodes by token) made on the driver
thread before it fetches every body's paths (the GPU's share still runs then) and without the records' leaf index, which
body preparation made again beside itself. Each side thread has a span now (`prepare_world: .. (beside)`). In the last
traces the tables' thread and the driver's fetch of every body's paths end within 0.1 ms of each other: the tables are
bound by that GPU pass (5.4-6.4 ms of fetch) and the facts thread (4.2 ms, contended: about 35 threads run in this
window). Tables 9.9 -> 8.4 ms (11 runs, load 12-16) with the first commit.

**Item rounds** (3bd6969, 4f336f6). Builtins are planned in blocks of 8 instead of 64 (round 0's few hundred builtins
were on four threads, 0.5 ms each); `include!`d files and other texts under 64 KiB are lexed on the calling thread
(`Expander::lexer_for`): the four-thread derive lexer's pool job took 0.1-1 ms each under load for microseconds of
lexing, seven of them 2.8 ms of item round 0's builtins.

**Tried and dropped:**

- The driver thread (and so the check's and lowering's threads, which inherit its class) at user-initiated too: no
  change (total - ctx 205.0 either way, 11 runs, load 11-14); they run at `Default`, which other processes' threads do
  not preempt the way they preempt `Utility`.
- The loader raised when the device exists instead of when the boot's libraries are built: the load 20.8 against
  21.9 ms (11 runs, load 18-20), within the noise, and the libraries' pipelines are made by threads at `Default`
  that user-initiated workers would delay; left at the builds.
- The `macro_rules!` waves fused (the write and the scan for chained calls in one pool job): with claimed jobs a
  broadcast costs the caller little more than its unparks; not built.
- The body roots looked up beside the take: speed2 measured no change (the collect pass is the moves).

**The item rounds alone** (`examples/expand_timing`, the CPU only; the harness's loader stays at utility, so its load
is 60-70 ms under this load). Main against this round, 21 interleaved runs, load 15-16: the expander's start 2.9 ->
1.9 ms, round 0 23.3 -> 15.1 (rules 6.5 -> 4.3, derives 2.7 -> 2.2, the parse of the outputs 8.1 -> 2.9, cfg and scan
2.8 -> 2.0), rounds 1.. 9.1 -> 6.5. Before and after the small texts' lexer (21 runs, load 14-16): rounds 1.. 6.8 ->
5.5. The same expansions, tokens, nodes and digest.

**Altogether**, main (8d83753) against this round (ce86ff7), interleaved medians (ms; minimums in brackets). How
much the round gains depends on what else runs: with another agent's GPU job holding the lock (and its CPU threads
busy at `Default`) the pools at utility lost most of their cores; in the later sets nothing held the lock and the
other load let them run.

| | main, lock held (11 runs, load 11-14) | this round | main, no lock (21, load 14-16) | this round | main, no lock (21, load 13-14) | this round |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| total - ctx | 237.8 (219.8) | 205.0 (198.6) | 208.0 (202.2) | 202.0 (194.4) | 195.3 (192.4) | 191.5 (188.7) |
| wall - ctx | 248.5 (233.4) | 217.5 (211.0) | 222.0 (213.9) | 215.3 (208.9) | 207.6 (204.5) | 203.8 (200.7) |
| front: load | 29.9 | 22.2 | 19.2 | 19.4 | 18.3 | 18.7 |
| front: expand | 34.9 | 26.1 | 22.5 | 20.8 | 20.1 | 19.7 |
| front: bodies | 39.2 | 29.5 | 30.8 | 29.6 | 29.2 | 28.6 |
| front: splice | 8.0 | 7.0 | 7.4 | 7.2 | 7.0 | 7.1 |
| front: resolve + header paths + collect | 20.6 | 21.2 | 22.2 | 21.8 | 21.6 | 21.8 |
| tables | 9.9 | 8.2 | 10.5 | 7.8 | 10.0 | 7.4 |
| bodies prep | 8.3 | 8.1 | 8.9 | 8.8 | 8.3 | 7.8 |
| type check | 31.4 | 31.8 | 34.1 | 33.9 | 32.1 | 32.2 |
| lower | 35.1 | 35.2 | 37.2 | 37.5 | 36.3 | 35.7 |
| codegen + link + sign | 13.1 | 5.4 | 6.2 | 5.8 | 5.5 | 5.2 |
| exit (wall - total) | 12.2 | 13.1 | 12.9 | 13.7 | 12.1 | 12.3 |

The first set is from before the small texts' lexer, the tables' follow-up and the take's faults on four threads.

Behavior: gates green after each step (M1-M8,
hello identical also on 4 threads, flat 0 different, oracle 10,724 / 99.44% / 139, kernels), the same executable and
front digest (0f9c5385230c4ca0) throughout. One M8 run crashed in the boot helper's `dlopen` of the AGX driver bundle
at process start (`boot::helpers`, before any of this round's code runs) and passed on the rerun.

**What bounds the build now** (the last set, load 13-14): the front about 99 ms (load 19, item expansion 20, the body
step 29, the splice 7, the chain 22), then tables 7.4, bodies prep 8, the check 32 and lowering 36 (both CPU-bound at
`Default` on 16 threads; raising them changed nothing), codegen 5.2 and the exit 12: std hello at 192 ms of build and
204 ms of wall. Under competition at `Default` the QoS fix is most of the round; without it the claimed jobs, the
tables and the lexer give 4-6 ms. Not measured on a quiet machine (there was none this session).

**Next, by what the traces show:**

- Pools whose jobs use barriers (the CPU parser's, the four- and sixteen-thread lexers') still wait for every worker
  at every barrier; under load one descheduled worker stalls the others (a lexer job of 1 ms with 30 us of CPU per
  thread in item round 0). Claimed phases, or one thread for small inputs, as done here for the small texts.
- The loader runs at utility until the boot's libraries are built: under load that was 41 ms into the process, so
  most of the load. Whether raising it when the device exists delays the libraries needs a quiet machine.
- The tables are bound by the GPU's share of every body's paths (5.4-6.4 ms of fetch) and the facts thread (4 ms of
  serial map inserts).
- Item rounds: seven rounds of fixed costs (derives, a parser call, cfg and scan; 0.9 ms each), and round 0's first
  waves at 0.5-1 ms each with the parser buffers' prefault thread faulting beside them.

## Speed round four (2026-12-12, agent "speed4")

Measured under heavy load all session (load 17-23 from other agents' builds and sweeps; every build waited 0.3-0.6 s
for another process's GPU lock, which `total - ctx` leaves out; the disk was full for a while). Interleaved runs,
medians (minimums in brackets), every run kept (`.worktrees/speed4-scratch/bench.py`, now also with trace-derived CPU
sums, `--trace`).

**Tools added.** `CONCORDE_LOWER_REPEAT=N` lowers everything N times from copies of its inputs before the real
lowering and prints each run's wall, process CPU and a hash of the merged module (the lowering twin of
`CONCORDE_CHECK_REPEAT`; a run leaks a few hundred MB, which the process's end takes back). `CONCORDE_LOWER_PROF=1`
prints exclusive and inclusive time per kind of lowering work summed over the shards (`concorde_lower::prof`, on the
solver's span stack, so the solver's own spans appear too; about 40 ns per span when on, one relaxed load when off).
Lowering's start has trace spans per step.

**Where lowering's CPU goes.** The profile is flat (16 shards, 485 ms instrumented): calls' own work 12%, per-function
setup and the rest of `lower_key` 11%, adjustments 10%, uncached substitution and normalization (`Cx::mono`) 9%,
uncached layouts 6%, paths (mostly consts) 5%, blocks 5%, `Fx::finish` 4%, the solver's driven roots 4%; nothing
else above 3%. What changes with the shard count (the repeat harness, load 20): 2 shards 170 ms wall and 350 ms of
process CPU, 6 shards 74 / 419, 12 shards 46 / 475-491, 16 shards 42 / 527. Per call, everything costs 45-60% more on
16 shards than on 2 (calls' own work 293 -> 461 ns, layout misses 645 -> 968 ns, `body_of` 76 -> 134 ns): the 12
slower cores, shared caches and the other processes. Work done twice across shards is a smaller part: layout misses
18.9k -> 28.7k, driven solver roots 16.8k -> 24.2k (about 15 ms of CPU), and the shards' system time 7 -> 41 ms.

**Tried and dropped** (each measured, none moved the numbers):

- A shard-wide memo of `Cx::mono` by type and interned arguments: uncached calls 323k -> 118k, but lowering alone
  (32 runs each, load 17-20) 42.76 -> 42.99 ms wall, 536 -> 536 ms CPU. The profile's span cost had made the small
  categories look large; string copies on calls (`Cx::path`, `Cx::name_of`) likewise.
- Lowering's start (1.6-5.8 ms) is mostly the thread-locals' first const evaluation (1.8-2.6 ms: lowering
  `LOCAL_PANIC_COUNT`'s initializer, the base context's first function, with 0.6-0.9 ms of system time). Its scratch
  module and interpreter stack made ahead during the check did not change it.
- The CPU parser's jobs as claimed phases (`Pool::broadcast_claimed` with a gate that waits only for the workers that
  entered the job, so a worker that never starts holds nothing up; tested against `cpu_deep`): item expansion 26.8 ->
  26.3 ms, the body step 31.1 -> 31.3, total - ctx 221.0 -> 220.8 (21 runs each, load 20-23). Calls under 24k tokens
  already run on the calling thread (`SMALL_PARSE`); the calls on 18 threads are 10 per build, 0.25-3.3 ms each. Kept
  as a patch only (`speed4-scratch/gates.patch`).
- `-Ctarget-cpu=native` (apple-m5) on top of the profile-guided build: lowering 38.11 -> 37.98 ms, the check 28.27 ->
  28.16; LLVM's hot/cold splitting: 36.80 -> 36.73. Not used.

**Changed:**

1. **Profile-guided builds** (`crates/concorde-driver/tools/pgo.sh`): an instrumented compiler trained on std hello
   (twice), a `--test` build and an M4 program, then built with `-Cprofile-use` (3 minutes; rustup's `llvm-tools`). The
   same executables (std hello byte-identical). The check alone 33.48 -> 30.09 ms (CPU 481 -> 437, 24 runs each),
   lowering alone 41.29 -> 37.97 (CPU 525 -> 479), and whole builds (21 each, load 21-23): total - ctx 219.3 (212.1)
   -> 211.6 (198.5), the check 33.6 -> 31.1, lowering 39.8 -> 38.5, tables 11.7 -> 10.5, bodies prep 8.5 -> 7.9, item
   expansion 21.6 -> 20.5. The plain `cargo build --release` is unchanged; making the profile the default (a profile
   in the repository and `-Cprofile-use` in `.cargo/config.toml`, retrained after large merges) is the lead's call.
2. **The replay beside the merge**: what `main` reaches is replayed from the shards' logs on a thread of its own as soon
   as the merge has placed the functions, beside the copy of the ops and the data layout (`merge::merge`'s `beside`),
   instead of after them: 0.4-0.7 ms off lowering's serial tail.
3. **Lowering's module made beside the check** (the driver thread is idle there once the signature consts are
   prepared): module alloc 0.1-0.3 -> 0 ms.

**Altogether**, main (3f755bb) against this branch built plainly and with `pgo.sh`, interleaved, 21 runs each, load
17-20, every run waited for another process's GPU lock (ms; minimums in brackets):

| | main | branch | branch, profile-guided |
| --- | ---: | ---: | ---: |
| total - ctx | 217.1 (211.0) | 218.9 (211.3) | 206.5 (201.9) |
| wall - ctx | 230.1 (223.9) | 231.8 (223.0) | 220.1 (214.2) |
| front: load | 24.8 | 25.4 | 24.4 |
| front: expand | 26.0 | 27.1 | 25.3 |
| front: bodies | 31.7 | 31.7 | 31.4 |
| tables | 11.8 | 11.8 | 10.5 |
| bodies prep | 8.6 | 8.5 | 7.5 |
| type check | 32.3 | 32.1 | 29.6 |
| lower | 39.7 | 39.0 | 36.1 |
| of which what main reaches (after the merge) | 0.40 | 0.01 | 0.01 |
| codegen + link + sign | 4.9 | 5.0 | 4.5 |
| exit (wall - total) | 12.7 | 12.1 | 13.6 |

The plain branch is within the noise of main (lowering -0.7 ms, the front's expansion +1.1 in this set); the
profile-guided build is 10.6 ms (5%) faster, mostly in the check, lowering and the tables.

**Lowering's serial tail** (one trace, after the shards end; about 7 ms with 1-3 cores busy): the shards' keys 0.45 (in
parallel), the claims' order and rodata 0.5, the merge's places 0.4, data and ops 1.9-2.3 (bound by the data layout on
one thread, 1.3-1.6 ms, while the copy threads wait 0.9 ms for it), the entry wrapper and names 0.3, what the
executable keeps 0.75-0.8, the symbols of what it keeps 1.4 (on the pool, one shard's interner per job). The strip plan
and the symbols need the merged module and the entry wrapper; the data layout's dedup by content is serial. Each is
under 2 ms.

**The GPU, stage by stage, against today's measured costs:**

- The check (31-33 ms on 16 threads, 440-490 ms of CPU, flat): the lockstep GPU rounds lost to their 0.25-0.55 ms
  round trips (up to 29 rounds per chunk), and a branchy GPU step costs about 500 ns. Only a fully resident round
  (unify, decide, apply, the solver's root cache, method probes and calls on the GPU, `TYPES.md`) could win; that is a
  rewrite of the checker, not a kernel.
- Lowering (36-40 ms): emission on the GPU (`CONCORDE_FLAT=gpu`) is built and does not win: emission is 10-15% of
  lowering, the world queries the CPU walk makes (layouts, instances, consts) are the rest.
- Code generation (5 ms): the GPU back end's 2.2-2.7 ms of GPU time is lost to the 16 ms of making the merged module's
  512 MB of buffers resident; with buffers sized to the module (40 MB of ops) the whole call would still be about 8 ms
  (encode, wall, touching the written pages) against the twin's 5.
- The front already parses, resolves and collects on the GPU; the CPU's share there is expansion and the CPU parser,
  both bound by dependent rounds.

So no stage has a GPU kernel that clearly wins at today's costs, and none was built. The GPU is idle from the end of
the front to the end of the build (about 75 ms); what could use it is work that does not depend on the check's results.

**Next, by what the measurements show:**

- Make the profile-guided build the one that is measured and shipped (above); retrain it after large merges.
- Lowering's work done twice across shards (layouts, solver roots: about 15 ms of CPU, 1 ms of wall) and the shards'
  system time (41 ms of CPU: their modules' and caches' first-touch faults).
- The thread-locals' first const evaluation at lowering's start (1.8-2.6 ms on the critical path).
- The merge's data layout on several threads (1.3-1.6 ms, serial).

## Speed round five (2026-12-13, agent "speed5")

Measured as in rounds two to four (interleaved runs, medians with minimums in brackets, every run kept, the GPU lock's
waits left out: `total - ctx`, or only the stages after the front), under load 7-40 from other agents' builds and gate
runs (other processes' GPU use 40-80%; most runs waited for another process's GPU lock). `tools/critpath.py` prints the
windows after the front from traces (`CONCORDE_TRACE`), with the cores busy in each. A real program besides std hello:
the cargo corpus's c30_serde_json, built by Cargo's final `concorde` invocation of the program (its libraries' manifests
made by Cargo once).

**The critical path after the front, re-measured** (std hello at main b1495c1, 7 traced runs, load 11; ms):

| window | median | cores busy |
| --- | ---: | ---: |
| the chain (resolve, header paths, collect) | 25.4 | 5.1 |
| collect's end .. the tables' end | 15.8 | 4.3 |
| of it the tables' serial tail (one thread) | 8.5 | 2.0 |
| bodies prep | 11.9 | 11.0 |
| type check | 40.5 | 13.8 |
| the last chunk checked .. the shards' start | 4.7 | 3.3 |
| the shards | 40.8 | 12.7 |
| the shards' end .. lowering's end (merge, strip plan, symbols) | 7.6 | 5.3 |
| codegen | 6.1 | 10.3 |

About 32 of the 125 ms after collect ran at 3-6 of 18 cores: the tables' serial tail, the gap from the check to
lowering, lowering's tail and codegen. The GPU is idle from the end of every body's paths (a few ms after collect) to
the exit: 85 ms in those traces.

**The tables' serial tail** (d9998e9). `synth_splat` (`#[rustc_splat]` inputs, `feature(splat)`, which core enables)
walked every fn of core and allocated child lists at three levels per fn: 4.2 ms of the 8.5 ms tail. The scans for
async fns and for attributes on inputs now run on a thread beside the solver world's build (`prep/tail.rs`), and the
tail only applies what they found: 4.2 -> 0.03 ms. The tail is 4.5-5 ms now (`anon_consts` 1.7, `synth_params` 0.4,
`ctor_sigs` 0.3, delegation 0.3-0.7). `synth_pin` (merged since) has the same shape but returns at once for std: no std
crate enables `pin_ergonomics`.

**Body preparation beside the tables' tail** (d9998e9, a4362bf, cd72b3f). The tail runs on one thread while the other
cores idle, and body preparation (the bodies flattened ahead taken into the batch, then the front's records put onto
them: about 100 ms of CPU on 16 threads) waited for the tables. Now:

- the tables' thread hands out the defs (kinds, parents, nodes: final once the solver world is built; the tail only
  appends stand-in defs of kind 0) and the driver's `pick` (which crates, which bodies) right before its tail
  (`prep::Picked`, with a guard that releases a waiter if the thread fails first);
- the driver thread, which fetches every body's paths there anyway (`tables.rs`), then picks the bodies, takes them and
  puts the records onto them on threads of its own (`prep/flat.rs` `prepare_flat_ahead`; the tail's `anon_consts` uses
  the pool, which runs one job at a time), with the records' leaf index and the block `use`s made beside the take
  (`prep::block_uses_beside`);
- after the tables only the block traits are left (`Tables::add_block_uses`, 0.65 ms, then `records::add_blocks` for
  the few bodies that have them, 0.5 ms).

`prepare_flat` is now pick, stage (the bodies the front did not parse: none in a build; when there are any, the ahead
path steps aside and everything runs after the tables as before) and take; `records::apply` is the records and the
block traits, in either order. `CONCORDE_PREP_AHEAD=0` does it all after the tables; a world shared with the macro host
does too (its bodies are those the host did not check, known only after the tables). Lowering's roots (0.45 ms over
54k defs) are worked out on the driver thread while it waits for the check, not after it (`back.rs` `roots_of`).

Two things this needed. Taking the bodies beside the tail without the records gained nothing (tables + prep 20.7 ->
20.0 ms, 11 runs, load 18): the records step then ran against the param env workers (16 threads that start at the
tables' end) and took 4.1-4.7 ms instead of 2.9. And with the records too, the driver's work beside the tail became the
tables' end: it first waited 5.5 ms for the GPU's share of every body's paths, queued behind collect. The CPU twin's
share of that pass, which runs on the driver thread's helpers while the GPU runs collect and the CPU idles, is now 70%
of the body nodes instead of 50% (a4362bf; `CONCORDE_BODY_PATHS_CPU`): the twin took 3.3 ms of collect's 6.5 ms of GPU,
and the wait after the front 2.7 ms. (100 is another path: the whole pass then runs in `World::body_paths`, 19.6 ms.)

The same executable throughout (std hello on 1, 4 and 16 threads, `CONCORDE_PREP_AHEAD=0`, and the PGO builds), the
same type check hashes; gates green.

**Measured.** Traces, main (6cf8e05) against this branch, 7 interleaved each, load 12 (ms, medians; minimums in
brackets):

| window | main | branch |
| --- | ---: | ---: |
| collect's end .. the tables' end | 13.9 | 12.7 |
| of it the serial tail | 7.7 | 4.6 |
| bodies prep | 9.6 | 1.5 |
| type check | 37.6 | 40.8 |
| the last chunk checked .. the shards' start | 4.1 | 3.7 |
| collect's end .. codegen's end | 112.6 (108.1) | 107.6 (101.9) |

The check is 1-3 ms slower: it now starts while the param env workers (65 ms of CPU, which the check's workers need
until the table is ready) still run, where they used to overlap body preparation. Running those workers at another
class (utility: the check 45 ms, the table later; user-initiated or user-interactive: no change, 11 runs, load 12-18)
did not help.

`--timings`, 21 interleaved runs each, load 7-14, main (6cf8e05) and this branch, built plainly and with `pgo.sh`:

| | main | branch | main, PGO | branch, PGO |
| --- | ---: | ---: | ---: | ---: |
| total - ctx | 254.9 (213.5) | 232.7 (211.1) | 228.8 (207.7) | 220.3 (201.9) |
| the six stages after the front (per run) | 114.1 (96.5) | 104.9 (91.4) | 98.2 (87.2) | 96.9 (84.4) |
| tables | 13.5 | 11.7 | 11.6 | 11.1 |
| bodies prep | 9.5 | 1.4 | 8.3 | 1.3 |
| type check | 38.1 | 39.2 | 32.6 | 34.7 |
| lower | 45.1 | 44.9 | 41.1 | 39.3 |
| codegen + link + sign | 5.5 | 5.6 | 5.1 | 5.4 |

c30_serde_json, 11 interleaved runs each, load 11-12:

| | main | branch | main, PGO | branch, PGO |
| --- | ---: | ---: | ---: | ---: |
| total - ctx | 303.6 (280.8) | 299.4 (276.0) | 280.9 (265.7) | 273.5 (261.5) |
| total - front | 144.4 (133.0) | 137.9 (126.8) | 129.3 (120.0) | 123.6 (111.0) |
| tables + bodies prep | 26.5 | 15.9 | 23.2 | 15.0 |
| type check | 45.0 | 49.7 | 43.0 | 42.7 |

So after the front about -5 to -9 ms plain and -1 to -6 ms profile-guided, the spread of these loads being of the same
size: the tables and body preparation -8 to -10 ms, partly given back by the check.

**Stack colouring and destinations** (lower7, the lead's question). No function of std hello, of c30_serde_json or of a
`--test` build passes `COLOUR_MIN` (32 KiB of frame objects; `CONCORDE_COLOUR_DEBUG=1` prints none), so the second
lowering never runs there. Lowering alone (`CONCORDE_LOWER_REPEAT=6`, four interleaved processes each, load 35-40): CPU
medians 587-611 ms by default, 595-601 with `CONCORDE_DEST=0`, 592-599 with `CONCORDE_COLOUR=0`: no difference beyond
the noise of that load.

**The GPU, at today's costs.** A std hello keeps the GPU busy about 55 ms (the early body batch, the late pieces,
resolve, the header pass, collect, every body's paths; the pump 2-20 ms more), all of it in the front; it is idle for
the last 85 ms of the build (main's traces at load 11). What runs there, and why no kernel was built:

- The tables' serial tail (interning in a fixed order: synthetic parameters, opaque types, anonymous consts) is a
  chain of dependent updates of the interner and the solver world, about 5 ms on one thread.
- Body preparation now fills the tail's idle cores; its records (45 ms of CPU) are written into the flat bodies, which
  are Rust heap data: on the GPU they would first have to be copied into Metal buffers and back.
- The check (35-40 ms, 450-500 ms of CPU, no dominant category) and lowering (35-45 ms) need resident designs (TYPES.md
  "The GPU-resident check", LOWER.md "Flat lowering"), not a kernel; the hybrid check lost to 0.25-0.55 ms round trips
  and 500 ns branchy steps (round four).
- Code generation (5-6 ms): its GPU back end does not beat the CPU twin after the merge (round four: 16 ms to make the
  merged module's buffers resident, then about 8 ms against the twin's 5); emitting before the merge needs a
  position-independent emit, and every shard ends within 0.4 ms of the others, so there is no earlier start to take.
- The one place where GPU and CPU work were out of balance is the front's chain: the CPU idles while the GPU runs
  collect, and the GPU then ran half of every body's paths after collect while the CPU waited for it. That balance moved
  towards the CPU (70%), since the CPU is the idle side there.

**Tried and dropped:** the param env workers at utility, user-initiated or user-interactive (above); the CPU twin of
every body's paths at 80 or 90% (the same as 70% within the noise: 14.6 and 14.2 against 13.3 ms of tables, 3 runs);
the take beside the tail without the records (above).

**What is left after the front, by size** (the branch's traces, load 12): the check (38-41 ms) and the shards (34-35
ms), both CPU-bound on 16 threads; lowering's tail 7 ms at 6 cores (the data layout, serial, 1.4-2.1 ms while 16 copy
threads wait for it; what the executable keeps 0.7-1 ms; the kept functions' symbols 1.7-1.9 ms on the pool, one
shard's interner per job: about 3 us a symbol); codegen 5-6 ms (it waits about 1 ms for the image template, whose
symbol table needs those names; the emit of every function 2.7 ms); the tables 12-13 ms (the solver world 3.4-4 ms, a
0.9 ms wait for the facts, the tail 4.5-5 ms, then the driver's 2-3 ms of take and records beyond the tail); the gap
from the check to the shards 3.7 ms (lowering's start 1.8 ms, of it the thread-locals' first const evaluation 1.0-1.2
ms; the shards' setup 0.6-1 ms, mostly their 128 MB modules allocated on 16 threads at once, which could be made beside
the check as the base module is).

## Speed round six (2026-12-13, agent "speed6")

Measured as in round five (interleaved runs, medians with minimums in brackets, every run kept, the GPU lock's waits
left out), under load 10-19 from other agents' builds and gate runs, other processes' GPU use 45-80%, nearly every run
waiting for another process's GPU lock. The tables (12-18 ms in a set) wait for the GPU's share of every body's paths,
which other processes' GPU work delays, so the windows after the tables (`after tables`: the stages after the tables,
per run) say more about this round than `total - ctx`. `tools/critpath.py` and the scratch scripts read traces
(`CONCORDE_TRACE`); `CONCORDE_CODEGEN_REPEAT=N` (new) runs the back end N times on the final module before the real run
and prints each run's wall and a hash of the file, codegen's twin of the check and lowering repeats.

**The gap from the check to the shards** (dcf0038). At the check's end the workers freed their solvers (interner copies
and caches, tens of MB each) on their way out, which the check's end waited for; they now hand them to a thread that
frees them after the check (and the solvers the env table replaces, which a worker freed inside a chunk). Lowering's
allocations are made on the driver thread while it waits for the check (`concorde_lower::Ahead`, beside lowering's base
module): the 16 shards' 128 MB modules (their setup 0.36 -> 0.01 ms of module; what is left of it is the interner copy,
0.46 ms) and the starting context's const evaluation scratch (four scratch modules and 8 MiB interpreter stacks with
their first pages faulted in: the thread-locals' evaluation, the build's first const evaluation, nests three deep in
std's `DTORS` and made a module and a stack per level) 1.20 -> 0.90 ms. What is left of the gap (3.2-3.8 ms): the
check's import of its last chunks (0.5-0.7 ms after the last chunk), lowering's start (1.7 ms: the thread-locals 0.9,
`main` and the panic handler 0.35, revealing field opaques 0.15), starting the shard threads (0.2) and their setup
(0.4-0.5, the interner copy).

**The param env table** (4861ac0, e9d1d2e). The check starts while the table's workers run and takes the table at a
chunk boundary once it is there; it reached the check 12 ms after the check started. With the check on every core,
each hand-over between threads on the table's path waited 2-3 ms for a core: the workers' end to the import's start
(2.2 ms), a straggler worker (2 ms), the rewrite's 16 threads started one after the other (3 ms for 1.5 ms of work).
Now (`gpu::env::build_beside_then`) the workers take their envs in blocks of 8 in env order (`fresh_clauses` still
holds), the last one to finish imports, the others wait for it and then rewrite the parts with it (the importer too),
and whoever rewrites the last part assembles the table and hands it to the check. The workers' solvers and interners
are freed before the table is published: the check's workers then copy its interner into memory the allocator has at
hand (freed after it, each copy took 0.8 ms instead of 0.2, 4x the system time). The table's keys (the contributor lists
of 55k defs, 2.4 ms on one thread first) are named by each def's innermost contributor when its whole chain is within
the 8 steps (always in std): 0.6 ms. Altogether the table reaches the check at 19-22 instead of 25-29 ms after collect
(medians of 7-11 traces, load 10-21), the check's wait for it 8.6 -> 1.7-4.3 ms; the check 1-3 ms faster in those sets.
With the keys that fast, the 16 workers started while the tables' last, narrow part still ran (the driver's fetch of
every body's paths and the body preparation beside it, which the check waits for) and took 1.5-2.3 ms off it (the
tables' median 12.1-12.6 -> 13.0-14.1 ms in three sets); held back until the tables' end, the table came 2.5 ms later
and the check took as much longer. Until the tables are done the workers now run at the utility class (they look
between blocks of envs), on the cores the tables leave idle: tables 11.9 ms, the table at 19.8 ms (11 runs, load
14-21).

**Lowering's tail** (4861ac0, cae152b). The symbols of the kept functions (1.5-1.6 ms on the pool after the dead-strip
plan) are made beside the merge for what `main` reaches (all but some 200 of what the executable keeps), by threads
that start with the replay and wait for it, at the utility class; the rest after the plan (0.5 ms). The merge's 16 copy
threads are started from a thread of their own so that the data layout starts at once (0.3-0.45 ms earlier; under load
the copies then end with it). Lowering's tail 6.3-7.1 -> 5.5-6.0 ms. Inside the data layout (1.5-1.8 ms, serial):
items and relocations in merged terms 0.33, one of each 0.47, order 0.35, placing 0.46, layers and maps 0.13.

**Codegen** (cae152b). The emit waited for the whole image template (1.2 ms), of which only its shape matters to the
code: the template now gives its `Shape` (text offset, rodata pad, GOT and data sizes, TLV offset) after the data plan,
the fixups and the unwind plan, before the symbol table, and the back end emits against `link::early_layout`
meanwhile; the whole layout must then agree in the fields the emit read (`link::EMIT_FIELDS`). The emit starts 0.6 ms
earlier; codegen alone (`CONCORDE_CODEGEN_REPEAT=15`, 5 alternating processes each, load 11-18): min 4.51 -> 3.75 ms,
median 4.77 -> 4.45.

Every step: the same executables (std hello byte-identical with main's, also on 4 threads), the same check, signature
const and lowering hashes (`CONCORDE_BODY_HASH`), gates green.

**Measured.** `--timings`, 21 interleaved runs each, load 21-27 (every run waited for another process's GPU lock;
other processes' GPU use 60-74%), main (ba6eaca) and this branch before the utility class for the env workers
(2bfc5c5, the same as the final branch otherwise), built plainly and with `pgo.sh` (ms, medians; minimums in brackets;
the same std hello executable from all four):

| | main | branch | main, PGO | branch, PGO |
| --- | ---: | ---: | ---: | ---: |
| total - ctx | 237.0 (220.9) | 235.0 (219.9) | 227.3 (211.4) | 227.0 (210.1) |
| the stages after the front (per run) | 106.4 (98.3) | 104.4 (95.2) | 97.5 (90.1) | 98.0 (88.4) |
| of them after the tables (per run) | 93.7 (86.4) | 89.0 (80.9) | 85.2 (78.3) | 82.9 (75.6) |
| tables | 12.6 | 14.1 | 11.8 | 14.1 |
| type check | 38.3 | 36.5 | 34.4 | 34.5 |
| lower | 43.0 | 40.9 | 38.7 | 38.2 |
| codegen + link + sign | 6.9 | 6.4 | 6.2 | 5.7 |

And with the utility class (the final branch, `br3`), 11 interleaved traced runs, load 14-21:

| | main | branch before | branch |
| --- | ---: | ---: | ---: |
| the stages after the front (per run) | 100.3 (97.5) | 97.9 (95.7) | 98.0 (95.7) |
| of them after the tables | 87.8 (85.2) | 84.3 (82.5) | 85.4 (82.8) |
| tables | 12.3 | 13.0 | 11.9 |
| collect's end .. codegen's end (`critpath.py`) | 97.7 (95.1) | 95.3 (93.2) | 95.2 (93.0) |
| the last chunk checked .. the shards' start | 3.2 | 2.9 | |
| the shards' end .. lowering's end | 6.6 | 5.6 | |
| codegen | 5.9 | 5.5 | |

So about 2-2.5 ms after the front at these loads (4-5 ms after the tables, part of it given back to the tables until
the class change), and less with PGO, where the after-tables gain is 2.3 ms. Every machine-wide number here moved with
the load: on a quiet machine the env workers' early start costs the tables nothing (their tail runs at 10 of 18 cores).

**Not reproduced:** in one gate run on the merged branch (load 20-25), M3's s03_strings failed: the build exited after
its wait for the GPU lock with nothing more on stderr and no crash report (no `concorde-*.ips`, nothing in the kernel
log). 16 more builds of it and two more M3 runs passed. In the gate run of the last commit (load 21), M4's
f77_crlf_literals and f77_stack_colouring hit `run_m1.py`'s 120 s timeout one after the other while other processes
held the GPU lock for seconds at a time (that run's std hello waited 1.4 s for it); three more runs of both and a
whole M4 run passed. The other gate runs of every step passed.

**What I would do next:**

- The data layout of the merge (1.5-1.8 ms, serial; see above for its parts): the items and relocations per shard in
  parallel (on the copy threads before they copy), the dedup by content in pieces by hash, the placing as a prefix sum
  then copies in parallel. Lowering's tail is otherwise five serial steps of 0.4-0.9 ms (the claims' order and the
  rodata merge 0.5, the places 0.45, the strip plan 0.8, the symbols left 0.5).
- The interner copies: every shard (0.46 ms of its setup), every check worker (twice: 0.2-0.3 ms each) and every env
  worker copies a 10+ MB interner. A copy that shares the base and holds only what is added (a layered interner) would
  take these off every parallel stage's start.
- The check's import of its last chunks (0.5-0.7 ms after the last chunk) and lowering's start (1.5-1.7 ms; the
  thread-locals 0.75-0.9 of it are the build's first const evaluation, now without allocations: what is left is cold
  caches; `main`, the panic handler and `#[rustc_main]` are three scans of every def, 0.35 ms).
- The front (about 100 ms) was not touched this round.


## What `--test` adds (2026-12-12, agent "harness", measured only)

A test build compiles libtest (`test`, `getopts`, `rustc_std_workspace_std`: about 280 KB of source, 421 bodies)
with the std graph every run, and its harness reaches much more of std than `println!` does. Std hello against a
one-test `--test` build and hello built with `--test` (`concorde-expand` EXPAND.md, "Test harness"), medians of 21
interleaved fresh builds, load 12-17 (other agents' builds and GPU work; `front-ctx` and `tot-ctx` leave out the wait
for the GPU lock, which the front's `ctx` holds):

| ms | total - ctx | front - ctx | load | expand | front bodies | tables | check | lower | codegen |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| hello | 223.1 | 116.1 | 23.3 | 28.1 | 31.1 | 11.9 | 34.6 | 41.9 | 5.1 |
| one test, `--test` | 234.9 | 118.2 | 23.5 | 28.5 | 31.7 | 12.0 | 35.0 | 49.0 | 7.1 |
| hello, `--test` | 236.4 | 120.5 | 23.5 | 29.4 | 31.8 | 12.1 | 34.7 | 48.4 | 6.9 |

So about +12 ms (5%): the front (libtest's files go through the same parallel loader, expansion and body steps) about
2 ms, the check under 1 ms, lowering 7 ms and codegen 2 ms. Lowering and codegen grow with what `main` reaches: 17,867
functions against 9,743 (the harness's threads, channels, `getopts`, formatting and the `TestDescAndFn` collections),
24,183 generic instances against 19,796, 67,681 functions emitted against 62,239; the non-generic functions lowered
grow by 311 only. That work scales with the lowering shards: on 4 threads (9 runs) lowering is 106.7 -> 129.4 ms
(+23 ms) against +7 ms on 16.

## Several crates (2026-12-12, agent "crates")

A program with library crates (`docs/ARCHITECTURE.md`, "Several crates") compiles them from source in its own build,
as more crates of the std graph's kind: every stage already runs once over all crates, so splitting code into crates
should cost nothing extra. Measured with a generated program (`crates/concorde-driver/tools/several_crates.py OUT`):
three libraries of 40 items each (structs with derived `Debug`/`Clone`/`PartialEq`, generic methods over `HashMap`, a
trait with a default method, `Display`, boxed trait objects, sorting), 2,423 lines in all, and a `main` that uses
every item; the same code once as four crates (`extern crate`, `-L`) and once as one crate (each library an inline
`mod`). Both print rustc's output. Medians of 11 interleaved fresh builds, load average 17-19, every run waited for
the GPU lock (other agents' builds), so the lock wait (the front's `ctx`, 590-610 ms) is taken out ("net" = total -
ctx):

| build | net | load | expand | bodies | resolve | collect | tables | check | lower | codegen |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| one crate | 270.7 | 23.7 | 22.5 | 39.8 | 8.6 | 7.5 | 13.1 | 41.1 | 68.0 | 10.7 |
| four crates | 276.9 | 23.3 | 22.6 | 39.7 | 10.0 | 7.7 | 13.8 | 40.4 | 70.5 | 10.5 |
| std hello | 229.4 | 24.2 | 22.1 | 31.5 | 9.6 | 7.1 | 13.0 | 36.5 | 44.4 | 5.2 |

Four crates cost 6 ms (2%) more than one, within the run-to-run spread of these stages under this load (resolve
+1.4 ms, lower +2.5). A library's own build (`concorde build lib.rs --crate-type lib`, which writes its manifest and
compiles nothing) takes 5 ms with `CONCORDE_BOOT=0` (6 ms without: the boot constructor starts the device, which the
process ends before it is used; a later change could skip the boot for library builds in the constructor itself).
The std hello is unchanged: 222.3 ms on main (3d787a7) against 221.5 ms here (total - ctx, medians of 15 interleaved
builds, load 20), and the two executables are byte-identical.

## Cargo (2026-12-13, agent "cargo", measured only)

`RUSTC=concorde cargo build` (docs/ARCHITECTURE.md, "Cargo") runs one Concorde process per crate: each library writes
its manifest and dep-info and compiles nothing (no GPU boot: about 5 ms, of which the dep-info's module walk is 2-3 ms
for regex-syntax's 30 files, process start 2.4 ms), and the program's process compiles everything (the std graph, the
libraries, the program) as `concorde build` does. A build script is a program too: one more full build before the
crates that use it. The corpus (`crates/concorde-driver/tests/cargo/`, `tools/cargo_corpus.py --runs 3`, medians of
three interleaved clean builds per compiler, load average 14-16, other agents' GPU jobs sharing the lock):

| | rustc (prebuilt std) | Concorde (std from source every build) |
| --- | --- | --- |
| clean `cargo build`, programs with 1-3 dependencies | 221-712 ms | 474-745 ms |
| hashbrown 0.17 (23,768 lines) | 712 ms | 548 ms |
| a build script (two full builds: the script, then the program) | 386 ms | 1,341 ms |
| no-op rebuild (Cargo's freshness check only) | 16-30 ms | 15-20 ms |

rustc's clean builds compile only the dependencies (std is prebuilt), and their time grows with the dependencies'
size; Concorde's are its std hello plus the libraries' code, about 0.5 s whatever the dependencies, so a program with
heavier dependencies (hashbrown) is already faster to build. Every library invocation is cheap, so Cargo's parallelism
does not matter; the program's one process is the whole cost (`RESULTS.md` there has the per-program table).

## Proc macros (2026-12-13, agent "procmacro")

A program with proc macros builds the macro host first (the std graph, `proc_macro`, the macro crates: a whole
pipeline) and then itself (docs/ARCHITECTURE.md, "Proc macros"). Measured with a generated program
(`speed/derived.rs`: ten structs of 3-6 fields, each `#[derive(Describe, Default)]`, `Describe` the m12 derive that
reads its item token by token and writes its impl as text) against the same program with the ten impls written by
hand, medians of 9 interleaved fresh builds, load average 12-16, the GPU lock's waits (other agents' builds) taken
out of both:

| build | wall | of which the host (build and start) |
| --- | --- | --- |
| hand-written impls | 224.5 ms | - |
| `#[derive(Describe)]` | 447.2 ms | 229.7 ms |

The host's build costs what a program's does: the same stages over the std graph plus `proc_macro`. The ten
expansions take 0.6-1.4 ms each (`CONCORDE_PM_LOG=1`: one request to the compiler each, the output's `parse()`), and
a function-like macro without requests 0.20-0.22 ms (40 calls of `count_trees!`, median): two pipe round trips
through a reader thread, and the host's own work. Not yet done, by expected payoff: sharing the std front between
the two builds (most of the 230 ms), the program's load beside the host build (about 20 ms), a round's invocations
sent together (round trips overlapped).

### The program's front beside the host's build (2026-12-13, agent "pm2")

The host's build sends its macro list after its item rounds (about 40 ms into it), and the program's build starts then
on the driver thread while the host's goes on (`pm/mod.rs`, docs/ARCHITECTURE.md, "Proc macros"): load, item rounds
with the proc macros held back, the bodies of every crate that cannot see their outputs (the std graph), all at the
`Utility` class with a pool of its own; then the proc macros (the first waits for the host), the program crate's
bodies, and the rest of the build. Interleaved A/B builds against main (f350c1c), medians of 5, the GPU lock's waits
(other agents' builds, 0.4-8 s some runs) taken out:

| load | build | main | this branch |
| --- | --- | ---: | ---: |
| 10-19 | hand-written impls | 205.0 ms | 204.9 ms |
| 10-19 | `#[derive(Describe)]` | 423.6 | 382.9 |
| 11-16 | hand-written impls | 239.4 | 235.3 |
| 11-16 | `#[derive(Describe)]` | 486.1 | 451.3 |

Again at the end of the branch (medians of 7, load 12-16; std hello added): hand-written 229.2 -> 228.0 ms, derive 463.0
-> 426.8, std hello 223.8 -> 221.4 (unchanged within the noise). So 35-41 ms (8-10%) off, the hand-written build and std
hello the same. After the host is up (a traced build): the ten derives 10 ms, the rest of the front 40 ms (splice,
resolve, collect over the whole graph), the back end 100 ms; the host's start (exec, its macro list) 6-7 ms. The host's build got 14 ms slower (211 -> 225 ms) from the
program's front beside it. Tried and not kept (single runs, so only indicative): the program's front at the default
class (the host's build 40 ms slower, no gain); starting it only when the host's front is done (the same as starting
at the list; under load the front at `Utility` then did not finish before the host was up). The GPU's clocks drop
while the program waits for the host's back end: the pump restarts when an invocation waited (resolve 17-21 -> 14-16
ms).

**Why not more.** A std build is about 2.1 s of CPU (std hello: 1.62 s user + 0.45 s system in 0.21 s), and this machine
had 6-19 of its 18 cores busy with other agents' work: two builds' 4.2 s of CPU cannot overlap into much less than
twice one build's wall. What remains after the host is up is the program's whole build but its load, item rounds and
std bodies: splice, resolve, collect, tables, the check (31 ms), lowering (39 ms), codegen, about 140 ms. The target of
20-30% over the hand-written build needs the std graph compiled once for both, which no stage supports yet:

- *Front.* One world for the std graph, the host's crates and the program's: the program's proc-macro invocations
  held (as now), the host built from the world without the program's crates, then the program's crates expanded and the
  splice, resolve and collect run again over the grown world. The ids of everything before the program's crates must
  come out the same (the program's crates spliced last: node order, DefIds, the types collect interns by first
  occurrence).
- *Check.* The check's interner grows while it checks (std hello: 59k types and lists): the program's check needs the
  host's final interner with the program's new collect types interned on top, and the program's facts and tables in
  those ids, so that std's typed bodies are reused and only the program's crates are checked.
- *Lowering.* Std's non-generic functions lowered for the host, taken by the program by symbol (v0 symbols do not
  depend on the world), only the program's functions and the instances the host did not need lowered: a module merge
  by symbol, with statics, vtables and data by content as the shard merge does.

A smaller step the user would have to allow: the host lowers and generates only what its macros reach (the std graph is
still compiled in full, for the program); it would take most of the host's lowering (47 ms) off the critical path, but
it is "compiling less" for the host.

### One world for a program and its macro host (2026-12-13, agent "pmshare")

pm2's design above, its first two steps (docs/ARCHITECTURE.md, "One world for the program and its host"; driver
`pm/share.rs`, front `run_shared`, check `remap.rs`):

- **Front.** One load, one expander: the std graph (with `proc_macro`), the host's crates, the program's. The host's
  world (every crate up to the host's root) is spliced, resolved and collected from it and goes to the host's back end
  on the driver thread; the front then goes on with the program's proc macros and makes the whole world. What breaks
  the "append-only" property (`CONCORDE_PM_SHARE_CHECK=1` compares): nothing for the nodes (the program's crates are
  spliced last: 2,579,363 of 2,579,363 equal on the derive program) and the defs (numbered in node order: 121,579 of
  121,579), but collect's types diverge from id 2,032 of 42,001 (the program adds 40 types, interned between the host's,
  since collect interns round by round) and the list pool from word 28,410; and the check's made-up defs (opaque types
  after the resolver's defs, closures after those) collide with the program's own defs. Neither is made append-only:
  the program's world keeps its own ids, and the host's results are mapped into them (next point).
- **Check.** The program's check takes the host's typed bodies of the crates it links: every type of the host's final
  interner spelled again in the program's (84k types, in id order, 3-4 ms on one thread), the host's opaque types found
  by parent and node, its closures moved to reserved numbers, the 54,510 bodies and 455 signature consts copied and
  rewritten on 16 threads (5 ms); only the program's own bodies (21 here) are prepared, get param envs and are
  checked. Lowering's output is the same (40,220 of 40,252 non-generic lowered, 34 stubs, as in two worlds), and the
  program's executable is byte-identical over runs and thread counts.

Measured with pm2's derive program against the same program written by hand (`speed/derived.rs`, `by_hand.rs`),
interleaved fresh builds, medians, the GPU lock's waits (other agents' builds, 0.6-19 s a run) taken out:

| build | main (two worlds) | front shared (`CONCORDE_PM_SHARE=front`) | front and check shared (default) |
| --- | ---: | ---: | ---: |
| `#[derive(Describe)]` | 446.1 ms | 425.2 | 398.7 |
| hand-written impls | 233.6 | 232.4 | 236.1 |
| std hello | 236.3 | 236.9 | 236.1 |

(medians of 9 interleaved runs, load 12-17, GPU-lock waits about 460 ms a build taken out; the hand-written program and
std hello do not take this path and are unchanged within the noise). The derive program is 1.91x the hand-written one
on main and 1.69x here; the front alone (an earlier run, medians of 7, load 13-16) was 448.0 -> 434.6 ms. The
executable is byte-identical over runs and on 4 threads, and prints what main's does.

Where the derive program's time goes now (one traced build): exec to the host's world handed over about 128 ms (the GPU lock's wait taken out: load 21,
the item rounds 28, the bodies before the proc macros 37, the host's world's splice 8 and resolve, header paths and
collect 17); the host's back end and start 118 ms (tables 12, bodies 9, check 35, lowering 44, code generation 6, start
8); the program's world 54 ms (its proc macros 10, splice of the whole world 11.5, resolve 10.7, header paths 5.5,
collect 11.6: the GPU stages run slower than the host world's 6.1, 3.5 and 7.5 ms, their clocks having dropped during the
host's back end, and the pump's buffers queued behind other processes' GPU work); the program's back end 84 ms (tables
14, bodies 0.8, check 5.5, the host's typed bodies 14: types 3, rewrite 5 on threads, the rest the session's maps,
lowering 41, code generation 6). The pump now starts before the host process is launched.

**Next: lowering.** The program's back end still lowers the std graph again (39 ms of the remaining ~75 after the
program's front). The design: the host's lowering keeps its merged module, the key of every function it lowered, its
statics, thread-locals and vtables, the shards' logs of what each function references and its namers; the program's
lowering starts from that module as its base (shards that do not copy its ops), with the host's keys mapped into the
program's interner (the remap above already holds every host type), lowers only the program's roots and the instances
the host does not have, and the merge, the replay of what `main` reaches and the strip plan run over both. The import of
the host's typed bodies then needs only those lowering reads (generic bodies, consts), not the 40k non-generic ones.
Beyond that, the program's world is spliced, resolved and collected whole (the GPU stages are not incremental) and its
tables (facts, solver world) are built whole: about 55 + 12 ms after the host is up.

### Lowering on the macro host's (2026-12-13, agent "pmshare2")

pmshare's "Next: lowering" above (docs/LOWER.md, "On the macro host's lowering"; `concorde_lower::prior`): the host's
lowering keeps its merged module and what finds its functions by key; the program's lowering starts from that module,
and lowers only its own roots and the instances the host does not have (33 functions of the derive program, 66,220 from
the host); the host's typed bodies are rewritten into the program's interner only when lowering reads one. One traced
build (load 15-20): the program's lowering 41 -> 5.9 ms, the host's typed bodies 14 -> 6.3 ms (types 3.8, tagged
consts 1.0, closures and signature consts 1.0).

Interleaved fresh builds of `speed/derived.rs`, `by_hand.rs` and std hello, medians of 9, load 10-19, the GPU lock's
waits (other agents' builds, about 4 s a build) taken out; main = adbeec2 (front and check shared), "check" = this
branch with `CONCORDE_PM_SHARE=check` (the same, with main's commits since), "new" = this branch:

| build | main | check | new |
| --- | ---: | ---: | ---: |
| `#[derive(Describe)]` | 382.8 ms | 385.9 | 345.3 |
| hand-written impls | 231.0 | 235.9 | 223.5 |
| std hello | 224.0 | 223.2 | 224.4 |

So about 40 ms off the derive program (1.65x -> 1.55x the hand-written one); the hand-written program and std hello do
not take this path (the same within the noise). The executable is byte-identical over runs and on 4 threads (the host's
panic locations used to name its scratch directory, whose name changes from run to run: its rodata is the program's
too now) and prints what the build without the host's lowering does; the m12 programs (but p13, two worlds) take the
host's lowering and print what they print without it.

**What is left between 1.55x and 1.2-1.3x** (the traced build, after the host's world is handed over): the host's back
end and start 117 ms (tables 12.8, the check 35, lowering 44.5, code generation 6.4, the start about 6), the program's
world 50 ms (its proc macros 8.6, splice 10.6, resolve 9.1, header paths 6.4, collect 11.1), the program's back end
about 40 ms (tables 12.8, the check 5, the host's typed bodies 6.3, lowering 5.9, code generation 5.1). Proposals, by
payoff:

- *The host's lowering off the path to its start* (about 35-40 ms): lower first what the host's `main` reaches (phase
  A, a small part: the server, the macro crates, the std they call), generate and start the host from that, and lower
  the rest of the std graph beside the program's proc macros and front (a 50 ms window with idle cores) into the module
  the program's lowering starts from. Every body is still lowered once per run; the host's executable has what it
  reaches, as now. Needs a merge in two steps (phase A's functions keep their ids) and the prior made after the second.
- *Tables once* (about 10 ms): the program's facts and solver world are the host's plus its own crates' (its defs come
  after the host's); built as an extension of the host's instead of whole.
- *The program's world* (about 37 ms of GPU stages): splice, resolve and collect are not incremental; the program's
  crates' items and imports into the host's tables would be.

### The macro host's lowering in two parts (2026-12-13, agent "pmshare3")

pmshare2's first item ("what is left" above): the host's lowering off the path to its start. The host's back end now
runs on a thread of its own (`pm/share.rs`, `back::Handoff`) and lowers in two parts (docs/LOWER.md, "The host's own
lowering in two parts"):

- **Part A**, on the path: lowering with no roots, from the start's worklist (12,111 of the host's 66k functions, each
  a claim of the shards), kept (`Opts::keep`). The host's executable is generated from that module (3 ms instead of 6:
  less to measure and strip) and started; its module comes back as lowering left it (`codegen::Undo`). The Metal
  context, the loader's output and the expander are handed to the program's front, which goes on.
- **Part B**, beside the program's front: the roots and instances part A does not have, on top of part A
  (`OnPrior::same_world`), on half the shards, with a context of its own (buffers only) and a copy of the expander
  (`Expander::reading_copy`, 235 MB, made beside the host's check: nothing changes the expander after the signature
  consts' preparation). Its kept lowering covers both (`prior::chain`); the program's back end waits for it where it
  takes the host's typed bodies (`HostTyped::pending`), and it was always done by then in the traced builds.
- **The whole world's buffers** (concorde-front `NextTail`): the splice's columns, the token buffers and the type
  stage's tables of the program's world are allocated (an eighth more than the host's world), their pages faulted in
  beside the host's back end, and made resident when the front gets its context back. Made after the host's world
  (`Tail::fresh`), the program's splice faulted its columns in (15-18 ms against 8-10 for the host's world) and the type
  stage's first command buffer waited 7 ms for the driver to make its tables resident.

**Release builds** (`-O`, overflow checks off). The program's lowering starts from the host's only with the same
settings (`prior::Settings`), and the host was always built with overflow checks on: an `-O` program lowered everything
again (58-62 ms instead of 5). The host's root now takes its proc-macro crates' overflow checks when they agree
(`pm::pm_overflow_checks`; rustc instantiates std's `#[rustc_inherit_overflow_checks]` fns in each proc-macro crate,
with its own `-C overflow-checks`), so a Cargo release build, whose proc macros get the profile's overflow checks,
lowers on the host's; with settings that still differ (known before the host's back end: overflow checks, `-C panic`)
part B is left out. `speed/derived.rs -O` with the macro crate built `-O` against `by_hand.rs -O`, medians of 7, load
11-16: main 375.1 ms, this branch 315.5 (hand-written 223.1 and 221.5): 1.68x -> 1.42x.

Tried and not kept (medians of 5-7 interleaved builds against main, load 8-16): part B lowering everything again (no
prior: simplest, but 45% more CPU beside the front: the program's proc macros 8.5 -> 16-22 ms, its splice 10 -> 15,
no gain at 16 shards, 10-20 ms at 8); part B at the utility class (no better than 8 shards at the default class); part
B started only once the program's proc macros were expanded (the proc macros back at 9-10 ms, but 10 ms worse overall:
part B then competes with the splice and the tables).

Interleaved fresh builds of `speed/derived.rs`, `by_hand.rs` and std hello (pmshare's programs), main = 7508bbc, two
samples of 9 rounds each, load 10-19, the GPU lock's waits (other agents' builds and gates, about 0.45 s a build) taken
out:

| build | main | this branch | main | this branch |
| --- | ---: | ---: | ---: | ---: |
| `#[derive(Describe)]` | 377.3 ms | 349.0 | 377.3 | 335.7 |
| hand-written impls | 257.4 | 258.1 | 254.5 | 262.4 |
| std hello | 266.5 | 262.4 | 267.3 | 252.5 |

So 28-41 ms off the derive program (1.47x -> 1.28-1.35x the hand-written one, each binary against its own
hand-written build); the hand-written program and std hello do not take this path (the same within the noise, which is
large at this load). Earlier rounds at load 8-16 (medians of 5-7): main 325-358, this branch 304-324. The derive
program's executable is byte-identical over runs and on 1, 4 and 16 threads (`tools/determinism.py --set m12 --pick 2
--runs 4`: 10 programs, every stage's hash equal) and prints what main's does; its module differs from main's (part A's
functions first, then part B's), as "Functionality, not bytes" allows.

Where the derive program's time goes now (one traced build, load 15): the host's world handed over at +0, the host's
back end and start 95-110 ms (tables 14-17, check 45-53, part A 21-28, code generation 3, start 5-6), the program's world
50-56 ms (its proc macros 10-12, splice 10-11, resolve 5-11, header paths 4, collect 10), the program's back end 35-38 ms (tables 10, check 5.5, the host's typed bodies 7.5, lowering 6,
code generation 6). Part B ends with the program's collect or before.

Real crates (the final `concorde` build of the cargo corpus's `p01_thiserror` and `p02_serde_derive`, syn-based
derives, run again from their kept target directories; medians of 7 interleaved builds, load 17-19, GPU-lock waits
taken out): thiserror 480.4 -> 432.3 ms, serde 714.5 -> 676.7.

**What is left between 1.3x and 1.2-1.3x**, by payoff (for real crates the derives themselves come first: agent
"floor", docs/FLOOR.md, measured serde's 8 derives at 143 ms and zerocopy's 68 at 1.2 s, one at a time, each at least
7.5x rustc's build of the same macro):

- *Derives on several hosts at once.* A round's invocations are independent of each other's outputs (derives of
  different items): the expander could prepare all of a round's inputs (`pm_begin`, the input tokens), send them to N
  host processes started from the one executable (each start about 5 ms, in parallel), and take the outputs in
  invocation order. A host's requests to the compiler (lexing, spans, `expand_expr`) change the expander (lexed text
  is appended), so they must be answered in invocation order to keep the token buffers the same on every run: the
  compiler serves invocation i's host until its output, then i+1's (a host that asks early waits; one that asks
  nothing runs ahead). A macro that keeps state between invocations (a counter in a `static`) would see fewer of them
  per host than in rustc's one process; rustc does not promise the order or the process, but some crates assume it:
  worth an opt-out and a check of the corpus.
- *The host's own code* (agent floor: Concorde's code runs 10-40x slower than rustc's debug builds): whatever makes the
  generated code faster makes every derive faster.

- *The host's check in two parts* (30-40 ms): part A of the host's lowering reaches 12k functions, whose bodies (and the
  generic ones they instantiate) are a fraction of the 54k the check checks before it starts. Checking on demand what
  part A's lowering reads (`Session::ensure`, which lowering already calls; the check's interner then grows while
  lowering reads it: the shards' interner copies would take its new types as the check's import does) and the rest
  beside the program's front would take most of the check off the host's start. Every body is still checked once.
- *The whole world's splice from the host's* (8 ms): the host's world is the prefix of the whole world, node for node
  (`CONCORDE_PM_SHARE_CHECK=1`); the splice could copy its columns (beside the host's back end) and splice only the
  program's crates, extending `Merged`'s ranges, leaves and maps.
- *The program's tables as an extension of the host's* (8 ms), *the remap of the host's types beside the program's
  check* (6 ms), *a round's proc-macro invocations sent together* (about 0.3 ms each: two pipe round trips), and the
  GPU stages of the program's world over its own crates only (20-25 ms; kernels: rule 0).

## Check and lower overlapped: design (SPEED item 6)

**What there is to gain.** A traced build (old main, load 15, `CONCORDE_MEM` on) has the 16 check workers ending
within 0.7 ms of each other (706.8-707.5 ms), then on one thread: the import of the last chunks to 709.7, moving the
bodies into the results to 712.7, the session fill to 715.8, the signature consts to 717.2, lowering's start and
partition to 717.8 and the shard setup to 719.1, when round 0 starts. That is 11.6 ms with 1-4 cores busy. The check and
round 0 are both CPU-bound on the same 16 threads, so running them at once gains only the idle core time of that tail
and of the start: about 10-12 ms, not the 25 ms estimated before.

**A. The pipelined tail (no new interner; the next step).** The import thread spends most of the check waiting for
the next chunk (878 waits). It can do per chunk, as it imports: move the chunk's bodies into its results (today a
parallel pass after the last chunk, 3 ms), and fill the session with the chunk's results (2.8 ms after the check
today; `Session` keyed by def, so a fill per chunk gives the same maps). The signature consts can be prepared beside
the check (they need the expander and the facts only); only their check, which interns into the final interner after
the chunks' types, stays after the import (1.4 ms). Lowering's start, partition weights (node counts of the roots and
of their generic callees, known from the typed bodies) and shard setup can begin as the last chunks import. Left on
the critical path: the last chunk's import (about 0.5 ms), the signature-const check, the shard setup: about 4 ms.
Estimate -7 to -8 ms; files: `typed_run.rs`, `session.rs` (fill per chunk), the driver, `shards.rs` (start). All in
the driver / check scheduling / lowering top level areas.

**A, as built (seventh round, `6753af6`).** The import thread only imports (`typed_run.rs`); each imported chunk goes
to a queue (`Finish`) that the check workers take from before their next chunk (and drain after their last, with
the import thread after the last import): the results rewritten into the destination's ids, the bodies moved in (each
worker reads its chunk's bodies through a slice of its own, so the finishing can empty them once the chunk is handed
over), each result put in an `Arc`, and the chunks added in chunk order to the maps the session takes
(`Shared`, `Session::fill_shared`; the same insertion order as `fill_on`). The signature consts are prepared on the
driver thread during the check (which runs on a thread of its own, so the Metal context stays on the driver thread).
Partition and shard setup were left as they are (0.3 and 0.7-1.1 ms). Byte-identical (hashes, a new `signature consts`
hash, the executable) for `CONCORDE_ENV_TABLE` unset / `first` / `0`, `CONCORDE_DEFER_BODY_PATHS=0`, 1-16 threads.

A trace (load 3), from the last check chunk's end: before, import + rewrite to +5.0 ms (the import thread, alone,
was busy from a 6 ms stall on one slow chunk to the end), the bodies moved in to +8.1, the session filled to +11.5,
the signature consts' check to +12.0, round 0 at +13.8; after, the last import and finish at +0.8, the check's
threads joined at +1.3, the signature consts' check +1.6 to +2.1, lowering's start and partition +2.3 to +2.8, round 0
at +3.9. A/B, 15 interleaved runs, load 2.5-2.9: total 263.2 -> 252.0 ms, everything after the front 131.4 -> 121.6,
type check 40.4 -> 34.6, session + signature consts 3.7 -> 0.6. Left: the roots' list and the env install after the
check (0.3 ms; could move into the check's window), the signature consts' check (0.5 ms; could run on the import
thread right after the last import), partition (0.35 ms; the weights are known from the prepared bodies) and the shard
threads' start and setup (1.1 ms).

**B. The full overlap (lowering's round 0 during the check).**

1. One interner for everyone: `ents` and `pool` as segmented append-only arrays (segments of 64 Ki entries allocated
   on demand, never moved), a published length (an atomic stored with release after each append), the type and list
   lookup tables as open-addressing tables with atomic slots. One writer: the import thread, in chunk order, so the ids
   are what they are today (deterministic, the same for any thread count).
2. Every reader (check worker, env worker, lowering shard) works on a snapshot length `n` (where it started): reads
   below `n` go to the shared segments without a lock or a copy, lookups ignore ids at or above `n`, and what the
   reader adds goes into its own overlay with ids in a disjoint range (types and pool offsets with the top bit set),
   so a type the import appends later never collides with one a reader made. That replaces the 16 + 16 + 16 interner
   copies of today (1.2-2.4 ms each) and keeps "equal types have equal ids" inside each reader (base first below `n`,
   then the overlay).
3. Lowering's roots are dealt before the check ends (deterministically, by weight as today); a shard lowers its roots
   in order and waits for a root's chunk to be imported. The deal of every later round waits for the check's end, so
   the rounds' contents do not depend on timing.
4. Canonical keys against the final interner: at the merge (after the check), a spelled-out type of a key that the
   final interner holds is written as its id, so two shards with different snapshots give one instance one key.
5. The executable must not depend on whether a type was a base or an overlay id in a shard: true since the fifth
   round for the env table's id shifts (`CONCORDE_ENV_TABLE=0` gives the same bytes); it would be checked with M1-M3
   byte-identical for several thread counts and with the overlap off.

Cost: every access to `Tcx::ents` / `Tcx::pool` goes through a branch (base segment or overlay): 108 direct field
uses in 22 files of concorde-ty, concorde-check, concorde-lower and the driver, the hot `mk` / `intern_list` / `list`
included (interning is about 50 ms of the check's CPU). Owners: concorde-ty (typing), the check, lowering internals.
Estimate -10 to -12 ms, of which A gives -7 to -8: B only after A, and only together with item 7 (a cheaper checker
per node), which rewrites the same interner paths. Neither was implemented this round (A needs GPU runs to verify, and
the GPU tripwire was set from 23:26).

**What overlaps, measured (2026-12-12, after lowering without rounds; std hello, load 5-12).** From the check's start:
its last chunk is checked at 33-36 ms, and every check worker is busy until the last 1-2 ms (16, 13, 7, 0 chunks
running in the last three); the process gets 12-13 cores during the check under this load (16 workers and the import
thread on 18 cores, so on a quiet machine at most one core is idle). What follows the last chunk is serial: at main,
the import catching up (0.4-1.4 ms; 3-6 ms when the import thread is descheduled under load, which raising its QoS to
user-interactive did not change), the last finishing and joins (0.5), the driver's bookkeeping (0.3), the signature
consts' check (1.3-1.4), lowering's start (0.25), partition (0.5) and the shard threads' start and setup (0.8): the
shards start lowering 4.1 ms (median of 21) after the last chunk, at 3 cores on average. That gap, plus one idle core
during the check, is all a full overlap could win: about 4 ms quiet, a little more under load. Design B would buy that
with every `Tcx` access going through a branch; a pipelined start gets most of it, so B is not worth building.

**The pipelined start, as built** (`typed_run.rs` `AfterImport`, `session.rs` `check_sig_consts_on`, the driver's
`SigBeside`, `shards.rs`, `shards/claim.rs`, `shards/done.rs`):

- The signature consts are checked on the import thread after the middle chunk's import (a fixed point, so the
  interner's ids do not depend on timing), where it has time to spare; they are prepared by then (4.6-7.4 ms into the
  check, the check point at 21-24 ms). The interner's order changes (the "type check" hash now includes them);
  std hello's executable does not.
- The check's leftover (emptied) bodies are dropped on a thread of their own (0.3 ms after the last chunk).
- Lowering has no partition: the roots are one queue that the shards take runs from (a 32nd of what is left, at least
  16 roots: long runs first, short ones last), and the shard threads are started in a tree (four from the driver's
  thread, each starting three) instead of one after another.
- The entry wrapper (`build_entry`, after the merge) runs const evaluation on the driver's context, whose evaluator
  had not run yet: it now takes a shard's scratch modules and stacks, already faulted in (0.7-1.4 -> 0.33 ms).

Interleaved runs, main (2be1100) against this, medians of 21 at load 9-11, in ms after the last chunk is checked:
shards start lowering 4.10 -> 2.18, lowering ends 36.83 -> 32.84; from the check's start to lowering's end 73.7 ->
67.8. Per stage (21 runs, load 7-9): type check + session 39.2 -> 38.7, lower 36.4 -> 33.5. Behavior: gates, M4 9/9,
the same executable for 4, 9 and 16 threads.

Left between the last chunk and lowering: the import catching up (0.4-0.6 quiet), the finishing and joins (0.3), the
driver's bookkeeping and lowering's start (0.5), the shard setup (0.8, mostly 16 interner copies at once). Next, if
wanted: the import done by whichever worker finishes the next chunk in order (no thread to be descheduled), and the
shards' interner copies made from the import's last state while the driver finishes (they need it only once lowering
starts).

**The import by whichever thread finds the next chunk** (2026-12-12, agent "strip"; `typed_run.rs` `ImportCx`): a
worker that has checked a chunk imports it and every later chunk already checked, if it is next in order, unless
another thread is at it (that one looks again after letting go); the calling thread makes the destination interner
and imports what was checked meanwhile, then finishes chunks with the workers. The work after the middle chunk's
import runs on whichever thread imports it, at the same point. Results identical (the interner, envs and typed hashes
and the signature consts' hash, at 4, 8 and 16 threads). From the last worker's end to the stage's end, medians of 21
at load 12-14: 1.80 -> 1.19 ms and 1.94 -> 1.24 ms (two series); the stage itself within noise.

## Pending (from the fourth round): verified and committed in the fifth

The check beside the env table and the lowering refinements, saved as patches when the GPU tripwire stopped the fourth
round, are committed (`4f5cc11`, `11c30a3`). With the check beside the table, `CONCORDE_BODY_HASH=1` prints the same
`type check` hashes as main (types 84191 / 0ce087bf0ec54327, pool 207496 / 1e52193d1b632e27, envs 8294 /
83ab558dd91be941, typed 54143 / e4421c2c36040a47) for `CONCORDE_ENV_TABLE` unset and `=first` and for 1, 3, 4, 7 and 16
threads, and the same executable; M1 30/30, M2 18/18 (each after rerunning lone failures that left no stderr: `rustc`
itself failing, or a 4 ms SIGBUS before `main`, at load 30-60 with swap full), the oracle 10,653 / 99.13% / 515.

## Findings on the side

- (Fixed) The executable depended on interner ids: with `CONCORDE_ENV_TABLE=0` std hello's bytes differed. A listing
  of every function's op hashes (`CONCORDE_LOWER_FUNCS=<file>`) showed one function differing of 60,473:
  `core::any::TypeId::of`, whose `type_id` intrinsic was the type's interner id (also shard-local: two shards could
  give two types one `TypeId`). It is now a 128-bit hash of the type's structure (`canon::type_hash`).
- The checker's `unsupported` messages name closure stand-in defs by a process-wide counter, so their text (and the
  lowering stub reasons quoting them) varies run to run; the typed results do not (the import renumbers closures).

## Proposals for other areas

- **gpucheck / check:** env build's serial import on threads; the check started with lazy envs and the table installed
  when ready; `Session::fill` taking `Arc`s from the importer; the panicked-chunk retry path (`attempt_typed`) clones the
  caller's interner, so it must not run while an import mutates it (it does not: `typed_run.rs` imports into a copy).
- **fixed / front:** collect before body paths for everything but items inside bodies (so the solver world, tables and
  env table can start in the body-paths GPU window); the splice on threads (11 ms, one thread); adapt without the 80 MB
  copy (5 ms of page faults); the loader's level barrier (23 ms).
- **prog / lowering internals:** the `extern "unadjusted"` stub (done, one match arm in `call.rs`); phase A's static
  order as a property of the merged module, so phase A can go.
- **concorde-cpu pools:** idle workers park at once now (system time halved, no wall change).
