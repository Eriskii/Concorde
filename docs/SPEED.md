# Speed: how a build spends its time

The metric (`ARCHITECTURE.md`): wall time of a fresh `concorde build main.rs` process, from start to a runnable signed
executable, with the whole std graph compiled from source on every run. The number to beat is rustc's std hello with
its precompiled std: 51 ms (`SIZING.md`). `FLOOR.md` has what this machine can do, the floor of each stage and the plan
to get there; this document is how the build spends its time today, how to measure it, and what is open.

Everything here is std hello on the M5 Pro (6 "Super" cores, 12 "Performance" cores in two clusters, 48 GB), release
build, macOS shader cache warm. The machine is shared with other agents and the user's GPU jobs, so every number says
what the load was, and builds often wait for another process's GPU lock (`--timings` puts that wait in the front's
`ctx`; the scoreboard notes it). The measurement history (the speed rounds, the front's rounds, every A/B table) is in
git: `git show 26211dcc:docs/SPEED.md`.

## Current numbers

Std hello (`examples/hello_m3.rs`, `--timings`), medians of 7 fresh builds of main at `26211dcc`, load average 9, no
GPU-lock wait:

| stage | ms | what bounds it |
| --- | ---: | --- |
| front (load .. collect, the full graph) | 108.6 | dependent whole-graph rounds; the expansion and the CPU parser on the pool, the GPU's parse, resolve, body paths and collect |
| tables (solver world, facts) | 11.9 | the solver world and the tables' serial tail; every body's paths fetched beside |
| bodies (what is left of the preparation) | 1.3 | flattened ahead beside the front, records put on beside the tables |
| type check (16 threads) | 35.6 | balanced CPU workers, about 450 ms of CPU; the param env table arrives during it |
| lower (16 shards) | 38.5 | the shards (CPU-bound on 16 threads), then a serial tail of about 6 ms (merge, data layout, strip plan, symbols) |
| codegen + link + sign | 5.7 | the emit of every op (most of it for functions the image leaves out), the page hashes, the write |
| total (main .. end of the stages) | 204.3 | |
| external wall (process start .. exit) | 217.8 | `exec .. main` about 4 ms, the printing, the release of the allocator's memory and the kernel's teardown |

Inside the front (`--timings`' `front:` note, one run at load 13): the load 22.5 ms (12 loader threads: read, lex,
header parse, modules, cfg), adapt 3.0, item expansion 26.4, the bodies 31.2 (parse and expand every body: an early GPU
batch during item expansion, the late pieces split between the GPU and the CPU twin), the splice 7.1, then resolve 9.8,
header paths 7.2 and collect 6.6 as one chain of command buffers, with every body's paths queued behind collect. The profile-guided build
(`tools/pgo.sh`) takes about 5% off the total, mostly from the check, lowering and the tables.

Per run the build does about 2.2 s of user CPU and 1-1.5 s of system time; peak footprint about 2.2 GB.

## The schedule

One build is a chain of whole-graph stages, each over every body of every crate, with the work inside each spread over
the cores and the GPU. What does not depend on a stage's end runs beside it:

- **Boot** (`concorde_gpu::boot`): from a constructor before `main`, the device and queue (about 10 ms), every library
  compiled and every pipeline made (about 14 ms), all beside the loader; the clock pump keeps the GPU busy until the
  first real work. The constructor's threads wait for `main` (dyld must be done with its initializers).
- **Front** (`concorde-front`): load, item expansion, bodies, splice, then resolve, header paths and collect chained on
  the GPU. The side job (`pipeline::side_job`) flattens every body (`concorde_check::prep::preflat`) and finds the item
  nodes by token while the front's last GPU stages run, when the CPU would otherwise idle. Every body's paths (the
  GPU's share queued behind collect, a CPU twin's 70% beside collect) are not waited for by the front.
- **Tables** (`tables.rs`): the solver world and the tables' serial tail run on a thread of their own; the driver
  thread makes the body sources, fetches every body's paths, and as soon as the tables' thread hands out the defs puts
  the flattened bodies into the batch and the records onto them (`prepare_flat_ahead`), the block `use`s beside.
- **Param env table** (`back::env_table`, `concorde_check::gpu::env`): every def's param env, on 16 threads, from the
  moment the tables put the solver world down; at the utility class until the tables are done. It reaches the check
  about 20 ms after collect.
- **Type check** (`check.rs`, `concorde_check::exec`): starts as soon as the bodies are prepared, before the env table
  is done; its workers take the table at their next chunk, and the results and the interner are those of building the
  table first. Chunks are imported in order by whichever thread finds the next one checked. Beside the check, on the
  driver thread: the signature consts' preparation (checked by the import thread after the middle chunk), lowering's
  module and the shards' allocations (`pipeline::Ahead`), lowering's roots; on another thread lowering's ADT table.
- **Lowering** (`concorde-lower`, docs/LOWER.md): 16 shards claim instances in a shared set (each function lowered
  once), idle shards take each other's work, and the merge places everything by key (the executable is the same for
  any shard and thread count). The import check (which imports libSystem lacks) runs beside the merge. The GPU's
  scratch pool is freed on a thread of its own meanwhile.
- **Codegen** (`codegen.rs`, `concorde-codegen`): the CPU back end, dead-stripping the image as `ld -dead_strip` does
  (every function is still generated and checked); a function it rejects is stubbed in place and the module generated
  again. The front's world is freed on threads of their own meanwhile, and the large blocks' reservations trimmed
  (`generate::free_beside`).
- **Exit** ("Exit" below): the allocator's memory is unmapped on 8 threads before `_exit`.

A program with proc macros runs the macro host's build inside this schedule ("Proc macros").

## Memory

The process allocator (`concorde_cpu::mem`): blocks of at most 32 KiB come from per-thread free lists in 40 size
classes over 8 MiB chunks (3-5 ns per allocation); blocks of at least 256 KiB get a mapping of their own reserved 8x
larger, so `realloc` grows them in place, and freed ones are reused. The loader's columns are handed to the expander
without a copy (`Loaded::take_columns`). Interner copies (every check worker, lowering shard and env worker copies the
interner) copy two flat tables (about 2 MB) and share the hash maps, frozen in layers (`concorde-ty` FORMAT.md, "T3").

A build touches about 2.2 GB. At its end about 1.3 GB is resident: Metal buffers about 470 MB (the module's 512 MB
ops buffer is 38 MB touched), small-block chunks about 400 MB (live to the end: the world, the typed results, the
interners), large blocks about 100 MB, malloc's regions and the images the rest. The front's GPU scratch pool (about
240 MB, idle since the signature consts' preparation) is released during lowering, the front's world during codegen.

What costs: a first-touch page fault about 3 us under load (several mappings fault in parallel, one mapping's faults
serialize); the kernel's teardown 5-15 ms per GB of touched memory depending on the load, per page, not per mapping.
There are no superpages and no kernel prefault on arm64 macOS: prefaulting means touching on another thread.
`CONCORDE_MEM=1` with `CONCORDE_TRACE` and `tools/memory.py` account for it by stage and by code site.

## Exit

After the executable is written and closed and the scoreboard printed, `concorde_cpu::exit::release_and_exit` starts 7
helper threads, suspends every other thread of the process, unmaps the large blocks and small-block chunks on 8
threads in 8 MiB pieces (about 500 MB in 3-4 ms) and calls `_exit`: the kernel's teardown is then about 3-5 ms instead
of 15-20. Nothing but `munmap` and `_exit` runs once the others are stopped, so allocator memory must never be wrapped
as a Metal buffer, and every file the build writes is complete before (the previous output's unlinking is joined,
`codegen::join_unlinks`). `CONCORDE_EXIT_RELEASE=0` returns from `main` instead.

`wall - stages` (the external wall minus `main .. end of the stages`) is about 12 ms: `exec .. main` 3.6-4.3, the
printing about 2, the release 3-4, the teardown 3-5. `CONCORDE_EXIT_STAMP=1` prints the uptime clock at `main`, at the
end of the stages and before the exit, so a parent reading the same clock (`CLOCK_UPTIME_RAW`) splits it exactly.

`CONCORDE_DETACH=1` (off; making it the default is the user's call): the process the user starts only runs the build
in a child and ends as soon as the child reports the build's end, leaving the child's release and teardown behind
(`wall - stages` 13.1 -> 9.0 ms; `exec .. main` grows by about 4 ms). A process then outlives `concorde build` for
about 10 ms and keeps the GPU lock that long; `time -l` sees the launcher's resources, not the build's.

## Determinism

Two builds of one input by one compiler must be byte-identical, at any thread count and under any load; a difference
means a race. Results never depend on which thread did what: chunks are imported in order, lowering's merge places
everything by key, ids are ranks, `TypeId` is a structural hash. gates.sh's `determinism:` line checks it three ways:

- `tools/determinism.py`: m4's f12 and f34 built 4 times each on 16, 4, 1 and the default threads, the executables and
  every stage's hash (`CONCORDE_BODY_HASH=1`: the front's digest, the bodies' preparation, the check, the signature
  consts, lowering) compared;
- std hello's check repeated in one process with the env table handed over at a different moment each run
  (`CONCORDE_CHECK_REPEAT`), and its lowering repeated on 16 and 4 shards (`CONCORDE_LOWER_REPEAT`), both under
  `CONCORDE_CHAOS` (random pauses where check workers and lowering shards take work, and shards taking each other's
  claims): one hash each;
- the front repeated in one process (`front_timing --bodies --defer --repeat 6`): one digest.

For a change to threads, pools, shards or the boot: `tools/determinism.py --set m4 --runs 4` and `--launches 20000`
(launches that end at `main`: a race of the boot constructor's threads with dyld once showed as 1 in 9,000).

What broke it before, as a guide to where races hide: the signature consts' closures numbered from a process-wide
counter while the check's workers ran (now from the import's next def); the boot threads running `dlopen` while dyld
ran image initializers (they now wait for `main`); a two-world macro host's scratch directory in its panic locations
(remapped to `concorde_pm_host/`); a thread-local count a caught panic left raised. The checker's `unsupported`
messages name closure stand-in defs by a process-wide counter, so their text varies run to run (the typed results do
not; `devaids::hash_typed` counts a message by its presence only).

## Several crates

A library is one more crate of the std graph's kind, so splitting a program into crates costs nothing measurable: the
same 2,400 lines as four crates or as one crate, 276.9 against 270.7 ms (within the noise; `tools/several_crates.py`).
A library's own build writes its manifest and compiles nothing: about 5 ms.

## `--test` and Cargo

- **`--test`** adds about 12 ms (5%): libtest (421 bodies) goes through the front (about 2 ms), and the harness reaches
  much more of std than `println!` does (17.9k functions against 9.7k), which lowering (7 ms) and codegen (2 ms) pay.
- **Cargo** (`RUSTC=concorde cargo build`): one process per crate; every library writes its manifest and dep-info in
  about 5 ms (no GPU boot), the program's process compiles everything. A clean build of a program with a few
  dependencies is its std hello plus the libraries' code, about 0.5 s whatever the dependencies (rustc's grows with
  them: hashbrown 712 ms with rustc, 548 with Concorde); a build script is one more full build. No-op rebuilds are
  Cargo's freshness check only (15-20 ms). `tools/cargo_corpus.py --runs N` measures the corpus; `tools/floor_cargo.py`
  measures real projects' extra cost over std hello, the edit loop and release builds (FLOOR.md, "Real Cargo projects").

## Proc macros

With the shared world (docs/ARCHITECTURE.md, "Proc macros"), the std graph is loaded, expanded, parsed, resolved,
checked and lowered once for the program and its macro host; each executable gets its own code generation. A program
of ten structs with a small derive builds in 1.28-1.35x the time of the same impls written by hand (336-349 against
258-262 ms, load 10-19, GPU-lock waits taken out); a release build (`-O`) whose proc macros share its overflow checks
1.42x. On the critical path: the host's tables, check and the lowering of what its `main` reaches, its start, then
the program's proc macros, its world's splice, resolve and collect, its tables, the remap of the host's types, its own
lowering and code generation. The host's lowering of the rest runs beside the program's front on half the shards.

A derive's expansion costs what the macro does in the host: 0.6-1.4 ms for a small one (`CONCORDE_PM_LOG=1` times each
invocation), 5-100 ms for serde's and zerocopy's (FLOOR.md has those numbers and the plan for them); a function-like
macro without requests to the compiler about 0.2 ms, two pipe round trips.

## How to measure

- **The scoreboard:** `concorde build file.rs --timings` (or `concorde scoreboard [file.rs]`, a std hello by default,
  which does not stop at failures) prints wall ms per stage and sub-stage, notes (the front's parts, the check's
  chunks, lowering's shards), how many bodies got through each stage, the top failure causes and what was emitted.
- **The timeline:** `CONCORDE_TRACE=<file>` writes the whole-process timeline (`concorde_cpu::trace`): spans of work per
  thread with the thread's user and system time, every GPU command buffer (named after the span that committed it,
  with its time queued), and every 500 us the process's CPU time, system time and page reclaims; one clock from
  `exec`. Off, a span costs one relaxed load. `tools/timeline.py <file>` prints the driver thread's stages with cores,
  system time, faults and GPU busy time in each, a 5 ms binned timeline, span groups and GPU buffers per committing
  span; `tools/critpath.py TRACE...` prints the windows from collect's end to codegen's end (medians over several
  traces) with the cores busy in each.
- **Memory:** `CONCORDE_MEM=1` with `CONCORDE_TRACE` adds allocation calls and bytes per span, every allocation, mapping
  and Metal buffer of at least `CONCORDE_MEM_BIG` bytes (1 MiB) with its span and return addresses, and resident memory
  by VM tag at the end (`CONCORDE_MEM=vm`: also every 16 ms); `tools/memory.py <file>` prints faults, system time,
  resident memory and allocations per stage and the large allocations by code site. It slows the build by 10-20%.
- **A stage alone,** repeated in one process on copies of its inputs, before the real stage, each run's wall, CPU and
  a hash of everything it produced: `CONCORDE_CHECK_REPEAT=N[,threads..]` (on the default path the env table is handed
  over at a different moment each run, and every run must print the same hash; with `CONCORDE_ENV_TABLE=first` the
  check runs on the final world) and `CONCORDE_LOWER_REPEAT=N[,shards..]` (one hash for every shard count above 1).
  `CONCORDE_LOWER_PROF=1` prints lowering's work by kind (about 40 ns per span, so small kinds look large: confirm
  with the repeats).
- **The front alone:** `cargo run --release -p concorde-front --example front_timing -- --bodies [--digest] [--repeat
  N]`; the item rounds alone: `--example expand_timing`.
- **Determinism:** "Determinism" above.
- **Comparisons:** interleave the binaries (A, B, A, B, ...), take medians of 7 or more, and say the load. The first
  run of a new binary compiles its shaders cold. For a speed change, compare the stages it touches and `total - ctx`
  (the front's `ctx` holds the GPU-lock wait).
- **Real programs:** `tools/several_crates.py`, `tools/cargo_corpus.py --runs N`, `tools/floor_cargo.py`,
  `tools/floor_release.py` (release builds against rustc's, compile and run time).
- **The profile-guided compiler:** `tools/pgo.sh` (about 3 minutes) builds `target/pgo/concorde`; the same
  executables, about 5% less wall.

Checking that a change keeps the output: `CONCORDE_BODY_HASH=1` prints the stages' hashes (the front's digest, the
expander's tokens, source, arena and expansions, the bodies' preparation, the check, the signature consts, lowering)
and the solver's overflow counts beside them. They must be equal across runs, thread counts, and the modes that must
not change the result: `CONCORDE_EARLY_PARSE=0` (no early body batch), `CONCORDE_BODY_PARSE=cpu` (the CPU twin of the
body parser), `CONCORDE_STAGE_SERIAL=1` (serial staging), `CONCORDE_EARLY_FLATTEN=0` (flatten in the preparation),
`CONCORDE_ENV_TABLE=first`. And the executable: two builds to the same file name in two directories (the code
signature names the file) compared byte for byte.

## Knobs

The `CONCORDE_*` environment variables that remain. Each crate's doc lists its own others; these are the driver's,
and the ones the tools, gates.sh and docs/AGENTS.md use.

**Safety and limits** (never loosened to make something pass): `CONCORDE_GPU_MAX_MS` (a command buffer's GPU time
limit), `CONCORDE_GPU_ABORT_MS` (the wait that aborts the process), `CONCORDE_GPU_LOCK` (the cross-process GPU lock;
never `0`), `CONCORDE_GPU_UNBOUNDED=1` (allows the kernels not yet time-bounded: the GPU lexer, expander and checker),
the fuel limits (docs/GPU-SAFETY.md), `CONCORDE_MAX_RSS_MB` (the driver aborts past this much memory, default 10240),
`CONCORDE_PROC_MACRO_TIMEOUT` (seconds a macro host may take to answer, default 120).

**The off-by-default paths** (docs/GPU-FIRST.md): `CONCORDE_CHECK_GPU=1` (the check's item rules on the GPU, the
lockstep kernels), `CONCORDE_FLAT=check|twin|gpu|gpucheck` (the flat lowering path; `check` compares it with the
lowerer function by function, gates.sh's `flat:` line), `CONCORDE_CG=gpu` (code generation on the GPU),
`CONCORDE_DETACH=1` (the launcher that leaves the teardown behind, "Exit").

**Used by the gates and tools:** `CONCORDE_THREADS` (worker threads; default the cores minus two, at most 16; results do
not depend on it), `CONCORDE_CHAOS=<us>` (random pauses at hand-overs, for the repeats), `CONCORDE_BOOT=0` (no GPU boot,
for builds that use no GPU: library manifests), `CONCORDE_BODY_HASH`, `CONCORDE_CHECK_REPEAT`, `CONCORDE_LOWER_REPEAT`,
`CONCORDE_TRACE`, `CONCORDE_MEM` (`CONCORDE_MEM_BIG`), `CONCORDE_CRASH_TRACE=1` (a crash report from before `main` on,
frames named), `CONCORDE_EXIT_RELEASE=0` (`pgo.sh` trains on the plain exit), and the tools' own: `CONCORDE_BIN` (the
compiler `run_m1.py`, `determinism.py` and `fuzz.py` run), `CONCORDE_GATES_ORACLE` and `CONCORDE_GATES_KEEP`
(gates.sh).

**Diagnostics** (development aids, off by default):

| knob | what it does |
| --- | --- |
| `CONCORDE_ENV_TABLE=first` | the param env table built before the check (the check's repeats on the final world; the gpu2 kernels' workload dump, `CONCORDE_GPU2_DUMP`) |
| `CONCORDE_EXIT_STAMP=1` | the uptime clock at `main`, the stages' end and the exit ("Exit") |
| `CONCORDE_PANICS=1` (`=bt`) | the panics the check and lowering catch per body, printed (with backtraces) |
| `CONCORDE_TYPE_ERRORS=<file>` | every type error of every crate, one line each, lenient ones marked |
| `CONCORDE_FAIL_LIST=<file>` | every failure of the scoreboard (check verdicts, lowering's stubs, the back end's rejections), unnormalized |
| `CONCORDE_SHOW=<path substring>` | the typed bodies whose def path contains it, node by node with their types |
| `CONCORDE_EXPAND_DIAGS=1` | every failed macro expansion of the front, with its crate and tokens |
| `CONCORDE_PROGRESS=1` | a line per stage as it ends, with the peak RSS (a build that hangs or blows up) |
| `CONCORDE_DUMP_MODULE=<file>` | the lowered module's ops and function and block starts, raw (`concorde-hw`'s probes) |
| `CONCORDE_PM_LOG=1` | each proc-macro invocation with its input, time and requests; the host reports its start |
| `CONCORDE_PM_TIMINGS=1` | the macro host's build prints its scoreboard |
| `CONCORDE_PM_KEEP=1` | the macro host's scratch directory (sources, executable, stub roots) is kept |
| `CONCORDE_LOWER_PROF=1` | lowering's work by kind ("How to measure") |

Removed, with the path each selected (the code is at `26211dcc`): `CONCORDE_ENV_TABLE=0` (no env table),
`CONCORDE_RECORDS_LATE` (the tables waiting for the body records, or the records only at the preparation),
`CONCORDE_PREP_AHEAD=0`, `CONCORDE_DEFER_BODY_PATHS=0` (every body's paths in the front), `CONCORDE_FREE_WORLD=0`,
`CONCORDE_TRIM=0`, `CONCORDE_STRIP=0` (every function written), `CONCORDE_LOWER_SHARDS`, `CONCORDE_CHECK_CHUNK`,
`CONCORDE_PM_SHARE` (`0`, `front`, `check`), `CONCORDE_PM_SPLIT`, `CONCORDE_PM_REST_SHARDS`, `CONCORDE_PM_SHARE_ENVS`,
`CONCORDE_PM_SHARE_CHECK`, `CONCORDE_EXIT_PROBE` and `CONCORDE_EXIT_PROBE_LIST` (each VM tag's memory unmapped and timed
before the exit), `CONCORDE_CG_TIME`, `CONCORDE_CODEGEN_REPEAT`, `CONCORDE_REJECT_OPS`; folded: `CONCORDE_SCORE_ALL`
into `CONCORDE_FAIL_LIST`, `CONCORDE_PM_DEBUG` into `CONCORDE_PM_LOG`. The driver no longer reads
`CONCORDE_FRONT_PUMP`.

## Tried and lost

Each measured on this machine; the numbers are the reason.

- **The check's rounds on the GPU** (`CONCORDE_CHECK_GPU=1`, kept off by default): the lockstep rounds went back to the
  host every round (0.25-0.55 ms round trips, up to 29 rounds a chunk) and a branchy GPU step costs about 500 ns; the
  CPU check is faster and the kernels lack typing rules the CPU check has. Only a fully resident round (unify, decide,
  apply, the solver's root cache, method probes and calls on the GPU: docs/TYPES.md, "The GPU-resident check") could
  win.
- **Lowering's emission on the GPU** (`CONCORDE_FLAT=gpu`, kept off): emission is 10-15% of lowering; the world queries
  the CPU walk makes (layouts, instances, consts) are the rest.
- **Code generation on the GPU** (`CONCORDE_CG=gpu`, kept off): 2.2-2.7 ms of GPU time, byte-identical to the twin,
  but binding the merged module's 512 MB of buffers costs 16 ms, and with buffers sized to the module the call would
  still be about 8 ms against the twin's 5. Code generation overlapped with lowering: the shards keep all 16 threads
  busy to their end, so emitting beside them moves the same CPU work onto the same cores (at most 2.5 ms; not built).
- **A shared interner for check and lowering** (design B of "check and lower overlapped"): what an overlap can remove
  is about 4 ms between the last chunk and the shards, and a pipelined start already took it from 4.1 to 2.2 ms.
- **Lowering in rounds** (deduplicated rounds, then a replay of phase A): every function once, but each round waited
  for its slowest shard; claims without rounds took lower 49.8 -> 36.0 ms.
- **Checking a body once per syntactic shape:** 42,348 distinct of 54,093 bodies, 12% of the nodes.
- **The pool's wake-up:** a tree of unparks and a single `os_sync_wake_by_address_all` moved nothing (the kernel puts
  woken threads on cores about 3.5 us apart, whoever wakes them); the single wake made the front's bodies 24 ms slower.
- **Classes and placement:** the driver thread at user-initiated (no change); the param env workers at utility,
  user-initiated or user-interactive throughout (the tables lost 1.5-2.3 ms at the default class; the utility class
  until the tables end is what stayed); the macro host's lowering of the rest at the utility class, or started after
  the program's proc macros (10 ms worse).
- **Smaller ones:** a shard-wide memo of `Cx::mono` (uncached calls 323k -> 118k, lowering unchanged); the CPU parser's
  jobs as claimed phases (within the noise); `-Ctarget-cpu=native` on the profile-guided build (0.1 ms); the loader on
  14 or 16 workers; parallel `pwrite`s or a mapped output file (the mapping's page faults cost 7.5 ms against a 2.3 ms
  write); the GPU scratch freed on more threads beside codegen (they share the kernel's page freeing).

## Open

The big items, ranked, are FLOOR.md's ("The gaps, ranked", "The speed wave"). Smaller ones in the driver's reach:

- Lowering's serial tail (about 6 ms at 1-3 cores): the merge's data layout (1.3-1.8 ms on one thread while 16 copy
  threads wait), the claims' order and rodata, the places, the strip plan, the symbols of what the executable keeps.
- The interner copies: every shard, check worker and env worker still copies the type and list tables (about 2 MB) at
  its start (the hash maps are shared); a copy-on-write mapping of them would take that off too.
- Lowering's start (1.5-1.7 ms: the thread-locals' first const evaluation is most of it) and the check's import of its
  last chunks (0.5-0.7 ms).
- Making the profile-guided build the default (a profile in the repository, retrained after large merges) is the
  lead's call; `CONCORDE_DETACH` as the default is the user's.
- Two builds of m3's s03_strings and m4's f77 programs once ended silently right after "another process holds the GPU
  lock; waiting" (no stderr, no crash report): not reproduced, open.
