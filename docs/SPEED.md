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

### Concorde v1.0.0 Headline Benchmarks (Apple M5 Pro, Wave 50 `32efa00e`, default `CONCORDE_BORROWCK=on` + strict `E0277`, warm shader cache)

| Workload | Wall Time | Internal Total | Output Size | Notes |
| --- | ---: | ---: | ---: | --- |
| `examples/hello_m3.rs` (ARM64 default `-O0`) | **118.6 ms** | 98.5 ms | 2,099,000 B | Full `std` graph from source; exec `2.31 ms` |
| `examples/hello_m3.rs` (`--fast`) | **113.1 ms** | 92.3 ms | 2,891,240 B | Full `std` graph from source; exec `2.26 ms` |
| `c10_hashbrown` | **152.3 ms** | 103.5 ms | 2,335,784 B | Full `std` + `hashbrown` from source |
| `c22_regex` | **204.4 ms** | 150.6 ms | 6,198,320 B | Full `std` + `regex` from source |
| `c76_tokio` | **496.6 ms** | 221.7 ms | 2,974,872 B | Full `std` + `tokio` + proc macros |
| `c80_rkyv` | **0.56 s** | — | — | Full `std` + `rkyv` + proc macros |
| `bevy_ecs` (Wave 48) | **1.39 s** (Apple) / **1.34 s** (ARM & x86) | — | — | Full `std` + `bevy_ecs` + proc macros |
| `bevy` 380-crate Cargo build (Wave 48) | **7.06 s** (Apple) / **7.35 s** (x86) | — | 77.4 MB | Full Cargo graph + proc macros; exec `30.7 ms` |
| Self-host (`selfhost.py --release --stages 2`, full 230k LOC) | **11.28 s** | — | 60,105,808 B | Stage 1 `2.16 s`, Stage 2 `9.01 s`, 100% bit-exact under default `Mode::On` borrowck |

**Verified Test Matrix (`32efa00e`):** `m1..m12` **`485/485`**, `cargo_corpus --set gate` **`32/32`**, `check_targets --all` **`7/7` (`100.00%`)**, `crate_tests` **`10/10`** (`1,832` upstream tests incl. `brotli-decompressor`, `xml-rs`, `num-traits`, `bytes`), `ci_cross_bundle` **`9/9`** Rosetta 2, `--chip-test` **`14/14`**.

### Verified Multi-Chip Apple Silicon Matrix

| Chip | Metal GPU / OS / Toolchain | Verified Results |
| --- | --- | --- |
| **Apple M1 Pro** | `Apple7`, 10-core macOS 27.3 (`rustc 1.99.1`) & 8-core macOS 14.6.1 (`rustc 1.100.1`) | 10-core: **14/14 PASS** (`246–278 ms` warm, live Rosetta 2 PASS, `TRIPWIRE: CLEAN`); 8-core: `281–301 ms` warm; Wave 50 Metal AGX `thread&` fix verified |
| **Apple M3** | `Apple9`, `Mac15,12`, macOS 26.3 (4P+4E, 16 GiB, `rustc 1.100.1`) | **14/14 PASS** (`check-only` `198.2 ms`, `--fast` `216.3 ms`, default warm `228.3 ms`, `TRIPWIRE: CLEAN`) |
| **Apple M4 Max** | `Apple9`, macOS 26.6.2 (`rustc 1.100.0`) | `160–181 ms` warm (`check-only` `160.4 ms`, `--fast` `167.5 ms`), multi-crate & `--chip-test` portability verified (dynamic `library/vendor/` discovery) |
| **Apple M5 Pro** | `Apple10`, macOS 26 | Primary dev/CI machine: `113–119 ms` warm compile, `14/14` `--chip-test`, `7.06 s` 380-crate `bevy`, `11.28 s` 2-stage bit-exact self-host |
| **Apple M6** | `Apple10`, macOS 27.0.1 (3-tier 12-core, `rustc 1.99.1`) | **14/14 PASS** (`127.8 ms` `check-only`, `134.1 ms` `--fast`, `155.5 ms` default warm) + real-world 29-crate Metal LLM inference engine (`objc2-metal`, `rayon`, `crossbeam`, `serde_json`, `minijinja`, `fancy-regex`, `memmap2`): clean `--release` **`2.36 s`** vs `rustc --release` `34.75 s` (**14.7x faster**) vs `rustc cargo check` `6.32 s` (**2.7x faster than check-only**); runtime `29.66 tok/s` vs `rustc` `29.93 tok/s` (within 1% of LLVM `-O3` + thin-LTO, 32/32 tokens bit-exact) |

### Historical per-stage breakdown reference (pre-Wave-47 baseline)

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
| external wall (process start .. exit) | 217.8 | `exec .. main` about 4 ms, the printing, and process teardown |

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
  compiled and every pipeline made (about 14 ms), all beside the loader. The constructor's threads wait for `main`
  (dyld must be done with its initializers). `concorde_gpu::awake::Awake` provides a bounded keep-awake lease when low
  CPU-GPU wait latency is needed.
- **Front** (`concorde-front`): load (persistent `Loader::shared()` pool + co-processed GPU/CPU lexing once
  `concorde_gpu::boot::is_ready()` is true), item expansion, bodies, splice (chunked parallel column copies), then
  resolve, header paths and collect (in-place scans & reused `Launch` plans) chained on the GPU. The side job
  (`pipeline::side_job`) flattens every body (`concorde_check::prep::preflat`) and finds the item nodes by token while
  the front's last GPU stages run, when the CPU would otherwise idle. Every body's paths (the GPU's share queued behind
  collect, a CPU twin's 70% beside collect) are not waited for by the front.
- **Tables** (`tables.rs`): the solver world and the tables' serial tail run on a thread of their own; the driver
  thread makes the body sources, fetches every body's paths, and as soon as the tables' thread hands out the defs puts
  the flattened bodies into the batch and the records onto them (`prepare_flat_ahead`), the block `use`s beside.
- **Param env table** (`back::env_table`, `concorde_check::gpu::env`): every def's param env, on worker threads, from
  the moment the tables put the solver world down; at the utility class until the tables are done. It reaches the check
  about 20 ms after collect.
- **Type check** (`check.rs`, `concorde_check::exec`, `gpu2::co_check`): starts as soon as the bodies are prepared,
  before the env table is done; its workers take the table at their next chunk, while `co_check` offloads eligible
  bodies to the Metal GPU in parallel with CPU `Chk` (byte-identical to the CPU twin). Chunks are imported in order by
  whichever thread finds the next one checked. Beside the check, on the driver thread: the signature consts' preparation
  (checked by the import thread after the middle chunk), lowering's module and right-sized shard allocations
  (`pipeline::Ahead`), lowering's roots; on another thread lowering's ADT table.
- **Borrow check** (`concorde-borrowck`, `docs/BORROWCK.md`): CPU-only NLL borrow checker (**enabled by default**,
  `CONCORDE_BORROWCK=on`, including closure & `async`/`gen` block bodies and `std::thread::spawn` `'static` capture
  enforcement), scheduled in parallel beside lowering via `PhaseSched` off the critical path, sharing the frozen
  interner with zero copies via `tyq::Snapshot::from_tcx(tcx)`.
- **Lowering** (`concorde-lower`, docs/LOWER.md): persistent shard workers (prewarmed via `warm_pool`) claim
  instances in a shared set (each function lowered once) with `Arc`-backed `BaseMap`s, idle shards take each other's
  work, and the merge places everything by key (the executable is the same for any shard and thread count). On GPU
  builds, `gpu_merge` (`shaders/merge.metal`) rewrites shard ops and blocks into the final `ModuleBuf` concurrently
  with `refs::replay` and `Namer` when opted in (`CONCORDE_LOWER_MERGE=gpu`), while an `Awake` lease keeps the GPU
  warm across `co_check -> lower -> codegen`.
- **Codegen** (`codegen.rs`, `concorde-codegen`): dead-stripped GPU codegen (`Backend::compile_stripped`, byte-identical
  to `CpuBackend::new().dead_strip(true)`) is **on by default** whenever `Capabilities::global().has_gpu()` is true
  (`CONCORDE_CG=cpu` forces the CPU twin). When fewer than half of the ops are live (`live_ops * 2 < m.n_ops`, e.g.
  ~18k of 2.4M ops on `std` hello), `Backend` compacts only the live ops, dense branch targets, function starts, and
  unwind record indices into persistent `Scratch` Metal buffers (`concorde_gpu::ensure_cap`), dispatching ~130x fewer
  GPU threads with zero per-call `MTLBuffer` churn on repeated compiles; outputs `<= 512 MiB` emit into a reusable
  unified-memory `GpuBuffer` and flush via parallel `pwrite`s (avoiding `MAP_SHARED` vnode wiring and `touch` faults).
  Dense modules keep the 1-bit `op_live` bitmask path. Any live function rejected by the GPU falls through seamlessly
  to the CPU stub-and-retry loop.
- **Exit**: standard process exit (normal drops and OS teardown).

A program with proc macros runs the macro host's build inside this schedule ("Proc macros").

## Memory

`concorde-driver` installs `concorde_cpu::FastAlloc` as `#[global_allocator]`: a three-tier allocator (lock-free
thread-local small-size bins, slab pages, and direct OS passthrough for large allocations) that cuts per-build
allocator contention and peak memory (`hello_m3` ~228 ms total, ~1.6 GB RSS / ~2.2 GB peak footprint; 21x–34x faster
than `rustc -Zbuild-std` and 1.55x–3.45x faster than `rustc` with prebuilt std on the Cargo corpus). The loader's
columns are handed to the expander without a copy (`Loaded::take_columns`), and `concorde_ty::solve_cpu::Tcx` stores
its frozen prefix tables (`base_ents`, `base_pool`) in shared `Arc`s so cloning an interner for check workers, env
workers, `concorde-borrowck`, and lowering shards copies **0 bytes** of the base tables (~100 MB eliminated), appending
only newly interned types/lists to per-worker `own_ents`/`own_pool` vectors.

A build touches about 2.2 GB. The front's GPU scratch pool (about 240 MB, idle since the signature consts' preparation)
is released during lowering. What costs: a first-touch page fault about 3 us under load (several mappings fault in
parallel, one mapping's faults serialize); the kernel's teardown 5-15 ms per GB of touched memory depending on the load,
per page, not per mapping. There are no superpages and no kernel prefault on arm64 macOS: prefaulting means touching on
another thread.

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
same 2,400 lines as four crates or as one crate, 276.9 against 270.7 ms (within the noise).
A library's own build writes its manifest and compiles nothing: about 5 ms.

## `--test` and Cargo

- **`--test`** adds about 12 ms (5%): libtest (421 bodies) goes through the front (about 2 ms), and the harness reaches
  much more of std than `println!` does (17.9k functions against 9.7k), which lowering (7 ms) and codegen (2 ms) pay.
- **Cargo** (`concorde cargo build|check|test|run` or `RUSTC=concorde cargo ...`): one process per crate; every library
  writes its manifest and dep-info in ~5 ms (no GPU boot), `cargo check` / `concorde check` stops cleanly after typeck
  + NLL borrowck (skipping lowering and codegen shader boot), and the final program/test/`cdylib`/`staticlib` process
  compiles the whole linked graph together. A clean build of a program with a few dependencies is its std hello plus the
  libraries' code, about 0.5 s whatever the dependencies (rustc's grows with them: hashbrown 712 ms with rustc, 548 with
  Concorde); unpinned `build.rs` scripts auto-select `opt_mode::FAST` + stripped symbols + adaptive `4..=8` thread caps.
  No-op rebuilds are Cargo's freshness check only (15-20 ms). `tools/cargo_corpus.py --runs N` measures the `110`-crate
  corpus.

## Proc macros

With the shared world (docs/ARCHITECTURE.md, "Proc macros"), the std graph is loaded, expanded, parsed, resolved,
checked and lowered once for the program and its macro host; each executable gets its own code generation. A program
of ten structs with a small derive builds in 1.28-1.35x the time of the same impls written by hand (336-349 against
258-262 ms, load 10-19, GPU-lock waits taken out); a release build (`-O`) whose proc macros share its overflow checks
1.42x. On the critical path: the host's tables, check and the lowering of what its `main` reaches, its start, then
the program's proc macros, its world's splice, resolve and collect, its tables, the remap of the host's types, its own
lowering and code generation. The host's lowering of the rest runs beside the program's front on half the shards.

A round's proc-macro invocations run side by side on several host processes (ARCHITECTURE.md, "Several hosts";
`CONCORDE_PM_HOSTS`, default `clamp(cpu_threads, 1, 16)`), so the round takes about its longest host's share. A derive's expansion
costs what the macro does in the host: 0.6-1.4 ms for a small one (`CONCORDE_PM_LOG=1` times each invocation and each
turn), 2-25 ms for serde's, 3-90 ms for zerocopy's; a function-like macro without requests to the compiler about
0.2 ms, two pipe round trips. The same invocations run in a host built by rustc take 30-50x less: the host's
own code is the cost (syn, quote, `proc_macro`'s client: std's small hot paths, allocation, copies), and the server
is 15-20% of it.

Interleaved builds against main 7c3c209b, medians of 11, load 16-26, the GPU lock's wait taken out (`total - ctx`):
p02_serde_derive 651.2 -> 497.5 ms (its program's world 199 -> 77: serde's 8 derives in one turn of about 30 ms
instead of 140), c42_toml 610.9 -> 529.3, p04_zerocopy 2,014 -> 756 (68 derives in one turn: 1.43 s -> about 0.2 s);
std hello 255.8 and 247.0. Programs with one to three small invocations (m12's p01 and p03) built 3-14 ms slower than
with `CONCORDE_PM_HOSTS=1` at load 25, within the noise there: the hosts started and not used cost CPU, not the
turn.

## How to measure

- **The scoreboard:** `concorde build file.rs --timings` (or `concorde scoreboard [file.rs]`, a std hello by default,
  which does not stop at failures) prints wall ms per stage and sub-stage, notes (the front's parts, the check's
  chunks, lowering's shards), how many bodies got through each stage, the top failure causes and what was emitted.
- **The timeline:** `CONCORDE_TRACE=<file>` writes the whole-process timeline (`concorde_cpu::trace`): spans of work per
  thread with the thread's user and system time, every GPU command buffer (named after the span that committed it,
  with its time queued), and every 500 us the process's CPU time, system time and page reclaims; one clock from
  `exec`. Off, a span costs one relaxed load. `tools/timeline.py <file>` prints the driver thread's stages with cores,
  system time, faults and GPU busy time in each, a 5 ms binned timeline, span groups and GPU buffers per committing
  span.
- **A stage alone,** repeated in one process on copies of its inputs, before the real stage, each run's wall, CPU and
  a hash of everything it produced: `CONCORDE_CHECK_REPEAT=N[,threads..]` (on the default path the env table is handed
  over at a different moment each run, and every run must print the same hash; with `CONCORDE_ENV_TABLE=first` the
  check runs on the final world) and `CONCORDE_LOWER_REPEAT=N[,shards..]` (one hash for every shard count above 1).
- **The front alone:** `cargo run --release -p concorde-front --example front_timing -- --bodies [--digest] [--repeat
  N]`.
- **Determinism:** "Determinism" above.
- **Comparisons:** interleave the binaries (A, B, A, B, ...), take medians of 7 or more, and say the load. The first
  run of a new binary compiles its shaders cold. For a speed change, compare the stages it touches and `total - ctx`
  (the front's `ctx` holds the GPU-lock wait).
- **Real programs:** `tools/cargo_corpus.py --runs N`.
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
never `0`), the fuel limits (docs/GPU-SAFETY.md), `CONCORDE_MAX_RSS_MB` (the driver aborts past this much memory,
default 10240), `CONCORDE_PROC_MACRO_TIMEOUT` (seconds a macro host may take to answer, default 120),
`CONCORDE_PM_HOSTS` (the most macro host processes a round's proc macros run on, default `clamp(cpu_threads, 1, 16)`;
`1` for macros that keep state between invocations).

**Hardware capabilities, sysroot, borrowck & backend selection:** `CONCORDE_SYSROOT=<dir>` (Tier 2 of zero-spawn
portable sysroot discovery; overridden by `--sysroot`), `--units <spec>` / `CONCORDE_UNITS=<spec>` (e.g., `all`, `cpu`,
`cpu:16`, `gpu`, `no-gpu`, `no-neon`, `threads=N` — sets `concorde_cpu::Capabilities` pinned with zero discovery
syscalls; note that front-end resolve/type collection still uses Metal GPU in v1.0 while `--units cpu` runs codegen,
check, body-parse, and borrowck CPU-only), `CONCORDE_BORROWCK=on|report|silent|off` (default `on`; `--no-borrowck` sets
`off`), `CONCORDE_STRIP_SYMS=1` (strip local `LC_SYMTAB` symbols; auto-set in `--fast`/`-Oz`/unpinned `build.rs`),
`CONCORDE_LOAD_LEX=cpu` (disable GPU co-lexing in `concorde-load`), `CONCORDE_CHECK_CPU_ONLY=1` (disable GPU
co-checking), `CONCORDE_LOWER_MERGE=cpu` (disable GPU shard-op merge in `concorde-lower`), `CONCORDE_CG=cpu` (force CPU
codegen instead of the default compacted dead-stripped GPU path).

**Used by the gates and tools:** `CONCORDE_THREADS` (worker threads; default the cores minus two, at most 16; results do
not depend on it), `CONCORDE_CHAOS=<us>` (random pauses at hand-overs, for the repeats), `CONCORDE_BOOT=0` (no GPU boot,
for builds that use no GPU: library manifests), `CONCORDE_BODY_HASH`, `CONCORDE_CHECK_REPEAT`, `CONCORDE_LOWER_REPEAT`,
`CONCORDE_TRACE`, `CONCORDE_CRASH_TRACE=1` (a crash report from before `main` on,
frames named), and the tools' own: `CONCORDE_BIN` (the
compiler `run_m1.py`, `determinism.py` and `fuzz.py` run), `CONCORDE_GATES_ORACLE` and `CONCORDE_GATES_KEEP`
(gates.sh).

**Diagnostics** (development aids, off by default):

| knob | what it does |
| --- | --- |
| `CONCORDE_ENV_TABLE=first` | the param env table built before the check (the check's repeats on the final world) |
| `CONCORDE_PANICS=1` (`=bt`) | the panics the check and lowering catch per body, printed (with backtraces) |
| `CONCORDE_TYPE_ERRORS=<file>` | every type error of every crate, one line each, lenient ones marked |
| `CONCORDE_FAIL_LIST=<file>` | every failure of the scoreboard (check verdicts, lowering's stubs, the back end's rejections), unnormalized |
| `CONCORDE_SHOW=<path substring>` | the typed bodies whose def path contains it, node by node with their types |
| `CONCORDE_EXPAND_DIAGS=1` | every failed macro expansion of the front, with its crate and tokens |
| `CONCORDE_PROGRESS=1` | a line per stage as it ends, with the peak RSS (a build that hangs or blows up) |
| `CONCORDE_PM_LOG=1` | each proc-macro invocation with its input, time, host and requests, each turn; the host reports its start, its bridge calls and its server's time per method |
| `CONCORDE_PM_TIMINGS=1` | the macro host's build prints its scoreboard |
| `CONCORDE_PM_KEEP=1` | the macro host's scratch directory (sources, executable, stub roots) is kept |

## Tried and lost

Each measured on this machine; the numbers are the reason.

- **Per-round CPU-GPU lockstep type checking** (removed): going back to the host every round (0.25-0.55 ms round
  trips, up to 29 rounds a chunk) and per-round CPU apply/uploads lost to the CPU check. Replaced by the GPU-first
  bulk-column architecture (`docs/GPU-FIRST.md`, `concorde_check::gpu2::co_check`, `CommandBatch` + `Len::device`).
- **CPU-walk + GPU-emit flat lowering** (removed): emission is 10-15% of lowering; the world queries the CPU walk made
  (layouts, instances, consts) were the rest. GPU lowering starts from build-wide layout & instance tables
  (`docs/GPU-FIRST.md`, `docs/LOWER.md`).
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
- **Spinning front crew pool**: a crew pool for the expander and CPU parser spinning 20-200 us before parking lost under
  load (bodies 41.0 -> 42.2 ms) as spinning workers took cores from busy ones.
- **Compiled native Rust match parser**: generating 2,157 bytecode instructions as Rust `match` arms gave only ~1.3x
  on one thread while adding 40s+ to rustc compile time.
- **Smaller ones:** a shard-wide memo of `Cx::mono` (uncached calls 323k -> 118k, lowering unchanged); the CPU parser's
  jobs as claimed phases (within the noise); `-Ctarget-cpu=native` on the profile-guided build (0.1 ms); the loader on
  14 or 16 workers; parallel `pwrite`s or a mapped output file (the mapping's page faults cost 7.5 ms against a 2.3 ms
  write); the GPU scratch freed on more threads beside codegen (they share the kernel's page freeing).

## Open

The big items, ranked, are FLOOR.md's ("The gaps, ranked"). Smaller ones in the driver's reach:

- Lowering's serial tail (about 6 ms at 1-3 cores): the merge's data layout (1.3-1.8 ms on one thread), the claims'
  order and rodata, the places, the strip plan, the symbols of what the executable keeps.
- Lowering's start (1.5-1.7 ms: the thread-locals' first const evaluation is most of it) and the check's import of its
  last chunks (0.5-0.7 ms).
- Making the profile-guided build the default (a profile in the repository, retrained after large merges).
- Proc macros: a derive runs 30-50x slower in the host than rustc's dev build of it, almost all in the macro's own code
  (std's small hot paths: `Vec::push` 50-65 ns, a `String` clone about 1 us, `str ==` 200 ns; codegen). The host's back
  end (130-150 ms under load: tables, the check of the whole host world, part A's lowering, its start) is the program's
  critical path; checking first only what part A's lowering reads needs a check that types bodies on demand while
  lowering reads its interner (`concorde-check`, `back.rs`). The program's lowering on the host's module costs about 30
  us of shard time per function (p02_serde_derive: 4,300 functions, 16 ms on 16 shards) against 8 for the std graph's.
  Proc macros in bodies run one at a time on the first host (`calls.rs` commits them in place); macro prints of a turn
  may interleave.
- Two builds of m3's s03_strings and m4's f77 programs once ended silently right after "another process holds the GPU
  lock; waiting" (no stderr, no crash report): not reproduced, open.
