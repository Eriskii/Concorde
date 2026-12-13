# The floor: what this machine can do, and the road to it

Hardware reference for the M5 Pro (6 "Super" + 12 "Performance" CPU cores, 20-core Metal GPU, 48 GB unified memory,
16 KiB pages, macOS 26.4): primitive costs, the size of a std build's work, stage floors, ranked gaps, real Cargo
projects, and the GPU-first path to the floor (`docs/GPU-FIRST.md`, `docs/MEGAKERNEL.md`).

**Measurement context:** baseline numbers below were taken under load (load average 10-25, GPU shared with other jobs),
with cross-process GPU-lock waits subtracted (`total - ctx`). On a quiet machine CPU stages run 10-25% faster
(`SPEED.md`); rustc's hello took 93 ms under load vs 51 ms quiet.

## Summary

| | today (std hello, load 10) | practical floor | hard floor |
| --- | ---: | ---: | ---: |
| build, exec to exit, lock wait out | 225 ms (quiet: 205-212) | about 40 ms | about 28 ms |

- **Today's CPU algorithms cannot go below ~110 ms** even spread perfectly over 16 cores: the build does 1.75 s of user
  CPU and 0.5 s of system CPU (21.4G instructions). The floor needs 3-4x less work per item AND shifting data-parallel
  bulk passes onto the GPU.
- **GPU-First Stage Interpreter + flat unified-memory columns (`docs/GPU-FIRST.md`, `concorde_gpu::stage`,
  `concorde_gpu::awake`).** Porting CPU-shaped branchy interpreters to the GPU with per-round host round trips loses,
  but reformulating compiler passes as whole-build bulk operations over flat unified-memory columns (scans, sorts,
  joins, binary searches, pointer jumping) wins decisively: the GPU executes **3,850 dependent loads/us** (5-10x+ 16
  CPU cores), runs bulk method probing at **2.6-3.2x 16 CPU cores** (0.87 ms for all 43k std calls), bulk parallel
  unification in **0.60 ms**, and bulk interning in **3.0 ms** without serial merges. With `concorde_gpu::stage`
  keeping dependent rounds on the GPU (~1 us/step) and `concorde_gpu::awake` cutting boundary waits 2-3x (~30 us),
  the GPU takes lexing, body parsing, resolution, collection, bulk type checking, layout/instance tables, codegen, and
  borrow checking while CPU cores handle file I/O, serial glue, and host-side lowering/macros concurrently.
- **Overlap only helps across independent units.** Overlapping CPU work with GPU bulk passes (and hiding serial tails)
  recovers the full chip; overlapping two 16-thread CPU stages merely shares the same cores.
- **The largest gaps for real Cargo projects are not in the std build.** A program with derives pays its macro host's
  back end and runs derives slower than rustc's build of the same macros because generated code is `-O0` stack-slot IR
  (3-40x slower than rustc's debug builds, which link an optimized std).
- **At the floor, Concorde's full rebuild (~45-60 ms + Cargo's 15-20 ms) beats rustc's incremental debug rebuild
  (160-270 ms) by 2-4x, with zero cache.**

## The machine's primitive costs

M5 Pro: 6 "Super" and 12 "Performance" cores, a 20-core GPU, 48 GB of unified memory, 16 KiB pages, macOS 26.4.

**CPU memory** (1 GiB buffers already faulted, load 15; GB/s = 10^9 bytes, copy counts both):

| threads | 1 | 2 | 4 | 6 | 8 | 12 | 16 | 18 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| read | 59 | 104 | 141 | 137 | 129 | 199 | 196 | 186 |
| write | 100 | 196 | 202 | 203 | 195 | 229 | 230 | 229 |
| write zeros | 169 | 213 | 211 | 216 | 194 | 234 | 230 | 241 |
| copy (read + write) | 95 | 141 | 127 | 160 | 179 | 215 | 223 | 214 |

Dependent random loads, one thread: 3.9 ns within 1 MiB, 105 ns within 8 MiB, 162 ns within 32-256 MiB, 202 ns within
1 GiB.

**Page faults** (512 MiB fresh anonymous memory per run, one byte written per 16 KiB page; two runs,
load 20):

| layout | threads | us per page (all threads) | GB/s of pages |
| --- | ---: | ---: | ---: |
| one mapping | 1 | 1.05-1.24 | 13-16 |
| one mapping, shared | 4 / 8 / 16 | 0.76-0.89 / 0.78-0.87 / 0.63-0.70 | 18-26 |
| a mapping per thread | 4 / 8 / 16 | 0.38-0.43 / 0.30-0.45 / 0.29-0.40 | 37-57 |
| 1 MiB mappings, dealt round robin | 16 | 0.23-0.30 | 55-70 |

A whole page written at its first touch: 1.20-1.23 us (13 GB/s); written again 0.33-0.58 us (28-49 GB/s): the zero fill
and the fault are two thirds of a first write. `munmap`: 0.24-0.43 us per touched page on one thread. Faults on one
mapping serialize (16 threads get 1.6x one thread); a mapping per thread scales to about 4x.

**Atomics and wakes** (load 20; 128-byte lines):

| threads | 1 | 2 | 4 | 8 | 12 | 16 | 18 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fetch_add` on its own line, ns | 1.9 | 1.9 | 1.8-1.9 | 1.9-3.2 | 2.2-3.2 | 2.5-3.4 | 2.7-4.2 |
| `fetch_add` on one shared line, ns per op per thread | 1.9-2.0 | 13-14 | 26-37 | 57-62 | 89-92 | 117-120 | 128 |
| CAS loop on one shared line, ns | 4.5-4.7 | 29-50 | 126-131 | 233-246 | 336-384 | 455-484 | 501-536 |

One line passed between two spinning cores: 140-147 ns per round trip. Waking one parked thread (park/unpark round
trips, two runs): 6.0-8.6 us per round trip (p90 13-75 us under load), so 3-4.3 us a wake. The pool's broadcast
(load 24): the last of 18 workers starts after 61 us (p90 336), of 8 after 31 us (p90 298), of 2
after 12 us.

**The std graph's files** (warm page cache, load 24): 1,038 files, 25.1 MB (median file 6.2 KB, the
four largest 7.5 MB):

| | 1 thread | 12 threads |
| --- | ---: | ---: |
| `open` + `close` only | 10.7 ms | 4.1 ms |
| `read` into a buffer already faulted | 15.1 | 4.3 |
| `read` into a fresh mapping | 16.3 | 5.0 |
| `mmap`, a read of every page, `munmap` | 18.6 | 5.0 |

The files cost about 10 us each on one thread and the bytes only 4.4 ms of it: the floor of getting the sources in is
the 1,038 `open` calls, about 4 ms on 12 threads.

**GPU** (the GPU 67% busy with other processes, load 25):

| | |
| --- | --- |
| command buffer with one one-thread dispatch, commit to completion seen | 129 us spinning, 141 us blocking; 1.7 us of GPU time |
| dependent one-thread dispatches inside one command buffer | 0.77-0.86 us each (GPU); 1.04 us each of wall at 1,000 |
| streaming 256 MiB: write / read / copy | 264 / 267 / 270 GB/s |
| random 4-byte gathers (16M into 256 MiB) | 1,633 per us |
| first command buffer binding a fresh 256 MiB buffer | 3.6 ms if the CPU touched it (14.6 ms per GiB), 7.9 ms if not (31.8 ms per GiB); 0.16-0.18 ms after |

From earlier agents (GPU-SAFETY.md, SPEED.md): a dependent cache-missing load step 233 ns, 3,850 steps per us for the
whole GPU; branchy interpreter steps 360-500 ns, 1.2-1.5k steps per us; the device and queue 3.2-9.5 ms after exec on
the boot thread, every pipeline by 13.6 ms; the clocks need about 10 ms of load to ramp (the first 8 ms at a fifth).

**What follows from these numbers:**

- Streaming: the GPU streams at 265-270 GB/s vs 190-240 GB/s on all CPU cores; keeping data in flat unified-memory
  columns avoids copies between them.
- Branchy interpreter code vs bulk table-driven passes: per-item CPU-shaped interpreters lose on the GPU (~1.2-1.5k
  branchy steps/us), whereas lookup-shaped bulk passes over flat columns (scans, sorts, joins, binary searches:
  `docs/GPU-FIRST.md`) run at **2,700-3,850 steps/us**, beating 16 CPU cores by 2.6-10x because the GPU hides memory
  latency with massive thread occupancy.
- Round trips: a cold CPU-GPU round trip costs 100-150 us (cut to **30 us** by `concorde_gpu::awake::Awake`), whereas a
  dependent dispatch inside one command buffer or `concorde_gpu::stage` lease costs **~1 us** (`docs/MEGAKERNEL.md`).
  Multi-round GPU stages stay inside bounded `stage` leases and meet the CPU at stage boundaries only.
- A fresh page costs 1.0-1.6 us on first touch; prefaulting or reusing unified-memory arenas takes page-fault system
  time off the critical path.
- A pool wake costs 60 us before all 18 workers run (300 us at p90 under load): dependent CPU waves pay it every time.

## The work of one build (std hello)

**Sizes** (this build: `--timings`, `front_timing --bodies`, `/usr/bin/time -l`; TYPES.md for the body nodes):

| what | count |
| --- | ---: |
| source files, bytes | 1,038 files, 25.5 MB loaded + 2.3 MB of text macros made |
| tokens | 3.73M lexed, 7.62M after expansion |
| syntax nodes | 720k header nodes loaded; 2.69M in the arena (2.51M after the splice); 1.56M in bodies |
| expansions | 23,564 in 7 item rounds; 13,624 `macro_rules!` invocations in 99 dependent waves (item and body rounds) |
| items, defs, impls | 129,129 items, 119,408 defs, 20,683 impls, 8,414 imports |
| paths | 261,935 header paths, 386,210 body path queries |
| bodies | 54,516 (43,161 fns, 11,355 const and static initializers) |
| param envs | 8,298 envs, 247,687 clauses |
| check | 884 chunks, about 1.39M item attempts, 224k root goals (69k reach the solver's `drive`), 59k new types imported |
| lowered | 62,135 functions (40,204 non-generic, 19,693 generic instances, 1,276 closures, 835 drop glue, 93 shims), 2,367,372 ops (16 bytes each: 38 MB), 629,655 blocks |
| output | code bound 34.6 MB; executable 5.93 MB (9,747 functions reached from `main`) |
| process | 21.4G instructions, 9.49G cycles (IPC 2.26), user 1.71 s, system 0.52 s, 113k page reclaims (1.77 GB), peak footprint 2.19 GB |
| allocations | 3.26 GiB in 18.4M calls inside spans; `realloc` moved 0.28 GiB |

**Per stage** (one traced build, `timeline.py` of `CONCORDE_TRACE`, load 10-15; user and
system ms are the process's CPU inside each stage's window on the driver thread, so work beside a stage counts in it):

| stage | wall | user CPU | system | faults (MB) | allocated |
| --- | ---: | ---: | ---: | ---: | ---: |
| exec .. main | 5.4 | 2.5 | 2.2 | 759 (12) | |
| load | 34.9 | 135 | 95 | 19.3k (302) | 407 MB |
| expander start, item rounds | 29.1 | 93 | 88 | 23.7k (370) | 54 MB |
| bodies (parse and expand every body) | 35.5 | 137 | 82 | 12.5k (195) | 84 MB |
| splice | 8.5 | 62 | 13 | 2.3k (37) | |
| chain: resolve, header paths, body paths, collect (the side job: flatten ahead) | 24.8 | 106 | 38 | 16.1k (252) | 80 MB |
| tables and bodies prep | 22.3 | 150 | 36 | 13.6k (212) | 138 MB |
| type check | 40.3 | 529 | 44 | 14.2k (221) | 1,265 MB |
| lower | 44.8 | 494 | 65 | 10.8k (168) | 1,006 MB |
| codegen + link + sign | 6.3 | 43 | 17 | 0.2k (4) | 34 MB |
| total | about 250 (lock wait out) | 1,751 | 480 | 114k (1.77 GB) | 3.26 GB |

(Faults and user/system time from one trace.)

Spread perfectly over 16 cores, today's user CPU alone is 109 ms (139 with the system time): the front 33 ms, tables and
prep 9, the check 33, lowering 31, codegen 3.

## Floors, stage by stage

- **Today**: `--timings` medians of 9 std hello builds at load 10 (`total - ctx` 213.6 ms, wall minus the lock 225.0).
- **Today's work / 16**: the stage's user CPU spread over 16 cores: the current algorithms with perfect parallelism.
- **Practical floor**: lean work per item (below), on the best unit, inside the dependency structure (dependent rounds,
  barriers, the order of stages), on this machine. Estimates, not measurements.
- **Hard floor**: lean work divided by the throughput of the CPU and the GPU together, perfectly parallel, ignoring the
  dependencies.

| stage | today | today's work / 16 | practical floor | hard floor |
| --- | ---: | ---: | ---: | ---: |
| exec .. main | 4-5 (in "exit" below) | - | 1.5 | 0.5 |
| load (read, lex, header parse, modules, cfg) | 24.5 | 8.4 | 6 | 3 |
| item expansion (adapt, rounds) | 24.0 | 5.8 | 5 | 2 |
| bodies (parse and expand) | 30.1 | 8.6 | 5 | 2 |
| splice | 7.9 | 3.9 | 0.5 | 0.3 |
| resolve, header paths, collect | 22.7 | 6.6 | 3 | 1.5 |
| tables and bodies prep | 14.4 | 9.4 | 2 | 1 |
| type check | 37.0 | 33 | 10 | 6 |
| lower | 40.0 | 31 | 6 | 4 |
| codegen, link, sign | 4.5 | 2.7 | 1 | 0.3 |
| exit (wall - total, exec .. main included) | 12.2 | - | 1 | 0.3 |
| **whole build** | **225** | **109 (+30 system)** | **about 40** | **about 28** |

**Lean work per item, and where each number comes from:**

- *Load.* The files: 4.1-5.0 ms on 12 threads, bound by `open` (above). Lexing: 2.5 ns per byte, the CPU lexer's own
  rate (2.8 ms for core, alloc and std on all cores: ARCHITECTURE.md), 63 ms of CPU for 25 MB, 4 ms on 16 cores; the
  header parse at 3 ns per token (the CPU parser's interpreter is 8.2-9 ns per token today, SPEED.md; a native parser
  3x faster) 11 ms of CPU. The module tree is a dependent chain of five levels (core's `core_arch` files start at level
  4, about 11.9 ms today); at the floor each level costs its files' read and lex, about 0.5-1 ms. Practical 6 ms,
  most of it beside the device's creation, which ends at 6-10 ms anyway.
- *Expansion.* 3.9M tokens made; at about 10 ns per output token for match, transcription and hygiene (the matcher is
  3-5 ns per step today) 39 ms of CPU, 2.5 ms on 16 cores. The dependency structure is 7 item rounds and 99 dependent
  waves today: at 20 us per wave (a claimed job without a pool wake) about 2 ms, plus the longest single jobs (one
  645 us `macro_rules!` call over 2,945 tokens). Practical 5 ms.
- *Bodies.* About 2.5M body tokens parsed at 3 ns and their 13 dependent macro rounds (0.2-0.3 ms each at the floor).
  Practical 5 ms.
- *Splice.* 2.51M nodes, about 65 MB written once: 0.3 ms at the CPU's bandwidth; practical 0.5 ms, or none if the
  expander writes the final layout.
- *Resolve, header paths, collect, body paths.* 648k path lookups and 119k defs, about 10 dependent loads each: 6.5M
  steps at 3,850 per us is 1.7 ms of GPU. Import rounds (4) and collect's rounds (16) as dependent dispatches inside
  one command buffer cost microseconds. Practical 3 ms.
- *Tables and preparation.* About 150k table entries at 50 ns and 248k env clauses at 100 ns: 33 ms of CPU, 2 ms on 16
  cores; the serial tail (synthetic params, opaque types, anonymous consts) at the floor under 1 ms.
- *Check.* 1.56M body nodes. Today 529 ms of user CPU, 340 ns per node, with no dominant category (TYPES.md). The
  lean checker's cost per node is the largest guess here: 100 ns (one pass that generates and solves, variables in flat
  per-body arrays, a read-only shared interner with per-worker overlays instead of 16 copies, types built and interned
  once per chunk), 156 ms of CPU, 10 ms on 16 cores. The GPU as a co-checker (a fifth of the nodes, task 7) makes it
  about 7-8. The hard floor counts the GPU's 1.2-1.5k branchy steps per us as about 4 more cores: 6 ms.
- *Lower.* 2.37M ops. Today 494 ms of user CPU, 209 ns per op; emission itself is 10-15%. The rest is per-shard world
  queries. With build-wide layout and instance tables computed once (6.8k distinct types, ~22k instances;
  `docs/GPU-FIRST.md`), the walk becomes table lookups plus GPU emission: ~40 ns/op, 95 ms of CPU, 6 ms on 16 cores.
- *Codegen.* 35 MB of code bound written and 38 MB of ops read: 0.3 ms of bandwidth. The GPU back end measured 2.2-2.7
  ms of GPU for the whole module (`SPEED.md`); once dead-stripping lands on GPU (`concorde-codegen`), placement,
  emission, relocations, unwind tables, and SHA-256 page hashes run in one command buffer (~1-2 ms).
- *Exit.* Standard process exit; shrinking the working set from ~1.3 GB resident to ~400 MB reduces OS teardown
  proportionally (~2-4 ms).
- *Startup.* 3.6-5.4 ms from exec to `main` today (dyld with the Metal frameworks linked; the boot constructor starts
  at 3.2 ms). A binary that loads Metal with `dlopen` on a helper thread reaches `main` in about 1 ms and starts the
  reads there.
- *Page faults.* The lean world holds about 400 MB (28 MB of sources, 7.6M tokens at 14 bytes, 2.7M nodes at 25 bytes,
  1.56M typed nodes, the interner, 38 MB of ops, 35 MB of code, tables): 25k pages, 30 ms of CPU at 1.2 us, prefaulted
  on the cores the boot window leaves idle. Today: 113k faults and 480-570 ms of system time.

**The whole build at the floor.** Lean work: about 575 ms of CPU (load 125 with the `open` calls, expansion 40, body
parse 10, splice 5, resolve and collect 65, tables and envs 33, check 156, lower 95, codegen 20, faults 30). On 16
cores 36 ms; with lexing, resolution, collection, half of emission and code generation on the GPU, the CPU's share is
about 410 ms: 26 ms, plus 0.5 ms to `main` and about 1.5 ms of dependent rounds no unit can shorten: **about 28 ms**.
With the dependencies, one schedule (ms from exec):

```
 0.0-1.5   exec .. main (Metal loaded on a helper thread); device and queue by 6-8, pipelines by 10 (beside)
 1.5-7     read and lex all files on 16 threads (open-bound), header parse and module levels as files arrive
 7-12      item expansion: round 0 wide (1.4M tokens, about 2 ms on 16 cores), then latency-bound waves
 12-17     bodies: parse (GPU early batch beside the CPU) and 13 macro rounds
 17-20     resolve, paths, collect in one GPU command buffer | CPU: flatten bodies, solver world, env clauses
 20-21     tables' tail
 21-35     check (16 CPU threads; the GPU co-checks a fifth of the nodes) and lowering of checked chunks, sharing
           the cores; layout and instance tables and emission on the GPU
 35-38     lowering's tail, code generation's tail (functions emitted as lowered), placement, hashes, write
 38-40     exit (little resident; teardown not waited for)
```

That is **about 40 ms**, against rustc's 51 ms (quiet) for the same program with its precompiled std, 34 ms of which is
the system linker.

## The gaps, ranked

Today (load 10) against the practical floor, std hello:

| rank | where | today | floor | gap | what bounds it today |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | the front (load .. collect) | 110 | 20 | 90 | dependent rounds that wake the pool, the CPU parser's interpreter, page faults (a third of the front's CPU is system time), a GPU chain of 22 ms with CPU waits between its parts, the splice |
| 2 | lower | 40 | 6 | 34 | every shard's world queries (layouts, `mono`, instance resolution); 209 ns per op |
| 3 | check | 37 | 10 | 27 | 340 ns per node of flat, branchy work; 16 interner copies |
| 4 | tables and prep | 14 | 2 | 12 | the serial tail, the env table's workers, the wait for every body's paths |
| 5 | exit and startup (`wall - total`) | 12 | 2.5 | 10 | about 1.3 GB resident torn down; dyld with Metal linked |
| 6 | codegen | 4.5 | 1 | 3.5 | the emit of every op after the merge |

For real Cargo projects two gaps are larger than all of these (next sections): **a program with derives pays
350-380 ms more than the std hello under the same load** (the macro host's back end, the derives' execution, a second
splice, resolve and collect of the whole world), and **the programs Concorde builds run 3-40x slower than rustc's debug
builds**.

## The big changes

Each with what it saves (std hello at load 10 unless said otherwise), its evidence and its risk.

1. **The proc-macro path** (saves 250-350 ms on a serde or toml program, about 1.4 s on zerocopy). The derives run in
   the host one after another, each 5-100 ms (`CONCORDE_PM_LOG`: serde's `Deserialize` 18-40 ms for 12-64 input tokens;
   zerocopy's `FromBytes` 57-102 ms), while the compiler's CPU idles (0.08-0.27 cores in that window). They are
   independent per item: N host processes (or threads) with the invocations dealt by item and the outputs placed in the
   fixed order take the window to its longest derive. Against rustc's build of the same macros the host is at least
   7.5x slower (zerocopy's 68 derives 1.2 s; rustc's whole incremental rebuild, derives included, 162 ms): the host's
   code (next item) or the bridge, to be found with the host's own counters. The host's back end (150-170 ms under load:
   tables, the check, lowering and code generation of the whole host world, then its start) is on the path because the
   host's lowering is whole before it starts; lowering first what the host's `main` reaches (pmshare2's proposal:
   every body still lowered once per run) takes about 40 ms off. The program's second splice, resolve and collect of the
   whole world (37-50 ms) could append the program's crates to the host's tables. Risk: medium; output order and
   hygiene must not depend on which host ran a derive.
2. **Code that runs like rustc's debug build** (programs 3-40x faster, derive hosts with them; compile cost about +1-3
   ms). `floor_bench`'s small programs, medians of 3 at load 18: `vecsum` (a collect and two iterator sums over 20M
   `u64`s) 3,087 ms against rustc's debug build's 294, `fmt` (300k `writeln!` into a `String`) 1,151 against 28, `push`
   (3M `String::push` and `lines`) 1,163 against 50, `btree` (300k `BTreeMap` updates) 1,018 against 70.
   rustc's debug build links an optimized std, so the fair target is "user code at -O0, std as if optimized": stencils
   that keep values in registers across ops of a block, inlining of small functions at lowering (iterator `next`, `len`,
   `deref`), `memcpy`/`memset`/`memcmp`/`memchr` as libSystem calls or wide stencils. Risk: high (miscompiles), but
   every M-set and the cargo corpus compare outputs with rustc's.
3. **The front's rounds** (saves about 45 ms). Expansion runs breadth first: a round expands every ready invocation,
   then the next round finds the calls in their outputs (99 waves, 7 item rounds, 13 body rounds, each waking the pool:
   60-300 us). Expanding a macro's output depth first on the worker that made it (when the output's calls resolve to
   macros already defined, which is true for std's tt-munchers and builtins) removes most waves; a fixed crew that
   claims work without a wake for the front's short waves; one parse call per round instead of per wave; the CPU parser
   natively instead of an interpreter (3x); the front's faults (a third of its CPU is system time) gone with
   per-thread mappings and pages reused across rounds. Risk: medium-high: textual macro scoping and hygiene must give
   rustc's results (the front digest and the oracle check it).
4. **Lowering from build-wide tables, emission on the GPU** (saves about 25 ms, more for generic-heavy user code: rayon
   adds 30 ms of lowering to std hello's, indexmap with serde 24). Layouts (6.8k distinct types computed 17k times
   across shards), instances (`resolve_instance` ~95k times for 22k instances), and node types computed once per build
   in bulk passes (`docs/GPU-FIRST.md`), then consumed by GPU emission via `concorde_gpu::stage`.
5. **GPU-first bulk type checking (`docs/GPU-FIRST.md`) + leaner CPU checker** (saves ~25 ms). Flat unified-memory
   body columns, `concorde_gpu::stage` running bulk generation, `punify`, kind-grouped item kernels, `gpu2::probe`
   method joins, `gpu2::intern` bulk interning, and semi-naive trait solving in bounded leases (~1 us/step), with CPU
   workers handling remaining bodies concurrently (`concorde_gpu::awake` keeping boundary latency at ~30 us).
6. **The process: startup, load, splice, the GPU chain, memory** (saves ~40 ms). Metal by `dlopen` on a helper (main
   at ~1 ms), big `core_arch` files read and lexed first (with the bounded GPU lexer), resolve + header paths + collect
   in `concorde_gpu::stage` leases with buffers made resident in the boot window, and smaller working-set footprint
   (system time 0.5 s -> under 0.2 s).

## Real Cargo projects

Interleaved Cargo builds (5 rounds): each corpus program built by Cargo with Concorde as `$RUSTC` (the libraries write
manifests), then its own invocation run again with `--timings`, interleaved with the std hello, 5 rounds, load
18.5-21.6, the GPU lock's wait taken out. Bodies, functions and ops are the build's counts; sources are every non-std
file the program's crates read.

| program | non-std sources | bodies | functions | ops | total - ctx | beyond std hello |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| std hello | 1 file | 54,516 | 62,135 | 2.37M | 231.9 ms | - |
| c36_syn (syn 3, parsing) | 63 files, 1.44 MB, 42k lines | +2,854 | +8,112 | +449k | 263.0 | +31 |
| c37_rayon | 152 files, 1.36 MB, 44k lines | +2,953 | +8,290 | +309k | 282.9 | +51 |
| c41_indexmap_serde | 85 files, 1.82 MB, 55k lines | +5,384 | +3,798 | +213k | 295.3 | +63 |
| p03_bytemuck (derives) | 79 files, 1.34 MB, 40k lines | +151 | +13,250 | +824k | 403.7 | +172 |
| c42_toml (serde derives) | 226 files, 3.57 MB, 110k lines | +7,203 | +26,654 | +1.62M | 588.3 | +356 |
| p02_serde_derive | 141 files, 2.36 MB, 70k lines | +4,674 | +20,955 | +1.35M | 609.2 | +377 |
| p04_zerocopy (derives) | 98 files, 2.84 MB, 77k lines | +5,248 | +19,965 | +1.16M | 1,882.7 | +1,651 |

Where the time beyond the std hello goes, per stage (ms, same runs):

| program | expand | bodies | macro host | splice | collect | check | lower | codegen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| c36_syn | +3 | +10 | - | 0 | +1 | 0 | +11 | +2 |
| c37_rayon | +1 | +2 | - | 0 | 0 | +3 | +30 | +2 |
| c41_indexmap_serde | +9 | +10 | - | +2 | +7 | +3 | +24 | +1 |
| p03_bytemuck | +52 | +19 | 167 | +5 | +10 | (host) | (host) | +1 |
| c42_toml | +140 | +64 | 149 | +8 | +12 | (host) | (host) | +5 |
| p02_serde_derive | +202 | +51 | 168 | +8 | +11 | (host) | (host) | +3 |
| p04_zerocopy | +1,312 | +106 | 161 | +8 | +14 | (host) | (host) | +2 |

(With derives the std graph's check and lowering run in the host's back end, "macro host"; the program's own check and
lowering take only its own bodies and the instances the host lacks, so their columns fall below the std hello's. With
derives the sources, functions and ops include the host's crates: the derive crates, syn, quote, proc-macro2.)

- **Without proc macros the program costs 11-17 ms per 1,000 bodies beyond std, mostly lowering.** Lowering grows
  24-115 ns of wall per added op against std's 18: user code's generic instances (rayon's, indexmap's, serde's) are
  claimed late and lowered in chains at the end, where shards run out of other work. The check grows by 0-3 ms (its
  chunks are parallel), the front by 4-20 ms (expansion and body parse in proportion to source size), collect by up to
  7 ms (serde's impls).
- **With proc macros the program costs 1.7-2.6x the std hello (8x for zerocopy), almost all of it serial**: the host's
  back end (149-168 ms), then the derives one at a time in the host ("expand" holds the wait: serde's 8 derives about
  140 ms, zerocopy's 68 derives 1.2 s), then the program's bodies, its second splice and its collect of the whole world.
  The CPU idles through the derives (0.08-0.27 cores in the trace).
- **At the floor**: the std part as above (about 40 ms), user code at lean costs (the 449k ops of syn: about 1.5 ms of
  lowering and codegen on 16 cores; its 2.9k bodies about 0.5 ms of check; its sources about 5% of the front),
  so 42-45 ms for the programs without derives. With derives: the host started after a host-first lowering (+5-8 ms),
  derives at rustc's speed on parallel hosts (serde's 8: about 2 ms), the program's crates appended to the host's
  tables (+2-3 ms): about 55-60 ms.

## The edit loop

The same runs (5 one-line edits per program: a function at the end of `src/main.rs` whose body changes
each time; dev profile; rustc's incremental cache is Cargo's default for the package; Concorde's builds traced so the
GPU lock's wait is taken out; load 14-18):

| program | rustc incremental rebuild | Concorde full rebuild |
| --- | ---: | ---: |
| c36_syn | 167 ms | 374 ms |
| c37_rayon | 266 | 344 |
| c41_indexmap_serde | 238 | 415 |
| p03_bytemuck | 168 | 506 |
| c42_toml | 215 | 668 |
| p02_serde_derive | 218 | 693 |
| p04_zerocopy | 162 | 1,928 |

Concorde has no cache by design, so its rebuild is the whole build: the libraries' manifests are fresh for Cargo
(15-20 ms of its own checks, `RESULTS.md`'s no-op column), and the program's invocation compiles everything again.
**At the floor that is 45-60 ms plus Cargo's 15-20: 60-80 ms, 2-4x faster than rustc's incremental rebuild, with nothing
cached.** Clean builds (Cargo compiling every dependency) are already faster than rustc's: rustc 1.9-4.4 s, Concorde
1.5-3.7 s with the lock wait (the libraries cost Concorde 5 ms each; its program build compiles them with std).

## Release builds

3 builds each, 5 runs of each executable (load 18-19) on three benchmarks: `nbody` (f64 loops),
`sort_hash` (sort, dedup, `HashMap` over 2M integers), `text` (300k `writeln!`, `split_once`, `parse`, a `BTreeMap` of
`String`s). Concorde's `-O` turns off debug assertions and overflow checks; it has no optimizer.

| program | rustc -O build | Concorde -O build (lock out) | run: rustc -O | run: rustc debug | run: Concorde -O | Concorde debug |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| nbody | 118 ms | 273 ms | 34 ms | 532 ms | 1,712 ms | 1,739 ms |
| sort_hash | 209 | 232 | 130 | 1,324 | 8,194 | 8,363 |
| text | 182 | 236 | 40 | 151 | 5,439 | 5,301 |

The outputs are the same. On real Cargo projects (clean `cargo build --release`, one each, lock wait
out): rustc 1.9-5.4 s, Concorde 1.1-3.1 s; their programs run 4-25 ms, mostly process start (rayon: 24 ms against 5).

So for single-file programs rustc's `-O` compile is as fast as Concorde's (rustc compiles 1 crate against a prebuilt
std; Concorde compiles 21), and its programs run 50-140x faster. Split further (rustc's debug build against
Concorde's, `fmt`, `push`, `btree`, `vecsum` above): 10-40x slower than rustc's debug builds, whose std is optimized.
The floor of Concorde's code quality with copy-and-patch is about LLVM's -O0 (Xu and Kjolstad's copy-and-patch
measurements); getting std's hot paths and iterator chains near -O needs inlining at lowering and register-cached
stencils, at a compile cost of roughly 10 ns per op on 16 cores (+1.5 ms for std hello's 2.37M ops).

## Borrow checking

Concorde has no borrow checker. Its work, from this build's sizes: 54,516 bodies (each generic body once, before
monomorphization), 1.56M typed nodes, about 2M statements' worth of IR (2.37M ops and 630k blocks after
monomorphization), median body about 30 nodes, so the bitsets of 90% or more of bodies fit in one 64-bit word.

- **As rustc does it** (MIR built per body, then NLL: liveness, borrows in scope, move paths, region inference over
  points): rustc on syn (`-Ztime-passes`, this machine) spends 354 ms in `MIR_borrow_checking` (MIR building included)
  against 202 ms in `type_check_crate`, 1,139 ms in all. Scaled to Concorde's check (529 ms of CPU) that is 300-900 ms
  of CPU: 20-55 ms on 16 cores. It does not fit beside a 40 ms build.
- **At the floor**: the checker already knows every place, adjustment, binding mode and move per node; it can emit the
  facts (a loan at node x of place p, a use, a move, a scope end) as columns while it checks, and a structured dataflow
  over the body tree (if/match/loop/break; loops take two passes) replaces the CFG: about 40 ns per node, 62 ms of CPU,
  4 ms on 16 cores, or one GPU thread per body (54k threads, mostly regular bitset work: 2-5 ms of GPU).
- **Where it fits**: off the critical path as ARCHITECTURE.md plans, beside lowering and code generation, which leave
  the GPU idle for 15-20 ms at the floor (85 ms today). A GPU borrow check of 2-5 ms fits there and adds no wall time;
  a rustc-style one on the CPU would add 20-55 ms. Its verdict must arrive before the executable is kept.
- Whether std's bodies are borrow-checked every build (as `-Zbuild-std` does) or only the program's crates is the
  user's call; the estimates above are for all bodies.

## Next-wave roadmap

Ordered by headline compile-time and runtime impact, built on `concorde_gpu::stage` + `concorde_gpu::awake` and flat
unified-memory columns (`docs/GPU-FIRST.md`):

1. **GPU-first type checker (`concorde-check/src/gpu2`, `concorde_gpu::stage`)**: body columns in shared memory,
   bulk generation + `punify` + kind-grouped item kernels + `gpu2::probe` + `gpu2::intern` running inside bounded GPU
   stage-interpreter leases while CPU cores check remaining bodies concurrently.
2. **GPU codegen dead-stripping & register-cached stencils (`concorde-codegen`)**: add per-op `op_live` mask to
   `cg_measure`/`cg_emit` so GPU codegen matches `CpuBackend::dead_strip(true)` cleanly; keep hot values in registers
   within basic blocks and call libSystem `memcpy`/`memset`/`memcmp` so generated programs and proc-macro hosts run
   near `rustc` debug speed (3-40x faster).
3. **Build-wide lowering tables + GPU emission (`concorde-lower`, `concorde-layout`)**: compute concrete layouts and
   resolved instances once per build in bulk passes, then lower/emit over unified-memory columns.
4. **Front-end dependent rounds (`concorde-expand`, `concorde-front`, `concorde-lex`, `concorde-syntax`)**: use the
   bounded GPU lexer on large files, depth-first textual macro expansion to collapse dependent waves, and
   `concorde_gpu::stage` for `concorde-resolve` / `concorde-ty` fixpoints with `concorde_gpu::awake` around waits.
5. **GPU borrow checker (`concorde-borrowck`)**: structured bitset dataflow over checker fact columns, running on the
   GPU in 2-5 ms beside lowering with zero wall-time penalty.
