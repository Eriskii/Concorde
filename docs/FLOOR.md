# The floor: what this machine can do, and the road to it

Agent "floor", 2026-12-13. A reference: the M5 Pro's primitive costs, the size of a build's work, a floor per stage and
for the whole build, the gaps between today and those floors ranked, the changes that would close them, real Cargo
projects (beyond the std graph's fixed cost, the edit loop, release builds), the borrow checker's size, and the speed
wave's tasks. Nothing here changes the compiler. The probes:

- `crates/concorde-cpu/examples/machine.rs`: memory bandwidth and latency, page faults, atomics, a thread's wake;
- `crates/concorde-load/examples/sources_io.rs`: the std graph's 1,038 files into memory, every way;
- `crates/concorde-gpu/examples/floor_gpu.rs`: GPU bandwidth, gathers, round trips, a fresh buffer's first binding
  (existing kernels only: fill, reduce, copy, gather);
- `crates/concorde-driver/tools/floor_cargo.py`: corpus programs against the std hello (interleaved), the edit loop
  against rustc's incremental rebuild, release builds;
- `crates/concorde-driver/tools/floor_release.py` with `tools/floor_bench/*.rs`: `rustc -O` against `concorde -O`,
  compile time and run time.

**Every number here was taken under load**: load average 10-25 from other agents' builds and gate runs, other
processes using the GPU 59-78%, and nearly every Concorde build first waited 0.2-7 s for another process's GPU lock,
which is taken out (`total - ctx`, or the lock's span in a trace). Medians unless said otherwise. On a quiet machine the
CPU stages run 10-25% faster (SPEED.md); rustc's hello took 93 ms here (min 79) against its quiet 51 ms.

## Summary

| | today (std hello, load 10) | practical floor | hard floor |
| --- | ---: | ---: | ---: |
| build, exec to exit, lock wait out | 225 ms (quiet: 205-212) | about 40 ms | about 28 ms |

- **Today's algorithms cannot go below about 110 ms** even spread perfectly over 16 cores: the build does 1.75 s of
  user CPU and 0.5 s of system CPU (21.4G instructions). The floor needs 3-4x less work per item, not more parallelism.
- **The GPU is not a big lever for most of a compiler's work on this machine.** It streams at 265-270 GB/s against
  the CPU's 190-240 GB/s (they share the memory), and runs branchy interpreter-like code at about a quarter of the
  CPU's 16-core rate. It wins at latency-bound parallel walks (3,850 dependent loads per us against about 100 for the
  CPU) and as extra capacity while every CPU core is busy. The floor uses it for resolution, collection, layout and
  instance tables, emission and code generation, and as a co-checker; not as a replacement for the CPU stages.
- **Overlap only helps across units.** The check and lowering each saturate the 16 cores; running them at once moves
  CPU work onto the same cores (SPEED.md measured 4 ms to gain). The floor's overlaps are CPU work beside GPU work, and
  work beside a dependent chain that leaves cores idle (the front's rounds, the tails).
- **The largest gaps for real Cargo projects are not in the std build.** A program with derives pays its macro host's
  back end (150-170 ms) and runs its derives one at a time and at least 7.5x slower than rustc's build of the same
  macros (serde: 8 derives in 140 ms; zerocopy: 68 derives in 1.2 s, where rustc's whole incremental rebuild, which
  runs them all again, takes 162 ms). And the programs Concorde builds run 3-40x slower than rustc's debug builds and
  50-140x slower than `-O` (rustc links an optimized std; Concorde compiles std at its -O0).
- **At the floor, Concorde's full rebuild (about 45-60 ms plus Cargo's 15-20 ms) would beat rustc's incremental debug
  rebuild (160-270 ms here) by 2-4x, with no cache.** Today it is 1.3-3x slower (340-420 ms without derives, 510-690
  with them, 1.9 s for zerocopy).

## The machine's primitive costs

M5 Pro: 6 "Super" and 12 "Performance" cores, a 20-core GPU, 48 GB of unified memory, 16 KiB pages, macOS 26.4.

**CPU memory** (`machine.rs bw`/`lat`, 1 GiB buffers already faulted, load 15; GB/s = 10^9 bytes, copy counts both):

| threads | 1 | 2 | 4 | 6 | 8 | 12 | 16 | 18 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| read | 59 | 104 | 141 | 137 | 129 | 199 | 196 | 186 |
| write | 100 | 196 | 202 | 203 | 195 | 229 | 230 | 229 |
| write zeros | 169 | 213 | 211 | 216 | 194 | 234 | 230 | 241 |
| copy (read + write) | 95 | 141 | 127 | 160 | 179 | 215 | 223 | 214 |

Dependent random loads, one thread: 3.9 ns within 1 MiB, 105 ns within 8 MiB, 162 ns within 32-256 MiB, 202 ns within
1 GiB.

**Page faults** (`machine.rs fault`, 512 MiB fresh anonymous memory per run, one byte written per 16 KiB page; two runs,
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

**Atomics and wakes** (`machine.rs atomic wake`, load 20; 128-byte lines):

| threads | 1 | 2 | 4 | 8 | 12 | 16 | 18 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fetch_add` on its own line, ns | 1.9 | 1.9 | 1.8-1.9 | 1.9-3.2 | 2.2-3.2 | 2.5-3.4 | 2.7-4.2 |
| `fetch_add` on one shared line, ns per op per thread | 1.9-2.0 | 13-14 | 26-37 | 57-62 | 89-92 | 117-120 | 128 |
| CAS loop on one shared line, ns | 4.5-4.7 | 29-50 | 126-131 | 233-246 | 336-384 | 455-484 | 501-536 |

One line passed between two spinning cores: 140-147 ns per round trip. Waking one parked thread (park/unpark round
trips, two runs): 6.0-8.6 us per round trip (p90 13-75 us under load), so 3-4.3 us a wake. The pool's broadcast
(`examples/wake.rs`, load 24): the last of 18 workers starts after 61 us (p90 336), of 8 after 31 us (p90 298), of 2
after 12 us.

**The std graph's files** (`sources_io.rs`, warm page cache, load 24): 1,038 files, 25.1 MB (median file 6.2 KB, the
four largest 7.5 MB):

| | 1 thread | 12 threads |
| --- | ---: | ---: |
| `open` + `close` only | 10.7 ms | 4.1 ms |
| `read` into a buffer already faulted | 15.1 | 4.3 |
| `read` into a fresh mapping | 16.3 | 5.0 |
| `mmap`, a read of every page, `munmap` | 18.6 | 5.0 |

The files cost about 10 us each on one thread and the bytes only 4.4 ms of it: the floor of getting the sources in is
the 1,038 `open` calls, about 4 ms on 12 threads.

**GPU** (`floor_gpu.rs 256`, the GPU 67% busy with other processes, load 25):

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

- Streaming: the GPU is 1.2-1.4x all CPU cores, and both draw on the same memory, so moving a streaming pass to the GPU
  frees the CPU's cores but not the memory system.
- Branchy, pointer-heavy code (parsers, macro matchers, checker rules): the CPU's interpreter does about 3 ns per
  instruction per core (5,300 per us on 16 cores, SPEED.md) against the GPU's 1.2-1.5k branchy steps per us. The CPU
  wins by about 4x; the GPU is worth a few extra cores when every CPU core is busy.
- Latency-bound walks over large tables (paths, defs, layouts, hash-consing): the GPU's 3,850 dependent loads per us
  are about 40x what 16 CPU cores do at 160-200 ns per miss taken one at a time (out-of-order overlap of independent
  misses narrows that to perhaps 5-10x). That is the GPU's real advantage here.
- Round trips: a CPU-GPU round trip costs 130-150 us of wall (0.25-3 ms under contention: TYPES.md, LOWER.md); a
  dependent dispatch inside one command buffer 0.8 us. Any GPU stage with rounds must keep them inside one command
  buffer (pending mk1's measurements of resident kernels, shared-memory signaling and event chains).
- A fresh page costs 1.0-1.6 us on the thread that touches it first. 113k of them is 115-180 ms of CPU; prefaulting
  on otherwise idle cores, or reusing pages, takes it off the critical path.
- A pool wake costs 60 us before all 18 workers run (300 us at p90 under load): a dependent round that wakes the pool
  pays it every time.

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

**Per stage** (one traced build, `timeline.py` and `memory.py` of `CONCORDE_TRACE`/`CONCORDE_MEM`, load 10-15; user and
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

(Faults and user and system time from one trace, allocations from one `CONCORDE_MEM=1` run: its faults agree within 3%.)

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
- *Lower.* 2.37M ops. Today 494 ms of user CPU, 209 ns per op; emission itself is 10-15% (LOWER.md, "Flat lowering":
  the twin emits round 0's 27,894 functions in 6 ms on one thread, the GPU in under 1.5 ms). The rest is the world's
  queries made per shard. With the layout table, the instance table and the node types built once per build (6.8k
  distinct types, about 22k instances) the walk becomes lookups and emission: about 40 ns per op, 95 ms of CPU, 6 ms on
  16 cores, emission on the GPU beside it. Lowering a function needs only its typed body and the signatures, so it can
  start on checked chunks, but the check and lowering share the CPU: together about 12-16 ms at the floor.
- *Codegen.* 35 MB of code bound written and 38 MB of ops read: 0.3 ms of bandwidth. The GPU back end measured 2.2-2.7
  ms of GPU for the whole module (SPEED.md); the CPU emit 2.5 ms. With functions emitted as lowered, the tail is the
  placement, patching, the 5.9 MB file and its page hashes: about 1 ms.
- *Exit.* Today 7-8 ms after the stages (`wall - total` is 12.2 with exec .. main: the release 3-4 ms, then the
  kernel's teardown of what is resident). With about 400 MB resident and a launcher that does not wait for the teardown
  (`CONCORDE_DETACH`, measured 13.1 -> 9.0 ms of `wall - stages`; the user's call) about 1 ms.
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
   across shards), instances (`resolve_instance` about 95k times for 22k instances) and node types computed once per
   build, in parallel, then read by the walk; the flat path's coverage (64% of functions, 38% of ops) grown to the
   common kinds so the GPU emits most ops while the CPU walks. Risk: medium (the flat check mode compares every function
   with the lowerer's).
5. **A leaner checker, and the GPU beside it** (saves about 25 ms). Half the per-node cost on the CPU (TYPES.md: no
   dominant category; repeated work and memory reads), a read-only shared interner with per-worker overlays, the env
   table's workers folded in; then the GPU taking the bodies it can decide entirely (22.5% of bodies today, 61% after
   porting calls, methods and obligations) with every round a dependent dispatch inside one command buffer and a body
   that needs the CPU handed back, never waited on. Risk: high (the oracle and the hashes must hold).
6. **The process: startup, load, splice, the chain, exit, memory** (saves about 40 ms). Metal by `dlopen` on a helper
   (main at about 1 ms), the big `core_arch` files read and lexed first on all cores, the splice written by the
   expander in place or as a GPU gather (2.6 ms of CPU writes), resolve, header paths and collect in one command buffer
   with buffers made resident in the boot window (a fresh buffer's first use costs 15-32 ms per GiB), body paths behind
   them; the world freed beside lowering and the teardown not waited for; one prefaulted arena per stage family
   (system time 0.5 s -> under 0.2 s). Risk: low to medium.

## Real Cargo projects

`floor_cargo.py --interleave 5`: each corpus program built by Cargo with Concorde as `$RUSTC` (the libraries write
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

The same runs (`floor_cargo.py`, 5 one-line edits per program: a function at the end of `src/main.rs` whose body changes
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

`floor_release.py` (3 builds each, 5 runs of each executable, load 18-19) on `tools/floor_bench/`: `nbody` (f64 loops),
`sort_hash` (sort, dedup, `HashMap` over 2M integers), `text` (300k `writeln!`, `split_once`, `parse`, a `BTreeMap` of
`String`s). Concorde's `-O` turns off debug assertions and overflow checks; it has no optimizer.

| program | rustc -O build | Concorde -O build (lock out) | run: rustc -O | run: rustc debug | run: Concorde -O | Concorde debug |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| nbody | 118 ms | 273 ms | 34 ms | 532 ms | 1,712 ms | 1,739 ms |
| sort_hash | 209 | 232 | 130 | 1,324 | 8,194 | 8,363 |
| text | 182 | 236 | 40 | 151 | 5,439 | 5,301 |

The outputs are the same. On real Cargo projects (`floor_cargo.py`, clean `cargo build --release`, one each, lock wait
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

## The speed wave

Seven tasks, each with its own files, ordered by the compile time they take off the headline (real Cargo projects:
task 1 about 250 ms per program with derives, tasks 2-5 20-40 ms each on every build), then task 6, whose payoff is the
produced programs' run time (3-40x) and, through task 1, the derives, then task 7 (about 5 ms); the borrow checker is
an eighth, which touches nothing the wave touches and can start beside it. Every target is an interleaved A/B against
the wave's base under the same load, std hello `total - ctx` unless said otherwise; every task keeps the gates
(AGENTS.md) and determinism. "Pending mk1": mk1's measurements of resident kernels, shared-memory signaling and
event-chained command buffers decide how GPU rounds talk to the CPU (tasks 2, 4, 6, 7).

### 1. pm: derives at rustc's speed, in parallel, and the host off the critical path

- **Files:** `concorde-driver/src/pm/**`, `concorde-expand/src/procmacro/**`, `concorde-lower/src/prior.rs`,
  `concorde-lower/src/merge.rs`, `concorde-lower/src/merge_data.rs`.
- **Target:** p02_serde_derive and c42_toml 588-609 -> 350 ms (load 20); p04_zerocopy 1,883 -> 500 ms; the derive
  window (first invocation to last output) 140 ms -> 20 ms on serde.
- **Evidence:** the tables above; `CONCORDE_PM_LOG` (5-100 ms per derive, 8 serde derives 143 ms, 68 zerocopy derives
  1.2 s); the CPU at 0.08-0.27 cores while derives run; the host's back end 149-168 ms; pmshare2's host-first proposal
  (about 40 ms).
- **First steps:** (1) count inside the host where a derive's time goes (the bridge's calls and buffers, the macro's
  own code: syn's parse, quote's output) and run the same derive in a rustc-built host to get the ratio; hand a codegen
  cause to task 6 with a reduced program; (2) N hosts (processes from the same executable), invocations dealt by item,
  outputs applied in the fixed order, so the window is the longest derive; (3) host-first lowering: what the host's
  `main` reaches lowered and merged first, the host started from it, the rest lowered beside the program's front into
  the module the program's lowering starts from (every body still lowered once per run).
- **Verify:** M12 and the cargo gate set (outputs equal rustc's), the executables identical over repeated builds and
  thread counts (`determinism.py` on M12), `floor_cargo.py --interleave` before and after.

### 2. lower: lowering from build-wide tables, emission on the GPU

- **Files:** `concorde-lower/**` except task 1's three files, `concorde-layout/**`, `concorde-driver/src/back.rs`.
- **Target:** lower 43 -> 20 ms (load 20); c37_rayon's lowering beyond std 30 -> 10 ms; `CONCORDE_FLAT=gpu` faster than
  off, then the default.
- **Evidence:** 494 ms of user CPU for 2.37M ops (209 ns per op); per shard the first computation of each layout,
  `mono` and instance dominates (LOWER.md: layouts 17,416 computed for 6,752 types, `mono` 1.2-1.5x duplicated, trait
  resolutions 1.6x); emission 10-15%; user code's instances lowered in late chains (24-115 ns of wall per added op).
- **First steps:** (1) the layout table: every concrete type the bodies and signatures name, laid out once in
  dependency levels before the shards start (on the GPU for the lookups, the layout rule on the CPU), read by every
  shard; (2) instances resolved once per build by `(callee, arguments)` in a shared table filled as claims arrive; the
  claim order made breadth-first from each root so late chains spread over shards; (3) the flat walk's coverage
  extended to drops, `match` and patterns, loops and closures (LOWER.md's list), GPU emission batches committed
  without a CPU wait between them.
- **Verify:** `CONCORDE_FLAT=check` 0 different, gates, std hello identical over runs and thread counts,
  `CONCORDE_LOWER_REPEAT` for the stage alone, `floor_cargo.py --interleave` for user code.

### 3. process: startup, the load, the splice, the GPU chain, exit, memory

- **Files:** `concorde-load/**`, `concorde-lex/**`, `concorde-resolve/**`, `concorde-ty/**` except `solve_cpu/`,
  `concorde-front/src/` `run`, `splice` (and `splice/`), `chain`, `upload`, `world`, `compat`, `inputs`, `replay`,
  `digest`, `errors`, `lib`, `side`, `concorde-cpu/**`, `concorde-gpu/**`, `concorde-driver/src/{main, pipeline}.rs`.
- **Target:** exec .. main 4-5 -> 2 ms; load 25 -> 15; splice 8 -> 2; resolve + header paths + collect 24 -> 12; exit
  (wall - total) 12 -> 4; system time 0.5 -> 0.2 s; together about -40 ms. The GPU lexer faster than the CPU's on the
  big files.
- **Evidence:** this doc's primitive costs (faults 1.0-1.6 us, one mapping serializes, a fresh buffer's first GPU use
  15-32 ms per GiB, 1,038 `open`s 4 ms on 12 threads); the trace (front system time a third of its CPU; the chain's
  parts waited for one by one); SPEED.md "Exit" (release 3-4 ms, teardown 5-15 ms per GB, `CONCORDE_DETACH` -4 ms).
- **First steps:** (1) Metal and its frameworks loaded with `dlopen` on the boot thread so `main` starts at about 1 ms
  (measure dyld's share first: `DYLD_PRINT_STATISTICS`-style counters from inside); (2) the load's big files
  (`core_arch`, `core_simd`) read and lexed first, as soon as their `mod` lines are seen, split over all cores; (3) the
  resolve chain in one command buffer with every dependent step a dispatch, its buffers sized from the splice's counts
  and made resident in the boot window.
- **Verify:** the front digest unchanged, gates, determinism (`--launches 20000` for the startup change), `exitprobe`
  splits, `memory.py` faults per stage.

### 4. front: fewer dependent rounds, a faster parse

- **Files:** `concorde-expand/**` except `procmacro/`, `concorde-front/src/{bodies, early, deferred, adapt, macros,
  cfgattr}.rs`, `concorde-syntax/**`.
- **Target:** item expansion + bodies 57 -> 30 ms (load 20); waves per build 99 -> under 30; the GPU expander's
  transcription faster than the CPU's on round 0.
- **Evidence:** 99 dependent waves, 80 of them under 70 jobs and 0.1 ms (SPEED.md ninth round); pool wakes 60-300 us
  each; the CPU parser at 3 ns per interpreter instruction, 24-60 ns per token in the front; a third of the front's CPU
  is system time.
- **First steps:** (1) depth-first expansion: a worker that transcribes an invocation expands the calls in its output
  at once when they name `macro_rules!` macros already defined and in textual scope, recording the same expansion
  order the rounds would (the digest must not change); (2) the front's short waves on a crew that spins on a claim word
  for at most a few tens of microseconds instead of waking the pool; (3) the parser's hot opcodes as native code paths
  (SPEED.md's "CPU parser's headroom" items 3 and 4).
- **Verify:** front digest identical, `CONCORDE_BODY_HASH`, gates, the oracle.

### 5. check: half the cost per node on the CPU

- **Files:** `concorde-check/**` except `src/gpu/`, its shaders and `src/typed_run.rs`; `concorde-ty/src/solve_cpu/**`;
  `concorde-driver/src/{tables, check, bodies}.rs`.
- **Target:** type check 45 -> 25 ms (load 20), its CPU 529 -> 280 ms; tables 15 -> 8.
- **Evidence:** 340 ns per node, no dominant category (TYPES.md, "The CPU check's machinery": typed results 72,
  `drive` 70, `gen_all` 61, round loop 34, drain 26 ms summed); 1,265 MB allocated inside the check (interner copies and
  growth); the tables' serial tail 4.5-5 ms.
- **First steps:** (1) a per-node cost table from `CONCORDE_CHECK_PROF` with the counts behind each category, and the
  hottest repeated work cached by body (`inst_sig` arguments, `register_preds`); (2) the interner shared read-only with
  per-worker overlays (SPEED.md's design B, now justified by the 16 copies and 1.2 GB of allocation, not by overlap);
  (3) `gen_all` and the round loop fused so a body is walked once per round.
- **Verify:** the oracle (no worse than 10,724 / 99.46% / 117), `CONCORDE_CHECK_REPEAT` hashes, gates.

### 6. codegen: code that runs like rustc's debug build

- **Files:** `concorde-codegen/**`, `concorde-driver/src/codegen.rs`.
- **Target:** `floor_bench` and the split programs at most 3x rustc's debug build's run time (vecsum 3,087 -> 1,000 ms,
  fmt 1,151 -> 100, push 1,163 -> 150); compile cost at most +2 ms; the GPU back end, from buffers sized to the module,
  no slower than the CPU twin.
- **Evidence:** run times above (3-40x rustc's debug build, 50-140x `-O`); the derive hosts' 7.5x or more (task 1); the
  GPU back end's 16 ms of residency for 512 MB of buffer capacity against 38 MB used (SPEED.md).
- **First steps:** (1) profile the four split programs by counting ops executed per stencil kind (an instrumented
  build, no samplers) to find what dominates: calls, memory traffic per value, `memcpy` loops, overflow checks;
  (2) register-cached stencils: a block's values kept in a fixed set of registers between ops instead of stack slots
  (copy-and-patch with a per-block allocation pass, about 10 ns per op); (3) calls to libSystem's `memcpy`, `memset`,
  `memcmp` for the bulk copies std makes.
- **Verify:** M1-M12 and the cargo corpus outputs equal rustc's, `floor_release.py`, the std hello's executable
  deterministic.

### 7. gpucheck: the GPU as a co-checker

- **Files:** `concorde-check/src/gpu/**`, `concorde-check`'s shaders, `concorde-check/src/typed_run.rs`.
- **Target:** the GPU decides at least 20% of the check's nodes beside the CPU workers, check -20% on top of task 5's
  (for example 25 -> 20 ms), with no CPU round trip per round (pending mk1).
- **Evidence:** bodies are independent in their variables and results (TYPES.md); 22.5% of bodies (7.3% of nodes) need
  no CPU today, 61% (39% of nodes) after porting call, method and oblig; rounds per chunk at most 29; a resident drain
  as built costs more than the whole CPU check (23-27 ms per drain round), so rounds must be dependent dispatches in one
  command buffer (0.8 us each) over compacted live items, not lane-per-body kernels with host trips.
- **First steps:** (1) route whole bodies by the census (the kinds they need) before the check starts; the GPU's set
  checked as a resident chain while the CPU checks the rest; (2) port calls (`inst_sig`, `register_preds`) to the
  resident rules with a twin, rule 0 throughout; (3) the GPU's typed results imported through the same delta path as a
  CPU chunk's.
- **Verify:** the twin against `exec::run` on every routed body, GPU = twin, the oracle and the check hashes
  unchanged, `CONCORDE_GPU_MAX_MS=100` first runs.

### 8. borrowck (beside the wave): facts from the checker, dataflow on the GPU

- **Files:** a new crate `concorde-borrowck`, `concorde-driver/src/borrowck.rs` (the hook: one call in task 3's
  `pipeline.rs`, agreed with it).
- **Target:** every body borrow-checked with no wall time added to std hello (2-5 ms of GPU beside lowering); rustc's
  borrowck errors on `tests/ui`'s borrowck cases (E0499, E0502, E0505, E0506, E0382, ...).
- **Evidence:** the section above (rustc's `MIR_borrow_checking` 1.75x its type check on syn; the GPU idle after the
  front).
- **First steps:** (1) the facts per node (loans, uses, moves, scope ends) as a pass over the typed bodies, CPU first;
  (2) structured dataflow on the CPU twin, measured on every std body (iteration maxima for fuel); (3) the kernel, one
  thread per body, rule 0.
- **Verify:** `tests/ui` borrowck cases against rustc's verdicts, no false errors on std or the corpus.

## What is not verified

- **The lean per-item costs** (3 ns per token parsed, 10 ns per expanded token, 100 ns per checked node, 40 ns per
  lowered op, 40 ns per borrow-checked node) are estimates from the nearest measured rates, not measurements. The
  check's is the largest guess. The floors depend on them.
- Nothing here was measured on a quiet machine; the floors assume quiet-machine rates for the primitives measured at
  load 15-25 (the bandwidth, fault and wake numbers would be better quiet, so the floors are not optimistic there).
- The cause of the derives' 7.5x or more and of the generated code's 10-40x against rustc's debug build is not found;
  the codegen-quality floor (about LLVM -O0) is from the copy-and-patch literature, not measured here.
- The GPU co-checker's 20% share and the borrow checker's 2-5 ms of GPU are designs, not kernels.
- zerocopy's 1.3 s of expansion is the derives' execution in the host (`CONCORDE_PM_LOG`); its 106 ms of extra body
  work and 88 ms of check were not looked into.
- Pending mk1: the floor's GPU rounds assume dependent dispatches inside one command buffer (0.8 us each) and at most a
  few CPU-GPU handoffs per stage; mk1's numbers decide what a handoff costs.
- The exit floor assumes the teardown is not waited for (`CONCORDE_DETACH`), which is the user's call.
