# The floor: what this machine can do, and the road to it

Hardware reference for the M5 Pro (6 "Super" + 12 "Performance" CPU cores, 20-core Metal GPU, 48 GB unified memory,
16 KiB pages, macOS 26.4): primitive costs, the size of a std build's work, stage floors, and the GPU-first path to the
floor (`docs/GPU-FIRST.md`, `docs/MEGAKERNEL.md`, `docs/ALIEN-TECH.md`).

## Summary

| | Wave-50 std hello (`32efa00e`, default `Mode::On` borrowck) | practical floor | hard floor |
| --- | ---: | ---: | ---: |
| build, exec to exit, lock wait out | 118.6 ms (`113.1 ms` `--fast`; `98.5 ms` / `92.3 ms` internal) | about 40 ms | about 28 ms |

- **Today's CPU algorithms cannot go below ~110 ms** even spread perfectly over 16 cores: reaching the 40 ms floor
  needs both leaner per-item work AND shifting data-parallel bulk passes onto the GPU.
- **GPU-First bulk passes + flat unified-memory columns (`docs/GPU-FIRST.md`, `CommandBatch` + `Len::device`,
  `concorde_gpu::awake`).** Porting branchy CPU-shaped interpreters to the GPU with per-round host round trips loses,
  but reformulating passes as whole-build bulk operations over flat unified-memory columns (scans, sorts, joins, binary
  searches, pointer jumping) wins decisively: the GPU executes **3,850 dependent loads/us** (5-10x+ 16 CPU cores),
  runs bulk method probing at **2.6-3.2x 16 CPU cores** (0.87 ms for all 43k std calls), bulk parallel unification in
  **0.60 ms**, and bulk interning in **3.0 ms** without serial merges. With single-command-buffer `Len::device`
  indirect dispatches keeping dependent rounds on the GPU (~1.3 us/step) and `concorde_gpu::awake` cutting boundary
  waits 2-3x (~30 us), the GPU handles lexing, body parsing, resolution, collection, co-checking, shard merge, and
  dead-stripped codegen while CPU cores run file I/O, macro expansion, complex trait solving, NLL borrow checking, and
  lowering concurrently.
- **Overlap only helps across independent units.** Overlapping CPU work with GPU bulk passes (and hiding serial tails)
  recovers the full chip; overlapping two 16-thread CPU stages merely shares the same cores.
- **At the floor, Concorde's full zero-cache rebuild (~45-60 ms + Cargo's 15-20 ms) beats rustc's incremental debug
  rebuild (160-270 ms) by 2-4x.** For current verified Waves 25-37 build, runtime, and binary-size benchmarks (where
  Concorde Default `-O0` already sweeps 4/4 Axis-A benchmarks faster than `-O3`-prebuilt `rustc`), see
  `docs/ALIEN-TECH.md`.

## The machine's primitive costs

**CPU memory** (1 GiB faulted buffers, load 15; GB/s = 10^9 B/s, copy counts both):

| threads | 1 | 2 | 4 | 6 | 8 | 12 | 16 | 18 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| read | 59 | 104 | 141 | 137 | 129 | 199 | 196 | 186 |
| write | 100 | 196 | 202 | 203 | 195 | 229 | 230 | 229 |
| write zeros | 169 | 213 | 211 | 216 | 194 | 234 | 230 | 241 |
| copy (read + write) | 95 | 141 | 127 | 160 | 179 | 215 | 223 | 214 |

Dependent random loads (1 thread): 3.9 ns within 1 MiB, 105 ns within 8 MiB, 162 ns within 32-256 MiB, 202 ns within
1 GiB.

**Page faults** (512 MiB fresh anonymous memory, 16 KiB pages, load 20):

| layout | threads | us per page (all threads) | GB/s of pages |
| --- | ---: | ---: | ---: |
| one mapping | 1 | 1.05-1.24 | 13-16 |
| one mapping, shared | 4 / 8 / 16 | 0.76-0.89 / 0.78-0.87 / 0.63-0.70 | 18-26 |
| a mapping per thread | 4 / 8 / 16 | 0.38-0.43 / 0.30-0.45 / 0.29-0.40 | 37-57 |
| 1 MiB mappings, round robin | 16 | 0.23-0.30 | 55-70 |

A whole page written on first touch costs 1.20-1.23 us (13 GB/s) vs 0.33-0.58 us warm (28-49 GB/s); `munmap` costs
0.24-0.43 us/page on 1 thread. Faults on one mapping serialize (16 threads = 1.6x); per-thread mappings scale ~4x.

**Atomics and wakes** (load 20; 128-byte cache lines):

| threads | 1 | 2 | 4 | 8 | 12 | 16 | 18 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fetch_add` own line, ns | 1.9 | 1.9 | 1.8-1.9 | 1.9-3.2 | 2.2-3.2 | 2.5-3.4 | 2.7-4.2 |
| `fetch_add` shared line, ns | 1.9-2.0 | 13-14 | 26-37 | 57-62 | 89-92 | 117-120 | 128 |
| CAS loop shared line, ns | 4.5-4.7 | 29-50 | 126-131 | 233-246 | 336-384 | 455-484 | 501-536 |

Spinning ping-pong between two cores: 140-147 ns. Park/unpark wake: 3-4.3 us (p90 13-75 us under load). Pool broadcast
to 18 workers: 61 us median (p90 336 us).

**Std source files** (warm page cache, 1,038 files, 25.1 MB; median 6.2 KB, 4 largest 7.5 MB):

| | 1 thread | 12 threads |
| --- | ---: | ---: |
| `open` + `close` only | 10.7 ms | 4.1 ms |
| `read` into faulted buffer / fresh mapping | 15.1 / 16.3 ms | 4.3 / 5.0 ms |
| `mmap` + read all pages + `munmap` | 18.6 ms | 5.0 ms |

Floor of getting sources into memory is the 1,038 `open` syscalls (~4 ms on 12 threads).

**GPU** (M5 Pro 20-core, load 25):

| operation | cost |
| --- | --- |
| tiny command buffer, commit -> CPU sees store | 95-129 us cold; **29-31 us** with `concorde_gpu::awake` |
| dependent dispatches inside one command buffer / `stage` lease | **0.8-1.3 us** each |
| streaming 256 MiB: write / read / copy | 264 / 267 / 270 GB/s |
| random 4-byte gathers (16M into 256 MiB) | 1,633 / us |
| dependent cache-missing load step (whole GPU) | 233 ns/lane, **3,850 steps/us** |
| branchy interpreter step (whole GPU) | 360-500 ns/lane, 1.2-1.5k steps/us |
| first command buffer binding fresh 256 MiB buffer | 3.6 ms CPU-touched / 7.9 ms untouched; 0.17 ms after |
| device + queue / all pipelines at boot | 3.2-9.5 ms / 13.6 ms from exec (beside loader) |

**What follows:**
- Keeping data in flat unified-memory columns avoids copies between CPU (190-240 GB/s) and GPU (265-270 GB/s).
- Lookup-shaped bulk passes over flat columns run at **2,700-3,850 steps/us** (2.6-10x 16 CPU cores) by hiding memory
  latency with massive thread occupancy; branchy per-item interpreters lose (~1.2-1.5k steps/us).
- Multi-round GPU stages stay inside bounded `CommandBatch` chains with `Len::device` indirect dispatches (~1.3 us/step)
  and cross to the CPU only at stage boundaries (~30 us with `concorde_gpu::awake`).
- Reusing unified-memory arenas avoids 1.0-1.6 us first-touch page faults on the critical path.

## Workload sizes (std hello)

| what | count |
| --- | ---: |
| source files, bytes | 1,038 files, 25.5 MB loaded + 2.3 MB macro-generated text |
| tokens | 3.73M lexed, 7.62M after expansion |
| syntax nodes | 720k header nodes; 2.69M arena (2.51M spliced); 1.56M body nodes |
| expansions | 23,564 in 7 item rounds; 13,624 `macro_rules!` calls |
| items, defs, impls, imports | 129,129 items, 119,408 defs, 20,683 impls, 8,414 imports |
| paths | 261,935 header paths, 386,210 body path queries |
| bodies | 54,516 (43,161 fns, 11,355 const/static initializers) |
| param envs | 8,298 envs, 247,687 clauses |
| type check | ~1.39M item attempts, 224k root goals (69k reach solver `drive`) |
| lowered | ~62k functions, ~2.37M ops (16 B each: 38 MB), ~630k blocks |
| output (Wave 37) | 2.46 MiB default / 1.96 MiB stripped (~9.7k functions reached from `main`) |

## Floors, stage by stage

- **Practical floor**: lean per-item work on the best unit inside the real stage dependencies.
- **Hard floor**: lean work divided by combined CPU+GPU throughput, ignoring dependencies.

| stage | practical floor | hard floor | what bounds the floor |
| --- | ---: | ---: | --- |
| exec .. main | 1.5 ms | 0.5 ms | `dlopen` Metal on helper thread (dyld init) |
| load (read, lex, header parse, modules, cfg) | 6 ms | 3 ms | 1,038 `open` syscalls (~4 ms) + 5 module levels beside GPU boot |
| item expansion | 5 ms | 2 ms | 3.9M output tokens + latency-bound macro waves (DFS collapses waves) |
| bodies (parse + expand) | 5 ms | 2 ms | 2.5M body tokens (GPU early batch beside CPU) + body macro rounds |
| splice | 0.5 ms | 0.3 ms | 65 MB flat column write |
| resolve, header paths, collect, body paths | 3 ms | 1.5 ms | 648k path lookups (~6.5M loads at 3,850/us = 1.7 ms GPU) in one lease |
| tables and prep | 2 ms | 1 ms | 150k table entries + 248k env clauses + <1 ms serial tail |
| type check | 10 ms | 6 ms | 1.56M body nodes split across CPU workers + GPU `co_check` |
| borrow check (`concorde-borrowck`) | 0 ms (overlapped) | 0 ms | CPU-only NLL bitset dataflow (default ON) running off the critical path beside lowering |
| lower | 6 ms | 4 ms | build-wide layout/instance tables + parallel emission (~40 ns/op) |
| codegen, link, sign | 1 ms | 0.3 ms | compacted dead-stripped GPU codegen + fused SHA-256 (~3.6 ms today) |
| exit | 1 ms | 0.3 ms | lean ~400 MB working set teardown |
| **whole build** | **~40 ms** | **~28 ms** | **vs rustc's 51-65 ms with prebuilt std (34 ms linker)** |

One schedule at the ~40 ms practical floor (ms from exec):

```
 0.0-1.5   exec .. main (Metal loaded on helper); device/queue by 6-8, pipelines by 10 (beside)
 1.5-7     read + lex all files (open-bound), header parse + module levels as files arrive
 7-12      item expansion (round 0 wide, then DFS-collapsed waves)
 12-17     bodies: GPU early batch beside CPU + body macro rounds
 17-20     resolve, paths, collect in one GPU lease | CPU: flatten bodies, solver world, envs
 20-21     tables' tail
 21-35     check (CPU + GPU co_check) overlapped with lowering + CPU borrowck beside lowering
 35-38     lowering tail + dead-stripped GPU codegen + link + sign
 38-40     exit (lean resident working set)
```

## Remaining gaps toward the 40 ms floor

1. **Front-end dependent rounds (`concorde-front`, `concorde-expand`, `concorde-lex`, `concorde-syntax`)**: GPU
   prefix-scan brace-tree lexing for O(1) body skipping, deeper DFS macro expansion to eliminate pool-wake round
   barriers, and chaining `resolve -> header_paths -> collect -> body_paths` inside a single bounded `CommandBatch`
   with `concorde_gpu::awake`.
2. **GPU-first bulk type checking (`concorde-check/src/gpu2`)**: expand `gpu2::co_check` coverage over flat unified
   columns inside bounded `CommandBatch` + `Len::device` dispatches while CPU workers check remaining bodies
   concurrently.
3. **Build-wide lowering tables + pre-lowering polymorphization (`concorde-lower`, `concorde-layout`)**: compute
   layouts and resolved instances once per build, shrink per-shard world queries, and move hot emission paths toward
   bulk column passes (`docs/ALIEN-TECH.md`).
4. **Proc-macro host execution (`concorde-driver/src/pm`)**: zero-copy shared-memory token columns and in-memory
   `MAP_JIT` execution to eliminate host Mach-O disk writes and IPC serialization on derive-heavy Cargo projects.
5. **Threadgroup-fused `cg_emit` + SHA-256 (`concorde-codegen`)**: hash 4 KiB `__text` pages directly from threadgroup
   SRAM during emission so large binaries (e.g. 380-crate Bevy) avoid re-reading `.text` from DRAM.
