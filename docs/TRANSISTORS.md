# Transistors: every compute unit of the M5 Pro, measured, and the compiler's work mapped onto them

Agent "transistors", 2026-12-13. The user: "I PAID FOR EVERY TRANSISTOR SO WE'RE GONNA USE EVERY TRANSISTOR." This
is the census of the chip's compute units, what each really does at what latency, and where the compiler's work could
go. The probes are in `crates/concorde-hw` (below, "Rerunning"). The memory system, the crypto and CRC instructions,
the ray-tracing hardware, the texture units, the blit engines, the SLC and the fixed-function blocks belong to agent
"silicon" (`docs/SILICON.md`); their rows below point there.

**Every number here was taken under load:** load averages 16-25 from other agents' builds and gate runs, other
processes on the GPU (our GPU runs waited for the lock first), and every CPU probe sharing cores with them. Medians;
ranges where runs disagreed. Estimates are marked as such.

## The verdict

1. **The matrix units are real and fast, and today's compiler has no work they win.** SME2 does 2 TFLOP/s fp32, 3.9
   TOP/s int8 and 31 T one-bit products per second on the Super cluster; the GPU's tensor ops 15.6 TFLOP/s fp16 and
   28.7 TOP/s int8 (2-4x its shader ALUs); the Neural Engine 17.7 TFLOP/s fp16 from our own CLI process. But the
   compiler's graphs are sparse and small: std's 62,095 functions have 629,260 blocks and 540,201 edges (0.86 edges a
   block, 76% of functions at most 8 blocks). Their all-pairs reachability, computed by components on one CPU core,
   takes 19.5 ms for every function; for the 628 functions of 65-2048 blocks it takes 3-4 ms, while the same closures
   as dense boolean squarings take 137 ms of GPU tensor time, 505 ms of Neural Engine time plus 279 ms of CPU packing,
   and 973 ms on SME2 (its instructions alone at least 26 ms). All three are exact (equal to the CPU on every
   function); all three lose, from 9x (SME2's instructions alone) to 120-280x (the engine with its packing, SME2 as
   built), because a dense product does n^3 work where the sparse algorithm does (n + m) n / 64.
2. **The Neural Engine is reachable from Rust with no entitlement**, through the private in-memory MIL route
   (`concorde-hw` `ane.rs`, objc2 only): a program compiles in 10-45 ms (1.2-1.4 s for a 2048^2 chain, cold), the
   `aned` daemon keeps it across processes, a process loads it in 15-17 ms, and a call costs 58-90 us. Exact boolean
   arithmetic works (fp16 0/1 products, then `clip`). It is useless for today's compiler work by the numbers in (1): it
   costs the CPU more to pack a problem for it than the CPU needs to solve the problem.
3. **NEON is the unit with wins now.** Byte classification runs at 16 GB/s a core against 4 GB/s scalar, bitmasks at 13
   against 1, scans at 56-72 GB/s. Proof on today's code: lowering's newline index (`caller.rs`, 61 MB scanned per std
   build, 13.1 ms of CPU) is 3.1-3.3x faster on NEON with identical output, and the expander's line count 8-11x.
4. **SME's streaming vectors are not a second NEON.** A scan that branches on its vector results runs at 1.7 GB/s in
   streaming mode (each decision waits about 37 ns for the SME unit) against 56 GB/s on NEON. SME pays only for long
   runs of outer products or loads with no answer going back to the core.
5. **Everything can run at once.** CPU (12 threads), SME, GPU tensor ops and the Neural Engine together, 15-36 s: no
   thermal state change, the CPU and the GPU keep 95-119% of their alone rates, the Neural Engine 76-81%, and SME
   35-45%: the units a CPU thread feeds (SME, the engine's dispatch) lose that thread's core, not power.

## The units

| unit | peak (measured, one stream) | latency to start | sharing | compiler use today | verdict |
| --- | --- | --- | --- | --- | --- |
| Super cores (6), scalar | about 4.0 GHz under load (3.6-4.3), IPC 2.26 on the build (FLOOR) | none | L2 16 MiB per 6 | every CPU stage | the critical unit |
| Performance cores (12, two clusters of 6), scalar | same clocks measured; L1d 64 KiB, L2 8 MiB per 6 | none | | every CPU stage | |
| NEON (128-bit, every core) | class per byte 16.4 GB/s, bitmasks 13.1, two-byte scan 56-72, newline count 54-77 GB/s per core | none | per core | lexer runs, SHA-256 (codegen), `memchr` | **use more** (proof, tasks below) |
| SME2 (512-bit, ZA 4 KiB) on the Super cluster | fp32 1.96 TFLOP/s, fp16 4.1, int8 3.9 TOP/s, bf16 2.0, fp64 0.49, 1-bit 31.3 T/s; ZA loads 220-240 GB/s (L1/L2), 107 (DRAM) | `smstart`+`smstop` 10 ns; a call with one product and one row out 85-98 ns | one unit per cluster, its 6 cores share it (two threads on one cluster get 0.5-0.7 of a lone thread each) | none | no work at today's shapes |
| SME2 on each Performance cluster | about 3.6x less (fp32 0.94 ns an instruction) | same | as above | none | |
| Streaming SVE (vectors on the SME unit) | loads 270-450 GB/s; a branch on a vector result about 37 ns | same | as above | none | no (branchy work 30x slower than NEON) |
| GPU shader ALUs (20 cores) | fp16 (`half2`) fma 6.2 TFLOP/s, fp32 1.65 (dependent chains) | 95-117 us a command buffer, 29-57 with a keep-awake lease (MEGAKERNEL) | the GPU lock, other processes | parse, resolve, collect, lowering's emission, codegen (opt-in) | as FLOOR says |
| GPU simdgroup matrices | 8.3 TFLOP/s fp16 into fp32 | same | | none | |
| GPU tensor ops (Metal 4, the per-core neural accelerators) | fp16 15.6 TFLOP/s, int8 28.7 TOP/s (1024^3); 256^3 runs at a third of that | same | | none | no dense work found |
| Neural Engine (16 cores) | fp16 17.7 TFLOP/s (conv chains), 97 GB/s elementwise | load 15-17 ms per program per process; a call 58-90 us; compile 10-45 ms warm, 0 when `aned` has it | one command in flight machine-wide (arXiv 2606.22283; not measured here) | none | **no** (numbers above) |
| Crypto (AES, SHA-1/2/3, PMULL), CRC32 | silicon | | | SHA-256 page hashes (codegen, ARM SHA2) | `docs/SILICON.md` |
| GPU ray tracing, texture units, blit/DMA engines | silicon | | | | `docs/SILICON.md` |
| Memory: DRAM, SLC | FLOOR (bandwidth, latency); SLC size silicon | | | | `docs/FLOOR.md`, `docs/SILICON.md` |
| AMX (Apple's undocumented matrix instructions) | not probed: on M4 and later the public route to the same hardware is SME | | | | no |
| Media engines, ISP, display engine, Secure Enclave | silicon | | | | `docs/SILICON.md` |

The core counts and caches are `sysctl hw.perflevel*`: perflevel0 "Super" (6 cores, L1d 128 KiB, L2 16 MiB),
perflevel1 "Performance" (12 cores, L1d 64 KiB, L2 8 MiB per 6). There are no efficiency cores. SME, SME2, SME2p1,
`SME_F16F16`, `SME_I16I64`, `SME_F64F64`, `SME_B16B16`, `SME_BI32I32`, SVL 64 bytes; no SVE outside streaming mode.

## The measurements

### Which core a thread is on

macOS has no thread pinning, and the clocks do not tell the clusters apart under load (every QoS class measured
3.6-4.3 GHz). A dependent walk over 96 KiB does: it fits a Super core's L1d (1.0 ns a step) and not a Performance
core's (4-5 ns). Utility and background threads still landed on Super cores in 14 of 16 samples on this loaded
machine. The SME results below sort each run by the core it ran on (sampled before and after; runs where the two
differ are dropped).

### NEON (one thread, std's sources: 34.5 MB in 1,218 files)

| work | scalar | NEON |
| --- | ---: | ---: |
| class of every byte (a 256-entry table; NEON: two `tbl` over 64 bytes) | 3.95 GB/s | 16.4 GB/s |
| identifier and whitespace bitmasks, 64 bytes a step (simdjson's first stage) | 1.0 | 13.1 |
| first of two bytes, over everything (the lexer's `find2`) | 3.5 | 55.8 (71.8 four at a time) |
| first of two bytes in 4 KiB windows, 355k scans | 207 ns a scan | 18.2 ns |

Today's interner (`concorde-lex` `SymTab`, one table, one thread) over the 3.54M identifiers of the same sources
(comments and strings included; 78,269 distinct): 6.2-6.4 ns an identifier, of which the hash (`text_key`, two
multiplies) is 2.2-2.4 ns; the rest is the probe and the key compare.

Today's CPU lexer on the same sources: 68.8 ms on one thread (2.0 ns a byte, 12.1 ns a token, 5.69M tokens), 18.2 ms
on 6, 16.1 ms on 16 (under load 25: the barriers wait for descheduled threads). It already scans long runs with NEON
(`concorde-lex` `cpu/simd.rs`); its cost is the per-token automaton and the writes, 8 cycles a byte, against 0.25
cycles a byte for classifying it.

### SME2

`crates/concorde-hw/src/sme.rs`: every kernel is one `asm!` block from `smstart` to `smstop` (no Rust code runs in
streaming mode), assembled with `.arch_extension sme2` on the stable toolchain. One thread, interactive QoS, runs
sorted by core:

| instruction | work each | Super: ns each | Perf: ns each | Super rate |
| --- | ---: | ---: | ---: | ---: |
| `fmopa` fp32 | 256 mul-add | 0.261 | 0.935 | 980 G/s (1.96 TFLOP/s) |
| `fmopa` fp16 into fp32 | 512 | 0.523 | - | 978 G/s |
| `bfmopa` bf16 into fp32 | 512 | 0.502 | - | 1,020 G/s |
| `fmopa` fp16 (`za.h`) | 1,024 | 0.503 | 1.87 | 2,036 G/s |
| `smopa` / `umopa` int8 into int32 | 1,024 | 0.514-0.522 | 1.38-1.87 | 1,960-1,994 G/s |
| `smopa` int16 into int32 | 512 | 0.503 | - | 1,018 G/s |
| `smopa` int16 into int64 | 256 | 0.261 | 0.935 | 980 G/s |
| `fmopa` fp64 | 64 | 0.262 | 0.937 | 244 G/s |
| `bmopa` 1-bit (popcount of XNOR) | 8,192 bit products | 0.261 | 0.958 | 31.3 T/s |
| `fmopa` or `bmopa` into one tile (latency) | | 1.05 (4 cycles) | 0.94 | |

So the Super cluster's unit issues one outer product a cycle when four tiles rotate (one fifth as many tiles stall it
on the 4-cycle latency), and each Performance cluster's unit is about 3.6x slower.

- **Entry and exit:** `smstart` + `smstop` 9.7-9.9 ns (streaming mode only: 9.1-10.3); a whole call that enters, does
  one product, stores one ZA row and leaves 85-98 ns.
- **Bandwidth** (GB/s, Super; buffer in L1 / L2 / DRAM): `ldr za` 243 / 221 / 107, four-vector `ld1b` 452 / 272 /
  109, `str za` 176 / 162 / 86; NEON loads on the same core 120 / 90 / 70. The SME unit reads L2 faster than a core's
  NEON does.
- **Sharing:** T threads issuing for one 40 ms window: fp32 totals 545 (1 thread) -> 1,248 G mul-add/s (18 threads),
  `bmopa` 21 -> 48 T/s; two threads that both sit on the Super cluster get 0.5-0.7 of a lone thread each. That is one
  unit per cluster (three on the chip): about 31 T one-bit products per second on the Super cluster plus about 8.5 on
  each Performance cluster.
- **Streaming SVE against NEON:** the lexer's two-byte scan in streaming mode (`cmpeq`, `orrs`, a branch per 64
  bytes) runs at 1.7 GB/s against NEON's 56; in short scans 376 ns against 18. A branch on a predicate waits for the
  SME unit, about 37 ns. Streaming mode has no `MATCH`/`HISTCNT` (no FA64 here).

### The GPU's arithmetic

`crates/concorde-hw/src/gpumx.rs`, `shaders/hw_mx.metal`, `shaders/hw_tensor.metal` (Metal 4 language,
`mpp::tensor_ops::matmul2d` over tensors made inline from plain buffers, so the Metal 3 encoder path works). Libraries
compile cold in 69 and 155 ms. GPU time of each command buffer:

| work | rate |
| --- | ---: |
| shader fma, fp32 (8 dependent chains a thread) | 1.65 TFLOP/s |
| shader fma, fp16 on `half2` | 6.2 TFLOP/s |
| `simdgroup_multiply_accumulate` 8x8x8 fp16 into fp32 | 8.3 TFLOP/s |
| tensor ops fp16 into fp32, 256^3 / 512^3 / 1024^3 / 2048^3 | 4.7 / 11.8 / 15.6 / 14.4 TFLOP/s |
| tensor ops int8 into int32, same sizes | 5.3 / 19.0 / 28.7 / 23.9 TOP/s |
| boolean closure (int8 product, then `> 0`, dependent dispatches), N = 256 / 512 / 1024 / 2048 | 0.056 / 0.20 / 1.23 / 9.5 ms |

Every tensor-op result equals the CPU twin (`tests/gpumx.rs`, sizes 64-128 including ragged ones; the 256-512 runs of
the example too). The matrix units are 2-4x the shader path on dense products, and need about 512^3 of work per
dispatch to get there.

### The Neural Engine

`crates/concorde-hw/src/ane.rs`: `dlopen` of `AppleNeuralEngine.framework`, `_ANEInMemoryModelDescriptor`
`modelWithMILText:weights:optionsPlist:`, `_ANEInMemoryModel` (`compileWithQoS:`, `loadWithQoS:`,
`evaluateWithQoS:options:request:error:`), `_ANERequest`, `_ANEIOSurfaceObject`; MIL text and coremltools' weight blob
format written by our Rust; IOSurfaces made with `IOSurfaceCreate`. The route is github.com/maderix/ANE's and ANEForge's
(arXiv 2606.17090); nothing needs an entitlement or a SIP change. Findings:

- **Layout:** tensors are packed `[1, C, H, W]` from byte 0, but each row (the last axis) starts on a 64-byte
  boundary: 16 fp16 values per row gave wrong answers until rows were 32 values. Batched products (`[1, B, N, N]`
  with B > 1) do not compile (`ANECCompile() FAILED`) at these sizes. (Agent "exotic", `EXOTIC.md`: smaller batched
  products, `[1, B, 8..512, 8..512]`, compile and are exact; a program binds its inputs in the order of their names,
  not of its parameters.)
- **Exactness:** a 16-channel 1x1 convolution of small integers equals the CPU exactly; boolean closures (an fp16
  0/1 product, then `clip(0, 1)`, repeated) equal the CPU on every graph tried, up to 2048 nodes: a positive count
  stays positive however it rounds.
- **Costs** (wall, from our process):

| step | time |
| --- | --- |
| describe (MIL and weights handed over, files written) | 0.2-4 ms |
| compile, first time for a program | 105 ms (tiny conv), 30-45 ms (closures up to 512^2), 133-174 ms (1024^2 x 10), 1.19-1.45 s (2048^2 x 11) |
| compile, the compile service warm, a new program | 10-13 ms |
| compile when `aned` already has the program (another process compiled it) | 0 (`compiledModelExists`); it persists across processes |
| load, the first program of a process | 15-17 ms; later ones 2-3.5 ms |
| a call (tiny program), first / steady median / min | 190-225 / 84-91 / 58-64 us |
| elementwise relu over 8 MiB in and out | 172 us (97 GB/s) |
| 1x1 conv chains, C=S=512 L=16 / 1024 L=8 / 2048x1024 L=8 | 13.4 / 17.1 / 17.7 TFLOP/s |
| closure N=512 (9 squarings) / 1024 (10) / 2048 (11) | 0.24 / 1.85 / 22.9 ms |

### Every unit at once

`examples/hw_all.rs`: 12 CPU threads classifying bytes with NEON (L2-resident), one SME stream (fp32), the GPU's int8
tensor ops (from the main thread, bounded buffers) and the Neural Engine (a 1024-channel conv chain), each alone and
then all together. Two runs (3 s and 6 s phases):

| | CPU, 12 threads | SME, one stream | GPU tensor int8 (GPU time) | Neural Engine |
| --- | ---: | ---: | ---: | ---: |
| alone | 217 / 179 GB/s | 808 / 763 G mul-add/s | 29.0 / 29.2 TOP/s | 16.7 / 17.3 TFLOP/s |
| all at once | 212 / 213 GB/s | 283 / 345 | 28.6 / 27.7 | 13.6 / 13.1 |
| share of alone | 98% / 119% | 35% / 45% | 99% / 95% | 81% / 76% |

The thermal state (`NSProcessInfo thermalState`) stayed nominal, and the CPU's clock stayed at 3.9-4.2 GHz. No power
or clock throttling showed in 15-36 s of everything at once. What did lose: the SME stream (its thread left the Super
cluster for 30-45% of its chunks, so it fed the 3.6x slower Performance units) and the Neural Engine (its calls go
through a CPU thread and the `aned` daemon). The GPU's rate held by GPU time; by wall it dropped 5-21% (its feeding
thread). A busy CPU is what limits the other units. Power draw was not measured (`powermetrics` needs root).

## Work to unit

For each stage (FLOOR.md's sizes and costs), the unit its main operations should use and what that saves. Measured
numbers are from above; everything marked "estimate" is not measured.

| stage | main operations | best unit | why, and the saving |
| --- | --- | --- | --- |
| load: lex | classify bytes, find token ends, intern | CPU cores, **NEON** | Today 2.0 ns a byte (63 ms of CPU for 25 MB). Classification is 0.06 ns a byte on NEON, so a lexer that finds token boundaries with bitmasks (simdjson's two stages, byte-identical output) could reach about 0.6 ns a byte (estimate): about 45 ms of CPU less, 2-3 ms of wall in the boot window. Not SME (branchy), not the GPU (already the opt-in GPU lexer's job), not the engine (the CPU packing alone costs more). |
| load: interning | hash 2-16 byte keys, probe | CPU scalar (NEON at most for the hash) | Today 6.2-6.4 ns an identifier on one core, the hash 2.2-2.4 ns of it. NEON has no 64-bit multiply; hashing four identifiers at once with 32-bit multiplies could take about 1.5 ns off (estimate: about 5 ms of CPU for the build's 3.7M tokens); the probe is a cache access either way. CRC and AES hashing are silicon's to measure. |
| expansion, body parse | matcher, transcription, parser interpreter | CPU cores | Branchy, pointer-chasing: no SIMD or matrix shape. NEON for token-kind scans at most. |
| resolve, collect | latency-bound walks over tables | GPU shaders (FLOOR) | Matrix units have nothing dense here. |
| type check | per-node rules, unification, trait solving | CPU cores (GPU co-checker, FLOOR task 7) | Supertrait questions (`is_supertrait`) are a closure over a few thousand traits: components on the CPU, as below. |
| borrow check (FLOOR task 8) | gen/kill bitset dataflow and reachability per body | **CPU cores with NEON bitsets** | Measured: every std function's all-pairs block reachability by components in 19.5 ms on one core (about 1.3 ms on 16); dense squarings lose 40-280x on every matrix unit as built (the proof below). Bitsets of at most 64 locals fit a register; wider ones are NEON ORs. |
| lower | layouts, instances, walks, emission; line tables for `#[track_caller]` | CPU cores, **NEON** for the line tables | Proof below: the newline index 3.1-3.3x faster; with one table per file per build instead of per lowering context (16 shards each build their own today) the 13.1 ms of CPU becomes well under 1 ms (estimate). |
| codegen | copy-and-patch: copies, patches, page hashes | CPU NEON / GPU (FLOOR); SHA-256 on the crypto units (done) | Bandwidth-bound; the matrix units have no role. |
| exit, faults | memory | silicon | |

**Where the matrix units would win, and why none of it is in the compiler.** A dense unit wins when both inputs of a
product are dense and large: at least about 512^3 of work per call for the GPU's tensor ops and the engine, and a
problem the CPU cannot shortcut with a sparse algorithm. The compiler's relations (control flow, calls, imports, impls,
supertraits, type containment) have 1-3 edges a node; their closures and products are cheaper by components or
worklists than the dense product's n^3, on any unit we have. The estimate for a rustc-style borrow checker's densest
step (region liveness as "live variables x regions each variable's type contains") is a product of at most a few
hundred by a few hundred per big body: under a microsecond of SME2 work, but the CPU's sparse union is about as fast,
and the entry, packing and extraction costs (85-98 ns a streaming call; 58-90 us an engine call plus packing) eat the
rest. None of that was built.

## Using everything at once

On top of FLOOR.md's 40 ms schedule (its "practical floor"), with what was measured here:

```
 0.0-1.5   exec .. main; Metal on a helper thread (FLOOR)
 1.5-7     CPU (NEON): read, lex (bitmask lexer), header parse | GPU shaders: clock pump, then early batches
 7-17      CPU: expansion, bodies | GPU shaders: parse batches beside
 17-21     GPU shaders: resolve, paths, collect (one command buffer) | CPU: flatten, env clauses, tables
 21-35     CPU (16 threads): check, then lowering of checked chunks (NEON line tables: one per file, shared)
           | GPU shaders: layout and instance tables, emission, co-checking (FLOOR tasks 2, 7)
           | CPU beside lowering: borrow check with NEON bitsets (about 1-5 ms of 16 cores, estimate)
 35-40     codegen tail, hashes (crypto units), write, exit
 idle      SME2 (all three units), GPU tensor ops, Neural Engine: no dense work at these shapes
```

The measured interplay says the units can all run at once without throttling; what they cannot do is take work off
the CPU, because every candidate costs the CPU more to prepare than to do. A unit that needs a feeding thread (SME,
the engine) also needs a core, and in this schedule all 16 are busy from 21 to 35 ms.

## The proofs

### 1. All-pairs block reachability of every std function, on four units (the matrix-unit candidate)

Data: the std hello build's lowered module (`CONCORDE_DUMP_MODULE=<file> concorde build hello.rs`, a dev aid added to
`concorde-driver` `devaids.rs`), cut into one graph per function exactly as lowering's own analyses cut it
(`concorde-lower` `coro_live.rs`, `Flow::exit`: branches, conditional jumps, landing pads, falls). Block ids are in
creation order, not op order; the graphs place blocks by their first op. 0 edges leave their function.

| blocks | functions | blocks | edges |
| ---: | ---: | ---: | ---: |
| 0-8 | 47,227 | 247,796 | 153,226 |
| 9-32 | 13,002 | 197,031 | 184,121 |
| 33-64 | 1,234 | 53,766 | 58,850 |
| 65-256 | 543 | 60,367 | 69,460 |
| 257-1,024 | 69 | 37,965 | 41,634 |
| 1,025-2,627 | 20 | 32,335 | 32,910 |

The operation: the reflexive-transitive closure (block a reaches block b), what a borrow checker asks of every loan
and a liveness pass of every use. The closures are 48.6% dense (46.4M of 95.5M pairs).

| how | functions | time | equal to the twin |
| --- | --- | ---: | --- |
| today's way of walking graphs (a worklist from every block, as `is_supertrait` and the liveness worklists do), one core | all 62,095 | 177-180 ms | yes |
| components (Tarjan, sinks first, rows OR-ed), one core | all | 19.5-20.2 ms | yes (the twin) |
| boolean squarings on bit rows, one core | all | 619-685 ms | yes |
| components, one core | the 628 of 65-2,048 blocks | 3.0-4.2 ms | yes |
| GPU tensor ops: int8 squarings + threshold, dependent dispatches | the 628 | 137 ms GPU, 294 ms wall | yes, all 628 |
| Neural Engine: fp16 squarings + `clip`, one program per size (128-2048) | the 628 | 505 ms of engine calls + 279 ms of CPU packing and copies; 1.8 s to compile the 5 programs the first time | yes, all 628 |
| SME2 `bmopa` squarings (`bitmat.rs`: C and C^T each squaring, counts thresholded with NEON), one thread | the 628 | 973-975 ms (load 31: the gates ran beside); the instructions alone at least 26 ms (9.95e7 of them, 52 with C^T) | yes, all 628 |

Result: the move works (exact on every function on three new units), and it loses: 40x for the GPU's tensor units,
120x (190x with packing) for the Neural Engine, 280x for SME2 as built (9x for its instructions alone: the 4 KiB of
counts each 32 x 32 block sends back to the core, and their thresholds there, are what it spends). The CPU's sparse algorithm is the right one;
it is also 9x faster than today's way of walking graphs, which matters to the borrow checker (task 8).

### 2. Newlines on NEON (the win)

Today's code: lowering's `#[track_caller]` locations build a newline index per file per lowering context
(`concorde-lower` `caller.rs` `newlines`, 8 bytes at a time), and the expander counts newlines before a token one
byte at a time (`concorde-expand` `driver/files.rs` `locate`, `procmacro/services.rs`). A counter in one std hello
build (not committed): `newlines` ran 1,095 times over 61 MB, 1.59M newlines, 13.1 ms of CPU on the lowering shards.

NEON versions (`concorde-hw` `neon.rs`; the old code copied verbatim as the baseline; outputs compared on every file):
the index counts first (60-77 GB/s), reserves once, makes one 64-bit mask per 64 bytes and writes four positions
without a branch (simdjson's flattening). One thread, std's 34.5 MB, three runs:

| | today | NEON | |
| --- | ---: | ---: | ---: |
| newline index of every file (`caller.rs`) | 6.1-7.8 ms (4.4-5.6 GB/s) | 1.96-2.10 ms (16.4-17.6 GB/s) | 3.1-3.3x |
| newline count of every file (`locate`) | 4.35-5.5 ms (6.2-7.9 GB/s) | 0.45-0.65 ms (53-77 GB/s) | 8-11x |

In the build that is about 13 -> 4 ms of lowering's CPU (estimate from the counter and the rates), and nearly all of
it goes away if the table is built once per file per build (the lexer reads every byte already) and shared.

## Recommendations for the speed wave

Agent-sized, with the files each touches:

1. **NEON line tables** (`concorde-lower` `caller.rs`, `concorde-expand` `driver/files.rs`, `procmacro/services.rs`):
   one newline table per file per build, built with `newlines_neon` on the cores the boot window leaves idle and
   shared read-only by every lowering context and the expander. Saves about 13 ms of lowering CPU and the expander's
   repeated counts. Verify: M-sets (panic locations), `tests/ui` locations, determinism.
2. **A bitmask lexer** (`concorde-lex` `cpu/`): classify 64 bytes at a time into identifier, whitespace, quote, digit
   and punctuation masks (13-16 GB/s measured), find token starts and ends with bit operations, fall back to today's
   automaton for the rare cases (raw strings, nested comments, non-ASCII). Byte-identical output to the GPU lexer
   (`tests/cpu_vs_gpu.rs`). Target 2.0 -> 0.6-0.8 ns a byte (estimate).
3. **Borrow checker on the CPU's sparse algorithms** (FLOOR task 8): reachability and dataflow by components and
   NEON bitsets, not on matrix units (proof 1). The measured 19.5 ms on one core for every function's closure sizes
   the job: about 1.3 ms on 16 cores beside lowering.
4. **Keep the matrix units parked** with their probes: the GPU's tensor ops (Metal 4 MSL works from our runtime
   compile, 155 ms cold), SME2 (stable Rust `asm!`), the Neural Engine (`ane.rs`). Revisit when a stage has a dense
   product of at least 512^3 a call that no sparse algorithm beats; none exists in the compiler today.
5. **Feeding threads need cores** (any future SME or engine work): measured, an SME stream keeps 35-45% of its rate
   when every core is busy, because its thread is moved off the Super cluster.

## What is not verified

- Every number was taken under load 16-25, with other processes on the GPU; the matrix-unit rates are lower bounds of
  a quiet machine's.
- Power draw: not measured (`powermetrics` needs root). The all-at-once runs lasted 15-36 s; longer runs might
  throttle.
- SME2's boolean product thresholds its counts on the core (NEON); a version that thresholds in streaming mode and
  sends back bits would close part of the gap to the 26-52 ms lower bound, not the 9x to the CPU. The streaming-mode
  numbers are for the instructions measured, not for every SME2 instruction (multi-vector `fmla`/`fdot` into ZA
  vectors were not timed).
- The Neural Engine's int8 path (W8A8, `constexpr_affine_dequantize`) was not run; its batched products did not
  compile in the shapes tried; the e5rt route through Espresso was not tried.
- The bitmask lexer's 0.6-0.8 ns a byte, the line table's "under 1 ms" and the borrow checker's 1-5 ms are estimates.
- AMX was not probed; on M4 and later Apple exposes the matrix hardware through SME, and AMX instructions are
  undocumented.

## Rerunning

From the worktree, `export PATH="$(dirname $(rustup which cargo)):$PATH"`, release builds; at most one GPU process at a
time, `ls "${TMPDIR}concorde-gpu.tripped"` before and after:

- `cargo run --release -p concorde-hw --example hw_cpu -- [clock|neon|lexer|intern|sme|share]` (CPU only);
- `cargo run --release -p concorde-hw --example hw_ane -- [tiny|floor|peak|closure N K]` (the Neural Engine);
- `CONCORDE_GPU_MAX_MS=100 cargo run --release -p concorde-hw --example hw_gpu [-- cold]`;
- `CONCORDE_GPU_MAX_MS=100 cargo run --release -p concorde-hw --example hw_all [-- SECONDS]`;
- `CONCORDE_DUMP_MODULE=hello.mod target/release/concorde build hello.rs -o hello`, then
  `cargo run --release -p concorde-hw --example hw_proof -- hello.mod [cpu|ane|gpu|sme]`;
- `cargo run --release -p concorde-hw --example hw_newlines`;
- tests: `CONCORDE_GPU_MAX_MS=100 cargo test --release -p concorde-hw -- --test-threads=1`.
