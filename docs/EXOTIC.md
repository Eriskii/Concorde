# Exotic: the unusual units on real compiler work, formulated for them

Agent "exotic", 2026-12-13. Agents "transistors" (`TRANSISTORS.md`) and "silicon" (`SILICON.md`) measured every
unusual unit of the M5 Pro and found that each works and each lost on the work they tried; their verdict was "park
them". The user: "maybe think even harder how we could use all that stuff from the raytracing onwards. I'm sure we can
find something...", and "I PAID FOR EVERY TRANSISTOR". This document gives each unit the formulation it is built for
(thousands of tiny dense problems instead of a few large sparse ones; layouts a producer could write directly; work
beside the critical path) and measures it on real std data against the CPU.

The probes are `crates/concorde-exotic` ("Rerunning" below). **Every number was taken under load**: load average
15-36 from other agents' builds and gate runs, other processes on the GPU (our GPU runs first waited for the
cross-process GPU lock). Medians unless said otherwise; GPU times are the command buffers' own
(`GPUStartTime..GPUEndTime`); estimates are marked as estimates.

## The verdict

| rank | idea | unit | measured | verdict |
| ---: | --- | --- | --- | --- |
| 1 | bitset dataflow (slot liveness) of every std function | GPU shader cores, bit words | the 46,936 functions of at most 8 blocks and 64 facts: **0.04 ms of GPU**; every function up to 1,024 blocks 1.64 ms; all 62,094 3.35 ms (CPU: 7.3 ms on one core, 1.0 ms on 16) | **use** (beside lowering, where the GPU idles), for the borrow checker's and a register cache's dataflow |
| 2 | lossless texture compression under a streaming pass | GPU (texture path) | small integers in u32 words: up to 313 GB/s compressed against 206-268 from a buffer (equal in a third session); offsets equal; random words slower; the same values as u8: 2.2x the u32 buffer | **no**: narrowing the column (u8/u16) wins 2-3x deterministically; compression could stack only on GPU-written columns read more than once |
| 3 | the same dataflow on the simdgroup matrix units | GPU matrix units | 0.73 ms of GPU for the same 46,936 functions (exact) | **no**: 18x slower than bit words on the same GPU |
| 4 | the same dataflow on the Neural Engine | ANE | exact on all 46,936; 15 ms of engine time; **6.2-7.0 ms of CPU to drive and feed it** against 0.98 ms for one core to solve them; beside a build it slowed lowering by 3-5 ms and the check by 7-10 ms | **no**: feeding it costs the CPU 6-7x the work it takes off, and it is not free beside the CPU stages |
| 5 | ray tracing as lexical name resolution | RT units | not prototyped: reduces to `SILICON.md`'s measured interval stab (binary search 4-9x faster, BVH build 7-55x the queries) | **no** |
| 6 | ray tracing as the coherence broad phase of impls | RT units | not prototyped: an equality join over categorical keys, about 20k impls once per build | **no** (the data needs a dump hook; described below) |
| 7 | the Neural Engine as a scheduler's cost model | ANE | a call costs 85-140 us of wall and 20-70 us of CPU | **no**: a linear model on the CPU decides in nanoseconds |

**What the numbers say.** Boolean work loses on every matrix unit for an arithmetic reason, not a tuning one: a
64-bit OR does 64 boolean products per lane per instruction, and the matrix units do one per multiply-add (fp16 or
int8). The GPU's simdgroup matrices do about 4 T multiply-adds per second; its shader cores do on the order of 4 T
32-bit operations per second (estimate), over 100 T boolean operations as bit words. The Neural Engine's 8.8 T multiply-adds per
second (17.7 TFLOP/s) lose the same way, and on top of that every call costs its CPU thread 20-70 us and the CPU has
to expand bits into fp16 cells for it (16x the bytes). The units are idle; that is not enough: **a unit takes work off
the CPU only if driving it costs the CPU less than the work**, and for every boolean problem the compiler has, the
CPU's own bit-word solve is cheaper than feeding the engine.

The one real win is the unremarkable one: the GPU's shader cores, idle while the CPU lowers, solve every small
function's dataflow in microseconds with bit words, from buffers the producer can write in place.

## Why bit words beat the matrix units on boolean work

Boolean "multiply-adds" (an AND and an OR of one bit pair) per second. The matrix units' rates are `TRANSISTORS.md`'s
measured peaks; the bit-word rates are **estimates** from instruction counts (a 64-bit word op is 64 such products):

| unit | how | rate |
| --- | --- | ---: |
| one CPU core | 64-bit `orr`/`and`/`bic`, about 3-4 a cycle at 4 GHz (estimate) | about 0.8-1 T |
| 16 CPU cores | the same (estimate) | about 13-16 T |
| GPU shader cores | 32-bit integer ops, about 20 cores x 128 lanes x 1.5 GHz (estimate) | about 120 T |
| GPU simdgroup matrices | 8x8x8 fp16 products, 8.3 TFLOP/s measured | 4.2 T |
| GPU tensor ops | int8, 28.7 TOP/s measured at 1024^3 (a third at 256^3) | 14 T at best |
| Neural Engine | fp16, 17.7 TFLOP/s measured on large convolutions | 8.8 T at best |
| SME2 `bmopa` | one-bit outer products on the Super cluster, measured | 31 T, the counts returned to the core |

The measured head-to-head below agrees: on the same GPU and the same 46,936 functions, bit words took 0.04 ms and the
simdgroup matrices 0.73 ms. A boolean product of two dense matrices is the one case where the matrix units have the
rate; dataflow is not that case. Its product is "OR over the successors" of a block, with 0.86 successors a block on
std, so even the dense 8x8 formulation spends most of its multiply-adds on zeros, while the bit-word solver touches
only real edges.

## 1. Bitset dataflow for every std function

### The problem

A real dataflow problem available today: the **liveness of frame slots** in the lowered module of a std hello build
(`CONCORDE_DUMP_MODULE`), the shape a register-caching code generator needs (`FLOOR.md` task 6) and the shape of the
borrow checker's analyses (gen/kill sets per block, OR over neighbours, a fixed point). `concorde-exotic` `flow`:

- functions and blocks cut exactly as `concorde-hw` `cfg` cuts them (lowering's `Flow::exit` edges); 0 edges leave
  their function;
- the facts of a function are the distinct slot offsets its ops name as operands (`IR.md`'s `s` columns: `roles`),
  numbered densely; an offset whose address a `FrameAddr` takes is not a fact. Overlapping byte ranges are separate
  facts: this sizes the dataflow engine on real control flow and real gen/kill densities; it is not a verified
  analysis of the code;
- `use[b]` = slots read before written in block `b`, `def[b]` = slots written; backward:
  `out[b] = OR over successors of in[s]`, `in[b] = use[b] | (out[b] & !def[b])`.

Sizes (`exotic_flow MODULE stats classes`, a std hello build of this branch: 2,368,268 ops, 62,094 functions, 629,267
blocks, 540,234 edges; transistors' dump of the morning gave the same within 0.1%):

| blocks | functions | blocks | facts p50 / p90 / max | fit one 64-bit word | synchronous rounds to the fixed point (max) | round-robin passes (max) | one core, round-robin |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 0-8 | 47,291 | 248,201 | 9 / 18 / 2,802 | 46,936 | 6 | 3 | 0.92 ms |
| 9-32 | 12,964 | 197,138 | 22-39 / 47-81 / 1,070 | 11,744 | 29 | 8 | 1.48 ms |
| 33-256 | 1,749 | 113,296 | 90-233 / 181-554 / 1,350 | 319 | 192 | 11 | 4.07 ms |
| 257-1,024 | 69 | 36,866 | 561 / 1,702 / 3,435 | 22 | 957 | 9 | 1.41 ms |
| 1,025-2,627 | 21 | 33,766 | 18 / 234 / 1,689 | 14 | 2,042 | 3 | 0.46 ms |

The block x fact cells number 64.0M: 7.6 MB as bits, 122 MB as fp16 cells. Uses are 0.4% of the cells, definitions
2.1%. **The matrix units' natural set** (at most 8 blocks, at most 64 facts: one 8x8 tile of successors, at most
eight 8x8 tiles of facts) is 46,936 functions, 76% of all; the CPU solves them in **0.98 ms on one core**.

### The CPU

| solver | all 62,094 functions |
| --- | ---: |
| round-robin over the blocks in reverse layout order, bit words, until a pass changes nothing; one thread | 7.33 ms (passes: 13,043 functions 1, 41,029 2, 7,892 3, 130 more) |
| the same, 16 threads (spawned per run, chunks of 256 functions claimed) | 1.02 ms (0.93 on the morning's dump) |
| the same, 6 threads | 1.65 ms |
| synchronous rounds (Jacobi: every block from the previous round, as a matrix product computes it), one thread | 200 ms |
| building the problems from the ops (slot roles, dense fact ids, use/def words), one thread | 81-115 ms |

Synchronous rounds need as many rounds as the longest kill-free path (2,042 for the largest functions) against the
round-robin's 1-11 passes: what a matrix product computes is the slow algorithm for anything but tiny functions. And
the solve is small next to building its input: a producer that writes the use/def words as it emits ops (lowering
knows its slots) pays a few stores per op; a separate pass over the ops costs 12x the solve.

### The GPU: bit words (`fl_rr`) and simdgroup matrices (`fl_sg8`)

`shaders/flow.metal`, twins `flow::solve_rr_word` and `flow::solve_jacobi`:

- `fl_rr`: one thread per (function, fact word); round-robin passes over its blocks in reverse order, each word an
  independent problem, at most 16 passes (the measured maximum is 11; a thread that runs out writes a status and the
  CPU takes the function).
- `fl_sg8`: one simdgroup per function of the matrix units' set. The successor matrix `S` is one
  `simdgroup_half8x8`, the 64 facts eight more; a round is eight `simdgroup_multiply`s, then
  `in = u + c k (1 - u)` with `c = o / (o + 2^-14)`, exact for counts 0-8 (the matrix's storage is an abstract
  `vec<half, 64>` that metal's `min`/`max` do not take; clang's elementwise builtins crashed `MTLCompilerService`).

Both equal their twins on every function of the real data and on the synthetic tests; 0 functions out of passes.

| kernel | functions | GPU time | command buffers |
| --- | --- | ---: | ---: |
| `fl_rr`, every function word | 62,094 (68,921 items) | 3.35 ms | 2 |
| `fl_rr`, the matrix units' set | 46,936 | **0.04 ms** | 1 |
| `fl_sg8`, the same set, 8 rounds (the fixed point by construction) | 46,936 | **0.73 ms** | 3 |
| `fl_sg8`, 4 rounds (not the fixed point: 234 functions short) | 46,936 | 0.57 ms | 2 |

`fl_rr` by size class, each class its own dispatch (GPU time, median of 5; the feeding thread's CPU covers making the
item lists, encoding, committing and the blocked wait):

| blocks | items | GPU | feeding thread's CPU | one CPU core on the same |
| ---: | ---: | ---: | ---: | ---: |
| 0-8 | 48,033 | 0.040 ms | 0.34 ms | 0.92 ms |
| 9-32 | 14,519 | 0.094 ms | 0.28 ms | 1.48 ms |
| 33-256 | 5,501 | 0.97 ms | 0.45 ms | 4.07 ms |
| 257-1,024 | 809 | 1.89 ms | 0.37 ms | 1.41 ms |
| 1,025-2,627 | 59 | 3.63 ms | 0.18 ms | 0.46 ms |
| 0-1,024 together | 68,862 | 1.64 ms | 1.20 ms | 6.9 ms |

The GPU's time is its longest threads: a function of thousands of blocks is a chain of dependent steps on one lane.
Up to 256 blocks the GPU is 10-40x one core; above it, one CPU thread is faster than the GPU's longest lane. The feeding
thread's CPU here is mostly allocating and filling the item lists for each run (a producer writes them once).

**The simdgroup matrices lose 18x to bit words on the same GPU**, on the very functions they were given. Metal 4's
tensor ops were not built for this: their tiles are at least 64 x 32 (`hw_tensor.metal`), so the block-diagonal
waste is 8x `fl_sg8`'s, for a unit `TRANSISTORS.md` measured at 2x the simdgroup rate.

### The Neural Engine

`concorde-exotic` `ane` (on `concorde-hw` `ane.rs`'s in-memory MIL route), examples `exotic_ane`. Findings first:

- **A program binds its inputs in the order of their names, not of its parameters** (`main(x, w)` takes `w` first;
  the model's `modelAttributes`, now `Program::attributes`, lists them as `kANEFModelInputSymbolsArrayKey`). Every
  result looked wrong until the inputs were named `x0`, `x1`, `x2`. `concorde-hw` `ane.rs` says so now.
- **Batched products compile and are exact**: `[1, B, M, K] x [1, B, K, N]` for every shape tried (B 2-512, M and K
  8-512, N 32-64), against the CPU on every element. `TRANSISTORS.md` saw `ANECCompile() FAILED` for batches of
  large matrices; small ones work. So the zero-waste layout exists: one function per channel, `S [1, B, 8, 8]` times
  `In [1, B, 8, F]`.
- **The engine runs a batch as one task per channel**: the batched program's compile time grows faster than linear
  in the channels (1,024 channels 0.95 s, 4,096 channels 21.4 s) and its call grows with them (0.38 then 0.68 us a
  function).
- **Strides** (from `Program::attributes`): rows on 64 bytes, a plane `H` rows, planes one after another; an 8-wide
  row takes 64 bytes (4x padding).
- **A compile outlives its client.** A 16,384-channel compile went on in the root-owned `ANECompilerService` for about
  10 CPU-minutes after its process was killed, and every other compile queued behind it (one 128-row program waited
  189 s). The engine's compiles are not bounded the way our GPU kernels are; a production use would ship only small,
  fixed programs and compile them once (`aned` keeps a compiled program across processes).

The formulation: `R = 8` rounds of `O = clip(S In, 0, 1)`, `In = maximum(U, O (1 - D))` per program, so a call is
bounded by its program. Tiles of `N` rows hold `N / 8` functions block-diagonally; `T` tiles a call, either batched
(one product over the channels) or sliced (a product per tile). Every run below equals the twin on every function.

| program (F = 32 facts, R = 8) | functions a call | call, wall | our thread's CPU a call | engine time a function |
| --- | ---: | ---: | ---: | ---: |
| N = 64, 1 tile | 8 | 91 us | 23 us | 11 us |
| N = 512, 1 tile | 64 | 137 us | 36 us | 2.1 us |
| N = 8, 64 channels batched | 64 | 100 us | 32 us | 1.6 us |
| N = 8, 1,024 channels batched | 1,024 | 385 us | 28 us | 0.38 us |
| N = 8, 4,096 channels batched (compile 21.4 s) | 4,096 | 2,789 us | 91 us | 0.68 us |
| N = 64, 64 channels batched | 512 | 160 us | 18 us | 0.31 us |
| N = 64, 256 channels batched | 2,048 | 560 us | 42 us | **0.27 us** |
| N = 128, 128 channels batched | 2,048 | 645 us | 44 us | 0.31 us |
| N = 64, 512 channels batched | 4,096 | 1,481 us | 69 us | 0.36 us |

`aned` took no measurable CPU per call (0-10 ms over whole runs, its compiles included): the submission runs on the
calling thread, which does not sleep through the call.

**Every function of the set, end to end** (`exotic_ane all 64 8 256 batched`: programs of F = 32 and F = 64, 2,048
functions a call, 24 calls; three runs on this branch's dump, two on the morning's):

| step | time |
| --- | ---: |
| engine calls, wall | 14.7-15.8 ms |
| our thread's CPU inside the calls | 1.7-1.9 ms |
| zeroing the input surfaces | 1.1-1.2 ms (CPU) |
| writing the ones (successors, uses, definitions) | 1.3-2.3 ms (CPU) |
| reading the live-in bits back | 2.1-2.3 ms (CPU) |
| program load, the first program of a process | 17-28 ms (compile 289 ms the first time on the machine; 0 when `aned` has it) |
| functions that differ from the CPU | 0 of 46,936 (and 0 of 46,875 on the morning's dump) |

**The engine loses on the CPU it costs, before its speed matters.** One core solves the same 46,936 functions in
0.98 ms. Driving the engine costs 6.2-7.0 ms of CPU; even in the best design, where the producer writes
the fp16 layout as it goes (no zeroing or packing pass) and the engine reduces its answer to a verdict per function (no
read-back), the calls alone cost 1.7-1.9 ms of CPU: more than the solve. And the engine is 15x slower than that one core.

### Beside lowering

`tools/overlap.py`: std hello built with `--timings` under three conditions, interleaved: nothing beside, the Neural
Engine running the whole pipeline above in a loop (its feeding thread included), and one CPU thread solving every
function's liveness in a loop (a control). The `lower` stage (16 CPU shards) and the type check are CPU-only, so the
GPU lock's waits do not enter them.

Two sessions (5 and 12 rounds of the three conditions, load 13-27; ms):

| beside the build | `lower`, median / min (12 rounds) | type check, median / min (12 rounds) | `lower` median, 5 rounds |
| --- | ---: | ---: | ---: |
| nothing | 53.9 / 46.7 | 51.4 / 42.3 | 51.5 |
| the Neural Engine pipeline | 59.1 / 51.3 | 61.0 / 49.4 | 53.6 |
| one CPU thread solving the same in a loop | 55.3 / 47.2 | 52.2 / 40.9 | 58.5 |

Paired by round (each round runs the three back to back), the engine added a median of 3.3 ms to `lower` and one CPU
thread 0.8 ms. Per-build noise is 10-30 ms, so these are indications, but they point one way: **the engine beside the
build slowed the CPU stages by 3-5 ms (lowering) and 7-10 ms (the check), more than a whole CPU core kept busy**. Its
feeding thread does more than its CPU time shows (each call's surfaces go through the driver, and the engine's memory
traffic shares the fabric with the cores). Running "beside" is not free for this unit.

The GPU kernels could not be run beside a build from another process: a build holds the cross-process GPU lock for
its whole run (by design), and going around the guard is not allowed. Measured instead: lowering uses no GPU today
(`--timings`: every lowering stage is `[cpu]`), and `fl_rr`'s feeding thread costs 0.2-0.45 ms of CPU a command
buffer, most of it making the item lists (it blocks in `waitUntilCompleted` for the rest). The in-process overlap is
the first step of the task below.

### Verdict and design

**The dataflow belongs on the GPU's shader cores as bit words, beside lowering, with the CPU's bit-word solver as the
fallback and the twin.** Not on the matrix units or the Neural Engine: both are exact and both lose, by the arithmetic
above, by 18x (simdgroup matrices) and by more CPU spent feeding than solving (the engine).

- **Input layout**: per function `(first block, blocks, words, first word)`, successors as CSR (local block ids),
  and `use`/`def` as 64-bit words per block, in shared Metal buffers (`gpu::Dev`). The producer writes them in place:
  for slot liveness, lowering's `FuncBuilder` knows its slots and can give them dense ids and set the bits as it emits
  ops; for the borrow checker, the checker (or a pass over its typed bodies) writes loans, uses, moves and scope ends
  per block (`FLOOR.md` task 8). No packing pass: the CPU solver reads the same words.
- **Where it runs**: after the producer's chunk is written, one command buffer per chunk (worst case checked by
  construction: passes x (blocks + edges) per thread at `STEP_NS`, plus all steps at `STEPS_PER_US`), beside
  lowering's shards. Every function up to 256 blocks takes about 1.1 ms of GPU (0.04 ms for the 76% of at most 8
  blocks); the 90 functions over 256 blocks are better on one CPU thread (1.9 ms) than as long GPU lanes (3.6 ms).
- **Fallback** (no GPU, or a status of `FUEL`): the CPU round-robin on bit words, 7.3 ms on one core and 1.0 ms on
  16 for every std function.
- **What it saves**: about 5.5 ms of CPU-core time per analysis of this size (the 7.3 ms solve less the long tail kept
  on the CPU; about 0.35 ms of wall on 16 cores). The borrow
  checker has three or four such analyses (borrows in scope, maybe-initialized, ever-initialized, liveness): about
  25-30 ms of CPU-core time off the cores that lower (estimate).

## 2. Ray tracing as closest-hit name resolution

The formulation: every scope that binds name `N` is a box at `x = N`, `y = [scope start, end)`, `z = depth`; a use is a
ray down `z` at `(N, offset)`; the closest hit is the innermost binding. **Not prototyped**, because the measurements
that decide it exist and they are against it:

- Lexical scopes nest, so per name the boxes are nested intervals: keyed by `(name, offset)` the problem is
  `SILICON.md`'s point location, which the ray-tracing units answered at 0.24-3.0 G rays/s and a binary search on the
  GPU at 2.2-11 G queries/s (4-9x faster), with no BVH to build. The build alone cost 7-55x the binary search's
  queries (12.9-30.4 ms of GPU plus 7.9-8.6 ms of CPU for 1.44M triangles).
- Today's resolver already answers locals on the GPU (`concorde-resolve` `res_body_paths`, its twin
  `twin/locals.rs`): each body thread keeps the locals in scope as a short slice and scans it, hygiene contexts
  included. A use looks at a handful of entries in registers; a ray query costs more than that before it starts.
- A BVH would be built once per build over every binding scope (on the order of the 1.56M body nodes' bindings),
  for queries that are each answered once.

## 3. Ray tracing as the coherence broad phase of impls

The formulation: an impl header as a box (`x` = trait, `y` = self type's head, `z` = first argument's head, a generic
parameter spanning its whole axis); candidate overlapping pairs as box-box overlaps; goals as point queries. **Not
prototyped**:

- The keys are categorical: "overlap" on an axis is equality of heads, or a generic parameter. Sorting the impls by
  `(trait, self head)` gives the same candidate pairs directly: the pairs inside a group, plus every blanket impl of a
  trait against every impl of it. The candidate count is the same however it is found, and the sort is about 20k
  items once per build (about 1 ms on one core, estimate).
- Ray-tracing hardware intersects rays with triangles or boxes; box-box overlap needs edge rays per box (12 a box)
  and an any-hit callback per pair, with the blanket impls' full-axis boxes overlapping most of their trait's boxes.
- Goal-to-candidates queries happen inside the CPU solver one at a time (a hash probe of 10-20 ns), or in
  `GPU-FIRST.md`'s goal table as binary searches over sorted tables at about 2,700 steps per us; a ray query's
  latency and a BVH build per build fit neither.
- **The data is missing**: no dump has the impl headers. For any coherence work (which Concorde will need to reject
  what rustc rejects), a dev aid like `CONCORDE_DUMP_IMPLS=<file>` writing per impl its trait id, the simplified self
  type, the first trait argument's simplified type, and whether each is a generic parameter would let the broad phase
  be measured on std's 20,683 impls. This is described here for the lead, not added (compiler crates were off limits).

## 4. Lossless GPU compression under a streaming pass

`concorde-exotic` `tex`, `exotic_tex run`: a column of 32M u32 words (128 MB, beyond the SLC) streamed once by a
compute kernel (each thread folds 64 words down a column of an 8,192-wide grid), from a shared buffer, from a private
`R32Uint` texture without GPU-optimized contents, and from one with them (Metal's lossless compression,
`MTLTextureCompressionType::Lossless`, the default), filled by a blit or written by a kernel. The columns are real std
data from one load (identifier offsets, monotone; identifier lengths and header node depths, small integers), random
words and zeros, each repeated to 128 MB; the small-integer columns also narrowed to u8 (the same values, a quarter of
the bytes). Every fold equals the CPU twin. GB/s of the u32 column (for u8, of the u32 values it stands for), median
of 11 interleaved runs, three sessions at load 13-27 (ranges):

| column | buffer | texture, plain | texture, compressed (blit) | texture, compressed (kernel-written) | buffer of u8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| identifier offsets (std) | 250-256 | 193-229 | 150-242 | 150-245 | - |
| identifier lengths (std) | 206-268 | 101-225 | 103-313 | 126-307 | 595 |
| header node depths (std) | 225-250 | 115-207 | 127-313 | 126-313 | 255 (contended run) |
| random words | 230-242 | 197-203 | 159-189 | 143-190 | - |
| zeros | 231-248 | 212-231 | 324-345 | 293-343 | 690 |

(The low ends are contended runs: other processes shared the GPU.) Filling a 128 MB texture costs 0.6-1.9 ms of GPU
(blit or kernel); the allocations were 129 MB against 128 (the compression metadata).

- **Compression is real but unreliable here**: small integers in u32 words read at up to 313 GB/s, above DRAM's 282,
  in the quieter session, and at the buffer's rate in another; zeros at 324-345; monotone offsets gain nothing;
  random words lose 20-40%. The texture path caps near 345 GB/s.
- **Narrowing beats it**: the same small integers as u8 read 2.2x faster than the u32 buffer (595 GB/s of values) and
  zeros 2.8x, deterministically, on any unit. A blit into a compressed texture costs more GPU time than one pass saves;
  only a column a GPU kernel writes itself and later kernels read more than once can gain, and only on top of
  narrowing. The CPU cannot write a compressed texture (private storage), and the front's columns are written by the
  CPU.

## 5. Other ideas

- **The Neural Engine as a scheduler's cost model** (balancing shards and chunks): a call costs 85-140 us of wall and
  20-70 us of CPU, and a program's first load 15-28 ms per process. A scheduling decision from a linear model over
  counts the CPU already has (ops, nodes, instances) costs nanoseconds; there is no decision in the build large enough
  for a neural model to improve on it by more than its call costs.
- **SME2 `bmopa` for dataflow**: the reduction of `S In` is over at most 8 blocks, a fifth of one 32-bit word, and the
  counts go back to the core through ZA (85-98 ns a streaming call, `TRANSISTORS.md`), against 20 ns a function for the
  whole CPU solve. No.
- **Media engines, ISP, display, Secure Enclave**: `SILICON.md`'s verdicts stand; nothing in a build is images or
  video.
- **Published work** on irregular work on these units points the same way: RTIndeX (VLDB 2023) is competitive for
  range lookups and behind hash tables for point lookups; RT-accelerated neighbour search (RTNN) and collision broad
  phases win on geometric data with real spatial extent; tensor-core graph algorithms (e.g. TC-GNN, tensor-core BFS)
  win when the adjacency tiles are dense enough that a 16x16 or 8x8 tile holds several edges on average, and std's
  control flow has 0.86 edges a block. The ANE literature (ANEForge, arXiv 2606.17090; the in-memory MIL route)
  reports its wins on convolutions and attention, the dense shapes it is built for.

## What a matrix unit would need to win

Measured here and in `TRANSISTORS.md`, a problem for the matrix units or the engine must have all of:

1. dense operands: each tile of the product holds many nonzeros, or a sparse algorithm on bit words wins (by up to the
   30x of the arithmetic above);
2. at least about 512^3 multiply-adds per call (the engine: about 0.1-0.3 ms of work per call, to cover its 20-70 us
   of CPU a call);
3. an input the producer writes in the unit's layout as it goes (fp16 cells, 64-byte rows), and an output reduced on
   the unit to what the consumer needs;
4. no sparse or bit-word algorithm on the CPU or the shader cores with lower total CPU cost.

None of the compiler's problems met 1 and 4 together: its relations (control flow, calls, imports, impls, supertraits)
have 1-3 edges a node, and its sets are bit words.

## Tasks for the speed wave

1. **GPU dataflow engine, beside lowering** (with `FLOOR.md` task 8; new crate `concorde-borrowck` or a module of it,
   plus the driver hook): `fl_rr`'s shape (one thread per (function, fact word), round-robin passes with fuel, CSR
   successors, use/def words in shared buffers written by the producer) as the solver of the borrow checker's
   analyses; the long tail (functions over 256 blocks) on a CPU thread; the CPU round-robin as fallback and twin. First
   step: run `fl_rr` in-process beside lowering on the slot liveness of this doc (a dev-only hook) and measure that the
   `lower` stage does not move; then the checker's facts. Verify: GPU = twin on every function of std hello, the
   tests/ui borrowck cases against rustc's verdicts.
2. **Liveness for register-cached stencils** (with `FLOOR.md` task 6, `concorde-codegen` and `concorde-lower`): if
   the stencils keep values in registers across ops, block-boundary liveness is this doc's problem: `FuncBuilder`
   gives slots dense ids and records use/def words per block as it emits; task 1's engine (or the CPU, 0.93 ms on 16
   threads) solves it beside the merge. Verify: the M-sets and the cargo corpus (outputs equal rustc's).
3. **Narrow columns, not compressed ones** (`concorde-load`, `concorde-front`; low risk): columns of small integers
   held in u32 words (depths, lengths, kinds) narrowed to u8/u16 where a GPU pass streams them. Compression only for
   intermediate columns a GPU kernel writes and several later kernels read, as private textures; measure each against
   its buffer form.
4. **An impl-header dump** (the lead: `CONCORDE_DUMP_IMPLS`, section 3), before anyone builds coherence checking; the
   broad phase then sort-based on the CPU.
5. **Keep the engine and the matrix units parked**, with their probes and these corrections in `concorde-hw`
   (inputs bound by name; batched products compile). Revisit only for a problem that meets all four conditions above.

## Rerunning

From the worktree, `export PATH="$(dirname $(rustup which cargo)):$PATH"`, release builds, at most one GPU process at a
time, `ls "${TMPDIR}concorde-gpu.tripped"` before and after:

- the module dump: `CONCORDE_DUMP_MODULE=hello.mod target/release/concorde build hello.rs -o hello`;
- CPU: `cargo run --release -p concorde-exotic --example exotic_flow -- hello.mod stats cpu classes`;
- GPU: `CONCORDE_GPU_MAX_MS=100 cargo run --release -p concorde-exotic --example exotic_flow -- tiny`, then
  `... -- hello.mod gpu`;
- the engine: `cargo run --release -p concorde-exotic --example exotic_ane -- shapes`, `tile 64 32 8 256 batched
  hello.mod`, `all 64 8 256 batched hello.mod` (keep batched channels at most 512: compiles grow fast and outlive
  their process);
- compression: `CONCORDE_GPU_MAX_MS=100 cargo run --release -p concorde-exotic --example exotic_tex -- tiny`, then
  `run 128`;
- beside lowering: `python3 crates/concorde-exotic/tools/overlap.py target/release/concorde hello.rs hello.mod ROUNDS
  SCRATCH` (builds `exotic_ane` and `exotic_flow` first);
- tests: `CONCORDE_GPU_MAX_MS=100 cargo test --release -p concorde-exotic -- --test-threads=1`.

GPU safety, as rule 0 asks: every kernel (`shaders/flow.metal`, `shaders/tex.metal`) has a CPU twin and a test against
it (`tests/gpu.rs`, `tests/tex.rs`; the engine's programs `tests/ane.rs`); every loop runs a count from the uploaded problem or a host parameter, clamped in the shader; every command
buffer's worst case is computed before its commit from those counts (`gpu::worst_ms`, `tex::read_worst_ms`; copies at
20 GB/s) and checked against the 50 ms target, with work split into buffers that fit; the first runs were tiny at
`CONCORDE_GPU_MAX_MS=100`; the tripwire was checked before and after every run. No run tripped. The engine's programs
have no loops; every engine result was compared with the CPU before it was timed.

## What is not verified

- Every number was taken under load 15-36 with other processes on the GPU; the overlap run's noise (lowering 46-86
  ms per build) is larger than the effects it looks for.
- The slot-liveness problem treats overlapping byte ranges as separate facts and drops address-taken slots: it has the
  real sizes and shapes, not verified semantics.
- The borrow checker's analyses are estimated to be three or four of this size; their facts do not exist yet.
- The GPU kernels were not run beside a build (the GPU lock); the in-process overlap is task 1's first step.
- Metal 4 tensor ops were not built for the dataflow (argument above); the engine's int8 path and its other compilers
  (e5rt) were not tried.
- Ray tracing (sections 2 and 3) is judged from `SILICON.md`'s measurements and the structure of the problems, not
  prototyped.

## Commits (branch `work/exotic`)

- `739e1642` concorde-exotic: slot liveness of every std function as a bitset dataflow probe; CPU solvers, GPU bit
  words and simdgroup matrix kernels with twins
- `9a532609` concorde-exotic: dataflow on the Neural Engine (block-diagonal and batched fp16 tiles) and lossless
  texture compression under a streaming pass; concorde-hw: engine inputs bind by name, `Program::attributes`
- `74b58827` concorde-exotic: per-class GPU dataflow and feeding CPU, the engine and CPU loops beside a std build
  (`tools/overlap.py`), u8 columns beside compressed textures
- `f394dd2b` this document
- `b93302a7` TRANSISTORS.md: the engine's batched products and input order
- `0f599772` concorde-exotic: tests of the texture folds and the engine's dataflow programs against their twins

Tests (serial, `CONCORDE_GPU_MAX_MS=100`): `concorde-exotic` 4 of 4 (`gpu.rs`: `fl_rr` and `fl_sg8` against their
twins; `tex.rs`; `ane.rs`), `concorde-hw` 10 of 10. The workspace builds. No compiler crate was changed, so the gates
were not rerun (`main` had not moved: the merge was a no-op).
