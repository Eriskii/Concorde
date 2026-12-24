# GPU safety: every command buffer bounded in time

A runaway kernel cannot be stopped from the CPU (aborting the process does not end a kernel already running), and
WindowServer hangs in Metal submission while one runs: the user's Mac rebooted three times that way. The only
protection that holds is a bound every command buffer meets by construction: **its worst case stays well under 100 ms
of GPU time** (`concorde_gpu::safety::TARGET_MS` = 50 ms) on any input, not only on the inputs we tried. Waiting for
the GPU may take long (other agents and the user's jobs keep it busy); executing may not. This file is the model, the
guard and the inventory of that bound, kernel by kernel. `docs/ARCHITECTURE.md` "GPU safety" has the rules,
`docs/AGENTS.md` the procedure.

## The model

`concorde_gpu::safety`, measured by `crates/concorde-gpu/examples/step_cost.rs` on this machine (M5 Pro, 20 GPU cores):

- a **step** is one dependent load that misses the caches: **233 ns** for one thread (`STEP_NS`, the latency side);
- the whole GPU completes **3,850 such steps per microsecond** once about 4k threads run (`STEPS_PER_US`, the
  throughput side). A scan over contiguous words is charged one step per element (pessimistic);
- a dispatch's worst case is `max(cap * 233 ns, steps / 3,850 per us)`, `cap` being the most steps one thread may take
  (all its loops together: nested budgets multiply, sequential ones add) and `steps` all its threads together
  (`safety::worst_ms`);
- a command buffer's worst case is at most the sum over its dispatches in a row of the longest thread of each, plus
  every step it may take at the throughput (`safety::buffer_ms`). Conservative: latency and throughput overlap.

**Two cost classes.** Branchy loops (an interpreter or rule dispatcher whose threads take different paths through a
large switch: `syn_parse`, the checker's rule and drain kernels, `exp_match`; `ty_step_a` and the kids and predicate
kernels switch on node kinds too) cost more than the load class:

| what | latency per step | throughput |
| --- | --- | --- |
| load class (`examples/step_cost.rs`) | 233 ns | 3,850 steps/us |
| `syn_parse` spinning on one instruction (`tests/fuel_bound.rs`) | 84-99 ns | - |
| `syn_parse` on real input, the critical path (header parse of all of rust-src in one buffer: 105,294 path steps, 40-49 ms) | at most 461 ns | - |
| `syn_parse`, the body passes over all of rust-src, every step counted by the pool | - | 1.2k-1.5k steps/us (2.6-3.2x below) |
| a switch over a dependent load (`examples/branch_cost.rs`) | 360 ns | not conclusive |
| the checker's drain lanes | 1.5 us per (heavier) step | 1.9x below |

So `safety::BRANCHY_STEP_NS` = 500 ns and `BRANCHY_DERATE` = 4 (`branchy_buffer_ms`) are the class for branchy loops.
**Every fueled loop on the default path is held to the conservative (branchy) class**, whatever its kind: the host
checks of the resolver (`bound.rs`), the type stage (`fuel::buffer_ms`) and the parser (`deep::buffer_ms`) all use
`branchy_buffer_ms`. Only loop-free streaming kernels (scans, compactions, the token trees, the parser's counts and
relocation) and pointer walks without a switch (`syn_rec_pos`, `syn_deep_queue`) are charged in the load class.

## Fuel in time (`FUEL_MSL`, `crates/concorde-gpu/shaders/fuel.metal`)

A per-loop budget does not bound time: nested loops multiply their budgets, and a budget per thread says nothing about
a dispatch of a million threads. The model every crate converts to:

- one `GpuFuel` per thread, charged by **every step of every loop the thread runs** (`fuel_take`), in the kernel and in
  every helper it calls, so the steps of nested loops add up;
- a **cap** per thread (the latency side);
- **free** steps per thread, then runs prepaid from a **pool**, one device word per command buffer (the throughput
  side). With no free steps (`fuel_begin_chunk(pool, cap, 0, chunk)`) all threads of a buffer together take at most the
  pool, whatever their number. Runs double from 1 up to the chunk (`fuel_refill`, `safety::prepaid`): a thread that
  takes s steps prepays fewer than 2s, exactly s for one or two (the type stage's preparation took 9.6M of its pool;
  fixed chunks of 4 took 12.1M). Same-address atomics are cheap here: one charge per thread costs within 1% of none
  (`examples/pool_cost.rs`);
- a thread that runs out **empties the pool**: every later charge fails at once. The threads after it **still run, with
  no fuel**: every loop ends at its first step and every thread writes its outputs. (Returning at once left table
  entries nobody wrote, which a later compaction or scatter indexed with uninitialized words: a GPU page fault and a
  corrupted header path table on the 6,000-term chain.) Only the resolver's merge (it reads records of a pass that may
  have run out) and its one-thread lenient pass return at once;
- running out **redoes or fails the stage**: on a valid input it means the input is deeper or denser than the tight caps
  and pools allow, and the stage is done again with wider ones or on its CPU twin (next section), with the same result;
  on a runaway (a kernel bug) the redo runs out too and the stage fails with an error that names the budget.

A step is one decrement and one test (`fuel_take` keeps the steps left in its current run): 4M threads x 256 steps of a
cached load take 3.23 ms plain and 5.63 ms counted.

## Never a fuel error for a valid program

The caps are tight (about 4x the most steps one thread of a kernel took on the std graph) and the pools are shares of
about 4x what std's threads took, scaled by the input's size. A valid input that needs more is split into more command
buffers or sent to the stage's CPU twin, with identical results; only a runaway gets the fuel error.

| stage | what runs out on valid input | what happens | test |
| --- | --- | --- | --- |
| parser, deep batch | the 6,000-term chain (70,243 path steps, 21.9M of pool), a batch over `deep::MAX_DEEP_TOKENS` (1.2M), bodies nested deeper than the batch's 3 body passes | the whole batch on the CPU twin (`frags::cpu_parse_frags`, `Parser::deep_end`): the same arena and errors; a grammar that never ends still fails on the twin (`NO_PROGRESS`) | `concorde-syntax/tests/deep_fallback.rs`, `frags.rs` |
| resolver, header resolution | a walk to the root deeper than the tight caps (classify, def parents, header paths), a denser input than the shares | the run again from the start with the wide caps (`consts::cap::WIDE_*`, `Params::wide`) and 4x shares, in as many command buffers as the chain needs (31 for the 6,000-term chain on the std graph) | `concorde-front/tests/deep_nesting.rs`; `tests/fuel_bound.rs` (a runaway fails both runs) |
| resolver, body paths and header pass | a body whose walk needs more than its cap, a pool too small | the CPU twin (`twin::resolve_bodies`, `twin::resolve_heads`, `BodyRes::redone`); the chain merges the twin's header records and runs collect again | `tests/fuel_bound.rs` (pools of one step: the twin's records equal the kernels'), `deep_nesting.rs` |
| type stage (collect) | the walk to the root of `ty_classify` (6,000 deep), a group's share | the run again with the wide caps (`FLAT` / `NESTED` / `WALK`) and 4x shares, packed into as many command buffers as needed (12 for the deep chain) | `deep_nesting.rs`; `tests/fuel_bound.rs` (caps and pools cut on purpose fail both runs) |

What a redo cannot fix is still the fuel error: an input that needs more than the wide caps (a walk past the per-loop
budget `fuel::UP` = 65,536, deeper than any legal program nests) or more than one command buffer's pool for a dispatch
not cut into parts (the type stage's groups, about 7x the std graph's size at their largest; the resolver cuts its large
dispatches, `Params::part`). The CPU twins are the fallback for the parser and the body resolver only; the header
resolution's CPU version (`cpu::resolve_cpu`) is a measurement tool, not a twin of every table.

## The guard (`concorde_gpu::guard`, always on)

- **One GPU process at a time:** the first context takes an exclusive `flock` on a per-user lock file until exit, or until
  `release_lock_when_idle` before a long part on the CPU (the optimizer); every command buffer takes it again if need be;
  others wait. A build with `--units no-gpu` has it only for the names of the front end, which run on the GPU at any
  setting. `CONCORDE_GPU_LOCK=0` opts out (never set it).
- **Soft limit:** a command buffer over `CONCORDE_GPU_MAX_MS` (default 1000) of its own GPU time is an error.
- **Hard deadline:** a wait longer than `CONCORDE_GPU_ABORT_MS` (default 60,000) writes the tripwire
  `$TMPDIR/concorde-gpu.tripped` and aborts the process; while the tripwire exists every new context refuses to start.
  Only the lead deletes it.
- **In flight:** a batch committed with `commit_notify` (a completion callback instead of a blocking wait) is watched
  from its commit, still counts against `CONCORDE_GPU_MAX_MS` alone, and at most `MAX_IN_FLIGHT` (2) are pending in the
  process, over all its contexts. They take turns with everything else the process commits (`flight::take_turn`): a
  search on one thread and a stage of the compiler on another never have command buffers in flight together, and the
  stage goes before the next batch. Every command buffer of the process counts against `flight::MAX_LIVE` (16): a commit
  beyond waits (watched) for the oldest to complete, whatever committed it.

### Queued or running (`crates/concorde-gpu/src/flight.rs`)

A wait over the deadline is either a kernel that runs that long or a command buffer queued behind other work, so every
command buffer is recorded from its commit until it completes:

- its commit time and when Metal scheduled it (`addScheduledHandler`);
- whether the GPU has started it: `begin_batch` encodes a signal of a shared event before the first dispatch, and an
  observer thread reads it every 50 ms (a Metal call that blocks there can never hold up the watchdog);
- on completion `GPUStartTime` / `GPUEndTime`;
- the kernels encoded in it (the pipelines bound, named when they are created);
- separately, how long the process waited for the cross-process lock.

`CONCORDE_UNITS=no-gpu` keeps the compiler off the GPU, but not the tests of `concorde-gpu` itself: they open it with
`MetalContext::empty`, which does not look at the variable. So `cargo test -p concorde-gpu` (also `--workspace`) always
runs on the GPU.

On an abort the tripwire note and stderr carry a headline (`#12 queued (syn_parse x60, ...)` or `#12 running`) and every
command buffer in flight with its status, how long it has been queued or running and its kernels, plus the last eight
that completed with their queue and GPU times. The short note is written first and the report added only if it is
ready within a second, so nothing it waits on can delay the abort. With `CONCORDE_TRACE` each command buffer is a `cb`
event and the lock wait a span. The start event costs nothing measurable (`bench_fixed_costs`).

### Buffers in a row, buffers at once, and the wait limit

Several stages commit command buffers back to back without waiting in between (the type stage, at most two in flight,
`concorde-ty/src/submit.rs`; resolve, the header pass and collect as a chain, `concorde-front/src/chain.rs`), and two
buffers on one queue may execute at the same time unless one writes a buffer the other binds. The bound holds per
command buffer; buffers that overlap share the GPU, so together they take at most the sum of their bounds. Inside a
wait's `CONCORDE_GPU_ABORT_MS` window the process's own execution is at most the bounds of the buffers queued ahead of
it: at most `MAX_LIVE` (16), each within 50 ms in the conservative class, so under a second. A wait of tens of seconds is
therefore other work on the GPU or a buffer beyond its bound, and the watchdog's report says which.

## Out-of-line calls

**An out-of-line function (`__attribute__((noinline))`) must not write through a `thread` pointer or reference into its
caller's memory.** On this machine (M5 Pro, macOS 26.4, the OS's Metal compiler) a kernel that makes such calls gets
values wrong now and then: a word loaded from device memory as all ones (`PUBLIC`) reads 0, or one of its 16-bit halves
does, depending on timing (more often when more threads compete for memory). It is not undefined behaviour of ours: a
twenty-line kernel shows it (`crates/concorde-gpu/tests/call_conv.rs`), and all its other forms equal their CPU twin on
every thread. The same lookup (a chain of containers walked with a stack of 8, a binary search in each, every step
charged to a `GpuFuel` whose refill is a function of its own), 64k threads a dispatch, three lookups a thread:

| form | dispatches with a wrong thread |
| --- | --- |
| every function inline | 0 of 1,264 |
| refill and lookup out of line, fuel by value, tables by `thread const` reference | 0 of about 12,000, in every variant tried (key in a struct rewritten before each call, lookups two calls deep, 32 more live values, a 144-byte return value, no device atomic in the refill) |
| refill out of line taking the fuel by `thread` reference | 108 of 600, 22 of 300 |
| refill out of line by reference, no device atomic in it | 35 of 600 |
| lookup out of line taking the fuel by reference, refill inline | 6 of 300, 10 of 600, 4 of 300 |
| both out of line by reference | 46 of 300 |

The resolver's helpers took the fuel as `thread RFuel&`: on the std graph `res_paths` returned a `Look` whose `vis` was 0
or half of `PUBLIC` in 0 to 8 of 59 resolutions per process (9 of 10 runs of `tests/determinism.rs` failed), and the
body resolver flagged a record PRIVATE in 1 of 20 passes. Now every out-of-line helper takes its inputs by value or by
`thread const` reference and returns its outputs, the fuel included, in a small struct; an inline wrapper with the old
signature copies the fuel in and out (`concorde-resolve/shaders/common.metal`). What writes the caller's own state stays
inline (the lookup cache of `resolve_words`, the segment words of `node_words`). Since then: header resolution 0 of
2,990 runs differ, the body pass and the header pass 0 of 2,000 each. **Keep returned structs small:** `resolve_words`
out of line returning 96 bytes and reading a 384-byte cache through `thread const` made the body pass's pool come back
emptied in 8 of 2,000 runs (11 of 3,250 with doubling runs); inline, none of 4,000. `maxCallStackDepth` (8, 16, 32
instead of 1) changed nothing.

`call_conv.rs` checks every crate's shader sources (no out-of-line function has a non-`const` `thread` or
`threadgroup` pointer or reference parameter), runs the allowed forms on the GPU (exact on every thread), and with
`--ignored` probes the forbidden ones (it fails if they stop going wrong: then the platform changed). The GPU lexer and
expander (gated) have out-of-line functions taking only `thread const` references and returning up to 20 bytes; the
type stage, parser, checker, flat lowering and codegen have none.

**No function calls itself,** directly or through others, not even in tail position. The compiler may turn such a call
into a loop, but nothing guarantees it, and otherwise the input decides how deep the calls go while the GPU's call stack
is fixed. Fuel does not help: it bounds the time, not the stack. A walk that has to come back keeps a stack of its own
with a limit, as `syn_parse` does.

## The arena the kernels index

Resolve, the header pass, the body resolver and collect walk the spliced arena by its `parent` and `size` columns. A
unit that fails to parse leaves nodes of size 0 and -1 (`tests/ui/binding/pat-ranges.rs` made the splice write 4.29M
rows into columns of 2.95M), so every parse error stops the front before the splice, and the splice checks per file
that every node nests in its parent (`concorde-front/src/splice.rs`, `nested`) before anything is uploaded.

## Unbounded paths (`CONCORDE_GPU_UNBOUNDED=1`)

Paths whose kernels are not bounded yet run only with `CONCORDE_GPU_UNBOUNDED=1` on top of their own switch
(`concorde_gpu::safety::unbounded`); their tests skip with the reason otherwise:

- the GPU macro expander (`concorde-expand`, `GpuExpander`, reached only from tests and `bench_expand`): `exp_match` has
  no fuel (per thread `J * R * (L + 1,024) * 2,176` steps, input-derived), `exp_plan` 2^24 steps per job.

## Inventory

`T` is a dispatch's thread count, `n` tokens, `N` arena nodes; std-graph values are measured or derived from the limits
(`Limits::for_nodes` at 2.5M nodes). "Default" means it runs in every `concorde build`.

### concorde-gpu (primitives, keep-awake, boot)

| kernel | loops and bounds | cap | threads | worst per dispatch |
| --- | --- | --- | --- | --- |
| `scan_u32_blocks`, `scan_u32_add_offsets` | none | 4, 5 | n/4 | about 2n / 3.85e6 ms per scan |
| `reduce_{sum,max,min}_u32` | `k < 16` | 16 | n/16 | n / 3.85e6 ms per level (at most 3) |
| `ops_compact_indices`, `ops_scatter_kept_u32` | none | 3 | n | 3n / 3.85e6 ms |
| `ops_fill/iota/copy/gather/scatter` | none | 2 | n | 2n / 3.85e6 ms |
| `ops_plan_chain` | `l < levels` (at most 4) | 4 | 1 | 0; clamps a device count to its capacity (a count past it would size every grid of the chain: 1.1 s for a scan) |
| `radix_hist`, `radix_scatter` (u32, u64) | constants of at most 16 | 17, 35 | n/16 | a pass about 3.3n / 3.85e6 ms; a u64 sort 27n / 3.85e6 ms |
| `mk_count_0` (`concorde_gpu::awake`) | 10,000 steps | 10,000 | 1 | 10 ms by construction (~4 ms real), two leases in flight, stopped on drop |
| boot wake (blit) | none | - | 1 KiB fill | about 0 |

Lengths are at most 2^31 - 1 (`Len::validate`); these run inside their callers' command buffers and count there.

### concorde-lex (GPU lexer: bounded)

Not on the default build path (the boot-window loader uses `CpuLexer`, the byte-identical twin), but time-bounded by
construction: `lex_ws` / `file_prologue` / `CHAIN` loops are capped per chunk/file, and `lex_intern_insert` /
`lex_preseed` cap linear probes (setting table-overflow so `lex_blocking` retries with a larger table or errors
cleanly). Every command buffer stays under 50 ms.

### concorde-syntax (the parser: default, the front's body batches)

A deep batch (`Parser::deep_attempt`: the early body batch and every body round of 64k tokens or more) is three or more
command buffers, each checked before its commit (`deep::buffer_ms`, `deep::trees_ms`):

| command buffer | kernels | worst case (by construction) | std's early batch (942,686 tokens, 1.94M records of room) |
| --- | --- | --- | --- |
| token trees | `syn_classify`, `syn_tree_*`, `syn_files_*`, 2 scans | load class, 150 loads a token at most (`syn_tree_match`'s search for an open delimiter's close: 31 at the leaf level, then 31 up and 32 down per level of the min tree): **36.7 ms**; a batch over 1.2M tokens goes to the CPU twin | part of 20.8 ms of GPU for the batch |
| units pass | `syn_frag_seeds`, 12 levels of `syn_parse_plan` + `syn_parse` | path budget `DEEP_PATH` = 2^15 (16.4 ms), pool `DEEP_UNITS_POOL` = 30M (32.7 ms), planning: **49.1 ms** | path 15,086 (2.2x), pool 9.0M (3.5x) |
| body passes, final count, relocation (as few buffers as fit: one on std) | `syn_fuel_arm`, 3 x (counts, `syn_deep_queue`, 16 levels), final counts and probe, `syn_rec_pos`, `syn_relocate` | path 2^15 (16.4 ms) and pool `DEEP_POOL` = 2^23 (8.7 ms) in the conservative class; walks 4 x 4,096 + 2^13 links (5.7 ms), counts 4 words a token and 2 a record per pass, relocation 9 a record (12.5 ms) in the load class: **43.3 ms** | path 6,973 (4.7x), pool 0.82M (10x) |

The later two arm their fuel on the GPU (`syn_fuel_arm`: a fresh path budget and pool, a drained pool stays drained,
what the buffer before took kept for `CONCORDE_SYN_FUEL=1`, which prints every buffer's path and pool use). No free
steps: 256 per unit and 2 per walk would be 17.6M + 9M steps the pool does not bound (18 ms in the load class, 73 in the
conservative one). The std graph's second batch (530,879 tokens): units pass path 3,365 and 4.65M of pool, body passes
493 and 0.33M. Measured GPU time of the early batch: 20.8 ms in three buffers.

What does not fit goes to the CPU twin (`Parser::deep_end`, the same arena and errors): a batch over
`MAX_DEEP_TOKENS`, one whose command buffer would be over the target, one that runs out of fuel (the 6,000-term chain:
its record walks drain the units pass's pool; 85 ms on the CPU), one nested deeper than its three body passes.

`run_pass` (the header parse, `parse_seeded`, `parse_all_bodies_from`) is off the default path: test harnesses and
examples use it on known inputs (all of rust-src in one buffer: `tests/body_split.rs`). Its budgets are path 2^18 and
pool 2^26: 131 + 70 ms in the conservative class, plus per-element terms that grow with the input; the fuel tests
(`tests/fuel_bound.rs`, a grammar that never ends, levels past the path budget) run on it and fail with the fuel error.

### concorde-codegen (GPU back end: opt-in)

Not on the build path by default (the driver uses `CpuBackend`; `CONCORDE_CG=gpu` selects it, with the CPU twin as the
fallback); tests and examples. One command buffer per module: `cg_measure`, a scan, `cg_layout`, `cg_image_patch`,
`cg_image_copy`, `cg_emit`, `cg_reloc`, `cg_unwind` (the unwind tables' code offsets, one thread per record, at most 4
or 8 byte stores, 12 steps each in the worst case), `cg_sha_pages`. Every loop is bounded by a constant (at most 4, 6,
8, 16, 64) or by the stencil table's largest stencil; `cg_emit`'s `COPYN`/`MEMCPY` copy stops where the offset leaves
its field (at most 4,099 iterations, the twin too). `Backend::compile` computes the buffer's worst case from the module
(per op the largest stencil's steps, the copies bounded by the file's size bound, image words, pages, relocations,
unwind records, the longest thread per stage) and fails, naming the limit, above `TARGET_MS` instead of submitting. It
checks the load class only; in the conservative class its throughput side would be 4x: not checked.

### concorde-check (GPU-first data-parallel kernels)

The old unbounded host-roundtrip lockstep, resident-drain, and standalone `gpu2::{intern, probe}` prototypes were deleted. The live data-parallel kernels (`gpu::punify` + `gpu2::co_check`, `docs/GPU-FIRST.md`) charge every loop step of every thread to bounded `GpuFuel` from a pool per command buffer, and check each buffer's worst case in the conservative class before commit (at most 45 ms, else the twin runs instead):

| kernel | loops and bounds | worst case |
| --- | --- | --- |
| `chk_punify` (parallel unification) | bounded union-find & composite pair pass; order-dependent bodies marked for exact redo | checked per batch; std hello 0.60 ms |

### concorde-ty (collect: default)

Every one of the 21 looping kernels starts one `TyFuel` per thread (a `GpuFuel` with the kernel's cap in this run, no
free steps, runs doubling up to 4) that it passes to its helpers (`thread TyFuel* fu`), and `FUEL_STEP` leaves its loop
when the site's budget is spent or the thread's fuel is gone:

- **Caps** (`fuel::KERNELS`): tight, about 4x the most steps one thread took on the std graph (in parentheses;
  `CONCORDE_TY_FUEL_STATS=1`): `ty_insert` 64 (3), `ls_insert` 512 (69), `ls_assign` 256 (34), `ty_attrs` 64 (10),
  `ty_gen_info` 1,024 (136), `ty_classify` 256 (29), `ty_wscatter` 64 (6), `ty_leaf_info` 256 (32), kids 2,048 (406),
  `ty_inst_size` 1,024 (132), `ty_inst_copy` 256 (36), `ty_ident_req` 1,024 (132), `ty_step_a` 512 (65), `ty_pred_flag`
  128 (18), predicates 4,096 (943), `ix_flag` 128 (13), `ix_rec` 1,024 (178), `ix_spec` 4,096 (723), `ty_binder` 512
  (111; the binder signatures of fn pointer and trait object types, `binder.metal`, CPU twin `binder.rs`, GPU == twin on
  the std graph in `tests/binder.rs`). The host writes the run's caps into each command buffer's region (`W_CAPS`);
  `TY_CAP_*` are the wide caps (`FLAT` 4,096, `NESTED` 16,384, `WALK` 65,536).
- **Pools**: each group of dispatches (`fuel::GROUPS`: preparation, W nodes and kids, instance rounds, binder
  signatures, generics, four lowering rounds, predicate sources, predicates, impls, impl index) adds its share, 4x what
  it took on the std graph scaled by the arena (`CONCORDE_TY_SPLIT=1` measures them: 7.2M, 2.4M, 1.0M, 0.011M, 0.8M,
  1.9M, 0.23M, 0.43M, 0.06M, 0.46M; later instance and lowering rounds a quarter of the first's). The host writes the
  pool (`W_POOLV`) and `ty_fuel_init` fills it, or leaves it empty after a buffer that ran out.
- **Command buffers**: `Submit::fit` starts a new one when the next group would take the current one over the target in
  `branchy_buffer_ms`. On the std graph two: the preparation, the W nodes and the instance rounds (**49.5 ms**, 10.7M of
  43.6M taken, 4.1x), then the binder signatures, the generics, 16 lowering rounds, the predicates and the impl index
  (**44.7 ms**; 4.1M of 22.6M, 5.5x); 3.5 and 6.2 ms of GPU.
- **Redo**: a run that runs out (`fuel::FUEL_ERR`) runs again with the wide caps and 4x shares; the predicates and the
  impl index are cut into two groups each so that a group's wide caps fit one buffer (`ty_pred_flag` and `ix_flag` walk
  to the root: 32.8 ms each). The 6,000-term chain: 12 command buffers, every worst case within 50 ms.

### concorde-resolve (resolve, header pass, body paths, queries: default)

Every looping kernel gives each thread one `GpuFuel` (its cap `RCAP`, no free steps, runs doubling up to 16, the command
buffer's pool) that travels with the `ovf` word the helpers already took (`RFuel`); every step of every loop, binary
searches included, takes one on top of the loop's own `FUEL_*` budget. The out-of-line helpers take it by value and
return it ("Out-of-line calls").

- **Caps** (`consts::cap`): about 4x the most steps one thread took on the std graph (in parentheses; `twin::steps`,
  `concorde-front/examples/resolve_fuel.rs`, CPU only): classify 128 (23), def scatter 256 (33), def parents 256 (49),
  def modules 256 (24), crate roots 256 (17), visibilities 1,024 (14), entries 256 (12), import counts 1,024 (18),
  import records 512 (84), synthetic entries 512 (127), an import round 4,096 (1,042), header paths 2,048 (394), body
  count 16,384 (4,466), body paths 65,536 (31,896: the longest body's walk; 2.1x), header pass count 2,048 (363),
  header pass paths 32,768 (8,823), merge 128 (18). Wide caps (`WIDE_*`, `Params::wide`) for the kernels with `Params`:
  the walks to the root 2^16 + a little, the others up to their loops' budgets.
- **The crate roots' `extern crate` table** (`dyn_ext`): a row per extern prelude entry, at least 32; `ext_find`'s scan
  of it takes a step of fuel per 32 rows past the first 32, so inputs of up to 32 rows take the steps they took. Past its
  rows, `OVERFLOW` bit 32 and the run again.
- **Pools**: each looping dispatch adds a share to its command buffer's pool, 4x what its threads took on the std graph
  (prepaid) scaled by the arena (`consts::pool`); the body passes by their body nodes. The import rounds take 1.5x the
  bound of every import pending in every round.
- **The chain** (`gpu::Gpu`): dispatches go into the current command buffer while `branchy_buffer_ms` of its caps and
  shares stays within the target; a dispatch whose share does not fit beside its own cap is cut into parts
  (`Params::part`, `part_range`: the header paths in two parts on std, the body paths in two). Command buffer k charges
  status word `POOL0 + k % 32`, armed by its first dispatch (`res_arm`) from the buffer before it with the value the host
  wrote before the commit (in a buffer the GPU only reads: the host never writes the status words while the chain runs);
  a drained pool stays drained down the chain.

The per-buffer worst cases and what std took are in "Status" below.

On the 6,000-term chain the tight run runs out in classify; the wide run takes 31 command buffers (each within 50 ms),
the header pass and the body passes go to the twin where they run out, and the tables equal the tight run's on inputs
both finish (`concorde-front/tests/chain.rs`, `body_twin.rs`, `head_pass.rs`).

### concorde-superopt (the search of `-O4`)

Reached only by `-O4`. A change to a kernel sets `REVIEWED` in `src/gpu_run.rs` to `false` until its bounds have been
reviewed again: then the kernels run only with `CONCORDE_SUPEROPT_GPU=1` (the crate's own tests and measurements), and
their CPU versions in `gpu_eval.rs` do the work, with the same results.
Every command buffer holds one dispatch.

| kernel | loops, all charged before they turn | most steps of a thread | threads then (M5 Pro) |
| --- | --- | --- | --- |
| `superopt_eval_batch` | 8 instructions read, 64 vectors x (4 inputs + 8 instructions + 1) | 841 | 262,144, never more |
| `superopt_eval_super`, `superopt_fingerprint_super`, `superopt_score_super_batch` | 24 instructions read, 64 vectors x (8 inputs + 24 instructions + 1) | 2,137 | 10,240 |
| the same on 128-bit vectors | an instruction with a loop over lanes counts its turns: 16 (bytes) or 8 (halves, the byte sum) | 25,177 | 5,120 |
| `superopt_stoke_mutate_score` | 2 trials x (the seed copied, 3 mutations that move every instruction, 64 vectors x (inputs + instructions + 1), the comparison with the seed) | 2,858 | 2,560 |

A batch of mutations asks for up to 4 trials of each program number. A thread does at most `bound::SHARE` (2) of them and
the thread next to it the others, because the longest thread bounds the command buffer. Every trial has random numbers of
its own (from its number `4 id + trial`), so what is found does not depend on how the trials are divided.

- **Fuel.** No free steps (`fuel_begin_chunk(pool, cap, 0, ..)`), so the pool bounds all threads together. A thread of an
  evaluating kernel knows its steps when it has read its program: it prepays all of them with one atomic (two for
  vectors), and the host's pool is the exact sum of what the threads need (`bound::super_steps`, the same formula), so a
  drained pool there is a bug. A thread that finds the pool empty leaves before its first loop. The mutations pay as
  they go, in runs of 64 to 512, from a pool with the most steps of every thread.
- **Status word.** `fuel[1]` counts the threads that ran out. A batch with one is an error, the session ends and the CPU
  version does the work.
- **Sixteen vectors.** The mutation kernel scores by the first 16 vectors and looks at others only to confirm a program
  that is right on all 16. The search hands it those 16 alone, so its longest thread takes 674 steps and not 2,306.
  When the last part of a batch is done, its slot becomes a batch of the scoring kernel (`gpu_run::Slot::check`): the
  programs that are right on the 16, the first ones of each kind, on the other 48 vectors, first at most 384. If so
  many of them are wrong that there is room left for hits, the next ones follow, up to 16,384 (`Found::MOST`) in a
  command buffer; each takes programs off a list that nothing is added to. The batch is done after that, and its hits are the same ones in the same
  order as with all vectors in the first kernel (`tests/kernels.rs`, `checked`).
- **Parts.** A batch of mutations (up to 49,152 program numbers, 98,304 threads) takes as many command buffers as it needs,
  one after the other. A thread's number decides its mutations, and it writes one word for each of its trials at its own
  place and nothing else, so the parts leave what the whole would, in any order; the host makes the programs of the hits
  it keeps again from their numbers.
- **Time.** The work of a command buffer of the search stays under 32 ms by calculation (31.95: `bound::MS` = 49 less
  `bound::DELAY_MS` = 17.05, which is kept free for delays). The delay is the Mac's: now and then a command buffer takes
  longer, whatever is in it. The longest one seen so far is 20.6 ms, more than is kept free, and there may be longer ones
  ("The delay" below). With it and 5 ms for the GPU's lowest clock (an estimate) a full command buffer takes 57.6 ms, under
  the 100 ms that no command buffer may reach.
  The work (`bound::work_ms`) is *longest thread* x (*L* + *n* x *t*) x 1.1 x the clock factor (`chip::slower`). *n* is
  the most SIMD groups of 32 threads a core gets: the threadgroups divided by the cores (`chip::cores`), rounded up,
  times the SIMD groups of one.
  *L* is what a step takes when its SIMD group is alone on the core, *t* what each group of the core adds. Every thread is
  charged as if it were the longest, so it does not matter which core gets which, nor how the steps are spread.
  `bound::room` turns that around: the most threads whose work stays under 32 ms. `bound::split` cuts a batch by it, and
  `gpu_run.rs` checks each command buffer again before its commit.

  | ns a step | *L* | *t* | full core (*n* = 24), with the 10 % |
  | --- | --- | --- | --- |
  | `superopt_eval_batch` | 1,700 | 52 | 3,243 |
  | the three that evaluate a `GpuSuperCand` | 4,800 | 430 | 16,632 |
  | their turns of a loop over lanes | 100 | 45 | 1,298 |
  | `superopt_stoke_mutate_score` | 4,800 | 680 | 23,232 |

  Why this is an upper bound: *t* is the time of a measured row divided by the SIMD groups a core had in it, as if they had
  filled it. So it contains whatever limits how many groups a core runs at a time: registers, threadgroup memory (16 KB
  for 128 threads of the mutations), or the machine's 24. Groups that fill the core again and again cost *n* x *t*
  together, and a last round that does not fill it at most *L* more. This rests on two things: the threadgroups are spread
  evenly over the cores at the start, and a fuller core does not need more time per group than the row that *t* comes from.
  Rows with up to 24 groups a core confirm the second ("Fuller cores" below). The prices are those of the slower of the two
  clocks the GPU was seen to run at.
  Until 2026-12-24 the bound was the longest thread + all steps at the throughput of the whole GPU. That is none when the
  long threads share a core or come one block of 480 SIMD groups after the other: the command buffers of the mutations could
  have taken over 100 ms by it (they took 9.60 ms at most).

  | command buffer on 20 cores | steps of the longest | threads | work | with 17.05 ms for delays |
  | --- | --- | --- | --- | --- |
  | mutations of up to 12 instructions, 4 inputs, 16 vectors | 674 | 35,840 | 31.8 ms | 48.8 ms |
  | mutations of up to 16 instructions, 4 inputs, 16 vectors | 842 | 25,600 | 29.6 ms | 46.7 ms |
  | mutations of up to 16 instructions, 64 vectors (only the tests) | 2,858 | 2,560 | 23.6 ms | 40.7 ms |
  | right programs on the other 48 vectors | 1,025 | 16,384 | 20.9 ms | 38.0 ms |
  | scores of 24 instructions, 64 vectors | 2,137 | 10,240 | 27.5 ms | 44.5 ms |
  | scores of 24 instructions, 16 vectors | 553 | 66,560 | 30.1 ms | 47.2 ms |
- **In flight.** At most `MAX_IN_FLIGHT` (2) command buffers with `commit_notify` in the process, and none beside the
  front end's or code generation's (the guard's turns); other batches wait on the host, at most 8 a session. Two that run
  side by side share the machine, and each one's time can hold the other's work, so a second one goes out only if the
  calculated work of both together stays under 32 ms (`gpu_run::Beside`, counted for the whole process): small
  batches overlap, large ones take turns. The session waits for its buffers before it goes away.
- **The GPU lock.** The process has it only while a batch of its own is on the GPU: it gives it back with the last one that
  ends (`release_lock_when_idle` after every commit), so the CPU parts of the search keep nobody waiting. When its batches
  follow each other without a gap it makes a break of 2 ms after 400 ms (`gpu_run::STRETCH`). While
  another process has the GPU, one thread of this one stands in the queue for it (`wait_for_lock`), and the batches wait:
  they are not done on the CPU instead. A batch that is still waiting when the whole search is over is dropped, and
  what comes back late is used all the same.
  `--superopt-stats` prints how long the search had the lock and stood in line for it, and how many batches came too late.
- **While measuring** (`CONCORDE_SUPEROPT_USE=1`, which also prints what each kernel took) every command buffer is compared
  with its own calculated work: the first one that takes longer than 17.05 ms + all of its work, or + half of it from 5
  ms of work on (`gpu_run::too_long`), ends the session. Nothing more goes to the GPU, and the CPU versions do the rest.

Each kernel alone on the GPU, one command buffer at a time (`tests/kernels.rs`, `alone`; M5 Pro, median of 5, the longest
in brackets; measured with the old bound and its larger command buffers, "calculated work" in this section is that one's, and
a thread did all 4 trials):

| kernel | programs | threads | steps | measured | calculated work |
| --- | --- | --- | --- | --- | --- |
| `superopt_eval_batch` | 8 instructions, all kinds | 59,446 | 46.2M | 3.22 ms (3.35) | 49.0 ms |
| `superopt_eval_super` | 24 scalar instructions, the slowest kinds (division, high products, bit counts, fields) | 17,641 | 37.7M | 12.85 ms (13.35) | 49.0 ms |
| `superopt_fingerprint_super` | the same | 17,641 | 37.7M | 12.91 ms (13.22) | 49.0 ms |
| `superopt_score_super_batch` | the same | 17,641 | 37.7M | 12.84 ms (13.62) | 49.0 ms |
| these three | 24 vector instructions that loop over bytes | 1,381 | 33.4M | 2.3-2.4 ms (2.83) | 49.0 ms |
| `superopt_stoke_mutate_score` | 64 seeds of 16 of the slowest instructions, every vector looked at; in parts | at most 3,726 | 19.2M | 13.93 ms (13.95) | 46.6 ms |
| `superopt_stoke_mutate_score` | seeds and limits as the search has them (it hands in 49,152 at most) | 65,536 | 17.2M | 6.17 ms (6.33) | 44.4 ms |

The longest thread alone (1,024 threads of the slowest programs, so that the throughput does not count): 0.48 ms of 1.0
in `superopt_eval_batch`, 4.8 ms of 9.8 in the three others, 11.95 ms of 26.6 in the mutations.

(These were measured when a step was charged 1.3 and 4.6 us; the command buffers are smaller since.)

**The delay.** Now and then a command buffer takes several ms longer, whatever is in it. Measured on an M5 Pro while other
programs ran (load 11 to 21): buffers with 1.9, 5 and 10 ms of calculated work, each 20 times after a pause (0.2 s, four
of them 1 s) and 20 times right behind another one, in turn with chains of plain fills (`ops_fill_u32` over 4 MB) of about
the same length (`tests/kernels.rs`, `clock_same`; the mutations all start from one program). Median / slowest in ms:

| command buffer | after a pause of 0.2 s | after 1 s | right behind another | over 1 ms later than the median |
| --- | --- | --- | --- | --- |
| mutations, work at most 1.91 ms, longest thread 320 steps | 0.69 / 2.07 | 0.61 / 1.40 | 0.66 / 2.05 | 2 of 40 |
| 37 fills | 0.86 / 9.99 | 0.93 / 2.23 | 0.79 / 3.60 | 5 of 40 |
| mutations, 5.00 ms, 866 steps | 1.24 / 3.06 | 1.39 / 3.95 | 1.23 / 4.59 | 4 of 40 |
| 54 fills | 1.24 / 4.82 | 1.22 / 4.14 | 1.15 / 2.56 | 6 of 40 |
| mutations, 10.00 ms, 1,732 steps | 2.51 / 5.78 | 2.68 / 3.00 | 2.57 / 5.75 | 8 of 40 |
| 92 fills | 2.21 / 11.17 | 2.12 / 9.56 | 1.96 / 4.54 | 7 of 40 |
| `superopt_eval_batch`, 2.00 ms, 0.95M steps together | 0.71 / 1.54 | 0.68 / 0.77 | 0.69 / 1.56 | 0 of 40 |
| 30 fills | 0.73 / 3.16 | 0.76 / 1.10 | 0.64 / 4.31 | 4 of 40 |
| `superopt_eval_batch`, 5.00 ms, 3.8M steps | 1.17 / 5.55 | 1.10 / 1.14 | 1.58 / 5.06 | 7 of 40 |
| 32 fills | 0.85 / 11.68 | 0.77 / 0.78 | 0.69 / 1.65 | 3 of 40 |
| `superopt_eval_batch`, 10.00 ms, 8.7M steps | 2.46 / 7.33 | 2.24 / 8.07 | 3.45 / 7.96 | 9 of 40 |
| 60 fills | 1.57 / 9.09 | 1.34 / 1.60 | 1.28 / 2.63 | 7 of 40 |

Every command buffer of a kernel in this table was one of two handed in together: "after a pause" the first, "right
behind another" the second. Two that share nothing they write to may run at the same time, so these times can hold the
work of both, and a cost per step taken from them is not that of one command buffer. (The fills all write the same
buffer and take turns.)

The fills meet it as often as the kernels, up to 10.8 ms over their median, so it is a fixed part and no cost of a step.
Later on 2026-12-24 it was longer, each time on plain fills: 17.05 ms between 05:50 and 06:07 (load 76 to 78), 12.8 ms about
12:07 on 7 fills that take 0.10 ms, and 20.6 ms at 12:27 (load 65; 100 fills took 21.97 ms once, 1.33 at the median). So
the 17.05 ms that are kept free are not the longest one seen, and nothing says that 20.6 ms is.
The medians lie on lines: 0.15 to 0.19 ms + 1.32 to 1.37 us a step of the longest thread for the mutations, 0.29 to 0.43
ms + 0.21 to 0.36 ns a step of all threads for `superopt_eval_batch` (charged 1.04 ns). A pause before the
command buffer changes a median by at most 12 %. Longer command buffers met the delay more often, so a full one may meet
it more than once: of the full ones measured above, none took over 13.95 ms.

**What a step costs.** (*L* and *t* are from these rows; `bound.rs` holds its formula against each of them in a test.)
The same with 64 different programs of the slowest instructions, so that threads side by side differ
as much as they can (`clock_differ`; every row a process of its own; load 30 to 48): 20 times one command buffer alone after
a pause of 0.1 s, then 20 times two at once, of which the longer one counts. "Charged" is the calculated work of the steps
really taken (for two at once: the longest thread and the steps of both).

| command buffer | threads x longest | alone: median / slowest (ms) | of what is charged | two at once | of what is charged |
| --- | --- | --- | --- | --- | --- |
| `superopt_eval_batch` | 1,024 x 201 | 0.33 / 0.72 | 46 % of 0.72 | 0.32 / 1.00 | 34 % of 0.93 |
| `superopt_eval_batch` | 1,024 x 777 | 1.06 / 2.82 | 38 % of 2.77 | 1.06 / 3.06 | 29 % of 3.60 |
| `superopt_stoke_mutate_score` | 1,024 x 320 | 1.51 / 4.90 | 49 % of 3.07 | 1.57 / 4.71 | 46 % of 3.42 |
| `superopt_eval_batch` | 2,744 x 777 | 0.67 / 2.09 | 19 % of 3.50 | 1.04 / 2.23 | 21 % of 5.06 |
| `superopt_score_super_batch` | 2,280 x 322 | 1.43 / 3.52 | 41 % of 3.50 | 1.41 / 3.70 | 33 % of 4.26 |
| `superopt_stoke_mutate_score` | 1,024 x 866 | 3.58 / 8.78 | 44 % of 8.23 | 3.70 / 8.96 | 41 % of 9.11 |
| `superopt_eval_batch` | 11,481 x 777 | 1.23 / 2.83 | 14 % of 8.50 | 2.13 / 5.11 | 14 % of 15.06 |
| `superopt_score_super_batch` | 1,084 x 883 | 4.20 / 9.34 | 49 % of 8.50 | 3.93 / 11.84 | 41 % of 9.49 |
| `superopt_stoke_mutate_score` | 1,024 x 1,732 | 7.06 / 12.30 | 43 % of 16.52 | 8.11 / 13.09 | 44 % of 18.31 |
| `superopt_eval_batch` | 26,371 x 777 | 2.08 / 5.34 | 12 % of 17.00 | 3.96 / 7.01 | 12 % of 32.06 |
| `superopt_score_super_batch` | 1,217 x 1,741 | 7.60 / 12.94 | 45 % of 17.00 | 7.53 / 16.11 | 39 % of 19.20 |
| `superopt_eval_batch` | 45,711 x 777 | 3.06 / 7.24 | 11 % of 28.00 | - | - |
| `superopt_score_super_batch` | 4,429 x 2,137 | 9.33 / 20.54 | 33 % of 28.00 | - | - |
| `superopt_stoke_mutate_score` | 1,248 x 2,824 | 11.82 / 15.51 | 43 % of 27.45 | - | - |
| `superopt_eval_batch` | 61,500 x 777 | 3.86 / 9.29 | 10 % of 37.00 | - | - |
| `superopt_score_super_batch` | 8,483 x 2,137 | 12.01 / 23.56 | 32 % of 37.00 | - | - |
| `superopt_stoke_mutate_score` | 4,279 x 2,824 | 12.85 / 16.70 | 36 % of 35.77 | - | - |

The largest part of a charge that was used is 49 %. Two at once take hardly longer than one while the threads are few: the
longest thread decides, not the number of steps. In the kernels with the large `switch` it takes 4.1 to 4.8 us a step after
a pause (at least 1,024 threads, up to 3.3M steps together); 4.6 us were too little to charge. In some sizes the
first run, right behind other work and not after a pause, was much shorter (2.19 ms for a median of 4.20, 3.70 for 7.60,
5.89 for 11.82). That is the GPU's clock: 100 fills took 2.1 to 2.25 ms beside these medians, and 1.32 ms on a day when
other compilers kept the GPU busy. So the same command buffer takes up to 2.0 times as long at the slow clock as at the
fast one, and *L* and *t* are from rows at the slow one.

**Fuller cores.** 64 different programs of the slowest instructions as above, with few steps a thread, so that every core
is given up to 24 SIMD groups in a short time (`clock_full`; median of 20, each after a pause of 0.1 s; load 60 to 80).
All of them ran at the fast clock (100 fills: 1.32 ms). At the slow one they would take up to twice as long: the last
column.

| command buffer | threads x longest | SIMD groups a core | median / slowest (ms) | us a step and group | twice the median, of what is charged |
| --- | --- | --- | --- | --- | --- |
| `superopt_stoke_mutate_score` | 7,680 x 376 | 12 | 1.27 / 4.94 | 0.283 | 48 % |
| `superopt_stoke_mutate_score` | 10,240 x 376 | 16 | 1.54 / 8.30 | 0.255 | 47 % |
| `superopt_stoke_mutate_score` | 12,800 x 376 | 20 | 2.00 / 9.02 | 0.266 | 52 % |
| `superopt_stoke_mutate_score` | 15,360 x 376 | 24 | 2.40 / 10.27 | 0.265 | 55 % |
| `superopt_score_super_batch` | 5,120 x 421 | 8 | 0.89 / 4.08 | 0.264 | 47 % |
| `superopt_score_super_batch` | 10,240 x 421 | 16 | 1.29 / 6.55 | 0.192 | 48 % |
| `superopt_score_super_batch` | 15,360 x 421 | 24 | 1.98 / 8.78 | 0.196 | 57 % |

From 12 to 24 groups a core (8 to 24 for the scores) a group costs no more on a fuller core. The prices stay as they are:
at the slow clock these rows give 0.57 for the mutations' 0.68 and, on full cores, 0.39 for the scores' 0.43.

Real programs (`-O4` with a budget of 30 s on the benchmark files `heap.rs` and `numeric.rs`, the CPU versions counting
in place of the kernels, `CONCORDE_SUPEROPT_TWIN=1 CONCORDE_SUPEROPT_USE=1`): at most 357 steps a thread for
fingerprints and 721 for scores of 2,137 (no pool ran dry), at most 3,422 of 5,784 for the mutations with 4 trials a
thread, 285 to 336 on average.

## Status: every default-path command buffer

> **Known gap (2026-12-24, being fixed).** The 500 ns per step of the branchy class is too low when 32 threads side by
> side each run another case of a big `switch`: measured 7 us per step for `syn_parse` (0.3 us when all run the same
> case), up to 2.3 us for the search of `-O4`. The worst cases of the parser's units pass and body passes in this table
> are therefore not 49 and 43 ms: a path of 32,768 such steps would take about 230 ms. All of rust-src stays under
> 0.46 us a step. The resolver and the type stage are not measured yet. Until the fuel charges by the number of
> different cases, "within 50 ms by construction" does not hold for these kernels.

Worst case by construction in the conservative class, and what the std graph measured:

| stage | command buffer | worst case | std: measured (margin) |
| --- | --- | --- | --- |
| boot | wake blit | ~0 ms | - |
| parser, per deep batch | token trees | 36.7 ms (load class, 942,686 tokens) | 20.8 ms of GPU for the early batch's three buffers |
| | units pass | 49.1 ms | path 15,086 of 32,768 (2.2x), pool 7.5M of 31.5M (4.2x; runs up to 64) |
| | body passes, final count, relocation | 43.3 ms | path 6,973 (4.7x), pool 0.80M of 8.4M (10x) |
| resolver | select, classify, defs, containers, visibility, entries, import records, globs, import rounds 1-4 | 47.7 ms | 8.8M of 35.9M (4.1x); per-thread maxima 4-15x under the caps |
| | import rounds 5-8 | 13.1 ms | 0 of 4.7M (std's imports are all resolved after 4 rounds) |
| | header paths x 2 | 40.8 ms each | 8.3M, 10.8M of 38.2M (4.6x, 3.5x); 394 of 2,048 per thread (5.2x) |
| | header pass (count, paths, merge; the paths armed from the count's pool) | 31.5 ms | 3.7M of 13.5M (3.6x); 8,823 of 32,768 (3.7x) |
| | body count | 16.8 ms | 2.1M of 8.3M (4.0x); 4,466 of 16,384 (3.7x) |
| | body paths x 2 | 48.0 ms each | 7.8M, 6.8M of 14.6M (1.9x, 2.2x); 31,896 of 65,536 (2.1x). The default path gives the GPU only the bodies outside the largest half of the body nodes (the CPU twin takes those): one part, 7.2 ms of GPU time; the bounds are computed for whatever bodies the pass gets |
| | queries (942 on std hello; 2,048 steps a query, at most what fits beside the cap) | 10.2 ms (43.1 ms for 2^16) | 0.22M of 1.9M |
| | lenient pass (one thread, resumable) | 32.8 ms (cap 2^16) | - |
| type stage | preparation, W nodes, instances | 49.5 ms | 10.7M of 43.6M (4.1x); per-thread maxima 4-21x under |
| | binder signatures, generics, lowering rounds, predicates, impl index | 44.7 ms | 4.1M of 22.6M (5.5x) |
| after a fuel redo | every wide-run buffer of the resolver and the type stage | within 50 ms (checked before each commit) | 6,000-term chain: 31 + 12 buffers |

**Every default-path command buffer is within 50 ms of GPU time by construction in the conservative model** (the
largest: the type stage's first buffer 49.5 ms, the parser's units pass 49.1 ms, the resolver's body paths 48.0 ms), on
any input: a larger or denser input gets more command buffers, the CPU twin, or (beyond the wide caps, or a type-stage
group of more than about 7x the std graph's share) the fuel error, never a longer buffer. Off the default path: the
parser's `run_pass` (test harnesses, 200+ ms), codegen (load class only), the search of `-O4` (work under 32 ms), and the
gated expander.

## Tests

- `crates/concorde-syntax/tests/fuel_bound.rs`: a program that never ends (32,768 units out of fuel: 11 ms wall; 64
  units at the cap: 26-37 ms) and one that scans level after level past the path budget (10 levels of 65,536
  identifiers: 23 ms wall); the parse fails with the fuel error. `tests/deep_fallback.rs`: a 6,000-term chain in a body
  and a batch over the token limit go to the CPU twin and equal it (also through `begin_frags`).
- `crates/concorde-gpu/src/flight.rs` (unit tests) & `crates/concorde-gpu/tests/awake.rs`: flight tracking, `MAX_LIVE`,
  and bounded keep-awake leases.
- `crates/concorde-gpu/tests/call_conv.rs`: no out-of-line function of any crate's shaders writes its caller's memory
  through a `thread` reference (no GPU), the allowed call forms equal their twin on every thread (GPU, about 1 s), and
  `--ignored` probes the forbidden ones. `crates/concorde-resolve/tests/determinism.rs`: 60 header resolutions of the
  std graph in one process give the same tables (1.4 s).
- `crates/concorde-codegen`: `e2e`, `cpu_twin` under the bound check.
- `crates/concorde-ty/tests/fuel_bound.rs`: a tiny crate with a pool of 64 steps and with caps of one step, and the std
  graph with caps of one step (`--ignored`): the stage fails with the fuel error (both runs), the buffers after the
  first start with an empty pool. `tests/fuel.rs` checks without a GPU that every loop is fueled, every looping kernel
  has its cap and runs on with an empty pool, and every group fits a command buffer at std's size and 8x it, tight and
  wide.
- `crates/concorde-resolve/tests/fuel_bound.rs`: pools of one step fail the header resolution (both runs), and with the
  redo on the body resolver and the header pass give the twin's records (equal to the kernels'); parent loops fail fast
  in both runs. `tests/heads.rs` (tiny, first run at `CONCORDE_GPU_MAX_MS=100`).
- `crates/concorde-superopt/tests/kernels.rs` (`--test-threads=1`): the five kernels equal their CPU versions word for word and charge the same steps, on every operation and type; pools that run dry fail the
  evaluating kernels and leave the mutations' result as it is; six threads hand in more batches than there are slots.
  `tiny` runs first after a change, `alone` (`--ignored`) measures. `src/bound.rs`: every worst case fits.
- `crates/concorde-front/tests/deep_nesting.rs`: the 6,000-term chain resolves and collects (the wide runs, the CPU twin
  of the parser), and `Deep` resolves.
