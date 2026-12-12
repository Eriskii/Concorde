# GPU safety: every command buffer bounded in time

The user's Mac rebooted three times (2026-12-09 twice, 2026-12-11) while our processes had GPU work queued or running:
WindowServer hung in Metal submission. A runaway kernel cannot be stopped from the CPU (aborting the process does not
end a kernel that is already running), so the only protection that holds is a bound that every command buffer meets by
construction: **every command buffer's worst case stays well under 100 ms of GPU time** (`concorde_gpu::safety::
TARGET_MS` = 50 ms), on any input, not only on the inputs we tried. Waiting for the GPU may take long (other agents and
the user's own jobs keep it busy); executing may not. This file is the inventory of that bound, kernel by kernel, and
the state of the work. `docs/ARCHITECTURE.md` "GPU safety" has the rules; `docs/AGENTS.md` the procedure.

## The model

`concorde_gpu::safety`, measured by `crates/concorde-gpu/examples/step_cost.rs` on this machine (M5 Pro, 20 GPU cores):

- a **step** is one dependent load that misses the caches: **233 ns** for one thread (`STEP_NS`, the latency side);
- the whole GPU completes **3,850 such steps per microsecond** once about 4k threads run (`STEPS_PER_US`, the
  throughput side). A scan over contiguous words is charged one step per element (pessimistic: a 128-byte line serves
  many of them);
- a dispatch's worst case is `max(cap * 233 ns, steps / 3,850 per us)`, where `cap` is the most steps one thread may
  take (all its loops together: nested budgets multiply, sequential ones add) and `steps` all its threads together
  (`safety::worst_ms`);
- a command buffer's worst case is at most the sum, over its dispatches in a row, of the longest thread of each, plus
  every step it may take at the throughput (`safety::buffer_ms`). This additive form is conservative: a dispatch's
  latency and its throughput overlap.

**Two cost classes.** The load class above came from one load chain that every thread runs the same way. Branchy
loops (an interpreter or a rule dispatcher whose threads take different paths through a large switch: `syn_parse`,
the checker's rule and drain kernels, `exp_match`; `ty_step_a` and the kids and predicate kernels switch on node kinds
too) cost more, measured 2026-12-12:

| what | latency per step | throughput |
| --- | --- | --- |
| load class (`examples/step_cost.rs`) | 233 ns | 3,850 steps/us |
| `syn_parse` spinning on one instruction (`tests/fuel_bound.rs`) | 84-99 ns | - |
| `syn_parse` on real input, the critical path (the header parse of all of rust-src in one buffer: 105,294 path steps, 40-49 ms) | at most 461 ns | - |
| `syn_parse`, the body passes over all of rust-src with no free steps (every step counted by the pool) | - | 1.2k-1.5k steps/us (2.6-3.2x below) |
| a switch over a dependent load (`examples/branch_cost.rs`) | 360 ns | not conclusive (the case arithmetic changes the walk's cache behaviour) |
| the checker's drain lanes (agent gpucheck) | 1.5 us per (heavier) step | 1.9x below |

So `safety::BRANCHY_STEP_NS` = 500 ns and `BRANCHY_DERATE` = 4 (`branchy_buffer_ms`) are the class for branchy loops.
The tables below give both where they differ; the branchy column is the one to hold a branchy kernel to.

## Fuel in time (`FUEL_MSL`, `crates/concorde-gpu/shaders/fuel.metal`)

A per-loop budget does not bound time: nested loops multiply their budgets, and a budget per thread says nothing about
a dispatch of a million threads. The model every crate converts to:

- one `GpuFuel` per thread, charged by **every step of every loop the thread runs** (`fuel_take`), in the kernel and in
  every helper it calls, so the steps of nested loops add up;
- a **cap** per thread (the latency side);
- **free** steps per thread, then chunks prepaid from a **pool**, one device word per command buffer (the throughput
  side). With no free steps (`fuel_begin_chunk(pool, cap, 0, chunk)`) all threads of a buffer together take at most
  the pool, whatever their number; a small chunk keeps the prepaid steps a thread does not use small. Same-address
  atomics are cheap on this GPU: one charge per thread costs within 1% of none (`examples/pool_cost.rs`);
- a thread that runs out **empties the pool**: every later charge fails at once, and every thread that checks
  `fuel_alive` when it starts stops, so one command buffer holds at most one dispatch of runaway threads;
- running out **fails the stage** (an error that names the budget), never a different result and never a retry with
  larger limits. Results on real inputs are unchanged because every budget is a measured maximum times a margin.

A step is one decrement and one test (`fuel_take` keeps the steps left in its current run): 4M threads x 256 steps of
a cached load take 3.23 ms plain and 5.63 ms counted (7.60 ms before the fast path).

## Queued or running (`crates/concorde-gpu/src/flight.rs`)

The two watchdog trips before the last reboot (2026-12-10 23:26, 2026-12-11 06:58: waits over 5 s while building
tests/ui files) could not be explained: the guard only knew that a wait was long, not whether the command buffer was
still queued behind other work or executing. Now every command buffer is recorded from its commit until it completes:

- its commit time and when Metal scheduled it (`addScheduledHandler`);
- whether the GPU has started it: `begin_batch` encodes a signal of a shared event before the first dispatch, and an
  observer thread reads it every 50 ms (the start is known to within 50 ms; a Metal call that blocked there could
  never hold up the watchdog);
- on completion `GPUStartTime` / `GPUEndTime`;
- the kernels encoded in it (the pipelines bound, named when they are created);
- separately, how long the process waited for the cross-process GPU lock.

On a watchdog abort the tripwire note and stderr carry a headline (`#12 queued (syn_parse x60, ...)` or `#12
running`) and every command buffer in flight with its status (committed, scheduled but not started, running since
when), how long it has been queued or running and its kernels, plus the last eight that completed with their queue
and GPU times. The short note is written first and the report added only if it is ready within a second, so nothing it
waits on can delay the abort. With `CONCORDE_TRACE` each command buffer is a `cb` event (kernels, commit, scheduled,
GPU start, GPU end) and the lock wait a span. The start event costs nothing measurable (`bench_fixed_costs`).

## Buffers in a row, buffers at once, and the wait limit

Several stages now commit command buffers back to back without waiting in between (the type stage's run, at most two
in flight, `concorde-ty/src/submit.rs`; resolve, the header pass and collect as a chain, `concorde-front/src/chain.rs`),
and two buffers on one queue may execute at the same time unless one writes a buffer the other binds. The bound holds
per command buffer (a buffer's own GPU time); buffers that overlap share the GPU, so together they take at most the
sum of their bounds. A wait on one buffer is watched for `CONCORDE_GPU_ABORT_MS` from its start, and inside that window
the process's own execution is at most the bounds of the buffers queued ahead of it: a handful, each at most a few
hundred milliseconds even in the branchy class, so about a second or two. A wait of tens of seconds is therefore other
work on the GPU (other processes, the user's jobs) or a buffer beyond its bound, and the watchdog's report now says
which. The guard caps buffers committed with `commit_notify` at `MAX_IN_FLIGHT` (2) per context, but not plain
`commit`s: the flight registry knows them all, and capping the process's buffers in flight there is the next guard
step that keeps "a handful" true by construction.

## Unbounded paths (`CONCORDE_GPU_UNBOUNDED=1`)

Paths whose kernels are not bounded yet run only with `CONCORDE_GPU_UNBOUNDED=1` on top of their own switch
(`concorde_gpu::safety::unbounded`); their tests skip with the reason otherwise:

- the GPU type check (`concorde-check`, `CONCORDE_CHECK_GPU=1` or the check example's `--gpu` / `--lockstep`):
  `chk_fire` and `chk_fire_pat` 4.3e9 steps per thread (a child walk's fuel is fresh on every call, inside other
  walks), `chk_fire_field` field scans without fuel, `chk_drain` 4e9 steps and a loop with no fuel, `chk_resolve`
  parked chunks uncapped per buffer;
- the GPU macro expander (`concorde-expand`, `GpuExpander`, reached only from tests and `bench_expand`): `exp_match`
  has no fuel (per thread `J * R * (L + 1,024) * 2,176` steps, input-derived), `exp_plan` 2^24 steps per job.

The inventory below lists their loops and the fixes they need.

## Inventory

`T` is a dispatch's thread count, `n` tokens, `N` arena nodes; std-graph values are measured or derived from the
limits (`Limits::for_nodes` at 2.5M nodes). "Default" means it runs in every `concorde build`.

### concorde-gpu (primitives, boot)

| kernel | loops and bounds | cap | threads | worst per dispatch |
| --- | --- | --- | --- | --- |
| `scan_u32_blocks`, `scan_u32_add_offsets` | none | 4, 5 | n/4 | about 2n / 3.85e6 ms per scan |
| `segscan_u32_blocks`, `segscan_u32_add_carry` | `k < 4` | 8, 6 | n/4 | about 3.5n / 3.85e6 ms |
| `reduce_{sum,max,min}_u32` | `k < 16` | 16 | n/16 | n / 3.85e6 ms per level (at most 3) |
| `ops_compact_indices`, `ops_scatter_kept_u32` | none | 3 | n | 3n / 3.85e6 ms |
| `ops_fill/iota/copy/gather/scatter` | none | 2 | n | 2n / 3.85e6 ms |
| `ops_plan_chain` | `l < levels` (at most 4) | 4 | 1 | 0; **now clamps a device count to its capacity** (a count past it sized every grid of the chain: 1.1 s for a scan) |
| `radix_hist`, `radix_scatter` (u32, u64) | constants of at most 16 | 17, 35 | n/16 | a pass about 3.3n / 3.85e6 ms; a u64 sort 27n / 3.85e6 ms |
| `boot_pump_fma` (default) | `i < 90` (host constant) | 90 FMA | 2^20 | 0.1 ms measured; at most 2 buffers queued, 250 ms of pumping at most; **now takes the GPU lock first** |
| boot wake (blit) | none | - | 1 KiB fill | about 0 |

Lengths are at most 2^31 - 1 (`Len::validate`); these run inside their callers' command buffers and count there.

### concorde-lex (GPU lexer: opt-in)

Not on the build path: the loader lexes on the CPU (`concorde-load`, `CpuLexer`). The resolve / ty test harness
(`concorde_resolve::harness::Stack`) lexed every input on the GPU; it now uses the CPU lexer (the twin: same tokens and
symbol ids) and the GPU lexer only with `CONCORDE_GPU_UNBOUNDED=1`, because concorde-resolve's `fuel_bound` test (a
300 KB line of 4,096 structs) put **151 ms** into one lexer command buffer. Still reached without the opt-in: the
GPU lexer's own tests (concorde-lex), concorde-syntax's test support and `lex_bench`, on known inputs. **Not bounded
by construction:**

| kernel | loops and bounds | worst |
| --- | --- | --- |
| `lex_main` STARTS | binary search (log files), backward scan of at most 256 | 6.8 ms |
| `lex_main` COUNT / EMIT | the chunk, but the last token's whitespace (`lex_ws`) and `file_prologue` run to the file's end | about file length per thread: 629 ms at a 2.7 MB file |
| `lex_main` CHAIN | walks every slot of one file | at least file length |
| `lex_intern_insert`, `lex_preseed` | up to `mask + 1` = 2^20 probes, each a byte comparison | over 733 ms |
| `lex_rank_*`, `lex_scan_tg`, `lex_tab_init`, `lex_plan`, `lex_intern_final` | constants | under 6 ms each |

Fixes: stop `lex_ws` at the chunk end (whitespace is never emitted), cap the probes at about 1,024 and report a full
table (`lex_blocking` already reruns with a larger one; ids are ranks, so results are identical), and charge the byte
comparisons and the chain walk to a `GpuFuel`.

### concorde-syntax (the parser: default, the front's body batches)

| command buffer | kernels | bound |
| --- | --- | --- |
| deep batch (`Parser::deep_attempt`; the early body batch and every body round of 64k tokens or more) | token trees (`syn_classify`, `syn_tree_*`, `syn_files_*`, 5 scans), `syn_frag_seeds`, 12 + 3 x 16 levels of `syn_parse_plan` + `syn_parse`, 4 x (counts, `syn_deep_queue`), `syn_rec_pos`, `syn_relocate` | latency: the levels at most `DEEP_PATH` = 2^17 steps in a row (30.5 ms), `syn_rec_pos` 2^13 links (1.9 ms), `syn_deep_queue` 4 x 4,096 (3.8 ms): 36 ms. Throughput at 942k tokens (std's early batch; limits: 68.8k units, 2.33M records): pool 2^26 (17.4 ms), free steps (256 per unit, 2 per walk x 5 walks: 10.7 ms), per-element kernels (about 26 ms: classify, trees, counts, relocation). **About 90 ms in the load class, about 190 ms in the branchy class** (`syn_parse`'s steps: 65.5 ms of latency, 88 ms of throughput); measured on std 15-17 ms |
| a pass (`Parser::run_pass`: header parse, `parse_all_bodies_from`; test harnesses and bodies left after the deep batch's passes) | `syn_parse_plan` + `syn_parse` per level (12 or 16), counts, `syn_rec_pos`, `syn_relocate` | latency `PATH_MAX` = 2^18 (61 ms) + 1.9 ms; throughput pool 17.4 ms plus per-element terms: about 90 ms at std size in the load class, about 250 ms in the branchy class; measured 40-49 ms for all of rust-src's headers or bodies in one buffer (tests) |
| relocation alone, body table | `syn_rec_pos`, `syn_relocate`; `syn_body_flags`, scan, compaction, `syn_body_units` | under 10 ms at std size |

What bounds them now (3658d25, then this work):

- `syn_parse`: the unit's own instruction budget (`isa::unit_fuel`, at most 2^17, ported to the CPU twin) and the
  buffer's fuel: every instruction **and every step of the scans an instruction makes** (`SKIPX`, `SKIPSET`, `SPLITIF`,
  the else chains, the statement cuts, `lookahead`, `stmt_kind`, `path_end`, `skip_angles`, cast types; they were not
  charged, one scan per instruction over the unit's range) is charged to a `GpuFuel` whose cap is what is left of the
  buffer's **path budget**: `PATH_MAX` (2^18; a deep batch `DEEP_PATH`, 2^17) steps for the longest unit of each
  level, added up by `syn_parse_plan` (`ctl[CTL_LVLMAX]`, `ctl[CTL_PATH]`). Before, the levels' caps added up: 60 levels
  of units at their cap were 1.8 s;
- `syn_rec_pos` walks at most `REC_WALK_MAX` = 2^13 links (was the pool's record count: 542 ms);
- the pool is a constant 2^26 (it grew with the input, 558 ms at its limit); free steps 256 per unit (was 1,024), 2 per
  walk then chunks of 16 (was 16 then 256).

Measured with `CONCORDE_SYN_FUEL=1` (2026-12-12): the std graph's body batches take a path of 22,059 and 3,858 steps and
3.8M and 1.7M of the pool, record chains of at most 15 links; all of rust-src in one buffer (`tests/body_split.rs`)
105,294 (headers) and 132,051 (bodies), 19.8M; the 6,000-term expression of `concorde-front/tests/deep_nesting.rs`
70,243, 21.9M, a chain of 6,000.

Left: at std size the deep batch is about 90 ms in the load class (latency 36, throughput 54) and about 190 ms in the
branchy class that `syn_parse` belongs to, and its per-element kernels and free steps grow with the batch (they are sized by its token count:
a user crate of several million tokens in one body round would pass 100 ms). Splitting the deep batch at its body
passes (each buffer re-arms the pool on the GPU, keeping a drained one drained) and routing batches above a token
limit to the CPU twin (same result) would bring every buffer to about 50 ms whatever the input. A program whose
body batch needs more than the path budget (a single body of hundreds of thousands of tokens) now fails with the fuel
error instead of parsing (principle 6: an error naming the limit).

### concorde-codegen (GPU back end: opt-in)

Not on the build path by default (the driver uses `CpuBackend`; `CONCORDE_CG=gpu` selects it, with the CPU twin as the fallback); tests and examples. One command buffer per module:
`cg_measure`, a scan, `cg_layout`, `cg_image_patch`, `cg_image_copy`, `cg_emit`, `cg_reloc`, `cg_unwind` (2026-12-12: the
unwind tables' code offsets, one thread per record, at most 4 or 8 byte stores, 12 steps each in the worst case),
`cg_sha_pages`. Every loop is bounded by a constant (at most 4, 6, 8, 16, 64) or by the stencil table's largest stencil, except `cg_emit`'s
`COPYN`/`MEMCPY` copy, which ran once per 8 bytes of `op.b` even after the offset left its field: it now stops there
(at most 4,099 iterations, the twin too). `Backend::compile` computes the buffer's worst case from the module (per op
the largest stencil's steps, the copies bounded by the file's size bound, image words, pages, relocations, unwind
records, the longest thread per stage) and fails, naming the limit, above `TARGET_MS` instead of submitting.

### concorde-expand (GPU expander: opt-in, gated)

| kernel | loops and bounds | worst |
| --- | --- | --- |
| `exp_match` | jobs per thread `ceil(n / 2048)`, arms, the match loop (`L + 1,024`), closures of up to 2,048 pops per step, recognizers to the end of the arguments; **no fuel** | unbounded (one job of 32 tokens: 540 ms) |
| `exp_plan` | `PLAN_FUEL` = 2^24 per job, its inner loops uncounted | over 3.9 s per job |
| `exp_write` | at most 64 words per thread | n x 1,024 threads: 12 ms at 40k jobs |

Fixes: a `GpuFuel` per thread (cap 2^16, 4,096 free, pool 2^25) charged by every loop, a job that runs out falls back
to the CPU (as any job without `PS_OK` does today); `PLAN_FUEL` down to 2^14 with its inner loops charged.

### concorde-check (GPU type check: opt-in, gated)

| kernel | loops and bounds | worst per thread |
| --- | --- | --- |
| `chk_fire` | child walks of 65,536 (fresh fuel per call) inside a child walk of 65,536; `FUEL_UP` 4,096 x child walks | 4.3e9 steps |
| `chk_fire_pat` | the same nesting, plus field scans without fuel | 4.3e9 |
| `chk_fire_field` | field scans without fuel (bounded by the field table) | 67,283 + 22 x fields |
| `chk_drain` | 65,536 pops x (chains of 1,024, occurs checks of 4,097), one loop bounded only by a pool word | 4e9 |
| `chk_resolve` | 64-link chains | 260; but parked chunks per buffer are uncapped (up to 170 ms) |

The driver's lockstep buffer holds one dispatch per kernel per ready submission (up to 2^20 items) plus a
`chk_resolve` per parked chunk. Fixes: one `GpuFuel` in the checker's context (cap 8,192, free `min(32, 2^25 / items)`,
pool 2^25), charged in the shallow chain, the child walks, the up walks, the peel loop and the field scans, with a
running-out item sent to the CPU rule (as `V_CPU` items are); cap the parked chunks per buffer; drop `chk_drain` (the
lockstep path drains on the CPU already).

### concorde-ty (collect: default)

Every one of the 20 looping kernels (75 loop sites) starts one `TyFuel` per thread (a `GpuFuel` with the kernel's cap,
no free steps, chunks of 4) that it passes to its helpers (`thread TyFuel* fu`), and `FUEL_STEP` leaves its loop when
the site's budget is spent or the thread's fuel is gone. Before, `FUEL_STEP` left only the innermost loop and its count
restarted at every loop entry, so the budgets multiplied through nesting and helpers: up to 2^92 steps per thread in
`ty_kids_count`, 2^75 in `ty_pred_count`, 4.3e9 in `ty_inst_copy`, `ix_rec`, `ix_spec`, 2.7e8 in `ls_insert`, with
0.1-2.5M threads per dispatch and 93 looping dispatches in the one command buffer of the run. Each command buffer's pool
is filled on the GPU (`ty_fuel_init`), which starts it empty if the buffer before it ran out. The run is now cut into
command buffers that fit `TARGET_MS` by `safety::buffer_ms` (load class), committed back to back (at most two in flight):

| command buffer | looping dispatches | worst case (load / branchy) | std graph: GPU ms, pool taken |
| --- | --- | --- | --- |
| preparation (`ty_attrs`, `ty_gen_info`, `ty_classify`, `ty_wscatter`, `ty_kids_count`/`emit`, `ty_leaf_info`) | 8 | 46.1 / 131 ms | 3.3 ms, 12.1M |
| instances x 3 and generics | 12 | 37.5 / 113 ms | 0.7 ms, 2.1M |
| 8 lowering rounds (`ty_step_a`, `ls_insert`, `ls_assign`, `ty_insert`) | 32 | 48.0 / 136 ms | 2.6 ms, 4.1M; then 1.3 ms, 2.2k |
| predicates | 6 | 43.2 / 126 ms | 1.0 ms, 0.7M |
| impl index and unset count | 3 | 40.3 / 119 ms | 1.3 ms, 0.5M |

Caps (`fuel::KERNELS`): 4,096 for single loops, 16,384 for nested searches, 65,536 for the walks to the root
(`node_alive`: as deep as legal input nests); pool 2^26 per buffer. The most steps one thread took on the std graph
(`CONCORDE_TY_FUEL_STATS=1`): 943 (`ty_pred_count`/`emit`), 723 (`ix_spec`), 406 (kids), 178 (`ix_rec`), 136
(`ty_gen_info`, `ty_inst_size`, `ty_ident_req`), at most 69 elsewhere; the largest pool use 12.1M (preparation). So the
caps have margins of 17x and more, the pools 5.5x. Results are unchanged (gates: front digest identical). Running out
fails `lower_headers` naming the buffer and the site; `tests/fuel_bound.rs` runs out with a pool of 64 steps and with
caps of one step, on a tiny crate and on the std graph: every buffer takes at most 0.6 ms of GPU.

Left: under the branchy class every buffer is 113-136 ms. Cutting the caps to about 4x the measured maxima (FLAT 1,024,
NESTED 4,096), the pool to 2^25 and the walk caps out of `ty_pred_flag` and `ix_flag` (they could reuse
`ty_classify`'s result) would bring them to about 50 ms.

### concorde-resolve (resolve, header pass, body paths, queries: default)

Every looping kernel gives each thread one `GpuFuel` (its cap `RES_CAP_*`, no free steps, chunks of 16, the command
buffer's pool) that travels with the `ovf` word the helpers already took (`RFuel`); every step of every loop, binary
searches included, takes one on top of the loop's own `FUEL_*` budget, and running out sets the FUEL bit as the
budgets do and fails the stage (never a retry). Before, the budgets multiplied: 1.3e10 steps per thread in
`res_ent_items`, 1.8e8 in `res_paths`, about 5e25 in the body and header-pass walks; `walk_prefix`'s segments, the
body walk's locals scans and `res_import_final` (one thread over every pending import) had no fuel at all. Now
`walk_prefix` has `SEGS`, the locals scans `LOCALS` (and the body walk pops the locals whose scope ended before it
scans: the same records, and std's longest body walk goes from 72,780 to 31,896 counted steps), and the lenient pass
is resumable across command buffers (a cursor in status words). Every buffer's worst case is checked against
`TARGET_MS` before its commit (`src/bound.rs`); the header resolution is four buffers committed back to back.

| command buffer | worst case (load class) | std graph: pool taken of pool |
| --- | --- | --- |
| defs (select, classify, defs, containers, visibility) | 37.3 ms | 10.4M of 67.1M |
| entries (entries, import records, globs) | 7.7 ms | 0.7M of 16.8M |
| 8 import rounds | 39.3 ms | 1.0M of 33.6M |
| header paths (`res_paths`) | 33.8 ms | 19.4M of 100.7M |
| lenient pass (one thread, resumable) | 30.5 ms (load), 65.5 ms (branchy): one thread of 2^17 steps | - |
| header pass count / paths | 19.6 / 32.8 ms | 0.9M |
| body count / body paths and merge | 19.6 / 48.0 ms | 2.2M / 15.5M of 67.1M |
| queries (2^16 per buffer) | provisional | - |

The caps are 3.9x to 341x the most steps one thread took on the std graph with every body or on the 6,000-term chain
of `concorde-front/tests/deep_nesting.rs` (`twin::steps`, `concorde-front/examples/resolve_fuel.rs`, CPU only),
the pools 4.3x to 58x what each buffer took (FORMAT.md, "Fuel"). Results unchanged: the twin-equality tests
(`body_twin`, `head_pass`, `heads`, `bodies`, `cpu_vs_gpu`) pass, the front digest is identical. In the branchy class
the larger buffers come to 100-135 ms (body paths: 2^17 steps at 500 ns and a 2^26 pool derated 4x).

Note for the merge with main (agent "front", 07e484f): main runs the header pass as one command buffer (count, scan,
copy, paths, merge); counted as the sum of its parts with these caps that is about 53 ms in the load class, over
`TARGET_MS`, so either the header pass keeps two buffers or `HEAD_COUNT` comes down (363 steps on std, 12,020 on the
6,000-term chain).

## Tests

- `crates/concorde-syntax/tests/fuel_bound.rs`: a program that never ends (32,768 units out of fuel: 11 ms wall; 64
  units at the cap: 26-37 ms) and one that scans level after level past the path budget (10 levels of 65,536
  identifiers: 23 ms wall); the parse fails with the fuel error.
- `crates/concorde-gpu/src/flight.rs` (unit test): a command buffer queued behind one that waits for the CPU is
  reported as queued with its kernel's name, then as completed with its queue and GPU times.
- `crates/concorde-codegen`: `e2e`, `cpu_twin` unchanged under the bound check.
- `crates/concorde-ty/tests/fuel_bound.rs`: a tiny crate with a pool of 64 steps and with caps of one step, and the std
  graph with caps of one step (`--ignored`): the stage fails with the fuel error, the buffers after the first stop at
  their start, every buffer takes at most 0.6 ms of GPU. `tests/fuel.rs` checks without a GPU that every loop is
  fueled, every looping kernel has its cap and alive check, and every planned buffer fits `TARGET_MS`.
- `crates/concorde-resolve`: every buffer is checked against `TARGET_MS` before its commit; `tests/heads.rs` (tiny,
  first run at `CONCORDE_GPU_MAX_MS=100`) prints each buffer's bound and pool use.
- `crates/concorde-gpu/examples/branch_cost.rs`, `pool_cost.rs`, `step_cost.rs`: the cost model's measurements.

## Other kernels on main (not converted here)

- **concorde-lower, flat lowering** (`shaders/flat*.metal`, `fl_run`; opt-in, `CONCORDE_FLAT=gpu`): its own fuel
  (`FUEL_MSL`: cap `2 * MAX_FN_WORDS` per thread, 256 free, pool `4 * words + 4096`), batches split so that
  `flat::gpu::worst_ms` stays under 25 ms with 6 x `STEP_NS` per step. In the branchy class its throughput side is 4x.
- **concorde-check, resident drain** (`check_resident.metal`, `chk_drain_lanes`; opt-in): agent gpucheck's own bound,
  1.5 us per step and its throughput derated 8x, at most 4,096 lanes per buffer: 24.6 ms by construction.
- **concorde-codegen** after complete's ops: the copy of `COPYN`/`MEMCPY` moves 32 bytes per iteration with
  post-increment, so one thread runs `op.b / 32` iterations; `Backend::compile`'s bound takes the longest thread from
  the module's largest copy. The new machine-instruction ops go through the stencil table, whose largest stencil the
  bound reads.

## Status (2026-12-12, agent "caps")

| crate, path | default? | by construction now |
| --- | --- | --- |
| concorde-gpu primitives | in their callers' buffers | linear in `n`, device counts clamped to capacity |
| boot pump, wake | yes | 0.1 ms per buffer; the pump now takes the GPU lock |
| concorde-syntax deep batch | yes | 90 ms (load class), 190 ms (branchy); measured 15-17 ms |
| concorde-syntax passes (header parse, leftover bodies) | harness, leftovers | 90 ms (load), 250 ms (branchy) at std size |
| concorde-resolve | yes | 7.7-48 ms per buffer (load), up to 135 ms (branchy) |
| concorde-ty | yes | 37.5-48 ms per buffer (load), 113-136 ms (branchy) |
| concorde-codegen (GPU) | no | checked per module against `TARGET_MS` before submitting |
| concorde-lex (GPU) | no | **not bounded**: gated by `CONCORDE_GPU_UNBOUNDED=1` (`Lexer::prepare`); its own GPU tests skip, the harnesses lex on the CPU |
| concorde-expand (GPU) | no | **not bounded**: gated by `CONCORDE_GPU_UNBOUNDED=1` |
| concorde-check (GPU) | no | **not bounded**: gated by `CONCORDE_GPU_UNBOUNDED=1` |

Every default-path command buffer now has a finite worst case that does not depend on how long a thread's loops could
run (it was seconds to astronomically long before), with measured margins over the std graph; every runaway fails its
stage within one buffer and stops the buffers after it. What is not done: in the branchy class (the honest one for
`syn_parse` and probably for parts of the type stage and the body walk) the larger buffers are 100-250 ms, not well
under 100 ms; the next step is to cut caps and pools to about 4x the measured maxima (the tables above have them) and
to split the parser's deep batch at its body passes.

**In flight.** `flight::MAX_LIVE` = 16: a commit beyond waits for the oldest command buffer of the process to complete
(watched), whatever committed it (`commit_notify` keeps its own cap of 2 per context). The front's chain commits 13.

**The conservative (branchy) class, every default-path buffer** (the lead's criterion for raising the wait limit),
at the caps and pools in the tree: resolve defs 112 ms, entries about 25, rounds 100, header paths 121, header pass
(the chain's one buffer) 87, body count 50, body paths 135; collect 113-136; the parser's deep batch about 190. Not yet
well under 100 ms. What it takes, with the measured maxima in the tables above:

- resolve and ty: compute `Bound::ms` and `fuel::buffer_ms` with `safety::branchy_buffer_ms`, then cut the caps to
  about 4x their measured maxima (most are 15-340x now) and each buffer's pool to about 4x what it took (the larger
  pools are 4-6x but cost 4x more in this class); `res_body_paths` (31,896 steps on std, 33,673 on the 6,000-term
  chain) and the walks to the root (the 6,000-term chain) set floors near 2^16 steps, 33 ms in this class, so those
  buffers need a pool of about 2^24 or a split of the bodies into more parts (`bodies::PART_NODES`); ty's preparation
  pool (12.1M) needs chunks of 2 or a split of the preparation;
- syntax: split the deep batch at its body passes (each buffer re-arming the pool on the GPU, keeping a drained one
  drained) with a path budget of about 2^15 and a pool of about 2^23 per buffer (std: 22,059 path steps and 3.8M in
  the whole batch), and route batches over a token limit to the CPU twin; the 6,000-term chain (70,243 path steps,
  21.9M of pool for its quadratic record walks) then fails with the fuel error unless it goes to the CPU as well.
