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
**Every fueled loop on the default path is now held to the conservative (branchy) class**, whatever its kind: the host
checks of the resolver (`bound.rs`), the type stage (`fuel::buffer_ms`) and the parser (`deep::buffer_ms`) all compute
with `branchy_buffer_ms`. Only loop-free streaming kernels (scans, compactions, the token trees, the parser's counts
and relocation) and pointer walks without a switch (`syn_rec_pos`, `syn_deep_queue`) are charged in the load class.

## Fuel in time (`FUEL_MSL`, `crates/concorde-gpu/shaders/fuel.metal`)

A per-loop budget does not bound time: nested loops multiply their budgets, and a budget per thread says nothing about
a dispatch of a million threads. The model every crate converts to:

- one `GpuFuel` per thread, charged by **every step of every loop the thread runs** (`fuel_take`), in the kernel and in
  every helper it calls, so the steps of nested loops add up;
- a **cap** per thread (the latency side);
- **free** steps per thread, then runs prepaid from a **pool**, one device word per command buffer (the throughput
  side). With no free steps (`fuel_begin_chunk(pool, cap, 0, chunk)`) all threads of a buffer together take at most
  the pool, whatever their number. The runs double from 1 up to the chunk (`fuel_refill`, `safety::prepaid`): a thread
  that takes s steps prepays fewer than 2s, and exactly s for one or two (the type stage's preparation took 12.1M of its
  pool with chunks of 4, 9.6M with doubling runs). Same-address atomics are cheap on this GPU: one charge per thread
  costs within 1% of none (`examples/pool_cost.rs`);
- a thread that runs out **empties the pool**: every later charge fails at once. The threads after it **still run, with
  no fuel**: every loop ends at its first step, as a spent per-loop budget ends it, and every thread writes its outputs
  (2026-12-12, caps2; the resolver's and the type stage's kernels used to return at once, which left table entries
  nobody wrote, and a compaction or scatter after them indexed with uninitialized words: a GPU page fault and a
  corrupted header path table on the 6,000-term chain). Only the resolver's merge (it reads records of a pass that may
  have run out) and its one-thread lenient pass still return at once;
- running out **redoes or fails the stage**: on a valid input it means the input is deeper or denser than the tight
  caps and pools allow, and the stage is done again with wider ones or on its CPU twin (next section), with the same
  result; on a runaway (a kernel bug, a loop that never ends) the redo runs out too and the stage fails with an error
  that names the budget.

A step is one decrement and one test (`fuel_take` keeps the steps left in its current run): 4M threads x 256 steps of
a cached load take 3.23 ms plain and 5.63 ms counted (7.60 ms before the fast path).

## Never a fuel error for a valid program (2026-12-12, agent caps2)

The caps are tight (about 4x the most steps one thread of a kernel took on the std graph) and the pools are shares of
about 4x what std's threads took, scaled by the input's size. A valid input that needs more is split into more command
buffers or sent to the stage's CPU twin, with identical results; only a runaway gets the fuel error.

| stage | what runs out on valid input | what happens | test |
| --- | --- | --- | --- |
| parser, deep batch | the 6,000-term chain (70,243 path steps, 21.9M of pool), a batch over `deep::MAX_DEEP_TOKENS` (1.2M), bodies nested deeper than the batch's 3 body passes | the whole batch on the CPU twin (`frags::cpu_parse_frags`, `Parser::deep_end`): the same arena and errors; a grammar that never ends still fails on the twin (`NO_PROGRESS`) | `concorde-syntax/tests/deep_fallback.rs`, `frags.rs` |
| resolver, header resolution | a walk to the root deeper than the tight caps (classify, def parents, header paths), a denser input than the shares | the run again from the start with the wide caps (`consts::cap::WIDE_*`, `Params::wide`) and 4x shares, in as many command buffers as the chain needs (31 for the 6,000-term chain on the std graph) | `concorde-front/tests/deep_nesting.rs`; `tests/fuel_bound.rs` (a runaway fails both runs) |
| resolver, body paths and header pass | a body whose walk needs more than its cap, a pool too small | the CPU twin (`twin::resolve_bodies`, `twin::resolve_heads`, `BodyRes::redone`); the chain merges the twin's header records and runs collect again | `tests/fuel_bound.rs` (pools of one step: the twin's records equal the kernels'), `deep_nesting.rs` |
| type stage (collect) | the walk to the root of `ty_classify` (6,000 deep), a group's share | the run again with the wide caps (the old `FLAT` / `NESTED` / `WALK`) and 4x shares, packed into as many command buffers as needed (12 for the deep chain) | `deep_nesting.rs`; `tests/fuel_bound.rs` (caps and pools cut on purpose fail both runs) |

What a redo cannot fix is still the fuel error: an input that needs more than the wide caps (a walk past the per-loop
budget `fuel::UP` = 65,536, as deep as no legal program nests) or more than one command buffer's pool for a dispatch
that is not cut into parts (the type stage's groups, about 7x the std graph's size at their largest; the resolver cuts
its large dispatches into parts, `Params::part`). The CPU twins are the fallback for the parser and the body resolver
only; the header resolution's CPU version (`cpu::resolve_cpu`) is a measurement tool, not a twin of every table.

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
the process's own execution is at most the bounds of the buffers queued ahead of it: at most `flight::MAX_LIVE` (16),
each within 50 ms in the conservative class (2026-12-12, caps2), so under a second. A wait of tens of seconds is therefore other
work on the GPU (other processes, the user's jobs) or a buffer beyond its bound, and the watchdog's report now says
which. The guard caps buffers committed with `commit_notify` at `MAX_IN_FLIGHT` (2) per context, and every command
buffer of the process at `flight::MAX_LIVE` (16).

## Out-of-line calls (2026-12-12, agent resfix)

**An out-of-line function (`__attribute__((noinline))`) must not write through a `thread` pointer or reference into
its caller's memory.** On this machine (M5 Pro, macOS 26.4, the Metal compiler of the OS) a kernel that makes such
calls gets values wrong now and then: a word it loaded from device memory as all ones (`PUBLIC`) reads 0, or one of
its 16-bit halves does. Which thread and whether at all depends on timing: the same dispatch on the same input goes
wrong in some runs and not in others, more often when more threads compete for memory. It is not undefined behaviour
of ours: a twenty-line kernel with no other content shows it (`crates/concorde-gpu/tests/call_conv.rs`), and all its
other forms equal their CPU twin on every thread.

The same lookup (a chain of containers walked depth first with a stack of 8, a binary search in each, every step
charged to a `GpuFuel` whose refill is a function of its own), 64k threads a dispatch, three lookups a thread:

| form | dispatches with a wrong thread |
| --- | --- |
| every function inline | 0 of 1,264 |
| refill and lookup out of line, fuel by value, tables by `thread const` reference (the resolver's convention) | 0 of about 12,000, in all the variants tried: the key in a struct the caller rewrites before each call, the lookups two calls deep, 32 more values live across the calls, a 144-byte return value, no device atomic in the refill |
| refill out of line taking the fuel by `thread` reference | 108 of 600, 22 of 300 |
| refill out of line by reference, no device atomic in it | 35 of 600 |
| lookup out of line taking the fuel by reference, refill inline | 6 of 300, 10 of 600, 4 of 300 |
| both out of line by reference | 46 of 300 |

In the resolver the out-of-line helpers (`look_in`, `lex_lookup`, `resolve_segs`, ..., and the refill `rtake_slow`)
took the thread's fuel as `thread RFuel&`. On the std graph `res_paths` returned a `Look` whose `vis` was 0 or half of
it instead of `PUBLIC` (instrumented: the entry table held `PUBLIC`), and a `read::private::Sealed` path came out
PRIVATE: in 0 to 8 of 59 resolutions per process with runs doubling up to 16 (9 of 10 runs of `tests/determinism.rs`
failed), none of 2,990 with whole runs (which only changed the code around the calls; caps2 kept whole runs for that
reason). Inlining any one helper did not help; inlining all of
them but the refill did (0 of 2,990), so did inlining the refill alone (1 of 2,990: the hazard was still there,
rarer). The body resolver had it too: a record flagged PRIVATE in 1 of 20 body passes with doubling runs.

Now every out-of-line helper takes its inputs by value or by `thread const` reference and returns its outputs, the
fuel included, in a small struct; an inline wrapper with the old signature copies the fuel in and out
(`concorde-resolve/shaders/common.metal`). What writes the caller's own state stays inline: the lookup cache of
`resolve_words` and the segment words of `node_words`. With doubling runs again: header resolution 0 of 2,990 runs
differ, the body pass 0 of 2,000 differ from the twin (and none ran out of fuel), the header pass 0 of 2,000.

One by-value form still went wrong, so keep returned structs small: `resolve_words` out of line, returning 96 bytes
(its path, a cache entry for the caller to store, the fuel) and reading the 384-byte cache through a `thread const`
reference, made the body pass run out of fuel in 8 of 2,000 runs (whole runs; 4 of 2,000 more with
`maxCallStackDepth` 32) and 11 of 3,250 (doubling): the pool of `res_body_paths` came back emptied although no body
takes half its cap, and the CPU twin redid those passes with the same records. Inline, none of 4,000.

`call_conv.rs` checks every crate's shader sources: no out-of-line function has a `thread` or `threadgroup` pointer or
reference parameter that is not `const` (the resolver's old helpers fail it). Its GPU test runs the allowed forms
(exact on every thread), and `--ignored` probes the forbidden ones (and fails if they stop going wrong: then the
platform changed). Elsewhere: the GPU lexer and expander (gated) have out-of-line functions taking only `thread const`
references and returning up to 20 bytes; the type stage, parser, checker, flat lowering and codegen have none.
`maxCallStackDepth` (8, 16, 32 instead of the default 1) changed nothing.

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

A deep batch (`Parser::deep_attempt`: the early body batch and every body round of 64k tokens or more) is three or more
command buffers, each checked before its commit (`deep::buffer_ms`, `deep::trees_ms`; 2026-12-12, caps2):

| command buffer | kernels | worst case (by construction) | std's early batch (942,686 tokens, 1.94M records of room) |
| --- | --- | --- | --- |
| token trees | `syn_classify`, `syn_tree_*`, `syn_files_*`, 2 scans | load class, 150 loads a token at most (`syn_tree_match`'s search for an open delimiter's close: 31 at the leaf level, then 31 up and 32 down per level of the min tree): **36.7 ms**; a batch over 1.2M tokens goes to the CPU twin | part of 20.8 ms of GPU for the batch |
| units pass | `syn_frag_seeds`, 12 levels of `syn_parse_plan` + `syn_parse` | path budget `DEEP_PATH` = 2^15 (16.4 ms), pool `DEEP_UNITS_POOL` = 30M (32.7 ms), planning: **49.1 ms** | path 15,086 (2.2x), pool 9.0M (3.5x) |
| body passes, final count, relocation (as few buffers as fit: one on std) | `syn_fuel_arm`, 3 x (counts, `syn_deep_queue`, 16 levels), final counts and probe, `syn_rec_pos`, `syn_relocate` | path 2^15 (16.4 ms) and pool `DEEP_POOL` = 2^23 (8.7 ms) in the conservative class; walks 4 x 4,096 + 2^13 links (5.7 ms), counts 4 words a token and 2 a record per pass, relocation 9 a record (12.5 ms) in the load class: **43.3 ms** | path 6,973 (4.7x), pool 0.82M (10x) |

The later two arm their fuel on the GPU (`syn_fuel_arm`: a fresh path budget and pool, a drained pool stays drained,
and what the buffer before took kept for `CONCORDE_SYN_FUEL=1`). No free steps any more: 256 per unit and 2 per walk
were 17.6M + 9M steps the pool did not bound (18 ms in the load class, 73 in the conservative one). The std graph's
second batch (530,879 tokens): units pass path 3,365 and 4.65M of pool, body passes 493 and 0.33M. Measured GPU time of
the early batch: 20.8 ms in three buffers (16.4 ms in one before).

What does not fit goes to the CPU twin (`Parser::deep_end`, the same arena and errors): a batch over
`MAX_DEEP_TOKENS`, one whose command buffer would be over the target, one that runs out of fuel (the 6,000-term chain:
its record walks drain the units pass's pool; 85 ms on the CPU), one nested deeper than its three body passes (the
passes after them were whole-pass command buffers sized for a header parse, `run_pass`).

`run_pass` (the header parse, `parse_seeded`, `parse_all_bodies_from`) is off the default path now: the test harnesses
and examples use it on known inputs (all of rust-src in one buffer: `tests/body_split.rs`). Its budgets are unchanged
(path 2^18, pool 2^26: 131 + 70 ms in the conservative class, plus per-element terms that grow with the input); the
fuel tests (`tests/fuel_bound.rs`, a grammar that never ends, levels past the path budget) run on it and still fail with
the fuel error.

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

Every one of the 21 looping kernels starts one `TyFuel` per thread (a `GpuFuel` with the kernel's cap in this run, no
free steps, runs doubling up to 4) that it passes to its helpers (`thread TyFuel* fu`), and `FUEL_STEP` leaves its loop
when the site's budget is spent or the thread's fuel is gone (2026-12-12, caps2):

- **Caps** (`fuel::KERNELS`): tight, about 4x the most steps one thread took on the std graph (`CONCORDE_TY_FUEL_STATS=1`):
  `ty_insert` 64 (3), `ls_insert` 512 (69), `ls_assign` 256 (34), `ty_attrs` 64 (10), `ty_gen_info` 1,024 (136),
  `ty_classify` 256 (29), `ty_wscatter` 64 (6), `ty_leaf_info` 256 (32), kids 2,048 (406), `ty_inst_size` 1,024 (132),
  `ty_inst_copy` 256 (36), `ty_ident_req` 1,024 (132), `ty_step_a` 512 (65), `ty_pred_flag` 128 (18), predicates
  4,096 (943), `ix_flag` 128 (13), `ix_rec` 1,024 (178), `ix_spec` 4,096 (723), `ty_binder` 512 (111; 2026-12-13,
  agent hrfn: the binder signatures of fn pointer and trait object types, `binder.metal`, its CPU twin `binder.rs`,
  GPU == twin on the std graph in `tests/binder.rs`). The host writes the run's caps into each command buffer's region
  (`W_CAPS`); `TY_CAP_*` are the wide caps (`FLAT` 4,096, `NESTED` 16,384, `WALK` 65,536).
- **Pools**: each group of dispatches (`fuel::GROUPS`: preparation, W nodes and kids, instance rounds, binder
  signatures, generics, four lowering rounds, predicate sources, predicates, impls, impl index) adds its share, 4x what
  it took on the std graph scaled by the arena (`CONCORDE_TY_SPLIT=1` measures them: 7.2M, 2.4M, 1.0M, 0.011M, 0.8M,
  1.9M, 0.23M, 0.43M, 0.06M, 0.46M; later instance and lowering rounds a quarter of the first's). The host writes the
  pool (`W_POOLV`) and `ty_fuel_init` fills it, or leaves it empty after a buffer that ran out.
- **Command buffers**: `Submit::fit` starts a new one when the next group would take the current one over the target
  in `branchy_buffer_ms`. On the std graph two (six before): the preparation, the W nodes and the instance rounds
  (**49.5 ms**, 10.7M of 43.6M taken, 4.1x), then the binder signatures, the generics, 16 lowering rounds, the
  predicates and the impl index (**44.7 ms** since the binder signatures, 43.3 ms before; 4.1M of 22.6M, 5.5x); 3.5
  and 6.2 ms of GPU.
- **Redo**: a run that runs out (`fuel::FUEL_ERR`) runs again with the wide caps and 4x shares; the predicates and the
  impl index are cut into two groups each so that a group's wide caps fit one buffer (`ty_pred_flag` and `ix_flag` walk
  to the root: 32.8 ms each). The 6,000-term chain: 12 command buffers, every worst case within 50 ms.

`tests/fuel.rs` checks without a GPU that every loop is fueled, every looping kernel has its cap and runs on with an
empty pool, and every group fits a command buffer at std's size and 8x it, tight and wide; `tests/fuel_bound.rs` runs
out with a pool of 64 steps and with caps of one step (in both runs: the knobs are compile-time), on a tiny crate and on
the std graph (`--ignored`): the stage fails fast.

### concorde-resolve (resolve, header pass, body paths, queries: default)

Every looping kernel gives each thread one `GpuFuel` (its cap `RCAP`, no free steps, runs doubling up to 16, the
command buffer's pool) that travels with the `ovf` word the helpers already took (`RFuel`); every step of every loop,
binary searches included, takes one on top of the loop's own `FUEL_*` budget (2026-12-12, caps2). The out-of-line
helpers take it by value and return it (see "Out-of-line calls": through `thread` references it made results wrong
now and then; for a few hours the resolver prepaid whole runs of 16 instead, which hid that in `res_paths`).

- **Caps** (`consts::cap`): about 4x the most steps one thread took on the std graph (`twin::steps`,
  `concorde-front/examples/resolve_fuel.rs`, CPU only): classify 128 (23), def scatter 256 (33), def parents 256 (49),
  def modules 256 (24), crate roots 256 (17), visibilities 1,024 (14), entries 256 (12), import counts 1,024 (18),
  import records 512 (84), synthetic entries 512 (127), an import round 4,096 (1,042), header paths 2,048 (394), body
  count 16,384 (4,466), body paths 65,536 (31,896: the longest body's walk; 2.1x), header pass count 2,048 (363),
  header pass paths 32,768 (8,823), merge 128 (18). Wide caps (`WIDE_*`, `Params::wide`) for the kernels with `Params`:
  the walks to the root 2^16 + a little, the others up to their loops' budgets.
- **The crate roots' `extern crate` table** (`dyn_ext`, 2026-12-13, agent "pmshare2"): a row per extern prelude entry,
  at least 32 (it held 32 and cut the rest silently); `ext_find`'s scan of it takes a step of fuel per 32 rows past the
  first 32, so inputs of up to 32 rows take the steps they took. Past its rows, `OVERFLOW` bit 32 and the run again.
- **Pools**: each looping dispatch adds a share to its command buffer's pool, 4x what its threads took on the std graph
  (prepaid) scaled by the arena (`consts::pool`); the body passes by their body nodes. The import rounds take 1.5x the
  bound of every import pending in every round.
- **The chain** (`gpu::Gpu`): dispatches go into the current command buffer while `branchy_buffer_ms` of its caps and
  shares stays within the target; a dispatch whose share does not fit beside its own cap is cut into parts
  (`Params::part`, `part_range`: the header paths in two parts on std, the body paths in two). Command buffer k charges
  status word `POOL0 + k % 32`, armed by its first dispatch (`res_arm`) from the buffer before it with the value the
  host wrote before the commit (in a buffer the GPU only reads: the host never writes the status words while the chain
  runs); a drained pool stays drained down the chain.

| command buffer (std graph, 2.5M nodes) | worst case | pool taken |
| --- | --- | --- |
| select, classify, defs, containers, visibility, entries, import records, globs, import rounds 1-4 | 47.7 ms | 8.8M of 35.9M (4.1x) |
| import rounds 5-8 | 13.1 ms | 0 of 4.7M (std's imports are all resolved after 4 rounds) |
| header paths, part 1 and 2 | 40.8 ms each | 8.3M and 10.8M of 38.2M (4.6x, 3.5x) |
| header pass (count, paths, merge; the paths armed from the count's pool) | 31.5 ms | 3.7M of 13.5M (3.6x) |
| body count | 16.8 ms | 2.1M of 8.3M (4.0x) |
| body paths, 2 parts of the dispatch order | 48.0 ms each | 7.8M and 6.8M of 14.6M (1.9x, 2.2x) |
| queries (942 on std hello; 2,048 steps a query, at most what fits beside the cap) | 10.2 ms (43 ms for 2^16) | 0.22M of 1.9M |
| lenient pass (one thread, resumable) | 32.8 ms (cap 2^16) | - |

On the 6,000-term chain the tight run runs out in classify; the wide run takes 31 command buffers (each within 50 ms),
the header pass and the body passes go to the twin where they run out, and the tables equal the tight run's on inputs
both finish (`concorde-front/tests/chain.rs`, `body_twin.rs`, `head_pass.rs` are unchanged and pass). Results unchanged:
the front digest is identical.

## The arena the kernels index (2026-12-12, agent "front3")

Resolve, the header pass, the body resolver and collect walk the spliced arena by its `parent` and `size` columns.
A unit that fails to parse leaves nodes of size 0 and -1 (`tests/ui/binding/pat-ranges.rs` made the splice write 4.29M
rows into columns of 2.95M, after a 5 s GPU wait in an earlier sweep), so now every parse error stops the front before
the splice, and the splice checks per file that every node nests in its parent (`concorde-front/src/splice.rs`,
`nested`) before anything is uploaded.

## Tests

- `crates/concorde-syntax/tests/fuel_bound.rs`: a program that never ends (32,768 units out of fuel: 11 ms wall; 64
  units at the cap: 26-37 ms) and one that scans level after level past the path budget (10 levels of 65,536
  identifiers: 23 ms wall); the parse fails with the fuel error. `tests/deep_fallback.rs`: a 6,000-term chain in a
  body and a batch over the token limit go to the CPU twin and equal it (also through `begin_frags`).
- `crates/concorde-gpu/src/flight.rs` (unit test): a command buffer queued behind one that waits for the CPU is
  reported as queued with its kernel's name, then as completed with its queue and GPU times.
- `crates/concorde-codegen`: `e2e`, `cpu_twin` unchanged under the bound check.
- `crates/concorde-ty/tests/fuel_bound.rs`: a tiny crate with a pool of 64 steps and with caps of one step, and the std
  graph with caps of one step (`--ignored`): the stage fails with the fuel error (both runs), the buffers after the
  first start with an empty pool. `tests/fuel.rs` checks without a GPU that every loop is fueled, every looping kernel
  has its cap and runs on with an empty pool, and every group fits a command buffer, tight and wide.
- `crates/concorde-resolve/tests/fuel_bound.rs`: pools of one step fail the header resolution (both runs), and with the
  redo on the body resolver and the header pass give the twin's records (equal to the kernels'); parent loops fail
  fast in both runs. `tests/heads.rs` (tiny, first run at `CONCORDE_GPU_MAX_MS=100`).
- `crates/concorde-front/tests/deep_nesting.rs`: the 6,000-term chain resolves and collects (the wide runs, the CPU twin
  of the parser), and `Deep` resolves.
- `crates/concorde-gpu/tests/call_conv.rs`: no out-of-line function of any crate's shaders writes its caller's memory
  through a `thread` reference (no GPU), the allowed call forms equal their twin on every thread (GPU, about 1 s), and
  `--ignored` probes the forbidden ones ("Out-of-line calls"). `crates/concorde-resolve/tests/determinism.rs`: 60 header
  resolutions of the std graph in one process give the same tables (1.4 s).
- `crates/concorde-gpu/examples/branch_cost.rs`, `pool_cost.rs`, `step_cost.rs`: the cost model's measurements.

## Other kernels (agents gpulower, gpucheck, complete), in the conservative class

- **concorde-lower, flat lowering** (`shaders/flat*.metal`, `fl_run`; opt-in, `CONCORDE_FLAT=gpu` or `gpucheck`; not on
  the default path): its own fuel (`FUEL_MSL`: cap `2 * MAX_FN_WORDS` = 16,384 per thread, 256 free, pool `4 * words +
  4096`), batches cut so that `flat::gpu::worst_ms` (the larger of the cap at 6 x 233 ns, 22.9 ms, and the throughput)
  stays under 25 ms. In the conservative class (latency and throughput added, the throughput 4x slower) a batch at
  that limit is 22.9 + 4 x 25 = **123 ms**: its batches would have to be cut at `branchy_buffer_ms` (with its free steps
  counted) to be held to the same line as the default path.
- **concorde-check, resident drain** (`check_resident.metal`, `chk_drain_lanes`; opt-in): at most 4,096 lanes per
  buffer, a lane's fuel 2^14 at its own 1.5 us a step (24.6 ms), 1,024 free steps a lane plus a pool of 2^20 derated 8x
  (10.9 ms): **35.5 ms** added up (24.6 ms as the larger of the two, its own convention). Within the target.
- **concorde-codegen** (opt-in): `Backend::compile` refuses a module whose buffer could take more than `TARGET_MS` in
  the load class; the copy loops run `op.b / 32` iterations, the stencils' steps are constants. In the conservative
  class its throughput side would be 4x: not checked.
- **gated** (`CONCORDE_GPU_UNBOUNDED=1`): the GPU lexer, expander and checker, as listed above.

### concorde-check gpu2 (the GPU-first checker's proofs: off the build path)

`examples/gpu2_bench.rs --gpu` and `tests/gpu2.rs` only (docs/GPU-FIRST.md). Every loop step of every thread is charged
to one `GpuFuel` with no free steps, from a pool per command buffer, and each buffer's worst case is checked in the
conservative class before its commit (at most 45 ms, else the twin runs instead):

| kernel | loops and bounds | worst case |
| --- | --- | --- |
| `g2i_base`, `g2i_resolve`, `g2i_insert`, `g2i_emit` (bulk interning) | hash, probe and compare loops, cap `intern_metal::CAP` = 128 steps a thread (std: at most 11 probe and compare steps plus 10 words), probes at most 64, words at most 64; pool twice an over-estimate from the input (std: 9.3M of 23.8M taken) | checked: caps of every dispatch in a row (2 + 2 x levels) at 500 ns, the pool derated 4x, two scans in the load class; std hello 28.7 ms |
| `g2i_fill`, `g2i_canon`, `g2i_mark`, `g2i_ids` | none | in the above |
| `g2i_plan` (one thread) | the levels, at most 64 | in the above |
| `g2p_probe` (method probing) | chain (10), binary searches, candidates (64 each), matcher (512 a test, stack 48), all charged; cap `probe_metal::CAP` = 2,048 (std: at most 321), pool 256 a call (std: 3.3M of 11.0M) | checked per buffer of calls; std hello one buffer, 12.5 ms |

### concorde-mk (megakernel probes and the hybrid runtime prototype: off the build path)

Every loop is fueled by the host, a polling step charged 1 us (`budget::POLL_STEP_NS`, twice the branchy class; the
probes measured 36-175 ns), and the worst case checked before each commit (`budget::check`, docs/MEGAKERNEL.md):

| kernel | loops and bounds | worst case |
| --- | --- | --- |
| `mk_ping_V`, `mk_count_V` (one thread) | a lease's polls or steps, at most 25,000 (`LEASE_MAX_MS`) | 25 ms |
| keep-awake lease (`base::Awake`, `mk_count_0`) | 10,000 steps, two leases in flight | 10 ms each |
| `mk_tiny`, `mk_vm_one` | none | about 0 |
| `mk_resident_N` (thread 0 of each group) | `spin` steps of two loads; the groups in waves of one per core | checked: waves x 2 x spin x 1 us |
| `mk_vm`, `mk_hy` (thread 0 of each core polls; groups of at most 256) | one step per claim, poll and instruction, `fuel` per core | checked: cores x fuel x 1 us (as if the cores ran one after another) |
| `mk_burn` (`mk_clock`) | at most 400 FMA pairs per thread, 1M threads, 4 dispatches | 2.1 ms measured at full clocks |

Event-gated chains (`chain.rs`, `mtl4.rs`) commit buffers that wait for events the CPU signals; dropping a chain
signals past every step, and at most 8 command buffers of one are in flight. Waits on raw and Metal 4 command buffers
are watched (`concorde_gpu::WaitWatch`, public since 2026-12-13 for these probes).

### concorde-hw (the chip's units measured, docs/TRANSISTORS.md: off the build path)

Every loop has a count the host sets and a cap in the shader (`HW_MAX_ROUNDS`, 16,384); the tensor-op matmuls have no
loop of their own; each command buffer's worst case is its arithmetic at 0.5 TFLOP/s (`gpumx::WORST_FLOPS_PER_MS`,
10-60x below the measured rates), checked against the 50 ms target before the commit, and the tripwire is checked
before and after every command buffer:

| kernel | loops and bounds | worst case |
| --- | --- | --- |
| `hw_alu_f32`, `hw_alu_f16` | `rounds` (at most 16,384) steps of 8 fma (16 on `half2`) | checked; the probe's 81,920 x 2,048: 5.4 ms (measured 0.9-1.6) |
| `hw_sg_f16` | `rounds` (at most 16,384) steps of four 8x8x8 products | checked; the probe's 2,560 groups x 256: 21 ms (measured 1.3) |
| `hw_tmm_f16`, `hw_tmm_i8` (Metal 4 tensor ops) | none in the kernel (matmul2d loops over K) | checked; at most 2048^3 in the probes: 34 ms (measured 0.7-1.2) |
| `hw_bool_i32`, `hw_bool_f32` | none | about 0 |
| closures (`closure_i8`), repeats (`repeat_i8`) | as many dependent dispatches per buffer as fit 50 ms in the model | at most 50 ms |

## Status (2026-12-12, agent "caps2")

**Every default-path command buffer, its worst case by construction in the conservative class, and what the std graph
measured** (std hello, `CONCORDE_SYN_FUEL=1 CONCORDE_RESOLVE_FUEL_STATS=1 CONCORDE_TY_BUFFERS=1`):

| stage | command buffer | worst case | std: measured (margin) |
| --- | --- | --- | --- |
| boot | clock pump (`boot_pump_fma`), wake blit | 0.1 ms | - |
| parser, per deep batch | token trees | 36.7 ms (load class, 942,686 tokens) | 20.8 ms of GPU for the early batch's three buffers |
| | units pass | 49.1 ms | path 15,086 of 32,768 (2.2x), pool 7.5M of 31.5M (4.2x; runs up to 64) |
| | body passes, final count, relocation | 43.3 ms | path 6,973 (4.7x), pool 0.80M of 8.4M (10x) |
| resolver | select, defs, containers, visibility, entries, imports, import rounds 1-4 | 47.7 ms | 8.8M of 35.9M (4.1x); per-thread maxima 4-15x under the caps |
| | import rounds 5-8 | 13.1 ms | 0 of 4.7M |
| | header paths x 2 | 40.8 ms each | 8.3M, 10.8M of 38.2M (4.6x, 3.5x); 394 of 2,048 per thread (5.2x) |
| | header pass | 31.5 ms | 3.7M of 13.5M (3.6x); 8,823 of 32,768 (3.7x) |
| | body count | 16.8 ms | 2.1M of 8.3M (4.0x); 4,466 of 16,384 (3.7x) |
| | body paths x 2 | 48.0 ms each | 7.8M, 6.8M of 14.6M (1.9x, 2.2x); 31,896 of 65,536 (2.1x). Since 2026-12-12 (speed2) the default path gives the GPU only the bodies outside the largest half of the body nodes (the CPU twin takes those): one part, 7.2 ms of GPU time; the bounds are computed for whatever bodies the pass gets |
| | queries | 10.2 ms (43.1 ms at most) | 0.22M of 1.9M |
| type stage | preparation, W nodes, instances | 49.5 ms | 10.7M of 43.6M (4.1x); per-thread maxima 4-21x under |
| | binder signatures, generics, lowering rounds, predicates, impl index | 44.7 ms | 4.1M of 22.6M (5.5x) |
| after a fuel redo | every wide-run buffer of the resolver and the type stage | within 50 ms (checked before each commit) | 6,000-term chain: 31 + 12 buffers |

**Every default-path command buffer is now within 50 ms of GPU time by construction in the conservative model** (the
largest: the type stage's first buffer 49.5 ms, the parser's units pass 49.1 ms, the resolver's body paths 48.0 ms),
on any input: a larger or denser input gets more command buffers, the CPU twin, or (beyond the wide caps, or a
type-stage group of more than about 7x the std graph's share) the fuel error, never a longer buffer. Off the default
path: the parser's `run_pass` (test harnesses, 200+ ms), the flat lowering (123 ms at its batch limit), codegen (load
class only), and the gated lexer, expander and checker.

**In flight.** `flight::MAX_LIVE` = 16: a commit beyond waits for the oldest command buffer of the process to complete
(watched), whatever committed it (`commit_notify` keeps its own cap of 2 per context).
