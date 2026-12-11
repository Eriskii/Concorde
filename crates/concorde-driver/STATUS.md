# Driver: status of the body pipeline and lowering's top level

Working notes for whoever continues the "allstd" area: the front's body step (`concorde-front/src/bodies.rs`,
`early.rs`), the body side of `concorde-expand`, `concorde-syntax`, prep (`concorde-check/src/prep/bodies.rs`,
`flatten.rs`) and lowering's top level (`concorde-lower/src/{worklist,shards,merge,canon}.rs`). Numbers are std hello
world (`concorde scoreboard`), release build, on a machine shared with three other agents: GPU numbers in particular
swing by 2x when another process holds or shares the GPU (it shows as front `ctx`, the wait for the context).

## Checking that a change keeps the output

- `CONCORDE_BODY_HASH=1`: hashes of the expander's tokens, source, symbols, arena, body roots, hygiene contexts and
  expansions (printed by prep). Must be identical across runs and across the modes below.
- Modes that must give the same hashes and the same executable: `CONCORDE_EARLY_PARSE=0` (no early body batch),
  `CONCORDE_BODY_PARSE=cpu` (CPU twin of the GPU body parser), `CONCORDE_STAGE_SERIAL=1` (serial staging),
  `CONCORDE_EARLY_FLATTEN=0` (flatten in prep, not beside the front; `=check` flattens again and compares), and any
  `CONCORDE_THREADS`.
- Executable bytes: `concorde scoreboard hello.rs -o <same path>` twice, `shasum` (the code signature names the file).
- M1 30/30 (`tests/run_m1.py`), the oracle (AGENT-RULES.md) when front output changes.

## Seventh round (2026-12-11, "speed")

Machine: load 2-6 from other agents, the GPU's "Device Utilization" at 100% throughout (`ioreg`; the user's GPU jobs),
so GPU stages wait behind other work. Main is 7b5e809.

**The sixth round's four changes, verified and committed** (byte-identical: `CONCORDE_BODY_HASH=1` hashes and the
executable equal main's for `CONCORDE_ENV_TABLE` unset / `first` / `0` (`0` has its own hashes, the same as main's
`0`), `CONCORDE_DEFER_BODY_PATHS=0`, `CONCORDE_TRIM=0` + `CONCORDE_SMALL_TRIM=0`, and 1, 3, 4, 7, 16 threads; M1 30/30,
M2 18/18, M3 9/9; the oracle 10,664 / 99.18% / 428; concorde-cpu's tests pass):

| commit | change | A/B (11 interleaved runs, load 4.6-5.7, medians) |
| --- | --- | --- |
| `3dcc605` | param env table started in the deferred body-path window (`prepare_world_early`) | total 261.8 -> 258.4 ms, bodies 14.5 -> 13.1 |
| `1d6a8fa` | session fill beside the signature consts' preparation | 258.4 -> 258.0 (noise) |
| `b522284` | lowering's stub accounting beside codegen | 258.0 -> 255.4 |
| `819532d` | trimmed large-block reservations, small chunks given back at thread exit | total 255.4 -> 254.2, external wall 284.9 -> 277.3 |

In a trace the env table now runs 143.9-155.8 ms, inside the body-path window (137.7-156.3): the check's workers take
the table at their first chunk. The exit (`exitprobe.py`, 11 runs, load 4.7): the kernel's teardown 20.6 ms without the
trim, 17.3 with both, 17.6 with the large-block trim alone, 19.7 with both off; external-minus-total 25.0 -> 21.9 ms.

**SPEED item 6, design A: the check's serial tail pipelined** (`6753af6`; SPEED.md "A, as built"). Byte-identical
(the same modes and thread counts as above, plus a new `signature consts` hash under `CONCORDE_BODY_HASH=1`); M1 30/30,
M2 18/18, M3 9/9, the oracle 10,664 / 99.18% / 428. The tail from the last check chunk to lowering's round 0: 13.8 ->
3.9 ms in a trace. A/B (15 runs, load 2.5-2.9): total 263.2 -> 252.0 ms, after the front 131.4 -> 121.6.

**The front's body step** (`6b1e21b`; SPEED.md "The front's body step"): its serial parts cut (Fx maps for the
expander's per-node maps, piece ranges and round roots found on the pool, macro calls resolved on the pool, no empty
error map). Byte-identical (hashes and executable, also with `CONCORDE_EARLY_PARSE=0`, `CONCORDE_STAGE_SERIAL=1`,
`CONCORDE_BODY_PARSE=cpu`, 1 and 3 threads); M1-M3 30/18/9; the oracle at baseline; concorde-expand's tests pass but
`oracle_expansions` (it needs a `concorde-oracle` binary this machine does not have; the same without the change).
A/B (15 runs, load 3-4): front bodies 50.3 -> 41.7 ms, total 245.4 -> 237.4.

**Exit** (`cf735ae`; SPEED.md "Dead lowering state freed before the exit"): the shards' interners, const-eval scratch
and modules freed on a background thread after the merge. Teardown 20.8 -> 15.0 ms (13 runs, load 6); codegen +0.7 ms
at load 6-8. Byte-identical; M1-M3 30/18/9.

**Stopped by a GPU tripwire** set at 06:58 by another agent's process (pid 27464, `wt/prog/target/release/concorde`);
nothing of this round ran on the GPU after that (the last run of mine ended at 06:57). Written, CPU-checked, not
committed (needs GPU runs to verify and measure): **PageBuf recycling**, `scratchpad/sp7/pagebuf-recycle.patch`, left
applied in the worktree. A dropped `PageBuf` of 1 MiB or more is zeroed in place on a thread of its own with
`madvise(MADV_ZERO)` (measured outside the compiler: 96 MB of resident pages zeroed in 1.2 ms, the pages stay
resident, untouched ones stay untouched; first touch of the same 96 MB took 48 ms on this machine) and put into the
prefault cache, so the CPU parser's next call finds resident zeroed buffers instead of faulting fresh ones;
`concorde_cpu::trim_cache` unmaps the cache after the front; `CONCORDE_PAGEBUF_RECYCLE=0` turns it off; two unit tests
(concorde-cpu's tests pass). Its first version (cap 1 GiB, the cache unmapped only at codegen) was run: byte-identical
(hashes and executable, also with the recycling off and 3 threads); the body step's page faults 20.5k -> 13.9k
(the macro rounds' parses 2632 / 1658 / 1662 -> 389 / 763 / 590 faults, their system time 30 -> 12 ms for the first),
front bodies -1.8 and -3.5 ms in two A/Bs (17 runs, load 7), but lowering +5.5 and +7.5 ms: the machine had about
470 MB of free pages (21 GB wired by the user's GPU jobs, swap 13.4 of 14.3 GB used), and the recycled regions held
resident through the check and lowering made their page faults slower. The patch's version caps the recycled
mappings at 384 MB and unmaps them right after the front (no big parse follows); not run. To do: verify (hashes,
executable, M1-M3) and A/B it with `CONCORDE_PAGEBUF_RECYCLE=0` as the other arm, watching lowering.

## Sixth round (2026-12-10 late night, "speed"): the exit measured; four changes written (verified and committed in the seventh)

Stopped early by a GPU tripwire set at 23:26 by another agent's process (not cleared by 00:40); nothing of this round
ran on the GPU after that. Done before it (committed):

- Exit measurement aids (`6567694`): `CONCORDE_EXIT_STAMP=1` (the uptime clock at `main`, at the end of the stages
  and before `exit`; `scratchpad/sp6/exitprobe.py` reads the same clock around `posix_spawn` / `wait4`),
  `CONCORDE_EXIT_PROBE=<tags>` (unmaps every private region of the listed VM tags before an `_exit`),
  `concorde-gpu/examples/bench_exit.rs` (teardown per kind of memory), block addresses in the memory trace and
  `memory.py`'s list of the large heap blocks live at the end.
- The findings (SPEED.md "Exit"): the external-minus-total gap is 26-34 ms at load 15-19 (not 45-50), of it 21-26 ms
  the kernel's teardown; the heap is 14 of 21 ms of that (large blocks 514 MB 8 ms, small chunks 389 MB 4.6, the
  adopted loader columns 186 MB 2.5), Metal's 970 MB and the rest 7 ms; the large-block layer's 64 MB reservations
  make its pages cost about twice what tightly mapped pages cost; unmapping on a helper thread does not hold up
  threads that fault meanwhile.
- SPEED item 6 designed with estimates (SPEED.md "Check and lower overlapped: design"): the overlap can remove the
  11.6 ms serial tail between the last check worker and lowering's round 0; a pipelined tail without a new interner
  gets -7 to -8 ms of it.

Written after the tripwire, built, clippy clean, concorde-cpu's unit tests pass, but not run end to end (no M1-M3,
no hashes, no timing): `scratchpad/sp6/pending-all.patch`, uncommitted in the worktree.

1. **The param-env table in the deferred body-path window** (the lead's request): `prep::prepare_world_early` puts
   the solver world, the interner and the driver's pick (linked crates, defs with a body) into an `Early` cell the
   moment the tables' thread has them; the driver's env thread waits on it and starts while the driver thread still
   makes the body paths on the GPU (about 11 ms earlier than now, by fixed's trace). The results must be the same
   (same inputs to `build_beside`); to verify with `CONCORDE_BODY_HASH=1` and the executable's bytes against main,
   for `CONCORDE_ENV_TABLE` unset / `first` / `0`, `CONCORDE_DEFER_BODY_PATHS=0` and several thread counts.
2. **Trimmed reservations**: `concorde_cpu::big::trim()` (the untouched end of every large block's reservation beyond
   1.25x its high-water mark, and the cached free blocks, unmapped; run on a helper thread while codegen runs;
   `CONCORDE_TRIM=0` turns it off), and a thread that ends unmaps the untouched rest of its small-block chunk
   (`CONCORDE_SMALL_TRIM=0`). Expected: teardown -2.5 to -4 ms (measured on the same layout outside the compiler).
3. **The scoreboard's account of lowering's stubs beside codegen** (`Score::of_lowering`, `take_lowering`): about
   2.5 ms on the driver thread between lowering and codegen in a trace.
4. **The session filled beside the signature consts' preparation** (about 1 ms).

Next, in order: verify and measure these four; the "live at the end" memory trace (`memory.py`) to find dead heap
for a helper thread to unmap during lowering; design A of item 6 (the pipelined tail); the front's body step
(`CONCORDE_FRONT_ROUNDS=1` for its parts: in an old trace, macro expansion 22.5 of 55.7 ms, plan + stage 9.2, parse
16.3, link 3.0).

## Fifth round (2026-12-10 night, "speed"): the pending patches, interner-id independence, lowering rounds

Taken over from the fourth round (cut short by a GPU tripwire). The machine was at load 55-120 throughout (the user's
jobs, a soak test, swap full at times), so wall numbers are noisy; the lowering choices were made on per-span CPU time
(SPEED.md "Lowering rounds, fifth round"). Committed, each byte-identical run to run and for any thread count:

- The check started beside the param env table (`4f5cc11`): `type check` hashes equal main's for
  `CONCORDE_ENV_TABLE` unset / `=first` and 1-16 threads; the oracle 10,653 / 99.13% / 515.
- Lowering refinements (`11c30a3`, the fourth round's patch A).
- `TypeId` as a 128-bit structural hash (`0a100a8`): the executable no longer depends on interner id order
  (`CONCORDE_ENV_TABLE=0` gives the same bytes). Found with `CONCORDE_LOWER_FUNCS=<file>` (every function's name, op
  count and op hashes, then the images' hashes): diff two listings to find what differs.
- Interner list map keyed by hash (`938d8b5`, concorde-ty `tcx.rs`): copies of the interner allocate nothing per list.
- Lowering rounds as tasks taken by any free thread, the merge planned as shards finish, the merged module's pages
  faulted in during the rounds, the ADT table shared, functions named on demand (`Stats::what`, `Stats::name`), root
  blocks of 64 (`8b6e6b0`).
- The check's results moved in and the session filled on threads (`3b2f621`, `typed_run.rs` `move_bodies_in`,
  `Session::fill_on`).
- The merge takes a block's merged id from its run of kept functions (`64981c3`; no per-block table on the driver).

A/B against main at load 13-18 (9 interleaved runs, medians): total 489.5 -> 465.5 ms, bodies prep 47.2 -> 24.4, check
71.0 -> 83.9 (it starts earlier), lower 79.0 -> 73.5; three more A/Bs at higher load in SPEED.md.

M1 30/30, M2 18/18, M3 5/9 after each (lone failures with no stderr under load, `rustc` failing or a 4 ms SIGBUS
before `main`, passed on rerun). Lower at or below 30 ms was not reached: the shard CPU critical path is 42-45 ms at
this load (31-34 estimated quiet); the free round's imbalance and the 9 barriers are what is left (SPEED.md).

Dev aids added: `CONCORDE_LOWER_FUNCS=<file>`; spans `session fill`, `lower: shard setup: interner`, `lower: fault in
the merged module's pages`. `CONCORDE_LOWER_SHARDS` now also allows more shards than threads (the output depends on
the shard count only).

## Fourth round (2026-12-10 evening, "speed"): SPEED.md items 1, 3, 4

Committed, each byte-identical run to run and for any thread count (16, 4, 1), M1 30/30, M2 18/18, the oracle at this
branch's baseline (10,527 / 99.11% / 520 semantic; touched check):

- Param envs: the serial import cut to the clauses with a new top-level item; the rest rewritten on the workers
  (import 15 -> 5 ms at one core, bodies prep 35.9 -> 32.1 ms). Interner, envs and typed results byte-identical
  (`CONCORDE_BODY_HASH=1` prints their hashes from the driver now). One worker also goes through the import (one thread
  used to give other bytes).
- Tables: the anonymous-array-length scan on threads (serial tail 7 -> 4.3 ms, tables 11.6 -> 9.5 ms).
- Lowering in rounds (`shards.rs`, `refs.rs`, `docs/LOWER.md`): every function once (10,103 -> 585 lowered more than
  once), phase A replaced by a replay of per-function reference logs that gives phase A's reached functions and static
  order exactly. Lower stage about equal so far (SPEED.md "Lowering in rounds" has the breakdown and what is left).

Written, not verified (the GPU tripwire was set by another agent's process at 19:05; no GPU run since): the check
started beside the env table (SPEED.md item 3, "Pending"), and small lowering refinements. Both are uncommitted in the
worktree and saved as patches in `scratchpad/sp2/`.

Dev aids added: `CONCORDE_LOWER_REACH=<file>` (reached functions and static inits by name), `CONCORDE_LOWER_TRACE=1`
per-round, per-shard times with the slowest function, `CONCORDE_LOWER_SLACK` / `CONCORDE_LOWER_FREE` (dealing
knobs), `CONCORDE_ENV_TABLE=first` (with the pending patch).

## Third round (2026-12-10, "speed"): the critical path

`docs/SPEED.md` has the measured timeline (`CONCORDE_TRACE=<file>`, `tools/timeline.py`), the plan and the proposals
for other areas. Done here, each with byte-identical executables run to run and for any thread count, M1 30/30, M2
18/18, the oracle at baseline (10,527 / 99.11% / 520 semantic):

| step | measured | where |
| --- | --- | --- |
| timeline tracing | spans with per-thread CPU, GPU buffers, process CPU / system time / page faults | `concorde-cpu/src/trace.rs`, hooks in concorde-gpu |
| threads from the machine (cores - 2, at most 16), 16 lowering shards | quiet: total 381 -> 348-352 ms | `main.rs`, `pipeline.rs` |
| `extern "unadjusted"` LLVM intrinsics stubbed in lowering | codegen + link + sign 16.7 -> 8.6 ms (2,456 -> 147 imports) | `call.rs` (prog's file) |
| every body flattened beside resolve / body paths / collect | prep's flatten step 22 -> about 12 ms (take + move only); prep now bound by the param envs | `concorde-front/src/side.rs` (`run_with`), `prep/preflat.rs` |
| the check's chunk deltas imported and rewritten beside the workers | tail after the last worker 13.7 -> about 6 ms | `concorde-check/src/typed_run.rs` |
| lowering roots dealt to shards in blocks of 256 by weight | largest shard 2.0-2.2x -> 1.4-1.5x the mean | `shards.rs` `partition` |
| `BodySrc`'s item index built beside the front | tables 5.9 -> 1.8 ms for it | `prep::items_by_tok` |

A/B against main (load 9-11, 7 interleaved runs): total 444.7 -> 367.7 ms, check 100.8 -> 52.1, lower 70.4 -> 46.6,
codegen 19.9 -> 8.2; front and bodies prep unchanged. Next in this area (SPEED.md items 4, 9, 10): lowering in
deduplicated rounds without phase A (phase A is now as long as the largest shard, about 30 ms); the front's body step
(stage 11 ms: deferred template transcription into item expansion); the session fill and the move of bodies into typed
results (4 + 4 ms); the merge writing each shard as soon as it is planned.

## Where things stand (2026-12-10, second round)

After prog's M2 merge (compile-time const evaluation) lowering std hello took ~155-175 ms instead of ~50-75. Causes and
fixes, in order of size:

| step | before | after | how |
| ---- | ------ | ----- | --- |
| const evaluation | 1,853 evaluations, 105 ms of thread time serially; one of 8 shards spent 85 ms in 1,374 of them: the 30 `{ AO::Relaxed }` anonymous consts of every `atomic_compare_exchange::<T>` instance, each with a new scratch module (Metal buffers) and an 8 MiB interpreter stack (~45 us to allocate and free, VM work contended between shards) | 479 evaluations, 3.5 ms (635 and 5.9 ms over 8 shards) | `ceval.rs`: an anonymous const whose subtree mentions no generic parameter, anonymous const, const parameter or closure is keyed without its owner's arguments; scratch modules and stacks are pooled per `Cx` (`Scratch`; `State::with_stack`/`take_stack` in `interp.rs`); a lowerer panic inside an evaluation restores the shard's state |
| shard setup | `Solver::new` copied all 8,293 param envs (483k clauses): 5.0 ms per shard, and the checker's "solver copies" 66-68 ms summed | 2.3 ms per shard; solver copies 7-9 ms summed | `concorde-ty` `solve_cpu`: the world's envs are read in place (`env_clauses(world, own, id)`), a solver keeps only its own additions |
| merge | planned after the last shard: 8-9 ms | planned shard by shard as they finish (`Merger::add`), written at the end (`Merger::finish`): 3.5-4.7 ms after the last shard | `merge.rs`, `shards.rs`; imports by name in a map; keys moved, not cloned; each shard forks the base in its own thread |
| phase A | 10-12 ms serial before phase B | beside the shards, on the driver's thread (14-20 ms there, off the critical path) | `shards.rs` `phase_b`: phase A and the shards start from the same state; the merge seeds phase A's keys and statics first (3,941 functions lowered twice and kept once, was 1,499) |
| large-frame retry | a retry that panicked left the 3.5 KiB small-slot reserve on for the rest of the context: later functions' slots did not fit their fields, the back end rejected them, and which ones depended on order (2,096 rejected with 8 shards, 2,687 serially) | 1,647 either way (1,610 call symbols libSystem lacks); serial and sharded lowering now give the same roots, functions and ops | `fx.rs` `lower_key` (prog's file, a small fix); codegen needs fewer passes |
| shard balance | equal typed-node ranges: the std range took 1.75x the mean | a root also weighs the nodes of the distinct generic fns it calls: 1.42-1.47x | `shards.rs` `partition` (weights on the lowering threads, 1.2-1.9 ms "jobs ready") |
| codegen stage | 75-110 ms: between back-end runs (~5-7 ms each) every rejected op (1,178) scanned all 54k functions twice for its own (~70 ms); 2,456 libSystem lookups on one thread (19 ms; 2,309 miss, ~8 us each) | 22-29 ms | `driver/codegen.rs`: function starts sorted once per run, binary search; lookups on 8 threads; the scoreboard shows the import check and each back-end run |
| line starts | each context scanned every file it made a `Location` for byte by byte: 1.3-6.3 MB, 0.7-7.3 ms per shard | eight bytes per step: 0.35-1.2 ms | `caller.rs` `newlines` (prog's file; unit test against the byte scan) |
| late body parse | one GPU batch of the 757k late tokens: ~13 ms wall, 9 ms of GPU (depth of the longest units) | the longest pieces (30% of the tokens, `CONCORDE_LATE_CPU` in percent) on the CPU twin while the GPU parses the rest: GPU 4.6 ms, 7.9-9.5 ms wall; the round's parse 22-23 -> 17-19 ms | `concorde-front/src/early.rs` (three parts assembled piece by piece; identical arena and executable at every share) |

Main (ff3b837) against this branch, medians of 5 interleaved runs (min in brackets), load average 7-16:

| stage | main | this branch |
| ----- | ---- | ----------- |
| lower | 155.3 [150.0] | 56.8 [55.3] |
| lower: phase A | 20.6 [19.0] (serial) | 14-20 (beside phase B) |
| lower: phase B | 132.8 [128.0] | 56.1 [54.7] |
| largest shard / mean shard | 113-121 / 45-50 ms (2.4-2.6x) | 45-46 / 31 ms (1.42-1.47x) |
| type check (CPU; fewer solver copies) | 109.2 [107.3] | 98.2 [96.5] |
| codegen + link + sign | 143.1 [138.2] | 80.7 [79.8]; 22-29 after the codegen fix (below) |
| total | 772.8 [657.7] | 483.5 [476.7] |

Outputs: deterministic run to run for a given shard count; serial lowering (`CONCORDE_LOWER_SHARDS=1`) gives the same
roots, functions, ops and stubs as 8 shards (layout and the text of a few order-dependent error messages differ: see
open item 7). Check with `concorde scoreboard -o <fixed path>` and `shasum` (the code signature names the file).

### The previous round (2026-12-10), for reference

Roots owned by one shard (60,410 -> 53,306 functions lowered), the ADT table built during the type check, `macro_rules!`
calls in bodies planned on the pool, the `format_args!` width fix, and the early GPU body batch (the bodies of files
linked at `Expander::start`). `CONCORDE_FRONT_ROUNDS=1` prints each body round's parts and the early batch's stats;
`CONCORDE_LOWER_TRACE=1` prints each shard (roots, functions, ops, other shards' roots called, setup and time), phase
A's end, the last shard's end and the merge, and the functions left out of the merge by class.

The first body round, measured then (one run, loaded): stage 11.5 (leaf loop 2, deferred template plans 1.7, derived
bodies 5.5 = text 2.3 + lex 2.3 + serial adds 1.4, write 3), parse 24 (GPU 18, upload 1, copy-out 2.5), attach 4.5,
rules 6.5, builtins 4.2, parsing macro outputs 9.4 (13 dependent rounds: 3.9, 2.3, 2.2, then small), link 1.3 ms.

## Open, with what was measured

1. **The prep "bodies" stage is bounded by the param-env build, not by flatten** (flatten now runs beside the front;
   still bound by the env build). The env table
   (`concorde_check::gpu::env::build`, gpucheck's) runs on threads alongside `prepare_batch` and takes ~39 ms;
   `prepare_batch` takes ~30 (flatten 22-24 of it). Moving flatten to the GPU saves no wall time until the env build is
   faster or moves. Flatten on the GPU is therefore not started. Its shape (from the previous round): the front's splice
   (`concorde-front/src/splice/body.rs`) already emits every body into the GPU-resident merged arena with macros
   replaced by their expansions; flatten from there is a per-node filter (cut items, `assert_unsafe_precondition` and
   UB-check statements, children of unexpanded macros), a scan for positions, synthetic `FN`/`PARAMS` nodes, and a CPU
   pass for literals, tuple fields and `$crate`. It only pays if the checker takes flat columns instead of 54k `Body`
   values (materializing them costs 11-12 ms on 8 threads): an interface to agree with gpucheck.
2. **The late part of the body parse.** The early batch hides 55% of the tokens; the rest (13,480 deferred template
   bodies, 2,985 derived bodies, 6,675 bodies of files linked by expansion) is now split between the GPU and the CPU
   twin (above), ~8-9 ms wall. Next: a second speculative batch during item expansion for the deferred bodies known by
   then, transcribed into a scratch buffer and reused when the staged piece's tokens are equal. The share (30%) was
   picked under load from 0/15/25/30/35/40/50% runs; it trades CPU contention against GPU contention.
3. **Derived bodies in staging (5.5 ms):** derives produce text that is lexed again (`lex_derived`); emitting tokens
   directly would remove the text and the lexer call.
4. **Shard balance** (superseded by the block dealing of the third round). Shards were then 1.42-1.47x the mean (8
   shards; the std range is still the largest). Per-root costs are lumpy:
   a root pays for the generic instances it is the first in its shard to need, so no per-root feature predicts them
   well (offline: ideal contiguous cut ~37.6 ms of attributed cost per shard; node counts 69; nodes x per-crate cost
   factor 50; direct generic callee keys did not correlate with shard times at all). More shards cost warm-up rather
   than setup now: 24 shards summed ~337 ms of thread time against ~270 for 8 (cold layout and solver caches,
   ~4 ms per extra shard), and their output differs per count. What would remove the imbalance: lowering generic
   instances in rounds across shards, deduplicated by canonical key (also removes the ~3.9k functions lowered twice),
   which needs keys re-interned from one shard's interner into another's. 8, 10 and 12 shards on 8 threads, 5
   interleaved runs at load 11-24: lower 70.9 / 69.4 / 66.3 ms median, inside the noise; 8 stays. A phase-B shard
   cannot skip what phase A lowers without making its module (data, rodata, ids) depend on timing.
5. **Lowering on the GPU:** designed in `docs/LOWER.md` ("GPU lowering"), with the per-activity profile. The CPU twin of
   the simplest kinds waits until prog's expression rules settle (it must reproduce the lowerer's slot and block
   numbering for an equality test to mean anything).
6. Builtins in bodies (4.2 ms serial: they intern symbols and add source text in node order) and the macro-output
   parse (9.4 ms in 13 dependent rounds, the biggest 260k tokens on the CPU pool) are what remains of the macro side.
7. **Order-dependent error messages in const evaluation / layouts** (prog's area): `fix_shapes` marks a type seen before
   evaluating its fields' array lengths, so the first failure reports the evaluation error and later ones report
   `Unsupported("array length")` from the layout; serial and sharded lowering differ in those texts only (6 stubs).
   Not a codegen difference, but it means a context's cache state can still change messages.
8. **Imports of core_arch intrinsics** (done in the third round: stubbed in lowering): 2,309 of the 2,456 imports are core_arch/SVE `extern "unadjusted"`
   functions imported by their Rust name (`__svclz_s64_m`, `__vmul_p8`; their `link_name` is an LLVM intrinsic), so
   1,610 functions are lowered only to be stubbed by the driver, and the driver spends 8-13 ms looking the names up.
   Recognizing them in lowering (unsupported intrinsics, stubbed there) would remove both.
