# Speed: the critical path of one build, and the road to under 51 ms

The metric (`ARCHITECTURE.md`): wall time of a fresh `concorde build main.rs` process, from start to a runnable signed
executable, with the whole std graph compiled from source on every run. The number to beat is rustc's std hello with its
precompiled std: 51 ms (`SIZING.md`). Everything here is std hello (`concorde scoreboard`) on the M5 Pro: 6 "Super"
cores, 12 "Performance" cores in two clusters, 48 GB, macOS shader cache warm. The machine is shared with three other
agents, so every number says what the load was.

## How to measure

- `CONCORDE_TRACE=<file> concorde scoreboard` writes the whole-process timeline (`concorde_cpu::trace`): spans of work
  per thread with the thread's user and system time inside each, every GPU command buffer (named after the span that
  committed it, with its time queued between commit and GPU start), and every 500 us the process's CPU time, system
  time and page reclaims. One clock, starting at `exec` (from the kernel's process start time). Off, a span costs one
  relaxed load.
- `python3 crates/concorde-driver/tools/timeline.py <file>` turns it into the tables below: stages on the driver thread
  with cores used, system time, page faults and GPU busy time inside each; a 5 ms binned timeline; span groups (count,
  summed wall, longest, user and system ms); GPU buffers per committing span.
- Spans exist for every driver stage, the front's stages and body step, the boot thread (device, library compiles,
  pipelines), pool jobs, check workers and chunks, the import, lowering shards (setup, drain, keys), phase A, the
  merge, codegen. `CONCORDE_POOL_SPIN_US` sets how long idle pool workers spin (default 20 ms; spinning counts as CPU).
- Wall from outside (`python3`, `time.perf_counter` around the process) is about 28 ms more than the scoreboard's total:
  3.5 ms before `main` and about 24 ms after it (printing, then process teardown of a 1.5 GB resident, 2.2 GB peak
  footprint).

## Headline numbers

Interleaved A/B runs of `concorde scoreboard` (std hello), main (730843d) against this branch (1352182), medians of 7
(each binary's first run is an outlier: main's took 16 s compiling its shaders cold), load average 9-11 from other
agents:

| | main | this branch |
| --- | ---: | ---: |
| scoreboard total | 444.7 ms | 367.7 ms |
| external wall (process start to exit) | 469.6 | 396.7 |
| front | 187.7 | 186.6 |
| tables | 16.1 | 13.3 |
| bodies prep (flatten + records; param envs beside) | 38.2 | 39.0 |
| type check | 100.8 | 52.1 |
| lower | 70.4 | 46.6 |
| codegen + link + sign | 19.9 | 8.2 |

On a quieter machine (load 3-4) main measured 381 ms (3 interleaved runs, 8 threads) and the thread change alone
348-352 ms. Bodies prep did not move: with flattening gone from it, it is bound by the param-env table (about 38 ms:
16 interner copies, then a serial import of 483k clauses at one core for about 15 ms, `gpu/env.rs`).

## The timeline (main, 8 threads, load 3.7, one traced run: 397 ms exec to exit)

Cores: process CPU time over wall (user + system, idle pool spinning included). Sys: system time alone, in cores.
Faults: page reclaims (16 KB pages). GPU: GPU busy time inside the stage, excluding the clock pump. The sys and faults
columns come from a trace of eb570d3 (the same code on 16 threads, load about 5; the sampler recorded system time and
faults only from then on); the check and lower rows of those two columns are therefore 16-thread values.

| stage (driver thread) | start | end | wall | cores | sys | faults | GPU ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| exec .. main | 0.0 | 3.6 | 3.6 | 1.2 | 0.5 | 673 | 0 |
| front: load | 4.0 | 27.7 | 23.7 | 12.4 | 5.0-5.6 | 18.2k | 0 |
| front: adapt (an 80 MB copy) | 28.0 | 32.5 | 4.4 | 15.6 | 12.2 | 10.9k | 0 |
| front: expander start, early body batch | 32.9 | 38.0 | 5.1 | 15.6 | 9.6 | 7.3k | 0 |
| front: item expansion round 0 | 38.0 | 59.8 | 21.8 | 16.5 | 9.6 | 17.6k | 15.2 |
| front: item expansion rounds 1.. | 59.8 | 64.7 | 4.9 | 14.9 | 11.2 | 1.0k | 0 |
| front: bodies (parse + expand every body) | 64.8 | 122.5 | 57.7 | 15.9 | 8.8 | 23.3k | 4.5 |
| front: splice (one thread) | 122.6 | 133.4 | 10.9 | 16.6 | 8.9 | 12.1k | 0 |
| front: resolve | 133.6 | 137.3 | 3.7 | 16.3 | 8.9 | 10 | 2.0 |
| front: body paths | 137.3 | 155.6 | 18.2 | 3.2 | 1.8 | 605 | 14.6 |
| front: collect | 155.6 | 167.9 | 12.3 | 0.3 | 0.3 | 97 | 8.8 |
| tables (solver world, facts, BodySrc) | 168.9 | 183.5 | 14.7 | 2.6 | 0.5 | 6.7k | 0 |
| bodies prep (flatten, records; param envs beside) | 183.8 | 218.8 | 35.0 | 11.1 | 1.9 | 28.3k | 0 |
| type check (8 workers) | 219.2 | 307.6 | 88.4 | 6.7 | 0.6 | 18.6k | 0 |
| (session fill, show) | 307.6 | 312.0 | 4.4 | 1 | | | |
| signature consts | 312.0 | 313.7 | 1.7 | 0.6 | 0.2 | 157 | 0.2 |
| lower (8 shards; phase A beside) | 313.8 | 375.9 | 62.1 | 5.4 | 0.9 | 10.7k | 0 |
| codegen + link + sign | 378.3 | 395.0 | 16.7 | 8.1 | 5.2 | 3.5k | 0 |

The boot window: `boot: device + queue` 3.2-9.5 ms, every library compiled and every pipeline made by 13.6 ms (on
boot threads, beside the loader); the pump keeps the GPU busy from 12.9 to 40.9 ms (86 command buffers, 20.8 ms).

Binned (16 threads, branch at eb570d3, 355 ms): 5 ms bins, cores busy / span-busy threads / GPU:

```
  10 ##############....  13.7  load (12 loader threads; pump 43%)
  40 #################.  17.3  item expansion round 0 (11 threads busy, the rest spinning; GPU 49-100%: early body batch)
  70 ##################  17.6  bodies: plan + stage (8 busy)
  80 #################.  16.5  bodies: parse (4 busy; GPU 88%: late pieces)
  90 #################.  17.1  bodies: link (1-2 busy)
 100 #################.  17.2  bodies: expand macro calls (6-7 busy)
 120 ##################  17.6  splice (1 busy, 16 spinning)
 140 ..................   0.0  body paths (CPU idle, GPU 100%)
 160 ..................   0.0  collect (CPU idle, GPU 100%)
 170 #.................   1.4  tables (1 thread)
 190 #################.  17.2  bodies prep (flatten + param envs)
 210 #.................   1.0  bodies prep: the param envs' serial import (15 ms at 1 core)
 230 ################..  15.5  type check (16 workers)
 270 ###...............   2.9  check: serial import of the chunk deltas
 280 #.................   1.1  session fill
 290 #################.  16.5  lower: shards + phase A
 320 #.................   1.0  lower: the last shard (2x the mean) and phase A
 340 #######...........   6.6  codegen: libSystem lookups
```

## What the timeline says

**1. Everything is one serial chain of whole-graph stages.** front -> tables -> bodies prep -> check -> lower ->
codegen, each over all 54k bodies, each waiting for the previous one to finish. Inside them the work is parallel, but
every stage ends in a serial tail: the splice (11 ms, one thread), tables (15 ms, 1-2 cores), the param envs' import
(about 15 ms at one core), the check's delta import and rewrite (14 ms), the session fill (4 ms), the last lowering shard
(about 20 ms of one or two cores), libSystem lookups (11 ms). Those tails alone are about 90 ms of the 355.

**2. Work that is serialized and need not be:**

- CPU idle while the GPU runs: body paths and collect, 30 ms with the CPU at 0-3 cores. Nothing CPU-side ran there.
  *Branch:* flattening every body (about 170 ms of CPU) now runs in that window (`concorde_front::run_with`,
  `prep::preflat`).
- GPU idle while the CPU runs: the GPU did 48 ms of real work in 355 (early body batch 17, late body pieces 5, resolve
  2, body paths 15, collect 8) plus 21 ms of clock pump. Everything after collect is CPU only.
- Half the machine idle in the long stages: the type check and lowering ran on 8 threads (`CONCORDE_THREADS` default)
  on 18 cores. *Branch:* threads from the machine (16), 16 lowering shards.
- The check's import ran after the last worker. *Branch:* imported chunk by chunk beside the workers.
- Lowering's imbalance: one shard took 2-2.2x the mean (contiguous root ranges; std's range is expensive). *Branch:*
  blocks of 256 roots dealt by weight: 1.3-1.5x.
- 2,309 imports were looked up in libSystem (8-13 ms, 1,610 functions lowered only to be stubbed) because LLVM
  intrinsics were lowered as C calls. *Branch:* stubbed in lowering (codegen 16.7 -> 8.6 ms).
- Phase A (what `main` reaches, about 28 ms serial on the driver thread) duplicates work the shards do anyway (3.9k
  functions lowered twice) and is now as long as the largest shard.

**3. CPU use.** 3.6-4.0 s of CPU per build (user 2.2-2.5 s, system 1.0-1.5 s), 9-11 cores on average over the build. The
front shows 13-17 busy cores, but only 1-11 threads are in spans: the rest is idle pool workers spinning and yielding
(three pools of 8-18 threads, 20 ms spin each). Setting the spin to 0 cut system time 1.3 -> 1.0 s and did not change
wall time measurably (load 4-6).

**4. The kernel is the front's biggest consumer.** System time is 1.0-1.5 s per build, 160k page reclaims (2.6 GB of
16 KB pages zero-filled), and in the front's parallel phases it is more than half of all CPU: item expansion 9.6 of 16.5
cores, bodies 8.8 of 15.9, adapt 12.2 of 15.6 (adapt's driver thread: 0.7 ms user, 4.5 ms system for 5.5 ms wall: the
copy is all page faults). Every stage copies its input into fresh memory (loader columns -> expander input -> splice
columns -> Metal buffers -> corpus; flat bodies; per-worker interner copies; per-shard module copies), and the upper
bounds (splice columns sized for 4x the loaded nodes, 3.6x faulted in) make it worse. 2.6 GB at about 8 us per fault
under contention is about 1 s of CPU, and it slows the threads that fault (the critical ones). It is also the 24 ms
teardown at exit.

**5. Startup.** 3.5 ms from `exec` to `main` (dyld, Metal frameworks, the boot constructor starts at 3.2 ms). The device
and queue exist at 9.5 ms, all pipelines at 13.6 ms, well before the first GPU use (40 ms). The boot window is not on
the critical path; the loader is (23 ms, 12 threads, 5 of them in the kernel).

**6. Work against wall, per stage** (16 threads, CPU-ms from the thread spans; "ideal" is work / 16):

| stage | wall | CPU work | ideal on 16 | what bounds the wall |
| --- | ---: | ---: | ---: | --- |
| front | 160 | about 1,000 user + 1,100 system | 60-130 | dependent rounds, serial splice, GPU stages with the CPU idle |
| tables | 14 | about 30 | 2 | `SWorld::build` 4.4 + a serial tail 7 + `BodySrc` 5 |
| bodies prep | 35-43 | about 350 (flatten 170, param envs) | 22 | the param envs: 8,293 envs, then a serial import |
| type check | 55 | 640 | 40 | balanced workers (40.0-40.9 ms each), then 14 ms of serial import |
| lower | 47 | 370 (shards 300, phase A 30, setup 40) | 23 | the largest shard (38 vs mean 19) and phase A (30) |
| codegen | 17 | 160 (half of it system: dlsym) | 10 | libSystem lookups, then the back end (5-6 ms) |

## What this branch changed (measured)

| step | measured | how |
| --- | --- | --- |
| timeline tracing | - | `concorde_cpu::trace`, hooks in concorde-gpu (completion handler per command buffer, boot spans) |
| threads from the machine, 16 lowering shards | quiet: 381 -> 348-352 ms total (check 87 -> 57, lower 58 -> 47) | `main.rs` `default_threads` (cores - 2, at most 16); `LOWER_SHARDS` 16; output independent of the thread count |
| LLVM intrinsics stubbed in lowering | codegen + link + sign 16.7 -> 8.6 ms; 2,456 -> 147 imports | `call.rs` `llvm_intrinsic` (prog's file, one match arm) |
| bodies flattened beside the front | prep's flatten step 22 -> 11-13 ms under load (it now only takes and moves) | `run_with` + `side.rs` in the front; `prep/preflat.rs`; `CONCORDE_EARLY_FLATTEN=0` / `=check` |
| check import beside the workers | the tail after the last worker: 13.7 -> about 6 ms (2.3 import + 4 moving bodies in) | `concorde-check/src/typed_run.rs` |
| lowering blocks dealt by weight | largest shard 2.0-2.2x -> 1.4-1.5x the mean; lower 54 -> 46 ms (load 15) | `shards.rs` `partition` |
| param envs: the serial import cut to the clauses with a new top-level item, the rest rewritten on the workers | import 15 -> 4.8-5.6 ms at one core, rewrite 0.7 ms on 16 threads; bodies prep 35.9 -> 32.1 ms (7 interleaved runs, load 6-8) | `gpu/env.rs` (`fresh_clauses`), `gpu/import.rs` (`imported_*`) |
| tables: the anonymous-array-length scan on threads | serial tail 6.5-7.4 -> 4.2-4.4 ms; tables 11.6 -> 9.5 ms (same runs) | `prep/synth.rs` `anon_array_lens` |
| param envs: one worker also goes through the import | `CONCORDE_THREADS=1` gave other bytes than every other thread count (one more type, other ids); now the same | `gpu/env.rs` |
| lowering in rounds, every function once; phase A replaced by a replay of reference logs | functions lowered more than once 10,103 -> 585; phase A (about 30 ms of one core) gone; lower about equal under the load available (see below) | `shards.rs`, `refs.rs`, `merge.rs`, `canon.rs` (`decanon`) |

All of them give byte-identical executables run to run and for any thread count; the thread, flatten and import
changes give the same bytes as before them, the shard count and the dealing change the layout (same functions, ops,
stubs and reachable stubs). M1 30/30 and M2 18/18 after each. The env import and the tables scan leave the interner,
the envs and the typed results byte-identical (`CONCORDE_BODY_HASH=1` now also prints hashes of those, from the
driver).

### Lowering in rounds (measured, 2026-12-10 evening, load 5-19 with swap full most of the time)

Std hello, 16 shards: round 0 lowers the 39.7k roots (and the starting worklist), then rounds deal 4,840, 3,253, 2,341,
1,651 and 1,258 new instances, then the free round (883 asks lowered where asked, with what they need: 3,784
functions). The reached set and the static list equal phase A's (3,084 functions, the same 31 of 78 statics in the
same order; `CONCORDE_LOWER_REACH=<file>` writes both, to compare with `CONCORDE_LOWER_SHARDS=1`). One traced run at a
calmer moment (16 threads, `CONCORDE_LOWER_TRACE=1`, lower 54.5 ms; the trace's per-function timing adds about 10%):

| part | wall ms |
| --- | ---: |
| start, partition, jobs | 1.2 |
| shard setup (`start_cx`: interner and ADT table copies; the module copy is 0.2) | 3.0 |
| round 0: roots (largest shard 15.4, mean 12.3) | 18.7 |
| rounds 1-5 (largest shard 3.3, 1.8, 1.4, 1.0, 0.8; deal 0.5-1.2 each on the driver) | 12 |
| free round (largest 5.2, mean 2.2) | 5.3 |
| shard keys and names (`Shard::finish`, parallel) | 1.5 |
| merge plan / write (16 shards, 1.8M ops copied on 16 threads) | 1.7 / 3.4 |
| replay (what `main` reaches) | 0.3 |

Interleaved A/B against the commit before, lower stage medians (5 runs each): 50.7 vs 61.9 ms at load 3-4 for an
early version (requester preference, canonical keys in the merge, no ledger, no free round); 49.9 vs 54.5 ms (min 47.8
vs 48.8) at load 18 with swap full (totals 1-1.5 s) for the committed version; single untraced runs of the ledger
version before the free round: 46.8-47.4 ms at load 6. Summed shard work is 330-390 ms, about what the 16 shards plus phase A did before (300 + 30 + 40 setup) with
10k fewer functions: instances dealt to a shard that did not lower the caller find its caches cold (`SLACK` 25 ->
10000, always an asker: rounds 1+ 93 -> 42 ms summed, worse balance). What would make it faster: round 0's balance
(blocks of 256 by node count; smaller blocks or better weights), the free round's balance, the merge write (in place
instead of a copy), the shard contexts' interner copies (2.4 ms each), and tuning `SLACK` / `FREE_BELOW` /
`CONCORDE_LOWER_BLOCK` on a quiet machine (the runs above were too noisy to choose).

## The plan: under 51 ms

### The floor of the current design

The current algorithms do 2.2-2.5 s of user CPU per build. Spread perfectly over 18 cores that is 125-140 ms, before
any dependency between stages. So no amount of scheduling gets the current design under about 130 ms. Getting under
51 ms needs at the same time:

1. the CPU work cut 3-5x (to 0.5-0.7 s), mostly in the type check (640 ms), lowering (370), the front (about 1,000)
   and the kernel's 1+ s of page faults;
2. the stages overlapped instead of chained, so the wall is the longest path, not the sum;
3. the GPU (idle 85% of the build) taking the wide, simple work.

Pipelining by crate alone does not do it: core is 81% of the tokens of core + alloc + std and about two thirds of the
fns (`CENSUS.md`), so overlapping crates hides at most the other third of the back half. Checking a body only once per
syntactic shape (macro-made copies) was measured: 42,348 distinct of 54,093 bodies, 12% of the nodes: not worth it.

### An ideal schedule on the M5 Pro (target, not measured)

```
 0-4     exec, dyld; boot: device + queue by 10 (beside), pipelines by 14 (beside)
 0-10    load: read + lex + header parse, all 18 cores, no page faults (one prefaulted arena reused by every stage)
 10-22   item expansion (CPU, 16 threads) | GPU: early body parse
 18-30   body parse + expansion (CPU) | GPU: late body parse
 25-30   resolve + collect (GPU) | CPU: flatten, BodySrc, env table
 30-42   type check (16 threads, half the work per node) | lowering starts on finished chunks
 35-47   lowering (16 shards, dedup rounds, no phase A) | codegen of finished shards (GPU copy-and-patch)
 47-50   write + sign the mmapped output; exit with little memory to tear down
```

That needs every item below, and the type check at about 12 ms wall: 2x less CPU per node than today and overlapped
with lowering. That is the honest floor of a CPU checker: below about 12 ms the check has to move to the GPU.

### Items, ordered by payoff per effort

"Proven" means measured on this machine; "speculative" means estimated.

1. **Use the whole machine** (done: -30 ms quiet, proven). The env build's serial import (15 -> 5 ms) and the
   tables' anonymous-array scan (serial tail 7 -> 4.3 ms) are on threads (done, above: bodies prep -3.8 ms, tables
   -2.1 ms). Left there: the env workers (16 x 15-19 ms, each starting with a 1.2 ms interner copy), the contributor
   and key pass (2 ms, one thread), `synth_params` (1.3-1.9 ms, serial by nature), `BodySrc` (1.5 ms).
2. **Fill the GPU windows** (done for flatten). Also build `BodySrc` (5 ms: `fn_by_tok` over 2.5M nodes, a second CPU
   parser pool) in the side job; start the env table there too once resolve/collect produce the solver world earlier
   (needs collect before body paths for everything but items inside bodies: fixed's area). Speculative -20 ms.
3. **Check overlapped with the env table** (written, not yet run: see "Pending" below). Bodies prep is bound by the env
   table by about 15 ms after item 1 (prep's own steps end at 213-219 ms, the table at 229-238). The design keeps the
   results and the interner byte-identical: the table is built into a copy of the interner
   (`gpu::env::build_beside`); the check starts when the bodies are ready, its workers on the old interner building the
   envs they need, and each switches at its next chunk to a solver on the table's interner that reads the table
   (`Solver::with_envs`, a two-field change in concorde-ty); a chunk's delta names its own prefix (`Delta::base`), and
   the import (into a copy of the table's interner, after waiting for it) maps the env types a pre-table chunk carries
   onto the table's ids, so every id is what building the table first gives (unit test
   `merge::tests::a_delta_of_a_shorter_prefix_imports_to_the_same_ids`). Speculative -10 to -15 ms (the env workers
   then compete with the check workers for cores).
4. **Lowering in deduplicated rounds and without phase A** (done, above: every function once, phase A replaced by a
   replay of per-function reference logs that reproduces phase A's reached set and static order exactly). The wall
   time did not drop yet: the round barriers cost the imbalance of each round (round 0 alone is 15-22 ms against a
   12-16 ms mean), and dealt instances find cold caches. The bound sum/16 is 21-24 ms; the parts listed above are
   what stands between.
5. **Memory: one arena, no copies, no upper bounds.** 160k page faults, 1.0-1.5 s of system time, 24 ms of teardown.
   The loader's columns, the expander's, the splice's, the corpus and the Metal buffers are copies of each other; a
   world allocated once (prefaulted on the boot threads while dyld and device creation run) and appended to by every
   stage removes most of it. Proven cost, speculative gain: front -30 to -50 ms, exit -15 ms.
6. **Check and lower overlapped.** Needs an interner both can append to while the other reads: a concurrent
   append-only interner with per-thread overflow ids (the design change; today every worker and shard copies the whole
   interner and the copies' ids collide). Then lowering starts on the chunks already imported. Speculative -25 ms.
7. **A cheaper checker per node.** The profile (`TYPES.md`) has no dominant category: solver `drive` 107 ms, typed
   results 75, `gen_all` 64, interning 1.6M calls about 50 ms, all summed. An allocation-free arena layout (node
   variables in a flat array, types built in a bump arena and interned once at chunk end, no `HashMap` per body)
   could halve it; speculative, large.
8. **The GPU-resident check round** (`TYPES.md` lockstep findings): the hybrid lost because each round went back to the
   host to apply records and run the solver-bound fires. A round entirely on the GPU (unify, decide, apply, with the
   solver's root cache on the GPU for the 99% of `Deref`/trait goals that need no new type) is the only way below about
   12 ms for the check. Speculative, very large.
9. **The front's body step** (55 ms, mine): stage 11 ms (move the transcription of the 13,480 deferred template bodies
   into item expansion, where the GPU is busy and the CPU half idle), macro-output parse 8.6 ms in 13 dependent rounds,
   builtins 4 ms serial. Speculative -15 ms.
10. **Small, mine:** session fill as `Arc`s made by the importer (4 ms), moving bodies into typed results (4 ms), the
    merge writing each shard's ops as soon as it is planned (3 ms), codegen of each shard as it is merged (5 ms).

### What cannot go below what, without a design change

- The type check cannot go below about 35 ms on 16 CPU threads with today's per-node cost (640 ms of work); item 7 or 8
  is the design change.
- The front cannot go below about 60 ms while it is a chain of whole-graph rounds that copy everything into fresh
  memory: item 5 and a GPU-resident world are the design change.
- Lowering cannot go below about 20 ms on the CPU (300 ms of shard work); GPU lowering (`LOWER.md`) is the design change.
- Exit cannot go below about 20 ms with a 2 GB footprint.

## Pending (written, not verified: the GPU tripwire was set at 19:05 by another agent's process)

`scratchpad/sp2/B-check-beside-env-table.patch` (also in the worktree, uncommitted): item 3 above. Compiles, clippy
clean, the import's unit test passes; never run end to end. To verify: `CONCORDE_BODY_HASH=1` must print the `type
check` hashes of the commit before it (interner 651502e873a14126, envs c8ef5f49f9540059, typed 5f9aa3ba8baccd7b on
std hello) for `CONCORDE_ENV_TABLE` unset, `=first` and any `CONCORDE_THREADS`; then M1, M2, the oracle and an A/B of
`bodies:` + `type check`. `scratchpad/sp2/A-lowering-refinements.patch` (worktree too): the shard keys step names only
the functions it lowered, the ledger's lock taken once for the merge, spans for the merge's parts and the shard setup;
std hello bytes identical to the rounds commit over several runs, M1/M2 not rerun.

## Findings on the side

- The executable depends on interner ids somewhere downstream of the check: with `CONCORDE_ENV_TABLE=0` std hello's
  bytes differ from those with the table (both deterministic). `TYPES.md` says they were identical; no longer.
- The checker's `unsupported` messages name closure stand-in defs by a process-wide counter, so their text (and the
  lowering stub reasons quoting them) varies run to run; the typed results do not (the import renumbers closures).

## Proposals for other areas

- **gpucheck / check:** env build's serial import on threads; the check started with lazy envs and the table installed
  when ready; `Session::fill` taking `Arc`s from the importer; the panicked-chunk retry path (`attempt_typed`) clones the
  caller's interner, so it must not run while an import mutates it (it does not: `typed_run.rs` imports into a copy).
- **fixed / front:** collect before body paths for everything but items inside bodies (so the solver world, tables and
  env table can start in the body-paths GPU window); the splice on threads (11 ms, one thread); adapt without the 80 MB
  copy (5 ms of page faults); the loader's level barrier (23 ms).
- **prog / lowering internals:** the `extern "unadjusted"` stub (done, one match arm in `call.rs`); phase A's static
  order as a property of the merged module, so phase A can go.
- **concorde-cpu pools:** idle spinning (20 ms, three pools) burns 13-17 cores in the front's serial sections; no wall
  change measured, but it is power and noise for everything else.
