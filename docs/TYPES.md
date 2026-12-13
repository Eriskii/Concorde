# Types: collection, trait solving, and body type checking on the GPU

The largest stage. Read `MIDDLE.md` first. The oracle is `concorde-oracle --sigs --typeck --mono`; its canonical type
syntax (`crates/concorde-oracle/FORMAT.md`) is what our dumps print too, so results can be diffed line by line.

## The core problem

rustc type-checks each body serially. A GPU thread is roughly 50-100x slower than a CPU core at serial, branchy
code, so "one thread per body" makes the slowest body the critical path. rustc checks all of core at about 50 us
per body on a CPU core, and we need ~3k-15k bodies done in a few milliseconds of an always-cold GPU.

So we do not port rustc's checker thread by thread. We turn inference into **data-parallel rounds over every
expression node of every body at once**:

1. Constraint generation, parallel per node.
2. Solving equalities, parallel unification.
3. Resolving whatever became decidable (methods, fields, operators, coercions, trait goals), parallel per pending
   item, which emits new constraints.

Repeat until nothing changes. The number of rounds tracks the longest chain of method calls whose receiver
depends on the previous call (iterator chains), not the number of bodies or nodes.

This is the main bet in the design. The fallback, if fidelity can't be reached, is a per-body serial checker
(bytecode on GPU and CPU) used only for the bodies the parallel checker flags as order-sensitive.

## Representation

- **Types** are `TyId: u32` in one global hash-consed interner. An entry holds a kind (u8), flags (`HAS_INFER`,
  `HAS_PARAM`, `HAS_ALIAS`, `HAS_ERROR`, ...) and two u32 payloads. Generic-argument lists, tuple elements and fn
  inputs are interned `ListId`s pointing into a u32 pool. Equal types have equal ids.
- **Kinds:** bool, char, int/uint (8-128, size), float (16-128), str, never, tuple, array (ty, const), slice, raw
  pointer, reference, fn def (def, args), fn pointer (sig), closure (def, args incl. signature and captures as
  types), ADT (def, args), foreign, dyn (predicates), param (index), alias (projection / opaque / inherent /
  free, def, args), infer (body-local var), error. A coroutine is a closure whose kind argument is the marker
  `(UINT0 + flavor, yield)` and whose signature is `fn(resume) -> return` (`consts::coro`, rules 63-70).
- **Regions are erased on the critical path.** Selection never depends on them in valid code, and codegen ignores
  them. Borrowck, which runs off the critical path and only on the user crate, reconstructs them.
- **Consts:** `ConstId` interned. A const is a value tree (integers, bool, char, aggregates), a param, or an
  unevaluated `(def, args)`.
- **Determinism:** many threads intern concurrently. The winner of a slot is the requester with the smallest
  key, via `atomic_min` on a 64-bit (round, node, k) key, and ids are compacted by rank at the end of each round.
  This is the same rank-of-first-occurrence rule the lexer uses for symbols.

## T1: collection (per item, parallel)

For every surviving item, lower header ASTs (resolved paths from concorde-resolve) into interned forms:

- `generics_of`: params, defaults, parent generics.
- `predicates_of`: where-clauses, bounds, implicit `Sized`, supertrait elaboration.
- `type_of`: fn signatures, field types, impl self types, associated type values, consts and statics.
- Trait refs of impls.
- Lang items (`#[lang]`), intrinsics, and `#[rustc_*]` attributes with semantic effect (see `CENSUS.md`).

Oracle: `--sigs`.

## T2: impl index

- **Trait impls:** keyed by (trait DefId, simplified self type), i.e. rustc's `SimplifiedType` fast-reject key,
  sorted with segment offsets. Blanket impls (`impl<T> Tr for T`, about 225) live in a separate per-trait list.
- **Inherent impls:** keyed by simplified self type, including core/alloc's incoherent impls on primitives
  (`#[rustc_allow_incoherent_impl]`).
- **Specialization:** `min_specialization` is used by std (`SpecExtend`, `SpecFromIter`, ...). Precompute the
  specialization parent of every impl that participates.

## T3: trait solver

**Goals:** `Trait(trait_ref)`, `Projection(alias -> term)`, `ConstEvaluatable`, plus well-formedness, which we skip
on the critical path.

**Candidates:**
- impls, from an index lookup followed by header unification
- where-clauses in the param env
- builtin impls:
  - `Sized`, `Copy`/`Clone` for primitives, tuples, arrays, closures and fn pointers
  - the Fn traits for closures, fn defs and fn pointers
  - `Tuple`, `Pointee`, `DiscriminantKind`, `Destruct`, `Unsize`
- object candidates for `dyn`

**Policy:**
- **Auto traits** (`Send`, `Sync`, `Unpin`, ...) are assumed to hold on the critical path. They never change
  codegen, and the off-path checker verifies them for the user crate.
- **Specialization:** with concrete types, pick the most specialized applicable impl.

**Mechanics:**
- **Explicit stack, no recursion.** Each goal becomes a work item, and nested obligations are pushed as new work
  items for the next round. This is the same round structure as body checking.
- **Global cache.** A GPU hash table maps a canonicalized goal (inference variables renumbered) to its result.
  Bodies ask the same questions constantly (`Iter<i32>: Iterator`), so after the first round most goals are cache
  hits. Results are deterministic, so racing writers write the same value.

## T4: body checking in parallel rounds

Input: all candidate bodies in the wave (the speculative reachable set from `MIDDLE.md`), with paths resolved.

**Per node, in parallel**, emit a type variable and local constraints:
- literals give `{integer}`/`{float}` vars; `if`/`match` arms unify with the node; blocks take their tail
- calls to a resolved fn def instantiate its signature with fresh vars
- `let` with an annotation records a coercion site
- **Deferred items:** field access, method calls, indexing, deref, operators, closures, coercion sites and casts
  become pending items that wait for their inputs.

**Each round:**
1. **Unify.** A parallel union-find with structural decomposition: unifying two composite types emits child
   equalities into the next pass.
2. **Fire decidable pending items:**
   - method probe on the structurally resolved receiver: autoderef steps, then inherent impls, then traits in
     scope by name
   - field lookup
   - `Index`/`Deref`/operator trait goals
   - closure signature deduction from pending obligations on the closure's var
   - coercions, once both sides are known: reborrow, deref, unsize, fn-item or closure to fn pointer, never to any,
     `&mut` to `*const`
   - trait goals whose self type is known, and projections that normalize to concrete types
3. Firing emits new equalities and goals. Iterate until a round changes nothing.

**After convergence**, apply fallback rounds:
- integer to `i32`, float to `f64`
- never-type fallback per edition (2024 falls back to `!`)
- coercion sites still unknown become plain unification

Then iterate again.

**Output per body:**
- the type of every expression and pattern
- the callee of every method call (def plus generic args)
- adjustments per expression (autoderef count, autoref, unsize, reborrow, never-to-any)
- pattern binding modes
- closure kinds and capture modes

That is everything lowering needs. Oracle: `--typeck`.

**Fidelity means behavior, not internals** (user decision, 2026-12-09). The compiled program only has to behave
identically to rustc's build. A mismatch with rustc's internal decisions matters only if it is semantic: a
different callee/impl, a different integer or float type, different closure captures or kinds, different drop
order, or a different panic. Non-semantic differences, such as coercion vs unification yielding the same values,
adjustment representation or reborrow placement, are free choices: take whatever is cheapest for the rounds.

**Order-sensitivity is the risk** (where it is semantic). rustc decides some things at the moment it reaches an expression, using the
expectation it has right then: coercion vs unification at sites whose expected type is still unknown,
least-upper-bound coercion of `if`/`match` arms, and closure signature deduction. For each such construct we either
reproduce rustc's decision from local information, or mark the body order-sensitive and send it to the serial
fallback checker. We measure fidelity per construct against the oracle across core/alloc/std and `tests/ui`, and
treat every mismatch as a bug.

### Check-stage profile (whole build, 2026-12-10): the reference

Where the check stage's worker time goes over the whole std hello build (`concorde scoreboard`, all 52,988 bodies, 863
chunks, 8 workers, lockstep GPU rounds), from the in-process spans of `concorde_check::gpu::prof`
(`CONCORDE_CHECK_PROF=1`). The span stack is `concorde_ty::solve_cpu::span`'s, so the solver's own spans (opaque env,
canonicalize, key and root cache, `drive`, uncanon) sit in the same table; `CONCORDE_CHECK_PROF=2` also times every
`Tcx::mk` / `intern_list` (a span costs about as much as a lookup, so that run is for proportions only). "excl" is a
span's own time, summed over workers; the exclusive times add up to the workers' wall time (busy plus waiting). One
profiled run each, under load from other agents; the profile itself adds about 10%.

| span (excl ms, summed) | before | after | notes |
| --- | ---: | ---: | --- |
| wait for records | 109 | 188 | the GPU's round trips; grows as the CPU work shrinks (window 12 is still best: 6 and 24 are slower) |
| solver `drive` (63.3k solved roots) | 139 | 107 | T3 proper; 139k more roots are root-cache hits |
| typed results (`Chk::typed`) | 163 | 75 | was 41 ms of `Body` clones (now moved in by `finish_typed`) and 76 of per-node resolve |
| `gen_all` | 104 | 64 | node variables (`Tcx::infer` now indexes a table instead of hashing) |
| submit slot (variables, binding modes, items, type delta) | 47 | 43 | per round and chunk |
| round end (`Stepper::end`'s own time: applying records) | 52 | 39 | |
| method probe (incl. autoderef and solver calls: 72) | 68 | 33 | each probe tested `ECHK_DEBUG` with `env::var_os` |
| `inst_sig` | 50 | 30 | substitution: `fold` no longer allocates per call |
| unify drain (CPU, kernel-shaped) | 35 | 29 | |
| flat AST, node upload | 29, 19 | 25, 10 | |
| solver: key + root cache, canonicalize, opaque env | 26, 11, 5 | 21, 5, 2 | repeated roots now hit a cache keyed by the raw arguments |
| export delta, verdicts | 23, 4 | 20, 7 | |
| fire method / oblig / call / pathrel (own time) | 54 / 104 / 17 / 15 | 20 / 13 / 12 / 10 | `fire_oblig` read `ECHK_OBL` twice per attempt (127k attempts) |
| `register_preds` | 23 | 18 | |
| `Chk::new` (setup), param env, scope traits | 33, 8, 6 | 8, 10, 5 | `Chk::new` read `ECHK_DEBUG` per body |
| everything else | ~60 | ~45 | |
| **total** (busy + wait) | **1,262** | **864** | interning: 2.70M `mk` (352k new) before, 0.83M after; 0.79-0.89M lists (164k new) |

Without the profile (medians of 5 alternating runs under load): check stage 210 -> 140 ms on 8 threads (workers busy
975 -> 675 ms summed) and 160 -> 109 ms on 18 threads (busy 1,670 -> 857 ms). What changed, all with byte-identical
outputs (the 30 M1 binaries and the std hello binary, against the old binary and CPU path against GPU path):

- `ECHK_*` debug switches are read once per process (`concorde_check::dbg`), not with `env::var_os` per attempt
  (a global lock and a scan of the environment each time; about 120 ms summed).
- `Tcx::fold` (substitution, canonicalization, resolution) keeps its frames, kids and memo in reusable buffers
  instead of allocating a map and two vectors per node; `Tcx::resolve` of a variable bound to a closed type skips the
  fold; `Tcx::infer` finds a variable's type by index.
- Root goals are also cached by their raw arguments (`Solver::raw`: up to 4 arguments plus op, def and env), so the
  139k repeated roots skip the opaque env, canonicalization and key interning. Valid because those are functions of
  the arguments and finished root nodes stay cached; `check --sweep` (2..31 threads against 1) and `check --lockstep`
  still find 0 differing bodies.
- Typed results no longer clone every `Body`: `part_of` leaves `body` empty and `finish_typed` moves the bodies in.

Tried and dropped: a per-worker memo of method probes on closed receivers (keyed by receiver, name, env and the
body's traits in scope, replaying the probe's fresh variables). It hit 36% of probes and saved about 10 ms summed of
probe time, which the memo's own cost ate: no measurable change end to end. `inst_sig` results are not cacheable as
they are: their arguments are fresh inference variables at every call site.

What is left, as a guide for the GPU work: no CPU category dominates any more. The largest are the GPU round trips
(188), T3 `drive` (107; `Deref::Target` is only 8 of it, see below), typed results (75: per-node resolve, normalize and
closure completion, interning) and `gen_all` (64). Interning is about 1.6M calls, roughly 50 ms summed.

The selection profile of 2026-12-09 (10,724 bodies, one thread, before any of this) measured the root goals: 57,828
calls over 501 distinct (entry point, def) pairs, `project Deref::Target` 39.2%, then `eval ExactSizeIterator` 3.7%,
`select Allocator` 3.6%, `eval Iterator` 3.5%; per root goal that missed the root cache, steps p99 27 (max 229),
queue depth p99 10 (max 112), goals created p99 17 (max 149).

### The CPU check's machinery, measured and trimmed (2026-12-12, agent "checkfast")

Std hello's 54,149 bodies (1.56M nodes, 878 chunks), timed alone with `CONCORDE_CHECK_REPEAT` (the driver checks copies
of the prepared bodies N times before the real check and prints wall, process CPU time and a hash of every typed
result, verdict and the interner: `docs/SPEED.md`, "How to measure"). Rule-free changes only: the hash
(`bc85cd41eb2f0d41`), the `CONCORDE_BODY_HASH` hashes of the real build and the std hello executable are those of main.

**Where one thread's time goes** (before; chunk-level timers, no per-item spans, load 9-14): setup (`Chk::new`) 16 ms,
generation 42-55, phase-0 rounds 193-206, phases 1-2 5, captures 4, typed results 57, verdicts 4, export 20 (of
about 360); beside them the import 8.6 and the finishing 12. Inside phase 0: 677k item attempts that finish (about
110 ms, the solver about 80 of it), 576k that wait (about 10 ms: re-attempting stuck items is cheap, rounds driven by
variable bindings would not pay), drains 24 ms. The solver on one thread: 251k root calls, 60.3k driven (the rest hit
the root cache), 146k goal nodes, 217k steps in 46-52 ms; the first step of a trait goal (64.6k, candidate assembly:
env clauses about 6 ms, 170k impl candidates about 8 ms) is the largest part.

- The profile's per-item spans (`CONCORDE_CHECK_PROF=1`) cost about 40 ns each: the "round loop" own time (31 ms) and
  much of the fires' own times are the profiler. Per-chunk spans (`gen_all`, typed results, export) are reliable.
- Allocation is cheap (the process allocator's per-thread free lists): no allocation per node's children saved 3.5
  ms of generation; root-cache answers kept by value with inline variables (no node read, no vector per hit) saved
  nothing measurable and were dropped.
- The wall is the work over the threads: the 16 workers end within 0.8 ms of each other; chunks of 4,000 nodes / 64
  bodies are still best (2,000/32, 8,000/128, 16,000/256 slower); the workers' QoS class (default, user-initiated,
  user-interactive) changes nothing. Summed CPU grows with the thread count (about 360 ms on 1 thread, 419 on 4, 455
  on 8, 485 on 12, 492 on 16 at load 6; core speeds and shared caches), and only 8k more roots are driven and 182k
  more types interned on 16 workers than on one.

**What changed** (each a commit; one-thread figures):

| change | where | effect |
| --- | --- | --- |
| a node's children without a `Vec` (`Body::kid_list`) | generation, every fire | `gen_all` 40.1 -> 36.5 ms |
| the export's memo in dense per-thread tables, lists in one word vector (`merge`) | export | 19.6 -> 13.0 ms |
| typed results: each variable resolved once (`VarRes`), closure completion only for types holding the chunk's closures (`Completer`), verdicts decided as node types are made, maps moved | `typed.rs` | typed + verdicts 55.7 -> 40.5 ms |
| the method probe takes `fire_method`'s autoderef chain | `probe.rs` | root goals 225.7k -> 198.3k |
| obligations and projections resolve their inputs once | `fire.rs` | about 0.7 ms |
| env clauses of other traits skipped before their types are read | `solve_cpu/assemble.rs` | trait first steps 23.2 -> 20.3 ms |

Interleaved medians (main against the branch, load 9-11): the check alone on 16 threads 32.86 -> 30.29 ms wall (40
runs each; CPU summed 493 -> 454 ms), on one thread 398.6 -> 356.2 ms (18 runs each); the real build's check stage
34.80 -> 32.26 ms (15 builds each; all but one waited for another process's GPU lock in the front). The typed results'
memo was the largest step: `resolve` per node walked each node's variable chain and folded the same bound type again
for every node bound to it.

**What is left** is still flat: the solver (about 80 ms of one thread's 330), drains 24, generation 37-45, typed results
40, export 13, setup 16, import and finishing 20. Next candidates, none built: an index of each env's clauses by trait
(the env loop, about 6 ms); the export fused into the typed results (one pass over the ids instead of two, but the
delta's order and so the interner's ids change); the base interner's maps shared read-only by the workers instead of
copied (each worker's tables are 6 MB and more, which may be part of the 35% more CPU on 16 threads; not measured).

### T4 on the GPU: the hybrid round loop (`concorde_check::gpu`)

The CPU checker stays the authority; the GPU takes the parts of each round that are pure table work, and the result
must be identical to `exec::run`'s, body for body.

- **What a round does.** (1) Drain the chunk's equality stack. (2) Decide every live item against the round's
  snapshot (variables after the drain): a kernel thread per item runs the item rule and writes a fixed-size record
  (`gpu::out`): a verdict `DONE`, `WAIT` or `CPU`, and the side effects the CPU rule would have had (at most 8
  equalities, 8 binding-mode writes, 8 adjustments of one node, the `coerce_to` / `never_to` / pattern-peel facts, a
  mismatch count). (3) The host walks the items in order: it applies `DONE`/`WAIT` records and calls `Chk::fire` for
  `CPU` items, so the equality stack, the maps and the fresh variable numbering come out in the CPU's order. (4) Drain,
  normalize the deferred alias pairs on the CPU (solver), drain. Rounds are capped at `MAX_ROUNDS` like the CPU's.
- **What the kernels decide.** Everything that only reads the type table, the variable table and the AST: literals
  in casts, blocks without a tail, builtin derefs, scalar unary and binary operators, array/slice indexing with an
  integer index, `?` on `Option`/`Result`, tuple fields and struct fields reached through `&`/`&mut`/`Box` whose type is
  closed or a bare parameter, coercion sites that are unifications, reborrows, `&[T; N]` to `&[T]`, pointer
  weakening, never-to-any and `Box<T>` to `Box<dyn ..>`, and every pattern that needs no fresh variables. For the
  solver kinds (method, call, obligation, projection) the kernel decides the `WAIT` (inputs still unknown), which is
  most of their attempts. `CPU` means the CPU rule would intern a type (`&x` bindings, substituted signatures, fresh
  variables), ask T3 (operator traits, overloaded deref, method probes, `Fn*` calls), or report.
- **The drain** is `Infer::drain` in kernel shape: one thread per chunk pops the chunk's stack in the CPU's order
  (equal ivar tables, not just equivalent ones) and logs its bindings, which the host replays into `Infer::ivar`.
- **One cross-item effect.** A pattern item writes its sub-patterns' binding modes immediately and a later
  sub-pattern item reads them in the same round (Gauss-Seidel, not Jacobi). The host re-decides a pattern item with
  the twin rule when its mode changed during the round (4.4k of 73k pattern attempts).
- **Twin first (rule 0).** `gpu::rules`, `gpu::rules_pat` and `gpu::unify` are the kernels written as Rust over
  flat arrays, one function per `Chk::fire_*` with the same name and order of tests, every loop bounded. Over the
  10,724-body selection the twin checker's results equal `exec::run`'s for every body on one thread
  (`check --twin`; `tests/gpu_twin.rs` on core). The kernels decide 80.1% of the 334k item attempts (86.6k
  `DONE`, 181k `WAIT`); 66.5k go to the CPU path (method 20.1k, oblig 18.2k, call 11.4k, proj 6.9k, pathrel 3.8k,
  field 3.1k, the rest under 1k each). Measured maxima per thread: 90 loop iterations per item, a variable chain of
  13, 1,739 drain steps and stack entries per chunk and drain, occurs-check stack 11, 5,513 variables per chunk, 1,412
  live items per chunk and round.
- **On the GPU** (`gpu::metal`, `shaders/check_*.metal`): `chk_fire`, `chk_fire_field` and `chk_fire_pat` (the
  item rules split three ways so each library compiles cold in under a second: 600, 161 and 278 ms) run back to back
  over one item list; `chk_drain` is the drain. A drain that sets a status word (fuel 65,536 steps, a full stack,
  occurs or deferred buffer, an out-of-range read) is redone on the CPU twin from the state before the dispatch;
  none was. Over the 10,724-body selection the GPU checker's results equal `exec::run`'s for every body, and with
  verification on, all 334,161 item records and 1,784 drains equal the twin's (`check --gpu`; `tests/gpu_twin.rs`
  with `CONCORDE_CHECK_GPU=1` on core). First runs: 2 bodies, then 29, then all, with `CONCORDE_GPU_MAX_MS=100`.
- **Measured, one chunk at a time (`gpu::run`, the first version):** 4,029 command buffers, 467-783 ms of GPU time,
  of which 401-669 ms are drains (346k unify steps: 1.2-1.9 us per step on one GPU thread, against about 16 ns on a
  CPU core) and 66-114 ms the item kernels (2,268 dispatches of 30-50 us, mostly launch cost); 1.4-1.8 s wall against
  255-267 ms for `exec::run` on one thread. A serial drain on a GPU thread and a round trip per chunk and round are
  both losses; `gpu::lockstep` fixes both.

### The check stage on the GPU (`gpu::lockstep`; off by default again since the M2 merge, `CONCORDE_CHECK_GPU=1`)

`run_typed_gpu` is `exec::run_typed` with every chunk's rounds split at the GPU; the driver uses it with
`CONCORDE_CHECK_GPU=1` (and falls back to `run_typed` when no GPU context can be made). It was the default from
2026-12-10 until the M2 typing rules landed on the CPU only (lead's decision, 2026-12-10).

- **Equality after M2 (2026-12-10).** The M2 rules (ambiguous answers' bindings applied, operators with several impls
  keeping their obligation, waits on a stuck autoderef chain, closure returns, const variables and const arguments,
  `Self` constructors, diverging-variable fallback) changed `Infer::drain`, `Chk::run`'s phases and the rules of seven
  item kinds, so the GPU path had drifted (std hello 93.6% clean against 97.5%). Restored, as a first safe step:
  `Stepper` calls the same `Chk::fallback` and `Chk::settle_consts` as `Chk::run`; the lockstep and twin backends drain
  with `Infer::drain` itself (the kernel-shaped `unify::drain` / `chk_drain` predate const variables; the one-chunk
  Metal backend keeps its GPU drain only for chunks without const variables); and the records of the kinds whose rule
  changed (`driver::STALE`: coerce, obligation, path-relative, method, index, binary and assignment operators) are
  ignored, the CPU rule fires instead. Check: std hello, the 30 M1 and the 16 building M2 programs byte-identical
  between the CPU and the GPU path; `check --lockstep`, `--sweep` and `--twin` 0 bodies differ; `tests/gpu_twin.rs`
  passes. Then the port: of the seven kinds only coercions changed where the kernels decide (a never-to-any into an
  unknown target now records a diverging variable: CPU; an unknown target waits only when the source could coerce:
  `may_coerce`; `&?X` to `&dyn`/`&[T]` waits in phase 0), now in `rules::fire_coerce` and `check_rules.metal`; the
  others changed only past the points where the kernels answer (method and obligation `WAIT`s come first, index and
  operator `DONE`s never reach the new waits and trait paths, path-relative items always go to the CPU). `STALE` is
  empty again. Twin: `check --twin` 0 bodies differ; GPU at `CONCORDE_GPU_MAX_MS=100` on 2 and 30 bodies, then the
  selection (316,223 records) and the std build (1,399,429 records), 0 differ from the twin; std hello, M1 and M2
  byte-identical between the paths. The drain stays `Infer::drain` (its twin `unify::drain` lacks const variables).
- **GPU path against CPU path after M2 (measured 2026-12-10, std hello, 8 threads, medians of 6 alternating runs, the
  GPU 92-100% busy with other processes).** CPU path (`run_typed`, the default) 121 ms; GPU path 257 ms at depth 2 and
  278 at depth 1. Without the GPU wait it would still not win: its workers are busy 923 ms summed, more than the CPU
  path's whole check (98 ms x 8, about 790 ms). The lockstep's own CPU work (flat AST, node tables, slot copies,
  applying records, the extra round structure) costs more than the item decisions the kernels take over, which are
  mostly `WAIT`s, cheap on the CPU. So the GPU path stays off by default and the two approved steps below stay paused:
  neither can make it beat 120 ms while that overhead stands. What would: deciding whole rounds on the GPU without a
  per-round host apply, or moving the solver-bound CPU fires (method, obligation, call) instead of the cheap ones.

- **Workers and slots.** Each CPU worker owns a solver and keeps up to `2 * window` chunks in flight (window 12,
  `CONCORDE_CHECK_GPU_WINDOW`) in two groups; a chunk stays on its worker (its types are in that worker's interner)
  and new chunks go to whichever worker has room. `driver::Stepper` is `Chk::run`'s rounds and fallback phases as a
  state machine: `begin` drains (on the CPU) and lists the live items, `end` applies the records in item order with
  the CPU fires and drains. A group's round: `begin` for each of its chunks, then the items, variables and binding
  modes go into the worker's slot for that group (plus the worker's new types since the slot's last submission),
  which is submitted; the worker serves its other group meanwhile, then `end`s this one. The solver is swapped into
  a chunk's checker while the worker serves it (`Solver::stand_in` holds the place).
- **The GPU thread** (the caller's) puts every submission that is ready into one command buffer (at most 2^20
  items): the three item kernels, per slot. Up to two buffers are in flight (`CommandBatch::commit_notify`, see
  "Status of the approved steps" below): a submission that arrives while one runs goes into the next at once, and the
  buffers' completion handlers wake the thread, which retires them in commit order. Node tables (flat AST, node types,
  pattern types) are written once per chunk into whole-build buffers at the chunk's node offset; binding modes are
  rewritten each round.
- **Drains stay on the CPU** (not built on the GPU per body, deliberately). Every drain sits on a round's dependency
  chain (before the items are decided, and after the CPU fires), so a GPU drain adds a round trip per drain, 2-3 per
  round, against a CPU cost of about 16 ns per unify step: 346k steps on the selection, roughly 5x that over the
  whole build, so about 27 ms of CPU time, 3-4 ms of wall on 8 threads, is all a GPU drain could save. Whether
  inference variables ever cross bodies of a chunk (the precondition for one GPU thread per body) is unverified.
- **Equality.** Answers do not depend on solver history (`check --sweep`), so checking a chunk on any worker, in any
  interleaving, gives `run_typed`'s results. On the 10,724-body selection the typed results, the verdicts and the
  merged interner equal `run_typed`'s (`check --lockstep`; `tests/gpu_twin.rs` on core); over the whole std build,
  all 1,433,004 item records equal the twin's (`CONCORDE_CHECK_GPU_VERIFY=1`), and the std hello binary and the 30 M1
  binaries are byte-identical to the CPU path's.
- **Measured** (std hello scoreboard, all 52,988 bodies, medians of 5, under load from other agents): check stage
  188 ms against 224 for the CPU path on 8 threads, 168 against 233 on 18 (another set, heavier load: 202 / 266 and
  171 / 265). About 30-85 ms of GPU time in 130-450 command buffers (1.43M item records); workers wait for records
  50-200 ms summed on 8 threads. After the CPU overhead cuts of 2026-12-10 ("Check-stage profile" above): 140 ms on
  8 threads and 109 ms on 18 (the old binary: 210 and 160 in the same alternating runs). GPU setup 2-3 ms with the libraries built (they are prewarmed on the boot threads
  from the driver's start; a cold build takes about 140 ms).
- **Faults.** A solver panic poisons the worker's interner, which its other chunks share: all its chunks in flight
  are checked again on the CPU path and the worker starts over. A GPU error moves every later round to the twin
  (complete results, `GpuStats::error`).

- **Solver history (fixed 2026-12-10).** Results used to depend on which chunks a worker's solver saw first
  (`core::iter::adapters::map_windows::{impl#6}::next` on 2, 6, 7, 9, 17 or 31 threads), and some chunks panicked in
  `Tcx::const_flags`. One cause: the solver instantiates an impl's parameters with type variables, const parameters
  included, and `subst` put that variable's type id into an array's length slot, where it was read as a const list id
  (whatever list sat at that pool offset of the worker's interner, so the outcome depended on the interner's history).
  Now a const parameter takes the const its impl header matched, and a type in a const position becomes the error
  const (`Tcx::error_const`). `check --sweep` compares `exec::run` on 2..31 threads against 1 thread: 0 bodies differ.
- **Items inside bodies (fixed 2026-12-10).** The remaining `Tcx::kind` / `const_flags` panics (6 bodies per std build,
  each poisoning its worker: 48-72 chunks redone on the CPU) came from walking a def's *def* parents for its generics
  and where-clauses: an `fn` declared inside a method of `impl<T, const N: usize> Mask<T, N>` took the impl's const
  parameter `N` (index 1) for its own `U` (index 1), so `U: FixEndianness` became a trait goal whose self type was a
  const. Every such walk now goes up `World::generics_parent` (which stops at a module and at a body owner; the
  "prog" work landed the same rule independently, and the merge kept its function): the solver's param envs, the envs
  ahead of time, `is_const_arg`, `register_preds`, closure and synthetic identity arguments, bound traits and
  type-relative paths. 0 solver panics on the std build and the selection; oracle 98.61% -> 98.63% exact, semantic
  794 -> 770 (before the merge).

### Rules changed since the lockstep kernels (M3, "prog", 2026-12-10)

Typing-rule changes made on the CPU path after gpucheck's M2 port (346030f), for the kernels to follow. Each names the
CPU function; "solver" items are `solve_cpu` only (T3 is not on the GPU) and need no kernel port, but they change the
answers the item rules see.

1. **The implemented trait is in scope inside a trait impl** (rustc's `current_trait_ref`): `Chk::new` adds
   `World::trait_of_impl(generics_parent(def))` to the body's `scope_traits` (`round.rs`). `kind.fmt(f)` in
   `impl fmt::Display for io::Error` is `Display::fmt` with only `fmt` imported. If the kernels read the body's trait
   list from `BodyInfo`, nothing else changes.
2. **An overloaded call peels boxes like references** (`fire_call.rs`, `overloaded_call`): the callee `Box<F>` is
   tried as `F` (rustc calls `<Box<F> as Fn*>`, which forwards; whether that impl applies and what the inputs are is
   decided by its nested `F: Fn*<Args>`, which a selection does not evaluate).
3. **A coercion `&?X -> &T` waits in phase 0 whenever the target pointee is known** (`fire_basic.rs`, `fire_coerce`;
   was: only `&dyn Trait` / `&[T]` targets). A match binding coerced before its scrutinee was known became the target
   type (`f(&s)` with `s: CString` against `&CStr`). Kernel: `rules::fire_coerce`, `check_rules.metal`.
4. **`c".."` literals are `&'static CStr`** (`genr_ctl.rs`, `gen_lit`; was unsupported).
5. Solver: **an object candidate binds the goal's variables** (`step_trait.rs`, `lone`): `dyn Fn(&CStr) -> R:
   Fn<(?A,)>` gives `?A = &CStr`, so the arguments of a call through `&dyn Fn` coerce to the object's inputs.
6. Solver: **`Unsize` to `dyn` also requires the object's projection bounds** (`builtin.rs`): a closure unsized to
   `&dyn Fn(A) -> R` gets `R` as its return type through `<C as FnOnce<A>>::Output == R`.
7. Solver: **an auto trait holds for a type parameter only through a where-clause** (`step_trait.rs`; was assumed
   for every type). Specialization on `T: FreezeMarker` (blanket over `T: Freeze`) now orders the two
   `UnstableSmallSortTypeImpl` impls.
8. Tables: **field types whose array lengths are const expressions** (`TypeId`, `pthread_mutex_t`) carry
   `[UNEVAL, field, 0, 3 | ARRAY_LEN << 2]` like signature lengths, for fields of non-generic ADTs
   (`prep/synth.rs`, `anon_array_lens`; the sites are prepared and checked with the signature consts).
9. Solver: **of two unified variables of one class, the younger binds to the older** (`unify.rs`, `run_fuel`; was:
   the left one). A candidate's parameters are numbered after the goal's variables, so an impl parameter only a
   where-clause determines binds to the goal's variable instead of the other way round, and the answer reports it:
   `B` of `impl<B, I, F: FnMut(I::Item) -> B> Iterator for Map<I, F>` against a closure whose return type is still
   unknown (`.map(|p| p.parse().unwrap()).collect()`) was left unbound, the evaluation `Err(Unbound)` and the method
   probe found no `collect`.
10. **A struct literal's `..base` is its last child whenever `F_HAS_BASE` is set, a path too** (`gen_misc.rs`,
   `gen_struct`; capture analysis `capture_expr.rs`, `struct_expr`): the base's type unifies with the literal's. Every
   `E_PATH` child was taken for the struct's path, so `S { left: root, ..split }` left `split` out (the lowering copied
   nothing from it either: BTreeMap's root split pushed an edge of height 0). Kernel: `rules::gen` for `E_STRUCT`.
11. **A value path with two type-relative segments** (`Self::Int::ZERO`, `fire_path.rs`, `pathrel`): the first is an
   associated type of the prefix (`qpath.rs`, `assoc_ty_on`: the bound providing it, as for `T::Assoc` in types), the
   second is looked up on that type like a one-segment path (was unsupported).
12. **A type-relative path in a pattern** (`Self::EXPONENT_MASK` in `f64::classify`, `fire_pat.rs`): typed and recorded
   in `callee` by the same `pathrel` as the expression, its type unified with the matched type (was unsupported; the
   lowering takes the def from `callee` when the path has type-relative segments).
13. **An associated type path whose arguments are known is normalized when it is lowered** (`qpath.rs`,
   `assoc_alias`; was always a variable plus a queued projection): one on a type parameter stays the rigid alias. The
   variable of `<Self as SpecFromIter<T, I::IntoIter>>::from_iter` was bound by the trait selection first, through the
   specializing `impl SpecFromIter<T, IntoIter<T>>`, so every `collect()` into a `Vec` took the `vec::IntoIter` path.
   Oracle: `vec::{impl#17}::from_iter` now matches; `FloatExt::integer_decode` (unsupported before rule 11) is now
   compared and shows 13 semantic mismatches of an older gap: `<<Self as Float>::Int as BitAnd>::Output` is not
   normalized through the associated type's own bounds (`type Int: Integer`), which rustc does.
14. **A projection's answer is normalized in turn** (`fire_basic.rs`, `fire_proj`): the projections inside the term
   become variables with pending projections (`<Zip<A, B> as Iterator>::Item` is `(A::Item, B::Item)`, each
   normalized once its iterator is known); a rigid answer (the alias itself) is kept. Items of `iter::zip` behind a
   tuple pattern got the unnormalized `A::Item` (bignum's `(*a).carrying_add(*b, c)` found no method).
15. **A variable is never bound to a projection that has inference variables** (`fire.rs`, `solve_trait`, through
   `sig.rs`, `norm_open_aliases`): the bindings a selection or evaluation reports get such projections replaced by
   variables with pending projections, like a signature's. Evaluating `Map<Zip<?A, ?B>, F>: Iterator` bound the
   closure's parameter to `(<?A as Iterator>::Item, ..)`; a method probe on that type took it for a rigid alias and
   picked `<<?A as Iterator>::Item as Clone>::clone` by autoref (`Vec::spec_extend_from_within`'s `src.clone()` gave
   `&T` instead of `T`).
16. **A closure with an unannotated parameter given to a constructor waits for the field type** (`fire_call.rs`,
   `fire_call`: the argument's coercion gets `c = 1`, like a closure body's): `Some(|ptr| drop_in_place(ptr.cast::<T>()))`
   against `Option<unsafe fn(*mut u8)>` becomes a fn pointer with known inputs (rustc's expectation through the
   constructor's output). It unified at once, making the field type the closure, and `ptr.cast` found no method
   (hashbrown's `reserve_rehash`). Only constructors, only closures with a parameter to deduce: a generic fn's closure
   argument still unifies at once, so its `F: Fn*` bounds deduce the signature, and `AssertUnwindSafe(|| ..)` keeps
   its return type from `catch_unwind`'s bound.
17. **Reference coercions to `&?T`: the first decides `?T` at once, one with a source that derefs may wait**
   (`fire_basic.rs`, `fire_coerce`; `fire_call.rs`, `shared_pointee`). A coercion whose target pointee is still a
   variable unifies with `unify_now` instead of a queued equality, so the next sites of the round see `?T`, as rustc
   checks arguments in order (the queue drains last-in first, so the last argument used to win). When the input is
   `&?T` / `&mut ?T` with `?T` in another input too (`c = 2`), and the source pointee derefs (a reference, a box, a
   `Deref` impl), it waits in phase 0 for the others: in `mem::swap(this, &mut guard)` the table decides `?T` and the
   guard derefs to it (`T` was the guard: `swap` wrote 48 bytes over a 32-byte table), and in
   `mem::replace(&mut self.borrow_mut(), t)` `t` decides it (rustc gets it from the expected output, which this
   checker does not propagate). Oracle: semantic mismatches 512 to 477; `CStr::clone_into` turns from a mismatch
   into unsupported (`mem::replace(&mut target.inner, Box::new([0]))`: the second argument decides `?T` first, where
   rustc's first argument does).
18. Solver: **a where-clause does not match a goal through a projection against a type parameter, or two
   projections of different items on type parameters** (`unify.rs`, `clause_matches`, used by `assemble` for trait
   candidates and `step_proj` for projection clauses; was: every alias pair the unification left counted as equal).
   The clause `<<I as IntoIterator>::IntoIter as Iterator>::Item == <I as IntoIterator>::Item`, elaborated from
   `I: IntoIterator`, answered `<Self as Iterator>::Item` with `I::Item` (`Iterator::cmp`'s closure kept variables,
   `cmp_by` and `eq` typed `X` as `I::Item`), and `<I as IntoIterator>::IntoIter: Iterator` made `Self::Item: Iterator`
   hold (`x.cmp(&y)` on items picked `Iterator::cmp`). A projection against any other type still matches, since the
   clauses are not normalized (`<Iter<'a, T> as Iterator>::Item` in an impl's where-clause is `&'a T`). Oracle:
   semantic mismatches 477 to 430.
19. **`Box<?T>` to `Box<dyn ..>` waits for `?T` in phase 0** (`fire_basic.rs`, `fire_coerce`): the unsizing used to be
   recorded at once and the object never gave the closure behind `?T` its signature
   (`Box::new(move |x| n + x)` as `Box<dyn FnOnce(i32) -> i32>` left `x` unknown).
20. **`Box<[T; N]>` to `Box<[T]>` is an unsizing coercion, and `Box<?T>` to `Box<[U]>` / `Box<str>` waits for `?T`**
   (`fire_basic.rs`, `fire_coerce`, `is_array_unsize_adt` and `waits_for_unsize_source`; was: only `dyn` targets
   counted, so `let c: Box<[D]> = Box::new([a, b])` unified `Box::new`'s `T` with `[D]` or recorded no unsizing, and
   the box's length was whatever the second word held). The element types unify, the other arguments too.
21. **A type-relative path's trait candidates get const variables for const parameters** (`fire_path.rs`,
   `pathrel_on`; was: a type variable): `Self::spec_eq(a, b)` in `impl<T, U, const N: usize> SpecArrayEq<U, N> for T`
   found no item (`[u8; N] != [u8; N]` called a stub).

Since the M4 sweep ("prog", 2026-12-11):

22. **Unsizing coercions of user structs** (`fire_basic.rs`, `fire_coerce`, through `unsize.rs`): `&S<A16>` to
   `&S<dyn Tr>`, `Box<S<[T; N]>>` to `Box<S<[T]>>`, nested (`S<S<dyn Tr>>`): the same struct on both sides whose last
   fields' types unsize (a `dyn` from a non-`dyn`, a slice from an array, or again such a struct). The arguments outside
   the tail unify, an array tail's element type unifies with the slice's; the adjustments are deref, borrow, unsize
   (behind a box: unsize). The coercion waits in phase 0 while the source's struct tail is a variable and the target's
   is unsized (a struct literal's fields are typed after its borrow meets the target). Was: heads compatible, so the
   two unified, `S<?T>` became `S<dyn Tr>`, the field's own coercion failed silently, and the lowering read a thin
   pointer as a fat one.
23. **A source with inference variables unsized to `dyn Trait` gets `source: Trait` as an obligation** (`unsize.rs`,
   `unsize_hint`; rustc's `Unsize` selection registers it): `&Bar([1, 2])` as `&Bar<dyn Foo>` with only
   `impl Foo for [u8; 2]` makes the literals `u8` (was the fallback `i32`, whose vtable had no methods).
24. Solver: **`dyn Send` (auto traits only, no principal) has no object candidates, and `T: Unsize<dyn Send>` no
   principal obligation** (`assemble.rs`, `object_traits`; `builtin.rs`): both read the predicates of def `u32::MAX`
   (the drop glue of `RcInner<dyn Send>` panicked the lowerer).
25. **A unit variant through a type-relative path is recorded in `callee` like a tuple variant** (`fire_path.rs`,
   `pathrel_on`): the lowering finds the variant of `Self::Absolute` / `Alias::A` there (it stubbed `ProgramKind::new`,
   so every `Command::new`).
26. **Patterns through `Self` and aliases** (`fire_pat.rs`): `Self::B(n)` and `Alias::S { .. }` (a type-relative path
   in a tuple-struct or struct pattern) resolve the variant with `pathrel` on the path child, record it there in
   `callee`, and unify the matched type with the prefix's ADT (`AlwaysBreak::Break(b)` with
   `type AlwaysBreak<B> = ControlFlow<B, Infallible>`); `Self { x, .. }` and `Self(a, _)` in an impl of a struct
   (`SELF_TY_ALIAS` / `SELF_CTOR`, no segments after) name the impl's struct with fresh arguments, also recorded in
   `callee`. All were unsupported ("pattern path"). Oracle: 5 bodies more compared.
27. **A field access skips fields not visible at the site, and `.0` names only fields of tuple structs**
   (`fire_ops.rs`, `fire_field`; `Facts::field_vis`, the module each non-public field is restricted to, from the
   resolver's visibilities): the autoderef goes on past them, as rustc's does. `g.1` on a `DropGuard<(usize, &mut
   Vec<u8>), F>` (named private fields `inner`, `f`) took the guard's second field (`alloc::io::append_to_string`,
   so every `read_to_string`, was a stub), and `boxed.0` on a `Box<Tuple>` took the box's `Unique`. Kernel:
   `chk_fire_field` (it needs the visibility table).
28. **Captures: an array receiver's deref pseudo-step and unsize keep the place** (`capture_use.rs`, `cat`,
   `walk_adjust`): `fds.as_mut_ptr()` in a closure (adjustments deref, unsize, borrow mut) borrows `fds` mutably. The
   deref ended the place (nothing captured: "unbound local" in the lowering), then the unsize consumed it (a copy of
   a non-`Copy` array moved into the closure: `read_output`'s `poll` wrote the copy and the loop never ended).
29. **A struct literal's shorthand field may name an item** (`gen_misc.rs`, `gen_struct`): `Ops { decode_error_kind,
   .. }` with a fn item (or a const or static) is typed like the path (`gen_path` on the field node, whose type is
   then the item's) and coerced to the field type at the node (a fn item reifies). Was unsupported, which stubbed
   `io::Error::from_raw_os_error`'s `FUNCTIONS` (every OS error).
30. **With an expected tuple type, every element is a coercion site** (`genr.rs`, `E_TUPLE`; was: borrow elements
   only), literals excepted: `(argc as isize, argv.cast())` against `(isize, *const *const c_char)` coerces
   `*mut ?U` to `*const *const c_char`, so `?U` is decided (it was left unbound: `<*mut T>::cast` stubbed in
   `env::args`, every program that reads its arguments). An element that may coerce waits for its target in phase 0;
   others unify at once.

Body-local results (2026-12-12, agent "gpucheck"; the lead's decision: rustc checks every body on its own, so a
result that depends on its chunk-mates deviates from rustc, and the mismatches that showed up were treated as bugs):

31. **Every queued equality belongs to the body that queued it; `unify_now` drains only its own body's** (`infer.rs`:
   `Infer::push`, `eq_body`, `unify_in`, `drain_own`; `cur_body` is set by `Chk::fire` and generation). A full drain is
   unchanged. With this alone, every body checked as a chunk of its own equals the 64-body chunks (`check --per-body`:
   0 of 10,724 differ), and the oracle is the one-body-per-chunk one (99.18% / 430). Rules 32-34 fix what leaned on a
   chunk-mate's early drain.
32. **A coercion with a known source and an unknown target drains its body's queue before taking the source's type**
   (`fire_basic.rs`, `fire_coerce`, then decides again if the target became known): rustc has unified everything
   checked before the site, so the expected type is there (`Ok(&[])` against `io::Result<&[u8]>` unsizes, `Some(&self)`
   into an `Option<&Path>` field derefs, `LazyCell::new(T::default)` against `LazyCell<T, fn() -> T>` reifies). Only
   at that unification: draining before every coercion lost a cast target (`join_generic_copy`'s closure; M3's
   `s03_strings` and `s06_generics` trapped).
33. **A block without a tail whose type is unknown waits for its own item before coercing to a known plain target**
   (`fire_coerce`): it is `!` or `()`, and `!` coerces to anything. It used to unify with the target (an `if` without
   `else` made its `{ return x; }` block `()`), and only the drain's last-in-first-out order let the block's own `!`
   win. Never-vs-unit mismatches 205 -> 89.
34. **An argument whose input is a variable an earlier input also holds waits for it in phase 0 when its source may
   coerce** (`fire_call.rs`, `decided_earlier`, `c = 3`): rustc checks arguments in order, so in
   `mem::replace(&mut target.inner, Box::new([0]))` the first decides `T = Box<[u8]>` and the box unsizes (`CStr::
   clone_into`, unsupported before, is compared now).
35. **Typed results do not depend on the chunk either** (`merge.rs`): variables left in a result are exported as the
   body's own, numbered by first appearance (node variables were chunk-relative); a body's closures that its result
   does not list (it gave up) are numbered right after its listed ones (they were numbered at the chunk's end); and the
   import goes body by body (a body's lists that no type holds went in at the chunk's end). Std hello: the type-check
   hashes (interner, pool, typed results) and the executable are identical for 64, 16 and 1 bodies per chunk, a
   1,000-node cap, and the lockstep path (`CONCORDE_CHECK_CHUNK=nodes,bodies`).
36. **A raw pointer unsizing waits for its source** (`fire_basic.rs`, `fire_coerce`, agent unwind 2026-12-12): `*mut T`
   to `*mut dyn Trait` and `*const [T; N]` to `*const [T]` are unsize coercions (they were unified), and in phase 0 one
   with an unknown source waits for it, as the reference-to-reference case does. `Box::into_raw(Box::new(s))` against
   `*mut (dyn Any + Send)` (std's `FormatStringPayload::take_box`, every formatted panic payload) made `Box::new`'s `T`
   the object type.
37. **Lifetime bounds in body types are skipped** (`genr.rs`): `dyn FnOnce() + Send + '_` in a turbofish
   (`thread::spawn_unchecked`'s transmute) made the body unsupported, and thread spawning a stub.
38. **A type alias of a concrete projection is normalized** (`lower_ty.rs`): `type MachNlist = <Mach as
   MachHeader>::Nlist` as a closure parameter's type left the projection, and a method call on the parameter found
   nothing (backtrace's Mach-O reader). One on a type parameter stays rigid.

   Oracle after 36-38: 10,694 compared (10 more: fewer unsupported), 99.27% exact, 401 semantic.

36. **Type-relative items** (`fire_path.rs`, `pathrel_on`): a trait the type is proven to implement wins over one it
   may implement (`F::Int::ONE`); an alias prefix keeps its written arguments and stays rigid when its projection
   does not normalize; on a type parameter, the trait's arguments are those of its where-clause
   (`env_trait_args`: `Self::INDEX` in `trait Swizzle<const N: usize>`); `Self` in a struct, enum or union definition
   is the type over its own parameters (`[u8; Self::MAX_DIGITS]`). A trait's const named through the trait
   (`MinInt::ZERO`, `gen_misc.rs`) is a trait item with `Self` inferred; `Self::CONST` inside the trait keeps its own
   parameters.
37. **A selection binds const variables** (`fire.rs`, `bind_consts`): the solver matches const variables without
   binding them, so an `Ok` selection unifies the goal arguments that hold one with the selected impl's (or clause's)
   trait ref (`R: Sw<?N>` with `impl Sw<3> for R`; `Simd<i16, N>: Shr<Simd<i16, ?M>>`).
38. **Qualified paths take defaults** (`qpath.rs`; `complete_args` finds a default by the parameter's index):
   `<Path as PartialEq>::eq` is `PartialEq<Path>`.
39. **Casts that are coercions** (`fire_basic.rs`, `fire_cast`): `&mut x as *mut _` gives `_` the pointee.
   **Reference to raw slice pointer** (`fire_coerce`): `&mut []` to `*mut [T]` unsizes; raw pointers unsize to
   `dyn` and slices and wait for their source (`Box::into_raw(Box::new(s))` as `*mut dyn Any` had made `Box::new`'s
   `T` the `dyn`). **An assignment's value waits for its place's type** (`genr.rs`, `E_ASSIGN`, coercion code 1).
40. **Try blocks** (`genr_ctl.rs`): a `?` inside returns its residual into the block (`try_target_of`), a block
   without a tail has the value `()`. Lifetime bounds in body types are not expressions (`genr.rs`).
41. **Body array lengths** (`lower_ty.rs`): `[i16; { 4 * 3 }]` in a body type is an anonymous const of the body, a
   `usize`, as a repeat count is. In item types and impl headers (`prep/anon.rs`), a length that is an integer
   expression of literals is its value (`concorde_ty::const_expr`): `array_impl_default!`'s `(32 - 1) - 1`.
42. **Solver** (`solve_cpu`): param envs elaborate the associated-type bindings of supertraits (`trait Int:
   BitAnd<Output = Self>`), and of item bounds rooted at a type parameter; item bounds are elaborated to a self type
   of 4 nested projections (`env.rs`, `MAX_BOUND_DEPTH`; the `DInt`/`HInt` and `Try`/`Residual` chains filled envs
   to 600 clauses); two projections rooted at type parameters are equal only for one item and equal arguments
   (`unify.rs`, `clause_matches`).

43. **Unstable methods lose to stable ones** (`probe.rs`, `unstable_here`; `Facts::unstable`, `crate_features` from
   the tokens: the stability attributes are inert, not in the arena): a method of another crate marked
   `#[unstable(feature = ..)]` that the calling crate's `#![feature(..)]` lists do not enable is taken only when no
   stable candidate fits (core's `u32::widen` against libm's `HInt::widen`).

44. **Alias-bound candidates** (`solve_cpu/assemble.rs`, `alias_bound_holds`, `alias_bound_proj`): a trait goal on a
   projection `<X as Tr>::A` holds by the bounds `A` is declared with (elaborated), when no where-clause applies (a
   candidate without nested obligations: `<T as DiscriminantKind>::Discriminant: Hash`); a projection selected that
   way takes the bound's binding or a supertrait's (`type D: DInt<H = Self>`, `Int: BitAnd<Output = Self>`), else it
   is rigid.
Since complete's third round ("complete2", 2026-12-12):

45. Solver: **an enum's `DiscriminantKind::Discriminant` is its `repr` integer** (`builtin.rs`, `builtin_proj`;
   `World::discr_ty`, filled by `world_build.rs` from the `repr(..)` lists that `concorde_ty::dump::repr` reads, the
   same walk the layout's ADT table uses): `isize` only without a `repr(int)` (rustc's `ReprOptions::discr_type`; a
   `repr(C)` enum too). It was `isize` for every enum, so `mem::discriminant(&Ordering::Less).hash(..)` and
   `#[derive(Hash)]` on a `repr(u8)` / `repr(i16)` enum hashed 8 bytes where rustc hashes 1 or 2: different hash values
   and a different iteration order of hash maps keyed by such enums. M4 `f10_discriminant_hash`.

46. **An operator whose left operand is a general variable waits for the last phase** (`fire_ops.rs`, `fire_binop`):
   in phase 1 it unified the operand with the right one, which is right for an integer variable (`i32 + &i32`) but not
   for another operator's output whose projection is still pending: in `(F::EXP_MASK ^ (F::SIGN_MASK >> 1)) >> 1` on
   `F::Int` (with `Shr<i32>` and `Shr<u32>` both bounds, the inner shift's output waits for the literal's fallback)
   the outer `>>` made the `^` an `{integer}`, so `i32` (compiler_builtins' `sqrt_round`: two back-end rejects; also
   `String::from_utf16le_lossy`'s `&str + &str` and two `collect` instances). Oracle: semantic 328 -> 310, exact
   99.31% -> 99.32%. M5 `q02_op_outputs`.

47. **Associated-type bounds** (`prep/synth.rs`, `assoc_bound_sites` beside the tables, `assoc_bounds` in the serial
   tail after `synth_params`): the predicate kernel skips `Name: Bounds` bindings (`preds.metal`, `A_F_ASSOC_BOUND`),
   so a CPU pass adds their rows to the owner's range (relocated to the end of the table, as `synth_params` does), with
   the tags of the bound they are written in: `P: Pattern<Searcher<'a>: Clone>` adds `<P as Pattern>::Searcher: Clone`,
   `I: Iterator<Item: IntoIterator<IntoIter = U, Item = U::Item>>` adds `<I as Iterator>::Item: IntoIterator` and the
   two projections on it, nested bounds recursively (to 4 levels); a GAT with lifetime arguments only is the plain
   projection (regions are erased), one with type arguments is skipped. Defaults that are `Self` (`Rhs = Self`) take
   the projection (`bound_args`; the header lowering gives a bound without a self type the error type there, also in
   `impl Trait`). Flatten, FlatMap, str's pattern iterators, `try_process` (`Option`/`Result` `collect` and `sum`),
   in-place collection (`SourceIter<Source: AsVecIntoIter>`) and `Pin`'s `cmp`/`hash` are written with them.
48. Solver: **an impl's nested obligations are normalized** (`step_cand.rs`, `norm_in_obl`): a trait obligation's
   arguments and a projection obligation's arguments and term go through a `NORM` child first, as rustc normalizes the
   predicates it instantiates. `<char as Pattern>::Searcher: DoubleEndedSearcher` was asked of the alias itself (no
   impl matches an alias: `Lines::next_back` and every `rev()` over a str pattern iterator failed once rule 47 gave
   the impl that bound), and `<<Map<I, F> as Iterator>::Item as IntoIterator>::Item == <<U as IntoIterator>::IntoIter
   as Iterator>::Item` compared unnormalized sides.
49. **An `if` / `match` whose arms are different fn items is a fn pointer** (`fire_basic.rs`, `arm_lub`; arms are
   `coerce_arm` sites, `c = 4`): an arm coercion from a fn item into the still unknown arms' type waits in phase 0 until
   every arm's type is known; if they are fn items of different defs or arguments (or fn pointers), the arms' type is
   the fn pointer of the first one's signature, and each arm reifies (rustc's least upper bound). It used to take the
   first arm's fn item type, so `let f: fn(I) -> Vec<T> = const { if c { from_iter_in_place } else { .. } }` always
   called the first (in-place collection of `Vec<Vec<i32>>` into `Vec<i32>` panicked "in_place_collectible() prevents
   this" once rule 47 made that impl apply).
50. **A constructor argument that is a reference to an array waits for the field type** (`fire_call.rs`, `c = 1`, as
   rule 16 for closures): `before == Some(b"")` with `before: Option<&[u8]>` types `Some(b"")` against
   `Option<&[u8]>` (rustc's expectation through the comparison's right side), so the literal unsizes. It was
   `Option<&[u8; 0]>` and `PartialEq` did not resolve: `std::path::rsplit_file_at_dot` (so `Path::extension`,
   `file_stem`, `with_extension`) was a stub.
51. **A method's obligations are registered before its arguments coerce, and a reference coercion drains its body's
   queue before deciding the target pointee** (`fire_method.rs`; `fire_basic.rs`, as rule 32): rustc selects pending
   obligations before each argument (`resolve_vars_with_obligations`), so in `set.contains(&x)` with `x: &T` the
   bound `T: Borrow<?Q>` makes `?Q = T` and `&&T` derefs to `&T`; the coercion used to unify first and make `?Q`
   `&T` (`BTreeSet` intersection and difference called a stub `find_key_index::<&i32>`; `CStr::partial_cmp` picked
   `PartialOrd<&[u8]>`).
52. **A selected obligation whose arguments hold an integer or float variable is also evaluated** (`fire_oblig.rs`):
   the selected impl's nested obligations may decide the literal (`Result<i64, E>: Product<Result<{integer}, E>>`
   needs `i64: Product<{integer}>`, which only `i64` satisfies); rustc registers them. The literal was the fallback
   `i32`, and `product` resolved `i64: Product<i32>` to nothing.
53. Solver: **`FnPtr` is a builtin trait of fn pointers** (`builtin.rs`, lang item `fn_ptr_trait`), and its `addr` a
   shim (`resolve.rs` `fn_ptr_addr`, lowered in `call.rs` to the pointer itself): `==`, `Ord`, `Hash` and `Debug` of
   fn pointers (`impl<F: FnPtr> PartialEq for F`) were stubs.

   Oracle after 47-53: 10,712 compared, 99.36% exact, 252 semantic (from 10,705 / 99.32% / 310). Std hello: 54,098
   bodies clean (54,074), stubs 104 -> 84 (rules 45-53, with the lowering's `try` blocks and `FnPtr::addr`, LOWER.md).
   M4 `f11_assoc_bounds`, `f12_lub_try_fnptr`. Kernels: the lockstep path (`CONCORDE_CHECK_GPU=1`, off by default)
   does not know the `c = 4` arm coercions (its `rules::fire_coerce` treats them as plain sites), but coercion records
   are on `driver::STALE` (since 9853d80, before rule 49): `Stepper::end` has the CPU rule decide every coercion, so
   the kernel's verdict is never used ("complete3", from the code; the lockstep path was not run).

54. **A struct literal through a type alias** (`gen_misc.rs`, `gen_struct`): `os_unfair_lock { .. }` with `type
   os_unfair_lock = os_unfair_lock_s` is the aliased struct with the alias's arguments (was "struct literal path").
55. **An `extern` type in a body's type** (`lower_ty.rs`): `*const VTable` is the foreign type, as the header lowering
   makes it (`DynMetadata`'s `vtable_ptr`, `eq`, `cmp`, `hash` were "type path to a non-type").
56. **A qualified path with an associated type, then an item** (`qpath.rs`, `gen_qself_assoc_item`):
   `<B as ToOwned>::Owned::default()` is a type-relative path on the (normalized) projection (`Cow`'s `Default`).
57. Solver: **an obligation on a projection that cannot normalize yet is undecided** (`step_cand.rs`, `open_alias`):
   `<?B as ToOwned>::Owned: Default` (rule 47's bound of `Cow`'s `Default` impl, while `?B` is unknown) is ambiguous,
   as in rustc, not false (`Cow::default()` found no item).

From agent drops' reports (tests/ui sweep):

58. **Captures follow the edition** (`capture.rs`, `finish_closure`; `Facts::crate_edition`, `Chk::edition`): before
   2021 a closure captures whole variables (rustc's `enable_precise_capture`): every place is truncated to its
   variable after the `move` / by-value / `Drop` adjustments (a `&mut` dereference cut off turns a mutable borrow
   unique). 94% of the tests/ui cases are 2015. The edition is the body's crate's (a closure written by a macro of
   another edition takes the body's). M7 `d04` under 2015-2024.
59. **`into_iter()` on an array or a boxed slice follows the edition** (`probe.rs`): `IntoIterator`
   (`#[rustc_skip_during_method_dispatch(array, boxed_slice)]`) is no by-value candidate of an array before 2021 nor
   of a boxed slice before 2024, so the autoref'd impl iterates references. M7 `d18` under 2018-2024.
60. **A call through references or a box to a fn pointer, fn item or closure takes its inputs from the type**
   (`fire_call.rs`, `overloaded_call`, `callable_inputs`): `(&f)(&s)` with `f: fn(&str)` coerces `&String` to `&str`;
   the builtin `Fn*` selection reports no inputs, so the arguments unified with fresh ones and the callee got a thin
   pointer for a fat one (`drop/issue-23611-enum-swap-in-drop` crashed).
61. **A by-value `rest @ ..` of an array is an array** (`fire_pat.rs`): `let [first, rest @ ..] = [D; 4]` binds
   `[D; 3]` (was a slice: an unsized local, garbage drops).
62. **Elements of an array literal after the first are checked against the element type** (`genr.rs`,
   `tuple_expected`; rustc's `check_expr_array` hint): in `[("a", f as fn()), ("b", g)]` the tuple's `g` is a
   coercion site and reifies (it stayed a zero-sized fn item, and calling it crashed).
   M4 `f15_fnref_rest_tuples`.

Since the tests/ui sweep's fixes ("sweep", 2026-12-12; M4 `f18`-`f20`):

63. **A literal unsizes to `dyn`** (`fire_basic.rs`, `fire_coerce`, `is_lit_var`; 2026-12-12, "sweep"): `&22` (or
   `*const {float}`) against `&dyn Tr` is an unsizing coercion: a literal's class variable is never an object type,
   so the reference coercion no longer unifies it with the target (`heads_compatible` lets a variable through), and
   the object's trait goes in as the obligation (`unsize_hint`). The unification had failed silently, so no `Unsize`
   was recorded and the thin pointer was stored as a fat one (a garbage vtable: `let a: &dyn Foo = &22` crashed).
64. **Solver: vtable slots by trait ref** (`solve_cpu/resolve.rs`, `vtable_slot`, `super_refs`): a supertrait named
   with other arguments is another segment (`trait A: PartialEq<Foo> + PartialEq<Bar>`, rustc's segments are trait
   refs), and the slot of `<dyn A as PartialEq<Bar>>::eq` is in the segment whose arguments match. The lowerer builds
   the vtable over the same refs (`dynobj.rs`, `vtable`): each impl is resolved with the segment's arguments (they
   were left out, so a generic supertrait's slots were null).
65. **Nested obligations** (`fire.rs`, `nested_obligations`; `fire_oblig.rs` sets `register_nested`): when a registered
   obligation selects an impl, the impl's where-clauses with the impl's arguments become obligations of the body if
   they still hold inference variables, as rustc's fulfillment registers them. `Vec<?T>: PartialEq<&[usize]>` selects
   `impl PartialEq<&[U]> for Vec<T, A> where T: PartialEq<U>`; `?T: PartialEq<usize>` then waits and decides a
   literal's variable (`{integer}` against `usize`), which fell back to `i32` (`assert_eq!(v, [0, 1, 2])` with a
   `Vec<usize>` reached `SlicePartialEq<i32> for usize`, which no impl provides: a stub). Oracle 99.31% / 328 semantic
   -> 99.33% / 303 (10,706 compared).
66. **Box patterns** (`gen_pat.rs`, `fire_pat.rs`; `box_patterns`): `box p` peels references like the other
   non-reference patterns (rustc's `AdjustMode::Peel`), waits for the matched type, which must be a `Box<T>`, and
   relates `p` to `T` in the same binding mode (was unsupported). The lowerer tests and binds `p` in the box's
   contents (`box_deref`); a by-value binding moves out of them and clears the scrutinee's flag like any partial move
   by a pattern.

From agent "complete3" (2026-12-12):

67. **An obligation whose selection leaves impl parameters unbound stays pending** (`fire_oblig.rs`; the answer through
   `fire.rs`, `solve_trait_ans`): `&?X: PartialEq<[{integer}; 2]>` selects `impl PartialEq<[U; N]> for &[T]`, whose
   `T` only `?X` determines (the solver answers `Err(Unbound)`); rustc keeps the obligation, and its nested `T:
   PartialEq<U>` makes the literals `u32` once `?X` (an index output still to normalize) is `[u32]`. It was dropped,
   the literals fell back to `i32`, and `assert_eq!(&log.borrow()[..], [50000001, ..])` called a stub
   `SpecArrayEq::spec_eq::<u32, i32>` (tests/ui `drop/issue-23611-enum-swap-in-drop`). It waits while an argument
   holds an inference variable, retried when one changes. `String::from_utf16le` / `be` check now.
68. **`Trait::<A>::method` takes the trait's arguments from the path** (`gen_misc.rs`, `gen_path`): the segment before
   the method's gives the trait's parameters after `Self`, the last one the method's own (the trait segment's were
   taken for the method's and dropped). `Extend::<(K, V)>::extend_reserve(self, n)` in the `(&K, &V)` impls of
   `HashMap` / `HashSet` (std's and hashbrown's, 5 bodies) left `A` to inference.
69. Solver: **among several where-clauses that match, rustc's preferences** (`assemble.rs`): a clause that matches only
   by taking an unnormalized projection for the goal's type (`clause_matches` assumes such pairs equal) loses to one
   that matches exactly, and a where-clause beats an associated type's item bound (the env holds both, `env.rs`;
   rustc keeps alias bounds apart and prefers the where-clause). `Iterator::try_collect`'s `<I::Item as
   Try>::Residual: Residual<?U>` matched `..: Residual<B>` (the where-clause) and `..: Residual<<I::Item as
   Try>::Output>` (`type Residual: Residual<Self::Output>`): ambiguous, so `?U` stayed open. `try_collect`,
   `try_find`, `try_reduce` check now.
70. **An `impl Trait` parameter is `Sized`** (`prep/synth.rs`, `synth_params`): the implicit sizedness bound of a type
   parameter, `MetaSized` with `?Sized`, none with an explicit one (as `sizedness_of_bounds` in `preds.metal`). It had
   none, so `Enumerate<impl Iterator>: Iterator` (`I: Sized` in the impl) failed and no adapter method over an
   `impl Trait` parameter was found (`VecDeque::write_iter`, `resize_with`).
71. **A method probe gives a trait's const parameters const variables** (`probe.rs`, `trait_applicable`): a type
   variable there matched no impl (`iter.spec_next_chunk()` in `core::array::iter_next_chunk`, `SpecNextChunk<T,
   const N: usize>`).

   Oracle after 67-71: 10,721 compared, 99.38% exact, 218 semantic (from 10,717 / 99.37% / 244). Std hello: 54,486
   bodies clean (54,472), check failures 45 -> 31, lowering failures 34 -> 30, stubs 60 -> 56. M4
   `f16_pending_obligations`.
72. **A projection whose selected impl leaves parameters unbound is undecided, not a mismatch** (`fire.rs`,
   `solve_proj`; the solver's `step_proj` passes the selection's `Unbound` on): `<&mut Drain<?T, ?F> as
   FnOnce<(usize,)>>::Output` (`impl FnOnce<(usize,)> for &mut Drain<T, F> where F: FnMut(T) -> U`) waits while its
   arguments hold variables, as rule 67's obligations. It was dropped as a mismatch, so `try_from_fn`'s `R` in
   `[T; N]::try_map` stayed open (and with it every `[T; N]::map`, a stub).
73. Solver: **a rigid projection does not equal a type of another head** (`step_cand.rs`, `Obl::Eq`,
   `rigid_against_other`): of the alias pairs an impl header's match leaves, one whose projection the normalization
   kept (rooted at a type parameter, no variable in it) against an ADT, a reference, a parameter.. fails the
   candidate, as rustc's rigid aliases do. `VecDeque<T>: SpecFromIter<?U, <I as IntoIterator>::IntoIter>` matched the
   specializing impls for `vec::IntoIter<T>` and `vec_deque::IntoIter<T>`, which left the generic one ambiguous
   (`VecDeque`'s `from_iter`).
74. Solver: **a projection on a concrete type may match a type parameter in a where-clause** (`unify.rs`,
   `clause_matches`; narrows rule 18 to projections rooted at type parameters): env clauses are not normalized, and
   `F: FnMut(B, Self::Item) -> R` in `impl Iterator for vec_deque::IntoIter<T, A>` is `<F as FnOnce<(B,
   <IntoIter<T, A> as Iterator>::Item)>>::Output == R`, which answers the goal `<F as FnOnce<(B, T)>>::Output`
   (`try_fold`, `try_rfold`). Rule 69's exact matches still win over it.
75. **Type alias `impl Trait`** (`prep/tait.rs`, before the constructor signatures): an alias whose type has `impl Trait`
   leaves, defined by a fn of its module with `#[define_opaque(Alias)]` (read from the tokens around the fn, as the
   stability attributes are), gets one opaque def per leaf, parented to that fn like its own return-position `impl
   Trait` (`opaque_body` opens it in that body, the solver knows it through its bounds elsewhere); the leaves are
   replaced in the alias's type and in the types of the defs that name it in their header (fields, fn signatures,
   found through the resolver's header paths; a fn's own `impl Trait` leaves are kept for `synth`). The header
   lowering is untouched: its `ERROR(impl-trait)` leaves are replaced in pre-order. Scope: the alias and the fn
   without type or const parameters (std's two: `backtrace::helper::LazyResolve`, `sys::paths::unix::SplitPaths`);
   others keep the error. An opaque's path is the alias's (`LazyResolve::{opaque#0}`, as rustc names it; its parent
   def is the fn). Lowering reveals the opaques in ADT field types before the shards start (LOWER.md).
   `std::env::split_paths`, `Backtrace::capture` and the like were stubs (15 lowering and 9 check failures).

   Oracle after 72-75: 10,724 compared, 99.41% exact, 190 semantic (from 10,722 / 99.39% / 193 after merging main).
   Std hello: check failures 31 -> 13, lowering failures 30 -> 11. M4 `f24_tait_array_map`.

From agent "complete4" (2026-12-12; rules 84-99 are this agent's range):

84. Solver: **a trait's env names its own parameters** (`env.rs`, `env_clauses`; `World::trait_params`, filled by
   `world_build.rs`): `Self: Trait<identity args>` had every parameter as `PARAM(i, 0)`, whose name symbol (0, printed
   `as`) is not the one the signatures and where-clauses carry, and the solver tells `PARAM`s apart by interned id (the
   checker's unification compares indexes only). So in a default method `self.get()` returned a `T` for which `T:
   Clone` did not hold (`.clone on as`: tests/ui `traits/with-bounds-default`; four of gimli's eight check failures,
   `.skip on &as`). A const parameter is a const there now, as `synth::identity` makes it. Oracle 99.41% / 190
   semantic -> 99.44% / 139.
85. **`dyn Trait<Assoc = T>` and `for<'a>` in a body's types** (`genr.rs`, `unsize.rs` `unsize_hint`): a `dyn`
   trait segment's bindings are read by `lower_dyn` (15 tests/ui cases reported "associated binding"; the async
   merge made `seg_args` skip them under a `TRAIT_BOUND` too), and `BINDER` / `LIFETIME_PARAM` nodes say nothing to
   the generator (regions are erased; 14 cases reported `BINDER`). A binding that still holds a variable
   (`Box<dyn Iterator<Item = _>>`) is decided by the source's projection when the source unsizes to the object
   (`<IntoIter<char> as Iterator>::Item == _`, as rustc's `Unsize` selection registers it), also for an item of a
   supertrait without parameters (`dyn DoubleEndedIterator<Item = _>`). Higher-ranked types stay erased:
   `for<'a> fn(&'a u8)` and `fn(&'static u8)` are one type here (`codegen/subtyping-impacts-selection-1`,
   `higher-ranked/leak-check`, `type-id-higher-rank` need them apart). M4 `f26_dyn_bindings_binders`.
86. **Closures as `if` / `match` arms coerce to a fn pointer** (`fire_basic.rs`, `arm_lub`; `closure.rs`,
   `mentions_upvars`; `Chk::cl_upvars`): rule 49's least upper bound takes closures that name no local of an enclosing
   scope (rustc's `upvars_mentioned`, read off the resolutions; coroutines never), the fn pointer having the first
   closure's signature; and a safe fn pointer coerces to an unsafe one of the same ABI (`UnsafeFnPointer`, no
   adjustment: the pointer is the same). std's `thread_local!` const initializer is `LocalKey::new(const { if
   needs_drop::<T>() { |_| .. } else { |_| .. } })`, so `LOCAL_PANIC_COUNT`, `OUTPUT_CAPTURE`, `SPAWN_HOOKS` and
   mpmc's `DUMMY` left a variable (the second closure's parameter); they check and lower now.
87. **Method receivers past the deref chain** (`probe.rs`, `receiver_steps`; with `arbitrary_self_types` or
   `arbitrary_self_types_pointers` on in the body's crate): candidates are assembled also from a raw pointer's
   pointee and from `<T as Receiver>::Target` of a type that is a `Receiver` but no `Deref` (rustc's receiver
   steps), and matched against the receiver's own steps, so `fn f(self: SmartPtr<Self>)` / `fn g(self: *const
   Self)` / `fn h(self: Rc<*const Self>)` are found. A `*mut T` step also tries `*const T` after the autorefs (mode 3,
   rustc's `ToConstPtr`, recorded as `MutToConst`). 5 of the 6 tests/ui `self/arbitrary_self_types_*` cases pass (the
   sixth needs `pin_ergonomics`' `Pin<&mut T>` to `Pin<&T>` reborrow). M4 `f27_closure_lub_receivers`.
88. **Blocks with an expected `()`** (`genr.rs`, `loop_body_unit`; `genr_ctl.rs`; `fire_basic.rs`, `fire_try`): a
   `loop` / `while` / `for` body with a tail is checked against `()` like a fn body against its return type (rustc's
   `check_block_no_value`), through nested blocks: `for _ in 0..3 { unsafe { mem::zeroed() } }` makes `zeroed`'s `T`
   the unit type. A `try` block without a tail gives its `()` / `!` to its output, not to the block's `R` (it made `R`
   `()`). The output of `?` is a diverging variable (rustc's `?` is a `match` whose `Break` arm returns), so `Err(())?;`
   falls back to `()`.
89. **Paths and casts** (`fire_pat.rs`, `pat_path_args`; `fire_basic.rs`, `fire_cast`): generic arguments written in a
   pattern's path hold for the matched type (`let Foo::<i32>(a, b) = Default::default()`, `None::<u8>`, a variant's
   from its own segment or the enum's). Casts that coerce, as rustc's cast check coerces first (after everything else,
   so a cast whose target is still a variable waits through phase 1, when the tail's coercion to the return type
   decides it): `test as fn(i32)` gives the generic item its signature, `&small as &[_]` the slice element the array's,
   `NonNull::dangling().as_ptr() as _` into `*const T` the source's pointee the target's.
90. **Operators and objects** (`fire_ops.rs`, `fire_binop`; `unsize.rs`, `unsize_hint`): a literal's variable against
   a reference to a number takes that number type (`s2 += &i` with `i: u8`: the only impls are `u8: AddAssign<&u8>` and
   the like), and against a reference to an unknown waits for the fallback (`sum += &i` over a `Vec::new()`: `i32:
   AddAssign<&?T>` then decides `?T`). An unsizing to `dyn Trait<..>` whose object arguments are still open registers
   the principal obligation too (`Box::new(F)` as `Box<dyn X<?T>>` with `impl X<isize> for F`). With rules 88-89:
   12 of the 24 tests/ui cases that left a variable for lowering build and pass (from 1). M4 `f28_inference_leftovers`.
91. **A field type without inference variables is normalized at once** (`fire_ops.rs`, the field firing, through
   `norm_now`): `stack: ArrayVec<S::Stack>` with `S: UnwindContextStorage<T>` is `ArrayVec<<S as ..>::Stack>`, the
   rigid projection itself, not a variable bound to it a round later; an index through `ArrayVec`'s `Deref` to
   `[A::Item]` typed `<?X as ArrayLike>::Item` meanwhile and kept it, so the item bound `type Stack: ArrayLike<Item =
   UnwindTableRow<T, Self>>` never applied (gimli's `UnwindContext::reset`, `save_initial_rules`, `get_initial_rule`).
92. **A projection's answer of the same item on other arguments is normalized in turn** (`fire_basic.rs`,
   `fire_proj`): rule 14 took any answer of the goal's own item for the rigid alias itself, so `<Filter<T::IntoIter,
   P> as Iterator>::Item` stopped at `<T::IntoIter as Iterator>::Item` instead of `T::Item` through
   `IntoIterator`'s item bound (a `for` over an adapter of `iter.into_iter()`: gimli's `RegisterRuleMap::from_iter`).
   Std hello: 0 check failures (from 4 after rules 84-90: all of gimli's); its backtraces still print `<unknown>`
   frames, as the executable has no symbol table (`nsyms 0`; rustc's frame names come from the Mach-O symbols and
   DWARF), a codegen matter. M4 `f30_item_bound_projections`.
93. Solver: **specialization chains of impls with equal headers follow their where-clauses** (`step_proj.rs`,
   `leaf_impl` through `spec_next`, `preds_follow`): the index kernel (`ix_spec`) orders impls with equal headers by
   their `default` items only, so `Zip`'s `TrustedRandomAccess` impl had the general impl as its parent and the
   `TrustedRandomAccessNoCoerce` impl none; an item the most specific impl leaves out (`get_unchecked`) came from the
   general impl, `unreachable!("Always specialized")` (a nested `zip` over slices: tests/ui
   `let-else/let-else-drop-order`). Among equal-header impls the next one up is now the most specific whose trait
   clauses (elaborated with supertraits) and projection clauses follow from the impl's own (rustc orders them by
   predicates, as the solver's `SPEC` goals do for selection). The kernel's parents stay for impls with more general
   headers. Oracle: 10,283 bodies fully exact (10,282). M4 `f31_spec_chain`.
94. **A coercion waits for the call it coerces** (`fire_basic.rs`, `fire_coerce`): in phase 1 a coercion whose source
   is a call or method call still unresolved (its `CALL` / `METHOD` item alive) into a pointer-like or ADT target waits
   for it instead of unifying: `let baz: Box<dyn Baz> = v.clone()` with `v: Box<{integer}>` (a phase 1 pick) made the
   object box `clone`'s `Self`, so the call was miscompiled (tests/ui `trait-upcasting/struct.rs`, `lifetime.rs`, from
   agent lower2). M4 `f32_panic_2015_upcast_clone`.

Oracle (exact / semantic): 99.19% / 420 before, 99.27% / 401 after (10,684 compared, 10,172 fully exact, against
10,682 and 10,088; nodes 158,317 exact and 1,158 not, against 158,111 and 1,294; callees exact 27,713 against
27,692; no semantic category worse). Std hello: 53,933 bodies clean (53,921 before), 210 check failures (222), 36,462
lowered (36,459), 3,650 stubs (3,653); M1-M4 pass. The executables differ from main's: about 700 lowered functions,
mostly closure renumbering and generic instances of the bodies that now check. The lockstep path re-decides the later
items of a body whose queue a CPU fire drained mid-round (`driver::Stepper::end`, like the pattern re-decision), and
stays equal to the CPU path. Cost: about 1-2% more CPU work in a single-thread profile of the selection (`fire coerce`
+3 ms of 204, the body drains moved there); `drain_own` scans only the top of the stack down to the body's lowest
pair. Per-body scheduling on the CPU does not pay with today's per-chunk costs: 1 body per chunk 253 ms against 45
for 64 (std hello, load 12), 16 and 128 no better than 64.

From agent "complete5" (2026-12-12; rules 220-239 are this agent's range):

220. **`#[rustc_splat]`** (`feature(splat)`; `prep/synth.rs` `synth_splat`, `fire_call.rs` `call_args`, `lower_ty.rs`):
   a splatted input's index + 1 is in its signature's header (`fnh::SPLAT_SHIFT`, bits 2..8; the ABI stays at bit 8),
   so `fn(#[rustc_splat] (u32, i8))` and `fn((u32, i8))` are different types, as in rustc. `synth_splat` marks the fns
   of the crates that enable the feature (the header kernel leaves parameter attributes alone; the attributes on inputs
   are found by `prep/tail.rs` `input_attr_sites` beside the solver world's build); a fn pointer type in a
   body reads the attribute before a parameter's type. At a call (a fn item, a fn pointer, a method, a trait item called
   as a path) the arguments at the splatted input's place, as many as the other inputs leave, are checked against a
   tuple of fresh variables that the input unifies with, so `T: Tuple` is inferred from them (`foo.method(42,
   "x".to_owned())` makes `T = (i32, String)`, `show()` `T = ()`). A method call's splatted `self` is the receiver
   itself. Lowering builds the tuple from those arguments (`Fx::splat_args`; the flat walk stops at such calls). Not
   done: fn pointer types with the attribute in item signatures (the header kernel's types; `fn f(g: fn(#[rustc_splat]
   (u32,)))`). tests/ui `splat`: 20 of 20 attempted run-pass cases (7 before). M4 `f35_splat`.

221. **A C-variadic definition's `args: ...` is a `VaList`** (`genr.rs`, `gen_body`): the parameter past the
   signature's inputs of a fn whose header is C-variadic gets `core::ffi::va_list::VaList` (its lifetime erased), so
   `ap.next_arg::<i32>()`, `ap.clone()` and passing it on check (it was the error type: "method not found: .next_arg
   on {error}"). Lowering: `LOWER.md`, "C-variadic definitions". tests/ui `c-variadic`: 5 of 5, and
   `consts/const-eval/c-variadic` (const evaluation runs the same code). M4 `f36_c_variadic`.

From agent "complete6" (2026-12-12; rules 260-279 are this agent's range):

260. **Deref patterns** (`deref_patterns`; `fire_pat.rs`, `pat.rs` / `pat_bind.rs` / `moves.rs` of the lowering,
   `capture_pat.rs`): `builtin # deref(p)` (what core's `deref!(p)` expands to) parses as a `PAT_BOX` flagged
   `F_PAT_DEREF`; `p` matches `<T as Deref>::Target` of the matched `T` after peeling references only. In a crate with
   the feature, every other non-binding pattern peels smart pointers as it peels references (rustc's
   `peel_off_references`): an ADT that implements `Deref` is peeled unless the pattern names that ADT
   (`Cow::Owned(_)` against a `Cow`, a type-relative path stops at any ADT); a string or byte-string literal has one
   reference layer of its own (a `&str` is not peeled for `"x"`, a `&String` is, a `&mut` always) and matches a `str`
   typed `str`, an array or slice of bytes typed `[u8; N]` / `[u8]`. Such a pattern waits through phase 1 while the
   type it peels is unknown (rustc has resolved the scrutinee by then; an array literal's element type is decided in
   phase 1 here). Results: `padj` counts every step, `TypedBody::pderef` has bit `i` set for the steps that are smart
   pointer derefs, an entry for each `deref!`, and bit 31 when the pattern binds by `ref mut` inside (`Chk::pmut`,
   rustc's `pat_has_ref_mut_binding`). Lowering derefs a `Box` as `box p` does (a move out of it moves that part, so
   the rest drops with the box) and calls `Deref::deref` / `DerefMut::deref_mut` otherwise. Capture analysis: such a
   deref of an upvar borrows it (shared, or mutable for `DerefMut`) and nothing under it is captured (rustc's
   `walk_pat` for `PatKind::Deref`), and explicit `ref` / `ref mut` bindings borrow (they read the inherited mode
   before). Not done: the lockstep GPU rules (`gpu/rules_pat.rs`) treat `deref!` as `box`. tests/ui
   `pattern/deref-patterns`: 9 of 9 run-pass cases (0 before). M4 `f45_deref_patterns`.

261. **Casts coerce after the fallback, inner casts first** (`fire_basic.rs`, `fire_cast`): a pointer cast whose
   target pointee is a variable waits until phase 2 before it gives it the source's pointee, so the context decides it
   first (rustc checks casts after the fallback), and a cast whose source is a cast still pending with a pointee
   variable waits for it (rustc checks deferred casts in order, inner first). `&mut p as *mut _ as *mut _` passed as a
   `*mut Byte` unified the two casts' variables, so `p` became a `Byte` (tests/ui `consts/const-eval/ptr_fragments`);
   std's `&mut data as *mut _ as *mut u8` (sip's `load_int_le!`) typed the inner cast `*mut u8`. Oracle: 10,300 bodies
   fully exact (10,288), 99.45% (99.44%), semantic 130 (138). M4 `f47_cast_order_const_ref_pats`.
262. **A type-relative path pattern is resolved before peeling** (`fire_pat.rs`): one naming an associated const
   (`i32::CONST_REF` of type `&[u8; 3]`) matches the type as it is, like a const path (rustc's `AdjustMode::Pass`); it
   peeled the matched reference first and never matched (tests/ui `rfc-2005-default-binding-mode/constref`).

263. **Auto traits of a `dyn` are a set** (`solve_cpu/unify.rs`): two object types whose auto traits differ only by
   duplicates unify (`impl dyn Trait + Send + Send`, whose self type keeps the duplicate from the header kernel, is an
   impl of `dyn Trait + Send`: tests/ui `traits/object/auto-dedup`).
264. **`type_name` spellings** (`print.rs` in rust mode, `rust_args`, `rust_fn_sugar`; lowering `ty.rs`, `own_args`,
   `impl_item_name`):
   trailing generic arguments equal to their declared defaults are left out (`alloc::vec::Vec<i32>`), the `Fn` traits
   of a `dyn` print with their sugar (`dyn core::ops::function::Fn(u32) -> u32`), a fn item under an impl is named by
   the impl's self type (`krate::S<u8>::m`; a fn declared in a method, which has no arguments for the impl,
   `krate::S<_>::m::f`; in a trait impl `<krate::S as krate::Tr>::m::f`), a trait's method named through the trait
   `<krate::S as krate::Tr>::m`. Higher-ranked fn pointers (`fn(&'_ u8)`) stay with agent check7. The oracle's
   printing is unchanged. tests/ui `type-name-intrinsic-usage-61894`, `issue-94187-verbose-type-name` (both
   revisions). M4 `f48_type_name_defaults`.

265. **A generic associated type's own arguments** (`qpath.rs`, `gat_args`): the arguments written on its segment
   (`<C::Family as CollectionFamily>::Member::<f32>::empty()`, `<F as Family>::Member<u8>` as a type) follow the
   trait's in the projection, a fresh variable for each left out; they were dropped, so the projection was `Member`
   without them and none of its item bounds applied ("method not found: .add"). tests/ui
   `generic-associated-types/collections`.
266. Solver: **an alias-bound candidate binds the goal's variables** (`step_trait.rs`, `lone`;
   `assemble.rs`, `alias_bound_args`), as a where-clause does: `<F as Family>::Member<u8>: Collection<?T>` by
   `type Member<T>: Collection<T>` gives `?T = u8` (`m.add(7)` took `i32` from the literal's fallback). M4
   `f49_gat_segment_args`.

### Next: T3 on the GPU (plan approved 2026-12-10; v1 measured, then not built: see "Status")

Measured on the selection (1 thread): 57,828 root solver calls, 33% root-cache hits. Of the other roots, classified
by their whole goal subtree: 88.4% use only TRAIT/EVAL/CANDEVAL/PROJ nodes with impl/env/builtin candidates, no
cycle, at most 32 steps / 32 goals / queue 16; 9.9% contain NORM, 0.65% exceed that fuel, 0.4% have a cycle, 0.3%
overflow/depth/unsupported, 0.3% object or auto candidates. `project Deref::Target` is 54% of the non-cached roots,
99.4% of them in that class.

Integration: after the item kernels of a lockstep round, a pass emits the root goals CPU-verdict items are about to
ask (deduplicated by canonical key), the GPU answers them, and the worker puts the answers into its solver's root
cache before its CPU fires (safe because answers are a function of the goal and env; the tests check equality).
The lead's conditions, all required before any of it runs on the GPU:

1. v1 scope: `Deref::Target` projections plus the TRAIT/EVAL subgoals they spawn, impl/env/builtin candidates only.
   Other shapes only after v1 is merged, measured, and pays.
2. One total fuel counter per thread, decremented by every inner iteration (unify steps, candidate checks, env clause
   scans, cache probes, stack pushes), FALLBACK at zero; set from the measured maximum total work of any v1 root over
   the whole build, times 2. Per-loop caps stay too.
3. State the per-thread worst case (fuel x cost per unit) and the per-command-buffer worst case with every thread
   out of fuel; size goals per buffer so that stays under 50 ms (start at 4k goals per buffer).
4. No shared mutable cache inside a dispatch: each thread writes only its own output slot; answers are merged on the
   CPU or before the next dispatch.
5. Cycles: a new goal equal to one on the thread's stack is a FALLBACK.
6. Audit every loop of the concorde-ty interner kernels before feeding them solver-made inputs (`node_alive` in
   `common.metal` has a fuel-less `while (true)`); add fuel and status words, prove with a twin. If that is large,
   start with the Deref goals whose answer needs no new type, and report that rate.
7. A fuel-exhaustion test with tiny fuel on tiny inputs (`CONCORDE_GPU_MAX_MS=100`) exercising FALLBACK and the
   status words on the GPU.
8. On by default only if the check stage gets faster end to end with byte-identical outputs.

Tests as for the item kernels: a kernel-shaped twin (`solve_twin`) whose answer is FALLBACK or exactly the CPU
solver's (status, candidate, canonical term, binds) on every root goal of the selection and the std build, GPU equal
to the twin bit for bit, byte-identical builds. First step: instrument the CPU solver to measure each v1 root's total
work in those units, and the share of Deref roots whose answer needs no new type.


**Status (2026-12-10).** Step 1 is done: `CONCORDE_T3_PROBE=1` (`concorde_ty::solve_cpu::probe`,
`concorde_check::gpu::t3probe`) logs every solved root goal's work in the fuel units of condition 2, its subtree's
features and whether its answer needed a new type, and prints a summary per run. Whole std build, 8 workers: 202,264
root calls, 63,287 solved (the rest root-cache hits); `Deref::Target` 33,621 calls, 23,234 of them root-cache hits,
10,387 solved (9,388 answer `No`: structs without a `Deref` impl; 998 `Ok`). 99.30% of the solved ones are in the v1
class and 99.10% need no new type (the term already existed, no binds). Maximum total work of a v1 root: 655 units,
almost all env clause scans (up to 649 clauses; unify steps at most 6, candidate checks 3, cache probes 3, stack pushes
2). On the selection: 13,556 solved `Deref` roots, 99.24% without a new type, maximum work 615. But the summed `drive`
time of all solved roots was about 147 ms of 889 ms of worker time, and of the `Deref` roots about 8 ms: v1 could
save at most about 1 ms of wall time. The lead stopped v1 there (no twin, no kernel) and redirected the work to the
whole-build profile and the CPU overhead above. The fuel numbers stay as the starting budgets if T3 moves to the GPU
later with shapes that pay.

### Status of the approved GPU steps (2026-12-10; paused, see "GPU path against CPU path after M2")

Chosen from the profile above ("Check-stage profile"); both approved by the lead, in this order. Both are built, and
both still work after the M2 merge (the resolve kernel's results equal the CPU path's in `tests/gpu_twin.rs`).
Measurements of this round were taken while other processes kept the GPU 83-99% busy (`Device Utilization %` of
`IOAccelerator`, sampled between runs) and the load average was 6-21: GPU time per command buffer was 3-7x the quiet
value and medians of alternating runs moved by +-30% from set to set, so no end-to-end difference below that is
resolved yet. Re-measure on a quiet machine before relying on any number here.

1. **Two command buffers in flight (built, on).** `concorde_gpu::CommandBatch::commit_notify` commits a batch and
   calls a closure from its Metal completion handler; the batch is watched by the guard from the commit on (as if
   waited on all the while), `wait` still applies `CONCORDE_GPU_MAX_MS` to each batch on its own, and at most
   `MAX_IN_FLIGHT` (2) such batches of a context may be pending (one more is refused, not submitted). The lock and the
   tripwire are untouched. `tests/guard_inflight.rs` checks that two in-flight batches over a 0 ms limit both fail,
   the third is refused, and the depth is released by waiting. The lockstep GPU thread commits whenever fewer than
   `CONCORDE_CHECK_GPU_DEPTH` (default 2) buffers are in flight and sleeps on its request channel otherwise. Outputs
   byte-identical (30 M1 + std hello), all 1,415,519 item records equal the twin's, `check --lockstep` 0 diffs.
   Measured (std hello scoreboard, 8 threads, medians of 7 and of 6 alternating runs under the load above): check
   stage 327 / 277 ms with the old blocking loop, 272 / 374 with the new loop at depth 1, 261 / 287 at depth 2;
   "wait for records" 1,234 / 827, 836 / 1,587, 827 / 883 ms summed; a third set of 10 alternating runs, old loop
   against depth 2: 278 against 275 ms, wait 898 against 1,007 ms summed (GPU 100% busy throughout); a fourth set (6
   each): old 334, depth 1 285, depth 2 271, depth 2 with item 2's resolve 294 ms. Depth 2 was lowest or level in all
   four sets (medians 261 / 287 / 275 / 271 against 327 / 277 / 278 / 334 for the old loop), but not resolved: with
   the GPU saturated by other work, our buffers queue behind it whatever the depth. The expected gain on a quiet machine
   is the CPU-side gap per buffer (encode, commit, wake-up, about 0.1-0.2 ms) times the buffers that found the GPU
   thread busy.
2. **Typed results on the GPU (`gpu::resolve`, `chk_resolve`; built, off by default).** Measured first: of the
   1.71M node types (expression types and pattern types) at chunk ends, 845k are variables chained to a type without
   variables and 725k variables chained to an *unbound* variable; only 143k need a structural fold, 20k of which make
   a new type. The 725k went through `Tcx::fold` only to rediscover the variable: `Tcx::resolve` now returns it
   directly (CPU, same answer, byte-identical; typed results 117 -> 102 ms summed in one profiled set). Of the folds'
   results 89% are types of the worker's delta, not of the base interner, so a lookup kernel would need a hash of every
   worker's delta per slot, maintained on each submission. v1 therefore makes no lookups at all: one thread per node
   follows the chain (at most 64 links, `Tcx::resolve`'s own bound, so no measured fuel is needed) and returns the end
   when it is a type without variables or an unbound variable, and `UNSET` (the CPU path) for a fold, a projection,
   the never type of an expression node (`never_to`), a const, or a read past the slot's delta. Read-only; writes only
   its node's two output words. A finished chunk is parked and resolved in its group's next command buffer, then
   retires with `typed_with(.., Some(pre))`; `CONCORDE_CHECK_GPU_RESOLVE=1` parks while chunks keep coming, `=2` always.
   Twin first: `resolve_node` decides 1,544,170 node types of the std build and all equal the CPU path
   (`ECHK_RESOLVE=1 ECHK_RESOLVE_TWIN=1` on the CPU path, byte-identical outputs); first GPU runs 2 and 30 bodies at
   `CONCORDE_GPU_MAX_MS=100`, then core (`tests/gpu_twin.rs`), the selection and the std build: 1,545,330 node types on
   the GPU, 168,538 on the CPU path, 0 differ from the twin; outputs byte-identical with `=1` and `=2`. The library
   compiles cold in 88 ms. But the check stage got slower: 245 -> 329 (`=1`) / 356 ms (`=2`), and 287 -> 317 ms (`=1`)
   in a second set, with GPU time 90 -> 168 ms and workers' wait 706 -> 1,381 ms summed, against about 20 ms summed of
   worker CPU time saved. The kernel adds GPU time to the same buffers the round trips wait for, and with the GPU
   time-shared that costs more than the CPU work it removes (8 workers do it in parallel). So it stays off; it may pay
   on a quiet GPU, or in buffers of its own that never delay an item buffer.
3. **Proposal, not built: `gen_all` as a kernel.** Profile: `gen_all` 64 ms summed excl. on 8 workers in the reference
   table (94 ms under this round's load), plus the `inst_sig` (30) and `register_preds` (18) it calls for paths. What
   it does per node: the node's variable (`Infer::vty`: an `INFER(v, class)` type), the pattern variable, literal
   classes, and per kind equalities (pushed in node order) between node variables and types it builds: tuples, arrays,
   references and pointers of child variables, closure signatures, `FN_DEF(def, fresh args)` with substituted
   signatures and predicates for paths, lowered annotations. Interning it needs: (a) the `INFER` types of variable
   numbers 0..n per class, which can be made once per worker ahead (`Tcx::infer_ids` already indexes them by number);
   (b) new composite types containing fresh variables (unique per node, so they need ids, not dedup, except within one
   instantiation, where a per-thread memo keeps "equal types, equal ids"): measure, scan, emit into the worker's delta;
   (c) closed subterms (literal suffix types, `&str`, `bool`, substitution results without parameters) found by
   read-only lookup in a base+delta hash. But every type the GPU makes must also enter the worker's CPU hash maps
   (`tmap`, `lmap`), because the CPU rules intern the same shapes later (`&?v`), and that insertion is most of what
   `mk` costs today. Fresh variable numbering and the item and equality order must come out as the CPU's (prefix sums
   per node). Expected gain: the traversal and branching of 64 ms summed, minus the hash insertion of the types it
   makes, minus a round trip per admitted chunk; on the measurements of item 2 the GPU time it adds lands on the
   round trips' critical path. Not recommended before the GPU is the less contended resource.

### The GPU-resident check (2026-12-12, agent "gpucheck"): measurements, design, first piece

**Where the time goes now.** Std hello, 54,143 bodies in 878 chunks, 16 threads, load 2-3, the GPU 35-70% busy with
other processes (`Device Utilization %`), medians of 7 alternating runs: the CPU check (`run_typed`) 31.4 ms of a
228.5 ms build; the lockstep GPU path (`CONCORDE_CHECK_GPU=1`) 83.6 ms of 281.8 (33.8 ms of GPU time in 266 command
buffers; workers busy 694 ms and waiting 177 ms summed). The CPU path's profile (`CONCORDE_CHECK_PROF=1`, now printed
for `run_typed` too; about 10% profile overhead) is 498 ms summed over the workers:

| span (excl ms) | | span (excl ms) | |
| --- | ---: | --- | ---: |
| typed results | 71.5 | fire coerce | 20.1 |
| solver `drive` | 70.4 | method probe (incl. 39.9) | 18.6 |
| `gen_all` | 61.2 | export delta | 18.4 |
| round loop (own: scanning items) | 33.6 | solver key + root cache | 17.8 |
| unify drain | 26.1 | `register_preds` | 12.1 |
| `inst_sig` | 22.3 | the rest (fires, solver entry points, setup) | ~120 |

The solver's spans together are about 121 ms (24%); interning 899k `mk` (429k new) and 842k lists (198k new). Root
goals: 223,747 calls over 824 (entry point, def) pairs, `project Deref::Target` 33.4%, then `select Clone` 2.4%; 68,846
reach `drive` (69% hit a worker's root cache). No category dominates: a GPU check has to take nearly all of them.

**What a resident round must reproduce** (`ECHK_CENSUS=1`, `gpu::census`, on the same build):

- Rounds per chunk p50 9, p90 15, p99 22, max 29 (phase 0 max 26, phase 1 max 8, phase 2 max 4); 8,230 chunk-rounds.
  The phase-0 round in which a body's last item finishes: 20% round 0, 30% round 1, 26% round 2, 16% round 3, then a
  tail to 24.
- Item attempts 1,385,489, as the kernels' twin rule decides them: 44% `WAIT`, 30% `DONE`, 26% `CPU` (oblig 143k, call
  68k, proj 50k, method 45k, pathrel 21k, pat 15k, coerce 5.6k, field 5.3k, binop 2.3k, index 1.3k). 41.4% of
  chunk-rounds have no `CPU` item; the others mostly have 16-127.
- **Variables never cross bodies:** 0 of 1,138,572 bindings hold a variable of another body (fresh variables belong to
  the body whose item made them).
- Drains: 33,209 with 1.44M steps (130k on pairs without variables); per body and drain 79% take at most 7 steps and
  99.6% at most 127; the longest 4,467. Fresh variables 305k (at most 1,533 per chunk, 5,474 variables per chunk), new
  interner entries 229k.
- Bodies whose items never need the CPU: 22.5% (7.3% of the nodes). Porting the `CPU` cases kind by kind (greedy by
  nodes): call 45.1% of bodies (25.1% of nodes), + method 51.5 (30.6), + oblig 61.0 (38.8), + pathrel 69.8 (49.5), +
  proj 84.0 (64.2), + pat 87.1 (71.0), + coerce 90.4 (82.3), + field 95.2 (88.9). Per chunk (every body of the chunk):
  10.7% of chunks (2.3% of nodes) today, 65.4% (53.6%) after eight kinds.

**Bodies are independent in their variables, not in their results.** Every body checked as a chunk of its own
(`check --per-body`) gives different results for 74 of the selection's 10,724 bodies: `unify_now` (rule 17,
`fire_basic.rs`) drains the whole chunk's equality stack, so a body's queued equalities are applied early when another
body's coercion fires. Results depend on which bodies share a chunk. Oracle (exact / semantic): 64-body chunks (today)
99.19% / 420; one body per chunk 99.18% / 430; `unify_now` draining only its own pair (bodies independent) 99.18% / 440;
an eager drain after every fire (bodies independent, closer to rustc's immediate unification) semantic 398 but 98.82%
exact (never-vs-unit 205 -> 806). None passed the gate as it was. **Made body-local since (2026-12-12, the lead's
decision; rules 31-35 of "Rules changed since the lockstep kernels"):** a body's results no longer depend on its chunk-mates, and the oracle improved instead
(99.27% / 401). So the unit of exact equality is the body: a body, not a whole chunk, can leave the GPU when one of its
items cannot be decided there (body-level routing: 22.5% of bodies today against 10.7% of chunks).

**Design.** Start fresh (`gpu::resident`, `shaders/check_resident.metal`) and reuse the item rules (`gpu::rules`,
`rules_pat` and their kernels). The lockstep path is the host applying records every round; 59% of rounds have a `CPU`
item, and its per-round CPU overhead (flat AST 25, node upload 24, submit 19, apply 44, begin 12 ms summed) is what
lost, so extending it does not lead to a resident round.

- *Unit and schedule:* chunks as today (exact equality), all of a wave's chunks resident at once; each chunk runs its
  own rounds (no global lockstep: a chunk's round count, at most 29, is its own critical path).
- *Inside a round:* (1) the drain, one lane per body (done, below); (2) every live item decided against the snapshot
  (the existing rules); (3) the records applied in item order by prefix scans over their counts per chunk
  (equalities, binding modes, adjustments, new items, fresh variables), which gives the CPU's stack order, item order
  and variable numbering; the one cross-item effect inside a round (a pattern's binding modes) is re-decided as
  `Stepper::end` does, and an item that would `unify_now` splits the round there; (4) the deferred alias pairs
  normalized by the solver; (5) drain.
- *Equality:* the merged interner depends only on the typed results, not on the order a worker interned in (`Export`
  walks the results and the import interns in chunk order), so the GPU's own type ids never have to match a worker's:
  typed results equal structurally give the same interner. Variable numbers matter only in bodies whose results keep
  variables (the `InferLeft` verdicts); the prefix sums in item order give the CPU's numbers.
- *Interning:* the base interner (after the env table) uploaded once, read-only, with a hash table; each chunk's new
  types in a delta hash-consed on the GPU with `concorde-ty`'s interner rule (the id of a new type is the rank of its
  first request, in item order).
- *Solver:* a global GPU table from canonical goal to answer; answers come from a GPU solver for the v1 class
  ("Next: T3 on the GPU": 88.4% of the selection's non-cached roots, 99.3% of solved `Deref` roots, at most 655 work
  units) and from the CPU for the rest. A goal outside the class parks its item (a `WAIT` marked for the host); between
  resident command buffers the host solves every parked goal of every chunk on all threads and inserts the answers.
  A parked goal delays only its own chunk, never a round of every chunk.
- *Fuel:* every kernel thread one `GpuFuel` (`concorde_gpu::safety`) with a cap from the twin's measured maxima, a pool
  per command buffer, a bounded number of threads per buffer; running out sends the body (today: the chunk) to the CPU.
- *Order of work*, each step verified twin = `exec::run` on the selection and the std build and GPU = twin: (1) the
  drain per body (done); (2) the apply in item order and the item kernels on resident state; (3) the interner; (4)
  `gen_all`; (5) calls (`inst_sig`, `register_preds`); (6) the method probe; (7) the GPU solver and its table; (8) the
  remaining kinds in the census's order; (9) typed results. Nothing gets faster before (6)-(7): until then every chunk
  still needs the host in most rounds.

**First piece: the drain, one lane per body** (`gpu::resident::drain_lane`, kernel `chk_drain_lanes`). A chunk's
equality stack splits into one stack per body (that body's pairs in the CPU's order; pairs without variables form
one more lane), and every lane drains on its own thread. Since no pair of one body touches another body's variables,
the variable table ends up exactly as `Infer::drain` leaves it, binding for binding, and each body's deferred alias
pairs come out in the CPU's order. The twin is `Infer::step` in kernel shape, const variables included (the old
`unify::drain` lacks them), over buffers of fixed capacity, with one fuel counter per lane that every loop step takes
from (pairs, chain links, const links, occurs pops).

- *Twin = CPU:* `ECHK_DRAIN_TWIN=1` runs every drain of a run also per body on a copy and compares the variable table,
  each body's deferred pairs, steps and mismatches: std hello, 33,209 drains (203,001 lanes), 0 differ; the selection,
  7,799 drains, 0 differ. Lane maxima on the std build: 4,467 steps, stack growth 11, occurs stack 12, chain 1,519,
  deferred 240; fuel per lane p99.99 under 16,384, but 15 lanes need more, up to 1.16M (variable chains of up to 1,519
  links walked again by every pair).
- *Fuel:* `LANE_FUEL` 16,384 steps, the first 1,024 free (52 lanes of the std build need more), the rest from a pool of
  2^20 per command buffer, at most 4,096 lanes per buffer. Measured: a lane alone at its cap 0.14-0.58 us per step
  (2.3-9.5 ms, the GPU shared); but full buffers of this branchy, register-heavy kernel step several times slower than
  `safety`'s load kernel (8,192 lanes capped at 1,024 steps took 3.6-4.2 ms, where `safety::worst_ms` said 2.2). So
  the bound (`resident_metal::worst_case_ms`) takes 1.5 us per step for the latency and derates the throughput side 8
  times: 24.6 ms per buffer, every lane out of fuel.
- *GPU = twin:* `ECHK_DRAIN_GPU=N` (first N drains per worker, 0 all) sends drains to a GPU thread in batches of 256
  and compares every lane with the twin. First runs 2 and 64 drains at `CONCORDE_GPU_MAX_MS=100`, then the selection
  (49,546 lanes) and std hello (203,001 lanes): 0 differ; on std hello 202,981 lanes finished and 20 stopped by fuel
  (the long chains, and lanes past their free steps in the same buffer after the pool was emptied), 136.7 ms in 883
  buffers. `tests/resident_drain.rs`: the twin against `Infer::drain` on a hand-made table with every case of the
  step, the GPU against the twin there, a lane that runs out of fuel (same status, steps, fuel and table on both), and
  every drain of core's selection (22,295 lanes, 0 differ).
- *What it is for:* nothing calls it on the build path yet. A drain on the GPU is a round trip per drain for the CPU
  checker (26 ms summed of CPU work, 2-3 drains per round); it pays only inside a resident round.
- *What a resident round's drain costs* (`ECHK_DRAIN_GPU_ROUND=k`: the k-th drain of every chunk of the build in one
  batch, one worker, the GPU 49-72% busy with other processes): the first drain (after generation) 54,268 lanes in
  23.2 ms, the second 26.6 ms, the fifth 14.2 ms; the slowest buffer 4.5-10.4 ms. Against that, all 33,209 drains of
  the CPU check take 26 ms of CPU time (under 2 ms of wall on 16 threads). The time is the long lanes (their
  latency) and the kernel's low throughput, not the bulk: 99.6% of lanes take at most 127 steps. With about 3 drains
  per round and up to 29 rounds per chunk, drains in this form would cost more than the whole CPU check. Before the
  drain can sit in a resident round: one dispatch per round for all lanes, long lanes kept off the GPU (bounded by a
  low cap and drained on the CPU beside, or shortened: the long ones walk variable chains of up to 1,519 links again
  for every pair, which path compression in `shallow` would remove, on the CPU too, at the price of variable tables
  that are equivalent but no longer equal to `Infer::drain`'s), and lanes sorted by size so a SIMD group's lanes take
  similar time.
- *Measured with all three* (`ECHK_DRAIN_GPU_FAST=1`, `resident_metal::Limits::FAST`: 1,024 steps per lane, 64 free,
  up to 65,536 lanes in one dispatch sorted longest first; 10.9 ms by construction): the whole build's first drain in
  6.0 ms, the second 3.7, the fifth 3.1, in one dispatch each; 0 lanes differ from the twin, and 44-148 lanes (0.1-0.3%)
  leave for the CPU. **This is the decisive number for the design.** A chunk's check is a chain of about 3 drains per
  round over up to 29 rounds: some 90 dependent drains, each 3-6 ms on the GPU, where the whole CPU check takes about
  31 ms of wall. A GPU step of this branchy code costs about 0.5-3 us against about 16 ns on a CPU core, so the round
  structure cannot be carried over drain for drain. A resident check that wins needs a drain of about 0.1 ms (a
  parallel unification over all pairs in a few passes, binding by smallest id with path compression, so typed results
  equal but variable tables only equivalent; long chains gone) and fewer dependent steps per chunk, before any of the
  other pieces (items, calls, methods, solver) are worth moving.

(Fixed since: `driver::STALE` sends coercions and tuple fields to the CPU rule, and the lockstep path equals the CPU
path again, std hello byte-identical.)

**Second piece: the drain as parallel unification** (step b, 2026-12-12; `gpu::punify`, `shaders/check_punify.metal`,
`gpu::punify_metal`; the lead's decision: variable tables may be only equivalent, typed results, verdicts and binaries
must stay identical). One thread per queued pair of a whole round (every chunk at once), each unifying its pair to the
end on a stack of its own (32 pairs; kids in place, not in later passes): a variable is bound by compare-and-swap of
its root from `UNSET` (the loser goes on with the winner's binding), two unbound roots link the larger key to the
smaller (class first, then id: the root `Infer::step` keeps), and walking a chain points each link at the root. What
does not fit, or is left when the thread's 256 steps run out, goes to the next pass; a command buffer runs four passes
(the later ones dispatched from a count on the GPU) and a cycle check of the bindings made, 27.2 ms at worst by
construction (1.5 us per step, throughput derated 8 times, at most 65,536 pairs per buffer).

- *What is order-dependent, and goes to the CPU.* Whether two types unify does not depend on the order; three things
  do, and each marks the pair's drain (the host drains it again sequentially, from its state before): a mismatch
  (which side the variable keeps), a loose equality reached through a variable (two parameters of one index with
  different ids, two error types, loose consts: the variable keeps whichever came first; this made
  `IntoBounds::intersect`'s `T` print as another parameter of the same index), and an alias pair reached through a
  variable (the variable keeps the projection or what it normalizes to). A pair reached without any variable is
  order-independent and not marked.
- *Twin = CPU, on typed results* (`ECHK_PAR_DRAIN=1`, the checker drains this way; `ECHK_PAR_CHECK=1` also runs the
  sequential drain on a copy of every accepted drain and compares every variable's resolved type): the selection,
  9,373 drains, 282 redone, the 9,091 others 0 differ, the oracle report and every node's type identical; std hello,
  38,007 drains, 916 redone (679 met a mismatch, 194 an alias through a variable, 43 a loose equality, 0 a cycle), the
  37,091 others 0 differ, and the type-check hashes and the executable identical with and without the switch. Every
  drain finishes in the first pass: at most 24 steps per thread, chains of at most 16 links (the sequential drain walks
  up to 1,519).
- *GPU = CPU* (`ECHK_PUNIFY_GPU=all|k`: drains also run on a GPU thread, each one the GPU did not mark compared with
  the sequential drain variable by variable): the selection, all 9,373 drains, the 9,091 unmarked 0 differ (the GPU
  marks the same 282); `tests/resident_drain.rs` on a hand-made table and on core's selection.
- **A whole-build drain round on the GPU** (`ECHK_PUNIFY_GPU=k`: the k-th drain of every chunk of std hello in one
  batch, one worker, the GPU 54-84% busy with other processes; 0 drains differ in every round): the first drain
  (generation's equalities, 626,869 pairs) 1.93 ms in 10 command buffers of 65,536 pairs (the slowest 0.21 ms); the
  second 148,179 pairs, 0.30 ms in 3 buffers; then 29,109 pairs 0.054 ms, 18,237 pairs 0.092 ms, 55,192 pairs 0.052 ms,
  22,734 pairs 0.053 ms, one buffer each. **So yes, about 0.05-0.1 ms per round after the first,** against 3-6 ms for
  the sequential lanes of step one: every pair completes inline in a few steps, so a round costs one thread's few
  steps plus the dispatches (eight per buffer, most of them empty passes). The first drain is 1.9 ms because of its
  size and the per-buffer cap the bound sets; it happens once per check.
- *What stands in the way of the resident round now:* the redone drains. Over the whole build 2.4%, but 14-19% of the
  drains in the rounds right after the first (most chunks have one body with a real mismatch). Redone per drain they
  would be a host round trip in most rounds; per body, on the GPU, they could use the sequential lanes of step one
  (exact) for only the marked bodies' pairs, from a copy of those bodies' variables (marks per body instead of per
  drain, a per-variable body table). Then items, calls, methods and the solver (step c).

**Rules touched:** none. `Infer::drain` counts its drains and takes the parallel path only with `ECHK_PAR_DRAIN=1`
(off by default); the sequential drain is unchanged (`drain_seq`).

**The exact drain round on the GPU** (step 1 after b, 2026-12-12). Marks are per body now (a pair's tag is the body of
the first variable in it; the checker keeps a variable-to-body table when `ECHK_PUNIFY_GPU` is set), and the same
command buffer redoes the marked bodies: their binds are undone (every bind starts from `UNSET` and is logged with its
body; chains are compressed only over links older than the round, a stamp per variable says which, so nothing stays
that skips an undone bind), then their pairs, grouped by body in their order, run as lanes of the sequential kernel
`chk_drain_lanes`, exactly as the CPU. A body longer than 1,024 pairs, a lane out of fuel or a full buffer would leave
its drain to the CPU; none did. 38.1 ms per buffer at worst by construction.

- *Exact:* the selection, all 9,373 drains on the GPU, 553 bodies redone there, 0 left to the CPU, every drain equal to
  the sequential drain variable by variable; core's selection the same (4,315 drains, 333 bodies redone; the test);
  std hello's whole-build rounds the same (12, 1,705, 205, 140, 81, 53 bodies redone in the drains measured below).
- *Cost per round* (std hello, the k-th drain of every chunk in one batch, each batch run 9-15 times warm in one
  process, the GPU 45-63% busy with other processes; min / median): the first drain 0.60 / 0.60 ms (10 buffers); the
  second 0.54 / 0.98 ms (3 buffers); then 0.18 / 0.32, 0.22 / 0.25 (0.05 / 0.15 without the redo), 0.35 / 1.65, 0.47 /
  0.54 ms (0.22 / 0.23 without). **So no, not 0.1-0.2 ms with the exact redo:** about 0.25-0.55 ms (median) for a
  round, of which the redo is 0.17-0.3 ms. The time is the longest redone lane: a marked body's pairs, 37-187 of them,
  take 63-340 steps of the sequential drain on one thread, at about 1 us a step for this branchy code. Most marks are
  real mismatches (74% of the redone drains of the whole build), 1,705 bodies in the second drain alone.
- *What that means for (c):* a chunk's check is about 3 drains a round over up to 29 rounds, so drains alone would be
  some 20-50 ms on the critical path at 0.25-0.55 ms each, against about 35 ms for the whole CPU check (16 threads).
  The drain only stops being the obstacle if the mismatching bodies stop needing a sequential redo: fewer mismatches in
  the CPU rules (what do the 1,705 bodies of the second drain mismatch on?), or a redo of only the variables a mismatch
  touches instead of the whole body's pairs.

### Param envs ahead of time (`concorde_check::gpu::env`)

The profile's largest item (24%) was `Solver::env_of_def` per body: every fn re-elaborated its parents'
where-clauses. A def's env is a function of the *contributors* on its parent chain (at most 8 defs): traits
(`Self: Trait`) and defs whose predicate rows become clauses. Defs with the same contributor list get the same clause
list, clause for clause. So:

1. One table pass over all defs: contributes or not; per def its contributor list (bounded walk, 8 steps).
2. One `Solver::env_clauses` call per distinct list, on scoped threads (env `i` on thread `i % T`, each thread
   interning into its own clone of the base interner), then `gpu::import` copies the new types into the base
   interner in env order (deterministic whatever the timing). The import makes the same interner calls as importing
   every clause in env order, split in three (2026-12-10): each worker marks its clauses with a top-level type or list
   it had not met before (`fresh_clauses`), the serial import takes only those (15 -> 5 ms for std hello's 483k
   clauses), and each worker then rewrites all its clauses by memo lookups (`imported_clause`). One thread goes through
   the same path, so the ids do not depend on the thread count.
3. `install` puts the table on `World` (`envs`, `env_of`); every solver reads it in place (env ids `1..=envs.len()`
   are the world's, a solver's own additions come after them), so `Chk::new`'s `env_of_def` is a lookup and
   `Solver::new` copies nothing (copying the 8.3k envs, 488k clauses, cost ~3.6 ms per solver: per checker worker and
   per lowering shard). Defs outside the table still get their env built lazily, as before.

Also in T3: the clause de-duplication in `env_clauses` / `add_item_bounds` was a linear `contains` per insertion
(envs reach 650 clauses); it is now a hash set beside the vector, same order. Measured on the 10,724-body selection
(under load): 3,960 distinct envs for 10,724 bodies (126,687 clauses, at most 607 in one); for all 44,281 fns of the
std graph 8,087 envs (474,631 clauses, 11,149 contributing defs, 6,266 new types). Building them: 127-137 ms on one
thread (197 ms before the de-duplication fix), 45 ms on 8 threads, 35 ms on 18; the bodies' 3,960 envs take
15-18 ms. With the table, `exec::run` takes 179-180 ms on 1 thread (245-251 without), 50.6 ms on 8 (62.8), 55.7 ms
on 18 (65.9): more than the env time itself, because bodies that share an env now share solver cache entries.
Results equal `exec::run`'s for every body (`check --envs`; before the const-parameter fix above, two bodies differed: `map_windows::{impl#6}::next` and `core_simd::vector::{impl#5}::partial_cmp`, both reading a type id as a const list id). Still on the CPU:
per-thread interner clones (about 1.2 ms each) and the serial import bound the scaling; the GPU version of step 2
needs the GPU interner (the next step).

Beside the check (`build_beside_then`, speed6, 2026-12-13) the workers take their envs in blocks of 8 in env order
(so that `fresh_clauses` still holds), the last worker to finish imports, the others wait for it and then rewrite the
parts with it (the importer too), and whoever rewrites the last part assembles the table and hands it to the check:
with the check on every core, each hand-over between threads waited for one. Until the driver's tables are done the
workers run at the utility class (`low`), on the cores the tables leave idle. A def's contributor list is named by its
innermost contributor when its whole chain is within the 8 steps (always in std), so the lists are not hashed.

In the driver (`concorde scoreboard`, std hello, all 52,988 bodies) the table for every def with a body is built
during body preparation, on threads of its own (40-52 ms, overlapped). It is **on by default** since 2026-12-10
(`CONCORDE_ENV_TABLE=0` turns it off). Medians of 5 runs under load: 8 threads, check 225 ms against 245 without,
preparation 213 against 201; 18 threads, check 237 against 246, preparation unchanged. Verdicts are identical. The
table shifts interner ids; the 30 M1 binaries and the std hello binary are byte-identical with and without it. (For a
while on 2026-12-10 std hello's bytes differed: `TypeId::of` was lowered as the type's interner id; it is now a 128-bit
hash of the type's structure, `concorde-lower` `canon::type_hash`. `CONCORDE_LOWER_FUNCS=<file>` lists every function's
op hashes to find such a difference.) Since 2026-12-10 the CPU check also starts before the table is done (workers build
the envs they need until it is ready, then switch to it; `CONCORDE_ENV_TABLE=first` builds it first): the results and
the interner are those of building the table first (`concorde-check` `typed_run.rs`). (Before
the const-parameter fix, 3 M1 binaries changed with the table: the shifted ids changed which list a dangling const id
read, not any id order in lowering.)

### Coroutines and async (agent "async", 2026-12-12)

76. **Coroutine types** (`concorde_ty::consts::coro`, `Tcx::coro_of`): `CLOSURE(def, [parent args.., (UINT0 + flavor,
   yield), fn(resume) -> return, upvars])`; flavor 0 a `#[coroutine]` closure (`Coroutine<R>`), 1 `async` (`Future`,
   resume `ResumeTy`, yield `()`), 2 `gen` (`Iterator`, resume `()`, return `()`), 3 `async gen` (`AsyncIterator`, rule 145).
   Everything that handles closures (renumbering, merge, captures, canonical forms) handles them as closures; where
   they differ, `coro_of` says so. Completion (`typed.rs`) keeps the marker in the kind slot, its yield type resolved.
77. Solver (`builtin.rs`): **the builtin impl of the flavor's trait** (`Coroutine<R>` with `R == resume` as its nested
   equality, `Future`, `Iterator`, `AsyncIterator`), `Sized` and the marker traits; **no `Fn*`, `Copy` or `Clone`**
   (`fn_sig` is `None`); projections `Yield`, `Return`, `Output`, `Item`, and `DiscriminantKind::Discriminant` `u32`.
   `resume` / `poll` / `next` resolve to `Instance::Shim { builtin: "coroutine" }`. Lang items `coroutine`,
   `coroutine_yield`, `coroutine_return`, `future_output`, `async_iterator` (`World::lang_def` is a `LangDefs` now:
   more than 32 entries).
78. **A closure with a `yield` of its own is a coroutine** (`closure.rs`, `coroutine.rs`, `has_own_yield`): its one
   parameter is the resume type (none: `()`). `yield v` coerces `v` to the yield type and has the resume type
   (`gen_yield`); `return` and the body's value go to the return type (`closure_ret_of` stops at closures and
   `async` / `gen` blocks; so do `break` and `continue` targets).
79. **`async` and `gen` blocks are closure-like** (`gen_coro_block`): the node has the coroutine type, the block's
   value coerces to the return type (a tail with `c = 1` like a closure body; without a tail, the `BLOCK` item decides
   `()` / `!` into a variable that coerces at the last statement: `return` may have decided the type). Captures are
   analyzed as for closures (`capture.rs`, `capture_use.rs`: an inner block's captures are uses of the outer one's).
   The lockstep kernels send such `BLOCK` items (`a` set) to the CPU.
80. **`e.await`** (`gen_await`): `<<E as IntoFuture>::IntoFuture as Future>::Output`, two queued projections; only
   inside an `async` block.
81. **`async fn` / `gen fn`** (`prep/synth.rs`, `synth_async`; `prep/flatten.rs`): the signature's output (an error
   for `async fn` from the header kernel, whose return type node's type is read back with `Dump::out_of`) becomes an
   opaque `impl Future<Output = T>` (`impl Iterator<Item = T>`); the body's root block is an `async move` (`gen move`)
   block whose captures are every parameter by value, first and in order, used or not (`capture.rs`, `param_moves`):
   a plain binding as itself (rustc's `let p = p;`), any other pattern (`_`, `ref x`, tuples) as the whole parameter
   (the `PARAM` node; `coroutine::async_param_whole`), whose bindings are then the future's own (rustc's `let __arg =
   __arg; let <pat> = __arg;`). **`async` closures** (`prep::flatten::mark_async_closures`): a closure whose body is a
   block returns it as an `async` block that is not `move` (the future borrows the closure's captures, as an
   `AsyncFn` call does) and moves the closure's parameters in the same way. `AsyncFn*` bounds are not supported yet.
82. **A `Coroutine<R>` obligation on a coroutine is evaluated** (`fire_oblig.rs`, like the `Fn*` ones on closures): its
   nested equality binds the resume type (`|a| { .. }` resumed with `resume(5u8)`).
83. **Bodies**: a trait bound's associated bindings in a body type (`Box<dyn Future<Output = u32>>`) are `lower_dyn`'s,
   not unsupported (`lower_ty.rs`, `genr.rs`); `Pin<Box<?T>>` to `Pin<Box<dyn ..>>` is an unsizing that waits for `?T`
   in phase 0 (`fire_basic.rs`, `pin_unsize`; `Box::pin(fut)` into a pinned object). The oracle comparison counts an
   `async` / `gen` block's type as non-semantic ("coroutine block": rustc types the desugared body's block by its
   value).

### Lowering-side rules (agent "lower2", 2026-12-12)

100. **Trait upcasting is an unsizing** (`unsize.rs` `is_upcast`, `fire_basic.rs`): `&dyn Sub` to `&dyn Super` (two
    object types with different principals), and the same behind raw pointers, `Box` and other `CoerceUnsized`
    structs, records `Unsize` instead of unifying the object types (which made the call use the subtrait's vtable).
101. **`become f(..)`** (`genr.rs`, `genr_ctl.rs` `gen_jump`): typed like `return f(..)`: the call coerces to the fn's
    return type, the expression is `!`.
102. **`&T` to `*const dyn Tr` and `&S<T>` to `*const S<dyn Tr>`** (`fire_basic.rs`, reference to raw pointer): an
    unsizing (`Deref`, `Borrow`, `Unsize`, then `MutToConst`), waiting in phase 0 for a source still unknown; it was a
    unification, so `let p: *const dyn Tr = &x` typed `x` as the object. A struct tail that is a literal's class
    variable unsizes without waiting (`&Foo { a: 1, inner: 32 }` as `&Foo<dyn Get>`).
103. **Negative float literal patterns** (`prep/flatten.rs`): `-0.25` flips the sign bit of the `f64` pattern (it took
    the integer negation of the bits).
104. **Vtable segments** (`solve_cpu/resolve.rs`, `vtable_segments`): rustc's layout, see `LOWER.md` ("The lowering
    groups of the 2026-12-12 sweep"); supertrait refs are normalized (`super_refs_norm`).

### Ergonomic clones (agent "front4", 2026-12-12; rules 120-139 are front4's)

120. **`x.use`** (`E_USE`, `genr.rs`): the operand's type. Captures (`capture_use.rs`, rustc's `consume_clone_or_copy`):
   a `Copy` operand is a copy, a `UseCloned` one a shared borrow (a plain closure that only `.use`s an upvar borrows
   it and clones per evaluation, rustc #157141), anything else a move. Lowering (`expr_cast.rs`, `use_expr`): a
   `UseCloned` non-`Copy` operand is `Clone::clone(&x)`, else the operand's value.
121. **`use || ..` closures** (`F_CL_USE`, `capture.rs`): capture as a `move` closure does (rustc's
   `adjust_for_use_closure`: by value, truncated at the first deref); lowering (`closure.rs`) clones a by-value capture
   whose type is `UseCloned` and not `Copy` into the closure instead of moving it (rustc's `ByUse`).

### `AsyncFn*` and `async` closures (agent "async2", 2026-12-12)

140. **Builtin `AsyncFn` / `AsyncFnMut` / `AsyncFnOnce`** (`builtin.rs`; lang items `async_fn*`, `call_ref_future`,
   `call_once_future`, `async_fn_once_output`): a closure, fn item or fn pointer as for `Fn*` (the closure kind
   decides which), plus `output: Future` for fn items and pointers (rustc's `AsyncClosureCandidate`; not for a closure,
   whose output may still be open, nor for an opaque output, whose bounds only a goal that mentions it sees).
   Projections: `CallRefFuture` is the output; `CallOnceFuture` and `FnOnce::Output` of an `async` closure are its
   **by-move future** (`by_move_future`, below), of anything else the output; `AsyncFnOnce::Output` is
   `<output as Future>::Output`, read off an opaque output's bounds directly (an `async fn` item). `async_call*` of a
   closure resolves like `call*`; `Fn*::call*` and `AsyncFnOnce::async_call_once` of an `async` closure are the
   `closure_once` shim (it builds the by-move future).
141. **Calls through `AsyncFn*`** (`fire_call.rs`, `overloaded_call`): after `Fn`, `FnMut`, `FnOnce`, the call tries
   `AsyncFn` (`async_call`, output `CallRefFuture`), `AsyncFnMut`, `AsyncFnOnce` (`CallOnceFuture`); an `async`
   closure callee tries `AsyncFn*` first (rustc's `try_overloaded_call_traits`). `AsyncFn*(A) -> R` binds
   `AsyncFnOnce::Output` (`synth.rs`, `bound_rows`; the header kernel's `find_assoc` walks the supertraits already).
   A captured callable called through `AsyncFn*` is used by reference, mutably or by value (`call_trait_kind`), and
   `AsyncFn*` obligations give a closure its expected kind (`expected_kinds`) and are evaluated (`fire_oblig.rs`).
142. **`async` closures** (`prep::flatten`, `closure.rs`): a body that is not a block becomes the tail of a synthetic
   `async` block (`async |x| x + 1`); the closure returns its body's coroutine (unified, not coerced); `-> T` is the
   body's value type (`Chk::async_ret`, read by `gen_coro_block`). The body's marker is `(UINT0 + ASYNC, (), INT0 +
   CL_BODY)` (`CoroCk::marker`; completion keeps it). The **by-move future** is `CLOSURE(body def, [parent args..,
   (UINT0 + ASYNC, (), INT0 + CL_MOVE), body sig, (closure, args)])`: it owns the closure and the call's arguments;
   completion leaves its kind and upvars alone (they are not the body's).
143. **Closure kinds of `async` closures** (`capture.rs`): an `async` closure takes the kind an expected bound gives
   only when it is a call's argument (rustc reads it off the type expected at the closure expression: `let c = async
   || ..; once(c)` keeps the kind of its body, so its `FnOnce` call makes a `{{call_once}}` future). A `FnOnce` one is
   consumed by its call: its body block is analyzed again with the closure's by-value captures (`owned`) as `move`
   places, so the future owns what it would have borrowed from the closure (rustc's captures of a `FnOnce`
   coroutine-closure's coroutine).

144. **`impl Trait` in an `async fn`'s output** (`synth.rs`, `synth_async`): the output type (read off the return
   type node) gets the opaque types `synth_params` made for its `impl` nodes, so the future is `impl Future<Output =
   impl Display>`; in the defining body the opaques of a bound's term are opened too (`opaque_body.rs`). The lowering
   reveals such an opaque at its place in the body coroutine's return type (`Cx::async_output_opaque`), and an
   `impl Trait` of a trait method's output (an `async fn` in a trait) by the method the arguments select (an impl's
   overriding one returns its own type there).

145. **`async gen` blocks and fns** (`coroutine.rs`, `synth.rs`): flavor 3, resume `ResumeTy`, return `()`; `yield v`
   has type `()` (the resume argument is the next poll's context, which `await` reads), `.await` is allowed; `async
   gen fn f() -> T` returns `impl AsyncIterator<Item = T>`. Postfix `x.yield` parses as `yield x` (`concorde-syntax`,
   `define_postfix`: an `E_YIELD` wrapped around the receiver, `F_HAS_VALUE`).

146. **Block divergence** (`fire.rs`, `fire_block`, `operand_diverges`): a block without a tail is `!` when a
   statement's expression or a `let`'s initializer has type `!` or evaluates an operand of type `!` unconditionally
   (a tuple, array, repeat, call, method call, struct literal, operator other than `&&` / `||`, field, index, cast,
   reference or unary operand): `let _x: (String, !) = (String::new(), return v);` (issue 93161). A `let`'s
   initializer whose type is still open does not hold the block back. A coroutine block without a tail coerces its
   `()` / `!` at its last statement, a `let`'s initializer too (`genr_ctl.rs`): with only `let`s its return type was
   unified with the block's `!`, and the `return`'s value was lost.
200. **Expected types of `if`, `match`, `loop` and blocks** (`genr_ctl.rs`, `expect_has_type`; agent "sweep2"): an
   expression checked against a known type (an annotated `let`'s initializer, a `return` operand: rustc's
   `ExpectHasType`) that is an `if` with `else`, a `match`, a `loop` with a `break` or a block (plain or labeled) has
   that type, as a fn body's tail already did: the arms and `break` values coerce to it one by one (rustc's
   `CoerceMany` target), a block's tail coerces to it. The arms coerced into the `if`'s own
   variable, which the first arm decided, so `let d: &dyn Debug = match r { Ok(ref s) => s, Err(_) => v }` unsized
   only one arm: the other kept a thin pointer read as a fat one (std's `Debug for process::Output` printed a `&str`
   with `Vec<u8>`'s vtable, `stdout: []`). Oracle: 10,269 bodies fully exact (was 10,268), 189 semantic (was 190).

### Fn delegation (agent "deleg", 2026-12-12; rules 180-199 are deleg's)

`reuse path [as name] [{ target }]`, `reuse prefix::{a, b as c} ..` (fn_delegation), as rustc desugars them
(`-Zunpretty=hir` shows the generics and the body it makes). The front makes each delegated fn an `FN` of the merged
arena (`concorde-front/src/splice/deleg.rs`), so it has a def and a name like any fn; `prep/deleg.rs` does the rest.

180. **The callee** (`synth_deleg`, `concorde_resolve::twin::resolve_item_path`): the path (a list's prefix and the
   suffix) resolved in the value namespace where the delegation is written: the items and `use`s of the blocks around
   it, its generics, its module; `<T as Trait>::f` is the trait's item. Delegated fns that read another (their callee,
   or in a trait impl the item they implement) are made after it; a cycle is an error.
181. **The signature in a trait impl** (`in_trait_impl`): the implemented trait item's, with the impl's trait
   arguments; its own generic parameters are copies of the trait item's (constness and names), its own where-clauses
   are the item's, so instantiated. The call passes the delegated fn's own parameters on to the callee's own ones
   when the path gives none and the counts of parameters a path could give agree (`impl Trait` parameters are not
   such): `to_reuse::foo::<'x, 'y, AA, BB, NN>()` in rustc's HIR.
182. **The signature elsewhere** (`elsewhere`; a module, a block, a trait, an inherent impl): the callee's, its
   parameters the path does not give becoming the delegated fn's own, in rustc's order (lifetimes are erased): a trait
   method's `Self` (a parameter of its own, named `This`, outside traits and impls; there `Self` is the context's
   `Self` or self type, even when `<T as Trait>::` names another type for the call), the trait's parameters, the
   callee's own, its `impl Trait` parameters last (never given). The where-clauses are the callee's and its trait's
   (and the trait's parents'), instantiated; `Self: Trait` only for a `Self` of its own (an inherent impl's delegation
   to a trait method holds for a self type that does not implement it: rustc). Turbofish on the delegated fn fills
   its own parameters as on any fn (`gen_misc.rs`). Rustc's `inherit_sig_for_delegation_item`.
183. **The body** (`deleg_body`): `{ target statements; callee(arg0, arg1, ..) }` with the parameters as locals, the
   callee path's arguments fixed as rules 181-182 say (`Deleg::args`, applied where the checker types the callee path,
   `F_DELEG_CALLEE`). With a target block its statements come first (their locals live to the end of the fn, so they
   drop after the call) and its tail is the first argument, with `self` (unresolved by the body resolver, which saw no
   `self` parameter) the first parameter (`fix_self`). A list's or glob's callee without `self` drops the target
   (rustc: "delegation's expression is removed from static functions").
184. **The receiver** (`fire_call.rs`, `F_DELEG_CALL`; `probe.rs`, `probe_fixed`): when the callee takes `self` and a
   target gives the first argument, it is a method receiver with the callee as the only candidate (rustc's
   `ProbeScope::Single`): the first autoderef step and mode (by value, `&`, `&mut`) whose adjusted type the callee's
   `self` accepts, its trait holding; the adjustments are recorded as for a method call. So `self.0` of a `Box<Box<F>>`
   field reaches `F`'s method, and an inherent method of the same name is not taken.
185. **Method indices** (`install`): a delegated fn that takes `self` (in a trait impl: when the trait item does)
   enters `methods_by_name` or `inherent_methods` as `facts_world` would have put it.
186. **Glob delegation** (`reuse prefix::* { target }` in an impl; `reuse impl Trait for T { target }`, which is
   `impl Trait for T { reuse Trait::* { target } }`): one delegated fn per fn of the trait the prefix names that the
   impl does not define itself (written fns and other delegations win). The front needs the names before resolve, so
   the splice finds the trait by its name (`concorde-front/src/splice/deleg.rs`, `Globs`: of the glob's crate first,
   then one whose module holds the glob); after resolve `check_globs` fails the build when the path's trait (the
   impl's for `reuse impl`) has a fn the impl does not define, so a wrong guess cannot fall back to a default method.
187. **`Self` through the target** (`deleg_body.rs`, `Deleg::mapped`, `Deleg::wrap`): in a trait impl, with a target,
   every argument after the first whose type in the trait item mentions `Self` is the target's tail too, with `self`
   that argument (the target's statements run once per mapped argument, in order, before the call); with a receiver
   probe, such an argument is adjusted like the receiver toward the callee's input with the receiver's bindings
   (`probe.rs`, `adjust_to`; a plain coercion when that input is not known yet). An output that mentions `Self` is
   `From::from(Self(call))` (`Self { field: call }` for a named field), the field the one the target's tail reads off
   `self` (`self.0`, `*self.0`, `self.0.a.b`). The first copy of the target takes the body records, the others its
   resolutions node by node (`finish`). Rustc's self mapping (tests/ui `delegation/self-mapping-*.rs`).
188. **Errors**: a delegation whose path names no fn, whose callee has no signature, whose trait impl has no item of
   its name, a cycle, a wrong glob guess, or an output mapping without a field fails the build with its reason
   (`resolve_flat`), not as a stub.

### `for await` (agent "deleg", 2026-12-12)

189. **`for await pat in head body`** (`prep/for_await.rs`, async_for_loop): flattened as rustc lowers it, `match
   IntoAsyncIterator::into_async_iter(head) { mut iter => ['l:] loop { match poll_fn(|cx|
   AsyncIterator::poll_next(Pin::new_unchecked(&mut iter), cx)).await { None => break, Some(pat) => body } } }`: the
   iterator stays in place in the coroutine and each step awaits its `poll_next` (rustc awaits `poll_next` itself;
   `poll_fn` polls it the same way, so the existing `.await`, closures and coroutines carry it). Flattening has no
   defs: its paths hold placeholders that `resolve_flat` replaces (`Body::wk`).

### Type errors fail the build (agent "strict", 2026-12-12; rules 240-259 are strict's)

Before, a body whose types did not check could still be lowered and run: unification failures were only counted
(`stats.mismatches`), an obligation that did not hold, a projection that did not normalize, a call with the wrong
number of arguments, a pattern that did not fit or an item still undecided after the last phase were dropped silently,
and only an unsupported construct, an error type or a variable left made a body unclean, which the driver counted but
lowered anyway (a user fn failed only when lowering itself failed on it; a generic or unreached one never did).

240. **Every give-up is a type error of its body** (`errors.rs`, `Chk::type_err`): the failed unifications of the
   drain with the node that queued them (`Infer::eq_org`: each queued pair carries its origin, the node whose
   generation or item runs, `Infer::cur_node`; the kids of a pair inherit it; `Infer::fails`), and at the items
   `ARGS` (argument count), `CALL` (no `Fn*` impl), `PROJ` (a projection that does not normalize), `DEREF`, `PAT` (a
   pattern of another shape than the matched type, too few or too many sub-patterns, `&p` against a non-reference),
   `OBLIG` (`T: Trait` is `Err`), `STUCK` (an item alive after the last phase; an obligation is asked once more on
   the final types first). A pending item carries the node that made it (`Chk::pend_org`) for the ones without a
   node of their own. The results carry them printed (`TypedBody::errors`, with the unsupported reason and the first
   node with an error type or a variable left), and the verdict is `Verdict::TypeError` (after `Unsupported`, before
   `ErrorType` / `InferLeft`).
241. **The user crate's type errors fail the build** (driver `errors.rs`): each is printed as `error: <message>` and
   `--> file:line:col (in `item`)` (the node's first token, through macro expansions to the outermost call site),
   then the build fails. Bodies the preparation could not make fail the same way. `concorde scoreboard`
   (`keep_going`) notes them and goes on. The std graph's are counted on the scoreboard (`failures: check`) and
   lowered as before (a body that is unsupported is a stub that traps; the driver warns when main reaches a stub:
   `vec-macro-no-std.rs`). `CONCORDE_TYPE_ERRORS=<file>` lists every error of every crate (`crate, kind, item, place,
   message, node`).
242. **A unification that fails because one side is `!` is not an error** (`Infer::fail`): rustc coerces a `!` value to
   any type wherever an expression meets its expected type, where this checker often unifies (a block and its tail,
   a coercion site decided early, `if c { panic!() }`). The other direction, a value where `!` is expected (`fn f() ->
   ! { 5 }`), is reported by `fire_coerce`.
243. **A diverging block without a tail keeps a type already decided** (`fire_block`): its `!` coerces to it.
244. **`rest @ ..` in a slice pattern is not an element** (`fire_pat`): it was unified with the element type and with
   the sub-slice type, and one of the two won by order.
245. **A deref coercion follows up to 64 steps** (was 8: `&&&&&&&&&&&&str` to `&str` in `spec_to_string`).
246. **`m!(..);` as a statement: the last statement of its expansion has the semicolon** (`prep/flatten.rs`,
   `semi_last`; was only for `STMT_SEMI` wrapping an `E_MACRO`, not for `STMT_MACRO`): `force_eval!(x + y);`
   (`unsafe { read_volatile(&$e) }`) was a non-tail expression statement, forced to `()`, so `read_volatile::<()>`
   read nothing.
247. **Dropping auto traits is a coercion** (`unsize.rs`, `drops_autos`, `adt_drops_autos`): `&(dyn Tr + Send)` to
   `&dyn Tr`, `&S<dyn Tr + Send>` to `&S<dyn Tr>`, `Box` / `Arc<dyn Tr + Send>` to `..<dyn Tr>`: the same pointer and
   vtable, a reborrow (no `Unsize` adjustment); the objects' arguments and binding terms unify. Unification compares
   auto traits as a set (`impl dyn Trait + Send + Send`). The unstable `reborrow`: `CustomMut<T>` coerces to
   `CustomRef<T>` when `CustomMut<T>: CoerceShared<CustomRef<T>>` (`coerces_shared`).
248. **A byte string pattern against `&[u8]` is that slice** (`fire_pat`, rustc's `check_pat_lit`); elsewhere `&[u8;
   N]`.
249. **`&[T; N] as *const U` unifies `T` and `U`** (`fire_cast`, rustc's array-pointer cast: `&[] as *const _` into
   `*const i32`). (Casts to `*const _` / `*mut _` waiting for the expected type: main's rule, phase 2.)
250. Solver: **two trait refs of an object that fit a goal with different bindings are ambiguous** (`step_trait.rs`,
   `lone`): `dyn Both: PartialEq<?R>` with `trait Both: PartialEq<Foo> + PartialEq<Bar>` bound `?R = Foo`.
251. Solver: **a builtin candidate without nested obligations beats an object candidate** (`assemble.rs`,
   `winnow_static`): `dyn Iterator<Item = char>: MetaSized` was ambiguous between the builtin impl and the object's
   elaborated supertrait.
252. **Not reported**: a `Sized` / `MetaSized` / `PointeeSized` obligation on a type still unknown (a variable left in a
   node's type is reported as such); patterns their parent relates (a struct pattern's fields, the path of a struct
   or tuple-struct pattern), which never fire.
253. **Off by default, `CONCORDE_STRICT_ALL=1`** (`Chk::lenient`): mismatches inside a destructuring assignment with a
   rest (`(a, .., b) = t`, `[c, ..] = a`): the checker types the left side as an expression (the `..` a
   `RangeFull`); the lowering destructures by the right side's type, so the programs run right (m4
   `f30_patterns_assignees`).
254. **A bound the solver answers `No` for is off by default too** (`fire_oblig`; `CONCORDE_STRICT_ALL=1`): the solver
   also says `No` for bounds that hold (`i32: MetaSized`, `String: Default`, `Chars: DoubleEndedIterator`,
   `dyn Debug: TryAsDynCompatible` in m4/m8 programs that run right). With the flag, `need_copy(String::new())` is
   rejected; without it, it builds as before. An `Err` (the solver cannot answer) is reported (`ek::SOLVER`), and so is
   a `No` when a stuck obligation is asked again on the final types. Also off by default: an obligation still
   ambiguous on types inference settled completely (the solver's gap, rustc decides it: overlapping impls of a
   `#[marker]` trait), and a mismatch one of whose sides the header lowering left unsupported (`{unsupported:..}`: an
   `impl Trait` type alias, a default with const parameters).
255. **A deref of a type parameter or alias goes through `<P as Deref>::Target`** (`deref_step`; was only ADTs):
   `fn f<P: Deref<Target = u32>>(p: P) -> u32 { *p }` had no deref (the result was the node's variable, unified later
   by luck), as `Pin::as_ref`'s `&*self.pointer`.
256. **An obligation on a trait alias is not checked** (`fire_oblig`; the solver has no rules for one: `T: Thin` was
   `No` everywhere `ptr::null::<T>()` is called).
257. **An unsizing to `dyn Tr` with a known source checks `Src: Tr`** (`unsize_hint`; it was registered only when the
   source still had variables): `let b: Box<dyn Display> = Box::new(NotDisplay)` is rejected.
258. **Item headers of the user crate that name nothing** (driver `errors::of_headers`): a field, fn signature, const,
   static or type alias whose type has an error (`struct S { x: NoSuch }` with no body using it), a bound with an
   error type, an impl of a trait that resolved to nothing. Not seen: a bound on a trait that resolved to nothing
   (the collector drops it: `where T: NoSuchTrait` builds).

259. **CoerceMany** (`lub.rs`): the arms of an `if` / `match`, the values of a loop's `break`s (now `c = 4` sites
   like arms) and, from phase 1 when no expected element type came, the elements of an array decide their type
   together, in order, once every arm whose type could coerce is known (a reference arm whose pointee is still unknown
   waits: `if c { &s() } else { "" }` typed the call `str`, a miscompile of libtest's `should_panic` report): the
   expected type when an outer coercion of the variable has a known pointer or ADT target that every arm coerces to
   (`let s: &[u32] = loop { break &x; .. break &y }` with arrays of different lengths), fn items and closures without
   captures to a fn pointer (`arm_lub`, arrays too: `[foo, bar]`), else the first arm's type, replaced by a later
   arm's when every earlier one coerces to it (`&v` then `&v[..]` is `&[T]`). Only arms of pointer-like types
   (references, raw pointers, fn items, fn pointers, closures) go through it; the arms' own coercions then run
   against the merged type. m4 `f45_coerce_many`.

Measured (2026-12-12). The std graph (std hello, `CONCORDE_TYPE_ERRORS`, at most 8 per body): 17,071 errors at first
(13,550 parent-related pattern items that never fire, 2,678 `!` / `()` and about 200 other `!` unifications, 84 `rest @
..`, 59 + 13 + 9 statement macros forced to `()`, the rest spread), 64 after rules 242-258 (all lowered as before; the
largest groups: object's `R` vs `&[u8]` 12, hashbrown NEON calls with 2 arguments for 1 parameter 6, `RefCell<&dyn
Send>` CoerceUnsized 4). The M sets: 6 m4 programs failed at first (rules 246-251 fixed them), 5 m4 and 1 m8 when a
solver `No` was an error (rule 254). tests/ui run-pass (the sweep `strict`): 174 cases rejected by a type error; with
the 44a836e binary 101 of them were build errors already, 22 ran wrongly (11 wrong exit status, 7 reached a stub, 4
crashed) and 51 passed: 6 pass again since rule 253 took in every destructuring assignment, 45 are rejected though
they ran right (checker gaps: least-upper-bound coercions of arms, arrays and `break` values (fn items to fn pointers,
`&Vec<T>` then `&[T]`, arrays of different lengths), the unstable `splat` (7) and custom `CoerceShared` reborrows
(6), `#[marker]` trait overlap (2), `impl Trait` in type aliases and `Default` with const generics, and singletons).
Compile-fail sample (300 `check-fail` / `build-fail` tests without auxiliary crates, flags or revisions: every 32nd
of 9,652, sorted by path): the 44a836e binary built 181 and rejected 119 (36 parse errors, 83 others); now 154 build
and 146 are rejected (36 parse errors, 94 type errors, 16 others).

### `iter!` closures (agent "expand2", 2026-12-13)

400. **The closure of an `iter!` is a coroutine-closure of the `gen` kind** (`concorde-expand` `builtins/iter.rs`,
   `coroutine.rs` `params_owner`, `concorde-lower` `closure.rs`): the expander writes `|args| gen { body }` (`gen move`
   for a `move` closure) and flags the `E_CLOSURE` `F_GEN`; its body block then moves the closure's parameters in as
   an `async` closure's does (they are its first captures, a pattern parameter whole), but its marker gets no
   `CL_BODY` (no `AsyncFn*` calls: the closure is called through `Fn*`). A non-`move` closure's block borrows what the
   closure captured (by reference unless the body moves it), so the closure is `Fn` and may be called twice
   (`generator_capture_no_lend`); a `move` closure's block takes the captures by value, so a closure owning a
   non-`Copy` capture is `FnOnce`, as rustc's has only `FnOnce` when its coroutine would borrow from it.

### Field representing types (agent "expand3", 2026-12-13)

520. **`field_of!(T, f)` is `FieldRepresentingType<T, VARIANT, FIELD>`** (field_projections; `concorde-expand`
   `builtins/types.rs` `field_of`, `concorde-check` `lower_ty.rs` `field_of_ty`): core's `macro field_of` is a
   builtin whose output is the container type `T`, under a `TY_MACRO` node that the splice and the flattener keep
   (its field path, `f`, `V.f` or a tuple index, read from the call's tokens into the flat node's `payload` and
   `litval`); the checker finds the variant (enums) and the field by name or index among the container's and makes
   the lang item `field_representing_type` with `u32` const arguments. Only in bodies (no header lowers it).
521. **The builtin `Field` impl** (`concorde-ty` `solve_cpu/builtin.rs` `frt_field`): `FieldRepresentingType<T, V,
   F>: Field` when `T` is a struct, union or tuple with field `F` (not an enum: rustc gives an enum variant's field
   none), `Base` is `T`, `Type` the field's type with `T`'s arguments; `OFFSET` resolves to the trait's default
   (`resolve.rs`), `intrinsics::field_offset::<Self>()`, which lowering evaluates from `T`'s layout
   (`concorde-lower` `intrinsics.rs`). Not done: the packed and unsized-field exclusions (`not-field-if-packed.rs`,
   `not-field-if-unsized.rs`: compile-fail tests), the type's `Debug` (core's reads `type_info`).

### Checker-side rules of the const-evaluation groups (agent "lower3", 2026-12-12)

160. **A closure bound by a `let` without a type takes its kind from its body** (`capture.rs`,
    `expected_kind_applies`): rustc takes an expected kind only from the type expected at the closure expression, so
    a later `apply(&mut c)` with `F: FnMut` (through `impl FnMut for &mut F`) must not make `let mut c = |x| x + k`
    `FnMut` (its `Box<dyn Fn>` had a null `call` slot). Other closures keep the kinds the obligations on them demand.
161. **Enum discriminants are anonymous consts** (`prep/anon.rs`, `prep/bodies.rs`; the expander materializes `DISCR`
    leaves like `ARRAY_LEN`): a variant whose discriminant is not an expression of literals gets a signature const
    keyed `(variant, DISCR node)`, checked with the enum's discriminant type (`repr(int)`, else `isize`) as its result.
    Lowering evaluates those the ADT table could not read from their tokens (`LOWER.md`, "lower3").
162. **Anonymous consts of generic signatures carry their parameters** (`prep/anon.rs`; `fold.rs`,
    `fold_uneval_args`): the `UNEVAL` of an array length or const argument in a generic fn's signature (or a generic
    ADT's field) has the def's identity arguments as its `args`, and every fold goes into them, so substituting the
    signature at a call gives the const the callee's arguments (`Foo<{ N > 10 }>` of `test::<12>()` is evaluated with
    `N = 12`; before, it was evaluated in the caller's instance). A const parameter whose argument is still a type
    variable becomes the error const there as elsewhere (a trait method called through `dyn Foo<N>` is still wrong).
163. **Only an ADT with a `CoerceUnsized` impl coerces by unsizing its pointee** (`fire_basic.rs`, `adt_coerces`):
    `ThinBox<?D>` to `ThinBox<dyn Error>` is a unification (it waited for `?D`, then recorded an unsizing that never
    decided it). `Box`, `Rc`, `Arc`, `Pin` and a program's own smart pointers keep the unsizing rules.
164. **`<S as Pointee>::Metadata` of a struct is its tail's when the tail is unsized by itself** (`builtin.rs`,
    `tail_maybe_unsized`): `struct Qux { f: dyn Tr }`, `struct Bar { a: u8, f: [u16] }`, `CStr`. Only a generic
    argument that may be unsized counted (a concrete `dyn Tr` or `[u8]` has no flags for `maybe_unsized` to see), so
    those were `()` and `ptr::from_raw_parts::<Qux>` made a thin pointer.
165. **The occurs checks look into an `UNEVAL`'s arguments** (`unify.rs`, `infer.rs`, `Tcx::uneval_args`), since rule
    162 puts types there; a fold of them stops at 64 nested levels (a cycle a binding did not see kept folding:
    `iter().map(|r| r.iter().collect_array()).collect_array()` with `-> [A; N]` overflowed the stack).

### Checker and solver items of the sweep (agent "check7", 2026-12-12; rules 320-339 are check7's)

320. **Never-type fallback by edition** (`round.rs`, `fallback`; `Chk::diverging` holds `(variable, body)`): a
    diverging type variable (the unknown target of a never-to-any coercion, the output of a `?` nothing else decides)
    still unknown at the fallback becomes `()` in a body of edition 2015-2021 and `!` in a body of edition 2024
    (rustc's `diverging_fallback_behavior`): `print_return_type_of(|| panic!())` prints `!` in 2024. The std graph
    is edition 2024; the oracle is unchanged (no std body leaves such a variable to the fallback).
321. **Overloaded indexing selects `Index<?I>` with a fresh `?I`** (`fire_ops.rs`, `fire_index`): when the base (an
    ADT) does not implement `Index` for the index's own type (or `usize` for an integer literal), the selection with a
    fresh variable decides it from the one impl and the index is coerced to it, as rustc's `try_index_step`: `f[1]`
    with only `impl Index<isize> for Foo`, `S[bar]` (a fn item reified) with `impl Index<fn()> for S`.
322. **A tuple argument or field value has an expectation** (`genr.rs`, `tuple_expected`): the elements of a tuple
    that is an argument of a call or method call, or the value of a field in a struct literal, are coercion sites to
    the expected element types, as for `return` and annotated `let`s (rustc's `check_argument_types` and
    `check_expr_struct_fields` check them against the formal type): `call((Box::new(|_| ()),))` against
    `(Box<dyn Fn(i32)>,)` unsizes the box instead of making `Box::new` take the object type.
323. **`derive(Default)` of an enum bounds no type parameter** (`concorde-expand` `derive/impls.rs`, `header_with`):
    rustc's `skip_path_as_bound` for an enum with a `#[default]` variant: neither `T: Default` nor the field types
    that mention a parameter, so `MyOption::<NotDefault>::default()` holds. Structs keep the bounds.
324. **A trait alias in scope brings the traits it names** (`prep/facts_build.rs`, `ScopeIndex::new`; `round.rs`,
    `Chk::new`): the traits in scope of a module keep trait aliases (`use inner::Bar` with `trait Bar = Foo;`, a
    `trait Two = two::A;` declared there), and each body's list adds their supertrait bounds (through aliases of
    aliases), so `q.foo()` is `Foo::foo` and `u8::foo()` is `A::foo`.
325. **Numeric field names** (`prep/flatten.rs`; `Body::field_pos`): a field init `S { 1: x }` and a pattern field
    `S { 0: a, .. }` name a field by position (flattening sets `litval` to the number plus one), in the checker
    (`gen_struct`, struct patterns, captures) and the lowering (literals, patterns, destructuring assignments, the
    fields a literal leaves to its base).
326. **Struct literals and struct patterns through type-relative paths and aliases** (`fire_path.rs`, `rel_prefix`
    taken out of `pathrel`, `rel_struct`; `gen_misc.rs`, `gen_struct`; `fire_pat.rs`): `Self::Variant { .. }`,
    `Alias::Variant { .. }` and `T::Assoc { .. }` (an associated type that normalizes to a struct) name the variant or
    struct, recorded (`callee`) on the path node, where the lowering's `struct_expr` and `pat_def` read it; a pattern
    `Bar { x }` with `type Bar = Foo<u32>` (or `S4::<u8> { .. }` with `type S4<U> = S3<U, char>`) matches the aliased
    struct with the alias's arguments, which decide the matched type; a qualified path as a pattern
    (`<i32 as Foo>::NUM`) is an associated const, typed like the expression (`gen_qself_path`) and not peeling
    references. `Self { .. }` takes the impl's struct only without type-relative segments (`Self::Baz { i }` took the
    enum).
327. **Reference arms meet in `CoerceMany` order** (`lub.rs`, `coerce_many`, `coerces_to`; one implementation with rule
    259 since the strict merge): an arm of an `if` / `match` whose type is still unknown (no expected type, rule 200)
    and whose source is a reference waits in phase 0 until every arm and every reference arm's pointee is known; then
    the arms' type is the first arm's, replaced by a later arm's when that one does not coerce to it but the type so far
    coerces to it (same head, array to slice, sized to `dyn`, deref steps), and every arm coerces to that. `if c { &s()
    } else { "" }` with `s() -> String` is `&str` with the first arm deref-coerced; the arm that fired first decided
    before, `&?X` met `""` and `s()` was typed `str` (a crash at run time; libtest's `#[should_panic]` reporting has `if
    .. { &format!(..) } else { "" }`). Oracle: semantic 138 -> 135 with rules 328-331.
328. **`do yeet [value]`** (`prep/for_await.rs`, `yeet`): flattened as rustc lowers it outside a `try` block, `return
    core::ops::try_trait::from_yeet(value)` (`()` without a value), its path a placeholder resolved like `for await`'s
    (`WK_FROM_YEET`). (`do yeet` inside a `try` block, which rustc makes a `break` out of the block, is not handled.)
329. **A method not visible at the call is no candidate** (`probe.rs`; `Facts::field_vis` also holds the associated
    fns and consts of inherent impls that are not `pub`): rustc's private candidates are skipped, so `bar.f()` outside
    `Bar`'s module goes on through `Deref` to `Bar2::f` (tests/ui `autoderef-privacy`).
330. **Supertrait item shadowing** (`probe.rs`, `shadow_supertraits`, `is_supertrait`; `fire_path.rs`, `pathrel_on`;
    `qpath.rs`, `find_bound_trait`): of several trait candidates for a method, a type-relative path or an associated
    type of a bound, those whose trait is a supertrait of another candidate's trait are dropped (rustc's
    `supertrait_item_shadowing`; without the feature rustc rejects such programs as ambiguous). An associated const
    binding in a bound (`T: C<CONST = 2>`, `min_generic_const_args`) registers no projection (`sig.rs`, `push_proj`:
    reading it as a type alias panicked the solver).
331. **`#[cfg]` on an element of a tuple, array or argument list strips the element** (`concorde-expand`
    `driver/merge.rs`, `cfg_chunk`): such an attribute is a sibling `ATTR` before the element (AST.md), and stripping
    its parent removed the whole list (`let t = (#[cfg(false)] 1, 2);` lost its initializer, `&(#[cfg(false)] 1, 2)`
    had no operand). Now the element and the attributes before it are stripped: `(2,)`, `f(a, #[cfg(false)] b)` is
    `f(a)`.
332. **Coercions between instances of one ADT** (`fire_basic.rs`, `fire_cast`, `coerce_unsized_holds`): a cast with
    an ADT target is a coercion cast (rustc allows no other), so `ptr as SmartPtr<_>` unifies (a `CoerceUnsized` ADT:
    a slice argument takes the array argument's element type); a coercion `PtrWrapper<T>` to `PtrWrapper<Trait>` that
    a where-clause (or impl) proves `CoerceUnsized` records an unsizing, which the instance performs (it unified the
    two parameters, and the instance copied a thin pointer into a fat one); an unsizing to `dyn` whose source pointee
    is still unknown after phase 0 unifies it with the target's (rustc's `coerce_unsized` fails on an unresolved
    `?T: Unsize<dyn ..>` unless `?T` must be sized: `fn f<T, Trait: ?Sized>(..) -> PtrWrapper<Trait>` against
    `PtrWrapper<dyn Fn(u32) -> u32>`).
333. **A method's overloaded autoderef steps are obligations** (`fire_method.rs`): after the pick, each overloaded step
    up to it whose type has unknowns selects `T: Deref` with its bindings applied (rustc registers the autoderef's
    obligations): `Bar<_>` with only `impl Deref for Bar<u8>` becomes `Bar<u8>` when the method is found on the
    target.
334. **Rule 327 with every arm known at once** (`lub.rs`, `coerce_many`): when the reference arms disagree at
    the top, the arms' variable is unified with their least upper bound even if it is the first arm's type (`if c {
    "lit" } else { &owned }` with both arms known in the first round: each was unified with the variable and they
    conflicted); arms that agree still unify one by one (rustc records no adjustment on the first).
335. **Unsizing to a `dyn` with bindings, source still open** (`unsize.rs`, `unsize_hint`): the projections of the
    object's bindings on the source are registered when the source has inference variables too, not only when the
    binding has (`Box::new(vec![1, 2].into_iter())` as `Box<dyn DoubleEndedIterator<Item = isize>>` makes the literals
    `isize`; they fell back to `i32` and the iterator read 4-byte elements as 8-byte ones).
336. **Specialization: translating arguments through where-clause projections** (`solve_cpu/resolve.rs`,
    `leaf_impl_projected`, after `leaf_impl` fails): when the selected impl does not define the item, the defining
    ancestor's header leaves parameters unbound, and its projection where-clauses bind them (each alias whose
    parameters are bound is normalized with the caller's env and its term matched: `impl<T, U> Trait for T where T:
    WithAssoc<Item = U>` above `impl Trait for u8 {}` gives `U = <u8 as WithAssoc>::Item`; `Item = &'a T` binds `T`),
    as rustc's `translate_args`. Where the index recorded no specialization parent (an impl without `default` items
    specialized by an empty one), the one other impl of the trait whose header matches, that defines the item and
    whose trait where-clauses hold is the ancestor. (The index's parents are by header only: `impl<F> Pattern for F
    where F: FnMut(char) -> bool` is recorded above `impl Pattern for MultiCharEqPattern<C>`, whose missing items are
    the trait's defaults; a recorded parent whose header binds everything is left to `leaf_impl`, as before.)
337. **`derive(From)`** (`concorde-expand` `derive/impls.rs`; `FieldInfo::ty`, the field type's tokens): a struct
    with one field gets `impl<..> From<field type> for S<..> { fn from(value) -> Self { S(value) } }` with its own
    generics and no added bounds (rustc's `derive_from`); it expanded to nothing, and `a.into()` reached the blanket
    `Into` impl's unresolved `from`.
338. **Unstable trait methods yield to stable ones** (`probe.rs`; `prep/facts_build.rs`, `stability`): the
    `#[unstable(feature = ..)]` methods of traits (and the methods of an unstable trait) of another crate whose feature
    the calling crate does not enable are dropped from a step's trait candidates; when a step has only such ones, the
    first is kept as the pick of last resort and the probe goes on (rustc's unstable candidates). `vec.into_iter()
    .intersperse(0)` with a program's own trait was `Iterator::intersperse` and read its `Intersperse` as the trait's
    `Vec`. The attribute scan steps over up to 512 doc comment lines and attributes (32 stopped inside
    `Iterator::intersperse`'s doc comment, so inherent methods with long docs were missed too).
339. **A closure cast to a fn pointer coerces** (`fire_basic.rs`, `fire_cast`): `(|x| x * 2) as fn(u32) -> u32` makes
    the operand a coercion site to the pointer type (its adjustment reifies the closure, and the closure's inputs come
    from the pointer's); the lowering's cast then has equal types (it failed with "cast source": tests/ui
    `issue-51185`).

`std::any::type_name`, additions to rule 264 (agent "check7", not a typing rule): a `'_` per lifetime parameter of an
ADT or trait (`Cow<'_, str>`, `dyn Tr<'_>`; `Names::lifetimes`, `Facts::lifetimes` from the generics), `&'_`
references inside the `dyn Fn(A) -> R` sugar (the object's bound lifetimes; the sugar only when the one binding is
`Output`), and a closure in a fn declared inside an impl's fn named through the impl (`owner_name` goes through
`impl_item_name`: `Bar<_>::foo::f::{{closure}}`). One implementation after the merge with complete6 and crates: the
lowering's `own_args` counts the printed arguments of each ADT (a default that mentions parameters is compared after
substitution), the printer's `rust_args` prints them after the lifetimes. (`for<'a> fn(&'a u32)` printed
`fn(&u32)` until rule 443.)

Further items of check7's (rule numbers 320-339 being used up):

- **`derive(PartialEq)` of a `#[repr(packed)]` struct** (`concorde-expand` `derive/impls.rs`; `ItemInfo::packed`
  from the `repr` attribute) matches `(*self, *other)` and compares the fields by value, rustc's `{ self.0 } == {
  other.0 }` (it compared references into the packed struct, which can be misaligned: tests/ui
  `deriving-with-repr-packed-3`).
- **Specialization needs implied where-clauses** (`solve_cpu/step_trait.rs`, `spec_winnow`): an impl with a strictly
  more specific header drops a more general one only when the `SPEC` goal holds (it implies the general impl's
  where-clauses), as equal headers already required; rustc's specialization graph holds overlapping impls only.
  `impl Foo for Vec<Box<i32>>` beside `impl<T: MyCopy> Foo for Vec<T>` without `Box<i32>: MyCopy` leaves `Vec<?T>:
  Foo` ambiguous until `?T` is known (it took the `Box<i32>` impl, and `x.push(0_i32)` pushed an `i32` into a
  `Vec<Box<i32>>`: tests/ui `method-two-trait-defer-resolution-2`). The oracle and std hello's function list are
  unchanged.
- **Type parameters with `Deref` bounds are autoderef steps** (`fire_basic.rs`, `deref_step`): a parameter or rigid
  projection that its where-clauses make `Deref` steps to `<P as Deref>::Target`, for deref coercions, method probes
  and fields (`p.0`, `p.len()` on `P: Deref<Target = ..>`, "field not found" before). std's `PinHelper::deref_mut`
  (`&mut self.pointer` as `&mut Ptr::Target`) unified `&mut Ptr` with the target instead, so `Pin::deref_mut`
  returned the address of the pointer: `&mut *pin` and `*pin = ..` on a `Pin<&mut T>` wrote into the `Pin` (silently).
- **`DerefMut` in mutable place contexts** (lowering `expr.rs`, the overloaded `Adj::Deref`; `place_expr.rs`,
  `is_mut_context`): an implicit overloaded deref with no borrow after it takes `deref_mut` when its node is a place
  used mutably (`&mut p.y`, `p.x += 3`), and an explicit `*b` is used mutably also as a `match` scrutinee or a
  `let` / `if let` initializer that a `ref mut` binding borrows (both called `Deref::deref`: tests/ui
  `overloaded-autoderef-count`, `overloaded_deref_with_ref_pattern`). Std hello now also instantiates the
  `deref_mut` of `ManuallyDrop` and `DropGuard` where its code borrows their fields mutably.
- **A call's callee autoderefs through overloaded `Deref`** (`fire_call.rs`, `overloaded_call`, `own_fn_impl`): an
  ADT without an `Fn*` impl of its own is dereferenced (`Arc<Box<closure>>`, `Rc<closure>`, `Arc<dyn Fn>`), and the
  steps up to the last overloaded one are the callee's adjustments, which the lowering applies before peeling the
  rest (tests/ui `autoderef-arc-boxed-closure-call`).

### Higher-ranked types and bare trait objects (agent "hrfn", 2026-12-13; rules 440-459 are hrfn's)

440. **Bare trait objects** (editions 2015 and 2018; rustc's `TraitObjectSyntax::None`): a type path that names a
    trait is the object type `dyn Trait` with the path's arguments and bindings, in headers (concorde-ty
    `kids.metal`, `bare_trait_kids`: an `OP_PATH` with `info.z = 8`, whose kids are the trait's arguments, explicit
    then defaults, or the tuple of a `Fn(A) -> R` sugar, then the binding terms; `lower.metal` builds the `DYN` list
    of `OP_DYN` from them, an auto trait alone as an object without principal) and in bodies (`lower_dyn.rs`,
    `lower_bare_dyn`). Later editions reject such a path, so no edition check is needed. autocfg's `fn cause(&self)
    -> Option<&error::Error>` lowered to `Option<&{error}>` (num-traits' build script failed). Not done: `Tr + Send`
    and `&(Tr + 'a)` without `dyn` are parse errors (the parser makes `+` after a path type a bound list only after
    `dyn`, `impl` and `for<..>`).

441. **Higher-ranked fn pointers and trait objects are types of their own** (concorde-ty `binder.rs`, FORMAT.md
    "Binder signatures"): the `b` word of a `FN_PTR` / `DYN` type lists the region positions its own binder binds
    (`for<'a>` parameters, elided input lifetimes, output lifetimes elided onto them), as paths from the type, with
    the variables numbered by first occurrence: rustc's binder after `erase_regions` (free regions and `'static`
    erased, bound ones anonymized). `fn(&'static u8)`, `fn(T)` and `for<'a> fn(&'static u8)` have none (`b = 0`);
    `fn(&u8)` = `for<'a> fn(&'a u8)`; `for<'a, 'b> fn(&'a u8, &'b u8)` = `for<'a, 'b> fn(&'b u8, &'a u8)`;
    `for<'a> fn(fn(&'a u8))` (the outer binds a position inside the inner type) differs from `fn(for<'a> fn(&'a
    u8))`; lifetime parameters of ADTs and of a trait object's principal are positions (`fn(&String) -> Foo` binds
    `Foo<'_>`, `-> Foo<'static>` does not), and so is an object's region bound (by default the referring reference's
    region). The same walk computes it for header types (the GPU kernel `binder.metal`, its twin) and body types
    (`binder_body.rs` from `lower_ty.rs` and `lower_dyn.rs`), so a type means one id wherever it is written.
442. **Body unification ignores binders; selection does not** (`infer.rs` compares `FN_PTR` / `DYN` lists and kids
    only; `solve_cpu/unify.rs` also requires equal `b`): a `for<'a> fn(&'a u8)` value meets a `fn(&'static u8)` slot
    as rustc's subtyping lets it, while an impl for one never matches the other (rustc's leak check in selection:
    `impl Trait for for<'a> fn(&'a ())` beside `impl<'a> Trait for fn(&'a ())`, tests/ui
    leak-check-in-selection-1; `Foo<fn(&'static u8)>` and `Foo<for<'a> fn(&'a u8)>` with different `GetInner`
    impls, subtyping-impacts-selection-1, which crashed). A cast between two types that differ only in binders keeps
    the value (`expr_cast.rs`, `Tcx::same_mod_binders`).
443. **`TypeId`, `type_name` and symbols see binders**: `canon.rs` spells the binder list out in instance keys and
    `type_hash` (`for<'a> fn(&'a isize)` and `fn(&'static isize)` hash apart: tests/ui type-id-higher-rank,
    any-lifetime-escape-higher-rank); `type_name` prints a bound reference `&'_ T` (`for<'a> fn(&'a u32)` is
    `fn(&'_ u32)`, `fn(&'static u32)` `fn(&u32)`; inside `dyn Fn(..)` sugar too, replacing check7's rule that every
    reference there is `&'_`); the v0 mangler writes rustc's binders (`FG_RL0_iEu`, `DG0_..`, lifetime arguments
    of ADTs), so instances that differ only in binders get distinct symbols.
444. **`type_name` of a type declared in a method's body** names it through the impl (`krate::main::Wrap<&()>::get::
    Info`, `<Wrap<u8> as Tr>::make::Made`), as fn items and closures there already were (lowering `ty.rs`,
    `impl_item_name`).

445. **A default that mentions a const parameter** (`struct Foo<const N: usize, T = [u8; N]>`, `const B: usize = A`;
    concorde-ty `inst.metal` / `inst.rs`, `lower.metal`): a use site that leaves the argument out gets a copy of the
    default like any other default that mentions a parameter, now also when the default has an array length or const
    argument that is a literal or a path; in the copy a path naming a const parameter is the use site's argument for
    it. `impl<const N: usize> Foo<N>` has the self type `Foo<N, [u8; N]>` (it was `Foo<N, {unsupported:
    default-params}>`). tests/ui const-param-in-ty-defaults also needs `N` inferred from `Foo::new().0 == [0; 10]`,
    through the selection of `[u8; ?N]: PartialEq<[i32; 10]>`: rule 621.

540. **`&x as &[_]` through a dereference** (`fire_basic.rs`, `fire_cast`): when the target's slice element is still
    unknown and the operand is a reference whose pointee is not an array, the element is the one of the first slice
    or array the pointee's autoderef chain reaches (`&boxed as &[_]` with `boxed: Box<[i32]>`, a `Vec<T>`): rustc's
    cast check coerces first (tests/ui `iterators/into-iter-on-boxed-slices-lint` left `Iter<_>`). The lowerer makes
    the dereferences (`LOWER.md`, "lower6").
541. **`PointeeSized` in a trait object is no bound** (`lower_dyn.rs`): rustc removes it before the solver, so `dyn
    PointeeSized + Send` is `dyn Send` (one `TypeId`, tests/ui `dyn-compatibility/pointeesized.rs`). Types in
    signatures (concorde-ty's lowering) keep it.
542. **A reference coerced to a raw slice pointer waits for its source** (`fire_basic.rs`, `fire_coerce`, reference to
    raw pointer): as for `*const dyn Tr`, a source pointee still unknown in the first phase (`&*p`, `&arr()`) waits
    instead of being unified with the target's (`[u8]`); unified, `&*p` of a `*const [u8; 2]` was a `&[u8]` coerced by
    `MutToConst` alone, and lowering read a length that was never there (a silent miscompile; tests/ui
    `cast/cast-rfc0401.rs`, m4 `f70`).

Not done (binders): positions inside type alias expansions (`for<'a> fn(Alias<'a>)` with `type Alias<'x> = &'x u8` is
recorded as if the alias were erased; its lifetimes still count for output elision), lifetime arguments of projections,
object lifetime defaults from an ADT's `T: 'a` bounds, the late-bound regions of fn items (a fn item reified without a
fn pointer type to coerce to, e.g. the least upper bound of two fn items, gets a pointer without bound regions), and
closures' signatures; signatures longer than 12 positions of 10 steps are one `[OVERFLOW]` signature.

### Real crates (agent "corpus", 2026-12-13; rules 460-479 are corpus's)

460. **An array literal without an expectation coerces its elements in order** (`genr.rs`, `surely_unexpected`; the
    elements' coercion sites take `c = 4`, the `if` arms' mode): the initializer of a `let` without a type, a method
    receiver, the base of a field access or of indexing, a `for` iterator, a `match` scrutinee and an expression
    statement (through parentheses and borrows) are checked by rustc with no expected type, so `check_expr_array`'s
    `CoerceMany` meets the elements with a fresh variable in order: the first decides, a later `&String` deref-coerces
    to a first `&str`, a first `&String` meets a later `&str` as `&str` (rule 327), fn items meet as a fn pointer.
    The elements waited (phase 0) for an expected element type that never came, so a method call on an element
    (`let s = &a[0]; s.len()`, `for s in a.iter() { s.len() }`) was probed in phase 1 on `&_` and took
    `ExactSizeIterator::len` (cargo corpus c06_either, c09_semver; c17_indexmap's keys were garbage). Other array
    literals keep waiting for their expectation (`let a: [&dyn T; 2] = [&x, &y]`, arguments, fields, returns).
461. **An overloaded `*x` on a type with unknowns is an obligation; a selection's projection where-clauses are nested
    obligations too** (`fire_ops.rs`, `fire_deref`; `fire.rs`, `nested_obligations`): `*x` through `Deref` registers
    `T: Deref` as a pending obligation when `T` holds variables (it was selected once and forgotten), and the
    projection predicates of a selected impl (`F: FnOnce() -> T` is `<F as FnOnce<()>>::Output == T`) are queued like
    its trait predicates when they hold variables. once_cell's `Lazy::new(|| 6 * 7)` (`Lazy<T, F = fn() -> T>`, the
    default unused in an expression path) derefs through `impl<T, F: FnOnce() -> T> Deref`: `T` was never decided
    ("layout of Lazy<_, {closure}>"; cargo corpus c16_once_cell_lazy_static).
462. **A signature's anonymous const of an item declared in a body sees the items declared beside it**
    (`prep/bodies.rs`, `block_item_paths`): the query sets resolve such a const (`static LOCKS: [L; LEN]` in a fn,
    crossbeam-utils' `atomic_cell::lock`) in the module; a one-segment value path left unresolved is looked up among
    the consts and statics whose parent is a body holding the item, the innermost first. By name, so an item of an
    inner block shadowing one of an outer block of the same fn is not told apart (both have the fn as parent).
463. **An undecided projection inside a normalization is not a failure** (concorde-ty `solve_cpu/step_proj.rs`,
    `step_norm` and the projection's own normalization): a nested alias whose answer is ambiguous or an impl parameter
    only the goal's variables determine (`Why::Unbound`) makes the whole answer that, not `Err(Child)`.
    `<Map<{opaque}, ?F> as IntoIterator>::Item` before the closure meets `?F` failed, so the pending projection was
    dropped as a mismatch and `Vec<u32>: Extend<?A>` stayed ambiguous (aho-corasick's `nfa::contiguous` `write`:
    `dst.extend(nnfa.iter_matches(sid).map(|pid| pid.as_u32()))`).
464. **Shallow resolution compresses variable chains** (`infer.rs`, `Infer::shallow`): every variable on the chain is
    bound to its end. The roots are unification's, so nothing resolves differently; the element variable of an array
    literal of thousands of literals (unicode-ident's `static LEAF: Align64<[u8; 8064]>`) was chained through every
    element's, longer than `resolve_all` follows (4096 links), and the static's type kept `[_; 8064]`.
465. **A by-value pick that only the receiver's unknowns make fit waits for them** (`probe.rs`, `other_mode_fits`):
    in phase 0, when an inherent method fits the adjusted receiver by value while the receiver still holds variables
    and another inherent candidate fits it autoref'd, the probe is ambiguous (rustc has checked the receiver before
    the call, so its type is known there). alloc's `Handle<.., Internal, Edge>::insert` calls
    `insertion_edge.insert_fit(key, val, edge)` on a `match` of two `Handle::new_edge(..)` arms and took the leaf
    impl's `insert_fit(self, k, v)` over the internal impl's `insert_fit(&mut self, k, v, edge)`: the edge of the
    node split off was never written, so every `BTreeMap` whose internal node split (89 sequential keys) crashed, and
    so did `Command`'s environment map under Cargo (build scripts of anyhow, thiserror, proc-macro2). The oracle's
    semantic mismatches went from 127 to 117.
466. **An object's projection takes the bindings of its trait's supertrait bounds** (concorde-ty
    `solve_cpu/step_proj.rs`, `object_super_binding`): `<dyn IterTrait<'a, T> as Iterator>::Item` with `trait
    IterTrait<'a, T>: Iterator<Item = &'a T>` is `&'a T` (rustc elaborates them into the object's projection bounds);
    without an explicit binding on the object it stayed rigid ("alias stays rigid" in the layout of syn's
    `punctuated::Iter`'s `next`). The principal and its supertraits are walked (bounded) through `super_projs`.

(Rules 640-659: agent "tail1".)

640. **Autoref specialization waits for the receiver** (`probe.rs`, `trait_status`, `later_trait_fits`): in phase 0,
    when the only trait candidate at a probe position fits by an ambiguous evaluation (its impl's where-clauses may
    hold through the receiver's unknowns) and another trait candidate fits a later position (an autoref, a later
    step), the probe is ambiguous and waits, as rule 465 does for inherent candidates: rustc has checked the receiver
    before the call. `(&Wrapper(__local_bind0)).try_capture(&mut __capture0)` of `assert!` under `generic_assert`
    (`core::asserting`: `TryCapturePrintable` for `Wrapper<&E>` where `E: Copy + Debug`, `TryCaptureGeneric` for
    `&Wrapper<&E>`) took the printable impl for a `Wrapper<?E>` whose `?E` was a `String` one round later, and the
    lowering found no `Debug` for the capture.
641. **Pin ergonomics in bodies** (pin_ergonomics; `lower_ty.rs`, `genr.rs`, `fire_basic.rs` `pin_coerce`, `probe.rs`
    mode 4): `&pin mut T` / `&pin const T` are `Pin<&mut T>` / `Pin<&T>` (`Chk::pin_`), `&pin mut x` borrows as `&mut
    x` with that type. A coercion site between a reference and a `Pin` of one (`&mut T` to `Pin<&mut T>` or
    `Pin<&T>`, `&T` to `Pin<&T>`, back, and `Pin<&mut T>` to `Pin<&T>`) unifies the pointees and records no adjustment:
    `Pin` is a transparent wrapper of the pointer, so lowering keeps the value. The `Unpin` requirement is not checked
    (rustc rejects such programs). A method probe of a crate with the feature tries `Pin<&T>` for a `Pin<&mut T>`
    step after the autorefs (rustc's `ReborrowPin`; no adjustment either), so `fn o(self: Pin<&SmartPtr2<Self>>)` is
    found on a `Pin<&mut SmartPtr2<A>>` (tests/ui `self/arbitrary_self_types_niche_deshadowing.rs`). In a fn's
    parameter and return types the header kernels lower `&pin` as the plain reference (`OP_REF` reads only the
    mutability); `prep/pin_sig.rs` rebuilds those signature types with `Pin<..>` around each pinned reference reached
    through references and parentheses (tests/ui `pin-ergonomics/pin-coercion.rs`). Not done (the splice's
    `header_pin` fails the build): `&pin` in a field, an alias, a generic argument or an `fn` pointer type, and `&pin
    mut self`.
642. **Type ascription** (`type_ascribe!(e, T)`; `concorde-expand` `builtins/types.rs`, `prep/flatten.rs`, `genr.rs`):
    the expansion `(e) as T` becomes an `E_PAREN` flagged `F_ASCRIBE` over `(e)` and `T`; its type is `T`, unified
    with `e`'s (rustc's `check_expr_with_hint` and `demand_eqtype`, not a coercion), and lowering reads it as the
    parenthesized `e` (a place stays a place: `type_ascribe!(v, Vec<u8>) = vec![..]`).

(Rules 420-439: agent "lower5".)

420. **A tuple's expected type reaches it through a borrow, an enclosing tuple and a const's or static's initializer**
    (`genr.rs`, `tuple_expected`; rustc's `check_expr_addr_of`, `check_expr_tup`): in `&[(1, &[7, 8, 9]), (2, &[5])]`
    against `&[(u64, &[u8])]` the first tuple (an array's first element has the array's expectation, rule 62) had none,
    so its `&[7, 8, 9]` was a `&[i32; 3]`: the static's value had length 1 and 4-byte elements, a `&[u8]` before a `u8`
    read a pointer as the length (libc's build script: `const CHECK_CFG_EXTRA: &[(&str, &[&str])]`, then `join`).
    M4 `f54_borrowed_tuple_arrays`.

### Strict, made mergeable (agent "strict2", 2026-12-13; rules 500-519 are strict2's)

The tests/ui run-pass cases that passed before type errors failed the build and failed after it (28 against main's
binary) are either checker gaps, fixed here, or a construct the checker cannot judge, put in the lenient group.

500. **The lenient group is listed, never fatal** (`errors.rs`, `ek::LENIENT`, `Chk::type_err_off`): an error of a group
    whose strict check is off by default is recorded with the `LENIENT` bit (only when `CONCORDE_TYPE_ERRORS` is set:
    the list is its one reader), does not make the body unclean (its verdict skips it) and never fails a build; the
    list prints its kind as `lenient <kind>`; `CONCORDE_STRICT_ALL=1` makes it an error. The groups: rules 253-254
    (destructuring assignments, solver `No`, ambiguity on settled types, a value where `!` is expected), a
    mismatch with a side the header lowering left unsupported, and every error of a body whose types meet such a
    side (`typed.rs`: a mismatch whose side, resolved and normalized, holds `{unsupported:..}`, or a node of such a
    type: a nested `impl Trait`, an `impl Trait` type alias, a default with const parameters; an error leaf with a
    reason is unsupported even where the CPU interner gave it `HAS_ERROR` only), every error of a body made by fn
    delegation (`prep/deleg_body`: `reuse Iterator::{next, fold} { self.inner }` builds a `next` the checker cannot
    type), rules 501-502, and item headers whose types are unsupported rather than naming nothing (driver
    `errors::of_headers`, rule 258).
501. **Trait alias where-clauses are not elaborated** (`errors.rs`, `alias_gap`): a mismatch with a type parameter on
    one side, in a crate that enables `trait_alias`, is lenient (`x: &impl SendEqAlias<i32>` with `trait
    SendEqAlias<T> = Send where T: PartialEq<Self>`: `22_i32 == *x` selected `PartialEq<i32>`; the bound is not even
    a predicate row of the fn).
502. **`ref_pat_eat_one_layer_2024(_structural)`** (`errors.rs`, `lenient`): errors at a reference pattern in a crate
    with either feature are lenient (`Some(&mut x)` against `&mut Some(0)` eats the inherited reference; the checker
    has the stable rules only).
503. **A repeat's element is a coercion site** (`genr.rs`, `E_REPEAT`; was unified with the element type): `[r; 2]`
    against `[&dyn Foo; 2]`, `[X; 0]` against `[Weak<dyn Send>; 0]`, waiting for an expected element type like an
    array element. **A borrow and a repeat pass a tuple's expectation on** (`tuple_expected`): the first tuple of
    `&[("test", test), ..]` against `&[(_, fn())]` reifies `test`.
504. **Raw pointers of different mutability compared** (`fire_ops.rs`, builtin comparison): the right operand coerces
    to the left's type (`c_p == m_p`, `*const i32` and `*mut i32`); `*const` against `*mut` stays a mismatch.
505. **Fn pointer types in bodies keep `unsafe`, the ABI and `...`** (`lower_ty.rs`, `TY_FN`; flatten records an `ABI`
    node's code in `litval`, as `leaf.metal`'s `sig_header`): `S::f as unsafe extern "C" fn(...) -> i32` called with
    one argument was "takes 0 arguments".
506. **`pat` is `pat_param` before edition 2021** (concorde-expand `compile`, `CF_PAT_PARAM`, by the edition of the
    crate whose macro wrote the definition, else the defining crate's): `$($pat:pat)|+` over `Ok(i) | Err(i)` makes
    two arms; one or-pattern bound `i` to `i64` and `i32` (std's crates are 2021+: the digest is unchanged).
507. **Waits that stand for rustc's order of checking** (phase 0): an argument or other coercion whose target is a
    variable a pending projection normalizes into, when the source may coerce (`En2::<&str>::V3(|| 12u8)` with the
    field `<<T::As1 as Tr2>::As2 as Tr3>::As3 = fn() -> u8`; `fire_coerce`, `proj_decides`), and a reference
    target whose pointee is such a variable (`x = &[S(3)]` where `x = &arr[..]`); a byte string pattern against a
    reference to a pointee still unknown (`match &buf[0..3] { b"abc" => .. }`, `fire_pat`); any pattern whose matched
    type is peeled down to a variable (`match &y { Unit => .. }` before the parameter `y`'s type is in: it took
    `&Unit` for `Unit`); a coercion of a local (also as a block's tail) whose binding mode is unknown or which is
    nested in a pattern and still untyped (`Err(y) => { let q: u32 = y; let w: i32 = y; .. }` with `y: !`:
    `local_pending`).
508. **What runs first diverges** (`fire.rs`, `operand_diverges`): an `if` whose first condition, a `match` whose
    scrutinee, a `let` condition whose scrutinee diverges makes the statement diverge (`if let _ = return x {};` as a
    body's last statement: the body is `!`, not `()`).
509. **`mut x` resets the default binding mode before edition 2024** (`fire_pat.rs`, also a `mut` field shorthand):
    `let Foo(mut a) = &Foo(0)` binds a `u8` (2024 rejects it).
510. **Dropping the principal keeps the source's implied auto traits** (`unsize.rs`, `drops_autos`): `&dyn Bar` to
    `&(dyn Send + Sync)` with `trait Bar: Send + Sync` (each target auto trait is the source's or holds for the source
    by its supertraits); the principal's arguments and bindings go with it.
511. **An unsizing cast unifies the array's element with the slice's** (`fire_cast`; was only when the slice's was
    unknown): `&mut [] as *mut _` into a `*mut [isize]`.
512. **A const argument written as an expression is checked against the parameter's type** (`gen_misc.rs`,
    `type_const_args`, fn paths): `takes_empty_array::<{ [] }>()` with `const A: [u32; 0]`.
513. **`derive(Reborrow)`, `derive(CoerceShared)` and `derive(CoercePointee)`** (concorde-expand `derive/impls.rs`;
    the target from `#[coerce_shared(Target)]`, the `#[pointee]` parameter or the only one): marker impls with the
    item's generics and no added bounds, and `CoerceUnsized` / `DispatchFromDyn` to the item with `__S` for the
    pointee under `T: Unsize<__S>` (they expanded to nothing: rule 247's coercion found no `CoerceShared` impl, and
    `ptr as MyPointer<dyn MyTrait>` unified `MyValue` with the object).
514. **Libraries outside Cargo's registry fail the build like the user crate** (driver `pipeline.rs`, `own_libs`;
    `libs::in_registry`): their body and header errors are reported in the program's build (a library's own
    `concorde rustc` compiles nothing): path dependencies, workspace members, `--extern` sources (m10). A registry
    crate compiles with rustc, so an error the checker finds in one is the checker's gap: listed by
    `CONCORDE_TYPE_ERRORS` and counted like the std graph's (the cargo corpus met three: allocator-api2's
    `Box::from_raw_in(raw as *mut [T; 1], alloc)` as a `Box<[T], A>`, fixed by rustc's expected inputs for pointer
    inputs, `fire_call.rs`, `expected_pointee_inputs`; num-traits' `T::from(n)` with `T: NumCast`, fixed by taking a
    type parameter's where-clause traits first in a type-relative path, `pathrel_on`; strsim's `for x in
    a.into_iter()` with `&'a I: IntoIterator<Item = E>`, whose `IntoIter: Iterator` item bound the solver does not
    elaborate for a reference self type: rule 664).
515. **One `CoerceMany`** (the merge with check7): rules 327/334 (reference arms) are `lub.rs`'s, with rule 259: arms
    of an `if` / `match` that all agree at the top with the merged reference type still unify one by one (no
    adjustment on the first); array elements and `break` values take the merged type at once (an element's type must
    be in before a later use of the array in the same round: `["zeta", ..].iter().enumerate()` then `m.entry(w)`
    deref-coerced `&?E` to `&str` with `?E` unknown and made the elements `str`; indexmap's program printed garbage on
    main). A parameter, projection or opaque type derefs only when its bounds make it `Deref` (check7's guard on rule
    255).
516. **`#[rustc_legacy_const_generics(i, ..)]`** (`prep/facts_build.rs`, `stability`, into `Facts::legacy_const`;
    `fire_call.rs`): the arguments at those positions are the fn's const generic arguments, typed as its const
    parameters, and left out of the argument list (`vshrn_n_u16(a, 4)` "takes 1 argument but 2 were supplied": six
    hashbrown and memchr NEON calls in the std graph and the cargo corpus; the lowering already evaluated them).
517. **A fn item given to a constructor waits for the field type** (`fire_call.rs`, as closures and array references
    do: rustc's expectation through the constructor's output): `lower(Box::new(Foo(useful)))` with a
    `Box<Foo<for<'a> fn(&'a u8)>>` parameter reifies `useful`; it was unified with the field's variable and then met
    the fn pointer (m4 `f53_higher_ranked_types`, main's, passed only because the mismatch was not reported).
518. **A projection that does not normalize, in a crate with `specialization`, is lenient** (`errors.rs`,
    `type_err`): the solver does not normalize through a `default impl`'s items (`<u32 as Marker>::A` from `default
    impl<T> Marker for T { type A = u8; }` and an empty `impl Marker for u32 {}`). Also lenient (rule 500): any error
    whose printed types hold `{unsupported:..}` marks its body (`{unsupported:impl-trait}: Copy` of a nested `impl
    Trait` argument, `fn-apit.rs`).
519. **An `Fn*` trait that may hold keeps the `AsyncFn*` ones out of an overloaded call** (`fire_call.rs`, rustc takes
    the first trait whose obligation may hold): `(&mut self.f)(cx)` with `F: FnMut(&mut Context<'_>) -> Poll<T>` took
    `AsyncFnMut` through its blanket impl, whose `CallRefFuture` does not normalize (also std's `poll_fn`).

Not every failure the sweep showed printed its `error:` lines in strict's list: the ids of revisions
(`mut-ref-mut.rs#stable2021`) are not file paths, so the re-run there failed to open the file; the driver prints an
`error:` and a `-->` line per error before the summary line (the sweep's detail keeps only the last line).

### Const generics (agent "constgen", 2026-12-13; rules 620-639 are constgen's)

620. **A slice pattern of fixed length decides an array length still open**: agent "corpus2"'s rule 560 (the same code,
    taken from its branch: `let [_, _] = a.arr` with `arr: [u8; N]` of `A::new()`, tests/ui
    `const-generics/infer_arg_from_pat.rs`). M4 `f71_array_len_from_slice_pattern`.
621. **A selection decides the const variables of its goal** (concorde-ty `solve_cpu/unify.rs`, `Mode::Pat`;
    `fire.rs`, `bind_consts`, `bind_const_positions`): the solver still matches the checker's const variables like
    errors (they are not canonicalized), but an impl's const parameter first bound to one takes a concrete const met
    later in the header (`[u8; ?N]: PartialEq<[i32; 10]>` against `impl PartialEq<[U; N]> for [T; N]`: `N = 10`, not
    `?N`), so the selected impl's trait ref has the value and rule 37 unifies the goal with it. When that trait ref still
    holds type variables (`[?int; ?N] == [u8; 3]`), only its consts at the positions of the goal's const variables are
    taken. tests/ui `const-generics/defaults/const-param-in-ty-defaults.rs` (`Foo::new().0 == [0; 10]`).
622. **`_` as an array length, repeat count or const argument is a const variable** (`lower_ty.rs`, `len_const`;
    `generic_arg_infer`): `let x: [u8; _] = [0; _]`, `Foo::<_>::make_arr()`; the repeat count was an anonymous const
    whose body `_` lowering could not evaluate. M4 `f72_const_var_from_selection` (with rule 621).
623. **A const item as a trait's const argument of an impl header** (`prep/anon.rs`, `walk_trait_args`,
    `const_item_value`): `impl Print<L> for Printer` (`const L: usize = 4`) had the error type the header lowering
    makes of a path it reads as a type, so the impl's default `print` had no value for `N`. The trait ref's arguments
    are now rewritten like the self type: a const item whose initializer is an expression of literals of an integer
    type becomes its value (the solver compares an impl's values: `impl Print<L> for Deep` and `impl Print<DEPTH> for
    Deep` are two impls), any other `[UNEVAL, item, 0, CONST_ITEM]`; a header left without errors takes part in
    selection again. Not done: a braced argument there (`impl Print<{ L }>`): the header arena has only its tokens, and
    an impl has no scope for an anonymous const's body. M4 `f73_const_item_in_impl_trait_ref`.
624. **Unsizing to a `dyn` whose const arguments are still variables registers the object's trait** (`unsize.rs`,
    `unsize_hint`): `bar(&true)` with `fn bar<const N: u8>(arg: &dyn Traitor<N>)` gets `bool: Traitor<?N, ?N>`, whose
    impl (`impl Traitor<2> for bool`) decides `N` (rule 37); only type variables counted before, so `N` fell back to
    the error const and the vtable's `owo` had none. M4 `f74_dyn_const_args_from_impl`.
625. **An object candidate decides the const variables of its goal** (`fire.rs`, `bind_consts`, `object_trait_ref`):
    a method of `dyn Foo<N>` gets the trait's const arguments from the object type (its principal's trait ref, or a
    supertrait's), as an impl or a where-clause gives them (rule 37); they were the error const, so `v.test()` with
    `fn test(&self) -> [u8; N + 1]` evaluated its signature's const without `N` (tests/ui
    `generic_const_exprs/dyn-compatibility-ok.rs`). M4 `f75_dyn_method_const_args`.
626. **A const argument written as an expression is typed by its parameter** (`gen_misc.rs`,
    `anon_const_arg_expects`): rustc types an anonymous const with the parameter's type, so the expression of
    `function_with_bytes::<{ &[0x41, 0x41] }>()` is a coercion site to `&'static [u8]` (its literals were `i32`s, and
    lowering read four bytes of the first as the slice's bytes; `-5` for an `i8` was an `i32`). Only a parameter type
    without parameters of its own. tests/ui `const-generics/slice-const-param.rs`. M4 `f76_anon_const_arg_param_type`.
627. **Anonymous consts in the bounds of a return-position `impl Trait` and in a `dyn`'s bindings** (`prep/anon.rs`,
    `opaque_bound_consts`, `Rw::walk` on `TY_DYN`): the opaque type's rows (`-> impl Iterator<Item = [(); { .. }]>`)
    and a signature's `Box<dyn Iterator<Item = [(); { .. }]>>` kept the header lowering's error const; a trait row is
    rewritten with its bound's path, a projection row's term and a `dyn`'s binding term with the binding of the same
    name, as anonymous consts of the fn with its identity arguments (the opaque type's are the fn's). tests/ui
    `impl-trait/closure-in-impl-trait.rs`. Not done: an item declared inside such a const (`{ const FOO: usize = 1;
    FOO }`, `impl-trait/nesting.rs`) has no def (the front does not collect items of a header's anonymous consts), so
    its body's path stays unresolved. M4 `f79_anon_consts_in_impl_trait_bounds`.

### Strict after the merge (agent "strict3", 2026-12-13; rules 660-679 are strict3's)

Three valid programs the strict checker rejected once features of other agents (lower6, constgen) met it.

Measured on the merge with rules 660-663 (2026-12-13, sweep `strict3`): tests/ui run-pass, 3,817 cases, 3,689 pass;
against main's last full results (`expand3full` + `expand3rest`, 3,606 of the same ids pass) 83 pass that failed there
and 6 fail that passed there, each of which fails the same way with main adbeec2's binary (`strict3-regs-main`: async
drop without the feature, an extern type's pointer cast, three proc-macro hosts that reach a stub; one was a launch
flake that passes on both); none of the 100 others that fail here passes with main adbeec2's binary
(`strict3-fails-main`). So no case that passes on main fails here, and nothing went into the lenient group. The cargo
corpus (all 46 programs, `cargo_corpus.py`): 32 pass with main adbeec2's binary and the same 32 here.

After merging main 4ec12d1 (mc1, tail2) with rules 664-667 (sweep `strict3final`, the binary before rule 666's
refinement): 3,714 of 3,817 pass. Of the 81 that did not, main 4ec12d1's binary passes 2 (`strict3final-main`): the
`trivial_bounds` case rule 666 now keeps, and `rangefrom-overflow-debug`, a build timeout under load (GPU lock
contention, load 20); the final binary passes both and `rangefrom-overflow-2crates` (`strict3final-mine2`), and fails no
case that main passes. Cargo corpus (69 programs): 61 pass, a superset of main's (main 4ec12d1 fails the 8 that fail
here: c40, c46, c47, c49, c51, c52, c54, p06). Std hello's check (16 threads, interleaved, load 19-20): main 4ec12d1
31.2-32.1 ms median (cpu 486-490), this branch 32.8-33.3 ms (cpu 506-512): +3-4%, from +6-7% at the strict merge; the rest
is rule 257's `Src: Tr` checks and the waits of rules 507/660 and strict2's `CoerceMany`.

660. **A `!` scrutinee is a diverging variable the patterns decide** (`fire_pat.rs`, `never_scrutinee`;
    `Chk::never_scrut`): rustc coerces a `match` scrutinee and a `let` / `let` condition initializer to a fresh
    variable (`demand_scrutinee_type`, `check_decl_initializer`), and a `!` coerces to anything, so `for _ in match
    return () { () => Some(0) } {}` types the pattern `()` ("this pattern does not match `!`"). A top-level pattern (under
    `|` and parentheses) that is not a binding, whose matched type is `!`, is checked against one variable per
    scrutinee (every arm meets the same), recorded as diverging (the fallback makes it `()`, or `!` in 2024), and
    decides it without waiting. Not when a pattern has an explicit `ref` binding (rustc then takes the scrutinee's own
    type: `&(ref x, 3u8)` against `return` is a mismatch), nor for a `!` nested in the scrutinee's type. The node
    types keep the scrutinee's `!` (`pexp`); the lowering of a `match` with a `!` scrutinee traps before the arms. Not
    done: the lowering of `let () = return;` and `if let Some(_) = return {}` ("fields of !"), as on main. m4
    `f65_uninhabited_casts_floats`.
661. **A trait's const named through the trait in a pattern infers `Self`** (`fire_pat.rs`): `match x { Zero::ZERO =>
    .. }` is typed like the expression `Zero::ZERO` (`use_item`: `<?S as Zero>::ZERO` with `?S: Zero`), and the matched
    type decides `?S`; it was the declared type `Self` ("`Wrapper<usize>` and `Self`"). The callee carries `Self` to the
    lowering (which guessed it from the use's type). `Self::ZERO` inside the trait keeps the trait's own. m4
    `f69_lub_arrays_promotion`.
662. **The `_` of an array type's length is a `usize`** (`lower_ty.rs`, `TY_ARRAY`): `let x: [u8; _] = [5; _]` has a
    const variable for the length (rule 622) and its `_` node, an `E_INFER`, was left a type variable ("this E_INFER
    has an undecided type"); a repeat count's was a `usize` already. m4 `f72_const_var_from_selection`.
663. **Scans of one body's pending items read that body's list** (`Chk::by_body`, `body_item`; kept by `Chk::push`,
    the pending list is never compacted): `proj_decides` (rule 507), `arm_sources` and `expected_of` (`CoerceMany`,
    rule 259) and the expected pointee inputs (rule 514) scanned the whole wave's list per call; the same items in
    the same order, so the results are identical (`CONCORDE_CHECK_REPEAT`'s hash). `drain_own` keeps its queue
    between calls instead of allocating two per call. **The parts a parent pattern relates get no item**
    (`gen_pat.rs`): a struct pattern's fields and the path of a struct or tuple-struct pattern never fired (no binding
    mode is ever set for them) and were tried every round to the end (13,550 items on the std graph, 190,000 of the
    345,000 pattern attempts). Std hello's check (16 threads, `CONCORDE_CHECK_REPEAT=9,16`, interleaved, under load
    12-20): main adbeec2 31.9-43.4 ms median, the merge e71ce4a +1.5-2 ms over main (cpu +25 ms, 5%), with these
    32.2-40.0 ms, at main's or below it (cpu +1-2%). What the merge still adds: rule 257's `Src: Tr` check (5,200 more
    root goals, mostly `field(.., &x)`'s `&dyn Debug`: about 5 ms of cpu), and more attempts of coercions and patterns
    that wait for rustc's order (rules 507, 660).
664. Solver: **a rigid projection through a reference** (strsim's `generic_jaro`: `&'a I1: IntoIterator<Item = E1>`,
    `&'b I2: IntoIterator<Item = E2>`). (a) `for y in b.into_iter()` asked `<&I2 as IntoIterator>::IntoIter:
    IntoIterator`, which both where-clauses fitted (`clause_matches` takes a projection for possibly equal to any type,
    as it might normalize to it): ambiguous, the loop's `IntoIter` undecided. A clause whose self type has another head
    (not a projection, a parameter or a variable) no longer fits a goal whose self type is a projection rooted at a
    type parameter through references and projections (`assemble.rs`, `rooted_at_param_ref`; rustc takes the blanket
    impl through the item bound `IntoIter: Iterator`). (b) The item-bound clauses `<<&I1 as IntoIterator>::IntoIter as
    Iterator>::Item == <&I1 as IntoIterator>::Item` and the `I2` one both fitted the `I1` projection, and the first in
    the environment won (`Elem2` for `Elem1`): a projection clause that fits exactly now wins over one that fits only
    through such an assumed equality (`step_proj.rs`, as `assemble` does for trait clauses). Not done the general way
    (rustc normalizes the param env; `clause_matches` treating `<&P as Tr>::A` as rigid broke `<&mut I as
    Iterator>::Item` in core's `spec_fold`, which an impl normalizes). The std graph's results are unchanged
    (`CONCORDE_CHECK_REPEAT` hash); strsim's own bodies are clean (`CONCORDE_TYPE_ERRORS` of the cargo corpus's
    `c14_strsim_heck`). m4 `f80_never_scrutinee_and_ref_item_bounds`.
665. **Error messages print a closure as `{closure}`** (`errors.rs`, `anon_closures`): a closure's stand-in def is
    numbered in its chunk before the import renumbers it, by the worker's history, so `{closure def120812}` in a
    verdict's message (std's `Map<FromFn<{closure ..}>, ..>: Iterator` undecided) differed between runs: gates.sh's
    check repeats under `CONCORDE_CHAOS` (main's, met at the merge) gave 6 distinct hashes in 6 runs, now 1.
666. Solver: **a global where-clause loses to an impl** (`assemble.rs`; rustc drops where-bounds that name no
    parameter when an impl applies, `candidate_preference`): zerocopy-derive's `impl KnownLayout for Header where u16:
    KnownLayout, ..` made `u16: KnownLayout` an environment candidate, which beat the impl, and `<u16 as
    KnownLayout>::PointerMetadata` had no projection clause: "cannot normalize" in the derived `raw_from_ptr_len`, the
    cargo corpus's `p04_zerocopy` rejected at the merge with main (main built it: the error was silent there). A clause
    is global when none of its arguments holds a parameter, a variable, a projection, an opaque type or an error (a const
    argument keeps it out): an opaque type's bounds, clauses of its environment, are rustc's alias bounds, which beat
    blanket impls (m4 `f90_ambiguous_open_impl_params`). A global bound with an associated-type binding stays (`where
    B: A<X = i32>` under `trivial_bounds`: rustc normalizes `<B as A>::X` by it, to `i32`; tests/ui
    `trivial-bounds/trivial-bounds-inconsistent-projection.rs`, met by the final sweep).
667. **A pointer cast whose target pointee is unknown only in part takes the source's** (`fire_cast`): `$var as *const
    Receiver<_> as *const u8` in crossbeam's `select!` left the `_` undecided, a type error once main's mc1 merge
    (tuple elements of an assignment checked against the place) made the cargo corpus's `c38_crossbeam_channel` build
    as far as it: in phase 2 (rustc checks casts last) a reference or pointer source whose pointee fits the target's
    (`fits`, the coercion rustc tries first) unifies them, and a cast waits in phase 0 while its operand's type is unknown
    and its target pointee holds a variable (it was done before `v`'s binding was typed, without relating anything). m4
    `f81_cast_pointee_holes`.

### Real crates, continued (agent "corpus2", 2026-12-13; rules 560-579 are corpus2's)

560. **An array pattern without `..` fixes an array length that is not a value** (`fire_pat.rs`, `PAT_SLICE`; rustc's
    `check_array_pat_len`, which equates the pattern's array type with the expected one): `tokens.last_chunk()`
    against `Some([TokenTree::Punct(p), TokenTree::Punct(q)])` (thiserror-impl's `follows_path_sep`) left the callee's
    `const N` a const variable ("array length of [u8; {const-error}] is not a value"). M4
    `f62_bool_const_args_slice_pattern_len`. (Const generics are agent "constgen"'s from here on.)
561. **`true` / `false` as a const argument are `bool` values on both sides** (`lower_ty.rs`, `len_const`; concorde-lower
    `ceval.rs`, `eval_consts`): the header lowering writes them `[VALUE, bool, 0/1]` (`const_leaf`), a body path's
    `HasIterator::<false>` (also `{ false }`, braces peeled as the header does) was an anonymous const that unifies
    with anything, so `HasIterator<false> | HasIterator<true>` matched all four of quote's `BitOr` impls and every
    `quote!` repetition's `has_iter` stayed a variable ("layout of _" in thiserror's `to_tokens`, `impl_enum`,
    `fields_pat`). Lowering's value of a `bool` const item or anonymous const is `bool`-typed too (it was `usize`, so
    `impl Check<true> for Has<true>` did not match `Has<F>`). A const item as the argument is still not evaluated by
    the checker (`Has::<F> | Has::<T>` stays ambiguous).
562. **A pattern under a peeled reference waits for the type it matches** (`fire_pat.rs`): rustc resolves the
    expected type structurally at every peel, so after peeling a known `&` an unknown inner type makes the pattern
    wait (phase 0 and the first half of phase 1), as deref patterns already did. `match it.peek() { Some(E::A(_)) .. }`
    on `fields.iter().map(|f| &f.member).peekable()` unified the closure's return variable with `E` (the `Item` under
    `peek`'s `&`), so the scrutinee was `Option<&E>`, not `Option<&&E>`: the match read a pointer as the discriminant
    (thiserror-impl's `fields_pat` took the `Named` arm for a tuple variant; the macro host died with SIGBUS).
563. **Phase 1 runs twice, patterns of an unknown type held in the first** (`round.rs`, `Chk::pat_hold`; the GPU
    driver's `Stepper` the same): what phase 1 decides about expressions (a closure body's coercion to its return
    variable, which waits through phase 0 when the body is a reference) comes before a pattern of an unknown type
    takes its own type, as rustc checks a scrutinee before its patterns. `match it.next() { Some(E::A(_)) .. }` on
    `iter().map(|f| &f.m)` made the closure return `E`. M4 `f62_pattern_under_peeled_reference`.
564. **An argument-position `impl Trait` in an associated-type binding of another is a synthetic parameter of its own**
    (`prep/synth.rs`, `synth_params`): `items: impl IntoIterator<Item = impl Into<OsString>>` (clap_lex's `insert`) has
    two, the inner after the outer ones; the outer's projection row names the inner parameter (rustc's nested universal
    `impl Trait`). The inner one stayed an error type ("layout of [{unsupported:impl-trait}; 1]"). M4
    `f62_nested_impl_trait_args`.
565. **A type-relative path on a type parameter looks at the traits of its where-clauses first** (`fire_path.rs`,
    `pathrel_on`, `param_bound_traits`; rustc's inherent candidates from the param env): `T::from(32u8)` with `T:
    PrimInt` is `NumCast::from`, not the prelude's `From::from` that `impl<T> From<T> for T` also offers (num-bigint's
    `biguint_shl`: "method not found: .unwrap on T"). M4 `f62_param_bound_items_first`.
566. **So does a method call on a receiver whose autoderef chain holds a type parameter** (`probe.rs`, `param_cands`):
    the methods of the parameter's where-clauses (elaborated) are candidates before the traits in scope, with `Self`
    that parameter (`self.endian()` on `&mut Self` is `<Self as Reader>`, not `<&mut Self as Reader>`). In
    `TypedValueParser::parse_ref_`'s default body, `self.parse_ref(..)` took `AnyValueParser::parse_ref`, the method of
    a trait in scope that clap's blanket `impl<P: TypedValueParser<Value = T>> AnyValueParser for P` gives every
    parser: the default method returned an `AnyValue` where its callers read a `u8` (SIGTRAP). M4
    `f62_default_method_own_trait`.
567. **A trait method whose impl only the receiver's unknowns may make apply waits while another trait in scope has a
    method of that name** (`probe.rs`, `trait_applies`): in phase 0, a pick whose `trait: Ambig` evaluation is not
    proven, on a receiver with variables, is ambiguous when `tcands` holds another trait. The nested repetition of
    `quote!` (`$($($a)*)*`) called `quote_into_iter` on `RepInterp<?X>` and took `RepIteratorExt` by value through
    `impl<T: Iterator> Iterator for RepInterp<T>` before `?X` was `&[u8; 2]`, which only `RepAsIteratorExt` takes
    (tests/ui `proc-macro/quote/basic.rs`; M12 `p19_quote_nested_repetition`).
568. **An argument whose formal type is a method parameter its obligations name as a trait argument waits for their
    selection** (`fire_method.rs`, `args_wait_for_selection`; `fire_basic.rs`, `c = 3`): `fn join<S>(&self, sep: S)
    where Self: Join<S>` with `sep: &String` waits in phase 0 and the first half of phase 1 (rule 563) for `[String]:
    Join<?S>` to select `Join<&str>`, then deref-coerces (rustc selects pending obligations before it checks the
    arguments). Unified at once, `?S = &String` made `Output` a `Vec<String>` (clap's `spec_vals`; "Display::fmt for
    Vec<String>"). M4 `f62_argument_waits_for_selection`.
569. **From phase 1 on, a reference coercion with an unknown source pointee decides it at once** (`fire_basic.rs`,
    `unify_now`): the drain takes the last pair first, so of `m.fill(&mut g); m.take(&g)` (`&mut Vec<Id>`, `&[Id]`;
    both waited through phase 0 for `g = Default::default()`) the later site decided `g` (`[Id]`, clap's
    `_do_parse`). Now the first site in order does, as rustc checks them. M4 `f62_source_decided_in_order`.
570. **A non-generic type alias in a field's or signature's type takes the alias's own rewritten type** (`prep/anon.rs`,
    `Rw::walk`; aliases first, up to four rounds for aliases of aliases): the header lowering expands the alias, so
    `state: consts::State512` with `type State512 = [u64; STATE_LEN]` had the error const of the alias's length,
    which the field's own syntax (a path) cannot pair with an `ARRAY_LEN` (sha2: "array lengths of field state do not
    match its type"). M4 `f62_alias_array_fields`.

571. **References to arrays of different lengths as `if` / `match` arms wait for the expression's expectation**
    (`fire_basic.rs`, `ref_arm_lub`): rustc's `CoerceMany` coerces them to the expected type (without one they are a
    mismatch). They wait through phase 0 and the first half of phase 1, where the consumer (an argument's coercion
    site, `writer.write_all(if first { b"\n" } else { b",\n" })`) decides the `if`'s type; unified with the first arm,
    `b",\n"` was a `&[u8; 1]` and serde_json's pretty printer lost its newlines. M4 `f62_array_ref_arms_expected`.
572. **A cast of a fn item to a fn pointer type with holes fills them from the item's signature** (`fire_basic.rs`,
    `fire_cast`): `field_i as fn(_) -> _` (serde_derive's `deserialize_seq`) left the output a variable when the
    item was not generic. M4 `f62_fn_pointer_cast_holes`.
573. **`?` on a `Result` whose error type is unknown, in a fn whose error type is known, registers `F: From<E>`**
    (`fire_basic.rs`, `fire_try`; rustc's `FromResidual` impl for `Result`): its selection decides `E` when one impl
    applies (`impl<T> From<T> for T` for a rigid `M::Error`; the reservation impl `From<!>` is no candidate).
    serde's derived `visit_map` writes `missing_field("x")?`. M4 `f62_question_mark_from_selection`.
574. **A solver binding that is a projection without parameters is normalized before it is applied** (`sig.rs`,
    `norm_open_aliases`): the trait argument of `impl<A: Arr> Extend<A::Item> for TinyVec<A>` binds `<[u8; 4] as
    Arr>::Item`, which an integer variable met as a type that is no integer (`t.extend([4, 5, 6])` took `[i32; 3]`,
    and `Vec::extend` had no impl for it: SIGTRAP in tinyvec). M4 `f62_alias_trait_arg_binding`.

### Expected inputs (agent "tail2", 2026-12-13; rules 720-739 are tail2's)

720. **A call's arguments coerce to the inputs its expected type gives** (`expect.rs`; rustc's
    `expected_inputs_for_expected_output`, `check_argument_types`): where the call (a fn item, a constructor, a method,
    a fn pointer, a closure) has an expected type, its formal output is related to it without binding anything (a
    scratch relation over the variable table, rustc's rolled-back snapshot); each input that holds a variable the
    relation binds becomes that input resolved, the argument's coercion target, and the formal input is equated with
    it. An unsized expected input (`Box::new(x)` against `Box<dyn Tr>`: rustc's `rvalue_hint`) is no target, only an
    expectation an array argument's elements read; an output that does not unify with the expected type (a turbofish,
    a receiver: `v.unwrap_or(Box::new(2u8))` on `Option<Box<u8>>`), and an expected type that holds the body's own
    opaque return type, give none. The expected type is a coercion site's target that is no `if` / `match` arm
    (`expect_at`; not an index's), the type an expected `if` / `match` / block tail was unified with, an argument's
    expected input, and what the expressions around the call pass on of theirs: parentheses, a block to its tail, an
    `if` / `match` to its arms, an array or repeat to its elements, a tuple to its elements, a borrow to its operand
    (`rvalue_hint` of the referent). Before relating, the body's queued equalities go in (`drain_own`: a method's
    receiver, a turbofish). anyhow's `Ref::from_raw(NonNull::new_unchecked(p as *mut E))` against `Ref<dyn StdError>`
    coerces the thin pointer to `*mut dyn StdError`; the call's own coercion of `NonNull<?T>` to `NonNull<?U>` had
    unified both unknown pointees, then `E` and the object type met in the same variable (a mismatch nothing reported)
    and the thin pointer went where a fat one was read (SIGBUS); `Ref::from_raw(NonNull::from(x))` failed with "cannot
    resolve From::from <NonNull<dyn Display>, &u32>". The instance shows: `show(Box::new(5u32))` against `Box<dyn
    Display>` is `show::<Box<dyn Display>>` as with rustc (was `show::<Box<u32>>`, then the result unsized). Oracle:
    semantic 117 -> 115. M4 `f80_expected_inputs`, cargo b05_anyhow.
721. **An impl header's array length through invisible groups evaluates** (`prep/anon.rs`, `literal_len`): an
    interpolated `expr` fragment is an invisible group, a token without text, which the literal evaluation read as an
    empty word; it is a parenthesis now (by its token kind). rand's `impl<T> Fill for [T; $n]` (without
    `min_const_gen`: `impl_fill_arrays!($n - 1, ..)`, 32 deep, and `$n / 2` from 4096) kept the error const, every
    impl matched `[u8; 8]`, and `rng.fill(&mut buf)` failed with "cannot resolve rand::rng::Fill::try_fill <[u8; 8],
    StdRng>". The macro's `!div` arms needed the expander's fix too (`concorde-expand/EXPAND.md`: an interpolated `expr`
    after a complete operand starts another expression). M4 `f91_impl_array_len_chains`,
    `f91_invisible_group_ends_expr`, cargo c29_rand.
722. **A raw pointer constant pattern compares the pointer's word** (`concorde-lower` `pat.rs`; lowering): getrandom's
    `match self.addr.load(..) { Self::UNINIT => .., addr => .. }` with `const UNINIT: *mut c_void = 1 as *mut c_void`
    asked the back end for a compare-and-jump of pointers, which has no code for it ("no stencil for op code 71 type
    7"); it is the 64-bit compare. M4 `f91_pointer_const_pattern`.
723. **The header kernels read every argument of a shorthand path's trait ref** (`shaders/lower.metal`, `mode != 0`;
    `shaders/preds.metal`, `put_projection`; CPU twin `concorde-ty` `shorthand.rs`): `<T as Tr<..>>::Name`, `P::Name`,
    `Self::Name` and a projection bound `P: Tr<.., Name = X>` built the ref that leads to the item in arrays of 16 and
    lost the arguments past them without a word (a trait ref of 20 arguments: the 20th, which picked the impl, gone);
    each argument is now read where it is, by a walk back through the supertrait hops (fuel sites `PROJ_ENV`,
    `PROJ_ARGS`, `PROJ_BACK`, `PRED_PROJ_ARGS`). A shorthand path's row also has room for the ref of the item's trait
    (`shorthand_pad` in `ty_kids_count`: kid entries nobody reads): `Self::Name` in a trait of 9 or more parameters
    has no kid for the trait's identity list, and its row overflowed ("lowering tables still overflow after 4
    retries"). A projection bound wider than a predicate row (`LK`, 32) fails the stage (status `WIDE_PROJ`) instead of
    losing the rest. GPU == twin on a 20-argument crate and on the std graph's 3,039 shorthand types
    (`tests/shorthand.rs`). M4 `f91_twenty_argument_trait_refs`.

### Miscompiles of real crates (agent "mc1", 2026-12-13; rules 600-619 are mc1's)

600. **A reference argument whose pointee is not typed yet waits when its target's `?T` is shared with another
    input** (`fire_basic.rs`, `fire_coerce`, rule 17's `c = 2` wait extended to an unresolved source pointee):
    `mem::replace(&mut x.ast, Ast::empty(..))` with `x.ast: Box<Ast>` (regex-syntax's heap-stack `Drop` for `Ast`)
    is rustc's deref coercion of the first argument, `T` the `Ast` its expected output gives. The field is typed after
    the call fires (it waits for `x`'s autoderef), so the coercion met `&mut ?F` to `&mut ?T`, unified, and `T` became
    the box: `replace` wrote a 16-byte `Ast` over the 8-byte box field and returned it as a box (a SIGSEGV in safe code;
    regex-syntax, regex). Now the site waits in phase 0 until the field's type is known, and the other argument decides
    `?T` as rule 17 has it. Only a plain type variable waits (an integer or float literal's variable never derefs).
    The hybrid checker sends every coercion to the CPU rule (`gpu::driver::STALE`), so its twin is unchanged. M4
    `f80_replace_through_box_field`.
601. **A raw pointer coercion whose source and target pointees are both unknown waits in phase 0** (`fire_basic.rs`,
    `fire_coerce`): rustc has checked the source before it coerces. anyhow's `object_ref` returns
    `Ref::from_raw(NonNull::new_unchecked(addr_of!((*p)._object).cast_mut()))` as a `Ref<dyn StdError + ..>`; the
    field's base is `Ref<<ErrorImpl<E> as CastTo>::Target>`, typed once the projection normalizes, so the coercion of
    `*mut ?F` to `new_unchecked`'s `*mut ?U` came first and unified the pointees, and phase 1's `NonNull<?U>` to
    `NonNull<dyn ..>` then made the field's type the object type: the thin `*mut E` was read as a fat pointer and
    printing an `anyhow::Error` crashed (b05_anyhow). Now `?F` is `E` first, and the coercion unsizes it as rustc does.
    Oracle unchanged (10,724 compared, 10,303 exact, semantic 117). M4 `f81_raw_pointer_unsize_source_first`.
602. **A `let` annotation decides a call's `?T` when an input is `&?T` / `&mut ?T` and the output is `?T`, and the
    argument only derefs to the annotation** (`fire_call.rs`, `call_args`, `c = 5`, or 6 with rule 17's sharing;
    `fire_basic.rs`, `fire_coerce`, `let_expectation`): rustc's expected inputs for the expected output. `let b: Big =
    mem::take(&mut n.left)` with `left: Box<Big>`, `let c: Big = Clone::clone(&boxed)`, `let v: Vec<String> =
    mem::replace(&mut boxed_vec, ..)`: `?T` is the annotation's type and the argument deref-coerces to it. The checker
    took `?T` from the argument (the box), the call's box was stored as a `Big`, and the program read garbage (a
    mismatch the checker counts but does not report). Also through references: `let t: String = Clone::clone(&sr)` with
    `sr: &String` clones the `String` (it returned the reference). Only a `let` with a type (through parentheses) is an
    expectation here, and only when the argument's pointee has another head that its deref steps reach (a literal's
    variable fits a number: `let k: i32 = Clone::clone(&&5)`); a source, or a deref step, still unknown waits in phase
    0. Not done: `Clone::clone(&rc)` with `rc: Rc<String>` into a `String` (an overloaded deref):
    `Self` is the `Rc` before the argument's coercion fires (as before this rule; rustc clones the `String`). M4
    `f82_let_expected_deref_input`.
603. **The value of an assignment has the place's type as its expectation** (`genr.rs`, `tuple_expected`; rustc's
    `check_expr_assign`): a tuple assigned to a place is checked against the place's element types, each element a
    coercion site. crossbeam-channel's `select!` writes `sel[i] = (r, i, r as *const Receiver<_> as *const u8)` with `r:
    &Receiver<T>` into a `[(&dyn SelectHandle, usize, *const u8); N]`: the tuple stayed `(&Receiver<T>, usize, *const
    u8)` (the assignment's coercion of two tuples only unifies, and the mismatch was counted, not reported), the
    lowering stored its 24 bytes over the 32-byte element, the handle's vtable was its index, and `run_select` crashed
    (c38_crossbeam_channel, SIGSEGV). Not for a destructuring assignment, whose value rustc binds without an expected
    type. Likewise the tail of a closure body with a return type (`|| -> (&'static dyn H, u8) { (&X, 1) }`) and a `break`
    value, which has the expectation of the loop or labeled block it leaves (rustc's `check_expr_break`): both crashed
    the same way. M4 `f83_assign_tuple_expected`.

### Real crates, third round (agent "corpus3", 2026-12-13; rules 700-719 are corpus3's)

700. **An evaluation that leaves impl parameters open is ambiguous while the goal has inference variables**
    (concorde-ty `solve_cpu/step_trait.rs`, `step_cand.rs` `cand_answer`): a lone impl whose evaluation is ambiguous,
    or holds with an impl parameter bound only to a variable of the candidate (a projection of the goal's variables,
    `<?I as Stream>::Token`, normalized to one), was an error (`Why::Unbound`), which the method probe read as "not
    applicable". With variables in the goal it is now `Ambig` with the candidate's bindings of the goal's variables
    (rustc's ambiguous evaluation); without, it stays the error (T1 lowered something short). winnow's tuple impl
    `Parser<I, (O1, O2), E> for (P1, P2)` with `P1` the opaque type of `opt(b"..")` or `opt(one_of(..))`: toml_edit's
    `(..).void()` and `(..).take()` were "method not found". M4 `f90_ambiguous_open_impl_params`.
701. **`?` waits for a closure's return type** (`fire_basic.rs`, `fire_try`): when the operand is a `Result` whose
    error type is unknown and the target (the closure's return type) is still a variable, the item waits through
    phase 0, then meets the target's error type (directly, or through `F: From<E>`, rule 573), as rustc's
    `FromResidual` obligation waits for the return type. winnow's `dispatch!` closure (`let c = peek(any)
    .parse_next(i)?; match c { .. }`, arms of `Result<_, ErrMode<ContextError>>`) left `Result<u8, _>`. M4
    `f90_try_in_closure_waits`.
702. **An opaque type's environment has its supertraits' bindings, and autoderef steps through its `Deref` bound**
    (concorde-ty `solve_cpu/opaque.rs`, `env_with_opaques`, as `env.rs` elaborates where-clauses with `super_projs`;
    `fire_basic.rs`, `deref_step`): zerocopy's `fn as_byte_slice(&self) -> &impl ByteSlice` with `trait ByteSlice:
    Deref<Target = [u8]>`: `b.deref().as_ptr()` was "method not found: .cast on _" (rand_chacha through ppv-lite86,
    zerocopy) and `b.len()` found nothing. M4 `f90_opaque_supertrait_binding`.
703. **An impl header's array length that names a const item** (`prep/anon.rs`, `len_item`, `item_value`): the header
    lowering leaves `impl From<Hash> for [u8; OUT_LEN]` an error const (the header resolver has no `Res` for the
    tokens of an `ARRAY_LEN` leaf), so the impl took no part in selection and its items' `Self`, `&self` had no
    layout (blake3: "layout of [u8; {unsupported:const-expr}]"). The leaf's one identifier is looked up as a value
    entry of the impl's module (a `use`d name is one; glob imports and preludes are not looked at); the const's value
    when its initializer is one of literals, else `[UNEVAL, item, 0, CONST_ITEM]`. Impls are rewritten before the
    other defs, and `Self` paths and the self parameters of their items take the new self type. M4
    `f90_impl_header_const_len`.
704. **A reference coercion with an unknown source pointee waits through the first half of phase 1 too**
    (`fire_basic.rs`, `fire_coerce`): the closure bodies that waited through phase 0 for their return types (a
    reference body) decide them there first, and what depends on them is typed before the coercion takes the
    target's pointee (rule 569 then decides in order in the second half). displaydoc's `display`: `let joined =
    literals.map(|lit| ..).collect::<Option<Vec<_>>>()..join(" ")` over `attrs.iter().map(|attr| &..)` knew `joined`
    only after the inner closure's body met its return type, and `LitStr::new(&joined, span)` made it a `str` ("fat
    pointer value of type &str is Sc"; the macro host of every crate using displaydoc trapped). M4
    `f90_ref_coercion_after_closures`.
705. **A trait declared in a const's or static's body is in scope in the items beside it** (`prep/mod.rs`,
    `body_traits`, as for a fn's body): displaydoc's `const _: () = { trait DisplayToDisplayDoc { .. } impl Display
    for E { .. a.__displaydoc_display() .. } }` was "method not found". M4 `f90_trait_in_const_body`.

### Real crates, fourth round (agent "corpus4", 2026-12-13; rules 740-759 are corpus4's)

740. **An impl header match is no match when its bindings are cyclic through the impl's parameters** (concorde-ty
    `solve_cpu/unify.rs`, `header_cycle`, called by `match_impl`): the header is a pattern whose parameters bind to
    goal types (`pbind`) while goal variables bind to header types (`ivar`, `ipat`), and the occurs check of one
    binding cannot see a cycle through a parameter. Against `&?0: Mul<&?0>` (`&base * &base` with `base` still
    unknown), num-rational's `impl<'a, T> Mul<T> for &'a Ratio<T>` gave `?0 = Ratio<T>`, `T = &?0`; resolving the
    candidate's first obligation built `Ratio<&Ratio<&..>>` without end, and the check of num-bigint's `plain_modpow`
    passed 10 GB in every build with `num` (c54). Now the impl does not apply, as rustc's occurs check decides; the
    one candidate left binds `?0`. A depth-first search over the variables and parameters the bindings name. M4
    `f91_impl_header_cycle`.
741. (Rule 722, found again in rustix's `Weak::get`: a raw pointer constant pattern compares the pointer's word. The
    fix landed twice; the merge keeps tail2's.)
742. **A false `#[cfg]` that an expression macro's expansion starts with removes the call** (concorde-expand
    `driver/defs.rs`, `cfg_target`): bitflags' `__bitflags_expr_safe_attrs!` expands to `#[cfg(..)] { .. }` as an
    element of its `FLAGS` array; the expansion hangs off the `E_MACRO` node after the arena's other nodes, so the
    sibling rule (an attribute and the expression after it) took the call's own end as the range's end, which ran
    backwards (an internal error, "slice index starts at .. but ends at .."; once clamped the element stayed). The call
    goes, with every call whose whole expansion it is, as rustc removes an optional expression. M4
    `f91_cfg_in_expr_expansion`.
743. **A macro path through a `pub use .. as ..` of the crate it names** (concorde-expand `driver/scope.rs`,
    `resolve_path_in`, `path_crate`): `icu_locale_core::subtags::script!("Zzzz")` is that crate's `pub use
    subtags_script as script;` of a `#[macro_export]` macro a macro defined; the renames were looked for in the calling
    crate only, and the call stayed unexpanded ("associated item not found" for icu_properties' `SINGLETON`s). A
    path of several segments that starts at a crate (`krate::`, `$crate::`, `crate::`) looks at that crate's renames.
    M10 `c14_macro_path_reexport`.
744. **Const arguments of item types that are integer arithmetic over the sizes of primitive types are values**
    (`prep/anon.rs`, `literal_len`, `fold_prim_layout`): `{ size_of::<u16>() }` (also through `mem::`, `core::mem::`,
    `std::mem::`, a leading `::`, and `align_of`) is the type's size on this target, in an impl header (zerovec's
    `impl RawBytesULE<{ size_of::<$unsigned>() }>`, which has no body to evaluate an anonymous const in) and in other
    item types (`type ULE = RawBytesULE<{ size_of::<$type>() }>;`), as a `usize` value like a literal argument. They
    were the error const, which matches every length, so the three inherent impls were all candidates for
    `as_unsigned_int` ("layout of {error}" in icu_provider). A const argument of other literals (`{ 2 * 3 }`) is a
    value too now (was an anonymous const that lowering evaluated). M4 `f91_impl_header_size_of`.
745. **Opaque environments are made over the canonical goal, and a child goal canonicalized anew gets its own**
    (concorde-ty `solve_cpu/opaque.rs`, `env_with_opaques`, `child_env`; `solver.rs`, `root_goal`): the bounds of an
    opaque type whose arguments hold inference variables (`opt(one(b'+'))`, its `I` the caller's variable) were added
    to the env with the checker's raw variables while the goal was canonicalized, so they named other variables than
    the goal (or none), and an opaque bound could not bind the goal's. Now the env is computed from the canonical
    arguments; such an env (`open_envs`) is in that goal's numbering, so the nested goals a candidate canonicalizes
    again (`step_cand.rs`, `step_proj.rs`) get the env of their own canonical arguments, made from the same base env.

746. **An import whose whole path names a module** (concorde-resolve `shaders/imports.metal`, `cpu/imports.rs`,
    `process_import`): `use crate as name;`, `use super as name;`, `use crate::{self as name}`, `use $crate as ..`.
    The last segment, a keyword, was looked up as a name and never found; now the walk takes the whole path and the
    binding (type namespace) is that module's def. icu's baked data declares `pub mod icu { pub use crate as
    properties; }` in a `const _` block and its macros write `icu::properties::provider::..` ("unresolved path"). Kernel
    and CPU version together; `tests/cpu_vs_gpu.rs` `imports_naming_modules` (first run on that tiny input at
    `CONCORDE_GPU_MAX_MS=100`). M4 `f91_use_module_itself`.
747. **A `macro_rules!` defined in a block is visible in that block only** (concorde-expand `driver/scope.rs`,
    `scope_boundary`): the textual scope climbed to the enclosing module, so url's `check_invariants`, which defines an
    `assert!` returning an `Err`, gave it to every method after it ("layout of Result<_, String>: inference
    variable" in `restore_already_parsed_fragment`). M4 `f91_block_macro_scope`.
748. **A `dyn` binding of a supertrait with parameters of its own decides the source's projection** (`unsize.rs`,
    `unsize_hint`): `&mut impl FnMut(&str) -> Option<O>` unsized to `&mut dyn FnMut(&str) -> Option<T>` registers
    `<Src as FnOnce<(&str,)>>::Output == Option<T>`, the supertrait's arguments from elaborating the principal
    (bindings of supertraits with parameters were skipped). derive_more's format parser `alt(&mut [&mut map(str("{{"),
    |i| (i, None)), ..])` left the closures' `None` as `Option<_>` and the macro host trapped. M4
    `f91_unsize_opaque_fn_output`; with rule 745, M4 `f91_opaque_env_canonical` (corpus3's `tup7.rs`).

749. **`<P>::Name` in an item's type, `P` a type parameter or `Self`, is the projection through the bound that has
    the item** (`prep/anon.rs`, `qself_shorthand`, `trait_item`): a qualified path without a trait (zerovec's `type
    ULE = Tuple2ULE<<A>::ULE, <B>::ULE>;`, written so by a macro whose `$t:ty` cannot be followed by `::ULE`) was
    left an error type by the header lowering, which plans `P::Name` but not `<P>::Name` ("layout of ZeroSlice<(..)>:
    error type" in icu). A CPU post-pass over the collected types, as for the anonymous consts: the bounds of `P` among
    the where-clauses of the def and its generics parents (and a trait's own `Self`), the first whose trait or a
    supertrait has the associated type. M4 `f91_qself_shorthand_in_items`.
750. **A projection whose self type is an alias rooted at a variable is undecided** (concorde-ty
    `solve_cpu/step_proj.rs`, `step_norm`, `infer_rooted`): normalizing `<<?P as Deref>::Target as Future>::Output`
    (the value of `<Pin<?P> as Future>::Output`) asked for the inner alias as a self type and failed; the checker
    dropped the projection, and the futures `select!` poller's `__PrivResult<_, _>` stayed open. It is now `Ambig`
    (the checker waits for `?P`). M4 `f91_projection_on_open_alias`.
751. **`Pin<Box<[T; N]>>` coerces to `Pin<Box<[T]>>`, and a pinned source waits for a target an earlier argument
    decides** (`fire_basic.rs`, `pin_unsize`, `fire_coerce`): `Pin`'s `CoerceUnsized` was modelled for objects only,
    and `mem::replace(elems, Box::pin([]))` unified `T` with the source's array type before the destination decided it
    (futures' `JoinAll::poll`). M4 `f91_pin_box_slice_unsize`.
752. **A macro path into a crate is that crate's own macro, then what its `use`s bring in, then a dependency's
    exported macro** (concorde-expand `driver/scope.rs`, `resolve_direct`, `resolve_path_in`): `krate::name!` and
    `$crate::name!` went to the dependencies' exports (std first) before the crate's own `use`s, so `futures::join!`
    (futures' `pub use futures_util::join;`) was core's `join!`, and futures-util's `$crate::join_internal!` (`pub use
    futures_macro::join_internal;`) core's internal helper ("no rules expected this token"). M10
    `c15_macro_reexport_before_deps`.

753. **A header path with a leading `::` names an extern crate** (concorde-resolve `shaders/paths.metal`, `res_paths`;
    `cpu/paths.rs`; `twin/steps.rs`): body paths prepended `SEG_ROOT` for a global path, header paths dropped it, so
    `f: &mut ::core::fmt::Formatter<'_>` beside a module named `core` (miniz_oxide's `inflate`, which also has `use
    self::core::*;`) found the module ("method not found: .write_str on &mut {error}" in flate2 and png). A qualified
    path's trait segment count takes the root word in. Kernel and CPU version together; `tests/cpu_vs_gpu.rs`
    `global_header_paths` (first run on that tiny input at `CONCORDE_GPU_MAX_MS=100`). M4 `f91_global_path_in_signature`.
754. **`$x:pat` is `pat_param` in a macro of an edition-2015 or 2018 crate**: found independently by agent strict3
    (rule 506, whose version, the edition of the crate whose macro wrote the definition, the merge kept): httparse's
    `($e:expr => $pat:pat |? $ret:expr)` never matched ("unexpanded macro").
755. **`m!(..);` gives its expansion's last statement the semicolon, through nested statement macros** (`prep/flatten.rs`,
    `semi_last`; strict3 made the same change, kept once in the merge): a statement macro with `;` (`F_STMT_SEMI`) whose expansion is another statement macro and then a
    `match` left that `match` a tail statement that must be `()` (httparse's `expect!(bytes.next() == b'\n' => ..);`:
    "literal pattern of a non-scalar"), as rustc's `MacStmtStyle::Semicolon` applies to the last statement. With rule
    754, M4 `f91_pat_param_and_stmt_semi`.
756. **A macro path through an `extern crate .. as alias`, and macro path resolution with a bound** (concorde-expand
    `driver/scope.rs`, `path_crate`, `extern_alias`, `resolve_path_in`): `_serde::__require_serde_not_serde_core!()`
    after `extern crate serde as _serde;` (serde_derive's output) is serde's no-op, not serde_core's `compile_error!`
    that the dependencies' exports (ron before serde) gave first. The `use` leaves a resolution follows are visited once
    each and at most 256 in all: with rule 752 a crate's `use`s are followed at every level of a path, and a name
    imported by many `use`s of a crate (postcard with heapless) made the search exponential (the build never ended).
757. **An inherent impl whose header the post-pass completes is no longer an error impl** (`prep/anon.rs`): the
    header lowering flags `impl RawBytesULE<{ size_of::<u16>() }>` `ERROR` (an error const); the post-pass writes the
    value but cleared the flag only for trait impls, so strict3's header check (`errors::of_headers`) rejected the
    program ("cannot find a type or trait in this impl's header"). M4 `f91_impl_header_size_of`.

### Found by differential fuzzing (agent "fuzz", 2026-12-13; rules 780-799 are fuzz's)

The fuzzer (`crates/concorde-driver/tools/fuzz/`, `docs/LOWER.md` "Differential fuzzing") builds random programs with
rustc and Concorde and compares what they print.

780. **The operand of a borrow has the borrow's expected referent as its expected type, when that is sized**
    (`genr.rs`, `ref_operand_expects`; `fire_basic.rs`, `fire_coerce`; rustc's `check_expr_addr_of` with
    `Expectation::rvalue_hint`): a plain block with a tail, an `if` with `else` or a `match` under `&` / `&mut` is
    marked (`Chk::ref_expect`); a block's tail becomes a coercion site to the block's type, and the tail or the arms
    wait in phase 0 for that type when they could coerce (a pointer, a box, a fn item or closure: `c = 1`, and for arms
    `arm_of_ref_operand`). When the borrow coerces to `&Y` / `&mut Y` with `Y` known and not a slice, `str`, `dyn` or
    parameter, the operand's type is `Y` first (`borrow_of_ref_operand`), so the tail or arms unsize to it.
    `h(&mut { Box::new(D(1)) })` against `&mut Box<dyn Tr>`: the block was `Box::new`'s `Box<?T>`, the borrow's
    coercion (no unsizing through `&mut`) made `?T` the object type, and the `Box::<dyn Tr>::new` instance that could
    not be compiled trapped when called; `&mut if c { Box::new(a) } else { Box::new(b) }` likewise. An unsized
    referent (`&{ [1u8, 2] }` as `&[u8]`) is no expectation: the operand keeps its type and the borrow unsizes. M4
    `f91_borrow_operand_expected`.
781. **An `if` / `match` / block in an expected position takes the position's type before its arms decide it**
    (`genr_ctl.rs`, `gen_block`, `gen_if`, `gen_match` with `tuple_expected`; `fire_basic.rs`, `fire_coerce`,
    `expected_node`): an argument, a field's value, an array or tuple element, `Some(..)`'s argument, the value of an
    assignment (rustc's `check_expr_with_expectation` with `ExpectHasType`, the arms its `CoerceMany`). Such a node is
    marked (`Chk::ref_expect`); a block's tail becomes a coercion site to the block's type (`c = 7`), and the tail or
    an arm waits in phase 0 for that type when it could unsize (a reference, a raw pointer, a box or another
    `CoerceUnsized` ADT; fn items and closures meet by `arm_lub` as before); the site the node meets unifies its
    type with a known target first. `f(if c { Box::new(D(1)) } else { Box::new(S("x")) })` against `Box<dyn Debug>`,
    `&[if c { .. } else { .. }]` against `&[Box<dyn Debug>]`, `H { f: if c { .. } else { .. } }`: the first arm made
    the `if` a `Box<D>`, the second (a `Box<S>`) was stored as one (a mismatch the checker counts and does not
    report), and the program printed the wrong value through the wrong vtable. M4 `f91_arms_expected_type`.
782. **A call in an expected position coerces an argument to the input its expected output gives** (`fire_call.rs`,
    `call_args`, `c = 8`; `fire_basic.rs`, `arg_of_expected_call`, `release_expected_call`; rustc's
    `expected_inputs_for_expected_output`): an argument whose input is a variable `?T` of the output (`Some(x)`,
    `gid(x)`, `Box::new(x)`) waits through phase 0 and the first half of phase 1, when it could unsize, for the call's
    output to meet its expected type (the call node is marked; its site unifies a still unknown output with a known
    target, as for rule 781). `h(gid(Some(gbox(D(5)))))` against `Option<Box<dyn Tr>>`: `Some`'s `?T` was the
    argument's `Box<D>`, an 8-byte option passed where a 16-byte one was read (SIGSEGV). A site that decides nothing
    of `?T` (an unsizing to `Box<dyn ..>` or `Box<[U]>`: rustc has no sized expected input there) releases the call,
    and the arguments decide as before. `CONCORDE_EXPECT_CALLS=0` turns the rule off. M4 `f91_call_expected_inputs`.
    An arm, tail or argument whose source points at something unsized already (`Box<dyn Tr>`, `&[T]`, `&str`) has
    nothing left to unsize to and decides at once (`points_to_unsized`).
    An input `&?T` / `&mut ?T` whose `?T` is the output (`Clone::clone(&x)`, `mem::take(&mut x)`, rule 602's `c =
    5`) marks the call too, and its argument waits in phase 0 when its pointee may deref: the expected output decides
    `?T` and the argument deref-coerces to it, as a `let` annotation does. `S0 { b: Box::new(Clone::clone(&boxed)) }`
    with `b: Box<f64>` and `boxed: Box<f64>` cloned the box, and its pointer was read as the `f64`; `Err(Clone::clone(
    &*bb))` with `bb: Box<Box<String>>` likewise (seeds 1023, 1066, 1114, 1135). M4 `f91_clone_through_box_expected`.
783. **An assignment's value waits through the first half of phase 1 too** (`genr.rs`, `c = 9`; `fire_basic.rs`):
    rustc checks the statements before it first, so the place's type is not decided by the value when an earlier
    expression decides it only in phase 1. `let mut v = vec![if c { Box::new(D(51)) as Box<dyn Tr> } else { .. }]
    .pop().unwrap(); .. v = Box::new(String::new());`: the array element waited through phase 0 for an expected type
    (`c = 1`), and so did the assignment's value; in phase 1 both decided `v` at once and the `Box<String>` won: the first
    box was read as a `String`. Now the element decides, then the value unsizes to `Box<dyn Tr>`. M4
    `f91_assign_waits_for_earlier`.
784. **A `let` statement in a closure reads nothing of its initializer's place beyond what its bindings take**
    (`capture_expr.rs`; rustc's `walk_local` without `maybe_read_scrutinee`): `let (_, b) = v;` captures `v.1` only. A
    shared borrow of all of `v` was recorded as for a `match` scrutinee, so with `v.1` moved, all of `v` was captured
    by value: the closure dropped `v.0` while the fn still used it (a use after free, a double free). A `let`-`else`
    still reads (it tests its pattern). The lowering binds such a `let` through the captures of the parts
    (`concorde-lower` `pat_bind.rs`, `bind_captured`, `Origin::Captured`); a place a closure does not capture at all
    (`match p.0 { (_,) => .. }`) is not looked up (it was an unbound local of the closure's body). M7
    `d38_closure_let_partial_captures`, M4 `f91_closure_uncaptured_scrutinee`.

## T5: const eval

Array lengths, const generic arguments, enum discriminants that need it, consts and inline `const { .. }` blocks are
evaluated at compile time (`concorde-lower` `ceval.rs`, `LOWER.md`, "lower3"): the initializer is lowered with the
ordinary lowering into a scratch module and run by the IR interpreter (`interp.rs`), lazily lowering what it calls;
`const_eval_select` takes its const arm there, `const_allocate` allocates on a const heap, `ptr_guaranteed_cmp`
answers as rustc's evaluator. The value comes back with its pointers (`CVal`) and is placed as data where it is used.
A static's value is evaluated the same way and placed in its room as data (`LOWER.md`, "lower4"); only a static whose
evaluation fails has its initializer run before `main`.

## Layout (feeds concorde-mir)

Layouts are computed per concrete type with rustc's algorithm: field reordering for `repr(Rust)`, niche filling
(`Option<&T>`, `Option<NonZero*>`), and `repr(C)`/`repr(transparent)`/`repr(u8)`/`repr(align)`/`repr(packed)`.
Programs and std observe `size_of`/`align_of` and rely on documented layout guarantees, so we match rustc exactly.
Oracle: a layout dump to be added to concorde-oracle.

## Build order

1. Interner, T1 collection, T2 index, compared against `--sigs` on core/alloc/std.
2. The T3 solver on goals harvested from the oracle's method callees, so selection is checked in isolation.
3. A T4 prototype on a body subset (paths, calls, literals, method calls, fields, operators), measuring fidelity
   and round count. Then extend construct by construct.
4. T5 and layout, driven by what lowering needs for the first end-to-end programs.
