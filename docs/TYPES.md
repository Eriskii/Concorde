# Types: collection, trait solving, and body type checking on the GPU

The largest stage. Read `MIDDLE.md` first. The oracle is `concorde-oracle --sigs --typeck --mono`; its canonical type
syntax (`crates/concorde-oracle/FORMAT.md`) is what our dumps print too, so results can be diffed line by line. The body
checker is `concorde-check` (`CHECK.md`); the interner, the collection kernels and the CPU trait solver are
`concorde-ty` (`FORMAT.md`). This file has the design (T1-T5, layout, build order), the GPU versions of the check built
and measured so far ("T4 on the GPU"), and the typing rules, numbered: code cites them as "rule N".

## The core problem

rustc type-checks each body serially. A GPU thread is roughly 50-100x slower than a CPU core at serial, branchy code, so
"one thread per body" makes the slowest body the critical path. rustc checks all of core at about 50 us per body on a
CPU core, and we need ~3k-15k bodies done in a few milliseconds of an always-cold GPU.

So we do not port rustc's checker thread by thread. We turn inference into **data-parallel rounds over every expression
node of every body at once**:

1. Constraint generation, parallel per node.
2. Solving equalities, parallel unification.
3. Resolving whatever became decidable (methods, fields, operators, coercions, trait goals), parallel per pending item,
   which emits new constraints.

Repeat until nothing changes. The number of rounds tracks the longest chain of method calls whose receiver depends on
the previous call (iterator chains), not the number of bodies or nodes.

This is the main bet in the design. The rounds run on the CPU today (chunks of bodies on every core); the GPU versions
and why they have not won yet are in "T4 on the GPU". The fallback design, if fidelity can't be reached with rounds, is
a per-body serial checker (bytecode on GPU and CPU) for the bodies flagged order-sensitive.

## Representation

- **Types** are `TyId: u32` in one global hash-consed interner. An entry holds a kind (u8), flags (`HAS_INFER`,
  `HAS_PARAM`, `HAS_ALIAS`, `HAS_ERROR`, ...) and two u32 payloads. Generic-argument lists, tuple elements and fn inputs
  are interned `ListId`s pointing into a u32 pool. Equal types have equal ids.
- **Kinds:** bool, char, int/uint (8-128, size), float (16-128), str, never, tuple, array (ty, const), slice, raw
  pointer, reference, fn def (def, args), fn pointer (sig), closure (def, args incl. signature and captures as types),
  ADT (def, args), foreign, dyn (predicates), param (index), alias (projection / opaque / inherent / free, def, args),
  infer (body-local var), error. A coroutine is a closure whose kind argument is the marker `(UINT0 + flavor, yield)`
  and whose signature is `fn(resume) -> return` (`consts::coro`, rule 76). A fn pointer or `dyn` also lists the region
  positions its own binder binds (rule 441).
- **Regions are erased on the critical path.** Selection never depends on them in valid code (binders aside, rule 442),
  and codegen ignores them. Borrowck, which runs off the critical path and only on the user crate, reconstructs them.
- **Consts:** `ConstId` interned. A const is a value tree (integers, bool, char, aggregates), a param, or an unevaluated
  `(def, args)` (`UNEVAL`, whose args are folded like a type's, rule 162).
- **Determinism:** many threads intern concurrently. The winner of a slot is the requester with the smallest key, via
  `atomic_min` on a 64-bit (round, node, k) key, and ids are compacted by rank at the end of each round. This is the
  same rank-of-first-occurrence rule the lexer uses for symbols. Interner ids may shift: `TypeId::of` is a 128-bit hash
  of the type's structure (`concorde-lower` `canon::type_hash`), not an id.

## T1: collection (per item, parallel)

For every surviving item, lower header ASTs (resolved paths from concorde-resolve) into interned forms:

- `generics_of`: params, defaults, parent generics.
- `predicates_of`: where-clauses, bounds, implicit `Sized`, supertrait elaboration.
- `type_of`: fn signatures, field types, impl self types, associated type values, consts and statics.
- Trait refs of impls.
- Lang items (`#[lang]`), intrinsics, and `#[rustc_*]` attributes with semantic effect (see `CENSUS.md`).

The header kernels leave some shapes to CPU post-passes in `concorde-check` `prep/` (`synth.rs`: `impl Trait`
parameters, associated-type bounds, `async fn` outputs; `anon.rs`: anonymous consts, header array lengths and const
arguments; `tait.rs`: type alias `impl Trait`). A def's generics and where-clauses come from its **generics parent**
(`World::generics_parent`, which stops at a module and at a body owner), never from its def parents: an `fn` declared
inside a method of `impl<T, const N: usize> Mask<T, N>` has only its own parameters. Param envs, `is_const_arg`,
`register_preds`, closure and synthetic identity arguments, bound traits and type-relative paths all walk it.

Oracle: `--sigs`.

## T2: impl index

- **Trait impls:** keyed by (trait DefId, simplified self type), i.e. rustc's `SimplifiedType` fast-reject key, sorted
  with segment offsets. Blanket impls (`impl<T> Tr for T`, about 225) live in a separate per-trait list.
- **Inherent impls:** keyed by simplified self type, including core/alloc's incoherent impls on primitives
  (`#[rustc_allow_incoherent_impl]`).
- **Specialization:** `min_specialization` is used by std (`SpecExtend`, `SpecFromIter`, ...). The index kernel
  (`ix_spec`) precomputes the specialization parent of every impl that participates, by headers and `default` items; the
  solver orders impls with equal headers by where-clauses (rule 93) and translates arguments (rule 336).

## T3: trait solver

`concorde_ty::solve_cpu` (`FORMAT.md`, "T3: the CPU solver"); the rules marked "Solver" are its.

**Goals:** `Trait(trait_ref)`, `Projection(alias -> term)`, `ConstEvaluatable`, plus well-formedness, which we skip on
the critical path.

**Candidates:**
- impls, from an index lookup followed by header unification (rule 740: no cyclic header bindings)
- where-clauses in the param env (preferences: rules 69, 664, 666)
- alias bounds of projections and opaque types (rules 44, 266, 702)
- builtin impls:
  - `Sized`, `Copy`/`Clone` for primitives, tuples, arrays, closures and fn pointers
  - the Fn traits for closures, fn defs and fn pointers; `AsyncFn*` (rule 140); `FnPtr` (rule 53)
  - `Tuple`, `Pointee`, `DiscriminantKind`, `Destruct`, `Unsize`; coroutine traits (rule 77); `Field` (rule 521)
- object candidates for `dyn` (rules 5, 24, 250, 251)

**Policy:**
- **Auto traits** (`Send`, `Sync`, `Unpin`, ...) are assumed to hold on the critical path, except that a type parameter
  has one only through a where-clause (rule 7). They never change codegen, and the off-path checker verifies them for
  the user crate.
- **Specialization:** with concrete types, pick the most specialized applicable impl; a more specific header drops a
  more general impl only when its `SPEC` goal holds (see the items after rule 339).

**Mechanics:**
- **Explicit stack, no recursion.** Each goal becomes a work item, and nested obligations are pushed as new work items
  for the next round. This is the same round structure as body checking.
- **Caches.** A canonicalized goal (inference variables renumbered) maps to its result; bodies ask the same questions
  constantly (`Iter<i32>: Iterator`), so most root goals are cache hits. Root goals are also cached by their raw
  arguments (`Solver::raw`: up to 4 arguments plus op, def and env), skipping the opaque env, canonicalization and key
  interning, which are functions of the arguments. Results are deterministic, so racing writers agree.
- **No history.** An answer depends only on the goal and the env: an impl's const parameter takes the const its header
  matched, and a type in a const position becomes the error const (`Tcx::error_const`). `check --sweep` (`exec::run` on
  2..31 threads against 1) checks it. Of two unified variables of one class the younger binds to the older (rule 9).

### Param envs ahead of time (`concorde_check::gpu::env`)

A def's env is a function of the *contributors* on its parent chain (at most 8 defs): traits (`Self: Trait`) and defs
whose predicate rows become clauses. Defs with the same contributor list get the same clause list, so:

1. One table pass over all defs: contributes or not; per def its contributor list (bounded walk, 8 steps), named by its
   innermost contributor when the whole chain is within the 8 steps (always in std).
2. One `Solver::env_clauses` call per distinct list, each worker interning into its own clone of the base interner.
   `gpu::import` copies the new types into the base interner in env order: each worker marks its clauses with a type or
   list it had not met before (`fresh_clauses`), the serial import takes those, and each worker rewrites its clauses by
   memo lookups (`imported_clause`). Ids do not depend on timing or the thread count.
3. `install` puts the table on `World` (`envs`, `env_of`); solvers read it in place (env ids `1..=envs.len()` are the
   world's, a solver's own come after), so `env_of_def` is a lookup and `Solver::new` copies nothing. Defs outside the
   table get their env built lazily.

The driver builds the table beside the check (`build_beside_then`, at utility QoS until the driver's tables are done),
and the check starts before it is ready, building the envs it needs until then, with the same results (`typed_run.rs`).
`CONCORDE_ENV_TABLE=0` turns it off, `=first` builds it first; `check --envs` compares. Measured (2026-12-10): the std
graph's 44,281 fns have 8,087 distinct envs (474,631 clauses), built in 127-137 ms on one thread, 35 ms on 18; bodies
sharing an env share solver cache entries (`exec::run` on the selection: 179 ms on one thread against 245).

## T4: body checking in parallel rounds

Input: all candidate bodies in the wave (the speculative reachable set from `MIDDLE.md`), with paths resolved.

**Per node, in parallel**, emit a type variable and local constraints:
- literals give `{integer}`/`{float}` vars; `if`/`match` arms unify with the node; blocks take their tail
- calls to a resolved fn def instantiate its signature with fresh vars
- `let` with an annotation records a coercion site
- **Deferred items:** field access, method calls, indexing, deref, operators, closures, coercion sites and casts become
  pending items that wait for their inputs.

**Each round:**
1. **Unify.** A union-find with structural decomposition: unifying two composite types emits child equalities.
2. **Fire decidable pending items:**
   - method probe on the structurally resolved receiver: autoderef steps, then inherent impls, then traits in scope by
     name
   - field lookup
   - `Index`/`Deref`/operator trait goals
   - closure signature deduction from pending obligations on the closure's var
   - coercions, once both sides are known: reborrow, deref, unsize, fn-item or closure to fn pointer, never to any,
     `&mut` to `*const`
   - trait goals whose self type is known, and projections that normalize to concrete types
3. Firing emits new equalities and goals. Iterate until a round changes nothing; then the later phases and the fallback
   (below).

**Output per body:** the type of every expression and pattern; the callee of every method call (def plus generic args);
adjustments per expression (autoderef count, autoref, unsize, reborrow, never-to-any); pattern binding modes; closure
kinds and capture modes. That is everything lowering needs. Oracle: `--typeck`.

**Fidelity means behavior, not internals** (user decision, 2026-12-09). The compiled program only has to behave
identically to rustc's build. A mismatch with rustc's internal decisions matters only if it is semantic: a different
callee/impl, a different integer or float type, different closure captures or kinds, different drop order, or a
different panic. Non-semantic differences, such as coercion vs unification yielding the same values, adjustment
representation or reborrow placement, are free choices: take whatever is cheapest for the rounds.

**Order-sensitivity is the risk** (where it is semantic). rustc decides some things at the moment it reaches an
expression, using the expectation it has right then: coercion vs unification at sites whose expected type is still
unknown, least-upper-bound coercion of `if`/`match` arms, and closure signature deduction. We reproduce rustc's decision
from local information, mostly by making an item wait for what rustc would know at that point (below), and measure
fidelity per construct against the oracle across core/alloc/std and `tests/ui`; every semantic mismatch is a bug. The
oracle command and its baseline are in `AGENTS.md`.

### T4 in `concorde-check`: the rounds as built

A wave's bodies are checked in chunks (4,000 nodes / 64 bodies, `CONCORDE_CHECK_CHUNK=nodes,bodies`), each by one worker
with its own solver and copy of the base interner (`exec::run_typed`; `typed_run.rs` imports each chunk's new types in
chunk order). `Chk::run` (`round.rs`):

1. `define_opaque_returns`, then `gen_all`: a variable per node, local equalities, and pending items (`Pending`: kind,
   body, node, operands `a` and `b`, coercion code `c`).
2. `rounds` (at most `MAX_ROUNDS`): drain the equality stack (`Infer::drain`), fire every live item in order
   (`Chk::fire`: `Done`, `Wait`, or new equalities and items), drain, normalize the alias pairs the drain deferred
   (`deferred_unify`), drain; until a round fires nothing and makes no item.
3. Phase 0 runs rounds to that fixpoint, then releases each body's earliest site that waits for an expected type and
   runs them again, until none waits (rule 1046). Phase 1 runs them twice, first with `pat_hold` (patterns of an
   unknown type wait, rule 563); items that still wait for an expectation decide now (a coercion site with an unknown
   target unifies). `fallback`: integer variables to `i32`, float variables to `f64`, diverging variables to `()`, or
   `!` in an edition-2024 body (rule 320). Phase 2 runs rounds again (casts, rule 261; operators on general variables,
   rule 46). `settle_consts` makes undetermined const variables the error const; `collect_errs` turns failures and items
   still alive into the body's type errors (rule 240).

**Waits stand for rustc's order.** rustc checks expressions in order, each against the expectation it has then; an item
here returns `Wait` in phase 0 (some also in the first half of phase 1) while what rustc would know is open. A
coercion's code `c` (`fire_basic.rs`, `fire_coerce`; named in `cx::cm`, the GPU rules use the same values) says which
wait applies:

- `0` plain site;
- `1` waits in phase 0 for its target when the source could coerce: a closure body's tail, a constructor's closure,
  `&[T; N]` or fn item argument, an array or borrowed tuple element with an expectation, an `async` block's value (rules
  16, 50, 79, 517);
- `2` an argument `&?T` whose `?T` is in another input too (rules 17, 600); `3` an argument whose target an earlier
  argument or a method obligation decides, through the first half of phase 1 (rules 34, 568);
- `4` an `if` / `match` arm, a `break` value, an array element without an expectation: `CoerceMany` (rules 49, 259,
  460);
- `5` an input `&?T` whose `?T` is the output, `6` also in another input (rules 602, 782); `7` a block's tail in an
  expected position (rule 781); `8` an argument of a call in an expected position whose input is in the output (rule
  782); `9` an assignment's value (rule 783).

Expectations travel as rustc's do: a coercion site's target, an annotated `let`, a return type, a call's expected inputs
(rule 720, `expect.rs`), and what parentheses, blocks, arms, arrays, tuples and borrows pass on (rules 200, 322, 420,
780, 781).

**Results are body-local** (rules 31-35): queued equalities belong to their body (`Infer::eq_body`), `unify_now` drains
only its body's (`drain_own`), and typed results number variables and closures per body, so `check --per-body` (each
body a chunk of its own) gives the same results.

**Errors** (rules 240-259, 500-519): the user crate's and non-registry libraries' type errors fail the build, the std
graph's are counted; lenient groups are listed, never fatal. `CONCORDE_TYPE_ERRORS=<file>` lists every error of every
crate, `CONCORDE_STRICT_ALL=1` makes lenient errors fatal.

**Switches** (`concorde_check::dbg`, read once per process): `ECHK_DEBUG` prints the checker's traces, its value a
comma-separated list of topics (`obl`, `coerce`, `cap`, `stuck`; any other word the general trace);
`ECHK_BODY=<part of a def path>` limits every switch to matching bodies; the others check the GPU twins (below).

## T4 on the GPU

The CPU path (`exec::run_typed`) is the default and the authority. Everything here is opt-in: the kernel-shaped twin of
the item rules, the hybrid round loop (`gpu::lockstep`) that decides items on the GPU, and pieces of a GPU-resident
round (`gpu::resident`, `gpu::punify`). None beats the CPU check yet. GPU work follows `AGENTS.md`'s GPU safety rules
(twin first, fuel on every loop, first runs at `CONCORDE_GPU_MAX_MS=100`). Numbers are std hello's (54,149 bodies, 1.56M
nodes, 878 chunks), measured 2026-12-10 to 2026-12-13 under load from other agents, medians of interleaved runs.

### The CPU check's machinery, measured

What a GPU check has to beat: about 31-34 ms on 16 threads (about 490 ms of CPU summed; `CONCORDE_CHECK_REPEAT` with
the env table first, load 19-25), 460-500 ms on one thread. Re-attempting waiting items is cheap (576k waits, about 10
ms), so rounds driven by variable bindings would not pay. The cost per body node by span on 16 threads
(`CONCORDE_CHECK_PROF=1`'s last table, `Prof::per_node`: 335 ns per node over 1.56M nodes in 884 chunks, about 10%
profile overhead; the import and finishing of the chunks, about 60 ms summed, come on top):

| span | ns / node | calls / node | ns / call | | span | ns / node | calls / node | ns / call |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| `gen_all` | 46.8 | (per chunk) | 82.7k | | export delta | 10.9 | (per chunk) | 19.2k |
| solver `drive` | 44.4 | 0.046 | 971 | | fire method | 10.0 | 0.064 | 156 |
| typed results | 38.3 | (per chunk) | 67.6k | | solver key + root cache | 9.8 | 0.147 | 66 |
| fire coerce | 24.8 | 0.258 | 96 | | unify drain | 9.5 | 0.012 | 800 |
| round loop (own) | 21.4 | (per round) | 9.5k | | fire oblig | 8.4 | 0.087 | 97 |
| method probe | 15.5 | 0.028 | 560 | | fire pat | 7.6 | 0.097 | 78 |
| `inst_sig` | 13.2 | 0.062 | 213 | | `register_preds` | 6.5 | 0.066 | 99 |
| fire call | 12.8 | 0.055 | 233 | | the rest (27 spans) | 55.1 | | |

Interning is 1.05 types (0.29 new) and 0.55 lists (0.13 new) per node; 0.72 item attempts per node, 10.5 rounds per
chunk. 229,674 root goals (0.147 per node), 69% hit a worker's root cache; the solver's spans are about 23%. No
category dominates: generation, the typed results and the export are about a third, the solver a quarter, the item
rules and the round loop the rest. Sampled by site, the chunks make about 6M allocations per check (most in the solver's candidate
and env work, typed results and the fires); the unifier's and `any_node`'s were the largest share and are gone. The
wall is the work over the threads; summed CPU grows with threads (460-500 ms on 1, about 490 on 16). Chunks of 4,000
nodes / 64 bodies are best (one body per chunk: 253 ms against 45); the QoS class changes nothing. In a build the
first chunks run beside the env table's 16 workers (at the utility class until the tables end): ten of the 16 check
workers start about 5 ms late, and those before the table build their own envs (one per contributor list).

**How to measure.** `CONCORDE_CHECK_REPEAT` checks copies of the prepared bodies N times before the real check and
prints wall, process CPU and a hash of every typed result, verdict and the interner (`docs/SPEED.md`, "How to measure");
`CONCORDE_BODY_HASH` hashes the real build's. `CONCORDE_CHECK_PROF=1` prints `concorde_check::gpu::prof`'s spans (on
`concorde_ty::solve_cpu::span`'s stack; "excl" is own time summed over workers), ending with the table above; a span
costs about 40 ns, so only per-chunk spans are reliable. `=2` also times every `Tcx::mk` / `intern_list`.

**What keeps it cheap:** `Body::kid_list`; `Tcx::fold` with reusable buffers, `Tcx::resolve` skipping the fold for a
variable bound to a closed type, `Tcx::infer` by index; interner copies that share the base's hash maps (frozen layers,
`Tcx::freeze`: a worker's copy is its type and list tables, about 2 MB); the unifier's stack and kid buffers, `any_node`'s
walk and `drive`'s goal stack kept per thread, header coverage memoized per solver, predicate rows read in place; envs
built once per contributor list (`env_of_def`, as the table built ahead), so a worker that starts before the table
builds an env per distinct list, not per def; the ADTs with a `CoerceUnsized` impl found once per chunk; the probe
reusing `fire_method`'s autoderef chain; env clauses of other traits skipped before their types are read; typed
results resolving each variable once (`VarRes`), completing closures only where needed (`Completer`), moving bodies
(`finish_typed`); a dense export memo (`merge`). Without gain: a per-worker memo of method probes, root-cache answers
by value; `inst_sig` is not cacheable (fresh variables; within one body a callee's arguments are fresh at every call),
a goal cache shared by the workers (on one thread the solver drives 63.5k roots, on 16 threads 71.3k: 11% more), the
tables' facts split over threads (under load the threads beside them started later; no change). Not built: env
clauses indexed by trait (about 6 ms of one thread), the export fused into typed results (changes interner ids),
generation fused with the first round (the snapshot order of a round would change), a non-blocking commit of the
finished chunks (`typed_run.rs`: threads waited for its lock about 20 ms summed per check).

### T4 on the GPU: the hybrid round loop (`concorde_check::gpu`)

The GPU takes the parts of each round that are pure table work; results must equal `exec::run`'s, body for body.

- **A round:** drain; one kernel thread per live item runs the item rule against the round's snapshot and writes a
  fixed-size record (`gpu::out`: `DONE`, `WAIT` or `CPU`, plus the CPU rule's side effects: at most 8 equalities, 8
  binding modes, 8 adjustments, the `coerce_to` / `never_to` / pattern-peel facts, a mismatch count); the host applies
  the records in item order and calls `Chk::fire` for `CPU` items, so stack, maps and variable numbering come out in the
  CPU's order; drain, normalize deferred alias pairs, drain.
- **The kernels decide** what reads only the type, variable and AST tables (builtin derefs and scalar operators, integer
  indexing, `?` on `Option` / `Result`, fields of closed or parameter types, coercions that are unifications, reborrows
  and simple unsizings, patterns needing no fresh variables) and the `WAIT`s of method, call, obligation and projection
  items. `CPU` means the rule would intern a type, ask T3, or report. A pattern item's binding modes are read by later
  sub-pattern items in the same round; the host re-decides a pattern item whose mode changed.
- **Twin first:** `gpu::rules`, `gpu::rules_pat`, `gpu::unify` are the kernels as Rust over flat arrays, one function
  per `Chk::fire_*` with the same tests in the same order, every loop bounded (`check --twin`, `tests/gpu_twin.rs`).
  Measured maxima, which size the fuel: 90 loop iterations per item, a variable chain of 13, 1,739 drain steps per
  chunk, occurs stack 11, 5,513 variables per chunk, 1,412 live items per chunk-round.
- **Kernels** (`gpu::metal`, `shaders/check_*.metal`): `chk_fire`, `chk_fire_field`, `chk_fire_pat` (split so each
  compiles cold in under a second) and `chk_drain`, whose status word (fuel 65,536 steps, a full buffer, an out-of-range
  read) returns the drain to the twin. `check --gpu`; `tests/gpu_twin.rs` with `CONCORDE_CHECK_GPU=1`.

One chunk at a time (`gpu::run`) lost: 1.4-1.8 s against 255-267 ms for `exec::run` on one thread, mostly serial drains
on a GPU thread (1.2-1.9 us per unify step against about 16 ns on a CPU core) and a round trip per chunk and round.
`gpu::lockstep` removes both.

### The check stage on the GPU (`gpu::lockstep`, off by default, `CONCORDE_CHECK_GPU=1`)

`run_typed_gpu` is `exec::run_typed` with each chunk's rounds split at the GPU (it falls back to `run_typed` without a
GPU context).

- **Equality with the CPU path.** `driver::Stepper` runs `Chk::run`'s rounds and phases as a state machine (`begin`
  drains and lists live items, `end` applies records in item order with the CPU fires), with the same `Chk::fallback`,
  `Chk::settle_consts` and halves of phase 1 (rule 563), and drains with `Infer::drain` itself (`unify::drain` /
  `chk_drain` lack const variables). `driver::STALE` lists the kinds whose records are ignored, so the CPU rule fires:
  coercions and tuple fields, whose rules changed after the kernels (rules 22-30 and later). The patterns kernel treats
  `deref!` as `box` (rule 260). The host re-decides the later items of a body whose queue a CPU fire drained. Checks:
  `check --lockstep`, `--twin`, `--sweep` (0 bodies differ), `CONCORDE_CHECK_GPU_VERIFY=1` (every record of a build
  against the twin), the same executables from both paths.
- **Workers and slots.** Each worker owns a solver and up to `2 * window` chunks in two groups (window 12,
  `CONCORDE_CHECK_GPU_WINDOW`); a chunk stays on its worker, whose interner holds its types. A group's round: `begin`
  its chunks, submit items, variables, binding modes and new types in the group's slot, serve the other group, `end`.
  The GPU thread puts every ready submission into one command buffer (at most 2^20 items), up to
  `concorde_gpu::MAX_IN_FLIGHT` (2) in flight. Drains stay on the CPU: a GPU drain adds a round trip (2-3 per round) to
  save about 16 ns per unify step. A solver panic poisons the worker's interner, so its chunks in flight are checked
  again on the CPU path; a GPU error moves every later round to the twin (`GpuStats::error`).
- **Measured** (16 threads, the GPU 35-70% busy with other processes): the CPU check 31.4 ms of a 228.5 ms build, the
  lockstep 83.6 ms of 281.8 (33.8 ms of GPU time in 266 buffers). **It loses** because its own CPU work per round (flat
  AST 25, node upload 24, submit 19, apply 44, begin 12 ms summed) costs more than the item decisions it takes over,
  mostly cheap `WAIT`s, and 59% of rounds have a `CPU` item. Winning needs whole rounds on the GPU without a per-round
  host apply ("The GPU-resident check") or moving the solver-bound fires (method, obligation, call).

### Next: T3 on the GPU (measured, not built)

The plan: answer on the GPU, after a lockstep round's item kernels, the root goals the `CPU` items will ask, filling the
workers' root caches before their CPU fires (a kernel-shaped twin, `solve_twin`, answering FALLBACK or exactly the CPU's
answer). The "v1 class" is 88.4% of the selection's root goals that miss the root cache: only TRAIT/EVAL/CANDEVAL/PROJ
nodes with impl, env or builtin candidates, no cycle, at most 32 steps / 32 goals / queue 16; over the std build 99.30%
of solved roots, the most work of one 655 units, almost all env clause scans (the starting fuel budgets). **Not built:**
all solved roots' `drive` time is about 147 ms of 889 ms of worker time and the `Deref::Target` roots' about 8 ms, so v1
could save about 1 ms of wall. The work log that measured it (`CONCORDE_T3_PROBE`, `gpu::t3probe`, over
`concorde_ty::solve_cpu::probe`) was removed in 5c62d7b7, the solver's hooks for it later; 3492d4bf has it.

**The lead's conditions** for any GPU solver: (1) v1 scope (`Deref::Target` projections and their TRAIT/EVAL subgoals,
impl/env/builtin candidates) until it is merged, measured and pays; (2) one total fuel counter per thread taken by every
inner iteration, FALLBACK at zero, twice the measured maximum, per-loop caps too; (3) per-thread and per-buffer worst
cases stated, buffers under 50 ms (start at 4k goals); (4) no shared mutable cache inside a dispatch; (5) a goal equal
to one on the thread's stack is a FALLBACK; (6) every loop of the concorde-ty interner kernels audited first
(`node_alive` in `common.metal` has a fuel-less `while (true)`); (7) a fuel-exhaustion test on tiny inputs; (8) on by
default only if the check gets faster end to end with identical outputs.

### Status of the approved GPU steps

Measured 2026-12-10 with the GPU 83-99% busy with other work (medians +-30% between sets).

1. **Two command buffers in flight (built, on).** `concorde_gpu::CommandBatch::commit_notify` commits a batch and calls
   a closure from its completion handler; the guard watches it from the commit, `wait` applies `CONCORDE_GPU_MAX_MS` to
   each batch, and at most `MAX_IN_FLIGHT` (2) may be pending (`tests/guard_inflight.rs`). Depth 2 was lowest or level
   against depth 1, not resolved.
2. **Typed results on the GPU (`gpu::resolve`, `chk_resolve`; built, off).** One thread per node follows the variable
   chain (at most 64 links) and returns a closed type or an unbound variable, else `UNSET` for the CPU; finished chunks
   are resolved in their group's next buffer (`typed_with(.., Some(pre))`; `CONCORDE_CHECK_GPU_RESOLVE=1` parks while
   chunks keep coming, `=2` always; twin `resolve_node`, `ECHK_RESOLVE=1 ECHK_RESOLVE_TWIN=1`). It decides 90% of node
   types, equal to the CPU path, but the check got slower (245 -> 329 ms): its GPU time lands in the buffers the round
   trips wait for, against about 20 ms of worker CPU saved.
3. **`gen_all` as a kernel (not built):** every type the GPU makes would also have to enter the worker's CPU hash maps
   (`tmap`, `lmap`), which is most of what `mk` costs, and variable numbering must match the CPU's.

### The GPU-resident check

Rounds that stay on the GPU, the host solving only what the GPU cannot (`gpu::resident`, `shaders/check_resident.metal`,
`gpu::punify`, `shaders/check_punify.metal`). Two drain pieces are built and measured; nothing on the build path calls
them. With their switches off `Infer::drain` is the sequential `drain_seq`.

#### What a resident round must reproduce

`ECHK_CENSUS=1` (`gpu::census`):

- Rounds per chunk p50 9, p90 15, p99 22, max 29 (phase 0 max 26, phase 1 max 8, phase 2 max 4). A body's last item
  finishes in phase-0 round 0 for 20% of bodies, 1 for 30%, 2 for 26%, 3 for 16%, then a tail to 24.
- 1,385,489 item attempts: 44% `WAIT`, 30% `DONE`, 26% `CPU` (oblig 143k, call 68k, proj 50k, method 45k, pathrel 21k,
  pat 15k, coerce 5.6k, field 5.3k, binop 2.3k, index 1.3k); 41.4% of chunk-rounds have no `CPU` item.
- 33,209 drains, 1.44M steps; per body and drain 79% take at most 7 steps, 99.6% at most 127, the longest 4,467. 305k
  fresh variables (at most 5,474 variables per chunk), 229k new interner entries.
- Bodies whose items never need the CPU: 22.5% (7.3% of nodes); with kinds ported greedily, cumulative: call 45.1%
  (25.1% of nodes), method 51.5 (30.6), oblig 61.0 (38.8), pathrel 69.8 (49.5), proj 84.0 (64.2), pat 87.1 (71.0),
  coerce 90.4 (82.3), field 95.2 (88.9). Whole chunks: 10.7% (2.3% of nodes), 65.4% (53.6%) after those kinds.

#### Bodies are independent in their variables, not in their results: made body-local (rules 31-35)

0 of 1,138,572 bindings hold another body's variable, and results are body-local (rules 31-35), so the unit of exact
equality is the body: a body can leave the GPU alone when an item of it cannot be decided there (22.5% of bodies against
10.7% of chunks). Two other ways measured, `unify_now` draining only its own pair and an eager drain after every fire,
lost fidelity against the oracle.

#### The GPU-resident round: design

All of a wave's chunks resident, each running its own rounds (at most 29). A round: drain, one lane per body; every live
item decided by the existing rules; records applied in item order by prefix scans over their counts per chunk, giving
the CPU's orders and numbering (an item that would `unify_now` splits the round); deferred alias pairs normalized;
drain. GPU type ids need not match a worker's (the merged interner depends only on the typed results); new types are
hash-consed in a per-chunk delta over the uploaded base interner. Goals outside the v1 solver's class park their item
for the host between buffers. A `GpuFuel` per thread (`concorde_gpu::safety`); running out sends the body to the CPU.
Order of work, each step twin = `exec::run` and GPU = twin: per-body drain (built), apply and item kernels, interner,
`gen_all`, calls, method probe, GPU solver, the other kinds, typed results; nothing gets faster before the probe and the
solver.

#### First piece: the drain, one lane per body (`gpu::resident::drain_lane`, kernel `chk_drain_lanes`)

A chunk's equality stack splits into one stack per body and each lane drains on its own thread, leaving the table
exactly as `Infer::drain` does (the twin is `Infer::step` in kernel shape, const variables included).
`ECHK_DRAIN_TWIN=1` compares every drain, `ECHK_DRAIN_GPU=N` runs the first N per worker (0 all) on the GPU against the
twin, `tests/resident_drain.rs`: 0 differ. Fuel: `LANE_FUEL` 16,384 steps, 1,024 free, a pool of 2^20 per buffer, 24.6
ms per buffer at worst (`resident_metal::worst_case_ms`). **It loses:** even `ECHK_DRAIN_GPU_FAST=1`
(`resident_metal::Limits::FAST`: up to 65,536 lanes in one dispatch, longest first) drains the whole build's k-th round
(`ECHK_DRAIN_GPU_ROUND=k`) in 3-6 ms, and a chunk's check is some 90 dependent drains, against about 31 ms of wall for
the whole CPU check: this branchy code costs 0.5-3 us a step on the GPU against 16 ns on a CPU core.

#### Second piece: the drain as parallel unification (`gpu::punify`, `gpu::punify_metal`)

Variable tables may be only equivalent to `Infer::drain`'s; typed results, verdicts and binaries stay identical. One
thread per queued pair of a whole round unifies it on its own stack: a variable binds by compare-and-swap of its root
from `UNSET`, two unbound roots link the larger key to the smaller (class, then id), chain walks point links at the
root; leftovers go to the next of four passes per buffer, then a cycle check (27.2 ms at worst). A mismatch, a loose
equality reached through a variable (parameters of one index with different ids, error types, loose consts) or an alias
pair reached through a variable marks the pair's body for the sequential drain. `ECHK_PAR_DRAIN=1` drains this way,
`ECHK_PAR_CHECK=1` compares every variable's resolved type with the sequential drain's, `ECHK_PUNIFY_GPU=all|k` runs it
on the GPU: 0 differ; std hello redoes 2.4% of drains. Cost: the first drain (626,869 pairs) 1.93 ms, later rounds
0.05-0.1 ms.

#### The exact drain round on the GPU

Marks are per body, and the same command buffer redoes the marked bodies: their binds are undone (each bind logged with
its body; chains compress only over links older than the round), then their pairs run as `chk_drain_lanes` lanes,
exactly as the CPU (38.1 ms per buffer at worst). Exact on the selection, core and std hello. Cost (median, the GPU
45-63% busy): the first drain 0.60 ms, later rounds 0.25-0.55 ms, 0.17-0.3 of it the redo of the longest marked body
(37-187 pairs at about 1 us a sequential step). At about 3 drains a round over up to 29 rounds that is 20-50 ms of a
chunk's critical path, against about 35 ms for the whole CPU check. The drain stops being the obstacle only if
mismatching bodies stop needing a sequential redo: fewer mismatches in the CPU rules (74% of redone drains are real
mismatches) or a redo of only the variables a mismatch touches.

## Typing rules

Each rule is a decision of the CPU checker (`concorde-check`, paths relative to its `src/`) or, marked "Solver", of the
CPU trait solver (`concorde_ty::solve_cpu`); a few belong to the front, expander, resolver or lowering where typing
depends on them. A rule says what is decided, where, the rustc behavior it matches, and an example. Numbers are stable
identifiers cited from code; they were handed out in blocks, so there are gaps, and 36-38 each name two rules. A rule a
later one replaced says so. "M4 `f..`", "M7 `d..`" and the like are the regression programs under
`crates/concorde-driver/tests/`.

The lockstep kernels (`gpu::rules`, `gpu::rules_pat`, `check_*.metal`) implement the item rules as of the M2 port
(346030f); a rule changed a kernel only where it names one, and `driver::STALE` keeps the kernels from deciding
coercions and tuple fields. Solver rules need no kernel but change the answers the item rules see.

### Rules by topic

- **Coercion sites, waits and order:** 3, 16, 17, 19, 30, 32-34, 50, 51, 62, 94, 322, 420, 460, 503, 507, 517, 542, 562,
  563, 568, 569, 571, 600-603, 704, 720, 751, 780-783, 1040, 1042, 1045-1050.
- **Unsizing and pointer coercions:** 6, 20, 22, 23, 36, 39, 63, 83, 85, 100, 102, 163, 247, 257, 332, 335, 510, 624,
  641, 748, 1041.
- **Arms, `CoerceMany`, least upper bounds, expected types:** 33, 49, 86, 88, 200, 243, 259, 327, 334, 515, 571,
  780, 781, 1040, 1042, 1043, 1045.
- **Calls:** 2, 60, 141, 220, 516, 519, 602, 720, 782. **Method probing:** 1, 43, 51, 59, 71, 87, 184, 329, 330, 333,
  338, 465, 566, 567, 640.
- **Paths:** 11-13, 21, 25, 26, 36, 38, 54, 56, 68, 265, 326, 565, 661, 749. **Struct literals:** 10, 29, 54, 325, 326.
- **Patterns:** 12, 26, 61, 66, 89, 244, 248, 260, 262, 325, 509, 560, 562, 660, 661, 722.
- **Casts:** 39, 89, 249, 261, 332, 339, 511, 540, 572, 667.
- **Operators, indexing, deref, `?`, `try`, fields:** 27, 40, 46, 88, 90, 91, 255, 321, 461, 504, 573, 701. **Types
  written in bodies:** 37, 38, 41, 55, 85, 505, 622, 641.
- **Projections and normalization:** 13-15, 38, 72, 91, 92, 463, 574, 750.
- **Obligations:** 52, 57, 65, 67, 82, 256, 461. **Divergence:** 33, 146, 242, 243, 508, 660.
- **Closures and captures:** 10, 16, 28, 58, 86, 120, 121, 143, 160, 400, 784, 1043, 1046.
- **Coroutines and async:** 76-83, 140-146, 189.
- **Solver:** 5-7, 9, 18, 24, 42, 44, 45, 48, 53, 57, 64, 69, 73, 74, 84, 93, 164, 250, 251, 263, 266, 336, 463, 466,
  521, 621, 664, 666, 700, 702, 740, 745, 750.
- **Const generics and anonymous consts:** 8, 21, 37, 41, 161, 162, 165, 512, 516, 561, 620-627, 662, 703, 721, 744.
- **Headers and prep passes:** 8, 47, 70, 75, 144, 324, 445, 462, 564, 570, 623, 627, 641, 703, 705, 723, 744, 749, 757.
- **Editions:** 58, 59, 320, 440, 506, 509.
- **Type errors and strictness:** 240-259, 500-519, 660, 663, 665.
- **Results, body-local:** 31-35, 464.
- **Higher-ranked types, objects, vtables:** 24, 64, 85, 104, 263, 440-444, 541.
- **Fn delegation:** 180-188. **Features:** 101 (`become`), 120-121 (ergonomic clones), 220 (splat), 221 (C-variadic),
  260 (deref patterns), 328 (`do yeet`), 520-521 (field representing types), 641 (pin ergonomics), 642 (type
  ascription). **Literals:** 4, 63, 103, 561.
- **`type_name`:** 264, 443, 444, and the notes after rule 339.
- **Front, expander and resolver:** 246, 323, 331, 337, 506, 513, 742, 743, 746, 747, 752-756. **Lowering:** 104, 722,
  741, 784.

### Core checker and solver rules (1-75)

1. **The implemented trait is in scope inside a trait impl** (`round.rs`, `Chk::new`; rustc's `current_trait_ref`):
   `kind.fmt(f)` in `impl fmt::Display for io::Error` is `Display::fmt` with only `fmt` imported.
2. **An overloaded call peels boxes like references** (`fire_call.rs`, `overloaded_call`): a callee `Box<F>` is tried as
   `F` (rustc's `<Box<F> as Fn*>` forwards to `F: Fn*<Args>`, which a selection does not evaluate).
3. **A coercion `&?X -> &T` waits in phase 0 whenever the target pointee is known** (`fire_coerce`; kernel
   `rules::fire_coerce`): a match binding coerced before its scrutinee is known must not become the target.
4. **`c".."` literals are `&'static CStr`** (`genr_ctl.rs`, `gen_lit`).
5. Solver: **an object candidate binds the goal's variables** (`step_trait.rs`, `lone`): `dyn Fn(&CStr) -> R: Fn<(?A,)>`
   gives `?A = &CStr`, so a call through `&dyn Fn` coerces its arguments to the object's inputs.
6. Solver: **`Unsize` to `dyn` also requires the object's projection bounds** (`builtin.rs`): a closure unsized to
   `&dyn Fn(A) -> R` gets its return type through `<C as FnOnce<A>>::Output == R`.
7. Solver: **an auto trait holds for a type parameter only through a where-clause** (`step_trait.rs`), so specialization
   on `T: FreezeMarker` (blanket over `T: Freeze`) orders `UnstableSmallSortTypeImpl`'s impls.
8. **Field array lengths that are const expressions** (`prep/synth.rs`, `anon_array_lens`): fields of non-generic ADTs
   (`TypeId`, `pthread_mutex_t`) carry `[UNEVAL, field, 0, 3 | ARRAY_LEN << 2]` like signature lengths.
9. Solver: **of two unified variables of one class, the younger binds to the older** (`unify.rs`, `run_fuel`): an impl
   parameter only a where-clause determines binds to the goal's variable and the answer reports it (`B` of
   `impl<B, I, F: FnMut(I::Item) -> B> Iterator for Map<I, F>` in `.map(|p| p.parse().unwrap()).collect()`).
10. **A struct literal's `..base` is its last child whenever `F_HAS_BASE` is set, a path too** (`gen_misc.rs`,
   `gen_struct`; `capture_expr.rs`, `struct_expr`; kernel `rules::gen`): `S { left: root, ..split }`.
11. **A value path with two type-relative segments** (`Self::Int::ZERO`; `fire_path.rs`, `pathrel`): the first is an
   associated type of the prefix (`qpath.rs`, `assoc_ty_on`), the second is looked up on it like a one-segment path.
12. **A type-relative path in a pattern** (`Self::EXPONENT_MASK`; `fire_pat.rs`): typed by `pathrel` and recorded in
   `callee` (the lowering reads the def there), its type unified with the matched type.
13. **An associated type path whose arguments are known is normalized when it is lowered** (`qpath.rs`, `assoc_alias`;
   on a type parameter it stays rigid): left a variable, trait selection would bind it first, through the specializing
   `SpecFromIter<T, IntoIter<T>>` impl for every `collect()` into a `Vec`.
14. **A projection's answer is normalized in turn** (`fire_proj`): projections in the term become variables with pending
   projections (`<Zip<A, B> as Iterator>::Item` is `(A::Item, B::Item)`); a rigid answer is kept (rule 92).
15. **A variable is never bound to a projection that has inference variables** (`fire.rs`, `solve_trait`; `sig.rs`,
   `norm_open_aliases`): such projections in a solver's bindings become variables with pending projections, else a probe
   takes them for rigid aliases (`src.clone()` would pick `<<?A as Iterator>::Item as Clone>::clone` by autoref).
16. **A closure with an unannotated parameter given to a constructor waits for the field type** (`fire_call.rs`,
   `c = 1`; rustc's expectation through the constructor's output): `Some(|ptr| ..)` against
   `Option<unsafe fn(*mut u8)>`. A generic fn's closure argument unifies at once, so `F: Fn*` bounds deduce it.
17. **Reference coercions to `&?T`: the first decides `?T` at once; one whose source derefs may wait** (`fire_basic.rs`,
   `fire_coerce`; `fire_call.rs`, `shared_pointee`): a target pointee still a variable unifies with `unify_now`, so
   later sites see `?T`, as rustc checks arguments in order; when `?T` is in another input too (`c = 2`) and the source
   pointee derefs, it waits in phase 0 (`mem::swap(this, &mut guard)`: the table decides `?T`).
18. Solver: **a where-clause does not match a goal through a projection against a type parameter, or two projections of
   different items on type parameters** (`unify.rs`, `clause_matches`, for `assemble` and `step_proj`): the elaborated
   `<<I as IntoIterator>::IntoIter as Iterator>::Item == <I as IntoIterator>::Item` must not answer
   `<Self as Iterator>::Item`. Against other types it still matches (clauses are not normalized; rule 74).
19. **`Box<?T>` to `Box<dyn ..>` waits for `?T` in phase 0** (`fire_basic.rs`, `fire_coerce`), so the object gives the
   closure behind `?T` its signature (`Box::new(move |x| n + x)` as `Box<dyn FnOnce(i32) -> i32>`).
20. **`Box<[T; N]>` to `Box<[T]>` is an unsizing, and `Box<?T>` to `Box<[U]>` / `Box<str>` waits for `?T`**
   (`fire_basic.rs`, `is_array_unsize_adt`, `waits_for_unsize_source`): `let c: Box<[D]> = Box::new([a, b])`.
21. **A type-relative path's trait candidates get const variables for const parameters** (`fire_path.rs`, `pathrel_on`):
   `Self::spec_eq(a, b)` in `impl<T, U, const N: usize> SpecArrayEq<U, N> for T`.
22. **Unsizing coercions of user structs** (`fire_coerce`, `unsize.rs`): `&S<A16>` to `&S<dyn Tr>`, `Box<S<[T; N]>>` to
   `Box<S<[T]>>`, nested: the same struct whose last field's type unsizes; other arguments unify; adjustments deref,
   borrow, unsize. It waits in phase 0 while the source's tail is a variable.
23. **A source with inference variables unsized to `dyn Trait` gets `source: Trait` as an obligation** (`unsize.rs`,
   `unsize_hint`; rustc's `Unsize` selection): `&Bar([1, 2])` as `&Bar<dyn Foo>` with only `impl Foo for [u8; 2]`.
24. Solver: **`dyn Send` (auto traits only) has no object candidates, and `T: Unsize<dyn Send>` no principal
   obligation** (`assemble.rs`, `object_traits`; `builtin.rs`).
25. **A unit variant through a type-relative path is recorded in `callee`** (`fire_path.rs`, `pathrel_on`).
26. **Patterns through `Self` and aliases** (`fire_pat.rs`): `Self::B(n)`, `Alias::S { .. }` resolve the variant with
   `pathrel`, record it in `callee` and unify the matched type with the prefix's ADT; `Self { x, .. }` and `Self(a, _)`
   in a struct's impl (`SELF_TY_ALIAS` / `SELF_CTOR`) are the impl's struct with fresh arguments.
27. **A field access skips fields not visible at the site, and `.0` names only fields of tuple structs** (`fire_ops.rs`,
   `fire_field`; `Facts::field_vis`; kernel `chk_fire_field`): autoderef goes on past them, as rustc's.
28. **Captures: an array receiver's deref pseudo-step and unsize keep the place** (`capture_use.rs`, `cat`,
   `walk_adjust`): `fds.as_mut_ptr()` in a closure borrows `fds` mutably.
29. **A struct literal's shorthand field may name an item** (`gen_misc.rs`, `gen_struct`):
   `Ops { decode_error_kind, .. }` with a fn item, const or static is typed like the path and coerced.
30. **With an expected tuple type, every element is a coercion site** (`genr.rs`, `E_TUPLE`), literals excepted:
   `(argc as isize, argv.cast())` against `(isize, *const *const c_char)`. An element that may coerce waits in phase 0.
31. **Every queued equality belongs to the body that queued it; `unify_now` drains only its own body's** (`infer.rs`:
   `Infer::push`, `eq_body`, `unify_in`, `drain_own`; `cur_body` set by `Chk::fire` and generation): rustc checks every
   body on its own. `drain_own` scans the stack only down to the body's lowest pair. `check --per-body`.
32. **A coercion with a known source and an unknown target drains its body's queue first** (`fire_basic.rs`,
   `fire_coerce`): rustc has unified everything checked before the site (`Ok(&[])` against `io::Result<&[u8]>` unsizes).
   Only there: draining before every coercion loses cast targets.
33. **A block without a tail whose type is unknown waits for its own item before coercing to a known plain target**
   (`fire_coerce`): it is `!` or `()`, and `!` coerces to anything (`if c { return x; }`).
34. **An argument whose input is a variable an earlier input also holds waits for it in phase 0 when its source may
   coerce** (`fire_call.rs`, `decided_earlier`, `c = 3`): `mem::replace(&mut t.inner, Box::new([0]))` unsizes the box.
35. **Typed results do not depend on the chunk** (`merge.rs`): variables left are numbered as the body's own, closures a
   result does not list follow its listed ones, the import goes body by body; hashes and executable are the same for any
   `CONCORDE_CHECK_CHUNK` and on the lockstep path.
36. Two rules carry this number.
   (a) **A raw pointer unsizing waits for its source** (`fire_basic.rs`, `fire_coerce`): `*mut T` to `*mut dyn Trait`
   and `*const [T; N]` to `*const [T]` unsize, and an unknown source waits in phase 0 (`Box::into_raw(Box::new(s))`
   against `*mut (dyn Any + Send)`). Restated in rule 39.
   (b) **Type-relative items** (`fire_path.rs`, `pathrel_on`): a trait the type is proven to implement wins over one it
   may implement (`F::Int::ONE`); an alias prefix keeps its written arguments and stays rigid when it does not
   normalize; on a type parameter the trait's arguments are its where-clause's (`env_trait_args`); `Self` in an ADT
   definition is the type over its own parameters; `MinInt::ZERO` (`gen_misc.rs`) infers `Self`, `Self::CONST` inside
   the trait keeps its own parameters.
37. Two rules carry this number.
   (a) **Lifetime bounds in body types are skipped** (`genr.rs`): `dyn FnOnce() + Send + '_` in a turbofish. Restated in
   rule 40.
   (b) **A selection binds const variables** (`fire.rs`, `bind_consts`): the solver matches const variables without
   binding them, so an `Ok` selection unifies the goal's arguments with the selected trait ref (`R: Sw<?N>` with
   `impl Sw<3> for R`). Extended by rules 621, 625.
38. Two rules carry this number.
   (a) **A type alias of a concrete projection is normalized** (`lower_ty.rs`):
   `type MachNlist = <Mach as MachHeader>::Nlist`; one on a type parameter stays rigid.
   (b) **Qualified paths take defaults** (`qpath.rs`, `complete_args`): `<Path as PartialEq>::eq` is `PartialEq<Path>`.
39. **Casts that are coercions** (`fire_basic.rs`, `fire_cast`): `&mut x as *mut _` gives `_` the pointee. **Reference
   to raw slice pointer** (`fire_coerce`): `&mut []` to `*mut [T]` unsizes; raw pointers unsize to `dyn` and slices,
   waiting for their source. **An assignment's value waits for its place's type** (`genr.rs`, `E_ASSIGN`; `c = 9`).
40. **Try blocks** (`genr_ctl.rs`): a `?` inside returns its residual into the block (`try_target_of`); a block without
   a tail has the value `()`. Lifetime bounds in body types are not expressions (`genr.rs`).
41. **Body array lengths** (`lower_ty.rs`): `[i16; { 4 * 3 }]` in a body type is an anonymous const of the body; in item
   types and impl headers (`prep/anon.rs`) literal arithmetic is its value (`concorde_ty::const_expr`).
42. Solver: **param envs elaborate the associated-type bindings of supertraits** (`trait Int: BitAnd<Output = Self>`)
   and of item bounds rooted at a type parameter, to 4 nested projections (`env.rs`, `MAX_BOUND_DEPTH`); two projections
   rooted at type parameters are equal only for one item and equal arguments (`clause_matches`).
43. **Unstable methods lose to stable ones** (`probe.rs`, `unstable_here`; `Facts::unstable`, `crate_features`): a
   method of another crate whose `#[unstable]` feature the calling crate does not enable is taken only when no stable
   candidate fits (core's `u32::widen` against libm's `HInt::widen`). Trait methods: rule 338.
44. Solver: **alias-bound candidates** (`assemble.rs`, `alias_bound_holds`, `alias_bound_proj`): a goal on
   `<X as Tr>::A` holds by `A`'s declared bounds when no where-clause applies
   (`<T as DiscriminantKind>::Discriminant: Hash`); a projection selected so takes the bound's binding
   (`type D: DInt<H = Self>`), else is rigid.
45. Solver: **an enum's `DiscriminantKind::Discriminant` is its `repr` integer** (`builtin.rs`, `builtin_proj`;
   `World::discr_ty`): `isize` only without a `repr(int)` (rustc's `ReprOptions::discr_type`), so `#[derive(Hash)]` on a
   `repr(u8)` enum hashes one byte. M4 `f10_discriminant_hash`.
46. **An operator whose left operand is a general variable waits for the last phase** (`fire_ops.rs`, `fire_binop`):
   unifying it with the right operand fits an integer variable but not another operator's pending output
   (`(F::EXP_MASK ^ (F::SIGN_MASK >> 1)) >> 1` with `Shr<i32>` and `Shr<u32>` bounds). M5 `q02_op_outputs`.
47. **Associated-type bounds** (`prep/synth.rs`, `assoc_bound_sites`, `assoc_bounds`): the predicate kernel skips
   `Name: Bounds` bindings (`preds.metal`, `A_F_ASSOC_BOUND`), so a CPU pass appends their rows:
   `P: Pattern<Searcher<'a>: Clone>` adds `<P as Pattern>::Searcher: Clone`, nested to 4 levels; a GAT with type
   arguments is skipped; a `Self` default takes the projection (`bound_args`). M4 `f11_assoc_bounds`.
48. Solver: **an impl's nested obligations are normalized** (`step_cand.rs`, `norm_in_obl`): through a `NORM` child
   first, as rustc normalizes instantiated predicates (no impl matches the alias in
   `<char as Pattern>::Searcher: DoubleEndedSearcher`).
49. **An `if` / `match` whose arms are different fn items is a fn pointer** (`fire_basic.rs`, `arm_lub`; `c = 4` arms):
   the arms wait until all are known; fn items of different defs or arguments meet at the fn pointer of the first one's
   signature and each reifies (rustc's least upper bound). Rules 86, 259. M4 `f12_lub_try_fnptr`.
50. **A constructor argument that is a reference to an array waits for the field type** (`fire_call.rs`, `c = 1`):
   `before == Some(b"")` with `before: Option<&[u8]>` unsizes the literal.
51. **A method's obligations are registered before its arguments coerce, and a reference coercion drains its body's
   queue before deciding the target pointee** (`fire_method.rs`; `fire_basic.rs`): rustc selects pending obligations
   before each argument, so in `set.contains(&x)` with `x: &T`, `T: Borrow<?Q>` makes `?Q = T` first.
52. **A selected obligation whose arguments hold an integer or float variable is also evaluated** (`fire_oblig.rs`): the
   impl's nested obligations may decide the literal (`Result<i64, E>: Product<Result<{integer}, E>>`).
53. Solver: **`FnPtr` is a builtin trait of fn pointers** (`builtin.rs`, lang item `fn_ptr_trait`), its `addr` a shim
   (`resolve.rs`, `fn_ptr_addr`): `==`, `Ord`, `Hash`, `Debug` of fn pointers.
54. **A struct literal through a type alias** (`gen_misc.rs`, `gen_struct`) takes the alias's arguments.
55. **An `extern` type in a body's type** (`lower_ty.rs`) is the foreign type (`*const VTable`).
56. **A qualified path with an associated type, then an item** (`qpath.rs`, `gen_qself_assoc_item`):
   `<B as ToOwned>::Owned::default()` is a type-relative path on the normalized projection.
57. Solver: **an obligation on a projection that cannot normalize yet is undecided** (`step_cand.rs`, `open_alias`):
   `<?B as ToOwned>::Owned: Default` is ambiguous, as in rustc, not false.
58. **Captures follow the edition** (`capture.rs`, `finish_closure`; `Facts::crate_edition`): before 2021 a closure
   captures whole variables (rustc's `enable_precise_capture`), places truncated after the `move` / by-value / `Drop`
   adjustments; the edition is the body's crate's. M7 `d04`.
59. **`into_iter()` on an array or a boxed slice follows the edition** (`probe.rs`; rustc's
   `rustc_skip_during_method_dispatch`): no by-value candidate for an array before 2021, a boxed slice before 2024. M7
   `d18`.
60. **A call through references or a box to a fn pointer, fn item or closure takes its inputs from the type**
   (`fire_call.rs`, `callable_inputs`): `(&f)(&s)` with `f: fn(&str)` coerces `&String` to `&str`.
61. **A by-value `rest @ ..` of an array is an array** (`fire_pat.rs`): `let [first, rest @ ..] = [D; 4]`.
62. **Array elements after the first are checked against the element type** (`expect.rs`, `in_expected_position`;
   rustc's `check_expr_array`): in `[("a", f as fn()), ("b", g)]`, `g` reifies. M4 `f15_fnref_rest_tuples`.
63. **A literal unsizes to `dyn`** (`fire_coerce`; `fire_ops.rs`, `is_lit_var`): a literal's variable is never an object
   type, so `&22` against `&dyn Tr` unsizes with the object's trait as obligation (`unsize_hint`).
64. Solver: **vtable slots by trait ref** (`resolve.rs`, `vtable_slot`, `super_refs`): a supertrait named with other
   arguments is another segment (`trait A: PartialEq<Foo> + PartialEq<Bar>`); `dynobj.rs`, `vtable` uses the same refs.
65. **Nested obligations** (`fire.rs`, `nested_obligations`; `fire_oblig.rs`, `register_nested`): a registered
   obligation's selected impl contributes its where-clauses that still hold variables, as rustc's fulfillment:
   `Vec<?T>: PartialEq<&[usize]>` leaves `?T: PartialEq<usize>`, which types a literal. Projections: rule 461.
66. **Box patterns** (`gen_pat.rs`, `fire_pat.rs`): `box p` peels references, waits for the matched `Box<T>` and relates
   `p` to `T` in the same binding mode; the lowerer binds in the box's contents (`box_deref`).
67. **An obligation whose selection leaves impl parameters unbound stays pending** (`fire_oblig.rs`; `fire.rs`,
   `solve_trait_ans`): `&?X: PartialEq<[{integer}; 2]>` selects `impl PartialEq<[U; N]> for &[T]` with `T` open; rustc
   keeps it and its nested `T: PartialEq<U>` types the literals later. M4 `f16_pending_obligations`.
68. **`Trait::<A>::method` takes the trait's arguments from the path** (`gen_misc.rs`, `gen_path`).
69. Solver: **rustc's preferences among matching where-clauses** (`assemble.rs`): one matching only through an
   unnormalized projection loses to an exact one, and a where-clause beats an associated type's item bound
   (`<I::Item as Try>::Residual: Residual<?U>` in `try_collect`).
70. **An `impl Trait` parameter is `Sized`** (`prep/synth.rs`, `synth_params`): `MetaSized` with `?Sized`, none with an
   explicit bound (`sizedness_of_bounds` in `preds.metal`).
71. **A method probe gives a trait's const parameters const variables** (`probe.rs`, `trait_applicable`):
   `iter.spec_next_chunk()` with `SpecNextChunk<T, const N: usize>`.
72. **A projection whose selected impl leaves parameters unbound is undecided, not a mismatch** (`fire.rs`,
   `solve_proj`): `<&mut Drain<?T, ?F> as FnOnce<(usize,)>>::Output` waits like rule 67 (`[T; N]::map`).
73. Solver: **a rigid projection does not equal a type of another head** (`step_cand.rs`, `rigid_against_other`): an
   alias pair from an impl header match whose projection stays rigid fails against an ADT, reference or parameter.
74. Solver: **a projection on a concrete type may match a type parameter in a where-clause** (`clause_matches`; narrows
   rule 18 to projections rooted at type parameters):
   `<F as FnOnce<(B, <IntoIter<T, A> as Iterator>::Item)>>::Output == R` answers `<F as FnOnce<(B, T)>>::Output`.
75. **Type alias `impl Trait`** (`prep/tait.rs`): an alias with `impl Trait` leaves, defined by a fn of its module with
   `#[define_opaque(Alias)]`, gets one opaque def per leaf, parented to that fn (`opaque_body` opens it there),
   replacing the header lowering's `ERROR(impl-trait)` leaves in the alias and the headers naming it. Only for aliases
   and fns without type or const parameters (std's `LazyResolve`, `SplitPaths`). Its path is the alias's
   (`LazyResolve::{opaque#0}`); lowering reveals it in field types (`LOWER.md`). M4 `f24_tait_array_map`.

### Coroutines and async (76-83)

76. **Coroutine types** (`concorde_ty::consts::coro`, `Tcx::coro_of`): `CLOSURE(def, [parent args.., (UINT0 + flavor,
   yield), fn(resume) -> return, upvars])`; flavor 0 `#[coroutine]` (`Coroutine<R>`), 1 `async` (`Future`, resume
   `ResumeTy`), 2 `gen` (`Iterator`), 3 `async gen` (rule 145). Everything that handles closures handles them; `coro_of`
   says where they differ; completion (`typed.rs`) keeps the marker.
77. Solver (`builtin.rs`): **the builtin impl of the flavor's trait** (`Coroutine<R>` with `R == resume` nested,
   `Future`, `Iterator`, `AsyncIterator`), `Sized` and marker traits, **no `Fn*`, `Copy` or `Clone`**; projections
   `Yield`, `Return`, `Output`, `Item`, `Discriminant` (`u32`). `resume` / `poll` / `next` resolve to
   `Instance::Shim { builtin: "coroutine" }`. Lang items `coroutine`, `coroutine_yield`, `coroutine_return`,
   `future_output`, `async_iterator` (`World::lang_def` is a `LangDefs`).
78. **A closure with a `yield` of its own is a coroutine** (`coroutine.rs`, `has_own_yield`): its one parameter is the
   resume type; `yield v` coerces `v` to the yield type and has the resume type (`gen_yield`); `return` goes to the
   return type (`closure_ret_of` stops at closures and `async` / `gen` blocks).
79. **`async` and `gen` blocks are closure-like** (`gen_coro_block`): the value coerces to the return type (a tail with
   `c = 1`; else `()` / `!` at the last statement); captures as for closures. Lockstep: `BLOCK` items go to the CPU.
80. **`e.await`** (`gen_await`): `<<E as IntoFuture>::IntoFuture as Future>::Output`, only inside an `async` block.
81. **`async fn` / `gen fn`** (`prep/synth.rs`, `synth_async`; `prep/flatten.rs`): the output becomes
   `impl Future<Output = T>` (`impl Iterator<Item = T>`); the body is an `async move` block capturing every parameter by
   value, in order (`capture.rs`, `param_moves`; a pattern parameter whole, `coroutine::async_param_whole`), as rustc's
   `let p = p;`. **`async` closures** (`prep::flatten::mark_async_closures`) return a non-`move` `async` block.
82. **A `Coroutine<R>` obligation on a coroutine is evaluated** (`fire_oblig.rs`), binding the resume type.
83. **Bodies:** bindings in a body's `dyn` (`Box<dyn Future<Output = u32>>`) are `lower_dyn`'s; `Pin<Box<?T>>` to
   `Pin<Box<dyn ..>>` waits for `?T` (`pin_unsize`). The oracle counts an `async` block's type as non-semantic.

### Envs, `dyn` bindings, receivers, expected `()`, specialization chains (84-94)

84. Solver: **a trait's env names its own parameters** (`env.rs`, `env_clauses`; `World::trait_params`):
   `Self: Trait<identity args>` uses the parameter types the signatures carry (the solver tells `PARAM`s apart by
   interned id), a const parameter as a const; so a default method's `T: Clone` holds.
85. **`dyn Trait<Assoc = T>` and `for<'a>` in a body's types** (`genr.rs`; `unsize.rs`, `unsize_hint`): `lower_dyn`
   reads a `dyn`'s bindings, `BINDER` / `LIFETIME_PARAM` nodes say nothing; a binding holding a variable
   (`Box<dyn Iterator<Item = _>>`) is decided by the source's projection when it unsizes to the object, as rustc's
   `Unsize` selection. M4 `f26_dyn_bindings_binders`.
86. **Closures as `if` / `match` arms coerce to a fn pointer** (`arm_lub`; `closure.rs`, `mentions_upvars`): rule 49
   takes closures that name no enclosing local (rustc's `upvars_mentioned`; coroutines never); a safe fn pointer coerces
   to an unsafe one (`UnsafeFnPointer`, no adjustment). std's `thread_local!` initializer.
87. **Method receivers past the deref chain** (`probe.rs`, `receiver_steps`; `arbitrary_self_types(_pointers)`):
   candidates also come from a raw pointer's pointee and `<T as Receiver>::Target` (rustc's receiver steps:
   `self: *const Self`); a `*mut T` step also tries `*const T` (mode 3, `MutToConst`). M4 `f27_closure_lub_receivers`.
88. **Blocks with an expected `()`** (`genr.rs`, `loop_body_unit`; `genr_ctl.rs`; `fire_try`): a loop body with a tail
   is checked against `()` (rustc's `check_block_no_value`: `for _ in 0..3 { unsafe { mem::zeroed() } }`); a `try`
   block's `()` / `!` goes to its output; a `?`'s output is a diverging variable, so `Err(())?;` falls back to `()`.
89. **Paths and casts** (`fire_pat.rs`, `pat_path_args`; `fire_cast`): generic arguments in a pattern's path hold for
   the matched type (`None::<u8>`); casts that coerce, as rustc's cast check coerces first, after everything else (a
   variable target waits through phase 1): `test as fn(i32)`, `&small as &[_]`.
90. **Operators and objects** (`fire_ops.rs`, `fire_binop`; `unsize_hint`): a literal's variable against a reference to
   a number takes that type (`s2 += &i`), against a reference to an unknown waits for the fallback; an unsizing to
   `dyn Trait<..>` with open arguments registers the principal obligation. M4 `f28_inference_leftovers`.
91. **A field type without inference variables is normalized at once** (`fire_ops.rs`, `norm_now`): `ArrayVec<S::Stack>`
   is the rigid projection itself, so its item bounds apply.
92. **A projection's answer of the same item on other arguments is normalized in turn** (`fire_proj`):
   `<Filter<T::IntoIter, P> as Iterator>::Item` goes on to `T::Item`. M4 `f30_item_bound_projections`.
93. Solver: **specialization chains of impls with equal headers follow their where-clauses** (`step_proj.rs`,
   `leaf_impl`, `spec_next`, `preds_follow`): the next one up is the most specific whose clauses follow from the impl's
   own (rustc orders by predicates); `ix_spec` orders by `default` items only. M4 `f31_spec_chain`.
94. **A coercion waits for the call it coerces** (`fire_coerce`): in phase 1, from a still unresolved call into a
   pointer-like or ADT target (`let baz: Box<dyn Baz> = v.clone()`). M4 `f32_panic_2015_upcast_clone`.

### Upcasting, `become`, raw-pointer unsizing, vtable segments (100-104)

100. **Trait upcasting is an unsizing** (`unsize.rs`, `is_upcast`): `&dyn Sub` to `&dyn Super`, also behind raw
    pointers, `Box` and other `CoerceUnsized` structs, records `Unsize`, so the call uses the supertrait's vtable.
101. **`become f(..)`** (`genr.rs`; `genr_ctl.rs`, `gen_jump`) is typed like `return f(..)`; the expression is `!`.
102. **`&T` to `*const dyn Tr` and `&S<T>` to `*const S<dyn Tr>`** (`fire_basic.rs`): an unsizing (`Deref`, `Borrow`,
    `Unsize`, `MutToConst`) that waits in phase 0 for an unknown source, so `let p: *const dyn Tr = &x` keeps `x`'s
    type; a struct tail that is a literal's variable unsizes at once (`&Foo { a: 1, inner: 32 }` as `&Foo<dyn Get>`).
103. **Negative float literal patterns** (`prep/flatten.rs`): `-0.25` flips the sign bit of the `f64` pattern.
104. **Vtable segments** (`solve_cpu/resolve.rs`, `vtable_segments`): rustc's layout (`LOWER.md`, "The lowering groups
    of the 2026-12-12 sweep"); supertrait refs are normalized (`super_refs_norm`).

### Ergonomic clones (120-121)

120. **`x.use`** (`E_USE`, `genr.rs`) has the operand's type. Captures (`capture_use.rs`, rustc's
    `consume_clone_or_copy`): a `Copy` operand is copied, a `UseCloned` one borrowed shared (cloned per evaluation),
    anything else moved. Lowering (`expr_cast.rs`, `use_expr`): a `UseCloned` non-`Copy` operand is `Clone::clone(&x)`.
121. **`use || ..` closures** (`F_CL_USE`, `capture.rs`) capture as `move` closures (rustc's `adjust_for_use_closure`);
    lowering (`closure.rs`) clones a by-value `UseCloned` non-`Copy` capture into the closure (rustc's `ByUse`).

### `AsyncFn*`, `async` closures, block divergence (140-146)

140. **Builtin `AsyncFn` / `AsyncFnMut` / `AsyncFnOnce`** (`builtin.rs`; lang items `async_fn*`, `call_ref_future`,
    `call_once_future`, `async_fn_once_output`): for a closure, fn item or fn pointer as `Fn*` (the closure kind decides
    which), plus `output: Future` for fn items and pointers (rustc's `AsyncClosureCandidate`). `CallRefFuture` is the
    output; `CallOnceFuture` and `FnOnce::Output` of an `async` closure are its by-move future (rule 142);
    `AsyncFnOnce::Output` is `<output as Future>::Output`, read off an opaque output's bounds. `Fn*::call*` and
    `async_call_once` of an `async` closure are the `closure_once` shim.
141. **Calls through `AsyncFn*`** (`fire_call.rs`, `overloaded_call`): after `Fn`, `FnMut`, `FnOnce` a call tries
    `AsyncFn`, `AsyncFnMut`, `AsyncFnOnce`; an `async` closure tries `AsyncFn*` first (rustc's
    `try_overloaded_call_traits`). `AsyncFn*(A) -> R` binds `AsyncFnOnce::Output` (`synth.rs`, `bound_rows`); a captured
    callable is used by reference, mutably or by value (`call_trait_kind`); `AsyncFn*` obligations give a closure its
    expected kind (`expected_kinds`) and are evaluated.
142. **`async` closures** (`prep::flatten`, `closure.rs`): a body that is not a block becomes a synthetic `async`
    block's tail; the closure returns its body's coroutine; `-> T` is the body's value type (`Chk::async_ret`); the
    body's marker is `(UINT0 + ASYNC, (), INT0 + CL_BODY)` (`CoroCk::marker`). The **by-move future** `CLOSURE(body def,
    [parent args.., (UINT0 + ASYNC, (), INT0 + CL_MOVE), body sig, (closure, args)])` owns the closure and arguments.
143. **Closure kinds of `async` closures** (`capture.rs`): an expected bound's kind applies only to a call's argument
    (rustc reads it at the closure expression); a `FnOnce` one's body is analyzed again with the closure's by-value
    captures as `move` places (`owned`), so the future owns what it would have borrowed.
144. **`impl Trait` in an `async fn`'s output** (`synth.rs`, `synth_async`): the output gets the opaques `synth_params`
    made (`impl Future<Output = impl Display>`), opened in the defining body (`opaque_body.rs`); lowering reveals it in
    the body coroutine's return type (`Cx::async_output_opaque`), in a trait by the selected method.
145. **`async gen` blocks and fns** (`coroutine.rs`, `synth.rs`): flavor 3, resume `ResumeTy`, return `()`, `yield v`
    has type `()`, `.await` allowed; `async gen fn f() -> T` returns `impl AsyncIterator<Item = T>`. Postfix `x.yield`
    parses as `yield x` (`concorde-syntax`, `define_postfix`).
146. **Block divergence** (`fire.rs`, `fire_block`, `operand_diverges`): a block without a tail is `!` when a statement
    or `let` initializer has type `!` or evaluates a `!` operand unconditionally (not under `&&` / `||`):
    `let _x: (String, !) = (String::new(), return v);`. A coroutine block coerces its `()` / `!` at its last statement.

### Closure kinds, anonymous consts, metadata (160-165)

160. **A closure bound by a `let` without a type takes its kind from its body** (`capture.rs`, `expected_kind_applies`;
    rustc takes an expected kind only at the closure expression): a later `apply(&mut c)` does not count.
161. **Enum discriminants are anonymous consts** (`prep/anon.rs`, `prep/bodies.rs`; `DISCR` leaves): one that is not an
    expression of literals gets a signature const keyed `(variant, DISCR node)`, checked against the discriminant type
    (`repr(int)`, else `isize`); lowering evaluates it (`LOWER.md`, "lower3").
162. **Anonymous consts of generic signatures carry their parameters** (`prep/anon.rs`; `fold.rs`, `fold_uneval_args`):
    an array length or const argument in a generic signature or field has the def's identity arguments, folded with the
    rest, so `Foo<{ N > 10 }>` of `test::<12>()` evaluates with `N = 12`. A const parameter still a type variable
    becomes the error const (a trait method called through `dyn Foo<N>` is still wrong).
163. **Only an ADT with a `CoerceUnsized` impl coerces by unsizing its pointee** (`fire_basic.rs`, `adt_coerces`):
    `ThinBox<?D>` to `ThinBox<dyn Error>` unifies.
164. **`<S as Pointee>::Metadata` of a struct is its tail's when the tail is unsized by itself** (`builtin.rs`,
    `tail_maybe_unsized`): `struct Qux { f: dyn Tr }`, `CStr`, so `ptr::from_raw_parts::<Qux>` makes a fat pointer.
165. **The occurs checks look into an `UNEVAL`'s arguments** (`unify.rs`, `infer.rs`, `Tcx::uneval_args`), and a fold of
    them stops at 64 levels (`r.iter().collect_array()` nested in `-> [A; N]`).

### Fn delegation and `for await` (180-189)

`reuse path [as name] [{ target }]` and `reuse prefix::{a, b as c} ..` (`fn_delegation`), as rustc desugars them
(`-Zunpretty=hir`). The front makes each delegated fn an `FN` of the merged arena
(`concorde-front/src/splice/deleg.rs`); `prep/deleg.rs` does the rest.

180. **The callee** (`synth_deleg`, `concorde_resolve::twin::resolve_item_path`): the path resolved in the value
    namespace where the delegation is written (`<T as Trait>::f` is the trait's item); delegated fns that read another
    are made after it, a cycle is an error.
181. **The signature in a trait impl** (`in_trait_impl`): the implemented trait item's, with the impl's trait arguments;
    its generics and where-clauses copy the item's. The call passes the delegated fn's own parameters to the callee's
    when the path gives none and the counts agree (rustc's HIR: `to_reuse::foo::<'x, 'y, AA, BB, NN>()`).
182. **The signature elsewhere** (`elsewhere`): the callee's, its parameters the path does not give becoming the
    delegated fn's own in rustc's order (a trait method's `Self`, named `This` outside traits and impls; the trait's;
    the callee's; its `impl Trait` ones last); where-clauses the callee's and its trait's, `Self: Trait` only for a
    `Self` of its own (rustc's `inherit_sig_for_delegation_item`).
183. **The body** (`deleg_body`): `{ target statements; callee(arg0, arg1, ..) }`, the callee path's arguments fixed by
    181-182 (`Deleg::args`, `F_DELEG_CALLEE`); the target's tail is the first argument with `self` the first parameter
    (`finish`, `is_self`). A list's or glob's callee without `self` drops the target, as rustc.
184. **The receiver** (`fire_call.rs`, `F_DELEG_CALL`; `probe.rs`, `probe_fixed`): with a target and a `self` callee,
    the first argument is a receiver with the callee as the only candidate (rustc's `ProbeScope::Single`), adjusted to
    the first autoderef step and mode the callee's `self` accepts.
185. **Method indices** (`install`): a delegated fn that takes `self` enters `methods_by_name` or `inherent_methods`.
186. **Glob delegation** (`reuse prefix::* { target }`; `reuse impl Trait for T { target }`): one delegated fn per fn of
    the trait the impl does not define. The splice finds the trait by name before resolve (`Globs`: the glob's crate
    first); after resolve `check_globs` fails the build when the trait has a fn the impl lacks.
187. **`Self` through the target** (`deleg_body.rs`, `Deleg::mapped`, `Deleg::wrap`): in a trait impl, every later
    argument whose type in the trait item mentions `Self` goes through the target too (adjusted like the receiver,
    `probe.rs`, `adjust_to`); an output mentioning `Self` is `From::from(Self(call))` or `Self { field: call }`.
188. **Errors**: a delegation whose path names no fn, whose callee has no signature, whose trait impl has no such item,
    a cycle, a wrong glob guess or an output mapping without a field fails the build (`resolve_flat`).
189. **`for await pat in head body`** (`prep/for_await.rs`): flattened as rustc lowers it, `match
    IntoAsyncIterator::into_async_iter(head) { mut iter => loop { match poll_fn(|cx|
    AsyncIterator::poll_next(Pin::new_unchecked(&mut iter), cx)).await { None => break, Some(pat) => body } } }`; its
    paths are placeholders that `resolve_flat` replaces (`Body::wk`).

### Expected types of `if`, `match`, `loop` and blocks (200)

200. **An `if` with `else`, a `match`, a `loop` with a `break` or a block checked against a known type has that type**
    (`expect.rs`, `expect_has_type`; rustc's `ExpectHasType`): an annotated `let`'s initializer or a `return` operand;
    arms and `break` values coerce to it (the `CoerceMany` target), a block's tail too. So
    `let d: &dyn Debug = match r { Ok(ref s) => s, Err(_) => v }` unsizes both arms. Other positions: rules 780, 781.

### `#[rustc_splat]` and C-variadic definitions (220-221)

220. **`#[rustc_splat]`** (`prep/synth.rs`, `synth_splat`; `fire_call.rs`, `call_args`; `lower_ty.rs`): a splatted
    input's index + 1 is in its signature's header (`fnh::SPLAT_SHIFT`), so `fn(#[rustc_splat] (u32, i8))` and
    `fn((u32, i8))` differ; at a call the arguments at that place are checked against a tuple of fresh variables
    (`foo.method(42, "x".to_owned())` makes `T = (i32, String)`), which lowering builds (`Fx::splat_args`). Not done:
    such fn pointer types in item signatures. M4 `f35_splat`.
221. **A C-variadic definition's `args: ...` is a `VaList`** (`genr.rs`, `gen_body`): `ap.next_arg::<i32>()` checks.
    Lowering: `LOWER.md`, "C-variadic definitions". M4 `f36_c_variadic`.

### Type errors fail the build (240-259)

240. **Every give-up is a type error of its body** (`errors.rs`, `Chk::type_err`): failed unifications with the node
    that queued them (`Infer::eq_org`, `Infer::cur_node`, `Infer::fails`), and items `ARGS`, `CALL` (no `Fn*` impl),
    `PROJ`, `DEREF`, `PAT`, `OBLIG` (`Err`), `STUCK` (alive after the last phase; obligations asked once more first);
    pending items carry their origin (`Chk::pend_org`). They are printed in `TypedBody::errors`, and the verdict is
    `Verdict::TypeError` (after `Unsupported`, before `ErrorType` / `InferLeft`).
241. **The user crate's type errors fail the build** (driver `errors.rs`): each prints `error: <message>` and
    `--> file:line:col (in item)` (through macro expansions to the outermost call site) before the summary line.
    `concorde scoreboard` notes them and goes on. The std graph's are counted (`failures: check`) and lowered (an
    unsupported body is a trapping stub; the driver warns when main reaches one). `CONCORDE_TYPE_ERRORS=<file>` lists
    every error (`crate, kind, item, place, message, node`). Other libraries: rule 514.
242. **A unification that fails because one side is `!` is not an error** (`Infer::fail`): rustc coerces `!` where this
    checker often unifies. A value where `!` is expected (`fn f() -> ! { 5 }`) is reported by `fire_coerce` (lenient).
243. **A diverging block without a tail keeps a type already decided** (`fire_block`).
244. **`rest @ ..` in a slice pattern is not an element** (`fire_pat`).
245. **A deref coercion follows up to 64 steps.**
246. **`m!(..);` as a statement: the last statement of its expansion has the semicolon** (`prep/flatten.rs`,
    `semi_last`): `force_eval!(x + y);` is no tail forced to `()`. Nested statement macros: rule 755.
247. **Dropping auto traits is a coercion** (`unsize.rs`, `drops_autos`; `fire_basic.rs`, `adt_drops_autos`):
    `&(dyn Tr + Send)` to `&dyn Tr`, also in a struct tail or a `Box` / `Arc`: a reborrow, auto traits compared as a
    set. The unstable `reborrow`: `CustomMut<T>` coerces to `CustomRef<T>` when
    `CustomMut<T>: CoerceShared<CustomRef<T>>` (`coerces_shared`).
248. **A byte string pattern against `&[u8]` is that slice** (`fire_pat`, rustc's `check_pat_lit`); else `&[u8; N]`.
249. **`&[T; N] as *const U` unifies `T` and `U`** (`fire_cast`, rustc's array-pointer cast).
250. Solver: **two trait refs of an object that fit a goal with different bindings are ambiguous** (`step_trait.rs`,
    `lone`): `dyn Both: PartialEq<?R>` with `trait Both: PartialEq<Foo> + PartialEq<Bar>`.
251. Solver: **a builtin candidate without nested obligations beats an object candidate** (`assemble.rs`,
    `winnow_static`): `dyn Iterator<Item = char>: MetaSized`.
252. **Not reported**: a `Sized` / `MetaSized` / `PointeeSized` obligation on a still unknown type (a variable left is
    reported as such); patterns their parent relates (no item, rule 663).
253. **Mismatches in a destructuring assignment with a rest are lenient** (`Chk::lenient`, rule 500): `(a, .., b) = t`
    is typed as an expression, while lowering destructures by the right side's type. M4 `f30_patterns_assignees`.
254. **A solver `No` is lenient** (`fire_oblig`, rule 500): the solver also says `No` for bounds that hold
    (`i32: MetaSized`, `String: Default`); with `CONCORDE_STRICT_ALL=1` `need_copy(String::new())` is rejected. An `Err`
    is reported (`ek::SOLVER`), as is a `No` on the final types of a stuck obligation. Also lenient: an obligation still
    ambiguous on settled types (`#[marker]` overlap), a mismatch with a side the header lowering left unsupported.
255. **A deref of a type parameter or alias goes through `<P as Deref>::Target`** (`deref_step`) when its bounds make it
    `Deref` (rule 515): `fn f<P: Deref<Target = u32>>(p: P) -> u32 { *p }`.
256. **An obligation on a trait alias is not checked** (`fire_oblig`; the solver has no rules for one: `T: Thin`).
257. **An unsizing to `dyn Tr` with a known source checks `Src: Tr`** (`unsize_hint`):
    `let b: Box<dyn Display> = Box::new(NotDisplay)` is rejected.
258. **Item headers of the user crate that name nothing** (driver `errors::of_headers`): a field, signature, const,
    static or alias type with an error, a bound with an error type, an impl of an unresolved trait.
259. **CoerceMany** (`lub.rs`): `if` / `match` arms, `break` values (`c = 4`) and, from phase 1 without an expected
    element type, array elements decide their type together, in order, once every arm that could coerce is known: the
    expected type when an outer coercion has a known pointer or ADT target every arm coerces to
    (`let s: &[u32] = loop { break &x; .. break &y }` with arrays of two lengths); fn items and capture-free closures at
    a fn pointer (`arm_lub`; `[foo, bar]` too); else the first arm's type, replaced by a later arm's when every earlier
    one coerces to it (`&v` then `&v[..]` is `&[T]`). Only pointer-like arms; their own coercions then run against the
    merged type. With rules 327, 334: rule 515. M4 `f45_coerce_many`.

### Deref patterns, casts, `type_name`, GATs (260-266)

260. **Deref patterns** (`deref_patterns`; `fire_pat.rs`; lowering `pat.rs`, `pat_bind.rs`, `moves.rs`;
    `capture_pat.rs`): `builtin # deref(p)` (core's `deref!(p)`) is a `PAT_BOX` flagged `F_PAT_DEREF` matching
    `<T as Deref>::Target`; with the feature every non-binding pattern peels smart pointers like references (rustc's
    `peel_off_references`) unless it names that ADT, and a string literal pattern has one reference layer of its own; it
    waits through phase 1 while the type it peels is unknown. `TypedBody::pderef` marks smart-pointer steps (bit 31: a
    `ref mut` binding inside, `Chk::pmut`); lowering derefs a `Box` as `box p`, else calls `Deref::deref` / `deref_mut`;
    such a deref of an upvar borrows it. Not done: `gpu/rules_pat.rs` treats `deref!` as `box`. M4 `f45_deref_patterns`.
261. **Casts coerce after the fallback, inner casts first** (`fire_cast`; rustc checks casts after the fallback, in
    order): a pointer cast whose target pointee is a variable waits until phase 2, and a cast whose source is a pending
    cast waits for it (`&mut p as *mut _ as *mut _`). M4 `f47_cast_order_const_ref_pats`.
262. **A type-relative path pattern is resolved before peeling** (`fire_pat.rs`): `i32::CONST_REF` of type `&[u8; 3]`
    matches the type as it is (rustc's `AdjustMode::Pass`).
263. Solver: **auto traits of a `dyn` are a set** (`unify.rs`): `impl dyn Trait + Send + Send`.
264. **`type_name` spellings** (`print.rs` rust mode, `rust_args`, `rust_fn_sugar`; lowering `ty.rs`, `own_args`,
    `impl_item_name`): trailing arguments equal to their defaults are left out (`alloc::vec::Vec<i32>`); `dyn Fn` with
    its sugar; a fn under an impl is named by the self type (`krate::S<u8>::m`, `krate::S<_>::m::f`,
    `<krate::S as krate::Tr>::m::f`). Additions after rule 339; binders: 443. M4 `f48_type_name_defaults`.
265. **A generic associated type's own arguments** (`qpath.rs`, `gat_args`): `<F as Family>::Member<u8>` keeps them
    after the trait's in the projection (a fresh variable for each left out), so its item bounds apply.
266. Solver: **an alias-bound candidate binds the goal's variables** (`step_trait.rs`, `lone`; `assemble.rs`,
    `alias_bound_args`): `<F as Family>::Member<u8>: Collection<?T>` by `type Member<T>: Collection<T>`. M4
    `f49_gat_segment_args`.

### Checker and solver items of the sweep: fallback, indexing, struct paths, probing (320-339)

320. **Never-type fallback by edition** (`round.rs`, `fallback`; `Chk::diverging`): a diverging variable still unknown
    becomes `()` in a body of edition 2015-2021 and `!` in 2024 (rustc's `diverging_fallback_behavior`).
321. **Overloaded indexing selects `Index<?I>` with a fresh `?I`** (`fire_ops.rs`, `fire_index`; rustc's
    `try_index_step`): when the base ADT has no `Index` for the index's own type, the one impl decides and the index
    coerces to it (`f[1]` with only `impl Index<isize>`).
322. **A tuple argument or field value has an expectation** (`expect.rs`, `in_expected_position`; rustc's
    `check_argument_types`): `call((Box::new(|_| ()),))` against `(Box<dyn Fn(i32)>,)` unsizes the box.
323. **`derive(Default)` of an enum bounds no type parameter** (`concorde-expand` `derive/impls.rs`, `header_with`;
    rustc's `skip_path_as_bound`). Structs keep their bounds.
324. **A trait alias in scope brings the traits it names** (`prep/facts_build.rs`, `ScopeIndex::new`; `Chk::new`): with
    `trait Bar = Foo;` in scope, `q.foo()` is `Foo::foo`.
325. **Numeric field names** (`prep/flatten.rs`; `Body::field_pos`): `S { 1: x }`, `S { 0: a, .. }`.
326. **Struct literals and patterns through type-relative paths and aliases** (`fire_path.rs`, `rel_prefix`,
    `rel_struct`; `gen_misc.rs`; `fire_pat.rs`): `Self::Variant { .. }`, `T::Assoc { .. }` name the variant or struct
    (in `callee`); a pattern through `type Bar = Foo<u32>` takes its arguments; `<i32 as Foo>::NUM` is a const.
327. **Reference arms meet in `CoerceMany` order** (`lub.rs`, `coerce_many`, `coerces_to`): an arm without an expected
    type whose source is a reference waits until every arm and reference pointee is known; the type is the first arm's,
    replaced by a later one's when the type so far coerces to it (same head, array to slice, sized to `dyn`, deref
    steps): `if c { &s() } else { "" }` with `s() -> String` is `&str`. One implementation with 259 (rule 515).
328. **`do yeet [value]`** (`prep/for_await.rs`, `yeet`): `return core::ops::try_trait::from_yeet(value)` outside a
    `try` block (`WK_FROM_YEET`). Not handled: inside a `try` block.
329. **A method not visible at the call is no candidate** (`probe.rs`; `Facts::field_vis` has non-`pub` inherent items
    too): `bar.f()` outside `Bar`'s module goes on through `Deref`, as rustc skips private candidates.
330. **Supertrait item shadowing** (`probe.rs`, `shadow_supertraits`; `pathrel_on`; `qpath.rs`, `find_bound_trait`):
    candidates whose trait is a supertrait of another candidate's are dropped (rustc's `supertrait_item_shadowing`). An
    associated const binding in a bound (`T: C<CONST = 2>`) registers no projection (`sig.rs`, `push_proj`).
331. **`#[cfg]` on an element of a tuple, array or argument list strips that element** (`concorde-expand`
    `driver/merge.rs`, `cfg_chunk`): `(#[cfg(false)] 1, 2)` is `(2,)`.
332. **Coercions between instances of one ADT** (`fire_cast`, `coerce_unsized_holds`): a cast to an ADT is a coercion
    (`ptr as SmartPtr<_>`); `PtrWrapper<T>` to `PtrWrapper<Trait>` that a where-clause proves `CoerceUnsized` records an
    unsizing; an unsizing to `dyn` whose source pointee is unknown after phase 0 unifies it with the target's (rustc
    fails `?T: Unsize<dyn ..>` unless `?T` must be sized).
333. **A method's overloaded autoderef steps are obligations** (`fire_method.rs`): each step up to the pick whose type
    has unknowns selects `T: Deref` (rustc registers them): `Bar<_>` with only `impl Deref for Bar<u8>`.
334. **Rule 327 with every arm known at once** (`coerce_many`): reference arms that disagree at the top unify with their
    least upper bound even when it is the first arm's type (`if c { "lit" } else { &owned }`).
335. **Unsizing to a `dyn` with bindings, source still open** (`unsize_hint`): the bindings' projections on the source
    are registered (`Box::new(vec![1, 2].into_iter())` as `Box<dyn DoubleEndedIterator<Item = isize>>`).
336. Solver: **specialization translates arguments through where-clause projections** (`resolve.rs`,
    `leaf_impl_projected`; rustc's `translate_args`): the defining ancestor's projection where-clauses bind what its
    header leaves open (`impl<T, U> Trait for T where T: WithAssoc<Item = U>` gives `U = <u8 as WithAssoc>::Item`);
    without a recorded parent, the one other impl whose header matches, defines the item and holds is the ancestor.
337. **`derive(From)`** (`concorde-expand` `derive/impls.rs`; rustc's `derive_from`): a one-field struct gets
    `impl From<field type>` with its own generics and no added bounds.
338. **Unstable trait methods yield to stable ones** (`probe.rs`; `prep/facts_build.rs`, `stability`): methods of
    another crate's traits marked `#[unstable]` (or of an unstable trait) whose feature is off are dropped from a step's
    candidates, the first kept as a last resort (rustc's unstable candidates: `.intersperse(0)` with a program's own
    trait). The attribute scan steps over up to 512 doc comment lines and attributes.
339. **A closure cast to a fn pointer coerces** (`fire_cast`): `(|x| x * 2) as fn(u32) -> u32` reifies the closure.

`type_name`, additions to rule 264: a `'_` per lifetime parameter of an ADT or trait (`Cow<'_, str>`;
`Names::lifetimes`, `Facts::lifetimes`); the `dyn Fn(A) -> R` sugar only when the one binding is `Output`; a closure in
a fn inside an impl's fn named through the impl (`Bar<_>::foo::f::{{closure}}`). The lowering's `own_args` counts each
ADT's printed arguments, `rust_args` prints them after the lifetimes. M4 `f50_type_name_spelling`.

Unnumbered items of the same group:

- **`derive(PartialEq)` of a `#[repr(packed)]` struct** (`concorde-expand` `derive/impls.rs`, `ItemInfo::packed`)
  compares fields by value, rustc's `{ self.0 } == { other.0 }`.
- **Specialization needs implied where-clauses** (`solve_cpu/step_trait.rs`, `spec_winnow`): a strictly more specific
  header drops a more general impl only when the `SPEC` goal holds, as rustc's graph holds overlapping impls only;
  `impl Foo for Vec<Box<i32>>` beside `impl<T: MyCopy> Foo for Vec<T>` leaves `Vec<?T>: Foo` ambiguous.
- **Type parameters with `Deref` bounds are autoderef steps** (`fire_basic.rs`, `deref_step`): for deref coercions,
  probes and fields (`p.len()` on `P: Deref<Target = ..>`; `PinHelper::deref_mut`'s `&mut self.pointer`).
- **`DerefMut` in mutable place contexts** (lowering `expr.rs`, `place_expr.rs`, `is_mut_context`): an implicit
  overloaded deref of a place used mutably takes `deref_mut`, so does `*b` as a scrutinee a `ref mut` binding borrows.
- **A call's callee autoderefs through overloaded `Deref`** (`fire_call.rs`, `own_fn_impl`): `Rc<closure>`,
  `Arc<dyn Fn>`; the steps are the callee's adjustments.

### `iter!` closures (400)

400. **The closure of an `iter!` is a coroutine-closure of the `gen` kind** (`concorde-expand` `builtins/iter.rs`;
    `coroutine.rs`, `params_owner`; `concorde-lower` `closure.rs`): `|args| gen { body }` flagged `F_GEN`, its block
    moving the parameters in like an `async` closure's, no `CL_BODY` (called through `Fn*`). A non-`move` one is `Fn`; a
    `move` one owning a non-`Copy` capture is `FnOnce`, as rustc's.

### Expected tuple types (420)

420. **A tuple's expected type reaches it through a borrow, an enclosing tuple and a const's or static's initializer**
    (`expect.rs`, `in_expected_position`; rustc's `check_expr_addr_of`, `check_expr_tup`): `&[(1, &[7, 8, 9])]` against
    `&[(u64, &[u8])]`. M4 `f54_borrowed_tuple_arrays`.

### Higher-ranked types and bare trait objects (440-445)

440. **Bare trait objects** (editions 2015 and 2018; rustc's `TraitObjectSyntax::None`): a type path naming a trait is
    `dyn Trait` with the path's arguments and bindings, in headers (concorde-ty `kids.metal`, `bare_trait_kids`: an
    `OP_PATH` with `info.z = 8`; `lower.metal` builds `OP_DYN`'s list) and bodies (`lower_dyn.rs`, `lower_bare_dyn`).
    Later editions reject such paths, so no edition check. Not done: `Tr + Send` and `&(Tr + 'a)` without `dyn` (parse
    errors: `+` after a path type starts a bound list only after `dyn`, `impl`, `for<..>`).
441. **Higher-ranked fn pointers and trait objects are types of their own** (concorde-ty `binder.rs`, FORMAT.md "Binder
    signatures"): the `b` word of a `FN_PTR` / `DYN` lists the region positions its own binder binds (`for<'a>`
    parameters, elided input lifetimes, output lifetimes elided onto them), numbered by first occurrence: rustc's binder
    after `erase_regions`. `fn(&'static u8)` has none; `fn(&u8)` = `for<'a> fn(&'a u8)`; `for<'a> fn(fn(&'a u8))`
    differs from `fn(for<'a> fn(&'a u8))`; ADT lifetime arguments and an object's region bound are positions. Headers
    (kernel `binder.metal` and twin) and bodies (`binder_body.rs`) use the same walk, so a type has one id.
442. **Body unification ignores binders; selection does not** (`infer.rs`; `solve_cpu/unify.rs` requires equal `b`): a
    `for<'a> fn(&'a u8)` value meets a `fn(&'static u8)` slot (rustc's subtyping), while an impl for one never matches
    the other (rustc's leak check). Casts keep the value (`Tcx::same_mod_binders`).
443. **`TypeId`, `type_name` and symbols see binders**: `canon.rs` spells binders in instance keys and `type_hash`;
    `type_name` prints a bound reference `&'_ T` (`for<'a> fn(&'a u32)` is `fn(&'_ u32)`, `fn(&'static u32)` is
    `fn(&u32)`, also inside `dyn Fn(..)` sugar); the v0 mangler writes rustc's binders (`FG_RL0_iEu`, `DG0_..`).
444. **`type_name` of a type declared in a method's body** names it through the impl
    (`krate::main::Wrap<&()>::get::Info`; lowering `ty.rs`, `impl_item_name`).
445. **A default that mentions a const parameter** (`struct Foo<const N: usize, T = [u8; N]>`; concorde-ty `inst.metal`
    / `inst.rs`, `lower.metal`): a use site leaving the argument out gets a copy of the default with its const
    parameters replaced (`impl<const N: usize> Foo<N>` has the self type `Foo<N, [u8; N]>`). Inference of `N`: rule 621.

Not done (binders): positions inside type alias expansions, lifetime arguments of projections, object lifetime defaults
from an ADT's `T: 'a` bounds, late-bound regions of fn items (a fn item reified without a fn pointer type to coerce to
gets a pointer without bound regions), closures' signatures; signatures longer than 12 positions of 10 steps are one
`[OVERFLOW]` signature.

### Arrays, overloaded deref, open projections, method waits (460-466)

460. **An array literal without an expectation coerces its elements in order** (`expect.rs`, `surely_unexpected`;
    `c = 4`): an untyped `let`'s initializer, a receiver, a field or index base, a `for` iterator, a scrutinee or an
    expression statement has no expected type in rustc, so `check_expr_array`'s `CoerceMany` meets the elements in order
    (a later `&String` deref-coerces to a first `&str`), and `let s = &a[0]; s.len()` probes a known type. Other array
    literals wait for their expectation (`let a: [&dyn T; 2] = [&x, &y]`).
461. **An overloaded `*x` on a type with unknowns is an obligation; a selection's projection where-clauses are nested
    obligations too** (`fire_ops.rs`, `fire_deref`; `fire.rs`, `nested_obligations`): `T: Deref` stays pending while `T`
    holds variables, and `F: FnOnce() -> T` of a selected impl is queued (`Lazy::new(|| 6 * 7)` derefs through
    `impl<T, F: FnOnce() -> T> Deref` and decides `T`).
462. **A signature's anonymous const of an item declared in a body sees the items declared beside it**
    (`prep/bodies.rs`, `block_item_paths`): `static LOCKS: [L; LEN]` in a fn finds `LEN` among the consts and statics of
    the bodies holding it, innermost first, by name (an inner block's item shadowing an outer one's is not told apart).
463. Solver: **an undecided projection inside a normalization is not a failure** (`step_proj.rs`, `step_norm`): a nested
    alias that is ambiguous or `Why::Unbound` makes the answer that, not `Err(Child)`.
464. **Shallow resolution compresses variable chains** (`infer.rs`, `Infer::shallow`): every variable on the chain is
    bound to its end, so a long array literal's element variable stays within `resolve_all`'s 4,096 links.
465. **A by-value pick that only the receiver's unknowns make fit waits for them** (`probe.rs`, `other_mode_fits`): in
    phase 0, an inherent method fitting by value while the receiver holds variables, with another inherent candidate
    fitting autoref'd, is ambiguous (rustc has checked the receiver first): alloc's `insert_fit(&mut self, k, v, edge)`
    against the leaf impl's `insert_fit(self, k, v)`.
466. Solver: **an object's projection takes the bindings of its trait's supertrait bounds** (`step_proj.rs`,
    `object_super_binding`, `super_projs`): `<dyn IterTrait<'a, T> as Iterator>::Item` with
    `trait IterTrait<'a, T>: Iterator<Item = &'a T>` is `&'a T`.

### The lenient group and strictness fixes (500-519)

500. **The lenient group is listed, never fatal** (`errors.rs`, `ek::LENIENT`, `Chk::type_err_off`): errors of groups
    whose strict check is off are recorded with the `LENIENT` bit (when `CONCORDE_TYPE_ERRORS` is set), printed as
    `lenient <kind>`, and neither make the body unclean nor fail a build; `CONCORDE_STRICT_ALL=1` makes them errors. The
    groups: rules 253-254 (destructuring assignments, solver `No`, ambiguity on settled types, a value where `!` is
    expected); mismatches with a side the header lowering left unsupported, and every error of a body whose types meet
    one (`typed.rs`: nested `impl Trait`, `impl Trait` aliases, defaults with const parameters, any printed
    `{unsupported:..}`); every error of a body made by fn delegation (`prep/deleg_body`); rules 501, 502, 518;
    unsupported item headers (`errors::of_headers`).
501. **Trait alias where-clauses are not elaborated** (`errors.rs`, `alias_gap`): a mismatch with a type parameter on
    one side, in a crate with `trait_alias`, is lenient (`trait SendEqAlias<T> = Send where T: PartialEq<Self>`).
502. **`ref_pat_eat_one_layer_2024(_structural)`** (`errors.rs`, `lenient`): errors at a reference pattern in a crate
    with either feature are lenient (the checker has the stable rules only).
503. **A repeat's element is a coercion site** (`genr.rs`, `E_REPEAT`): `[r; 2]` against `[&dyn Foo; 2]`. **A borrow and
    a repeat pass a tuple's expectation on** (`in_expected_position`): `&[("test", test), ..]` against `&[(_, fn())]`.
504. **Raw pointers of different mutability compared** (`fire_ops.rs`): the right operand coerces to the left's type
    (`*const i32 == *mut i32`); `*const` against `*mut` stays a mismatch.
505. **Fn pointer types in bodies keep `unsafe`, the ABI and `...`** (`lower_ty.rs`, `TY_FN`; the `ABI` node's code in
    `litval`, as `leaf.metal`'s `sig_header`): `S::f as unsafe extern "C" fn(...) -> i32`.
506. **`pat` is `pat_param` before edition 2021** (concorde-expand `compile`, `CF_PAT_PARAM`; the edition of the crate
    whose macro wrote the definition): `$($pat:pat)|+` over `Ok(i) | Err(i)` makes two arms.
507. **Waits that stand for rustc's order of checking** (phase 0): a coercion whose target a pending projection
    normalizes into (`fire_coerce`, `proj_decides`), also as a reference target's pointee; a byte string pattern against
    a reference to an unknown pointee (`fire_pat`); a pattern whose matched type peels down to a variable; a coercion of
    a local whose binding mode is unknown or that is still untyped in a pattern (`local_pending`).
508. **What runs first diverges** (`fire.rs`, `operand_diverges`): a diverging first `if` condition, `match` scrutinee
    or `let` condition scrutinee makes the statement diverge (`if let _ = return x {};` as the body's tail).
509. **`mut x` resets the default binding mode before edition 2024** (`fire_pat.rs`): `let Foo(mut a) = &Foo(0)`.
510. **Dropping the principal keeps the source's implied auto traits** (`unsize.rs`, `drops_autos`): `&dyn Bar` to
    `&(dyn Send + Sync)` with `trait Bar: Send + Sync`.
511. **An unsizing cast unifies the array's element with the slice's** (`fire_cast`): `&mut [] as *mut _`.
512. **A const argument written as an expression is checked against the parameter's type** (`gen_misc.rs`,
    `type_const_args`): `takes_empty_array::<{ [] }>()` with `const A: [u32; 0]`.
513. **`derive(Reborrow)`, `derive(CoerceShared)`, `derive(CoercePointee)`** (concorde-expand `derive/impls.rs`): marker
    impls with the item's generics; `CoerceUnsized` / `DispatchFromDyn` with `__S` for the `#[pointee]` parameter.
514. **Libraries outside Cargo's registry fail the build like the user crate** (driver `pipeline.rs`, `own_libs`;
    `libs::in_registry`): path dependencies, workspace members and `--extern` sources. A registry crate compiles with
    rustc, so its errors are checker gaps: listed by `CONCORDE_TYPE_ERRORS`, counted like the std graph's. With it,
    rustc's expected inputs for pointer inputs (`expect_late.rs`, `expected_pointee_inputs`:
    `Box::from_raw_in(raw as *mut [T; 1], alloc)` as a `Box<[T], A>`).
515. **One `CoerceMany`** (`lub.rs`): rules 259, 327 and 334 together; arms that all agree at the top still unify one by
    one (no adjustment on the first), array elements and `break` values take the merged type at once (a later use in the
    same round needs it). A parameter, projection or opaque type derefs only when its bounds make it `Deref`.
516. **`#[rustc_legacy_const_generics(i, ..)]`** (`prep/facts_build.rs`, `Facts::legacy_const`; `fire_call.rs`): the
    arguments at those positions are const generic arguments, left out of the argument list (`vshrn_n_u16(a, 4)`).
517. **A fn item given to a constructor waits for the field type** (`fire_call.rs`, like closures and array references):
    `Box::new(Foo(useful))` against `Box<Foo<for<'a> fn(&'a u8)>>` reifies `useful`. M4 `f53_higher_ranked_types`.
518. **A projection that does not normalize, in a crate with `specialization`, is lenient** (`errors.rs`): the solver
    does not normalize through a `default impl`'s items.
519. **An `Fn*` trait that may hold keeps the `AsyncFn*` ones out of an overloaded call** (`fire_call.rs`; rustc takes
    the first trait that may hold): `(&mut self.f)(cx)` with `F: FnMut(&mut Context<'_>) -> Poll<T>` (std's `poll_fn`).

### Field representing types (520-521)

520. **`field_of!(T, f)` is `FieldRepresentingType<T, VARIANT, FIELD>`** (`field_projections`; concorde-expand
    `builtins/types.rs`, `field_of`; `lower_ty.rs`, `field_of_ty`): a builtin whose output is `T` under a `TY_MACRO`
    node (the field path in `payload` / `litval`); the checker finds the variant and field and makes the lang item
    `field_representing_type` with `u32` const arguments. Only in bodies.
521. Solver: **the builtin `Field` impl** (`builtin.rs`, `frt_field`): for a struct, union or tuple with field `F` (not
    an enum, as rustc), `Base` is `T`, `Type` the field's type; `OFFSET` is the trait's default,
    `intrinsics::field_offset::<Self>()`, which lowering evaluates. Not done: the packed and unsized exclusions.

### Casts through derefs, `PointeeSized`, raw slice pointers (540-542)

540. **`&x as &[_]` through a dereference** (`fire_cast`; rustc coerces first): the element is that of the first slice
    or array the pointee's autoderef chain reaches (`&boxed as &[_]` with `boxed: Box<[i32]>`; `LOWER.md`, "lower6").
541. **`PointeeSized` in a trait object is no bound** (`lower_dyn.rs`; rustc removes it).
542. **A reference coerced to a raw slice pointer waits for its source** (`fire_coerce`): `&*p` with an unknown pointee
    waits in phase 0 instead of becoming the target's `[u8]`, so the length is carried. M4 `f70`.

### Patterns, type-relative paths, waits (560-574)

560. **An array pattern without `..` fixes an array length that is not a value** (`fire_pat.rs`, `PAT_SLICE`; rustc's
    `check_array_pat_len`): `Some([a, b])` against `last_chunk()`. M4 `f62_bool_const_args_slice_pattern_len`.
561. **`true` / `false` as a const argument are `bool` values on both sides** (`lower_ty.rs`, `len_const`; lowering
    `ceval.rs`, `eval_consts`): `[VALUE, bool, 0/1]` in headers (`const_leaf`) and bodies (`HasIterator::<false>`,
    `{ false }`), so quote's `BitOr` impls select. Not done: a const item as the argument (`Has::<F>`).
562. **A pattern under a peeled reference waits for the type it matches** (`fire_pat.rs`; rustc resolves structurally at
    every peel): an unknown inner type after a known `&` waits through phase 0 and the first half of phase 1.
563. **Phase 1 runs twice, patterns of an unknown type held in the first** (`round.rs`, `Chk::pat_hold`; `Stepper` too):
    what phase 1 decides of expressions comes before such a pattern takes its own type, as rustc checks a scrutinee
    before its patterns. M4 `f62_pattern_under_peeled_reference`.
564. **An argument-position `impl Trait` inside another's binding is a synthetic parameter of its own**
    (`prep/synth.rs`, `synth_params`): `impl IntoIterator<Item = impl Into<OsString>>`. M4 `f62_nested_impl_trait_args`.
565. **A type-relative path on a type parameter looks at its where-clauses' traits first** (`fire_path.rs`,
    `param_bound_traits`): `T::from(32u8)` with `T: PrimInt` is `NumCast::from`. M4 `f62_param_bound_items_first`.
566. **So does a method call whose receiver chain holds a type parameter** (`probe.rs`, `param_cands`): its
    where-clauses' methods come before traits in scope, `Self` that parameter (`self.endian()` on `&mut Self`), so a
    blanket impl of a trait in scope does not win. M4 `f62_default_method_own_trait`.
567. **A trait method whose impl only the receiver's unknowns may make apply waits while another trait in scope has a
    method of that name** (`probe.rs`, `trait_applies`): an unproven `Ambig` pick on a receiver with variables is
    ambiguous in phase 0 when `tcands` holds another trait. M12 `p19_quote_nested_repetition`.
568. **An argument whose formal type is a method parameter its obligations name waits for their selection**
    (`fire_method.rs`, `args_wait_for_selection`; `c = 3`): `sep: &String` for
    `fn join<S>(&self, sep: S) where Self: Join<S>` waits for `Join<&str>`, then deref-coerces. M4
    `f62_argument_waits_for_selection`.
569. **From phase 1 on, a reference coercion with an unknown source pointee decides it at once** (`fire_basic.rs`,
    `unify_now`): of `m.fill(&mut g); m.take(&g)` the first site in order decides `g` (the drain takes the last pair
    first). Rule 704 moves this to the second half of phase 1. M4 `f62_source_decided_in_order`.
570. **A non-generic type alias in a field's or signature's type takes the alias's own rewritten type** (`prep/anon.rs`,
    `Rw::walk`; aliases first, four rounds): `type State512 = [u64; LEN]`. M4 `f62_alias_array_fields`.
571. **References to arrays of different lengths as arms wait for the expectation** (`lub.rs`, `ref_arm_lub`; rustc's
    `CoerceMany`), through phase 1's first half: `write_all(if f { b"\n" } else { b",\n" })`. M4
    `f62_array_ref_arms_expected`.
572. **A cast of a fn item to a fn pointer type with holes fills them from the item's signature** (`fire_cast`):
    `field_i as fn(_) -> _`. M4 `f62_fn_pointer_cast_holes`.
573. **`?` on a `Result` with an unknown error type, in a fn with a known one, registers `F: From<E>`** (`fire_try`;
    rustc's `FromResidual`): one applicable impl decides `E` (`From<!>` is none). M4 `f62_question_mark_from_selection`.
574. **A solver binding that is a projection without parameters is normalized before it is applied** (`sig.rs`,
    `norm_open_aliases`): `impl<A: Arr> Extend<A::Item> for TinyVec<A>` binds `<[u8; 4] as Arr>::Item`, which an integer
    variable meets as `u8`. M4 `f62_alias_trait_arg_binding`.

### Waits for rustc's order: arguments, `let` expectations, assignments (600-603)

600. **A reference argument whose pointee is not typed yet waits when its `?T` is in another input** (`fire_coerce`;
    rule 17's `c = 2`): in `mem::replace(&mut x.ast, Ast::empty(..))` with a `Box<Ast>` field typed later, the other
    argument decides `?T` and the box derefs. Only a plain type variable waits. M4 `f80_replace_through_box_field`.
601. **A raw pointer coercion whose source and target pointees are both unknown waits in phase 0** (`fire_coerce`; rustc
    has checked the source): `NonNull::new_unchecked(addr_of!((*p)._object).cast_mut())` as a `Ref<dyn StdError>` types
    the field first, then unsizes. M4 `f81_raw_pointer_unsize_source_first`.
602. **A `let` annotation decides a call's `?T` when an input is `&?T` / `&mut ?T`, the output is `?T`, and the argument
    only derefs to the annotation** (rustc's expected inputs): `let b: Big = mem::take(&mut n.left)` with
    `left: Box<Big>`, `let t: String = Clone::clone(&sr)` with `sr: &String`. Rule 720 decides it when the call fires
    (the annotation is a coercion site's target, its expected input `&mut Big`), so no argument is left `c = 5 | 6` for
    a separate path (`let_expectation`, never reached once rule 720 was in; 39e420b4 is the last commit with it). Such
    an input is `c = 5` (6 with rule 17's sharing) in `fire_call.rs`, `call_args`, for rule 782's wait. Not done:
    `Clone::clone(&rc)` with `rc: Rc<String>` into a `String`. M4 `f82_let_expected_deref_input`.
603. **The value of an assignment has the place's type as its expectation** (`expect.rs`, `in_expected_position`;
    rustc's `check_expr_assign`): `sel[i] = (r, i, ..)` into `[(&dyn SelectHandle, usize, *const u8); N]` coerces the
    tuple's elements; not for destructuring assignments. Likewise a closure body's tail with a return type and a `break`
    value (rustc's `check_expr_break`). M4 `f83_assign_tuple_expected`.

### Const generics (620-627)

620. Superseded: the same rule as 560 (one implementation). M4 `f71_array_len_from_slice_pattern`.
621. **A selection decides the const variables of its goal** (concorde-ty `solve_cpu/unify.rs`, `Mode::Pat`; `fire.rs`,
    `bind_consts`, `bind_const_positions`): an impl's const parameter bound to a goal's const variable takes a concrete
    const met later in the header (`[u8; ?N]: PartialEq<[i32; 10]>` gives `N = 10`), so rule 37 unifies the value; with
    type variables left only the const positions are taken.
622. **`_` as an array length, repeat count or const argument is a const variable** (`lower_ty.rs`, `len_const`):
    `let x: [u8; _] = [0; _]`, `Foo::<_>::make_arr()`. M4 `f72_const_var_from_selection`.
623. **A const item as a trait's const argument of an impl header** (`prep/anon.rs`, `walk_trait_args`,
    `const_item_value`): its value when its initializer is integer literals (`impl Print<L>`), else
    `[UNEVAL, item, 0, CONST_ITEM]`. Not done: `impl Print<{ L }>`. M4 `f73_const_item_in_impl_trait_ref`.
624. **Unsizing to a `dyn` whose const arguments are still variables registers the object's trait** (`unsize_hint`):
    `bar(&true)` for `&dyn Traitor<N>`; the impl decides `N`. M4 `f74_dyn_const_args_from_impl`.
625. **An object candidate decides the const variables of its goal** (`fire.rs`, `bind_consts`, `object_trait_ref`): a
    method of `dyn Foo<N>` takes `N` from the object type. M4 `f75_dyn_method_const_args`.
626. **A const argument written as an expression is typed by its parameter** (`gen_misc.rs`, `type_const_args`, as rule
    512): `f::<{ &[0x41, 0x41] }>()` coerces to `&'static [u8]`. M4 `f76_anon_const_arg_param_type`.
627. **Anonymous consts in the bounds of a return-position `impl Trait` and in a `dyn`'s bindings** (`prep/anon.rs`,
    `opaque_bound_consts`, `Rw::walk`): `-> impl Iterator<Item = [(); { .. }]>`, with the fn's identity arguments. Not
    done: items declared inside such a const. M4 `f79_anon_consts_in_impl_trait_bounds`.

### Autoref specialization, pin ergonomics, type ascription (640-642)

640. **Autoref specialization waits for the receiver** (`probe.rs`, `later_trait_fits`): in phase 0, when the only trait
    candidate at a probe position fits by an ambiguous evaluation and another fits a later position, the probe waits, as
    rule 465 (`assert!` under `generic_assert`: `TryCapturePrintable` against `TryCaptureGeneric`).
641. **Pin ergonomics** (`pin_ergonomics`; `lower_ty.rs`, `genr.rs`, `fire_basic.rs` `pin_coerce`, `probe.rs` mode 4):
    `&pin mut T` / `&pin const T` are `Pin<&mut T>` / `Pin<&T>`; coercions between a reference and its `Pin` unify the
    pointees with no adjustment (`Unpin` is not checked); a probe tries `Pin<&T>` for a `Pin<&mut T>` step (rustc's
    `ReborrowPin`); `prep/pin_sig.rs` wraps pinned references of signatures. Not done (`header_pin` fails the build):
    `&pin` in fields, aliases, generic arguments, fn pointer types, and `&pin mut self`.
642. **Type ascription** (`type_ascribe!(e, T)`; concorde-expand `builtins/types.rs`, `prep/flatten.rs`, `genr.rs`): an
    `E_PAREN` flagged `F_ASCRIBE` of type `T`, unified with `e`'s (rustc's `demand_eqtype`); a place stays one.

### Never scrutinees, pending-item scans, solver preferences (660-667)

660. **A `!` scrutinee is a diverging variable the patterns decide** (`fire_pat.rs`, `never_scrutinee`;
    `Chk::never_scrut`; rustc coerces a scrutinee to a fresh variable): a top-level non-binding pattern matched against
    `!` is checked against one diverging variable per scrutinee (`for _ in match return () { () => Some(0) } {}`). Not
    with an explicit `ref` binding, nor for a nested `!`. Lowering a `match` on `!` traps before the arms; not done:
    lowering `let () = return;`. M4 `f65_uninhabited_casts_floats`.
661. **A trait's const named through the trait in a pattern infers `Self`** (`fire_pat.rs`, `use_item`): `Zero::ZERO` as
    a pattern is `<?S as Zero>::ZERO`, `?S` decided by the matched type. M4 `f69_lub_arrays_promotion`.
662. **The `_` of an array type's length is a `usize`** (`lower_ty.rs`, `TY_ARRAY`). M4 `f72_const_var_from_selection`.
663. **Scans of one body's pending items read that body's list** (`Chk::by_body`, `body_item`; the list is never
    compacted): `proj_decides`, `arm_sources`, `expected_of`, expected pointee inputs. **The parts a parent pattern
    relates get no item** (`gen_pat.rs`): struct pattern fields and paths never fired.
664. Solver: **a rigid projection through a reference** (`&'a I1: IntoIterator<Item = E1>`): (a) a clause whose self
    type has another head no longer fits a goal whose self type is a projection rooted at a type parameter through
    references (`assemble.rs`; `env.rs`, `rooted_at_param_ref`); (b) an exactly fitting projection clause wins over one
    fitting through an assumed equality (`step_proj.rs`). Rustc normalizes the param env instead. M4
    `f80_never_scrutinee_and_ref_item_bounds`.
665. **Error messages print a closure as `{closure}`** (`errors.rs`, `anon_closures`): its stand-in def's number depends
    on the worker's history, so messages differed between runs.
666. Solver: **a global where-clause loses to an impl** (`assemble.rs`; rustc's `candidate_preference`): one with no
    parameter, variable, projection, opaque or error in its arguments (`where u16: KnownLayout`); an opaque type's
    bounds still beat blanket impls, and a global bound with an associated-type binding stays (`trivial_bounds`).
667. **A pointer cast whose target pointee is unknown only in part takes the source's** (`fire_cast`): in phase 2 a
    source whose pointee fits the target's (`fits`) unifies them; a cast waits in phase 0 while its operand is unknown
    and its target pointee holds a variable (`$v as *const Receiver<_> as *const u8`). M4 `f81_cast_pointee_holes`.

The strict checks cost about 3-4% of the check's CPU (measured 2026-12-13): rule 257's `Src: Tr` checks (about 5,200
more root goals) and the waits of rules 507, 660 and `CoerceMany`.

### Open impl parameters, `?` in closures, opaque envs (700-705)

700. Solver: **an evaluation that leaves impl parameters open is ambiguous while the goal has inference variables**
    (`step_trait.rs`; `step_cand.rs`, `cand_answer`): `Ambig` with the candidate's bindings (rustc's ambiguous
    evaluation), not `Why::Unbound`, which a probe reads as "not applicable". M4 `f90_ambiguous_open_impl_params`.
701. **`?` waits for a closure's return type** (`fire_try`): a `Result` operand with an unknown error type, its target a
    variable, waits through phase 0, then meets the target's error type (rule 573). M4 `f90_try_in_closure_waits`.
702. **An opaque type's environment has its supertraits' bindings, and autoderef steps through its `Deref` bound**
    (concorde-ty `solve_cpu/opaque.rs`, `env_with_opaques`; `deref_step`): `&impl ByteSlice` with
    `trait ByteSlice: Deref<Target = [u8]>` has `b.len()`. M4 `f90_opaque_supertrait_binding`.
703. **An impl header's array length that names a const item** (`prep/anon.rs`, `len_item`, `item_value`):
    `[u8; OUT_LEN]` looks the name up among the values of the impl's module (not globs or preludes): its value, else
    `[UNEVAL, item, 0, CONST_ITEM]`; impls are rewritten first. M4 `f90_impl_header_const_len`.
704. **A reference coercion with an unknown source pointee waits through the first half of phase 1 too**
    (`fire_coerce`): closure bodies that waited for their return types decide them first; rule 569 then decides in order
    in the second half. M4 `f90_ref_coercion_after_closures`.
705. **A trait declared in a const's or static's body is in scope in the items beside it** (`prep/mod.rs`,
    `body_traits`): `const _: () = { trait T { .. } impl Display for E { .. } }`. M4 `f90_trait_in_const_body`.

### Expected inputs (720-723)

720. **A call's arguments coerce to the inputs its expected type gives** (`expect.rs`; rustc's
    `expected_inputs_for_expected_output`): the formal output is related to the expected type without binding anything
    (a scratch relation, rustc's rolled-back snapshot); each input holding a variable it binds becomes that argument's
    coercion target. An unsized expected input (`Box::new(x)` against `Box<dyn Tr>`, rustc's `rvalue_hint`) is only an
    expectation for an array argument's elements; a turbofish or receiver output that does not unify, or the body's own
    opaque return type, gives none. The expected type comes from a non-arm coercion site's target (`expect_at`), an
    expected `if` / `match` / block tail, an argument's expected input, and what parentheses, blocks, arms, arrays,
    tuples and borrows pass on; the body's queue is drained first (`drain_own`). `show(Box::new(5u32))` against
    `Box<dyn Display>` is `show::<Box<dyn Display>>`. M4 `f80_expected_inputs`.
721. **An impl header's array length through invisible groups evaluates** (`prep/anon.rs`, `literal_len`): an
    interpolated `expr` is read as a parenthesis by its token kind (`impl<T> Fill for [T; $n]`); the expander side is in
    `concorde-expand/EXPAND.md`. M4 `f91_impl_array_len_chains`, `f91_invisible_group_ends_expr`.
722. **A raw pointer constant pattern compares the pointer's word** (`concorde-lower` `pat.rs`): `Self::UNINIT` of type
    `*mut c_void` is a 64-bit compare. M4 `f91_pointer_const_pattern`.
723. **The header kernels read every argument of a shorthand path's trait ref** (`shaders/lower.metal`;
    `shaders/preds.metal`, `put_projection`; twin `concorde-ty` `shorthand.rs`): `<T as Tr<..>>::Name`, `P::Name`,
    `Self::Name` and `P: Tr<.., Name = X>` read each argument in place through the supertrait hops (fuel sites
    `PROJ_ENV`, `PROJ_ARGS`, `PROJ_BACK`, `PRED_PROJ_ARGS`), not into arrays of 16; a row has room for the item trait's
    ref (`shorthand_pad`, `assoc.metal`); a projection bound wider than a row (`LK`, 32) fails the stage (`WIDE_PROJ`).
    `tests/shorthand.rs`. M4 `f91_twenty_argument_trait_refs`.

### Header cycles, macro paths, header consts, opaque envs (740-757)

740. Solver: **an impl header match is no match when its bindings are cyclic through the impl's parameters**
    (`solve_cpu/unify.rs`, `header_cycle`, from `match_impl`; rustc's occurs check): a depth-first search over the
    variables and parameters the bindings name (`pbind`, `ivar`, `ipat`). Against `&?0: Mul<&?0>`,
    `impl<'a, T> Mul<T> for &'a Ratio<T>` gave `?0 = Ratio<T>`, `T = &?0`. M4 `f91_impl_header_cycle`.
741. Superseded: the same rule as 722 (one implementation).
742. **A false `#[cfg]` that an expression macro's expansion starts with removes the call** (concorde-expand
    `driver/defs.rs`, `cfg_target`), as rustc removes an optional expression. M4 `f91_cfg_in_expr_expansion`.
743. **A macro path through a `pub use .. as ..` of the crate it names** (concorde-expand `driver/scope.rs`,
    `resolve_path_in`, `path_crate`): `krate::`, `$crate::` paths see its renames. M10 `c14_macro_path_reexport`.
744. **Const arguments of item types that are integer arithmetic over sizes of primitive types are values**
    (`prep/anon.rs`, `literal_len`, `fold_prim_layout`): `{ size_of::<u16>() }` (or `align_of`, through `mem::` paths)
    is the target's size, in impl headers and other item types, like other literal arithmetic. M4
    `f91_impl_header_size_of`.
745. Solver: **opaque environments are made over the canonical goal, and a child goal canonicalized anew gets its own**
    (`solve_cpu/opaque.rs`, `env_with_opaques`, `child_env`; `solver.rs`, `root_goal`): an opaque's bounds with
    inference variables use the canonical arguments (`open_envs`).
746. **An import whose whole path names a module** (concorde-resolve `shaders/imports.metal`, `cpu/imports.rs`,
    `process_import`): `use crate as name;`, `use super as name;`, `use crate::{self as name}` bind the module.
    `tests/cpu_vs_gpu.rs` `imports_naming_modules`. M4 `f91_use_module_itself`.
747. **A `macro_rules!` defined in a block is visible in that block only** (concorde-expand `driver/scope.rs`,
    `scope_boundary`). M4 `f91_block_macro_scope`.
748. **A `dyn` binding of a supertrait with parameters of its own decides the source's projection** (`unsize_hint`):
    `&mut impl FnMut(&str) -> Option<O>` as `&mut dyn FnMut(&str) -> Option<T>` registers
    `<Src as FnOnce<(&str,)>>::Output == Option<T>`. M4 `f91_unsize_opaque_fn_output`, `f91_opaque_env_canonical`.
749. **`<P>::Name` in an item's type is the projection through the bound that has the item** (`prep/anon.rs`,
    `qself_shorthand`, `trait_item`): the first bound of `P` (a type parameter or `Self`) in the def's and its generics
    parents' where-clauses whose trait or a supertrait has `Name`. M4 `f91_qself_shorthand_in_items`.
750. Solver: **a projection whose self type is an alias rooted at a variable is undecided** (`step_proj.rs`,
    `step_norm`, `infer_rooted`): `<<?P as Deref>::Target as Future>::Output`. M4 `f91_projection_on_open_alias`.
751. **`Pin<Box<[T; N]>>` coerces to `Pin<Box<[T]>>`, and a pinned source waits for a target an earlier argument
    decides** (`pin_unsize`, `fire_coerce`): `mem::replace(elems, Box::pin([]))`. M4 `f91_pin_box_slice_unsize`.
752. **A macro path into a crate is its own macro, then what its `use`s bring in, then a dependency's exported macro**
    (concorde-expand `driver/scope.rs`, `resolve_direct`): `futures::join!`. M10 `c15_macro_reexport_before_deps`.
753. **A header path with a leading `::` names an extern crate** (concorde-resolve `shaders/paths.metal`, `res_paths`;
    `cpu/paths.rs`; `twin/steps.rs`): `::core::fmt::Formatter` beside a module named `core`. `tests/cpu_vs_gpu.rs`
    `global_header_paths`. M4 `f91_global_path_in_signature`.
754. Superseded: the same rule as 506 (`$x:pat` is `pat_param` in edition-2015 and 2018 crates; 506's version is kept).
755. **`m!(..);` gives its expansion's last statement the semicolon, through nested statement macros**
    (`prep/flatten.rs`, `semi_last`; extends 246, rustc's `MacStmtStyle::Semicolon`). M4 `f91_pat_param_and_stmt_semi`.
756. **A macro path through an `extern crate .. as alias`, and resolution with a bound** (concorde-expand
    `driver/scope.rs`, `extern_alias`, `resolve_path_in`): `_serde::..!` after `extern crate serde as _serde;` is
    serde's; a resolution visits each `use` leaf once, at most 256.
757. **An inherent impl whose header the post-pass completes is no error impl** (`prep/anon.rs`): rule 744's value
    clears its `ERROR` flag, so `errors::of_headers` accepts it. M4 `f91_impl_header_size_of`.

### Expected positions and partial captures (780-784)

The differential fuzzer (`crates/concorde-driver/tools/fuzz/`, `docs/LOWER.md` "Differential fuzzing") checks these.

780. **The operand of a borrow has the borrow's expected referent as its expected type, when that is sized**
    (`expect_late.rs`, `ref_operand_expects`; `fire_coerce`; rustc's `check_expr_addr_of`, `rvalue_hint`): a block, `if` or
    `match` under `&` / `&mut` is marked (`Chk::ref_expect`); its tail or arms wait in phase 0 when they could coerce
    (`c = 1`, `arm_of_ref_operand`); a borrow coercing to `&Y` with `Y` known and no slice, `str`, `dyn` or parameter
    gives the operand `Y` first (`borrow_of_ref_operand`): `h(&mut { Box::new(D(1)) })`. M4
    `f91_borrow_operand_expected`.
781. **An `if` / `match` / block in an expected position takes the position's type before its arms decide it**
    (`genr_ctl.rs`, `gen_block`, `gen_if`, `gen_match`; `expect_late.rs`, `expected_node`; rustc's `ExpectHasType`): an
    argument, field value, array or tuple element, assignment value. A block's tail is a `c = 7` site; tails and arms
    that could unsize wait in phase 0; the site the node meets unifies its type with a known target first.
    `f(if c { Box::new(D(1)) } else { Box::new(S("x")) })` against `Box<dyn Debug>`. M4 `f91_arms_expected_type`.
782. **A call in an expected position coerces an argument to the input its expected output gives** (`fire_call.rs`,
    `call_args`, `c = 8`; `expect_late.rs`, `arg_of_expected_call`, `release_expected_call`; rustc's
    `expected_inputs_for_expected_output`): an argument whose input is an output variable `?T` (`Some(x)`,
    `Box::new(x)`) waits through phase 0 and the first half of phase 1, when it could unsize, for the output to meet its
    expected type (`h(gid(Some(gbox(D(5)))))` against `Option<Box<dyn Tr>>`); a site that decides nothing of `?T`
    releases the call; a source already pointing at something unsized decides at once (`points_to_unsized`). An input
    `&?T` whose `?T` is the output (rule 602's `c = 5`) marks the call too: `Box::new(Clone::clone(&boxed))` into a
    `Box<f64>` clones the `f64`. M4 `f91_call_expected_inputs`, `f91_clone_through_box_expected`.
783. **An assignment's value waits through the first half of phase 1 too** (`genr.rs`, `c = 9`; rustc checks earlier
    statements first): an array element deciding the place in phase 1 comes first. M4 `f91_assign_waits_for_earlier`.
784. **A `let` in a closure reads nothing of its initializer's place beyond what its bindings take** (`capture_expr.rs`;
    rustc's `walk_local`): `let (_, b) = v;` captures `v.1` only; a `let`-`else` still reads. Lowering binds such a
    `let` through the captures of the parts (`pat_bind.rs`, `bind_captured`, `Origin::Captured`). M7
    `d38_closure_let_partial_captures`, M4 `f91_closure_uncaptured_scrutinee`.

### Fuzzer false positives: expectations that never come (1040-1059)

Programs rustc accepts that strict checking rejected (the differential fuzzer, `tools/fuzz`). Most were a wait for an
expected type that rustc never has, so the decision fell to the second phase, where sites decide in item order.

1040. **A call released by an unsizing site releases what waited through it** (`expect_late.rs`, `release_expected_call`,
    `release_expected`; rustc's `rvalue_hint`): when rule 782's call meets a site that decides nothing of its `?T` (an
    unsizing to `Box<dyn Tr>`; through a closure body's or block's tail), the expected nodes whose expectation would
    have come only through it decide too: its arguments whose target is a variable its output holds (or a reference to
    one, `c = 5`), and in turn their arguments, a block's tail (`c = 7` waits only while its block is expected,
    `tail_of_expected_block`), an `if`'s or `match`'s arms, a borrow's operand. `Box::new(Clone::clone(&v[0]))`
    against `Box<dyn Tr>` expects nothing of the `clone`, so `&v[0]` makes `Self` the `String`; waiting for the box's
    expected output made it `dyn Tr`. M4 `f92_unsized_expected_input`.
1041. **A reference coerces by unifying the whole referent at each autoderef step** (`fire_basic.rs`, `coerce_ref_ref`,
    `deref_fits`; rustc's `coerce_borrowed_pointer`): a step whose head matches the target's but whose referent does
    not fit (`fits`) derefs on when a later step fits. `&mut v` with `v: Box<Box<D>>` as `&mut Box<D>` derefs once;
    `Box<D>` met `D`. M4 `f92_ref_deref_whole_referent`.
1042. **What has no expectation passes none on** (`expect.rs`, `surely_unexpected`): through a plain block's tail, an
    `if`'s branches, a `match` arm's body, a tuple's elements and an array's first element (a later one has the type the
    earlier ones decided), an array under a `let` without a type has elements that meet as arms do (`c = 4`, rule
    460) instead of waiting for an expected element type (`c = 1`). `let [b] = if c { [Box::new(E::A)] } else { .. };`
    then `h(b)` against `Box<dyn Tr>`: the elements waited, and `h`'s coercion decided `b` first. M4
    `f92_unexpected_arms_elements`.
1043. **A closure with a return type checks a plain block body against it** (`closure.rs`): the block has the return
    type and its tail coerces to it, as a fn body's (rustc checks the body against the declared return type), so a
    `match` or `if` tail's arms each coerce to it. `|| -> Box<dyn Tr> { match k { 0 => Box::new(a), _ => gbox(b) } }`:
    the body's coercion waited for the `match`'s type and the arms for the body's, and they met by unification in the
    second phase. M4 `f92_closure_ret_body_expected`.
1044. Superseded by rule 1046 (a closure's body released as soon as its `Fn*` bound normalized decided before earlier
    expressions that rustc checks first: `Some(gpick(c, a as Box<dyn Tr>, b)).get_or_insert_with(|| gbox(D(1)))`).
1045. **An argument no earlier argument and no expected output decides is typed by its own tail or arms**
    (`fire_basic.rs`, `coerce_unknown_source`; `expect_late.rs`, `is_call_arg`): an expected block, `if` or `match` (rule
    781) given as an argument whose target is a still unknown variable at a plain site (`c = 0`) is released
    (`release_expected`), as rustc checks it against that variable. `gapply({ let t = Box::new(x); t }, |v| v)` waited
    for a type only it gives. M4 `f92_closure_ret_from_bound`.
1046. **At the first phase's fixpoint, each body's earliest site waiting for an expected type decides** (`round.rs`;
    `expect_late.rs`, `release_first_waits`): rustc checks expressions in order, each with the expectation it has then,
    so the first whose expectation is still open is checked without one. A tail or arm of an expected block, `if` or
    `match` (`c = 7`, `4`) and an argument of an expected call (`c = 5`, `6`, `8`) release the node they wait through
    (`release_expected`); an array element (`c = 1`) meets the others as arms do (`c = 4`); a closure's body and other
    `c = 1` sites decide by their source (`c = 0`). The rounds run again, at most 64 times, before phase 1. On std
    hello 276 sites in about 250 bodies; the oracle unchanged. `gapply(x, |v| v)` (the body's `Fn*` output is the
    caller's unknown `R`), `gid([Box::new(a), ..])` under a `let` pattern, `Some(gpick(c, a as Box<dyn Tr>, b))`
    before a closure whose body that type is expected for. M4 `f92_first_wait_released`, `f92_closure_ret_from_bound`.
1047. **A `loop` in an expected position passes the position's type on to its `break` values** (`genr.rs`, `E_LOOP`;
    `expect.rs`, `expectation_of`; rustc's `check_expr_break`): a loop with a `break` in an expected position is an
    expected node (rule 781), its `break` values wait for its type when they could unsize (`arm_of_ref_operand`), and
    a `break` value's expectation is the loop's or labeled block's (rule 720 reads it): in `let v: Box<Box<dyn Tr>> =
    match k { .., _ => loop { break Box::new(gbox(D(26))); } }` the inner box unsizes; the value decided the loop's type
    `Box<Box<D>>`, whose coercion to `Box<Box<dyn Tr>>` was taken for an unsizing lowering rejects. M4
    `f92_loop_break_expected`.
1048. **An input is in the output through bindings, and a call of rule 782 meets its target through its own type**
    (`expect_late.rs`, `input_in_output`; `fire_basic.rs`, `coerce_unknown_source`): the output may hold a variable
    bound to the input's `?T` (it read the output without following bindings, so most rule 782 calls were missed:
    `gunbox(Box::new(gid(Box::new(gbox(483u32)))))` against `Box<Box<dyn Tr>>` made the inner `T` a `Box<u32>`). A
    call in an expected position whose site fires before its own item waits for that item; then a type that is still
    the output variable (`gid(x)`) takes the target, as rustc's expected input, while `Box::new`'s `Box<?T>` meets an
    unsizing site that releases it (`show(Box::new('r'))` against `Box<dyn Display>`). M4 `f92_expected_output_chain`.
1049. **A deref coercion whose source derefs to a type not known yet waits** (`fire_basic.rs`, `coerce_ref_ref`): in
    phase 0 and the first half of phase 1 a deref step that reaches an unresolved variable returns `Wait` (rustc has
    checked the statement that made the source first). `let mut g = guard(dst.as_bytes_mut(), ..); fill(&mut g)`
    with `ScopeGuard<T, F>: DerefMut<Target = T>` made `T` the target's `[u8]`, not the `&mut [u8]` (encoding_rs). M4
    `f92_deref_coercion_waits`.
1050. **The body of a closure given as an argument that ends in a call is in an expected position** (`expect.rs`,
    `in_expected_position`, `ends_in_call`; `expect_late.rs`, `release_first_waits`): its `Fn*` bound gives the return
    type rustc checks it against before the body, so rule 782 holds the call's arguments for it:
    `OnceBox::get_or_init(|| Box::new(Box::new(src)))` with `F: FnOnce() -> Box<T>`, `T = Box<dyn RandomSource>`,
    unsizes the inner box (ahash). Tuple and array bodies stay as they were (their elements would coerce to the
    bound's unknown output). Rule 1046 releasing a closure's body also releases what waited through it. M4
    `f92_closure_body_expected`.

## T5: const eval

Array lengths, const generic arguments, enum discriminants that need it, consts and inline `const { .. }` blocks are
evaluated at compile time (`concorde-lower` `ceval.rs`, `LOWER.md`, "lower3"): the initializer is lowered with the
ordinary lowering into a scratch module and run by the IR interpreter (`interp.rs`), lazily lowering what it calls;
`const_eval_select` takes its const arm there, `const_allocate` allocates on a const heap, `ptr_guaranteed_cmp` answers
as rustc's evaluator. The value comes back with its pointers (`CVal`) and is placed as data where it is used. A static's
value is evaluated the same way and placed in its room as data (`LOWER.md`, "lower4"); only a static whose evaluation
fails has its initializer run before `main`.

## Layout (feeds concorde-mir)

Layouts are computed per concrete type with rustc's algorithm: field reordering for `repr(Rust)`, niche filling
(`Option<&T>`, `Option<NonZero*>`), and `repr(C)`/`repr(transparent)`/`repr(u8)`/`repr(align)`/`repr(packed)`. Programs
and std observe `size_of`/`align_of` and rely on documented layout guarantees, so we match rustc exactly. Oracle: a
layout dump to be added to concorde-oracle.

## Build order

1. Interner, T1 collection, T2 index, compared against `--sigs` on core/alloc/std.
2. The T3 solver on goals harvested from the oracle's method callees, so selection is checked in isolation.
3. A T4 prototype on a body subset (paths, calls, literals, method calls, fields, operators), measuring fidelity and
   round count. Then extend construct by construct.
4. T5 and layout, driven by what lowering needs for the first end-to-end programs.
