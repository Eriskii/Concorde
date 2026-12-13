# concorde-check: body type checking in parallel rounds (T4)

`docs/TYPES.md` "T4" is the design and holds the numbered rules the code cites. The build path is the CPU checker:
bodies prepared from the front's world (`prep/`), checked in chunks on worker threads (`exec`, `typed_run`), the typed
results merged into the caller's interner (`merge`) and handed to lowering (`session`). The only GPU work on that path
is the front's (parse, expand, resolve, collect) and the batched body parse of preparation. The GPU checker (`gpu/`,
`CONCORDE_CHECK_GPU=1`) and the GPU-first prototype (`gpu2/`) are off the build path by default.

## Layout

| module | role |
| --- | --- |
| `prep/` | the tables and the prepared bodies. `bodies` (the batch: parse + expand, flatten, resolve), `flatten` (the expander's body arena with macro expansions spliced in -> flat `Body`; cfg-removed nodes left out; `Body::old` is the expander node of each node; statements an attribute macro or derive on an item in a body made, in the item's place or after it; a `field_of!` stays a `TY_MACRO` with its field path in `payload` / `litval`), `preflat` (every body flattened beside the front's last stages), `records` (the front's GPU body path records onto the flat bodies), `locals` (scopes) and batched `Resolved::query` (bodies without records), `facts_build` (fields, variants, params, methods by name, traits in scope), `synth` (argument-position `impl Trait` as synthetic type parameters, return-position `impl Trait` as an opaque type), `deleg` / `deleg_body` (fn delegation, rules 180-188), `for_await` (rule 189), `anon`, `tait`, `pin_sig`. Produces `Prepared` (owned data). |
| `ast`, `facts` | the flat body (`kind / flags / payload / size / parent / span / res / rest / lit`) and the owned tables. |
| `cx` | `Chk`: one **wave** = flat per-node arrays over all bodies of a chunk (`ty`, `pexp`, `bm`, targets), the variable table, the pending items (`Chk::push`), the solver; the coercion site codes (`cm`). |
| `infer` | the variable table, union-find by min id with path compression, structural decomposition into `eqs`, counters. |
| `genr*`, `gen_pat`, `gen_misc`, `closure`, `coroutine` | constraint generation per node (reads the node's children only). |
| `expect` | expectations: where a node's expected type comes from, a call's expected inputs (rule 720) and the waits for an expected type that comes later (rules 780-782); see its module doc. |
| `fire*`, `probe`, `sig`, `lub`, `unsize` | pending items: calls, methods (autoderef probe: inherent, then traits in scope, evaluated with the CPU solver), fields, index, deref, operators, coercion sites (`fire_coerce` by case), the arms' least upper bound (`CoerceMany`), casts, `?`, patterns, obligations and projections. |
| `round` | setup, rounds, fallback phases. `exec` runs chunks on worker threads (`run`: printed results for the oracle; `run_typed`: typed bodies for lowering). |
| `typed`, `typed_run` | the typed results (`TypedBody`) and the build path's check with the import beside the workers. |
| `merge` | moves typed results between interner copies (a chunk's new types exported as a delta, the deltas imported in chunk order). |
| `remap` | typed bodies from another world's interner: the macro host's world that a program's world extends (concorde-driver `pm/share.rs`). The worlds share nodes and defs, not type ids; `Remap` spells the host's types in the program's interner (id order, one thread) with the host's opaque types and closures mapped (`DefMap`), and rewrites bodies by lookups only (`body_mapped`, on threads). |
| `capture*` | closure capture analysis and kind inference after the rounds: `capture_place` (places, printing), `capture_use` / `capture_expr` / `capture_pat` (rustc's `ExprUseVisitor`), `capture` (restriction, minimization, kinds). |
| `qpath`, `lower_ty`, `lower_dyn`, `opaque_body`, `binder_body` | `<T as Tr>::f` / `T::Assoc` paths, types written in bodies, `dyn Trait<..>`, the hidden type of `-> impl Trait` in its defining body, higher-ranked binders. |
| `errors` | type errors per body (`docs/TYPES.md` rules 240-259, 500-519, 660-679): failed unifications by origin node (`Infer::eq_org`, `Infer::fails`), give-ups at items (`Chk::type_err`), items undecided after the last phase; printed into `TypedBody::errors`. A failed unification with `!` on one side is a never-to-any coercion, not an error. The groups that are off by default carry `ek::LENIENT` (`Chk::type_err_off`): listed, never making a body unclean (rule 500). |
| `result`, `oracle`, `compare`, `compare_closure` | printing in the oracle's syntax, the `--typeck` parser, the per-construct report with SEMANTIC / non-semantic tags. |
| `gpu` | the GPU checker: the item rules as kernels in lockstep rounds with the CPU (`gpu::lockstep`), their twins, the GPU-resident round's pieces (`resident`, `punify`) and the param envs built ahead (`gpu::env`, on the build path). Its module doc lists the modules. |
| `gpu2` | the GPU-first checker's core operations as whole-build passes (`docs/GPU-FIRST.md`): bulk interning, method probing as a join, their twins and kernels, the real-build workloads (`CONCORDE_GPU2_DUMP`). |

## Rounds

1. `gen_all`: variable `n` for node `n` (patterns also get an expected-type variable); every node emits equalities and
   pending items.
2. A round: `drain` equalities, then every live item is tried against the **snapshot** (items only push equalities and
   new items, applied at the end of the round, so order inside a round does not matter).
3. Until nothing fires. Then phase 1 (coercion sites with unknown source and target become unification, patterns
   without a known type stop waiting), integer / float fallback (`i32` / `f64`) and the never-type fallback, phase 2
   (remaining items may report errors).

Recorded per wave (`WaveStats`): rounds, live items at the start of each round and how many fired, items created and
still stuck per kind, unify steps / passes / longest pass / longest variable chain, solver calls, budget overflow.
Budgets: 400 rounds, 50 M unify steps per drain; an overflow sets `budget_overflow` (reported, never silent).

## Decisions (semantic equivalence is the criterion, not rustc's internals)

* A body's results never depend on the other bodies of its chunk (rustc checks every body on its own): queued
  equalities carry their body, `unify_now` and the coercion-site drain apply only their own body's (`Infer::drain_own`),
  and the export numbers leftover variables and closures per body (`docs/TYPES.md` rules 31-35). Chunk sizes are a
  performance choice only (`CONCORDE_CHECK_CHUNK=nodes,bodies` in the driver).
* A call with an expected type checks its arguments against the inputs that type gives (`expect.rs`, rule 720): the
  expected type is a coercion site's target, passed on through parentheses, block tails, `if` / `match` arms, array and
  tuple elements and borrows, as rustc's `Expectation`; the argument's coercion targets the expected input, so the
  callee's parameters are what the coerced argument makes them (`show(Box::new(5u32))` against `Box<dyn Display>` is
  `show::<Box<dyn Display>>`), and an unsized expected input (`Box::new(x)` against `Box<dyn Tr>`) is no target. When
  the expected type comes later than the call, the arguments wait for it (rules 780-782).
* Coercion at a site: the source decides. Source unknown and target a scalar / tuple / array / slice: unify. Source and
  target unknown: wait, then unify in phase 1. Target unknown, source known: unify (rustc does the same). Reference
  targets with unknown source wait (deref coercion, unsize).
* `if` / `match` arms and array elements are coercion sites to the node's variable; arms that could coerce meet in
  rustc's `CoerceMany` order (`lub.rs`; rules 327, 334: `if c { &s() } else { "" }` is `&str`), fn items and closures as
  a fn pointer.
* Diverging type variables (targets of a never-to-any coercion that were unknown then) still unknown at the integer
  fallback become `()`, or `!` in a body of edition 2024, like rustc's fallback (rule 320). A `match` / `let` scrutinee
  of type `!` is one too, for its top-level patterns that are not bindings, which decide it (`fire_pat`,
  `never_scrutinee`; rule 660).
* Operators: builtin when both sides are scalars (class variables count), otherwise the trait path with a fresh `Rhs`
  variable that the selection binds; an unresolved general variable on either side waits (rustc has checked both
  operands by then). An operator whose trait has several impls keeps its obligation registered with the right
  operand's type (`&u32 * {integer}` selects `Mul<u32>`).
* A method probe that finds several impls for a receiver with unknowns waits instead of taking the first. Method calls
  and indexing wait (phase 0) while the receiver's autoderef chain ends in an unknown type, as rustc's
  `structurally_resolve_type` would have resolved it first.
* Closures: signature deduction is not a separate step: the closure's variables are bound by the `Fn*` obligations and
  projections on its type once it meets the parameter that names them (an `Fn*` obligation on a closure is evaluated
  with its nested argument-tuple equality; a closure unsized to `dyn Fn(A) -> R` binds them through
  `closure: Unsize<dyn ..>`). The kind is the most restrictive `Fn*` obligation on the closure's type (`cl_expected`),
  else inferred from the captures. The body of a closure without a return annotation is a coercion site to the return
  variable that waits in phase 0 when the body's type could coerce (a pointer, a fn item or closure, a box), so
  `|buf| slot.insert(..)` against `-> &mut dyn Write` unsizes as with rustc's expected signature.
* Capture analysis (`capture*`, edition 2021+ disjoint fields) runs per closure, inner closures first, on final types:
  the use visitor records `(place, kind)` events (copy and shared borrow = `ref`, mutation / `&mut` = `ref_mut`, move =
  `value`, a `&mut` dereference dropped by truncation turns `ref_mut` into `ref_unique`); events are restricted (raw
  pointers, unions, indexing), optimized (tails behind a shared reference), the kind is read off them, `move` /
  by-value / `Drop` truncations are applied and the places reduced to the minimal set. The checker records what the
  visitor needs: reborrows at reference coercion sites and on by-value reference receivers, autoderef steps on the base
  of fields and indexing, never-to-any. Overloaded `Deref` / `Index` borrows are decided by the visitor from types and
  the mutability context.
* Items declared in bodies get their `DefId`s and paths from the front (`Options::bodies`). Generics and where-clauses
  are inherited only up to a module or a body owner (`World::generics_parent`). Traits declared in a body are in scope
  for its methods and those of the items nested in it (`Facts::body_traits`); those a block's `use`s import only in
  that block (`Facts::block_traits`, `Body::block_traits`, read by `traits_for(body, node)`) and in its items; an impl
  declared in a body whose trait is declared there too gets its trait (`World::fix_body_impls`); a value path naming an
  item of an `extern` block in the body, and a path a `macro` (2.0) wrote that resolves only at the macro's definition
  (def-site hygiene: `const_eval_select(..)` inside `const_eval_select!`), are resolved in preparation
  (`prep::bodies::def_site_paths`).
* Anonymous consts of fn signatures (`[u8; size_of::<Self>()]`, `Facts::sig_consts`) are prepared and checked as one
  wave after the bodies (`prep::prepare_sig_consts`, `session::check_sig_consts_on`, keyed by `(fn, ARRAY_LEN node)`).
* Ambiguous evaluations still bind: an `EVAL` answer that is `Ambig` (one candidate selected, a nested obligation
  undecided) carries the bindings of its header and of the nested obligations that held; the checker applies them
  (`solve_trait`), and so does a candidate's nested obligation (`step_cand`, at most 4 passes). This is rustc's
  fulfillment making progress: `[_; 6]: Index<Range<{integer}>>` binds the integer to `usize`.
* Const generics: a callee's const parameters get const inference variables (`[ck::INFER, var]`, bound through
  unification like type variables; unbound ones fall back to the error const after the last phase). A const argument
  written in a path replaces the variable. Array lengths that name a const item are `[UNEVAL, def, 0, 1]`; other repeat
  counts and const arguments that are expressions are anonymous consts of the body (`[UNEVAL, owner, 0, 2 | node << 2]`),
  all evaluated by lowering. `_` there is a const variable, and a slice pattern of fixed length decides an open array
  length (rules 560, 622). The solver treats the checker's const variables like errors (not canonicalized), except that
  an impl's const parameter they bound takes a concrete const met later in the header (`bind_consts`, rule 621); its
  own fresh variables for an impl's const parameters are `[INFER, v, LOCAL, 0]`, bound in the candidate's table.
* `try { value }` blocks: the block has type `R` with `R: Try<Output = value's type>`. Tuples checked against an
  expected type (`return`, coerced tails, annotated `let`) make their elements coercion sites (`(s, &[], &[])` against
  `(&[T], &[U], &[T])`).
* Item bounds: the solver's environment is elaborated with the item bounds of the associated types of every trait
  clause (`<I as IntoIterator>::IntoIter: Iterator<Item = ..>`); opaque types get an environment extended with their
  bounds. A goal on a projection rooted at a parameter is not fitted by a clause about another type head, and an exactly
  fitting projection clause wins (rule 664).
* Flattening decodes literals (`Body::lits`, `litval`), drops `assert_unsafe_precondition!` (UB checks are off), and
  types byte strings `&[u8; N]`. Labels are hygienic (`flatten.rs`, `label_hygiene`): a `break` / `continue` label is
  matched to the innermost enclosing label of the same name and syntax context (else of the same name), and labels a
  macro expansion declares get payloads of their own (`0xC000_0000 | node`) that their uses share.

## Not done / known gaps

Const generics beyond the above (const expressions are compared unevaluated; generic const expressions; a const
variable of a goal that only a nested obligation or a projection decides, rule 621), `T: Trait<Assoc: Bound>` as an
assoc-type bound in a where-clause on a path, `async gen` blocks, `builtin #`, glob imports in blocks, hygiene of
locals, captures of `use ||` closures (`ByUse`) and of `#[repr(packed)]` fields, the reborrow adjustment of block /
`if` tails, `impl Trait` printed like rustc (`impl FnMut(A) -> B`; ours prints `impl Trait`), nested return-position
`impl Trait` (argument position: rule 564), drop-related adjustments, dyn upcasting, the binder signatures of fn items'
late-bound regions and of closures (rules 441-444: fn pointer and trait object types have theirs), `do yeet` inside a
`try` block.

Judged leniently (rule 500: listed, not failing the build): bodies whose types meet a construct the header lowering
left unsupported (nested `impl Trait`, `impl Trait` type aliases, defaults with const parameters), bodies made by fn
delegation, a trait alias's where-clauses (rule 501), `ref_pat_eat_one_layer_2024` reference patterns (rule 502), and
the groups of rules 253-254.

Parallelism is across chunks (one wave per worker, its own solver and interner copy, which shares the base's hash
maps: `concorde-ty` FORMAT.md, "T3"); within a round the firing is sequential because the solver and interner are
single-threaded.

## Batch API for the driver (`prep::prepare_batch`, `exec::run_typed`, `merge`, `session`)

The driver checks every body of every crate the program links (`docs/ARCHITECTURE.md`, "Compile everything"), one
batch per stage:

* `prep::prepare_world(world, dump, strips)` builds the tables once (facts, solver world, interner) and fills
  `scope_traits` for every module with a fn. `prep::BodySrc` (built once) finds a fn's arena node by token.
* `prep::prepare_batch(expander, refs, dump, src, facts, sworld, defs, threads)` (`prep/bodies.rs`) prepares the bodies
  of any fns, assoc fns, `const`s, assoc consts and `static`s by `DefId` (a const initializer is wrapped as
  `fn() -> T { init }`). A front run with `Options::bodies` (the driver's default) has parsed and expanded them already;
  otherwise the expander stages every body's tokens (`stage_bodies`), one GPU call parses them all
  (`syntax_glue::GpuSyn` over `concorde_syntax::frags`; `CONCORDE_BODY_PARSE=cpu` uses the byte-identical CPU parser),
  `attach_bodies` links them in and `expand_in_bodies` expands their macro calls. Flattening runs on worker threads,
  and paths come from the front's GPU body resolver (`World::bodies`; `records::apply` maps each record's arena node
  through `World::merged_old` and `Body::old` to the flat node). A body without records (none on the std graph) goes
  through the locals walk on worker threads and two batched query sets on the GPU (`Resolved::query`, at most
  `QUERY_CHUNK` queries per command buffer). It returns the bodies, per def with a body that was not prepared the
  reason (`prep::why`), and counts (parsed, macro calls, failed expansions, queries, unresolved paths, ms per step).
  The oracle path `prep::prepare` wraps it.
* `exec::run_typed(facts, world, tcx, bodies, threads, max_nodes, max_bodies)` checks the bodies in chunks on worker
  threads (worker `w` takes chunks `w, w + threads, ..`: a solver's caches carry over between its chunks, so the
  assignment must not depend on timing), each worker with its own copy of the interner. After each chunk,
  `merge::Export` copies the types the results use that the shared prefix lacks into a self-contained delta; the deltas
  are imported into `tcx` in chunk order (`merge::Import`, so ids are deterministic) beside the workers, and the results
  rewritten in parallel. Closure stand-in defs are renumbered in the same order from `world.defs.len()`. Per body it
  also returns a `Verdict`: clean, unsupported (reason), type error (`errors.rs`: the first one's message), error type
  or inference variable left (first expression or pattern node kind); `TypedBody::errors` has each with its node, and
  the driver fails the build on the user crate's (rule 241). This is the seam a GPU checker replaces: prepared bodies
  in, typed bodies in the caller's interner out.
* `session::Session::fill(typed)` hands the results to lowering and closes the session; a def without a typed body is
  missing (`Session::ensure` records it; nothing is checked on demand). `TypedBody` per body: final node types as
  interner ids (projections normalized, closure types completed with their kind and upvar tuple), callees with
  arguments, adjustments plus the coercion target type (`coerce_to`), pattern peels and binding variables, closures
  with captures (root local, projections, kind, types). `-> impl Trait` bodies report the hidden type as `ret`.

## Running and checking

```
# oracle dumps (CPU): crates/concorde-oracle/mkstd.sh --check  (target/oracle/check-* of the main checkout)
O=/Users/eris/Documents/Programming/Projects/Concorde/target/oracle
cargo run --release -p concorde-check --example check -- --max-nodes 400 --limit 100000 --threads 8 \
    --oracle core=$O/check-core --oracle alloc=$O/check-alloc --oracle std=$O/check-std [--only SUBSTR --dump]
cargo run --release -p concorde-check --example check -- --oracle prog=DIR --prog path/to/prog.rs --max-nodes 100000
# the check example's other modes: --sweep (results independent of the chunks a solver saw), --per-body (one body
# per chunk), --envs (the param env table), --twin / --gpu / --lockstep (the GPU checker against the CPU)
CONCORDE_CHECK_ORACLE=$O/check-core cargo test --release -p concorde-check -- --test-threads=1
# the GPU tests also need CONCORDE_CHECK_GPU=1 (first runs with CONCORDE_GPU_MAX_MS=100)
# std hello's check alone, N runs per thread count, with a hash of every result (docs/SPEED.md, "How to measure")
CONCORDE_ENV_TABLE=first CONCORDE_CHECK_REPEAT=7,1,16 target/release/concorde build examples/hello_m3.rs -o <out>
```

Diagnostics (stderr):

* `ECHK_DEBUG=<topics>`: the checker's traces, a comma-separated list of `obl` (obligations and projections as they
  fire), `coerce` (coercion sites), `cap` (capture events), `stuck` (items still pending after the rounds), and any
  other word (`1`) for the general trace (generation, probes). `ECHK_BODY=<part of a def path>` limits them to the
  matching bodies.
* `CONCORDE_DUMP_BODY=<def path part>`: the matching bodies as prepared, with their resolutions.
* `CONCORDE_CHECK_PROF=1` (`=2` also times every `Tcx::mk` and `intern_list`): in-process spans and counters of the
  check (`gpu::prof`), ending with the cost per body node of each span and its calls per node (`Prof::per_node`).
* The oracle report of the check example: `ECHK_UNSUP` (every unsupported body), `ECHK_EX=N` (examples per mismatch
  category).
* Driver: `CONCORDE_TYPE_ERRORS=<file>` lists every type error of every crate (`lenient <kind>` for the groups that are
  off by default); `CONCORDE_STRICT_ALL=1` makes those errors too (rules 253-254, 500).

GPU checker switches (`gpu/`, all off by default): `CONCORDE_CHECK_GPU=1` (the item rules on the GPU, `gpu::lockstep`),
`CONCORDE_CHECK_GPU_VERIFY=1` (every record also computed by the twin and compared), `CONCORDE_CHECK_GPU_WINDOW=n`
(chunks per worker group, 12), `CONCORDE_CHECK_GPU_RESOLVE=1|2` (node types resolved on the GPU, `gpu::resolve`),
`CONCORDE_CHECK_GPU_TRACE=1`; on the CPU path the twins of the resident round's pieces: `ECHK_RESOLVE` /
`ECHK_RESOLVE_TWIN` (the resolve twin), `ECHK_DRAIN_TWIN` (the drain per body), `ECHK_DRAIN_GPU=N`,
`ECHK_DRAIN_GPU_ROUND=k`, `ECHK_DRAIN_GPU_FAST=1` (the drain lanes on the GPU), `ECHK_PAR_DRAIN` / `ECHK_PAR_CHECK`
(the drain as parallel unification, checked against the sequential one), `ECHK_PUNIFY_GPU=all|k` (it on the GPU),
`ECHK_CENSUS` (what a resident round must reproduce). `docs/TYPES.md` describes them.

## Seams outside this crate

`concorde-ty/src/solve_cpu/mod.rs`: `pub use assemble::simp_of`. `concorde-ty/src/solve_cpu/unify.rs`: an empty const
list is read as the error const instead of indexing it (header lowering leaves such consts).
