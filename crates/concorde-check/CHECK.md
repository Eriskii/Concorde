# concorde-check: T4, body type checking in parallel rounds (CPU-first prototype)

`docs/TYPES.md` "T4". Pure Rust, no kernels. The only GPU use is the existing front half (`concorde-front`: load, expand,
resolve, collect) that produces the world, and the batched path queries of body preparation; after preparation
everything else is CPU. Status: prototype, measured against `concorde-oracle --typeck` on core, alloc, std and some programs (numbers in the
final report of the task that built it; reproduce with the example below).

## Layout

| module | role |
| --- | --- |
| `prep/` | GPU-dependent seam. `bodies` (the batch: parse+expand, flatten, resolve), `flatten` (expander body arena with macro expansions spliced in -> flat `Body`, cfg-removed nodes left out, `Body::old` = the expander node of each node; the statements an attribute macro or custom derive on an item in a body made, in the item's place or after it; a `field_of!` stays a `TY_MACRO` with its field path in `payload`/`litval`, `lower_ty` makes the field representing type), `records` (the front's GPU body path records onto the flat bodies), `locals` (scopes) and batched `Resolved::query` (the old CPU path, for bodies without records), `facts_build` (fields, variants, params, methods by name, traits in scope), `ctor_sigs`. Produces `Prepared` (owned data). |
| `ast`, `facts` | the flat body (`kind/flags/payload/size/parent/span/res/rest/lit`) and the owned tables. |
| `cx` | `Chk`: one **wave** = flat per-node arrays over all bodies of a chunk (`ty`, `pexp`, `bm`, targets), the variable table, the pending list, the solver. |
| `infer` | global variable table, union-find by min id, structural decomposition into `eqs` (next pass), counters (steps, passes, max chain). |
| `genr*`, `gen_pat`, `gen_misc`, `closure` | constraint generation per node (reads the node's children only). |
| `expect` | a call's expected type and the argument types it expects (rustc's `expected_inputs_for_expected_output`: the formal output related to the expected type in a scratch relation, the argument coerced to the expected input, the formal input equated with it; `docs/TYPES.md` rule 720). |
| `fire*`, `probe`, `sig` | pending items: calls, methods (autoderef probe: inherent, then traits in scope, evaluated with the CPU solver), fields, index, deref, operators, coercion sites, casts, `?`, patterns, obligations and projections. |
| `round` | setup, rounds, fallback phases. `exec` runs chunks on worker threads (`run`: printed results for the oracle; `run_typed`: typed bodies for lowering). |
| `merge` | moves typed results between interner copies (export a chunk's new types as a delta, import deltas in chunk order). |
| `remap` | typed bodies from another world's interner: the macro host's world that a program's world extends (concorde-driver `pm/share.rs`). The worlds share nodes and defs but not type ids; `Remap` spells the host's types again in the program's interner (id order, one thread), with the host's opaque types and closures mapped (`DefMap`), and rewrites bodies with lookups only (`body_mapped`, on threads). |
| `capture*` | closure capture analysis and kind inference after the rounds (below). `capture_place` (places, printing), `capture_use` / `capture_expr` / `capture_pat` (rustc's `ExprUseVisitor`), `capture` (restriction, minimization, kinds). |
| `qpath`, `lower_dyn`, `opaque_body` | `<T as Tr>::f` / `T::Assoc` paths, `dyn Trait<..>` types in bodies, the hidden type of `-> impl Trait` inside its defining body. |
| `prep/synth` | CPU post-pass over the collected tables (the header kernels are untouched): argument-position `impl Trait` becomes synthetic type parameters with predicate rows, return-position `impl Trait` becomes an opaque type (a stand-in def with the bounds as predicate rows). |
| `prep/deleg`, `prep/deleg_body` | fn delegation (`reuse`): the delegated fns' signatures, generics and where-clauses after the other post-passes (`synth_deleg`), their bodies at preparation (`deleg_body`, `finish`); `docs/TYPES.md` rules 180-188 |
| `prep/for_await` | `for await` flattened into `into_async_iter`, a loop and an awaited `poll_fn` of `poll_next`, its well-known paths resolved by `resolve_flat` (rule 189) |
| `errors` | type errors per body (`docs/TYPES.md`, rules 240-259, 500-519, 660-679): failed unifications by origin node (`Infer::eq_org`, `Infer::fails`), give-ups at items (`Chk::type_err`), items undecided after the last phase; printed into `TypedBody::errors`. A failed unification with `!` on one side is a never-to-any coercion, not an error. Errors of the groups that are off by default carry `ek::LENIENT` (`Chk::type_err_off`, `Chk::lenient`; recorded only for `CONCORDE_TYPE_ERRORS`): listed, never making a body unclean (rule 500). |
| `gpu2` | the GPU-first checker's core operations as whole-build passes (docs/GPU-FIRST.md): bulk interning (`intern`), method probing as a join (`probe`), their twins, kernels and the real-build workloads (`dump`, `CONCORDE_GPU2_DUMP`); off the build path |
| `result`, `oracle`, `compare` | printing in the oracle's syntax, `--typeck` parser, per-construct report with SEMANTIC / non-semantic tags. |

## Rounds

1. `gen_all`: variable `n` for node `n` (patterns also get an expected-type variable); every node emits equalities and
   pending items. 2. A round: `drain` equalities, then every live item is tried against the **snapshot** (items only push
   equalities / new items; applied at the end of the round, so order inside a round does not matter). 3. Until nothing
   fires. Then phase 1 (coercion sites with unknown source and target become unification, patterns without a known type
   stop waiting), integer/float fallback (`i32`/`f64`) and the never-type fallback, phase 2 (remaining items may
   report errors).

Recorded per wave (`WaveStats`): rounds, live items at the start of each round and how many fired, items created and
still stuck per kind, unify steps / passes / longest pass / longest variable chain, solver calls, budget overflow.
Budgets: 400 rounds, 50 M unify steps per drain; an overflow sets `budget_overflow` (reported, never silent).

## Decisions (semantic equivalence is the criterion, not rustc's internals)

* A body's results never depend on the other bodies of its chunk (rustc checks every body on its own): queued
  equalities carry their body, `unify_now` and the coercion-site drain apply only their own body's (`Infer::drain_own`),
  and the export numbers leftover variables and closures per body (`docs/TYPES.md`, rules 31-35). Chunk sizes are a
  performance choice only (`CONCORDE_CHECK_CHUNK=nodes,bodies` in the driver).
* A call with an expected type checks its arguments against the inputs that type gives (`expect.rs`, rule 720): the
  expected type is a coercion site's target, passed on through parentheses, block tails, `if` / `match` arms, array and
  tuple elements and borrows, as rustc's `Expectation`; the argument's coercion targets the expected input, so the
  callee's parameters are what the coerced argument makes them (`show(Box::new(5u32))` against `Box<dyn Display>` is
  `show::<Box<dyn Display>>`), and an unsized expected input (`Box::new(x)` against `Box<dyn Tr>`) is no target.
* Coercion at a site: the source decides. Source unknown and target a scalar/tuple/array/slice: unify. Source and target
  unknown: wait, then unify in phase 1. Target unknown, source known: unify (rustc does the same). Reference targets
  with unknown source wait (deref coercion, unsize).
* `if`/`match` arms and array elements are coercion sites to the node's variable (first known arm decides, like
  rustc's LUB for the common cases); fn item and closure arms meet as a fn pointer, and reference arms that disagree
  meet in rustc's `CoerceMany` order (`docs/TYPES.md` rules 327, 334: `if c { &s() } else { "" }` is `&str`).
* Diverging type variables (targets of a never-to-any coercion that were unknown then) still unknown at the integer
  fallback become `()`, or `!` in a body of edition 2024, like rustc's fallback (a `match` whose arms all diverge,
  `{ panic_fmt(..); }` arms; `docs/TYPES.md` rule 320). A `match` / `let` scrutinee of type `!` is one too, for its
  top-level patterns that are not bindings, which decide it (`fire_pat`, `never_scrutinee`; rule 660).
* Operators: builtin when both sides are scalars (class variables count), otherwise the trait path with a fresh `Rhs`
  variable that the selection binds; an unresolved general variable on either side waits (rustc has checked both operands
  by then).
* A method probe that finds several impls for a receiver with unknowns waits instead of taking the first.
* Closures: signature deduction is not a separate step: the closure's variables are bound by the `Fn*` obligations and
  projections on its type once it meets the parameter that names them (an `Fn*` obligation on a closure is evaluated with
  its nested argument-tuple equality, so the parameters are bound; a closure unsized to `dyn Fn(A) -> R` binds them
  through `closure: Unsize<dyn ..>`). The kind is deduced like rustc does: the most restrictive `Fn*` obligation on the
  closure's type (`cl_expected`), else inferred from the captures. The body of a closure without a return annotation
  is a coercion site to the return variable that waits in phase 0 for that variable when the body's type could
  coerce (a pointer, a fn item or closure, a box), so `|buf| slot.insert(..)` against `-> &mut dyn Write` unsizes as
  with rustc's expected signature; other bodies unify at once.
* Capture analysis (`capture*`, edition 2021+ disjoint fields) runs per closure, inner closures first, on final types:
  the use visitor records `(place, kind)` events (copy and shared borrow = `ref`, mutation / `&mut` = `ref_mut`, move =
  `value`, a `&mut` dereference dropped by truncation turns `ref_mut` into `ref_unique`); events are restricted (raw
  pointers, unions, indexing), optimized (tails behind a shared reference), the kind is read off them, `move` / by-value /
  `Drop` truncations are applied and the places are reduced to the minimal set (ancestors absorb descendants). The checker
  records what the visitor needs: reborrows (`deref; borrow`) at reference coercion sites and on by-value reference
  receivers, autoderef steps on the base expression of fields / indexing, never-to-any. Overloaded `Deref` / `Index`
  borrows are decided by the visitor from types and the mutability context.
* Items declared in bodies get their `DefId`s and paths from the front (`Options::bodies`). Generics and
  where-clauses are inherited only up to a module or a body owner (`World::generics_parent`), so a nested fn sees
  nothing of the enclosing fn. What the front leaves open is settled on the CPU: traits declared in a body are in
  scope for its methods and those of the items nested in it (`Facts::body_traits`); those the `use`s of a block import
  (the body resolver's records of `use` leaves, globs through the traits the module exports) only in that block
  (`Facts::block_traits`, `Body::block_traits` as flat node ranges, read by `traits_for(body, node)`) and in the items
  declared in it (`Facts::body_traits` of each), also in const and static bodies; an impl declared in a body whose
  trait is declared there too gets its trait (the header resolver does not see block-local names; by name, for a
  one-segment path and a trait without own parameters: `World::fix_body_impls`, e.g. `SpecAdvanceBy` in
  `Iterator::advance_by`); a value path naming an item of an `extern` block in the body (`panic_impl` in
  `panic_fmt`) and a path a `macro` (2.0) wrote that resolves only at the macro's definition (`const_eval_select`
  inside `const_eval_select!`) are resolved in body preparation (`prep::bodies::def_site_paths`).
* Anonymous consts of fn signatures (`[u8; size_of::<Self>()]`, `Facts::sig_consts`) are prepared and checked as one
  wave after the bodies (`prep::prepare_sig_consts`, `Session::check_sig_consts`, keyed by `(fn, ARRAY_LEN node)`).
* Ambiguous evaluations still bind: an `EVAL` answer that is `Ambig` (one candidate selected, a nested obligation
  undecided) carries the bindings of its header and of the nested obligations that held; the checker applies them
  (`solve_trait`), and so does a candidate's nested obligation (`step_cand`, at most 4 passes that progress only that
  way). This is rustc's fulfillment making
  progress, e.g. `[_; 6]: Index<Range<{integer}>>` binds the integer to `usize` through `Range<usize>: SliceIndex`.
* Method calls and indexing wait (phase 0) while the receiver's autoderef chain ends in an unknown type, as rustc's
  `structurally_resolve_type` would have resolved it first; an operator whose trait has several impls keeps its
  obligation registered with the right operand's type (`&u32 * {integer}` selects `Mul<u32>`).
* Const generics: a callee's const parameters get const inference variables (`[ck::INFER, var]`, bound through
  unification like type variables; unbound ones fall back to the error const after the last phase). A const argument
  written in a path (`as_chunks::<N>()`, a const item, a literal, `{ N }` as an expression) replaces the variable.
  Array lengths that name a const item are `[UNEVAL, def, 0, 1]`; other repeat counts are anonymous consts of the body
  (`[UNEVAL, owner, 0, 2 | node << 2]`), and so is a const argument that is an expression (`enc_16lsd::<{ N - 16 }>`);
  all are evaluated by lowering. `_` there is a const variable, and a slice pattern of fixed length decides an open
  array length (`docs/TYPES.md` rules 560, 622). The solver treats the checker's const variables like errors (not
  canonicalized), except that an impl's const parameter they bound takes a concrete const met later in the header,
  which the checker's `bind_consts` gives them (rule 621). Its
  own fresh variables for an impl's const parameters are const variables `[INFER, v, LOCAL, 0]` bound in the
  candidate's table (they were type variables placed in const positions before, whose ids were then read as list ids);
  in nested goals they become `[ERROR, UNBOUND_PARAM]`, and answers mentioning either bind nothing.
* `try { value }` blocks: the block has type `R` with `R: Try<Output = value's type>` (a `?` inside one is reported
  unsupported). Tuples checked against an expected type (`return`, coerced tails through `if`/`match` arms, annotated
  `let`) make their borrow elements coercion sites (`(s, &[], &[])` against `(&[T], &[U], &[T])`).
* Paths a `macro` (2.0) wrote resolve at its definition when the body's scope does not have them (def-site hygiene:
  `const_eval_select(..)` inside `const_eval_select!`). Statements stripped by `#[cfg]` are not flattened.
* Item bounds: the solver's environment is elaborated with the item bounds of the associated types of every trait clause
  (`<I as IntoIterator>::IntoIter: Iterator<Item = ..>`); opaque types get an environment extended with their bounds. A
  goal on a projection rooted at a parameter, also through references (`<&'a I as IntoIterator>::IntoIter`), is not
  fitted by a clause about another type head, and an exactly fitting projection clause wins (`docs/TYPES.md` rule
  664).

## Not done / known gaps

const generics beyond the above (const expressions are compared unevaluated; generic const expressions), `T: Trait<Assoc: Bound>`
written as an assoc-type bound in a where-clause on a path (item bounds of traits are covered), byte strings,
`async gen` blocks, async closures, `builtin #`, glob imports in blocks, hygiene of locals,
captures of `use ||` closures (`ByUse`) and of `#[repr(packed)]` fields, the reborrow adjustment of block / `if` tails,
`impl Trait` printed like rustc (`impl FnMut(A) -> B`; ours prints `impl Trait`), nested return-position `impl Trait` (argument position: TYPES.md rule 564), drop-related
adjustments, dyn upcasting, the binder signatures of fn items' late-bound regions and of closures (`docs/TYPES.md` rules
441-444: fn pointer and trait object types have theirs), `do yeet` inside a `try` block, a const variable bound only
through a selection (`Foo::new().0 == [0; 10]` with `Foo<?N, [u8; ?N]>`: the solver does not bind the checker's const
variables).
Judged leniently (rule 500: listed, not failing the build): bodies whose types meet a construct the header lowering
left unsupported (nested `impl Trait`, `impl Trait` type aliases, defaults with const parameters), bodies made by fn
delegation, a trait alias's where-clauses (not elaborated: rule 501), `ref_pat_eat_one_layer_2024` reference
patterns (rule 502), and the groups of rules 253-254.

441-444: fn pointer and trait object types have theirs), `do yeet` inside a `try` block, a const variable of a goal that only a
nested obligation or a projection decides (the solver matches the checker's const variables like errors; a selection
decides them through the selected header only: `docs/TYPES.md` rule 621).
Parallelism is across chunks (one wave per worker, own solver and interner copy); within a round the
firing is sequential because the solver and interner are single-threaded (see the report for the GPU consequences).

## Seams outside this crate

`concorde-ty/src/solve_cpu/mod.rs`: `pub use assemble::simp_of`. `concorde-ty/src/solve_cpu/unify.rs`: an empty const list is
read as the error const instead of indexing it (header lowering leaves such consts). Nothing else.

## Running

```
# oracle dumps (CPU): concorde-oracle --typeck --items --oracle-line-col --oracle-out DIR ...   (see FORMAT.md of concorde-oracle)
cargo run --release -p concorde-check --example check -- --oracle core=DIR_CORE --oracle alloc=DIR_ALLOC --oracle std=DIR_STD \
    --limit 100000 --max-nodes 400 --threads 16 [--only SUBSTR --dump]
cargo run --release -p concorde-check --example check -- --oracle prog=DIR --prog path/to/prog.rs --max-nodes 100000
CONCORDE_CHECK_ORACLE=DIR_CORE cargo test --release -p concorde-check --test oracle -- --test-threads=1
# std hello's check alone, N runs per thread count, with a hash of every result (docs/SPEED.md, "How to measure")
CONCORDE_ENV_TABLE=first CONCORDE_CHECK_REPEAT=7,1,16 target/release/concorde build examples/hello_m3.rs -o /tmp/h
```
`ECHK_DEBUG=1` prints bodies and probes; `ECHK_BODY=<part of a def path>` limits the switches to the matching bodies'
generation and items. Other env switches (reports on stderr): `ECHK_UNSUP` (every unsupported body),
`ECHK_STUCK` (obligations / projections still pending after the rounds), `ECHK_CAP` (capture events), `ECHK_OBL`,
`ECHK_COERCE`, `ECHK_EX=N` (examples per mismatch category). Driver: `CONCORDE_TYPE_ERRORS=<file>` lists every type
error of every crate (`lenient <kind>` for the groups that are off by default); `CONCORDE_STRICT_ALL=1` makes those
errors too (`docs/TYPES.md`, rules 253-254, 500).

## Batch API for the driver (`prep::prepare_batch`, `exec::run_typed`, `merge`, `session`)

The driver compiles every body of every crate the program links (`docs/ARCHITECTURE.md`, "Compile everything"), one batch
per stage:

* `prep::prepare_world(world, dump, strips)` builds the tables once (facts, solver world, interner) and fills
  `scope_traits` for every module with a fn. `prep::BodySrc` (built once) finds a fn's arena node by token.
* `prep::prepare_batch(expander, refs, dump, src, facts, sworld, defs, threads)` (`prep/bodies.rs`) prepares the bodies of
  any fns, assoc fns, `const`s, assoc consts and `static`s by `DefId` (a const initializer is wrapped as
  `fn() -> T { init }`): a front run with `Options::bodies` (the driver's default) has parsed and expanded them
  already; otherwise the expander stages every body's tokens (`stage_bodies`, transcribing deferred macro-made
  bodies on the pool), one GPU call parses them all (`syntax_glue::GpuSyn` over `concorde_syntax::frags`; `CONCORDE_BODY_PARSE=cpu`
  uses the byte-identical CPU parser), `attach_bodies` links them in and `expand_in_bodies` expands their macro calls.
  Flattening runs on worker threads, and paths come from the front's GPU body resolver (`World::bodies`;
  `records::apply` maps each record's arena node through `World::merged_old` and `Body::old` to the flat node:
  bindings get no `res` and or-pattern repeats an `alias`, constant patterns their `DEF`, qualified paths the
  resolution of their trait path). A body without records (none on the std graph) goes the old way: the locals walk on
  worker threads and two batched query sets on the GPU (`Resolved::query`, at most `QUERY_CHUNK` queries per command
  buffer). `CONCORDE_DUMP_BODY=<def path part>` prints matching bodies with their resolutions. It returns the bodies
  plus, per def that has a body but was not prepared,
  the reason (`prep::why`), and counts (parsed, macro calls, failed expansions, queries, unresolved paths, ms per step).
  The oracle path `prep::prepare` and `prepare_defs` are wrappers over it.
* `exec::run_typed(facts, world, tcx, bodies, threads, max_nodes, max_bodies)` checks the bodies in chunks on worker
  threads (worker `w` takes chunks `w, w + threads, ..`: a solver's caches carry over between its chunks, so the
  assignment must not depend on timing), each worker with its own copy of the interner. After each chunk, `merge::Export`
  copies the types the results use that the shared prefix lacks into a self-contained delta; the deltas are imported
  into `tcx` serially in chunk order (`merge::Import`, so ids are deterministic) and the results rewritten in parallel.
  Closure stand-in defs are renumbered in the same order from `world.defs.len()`. Per body it also returns a `Verdict`:
  clean, unsupported (reason), type error (`errors.rs`: the first one's message), error type or inference variable left
  (first expression or pattern node kind); `TypedBody::errors` has each with its node, and the driver fails the build
  on the user crate's (`docs/TYPES.md`, rule 241). This is the
  seam a GPU checker replaces: prepared bodies in, typed bodies in the caller's interner out.
* `session::Session::fill(typed)` hands the results to lowering and closes the session (a def without a typed body is
  missing; nothing is prepared on demand). `Session::ensure` (prepare and check one wave on demand) remains for tools.
  `Chk::typed()` returns `typed::TypedBody` per body: final node types as interner ids (projections normalized, closure
  types completed with their kind and upvar tuple, so closure layouts work), callees with arguments, adjustments plus the
  coercion target type (`coerce_to`), pattern peels and binding variables, closures with captures (root local,
  projections, kind, types). `-> impl Trait` bodies report the hidden type as `ret`.
* Flattening decodes literals (`Body::lits`, `litval`), drops `assert_unsafe_precondition!` (UB checks are off) and byte
  strings are typed `&[u8; N]`. Labels are hygienic (`flatten.rs`, `label_hygiene`): a `break` / `continue` label is
  matched to the innermost enclosing label of the same name and syntax context (else of the same name), and labels a
  macro expansion declares get payloads of their own (`0xC000_0000 | node`) that the uses matched to them share, so
  the checker and the lowerer, which compare payloads, follow (`'x: loop { m!(break 'x) }` with `m!` wrapping its
  argument in its own `'x: loop`). Array elements wait for an expected element type before unifying with the first element.
