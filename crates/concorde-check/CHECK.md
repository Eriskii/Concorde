# concorde-check: T4, body type checking in parallel rounds (CPU-first prototype)

`docs/TYPES.md` "T4". Pure Rust, no kernels. The only GPU use is the existing front half (`concorde-front`: load, expand,
resolve, collect) that produces the world; after `prep::prepare` the Metal context is dropped and everything else is
CPU. Status: prototype, measured against `concorde-oracle --typeck` on core, alloc, std and some programs (numbers in the
final report of the task that built it; reproduce with the example below).

## Layout

| module | role |
| --- | --- |
| `prep/` | GPU-dependent seam. `flatten` (expander body arena with macro expansions spliced in -> flat `Body`), `locals` (scopes), batched `Resolved::query` for global paths, `facts_build` (fields, variants, params, methods by name, traits in scope), `ctor_sigs`. Produces `Prepared` (owned data). |
| `ast`, `facts` | the flat body (`kind/flags/payload/size/parent/span/res/rest/lit`) and the owned tables. |
| `cx` | `Chk`: one **wave** = flat per-node arrays over all bodies of a chunk (`ty`, `pexp`, `bm`, targets), the variable table, the pending list, the solver. |
| `infer` | global variable table, union-find by min id, structural decomposition into `eqs` (next pass), counters (steps, passes, max chain). |
| `genr*`, `gen_pat`, `gen_misc`, `closure` | constraint generation per node (reads the node's children only). |
| `fire*`, `probe`, `sig` | pending items: calls, methods (autoderef probe: inherent, then traits in scope, evaluated with the CPU solver), fields, index, deref, operators, coercion sites, casts, `?`, patterns, obligations and projections. |
| `round` | setup, rounds, fallback phases. `exec` runs chunks on `concorde_cpu::Pool`. |
| `capture*` | closure capture analysis and kind inference after the rounds (below). `capture_place` (places, printing), `capture_use` / `capture_expr` / `capture_pat` (rustc's `ExprUseVisitor`), `capture` (restriction, minimization, kinds). |
| `qpath`, `lower_dyn`, `opaque_body` | `<T as Tr>::f` / `T::Assoc` paths, `dyn Trait<..>` types in bodies, the hidden type of `-> impl Trait` inside its defining body. |
| `prep/synth` | CPU post-pass over the collected tables (the header kernels are untouched): argument-position `impl Trait` becomes synthetic type parameters with predicate rows, return-position `impl Trait` becomes an opaque type (a stand-in def with the bounds as predicate rows). |
| `result`, `oracle`, `compare` | printing in the oracle's syntax, `--typeck` parser, per-construct report with SEMANTIC / non-semantic tags. |

## Rounds

1. `gen_all`: variable `n` for node `n` (patterns also get an expected-type variable); every node emits equalities and
   pending items. 2. A round: `drain` equalities, then every live item is tried against the **snapshot** (items only push
   equalities / new items; applied at the end of the round, so order inside a round does not matter). 3. Until nothing
   fires. Then phase 1 (coercion sites with unknown source and target become unification, patterns without a known type
   stop waiting), integer/float fallback (`i32`/`f64`), phase 2 (remaining items may report errors). Never-type fallback
   is the 2024 one: nothing is unified with `!` implicitly.

Recorded per wave (`WaveStats`): rounds, live items at the start of each round and how many fired, items created and
still stuck per kind, unify steps / passes / longest pass / longest variable chain, solver calls, budget overflow.
Budgets: 400 rounds, 50 M unify steps per drain; an overflow sets `budget_overflow` (reported, never silent).

## Decisions (semantic equivalence is the criterion, not rustc's internals)

* Coercion at a site: the source decides. Source unknown and target a scalar/tuple/array/slice: unify. Source and target
  unknown: wait, then unify in phase 1. Target unknown, source known: unify (rustc does the same). Reference targets
  with unknown source wait (deref coercion, unsize).
* `if`/`match` arms and array elements are coercion sites to the node's variable (first known arm decides, like
  rustc's LUB for the common cases).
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
* Block-level items: the front hoists the items of each block that declares some into an anonymous `{block#k}` module
  (nested like the blocks; concorde-expand `block_items.rs`). `Facts::block_scope` maps `(fn, first token of the block)`
  to that module's container and a body path resolves in the innermost enclosing one (two `const_panic!` expansions in
  one fn each see their own `do_panic`); `self::`/`super::` start at the module around the fn, block modules not
  counted. Traits in scope are those of all the fn's block modules (`Facts::body_scope`).
  Generics and where-clauses are inherited only up to a module (`World::generics_parent`), so a nested fn sees nothing
  of the enclosing fn.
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
  all are evaluated by lowering. The solver treats the checker's const variables like errors (not canonicalized). Its
  own fresh variables for an impl's const parameters are const variables `[INFER, v, LOCAL, 0]` bound in the
  candidate's table (they were type variables placed in const positions before, whose ids were then read as list ids);
  in nested goals they become `[ERROR, UNBOUND_PARAM]`, and answers mentioning either bind nothing.
* `try { value }` blocks: the block has type `R` with `R: Try<Output = value's type>` (a `?` inside one is reported
  unsupported). Tuples checked against an expected type (`return`, coerced tails through `if`/`match` arms, annotated
  `let`) make their borrow elements coercion sites (`(s, &[], &[])` against `(&[T], &[U], &[T])`).
* Paths a `macro` (2.0) wrote resolve at its definition when the body's scope does not have them (def-site hygiene:
  `const_eval_select(..)` inside `const_eval_select!`). Statements stripped by `#[cfg]` are not flattened.
* Item bounds: the solver's environment is elaborated with the item bounds of the associated types of every trait clause
  (`<I as IntoIterator>::IntoIter: Iterator<Item = ..>`); opaque types get an environment extended with their bounds.

## Not done / known gaps

const generics beyond the above (const expressions are compared unevaluated; generic const expressions), the
`{unsupported:default-params}` supertrait arguments of T1 (`Try: FromResidual<Self::Residual>`), `T: Trait<Assoc: Bound>`
written as an assoc-type bound in a where-clause on a path (item bounds of traits are covered), byte strings,
`async`/`try`/`gen` blocks, `builtin #`, block-level items of `const`/`static` initializers (fn bodies are covered, below), hygiene of locals,
captures of `use ||` closures (`ByUse`) and of `#[repr(packed)]` fields, the reborrow adjustment of block / `if` tails,
`impl Trait` printed like rustc (`impl FnMut(A) -> B`; ours prints `impl Trait`), nested `impl Trait`, drop-related
adjustments, dyn upcasting. Parallelism is across chunks (one wave per worker, own solver and interner copy); within a round the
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
```
`ECHK_DEBUG=1` prints bodies and probes. Other env switches (reports on stderr): `ECHK_UNSUP` (every unsupported body),
`ECHK_STUCK` (obligations / projections still pending after the rounds), `ECHK_CAP` (capture events), `ECHK_OBL`,
`ECHK_COERCE`, `ECHK_EX=N` (examples per mismatch category).

## Demand-driven API for lowering (`typed`, `session`, `prep::prepare_defs`)

`concorde-lower` checks bodies as its mono worklist reaches them, instead of a pre-selected list:

* `prep::prepare_world(world, dump, strips)` builds the tables once (facts, solver world, interner) and fills
  `scope_traits` for every module with a fn. `prep::BodySrc` (built once) finds a fn's arena node by token.
* `prep::prepare_defs(expander, refs, dump, src, facts, sworld, defs)` parses, expands, flattens and resolves the bodies of
  any fn, assoc fn, `const`, assoc const or `static` by `DefId` (a const initializer is wrapped as `fn() -> T { init }`).
  The oracle path `prep::prepare` is a wrapper over the same pieces.
* `session::Session::ensure(tcx, provider, defs)` prepares what is missing and checks it as one wave over the caller's
  interner (the lowerer's layout engine shares it). `Chk::typed()` returns `typed::TypedBody` per body: final node types as
  interner ids (projections normalized, closure types completed with their kind and upvar tuple, so closure layouts work),
  callees with arguments, adjustments plus the coercion target type (`coerce_to`), pattern peels and binding variables,
  closures with captures (root local, projections, kind, types). `-> impl Trait` bodies report the hidden type as `ret`.
* Flattening decodes literals (`Body::lits`, `litval`), drops `assert_unsafe_precondition!` (UB checks are off) and byte
  strings are typed `&[u8; N]`. Array elements wait for an expected element type before unifying with the first element.
