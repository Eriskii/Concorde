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
  projections on its type once it meets the parameter that names them. Capture analysis is not done: kind is `Fn`,
  upvars `()`.

## Not done / known gaps

const generics (const parameters are instantiated with the error const), `impl Trait` in argument position (T1 leaves
`{unsupported:impl-trait}`), `T: Trait<Assoc: Bound>` bounds (T1/T3 gap, shows up as unresolved projections), qualified
paths `<T as Trait>::f` and `T::Item` type paths, byte strings, `async`/`try`/`gen` blocks, `builtin #`, block-level items
in bodies (no DefIds: unresolved paths), hygiene of locals, closure kinds and captures, drop-related adjustments,
dyn upcasting. Parallelism is across chunks (one wave per worker, own solver and interner copy); within a round the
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
`ECHK_DEBUG=1` prints bodies and probes.
