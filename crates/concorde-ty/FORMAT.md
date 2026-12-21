# concorde-ty: formats

The type foundation of the middle (`docs/TYPES.md`, build-order step 1): the global type interner, T1 collection
(generics, signatures, predicates, attributes) and T2 (the impl index), all as Metal kernels in command buffers with
GPU-resident counts. Regions are erased everywhere. Source: `src/` (host), `shaders/` (MSL). Tests: `tests/`.

```
lower_headers(ctx, &TyInput) -> Lowered       T1 + predicates + T2 in command buffers of at most 50 ms each (two on
                                              the std graph, more if the lowering rounds have not converged; "Fuel");
                                              retries with doubled capacities
lower_headers_reserved(ctx, &TyInput, Reserve) the same with its tables made ahead (`reserve.rs`)
lower_headers_begin(ctx, &TyInput, Reserve)   its first batch of command buffers committed back to back, not waited
  -> LowerBegun; LowerBegun::finish           for (nothing in them is read back first: the resolver's counts are read
                                              on the GPU), so it can be queued behind the resolver's; finish does the
                                              rest
Interner::{encode_types, encode_lists}        one interning round over request positions (usable by later stages, in
                                              a command buffer begun with `Interner::begin_buffer`)
Interner::view() -> TyView                    host reader of entries and lists;  print::Printer: canonical syntax
dump::{Dump, compare, erase_regions}          host dump in the oracle's `sigs` format and the comparison with it
harness::World                                crates on disk + resolve + lower, without the front (tests)
```

## Interner (`interner.rs`, `shaders/intern.metal`)

* **Type entry** = `[kind, a, b, flags]` (`ents[id]`, id 0 unused). Kinds and payloads are in `consts::tk`; the content
  is `(kind, a, b)`, `flags` is the OR of the children's flags plus the type's own (`consts::tf`: `HAS_PARAM`,
  `HAS_PROJ`, `HAS_ERROR`, `HAS_INFER`, `HAS_OPAQUE`, `HAS_UNSUPPORTED`). Equal types have equal ids.
* **List** = `u32` elements in `pool`; the word before an id is the length, the id is the pool offset of element 0, id 1 is
  the empty list. Fn pointers are `FN_PTR(list [header, inputs.., output], binder signature)` (`fnh::*`: unsafe, variadic, ABI code),
  tuples, ADT / projection arguments and consts are lists too. A generic argument is a type id or, with bit 31 set
  (`CONST_TAG`), a const; a const is a list `[kind, x, y, z]` (`consts::ck`: value `[VALUE, ty, lo32, hi32]`, param
  `[PARAM, index, name, 0]`, unevaluated, error).
* **Binder signatures.** The `b` word of a `FN_PTR` or `DYN` entry is 0, or a list naming the region positions of the
  type that its own binder binds (`binder.rs`; rustc's `for<'a>` after region erasure and anonymization, which
  `TypeId`, selection and `type_name` see). Entries `[len << 8 | var, step_1, .., step_len]`, sorted by their steps, the
  variables numbered by first occurrence. A child step is a kid index in `Tcx::kids` order (fn pointer: inputs, output;
  tuple: elements; ADT: arguments; reference, pointer, slice, array: 0; trait object: the principal's arguments, then
  the binding terms in the list's order); the last step `binder::R | s` names a region slot (a reference's region `s =
  0`, an ADT's or the principal's lifetime parameter `s`, the object's region bound `s = 0xFFFF`). Paths never pass a
  parameter, an inference variable, a projection or an alias, so substitution keeps `b` (`Tcx::rebuild`). A region
  bound by an inner fn pointer or object is in the inner type's list; one bound by an outer type is in the outer list
  (its path goes through the inner type), and the inner type has it as erased: what a call instantiates it to. The list
  `[binder::OVERFLOW]` stands for a signature longer than `binder::MAX_ENTRIES` entries of `MAX_STEPS` steps (none on
  the std graph). Unification in bodies ignores `b` (regions are erased there); the solver's matches compare it (rustc's
  leak check: `impl Tr for fn(&'static u8)` does not apply to `for<'a> fn(&'a u8)`).
* **Preseeded ids** (`consts::ty`): bool, char, str, `!`, the ints, uints, floats, error, `()`, `Self`, and one `ERROR(r)` per
  unsupported-construct reason (`consts::err`). An `ERROR` leaf with reason > 0 marks "not lowered yet" (flag
  `HAS_UNSUPPORTED`); reason 0 is a real error (unresolved path).
* **Determinism.** A round has request positions `0..n` (each a content or none). Hash tables (open addressing, 32-bit
  CAS only) hold either an old id or "claimed by request q this round" whose content sits in the immutable request
  array. Every request does `atomic_min` of its position into its slot; the request whose position equals the slot's
  minimum owns the new entry; an exclusive scan of the owners gives the rank, and the id is `next + rank`. The race
  decides where an entry lives, never its id; ids are a function of content and request positions only. Positions are
  W indices (lowering) or row indices (predicates), so rounds must not depend on timing either: results of a lowering
  round are written by a separate dispatch (`ty_finish`), never by the kernel that reads them.
* Capacities (`Caps`) overflow into `ctl[2]`; the driver retries with doubled sizes. Nothing is dropped silently.

## Inputs (`input.rs`)

`TyInput { arena: ArenaView, n_nodes, dead, res: &Resolved, tokens: TokenView, wk: &TyWellKnown }`. From concorde-resolve:
`d0`/`d1`/`dvis` (defs), `pnode`/`pres`/`pflags` (header paths, with the unresolved trailing segments), the sorted name
table (`ekey`, `eval`, `seg`, `params.sym_bits`) for associated item lookup in traits. Macro-generated items need nothing
special: they are ordinary item nodes in the arena (concorde-expand parses its output into it) and are lowered like any
other. `wk` carries the symbol ids of the attribute names (`consts::attr::NAMES`) and `Output`.

## T1 (`pipeline.rs`, `rounds.rs`, `shaders/{prep,kids,leaf,generics,inst,lower,attrs}.metal`)

1. **Prep.** A *W node* is an arena node with a lowering result: every type node, array lengths and const arguments,
   `PARAMS` (the fn signature), `SELF_PARAM`, trait bounds, parenthesized generic arguments (`Fn(A) -> B`) and the
   associated types of traits (their projection is the self type of their bounds). `wpos[node]`, `wrec[w] = (node, first
   kid, kid count, op)`, `winfo[w]`, `wkids` (kid = `w + delta`), `wleaf` (const leaves and signature headers from the
   tokens). Kids are the W nodes whose results a node needs, including the *shorthand plan* of type-relative paths
   (`T::Item`, `Self::Output`, `<T as Tr>::X`): the bound that provides the name, found among the parameter's own bounds,
   the enclosing `where` clauses, the trait itself or the impl's trait, and the supertrait hops to the trait that
   owns the item, all from resolver tables (`assoc.metal`).
2. **Generics.** `ginfo[node] = (own count, parent owner, total, trait?)` (lifetimes are erased; `Self` is index 0 of a
   trait; synthetic `impl Trait` parameters are counted), `pidx[param node]`, `pout[param node]` (the parameter's type or
   const), `gident[owner]` (identity argument list: its `total` elements, placed in the scratch by a scan of the totals,
   `ty_ident_len`, so an owner may have any number of parameters; the scratch holds `LK` words per owner on average,
   and a run whose lists do not fit sets status bit 1 and runs again with doubled limits).
3. **Instances** (`inst.metal`, CPU twin `inst.rs`, equal on the std graph: `concorde-front/tests/inst_twin.rs`). A use
   site gets a copy of a template range of static W nodes whose parameter paths read the use site's arguments
   (`wenv`); sizes are static, allocated by scan, three rounds for nesting. Use sites: a path to an alias with
   parameters (template: the body); a struct, union or enum path, a trait bound or an impl's trait ref whose missing
   arguments' defaults mention a parameter or `Self` (template: those defaults; for an alias, from the first such
   default to the end of the body). `winst[u] = (copy of the alias body | NONE, offset | NONE)`: with an offset the use
   site's default kids are read from the copies (`kid + offset`), so `UnitHeader<R>` (`Offset = <R as
   Reader>::Offset`) lowers to `UnitHeader<R, <R as Reader>::Offset>`, `Try: FromResidual` to `Try:
   FromResidual<<Self as Try>::Residual>`, and a default that names an earlier defaulted parameter reads that
   parameter's copy. In a copy made for a trait ref, `Self` is the ref's self type and the trait's parameter `k` its
   argument `k`. A const argument or array length in a template that is a literal or a path is copied, and in the
   copy a path naming a const parameter reads the use site's argument (`env_arg`; `Foo<4>` with `T = [u8; N]` is
   `Foo<4, [u8; 4]>`); a template with a const expression is not copied (it reads the owner's const parameters
   through `find_const_param`), and such a use keeps `{unsupported:default-params}`.
   A type path that names a trait is a bare trait object (editions 2015 and 2018): its kids are the trait's
   arguments (explicit, then defaults; the inputs' tuple of `Fn(A) -> R`) and the binding terms (`bare_trait_kids`,
   `winfo.z = 8`), and the round makes the `DYN` list of `dyn Trait` from them (`docs/TYPES.md` rule 440).
4. **Rounds** (16 per batch, 8 per command buffer): every W node whose kids are done computes its result: type requests, list
   requests (rows of `lsc`, `kids + 8` elements per node), results applied in a separate dispatch. `out[w]` is a type
   id, a tagged const, or (trait refs) a list `[Self, args..]` (0 = error). Defaults of missing generic arguments are the
   W nodes of the default types (`Rhs = Self` takes the self type); a hop through a supertrait maps the super bound's
   parameters to the sub-trait's arguments. A shorthand path reads each argument of the ref the hops lead to by a walk
   back through them (any count; CPU twin `shorthand.rs`), and its row has room for that ref (`shorthand_pad`: the
   kids pass reserves kid entries nobody reads past `ROW_SLACK`).
5. **Predicates** (`preds.rs`, `preds.metal`): one row per clause, built by measure / scan / emit over the sources
   (bounds, parameters, traits, assoc types of traits): trait clauses (negative flag), projection clauses (`Item = T`,
   `Fn(A) -> R`), const parameter types, the implicit `Sized` / `MetaSized` bounds with `?Sized` and explicit-bound
   rules (this rustc has the sized hierarchy), supertrait clauses and item bounds (tags `pred`, `super`, `bound`).
6. **Attributes** (`attrs.metal`): one bit per semantic attribute (`consts::attr`) in `abits[item]` and the token of the
   `lang` string in `lang_tok[item]`; the defs of `sized`, `meta_sized`, `pointee_sized` are found on the GPU (`lang`).

Results: `Lowered { interner, out, wpos, wrec, pout, gident, ginfo, prow0/prow1 + crows, abits, lang_tok, index, .. }`.
`type_of` of an item is the `out` of its type child (fields, consts, statics, aliases, assoc types, impl self types), of
`PARAMS` (fn signatures, as an `FN_PTR` type), the trait ref `out` of an impl's trait path.

**Type macros.** The front expands the type macros of headers and splices their output in place, so a `TY_MACRO`
left in the arena is either unexpanded (`ERROR(MACRO)`) or a pattern type, `pattern_type!(T is P)`, which has no type
kind here: the splice keeps its node with the base type `T` as its first child, and it lowers as `T` (op `PAREN`; CPU
twin `classify::ty_macro_op`, checked against the kernel by `concorde-front/tests/pattern_types.rs`). The valid range,
which layout needs for niches, is read from the call's tokens by `dump::pattern::valid_range`; the dump prints such a
field as `{pattern T}`, as the oracle does. In an impl header (`impl Copy for pattern_type!(*const T is !null)`, in
`core::pat` and `core::marker`) the splice leaves the call unexpanded: as its base type the impl would duplicate the
base type's own impl, or (`pattern_type!(T is !null)`) become a blanket impl.

## Binder signatures (`binder.rs`, `shaders/binder.metal`)

After the instance rounds, one group (`fuel::BINDERS`): `ty_binder` over every W node (instances included) computes the
signature of each *holder* (op `FN_PTR`, `DYN`, or a bare trait object's `PATH` with `winfo.z = 8`) from the syntax:
mode 0 counts its words, an exclusive scan places them, mode 1 writes them (at most `binder_words(lim)` in all; past it
status bit 1024 and a retry with doubled limits) and their list requests at W positions, one interning round makes the
lists, and `ty_binder_fin` stores each list id in `wleaf[w].w`, which `ty_step_a` uses as the `b` word of the holder's
type. The walk is `binder::signature` (the CPU twin, `ArenaSyntax`; bodies run it too, `concorde-check`
`binder_body.rs`), loop for loop: the subtree's region positions (references, ADT lifetime parameters, a trait object's
principal lifetimes and region bound), each resolved to a `for<..>` parameter of the innermost fn pointer or trait
bound that declares it, a fresh variable of the innermost elision scope (fn pointer or `Fn(..)` sugar) when elided in
its inputs, its output's elision lifetime when elided in the output, the referring reference's region for an object
lifetime default; those of the root's own binder get their path. Fuel sites `BND_*`, kernel cap `ty_binder` (65 steps
on the std graph). `tests/binder.rs`: a tiny crate against hand-written lists, the std graph's headers with the GPU's
lists equal to the twin's.

## T2 (`index.rs`, `shaders/index.metal`)

`irec0 = (impl def, trait def | NONE, self type, flags)` (`index::iflag`: negative or reservation, `default impl`, has
`default` items, unsafe, const, trait impl, error), `irec1 = (simplified self type, trait ref list, node, 0)`. Simplified
type = `kind << 24 | payload` (ADT / foreign / dyn def, int and float width, tuple and fn arity, mutability), all ones for
the blanket case. Trait impls are sorted (stable radix sort) by `trait << 32 | simp` in `tkeys` / `tvals` (record
index): `trait_lo/hi[trait]` is the trait's segment, `trait_bl[trait]` the start of its blanket impls (the tail), `tseg`
lists the first position of each distinct key. Inherent impls are sorted by simplified self type (`hkeys`, `hvals`,
`hseg`); those on primitives are the incoherent ones. `spec_parent[record]` is the most specific impl of the same trait
whose header is more general, for traits with `default` items (`trait_special`): header matching only (parameters bind
consistently), predicates are not compared, equal headers are ordered by "has `default` items" (needs T3 to be exact).

## Fuel (GPU safety rule 0; `fuel.rs`, `shaders/fuel.metal`, `tests/fuel.rs`, `tests/fuel_bound.rs`)

**Steps.** Every loop of every kernel is a *site* (`fuel::SITES`, 87 of them) that counts its steps (`FUEL_STEP`)
against the budget of its class and leaves the loop when the budget is spent; loops bounded by a compile-time constant
(or by a thread-local count that is) are marked `// fuel: bounded` instead, and `tests/fuel.rs` checks that every loop
is one or the other.

**Time.** A site budget ends one loop, but loops nest and call helpers that loop, so alone the budgets bound a thread
only by their product (up to 2^92 steps). So every thread of the 21 kernels that loop (`fuel::KERNELS`) starts one
`TyFuel` (`ty_fuel_begin`: concorde-gpu's `GpuFuel` with the kernel's cap in this run, no free steps, runs doubling up
to `TY_CHUNK` = 4) and hands it to its helpers as `thread TyFuel* fu`; every `FUEL_STEP` of every loop the thread runs
also takes a step from it (`fuel_take`), so a thread takes at most its kernel's cap in all its loops together. Every
step is prepaid from the pool of the command buffer, so all the threads of one command buffer together take at most the
pool, whatever the thread counts. A thread that runs out empties the pool: every later step of the buffer fails, so
the loops of the threads after it end at their first step (they still write their outputs: no later kernel reads a slot
nobody wrote), and the command buffers after it start with an empty pool (`ty_fuel_init`). A command buffer's worst case
is its looping dispatches' caps in a row plus its pool, in the conservative class (`fuel::buffer_ms` =
`safety::branchy_buffer_ms`); `Interner::end_buffer` refuses to commit one over `safety::TARGET_MS` (50 ms).
Non-looping kernels (scans, sorts, fills) are not in the bound.

**Caps** (`fuel::KERNELS`): tight ones, about 4x the most steps one thread of each kernel took on the std
graph with every body (`CONCORDE_TY_FUEL_STATS=1`, `fuel::report`; from 64 for `ty_insert` to 4,096 for the predicate
kernels and `ix_spec`, and 16,384 for `ix_rec`), which the host writes into each command buffer's region (`W_CAPS`);
and wide ones (`FLAT` 4,096, `NESTED` 16,384, `WALK` 65,536 for the walks to the root of `ty_classify`,
`ty_pred_flag` and `ix_flag`), the shader's `TY_CAP_<kernel>`, for a run after one that ran out (`Limits::wide`).

**Pools.** The dispatches come in groups (`fuel::GROUPS`, cut where no scratch buffer is alive): the preparation, the W
nodes and kids, each instance round, the binder signatures, the generics stage, four lowering rounds, the predicate
sources, the predicates, the impls, the impl index. Each adds its share to its command buffer's pool: 4x what it took on
the std graph (measured with `CONCORDE_TY_SPLIT=1`, every group a command buffer of its own), scaled by the arena's
nodes; a wide run's shares are 4x more. The host writes the pool into the region (`W_POOLV`) before the commit.

**Command buffers** (`pipeline.rs`, `submit.rs`): `Submit::fit` starts a new one when the next group would take the
current one over the target. On std hello two: the preparation, the W nodes and the instance rounds (49.7 ms worst case,
10.8M of a pool of 43.8M taken), then the binder signatures, the generics, the lowering rounds, the predicates and the
impl index (44.4 ms, 4.2M of 22.7M); `CONCORDE_TY_BUFFERS=1` prints them, and why a run is repeated. A further batch of
rounds (if the first 16 did not converge) packs the same way. Each buffer is committed while the ones before it may
still run (they share tracked buffers, so the GPU runs them in order); the host waits for all of them after each batch,
to decide whether the rounds have converged. Retries with doubled tables (`lower`) change only thread counts, which the
bounds do not depend on. A run whose threads run out of fuel (`fuel::FUEL_ERR`) runs again with the wide caps and pools
(the 6,000-term chain of `concorde-front/tests/deep_nesting.rs`: 12 command buffers); only a wide run that runs out
fails.

**The fuel buffer** (`Interner::fuel`) has a region of `fuel::REGION` words per command buffer (`fuel::REGIONS` = 64,
command buffer `k` of a run uses region `k % 64`), bound at buffer 30 of every looping kernel at the region's offset
(`Interner::bind_fuel`, which also counts the kernel's cap toward the buffer's bound): loop exits that ran out (word
0), the largest site + 1 that did (1), the pool (2), the pool it started with (3), whether it started empty (4), the
pool the host gave it (5), with stats the per-site maxima (from 8) and per-kernel maxima (from `fuel::W_KSTATS`), and
the run's caps (from `fuel::W_CAPS`). Every command buffer that runs a looping kernel of this crate, the interning
rounds of a later stage included, begins with `Interner::begin_buffer`. A run in which any loop ran out or any started
pool is empty (`fuel::check`, naming the last site and the first command buffer whose pool ran out) is never used: it is
redone with the wide caps, and a wide run that runs out fails `lower_headers`. A GPU error after running out (an early
return can leave a table unwritten) is reported after the fuel error.

**Measured** (site budgets), against the maxima measured on the std graph with every body in the arena (`front_timing
--bodies` with `CONCORDE_TY_FUEL_STATS=1`; the instance sites by the twin, `inst_twin.rs`: `INST_PARAMS` 7, `INST_SCAN`
3, `INST_COPY` 7):

| class | budget | measured max (site) | what one step is |
| --- | --- | --- | --- |
| `Up` | 65,536 | 29 (`ALIVE`) | a step up the parent chain (legal input nests as deep as its longest expression chain: `concorde-front/tests/deep_nesting.rs`) |
| `Kids` | 65,536 | 176 (`IMPL_ITEMS`; `FIND_CHILD` 132) | a child of one node (`c += size[c]`) |
| `Nodes` | 65,536 | 128 (`OWN_PARAMS`) | a node of one subtree (a parameter list, an alias body's W range) |
| `List` | 65,536 | 34 (`LIST_HASH`, `LIST_CMP`, `LIST_COPY`; `READY` 33) | an element of one list or kid row |
| `Toks` | 65,536 | 10 (`ATTR_TOKS`) | a token of one attribute |
| `Bytes` | 65,536 | 4 (`LIT_BYTES`) | a byte of one integer literal |
| `Probe` | 4,096 | 3 (`TY_PROBE`) | a probe of one interner insert, failed weak CAS retries included (tables are at most half full) |
| `Bin` | 40 | 19 (`INST_BIN`) | a binary search step (a 32-bit range needs 33) |
| `Assoc` | 1,024 | 39 (`ASSOC_SEARCH`) | a supertrait bound visited by one associated type search |
| `Supers` | 1,024 | 41 (`SUPERS`) | a supertrait bound of one trait |
| `Match` | 4,096 | 5 (`MATCH`) | a step of one impl header comparison |
| `Impls` | 262,144 | 363 (`SPEC_IMPLS`) | an impl of one trait in the specialization search |

A search that runs out of its budget (`find_assoc`, `trait_self_sizedness`, `header_ge`) fails the stage like any
other loop; it never answers "not found".

## The oracle comparison (`dump/`, `tests/oracle.rs`)

`Dump::records()` / `pred_records()` print our tables as `sigs` records. The oracle prints regions; its text is first
stripped of lifetimes, `for<..>` binders and region-only clauses (`erase_regions`). Records are matched by `(tag, key)`;
impls and foreign mods, whose paths carry rustc's disambiguators, are joined to the oracle's `items` dump by span. Per
record kind: `exact`, `unsupported` (a construct not lowered yet, printed `{unsupported:reason}`), `unresolved` (a path to
something macro-made: `{error}`), `wrong`; oracle-only records are classified `macro-made`, `opaque or closure`, or
`not among our defs (inside a body?)`. core runs the oracle itself; alloc and std need `CONCORDE_ORACLE_DUMPS=DIR` with
`DIR/{alloc,std}/{sigs,items}.txt`, made from the `-Zbuild-std -v` rustc lines of a dev-profile run exactly as
`crates/concorde-oracle/FORMAT.md` describes, with `--sigs --items --oracle-line-col`.

## Not done yet

`impl Trait` in argument and return position is an `ERROR(IMPL_TRAIT)` leaf, the output of an `async fn` an
`ERROR(ASYNC)`; a trait object whose kids do not fit its row is `ERROR(DYN)`. Const evaluation: array lengths and const
arguments that are not literals or parameters; the dump prints enum discriminants that are not literals as
`{unsupported:const-expr}` (`const_expr.rs` evaluates them for the later stages). `where` clauses on lifetimes, `T: 'a`
(regions are erased); `{host-effect}` clauses; associated bounds `Name: Bound` inside a bound; instances of alias bodies
with nested parameter uses other than bare parameters (they map to an unsupported error); in a qualified path `<T as
Tr>::X` the defaults of missing trait arguments are not instantiated (a default that mentions a parameter other than as
plain `Self` keeps the trait's own parameter). Specialization parents ignore predicates.

## Requests to the other crates

* **concorde-resolve:** `Res` for the identifiers in `ARRAY_LEN` / `CONST_ARG` leaves (const items named in array lengths) and
  a def for `impl Trait` nodes (opaque types, synthetic parameters); macro-generated assoc items need the numbering
  of impl items in def order (our `{impl#N}` is per parent in arena order, which equals rustc's only without macro-made
  siblings).
* **concorde-expand:** expansion output in the arena with correct `parent` links and `dead` for cfg'd nodes; `#[cfg_attr]`
  applied (so `repr`, `target_feature` and `rustc_*` attributes are visible as `ATTR` nodes).
* **concorde-load:** the std graph with the `rustc_*` attribute symbols pre-seeded in the lexer (`attr::NAMES`, `Output`) so
  `TyWellKnown` is a constant table.

## T3: the CPU solver (`src/solve_cpu/`)

The trait solver of the type checker (T4, concorde-check), in Rust; the first GPU solver's kernels wait in
`quarantine/` until a bounded one is built from this one's measurements (`quarantine/README.md`). It uses the T1 / T2
results only as data (`World::build(&Dump)`: per-def facts, predicate rows, impl records, sorted impl entries,
assoc items, lang items) and a mutable CPU copy of the interner (`Tcx::from_view`, ids of GPU-made types unchanged).
No GPU work, no recursion: root goals run on an explicit stack of goal ids with a hard step budget and a depth limit.

* **Copies of the interner** (`tcx.rs`): a copy (`Tcx::clone`: a check worker's, an env worker's, a lowering shard's)
  copies the type and list tables (about 2 MB on std hello) and shares the hash maps: they are frozen in layers
  (`Tcx::freeze`; a copy freezes its source's own maps once per length), each holding only keys the ones before it
  lack and looked up in order, so ids are those one map over everything would give; what a copy interns goes into
  maps of its own. The tables' interner is frozen before the check, so its 16 workers share one map of it.
* **Envs** (`env.rs`): a def's env is a function of the defs on its `generics_parent` chain that add clauses
  (`contributors`: traits, defs with where-clauses or bounds), so `env_of_def` builds one env per contributor list
  and defs with the same list share it (as the table built ahead does, `concorde_check::gpu::env`).

* **Goals** (`goal.rs`): `TRAIT` (selection), `EVAL` (selection plus the nested obligations of the choice),
  `CANDEVAL` (nested obligations of one candidate, with an inference table: goal variables `0..ng` and impl parameters),
  `PROJ`, `NORM`, `SPEC` (impl `a` specializes impl `b`: header covers, `b`'s predicates follow from `a`'s). Keys are
  4 words `(op | def, list or type, env, extra)`; inference variables are canonicalized by first occurrence
  (`Tcx::canonicalize`), so equal questions share one cache entry. The cache is global per `Solver`.
* **Answers**: `Status` (`Ok`, `Ambig`, `No`, `Err` with a `Why`, `Rigid`), the candidate (`Impl` record, `Env` clause,
  `Builtin`, `Object`, `Auto` assumed), `args` (the impl's full argument list), `term` (normalized type) and `binds` (a
  list over the goal's canonical variables: the types the selection bound, `UNSET` otherwise). `Solver::bindings` maps
  them back to the caller's variables. This is the interface T4 uses: `select`, `eval`, `project`, `normalize`,
  `env_of_def`.
* **Candidates**: impls (simplified-type lookup, header unification), blanket impls, param-env clauses (elaborated
  supertraits), builtin impls (`Sized` family, `Copy`/`Clone` of fn items, fn pointers, tuples and closures, `Fn*`,
  `Tuple`, `Pointee`, `DiscriminantKind`, `Destruct`, `Unsize`, coroutines and the futures of `async` fns and
  closures), object candidates with supertraits, auto traits (assumed, flagged `AUTO_ASSUMED`), and for a goal that
  mentions an opaque type its bounds as where-clauses (`opaque.rs`). Winnowing: static rules, evaluation of the
  survivors, negative and reservation impls, specialization.
* **Codegen**: `resolve_instance(item, args, env) -> Instance` (`Item`, `Virtual` with rustc's vtable slot numbering,
  `Shim`, `Unresolved`).
* **Measured** (`Stats`): steps, queue depth and rounds (longest dependency chain) per root: the budgets of a future
  kernel derive from them.

Gaps: `T: Trait<Assoc: Bound>` bounds are not lowered by T1, so impls that need them leave parameters unbound
(`Why::Unbound`). The oracle comparison (`solve_cpu::oracle`, `tests/solve_cpu.rs`) runs on the harness, whose arena
has no macro-made items; closures there are stand-in defs from the oracle's `closure` records.

## Tests

`cargo test --release -p concorde-ty -- --test-threads=1` (first runs of a changed kernel with `CONCORDE_GPU_MAX_MS=100`
on the tiny crates): `interner`, `determinism` (every table equal across runs and contexts), `index` (T2 against a host
recomputation), `defaults`, `binder`, `shorthand`, `bare_dyn` (kernels against their CPU twins on tiny crates; binder
and shorthand on the std graph with `--include-ignored`; gates.sh runs the three), `fuel` (every loop has fuel, every
looping kernel a cap, every buffer fits its time, running out fails), `fuel_bound` (the std graph with caps of one
step is `--ignored`), `compile_time` (each library < 1 s cold; it fails under heavy machine load), `solve_cpu` (the
solver's unit goals and budgets; the comparison with rustc's `instances` records when `target/oracle/inst` exists),
`oracle` (core against `concorde-oracle --sigs`, alloc/std with `CONCORDE_ORACLE_DUMPS`; skipped when the oracle is not
built). The twins of `inst.rs` and `classify.rs` are checked in concorde-front (`inst_twin.rs`, `pattern_types.rs`).
