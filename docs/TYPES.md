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
  free, def, args), infer (body-local var), error. Coroutines come later.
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

## T5: const eval

Array lengths, const generic arguments, `const` and `static` initializers, and enum discriminants are evaluated by
an interpreter over typed bodies, in rounds, since evaluation can depend on other consts. `const fn` calls are
evaluated by the same interpreter, with the `const_eval_select` / `const_heap` intrinsics std needs.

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
