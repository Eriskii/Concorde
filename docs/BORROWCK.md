# Borrow checking

Concorde borrow-checks every typed body of every crate a build links, std included, on every build
(`crates/concorde-borrowck`, the driver's `borrowck.rs`). The semantics are rustc 1.99.1's NLL borrow checker; the
formulation is Concorde's own: facts read off the checker's typed bodies (no MIR), loans carried between values by a
flow graph and the callees' signatures as written, bitset dataflow per body, then a walk that checks every access.

## Where it runs

`back.rs` / `sched.rs` starts it right after the type check's errors (`borrowck::start`: zero-copy `Arc` snapshot of
the interner's tables via `tyq::Snapshot::from_tcx(tcx)`, 0 bytes copied; the typed bodies taken by `Arc`), on a thread
of its own with `CONCORDE_BORROWCK_THREADS` workers (default 2: the cores lowering's shards leave), and joins it before
code generation (`borrowck::finish`), while the world is still alive for error places. A macro host's back end does not
run it (the program's build checks the program's own bodies).

`CONCORDE_BORROWCK`: unset (default) runs silently across all bodies in parallel beside lowering and records scoreboard
timings (`--timings`, `borrowck:` note); `report` prints the user crate's errors without failing the build; `on` (`1`)
fails the build on them as rustc does; `off` (`0`) skips it completely. The std graph's errors are counted on the
scoreboard, never failing a build. `CONCORDE_BORROWCK_LIST=<file>` lists every error of every crate;
`CONCORDE_BORROWCK_SHOW=<def path part>` prints the matching bodies node by node and their points.

## The facts (`build*.rs`, `ir.rs`)

A body becomes blocks of points in evaluation order, as rustc's MIR building orders them:

| point | meaning |
| --- | --- |
| `ACCESS place kind` | a read, a shared or mutable borrow, a two-phase reservation, an assignment, a move, a match's discriminant read; checked against the loans in scope and the moved paths |
| `LOAN l` | the borrow `l` comes into scope |
| `ACTIVATE l` | a two-phase borrow is activated by its call (checked as a mutable borrow) |
| `MOVE p` / `DECL p` / `INIT p` | a move path moved, declared without a value, (re)initialized |
| `USE v` / `DEF v` | liveness of a value that carries loans |
| `DEAD x` | a local's storage ends (its block's end, a jump out of it, the body's end) |
| `ASSIGN x` | an assignment to a local after its declaration (an immutable one assigned twice is E0384) |

Places are a local (a binding node) or a temporary, with field, deref (`&`, `&mut`, raw, box), index and slice-pattern
element projections. Values are the locals and temporaries whose types can hold a region; a value's loans sit in two
buckets (the regions of its outermost reference, the rest), and the flow graph's edges say which loans flow where:

- a borrow of owned data holds a new loan and the data's loans; a reborrow through references holds the regions of its
  supporting prefixes (the references dereferenced, from the last back, stopping after the first shared one), as NLL's
  reborrow constraints; a borrow behind a shared reference or a raw pointer takes no loan (rustc's `ignore_borrow`);
- a mutable borrow writes back into the borrowed data's buckets (invariance);
- a call passes loans as the callee's signature says (`sig.rs`): lifetimes by name, elided ones by rustc's elision
  rules, type parameters and `Self` by name, outlives bounds, `impl Trait` outputs capturing all inputs in edition 2024
  (only their `use<..>` precise-capturing list or lifetime bound when present), only the output of `Fn(..) -> R` sugar,
  nothing through raw pointers; a flow that goes only through type parameters is dropped when the call's arguments
  instantiate them with types that hold no region; arguments that flow into a `&mut` input's contents write back through
  it;
- constructors, aggregates, operators and casts hold their operands' loans.

Moves follow the type: a value of a type that is not `Copy` (decided structurally and from the `Copy` impls and their
`T: Copy` bounds, `tyq.rs`; undecided counts as `Copy`) is moved; a `&mut` argument or coerced `&mut` is reborrowed,
two-phase until its call, as rustc's argument coercions; autoref'd method receivers and overloaded compound assignment
are two-phase. Closures and async blocks are checked at their captures (borrows and moves of the captured places);
their bodies are not walked. Code after a call to a function returning `!`, a `return`, `break` or `continue` is
unreachable and takes no part, as rustc removes it before borrow checking.

## The dataflow (`check.rs`, `flow.rs`)

Per body, only the analyses it needs (most bodies have no loan, no move and no assignment to an immutable local):

1. the loans each value carries: the flow graph's closure;
2. liveness of the carrying values (backward); a local of an ADT with a `Drop` impl and lifetime parameters that is
   never moved is used where it dies (drop-liveness);
3. loans in scope (forward): a loan comes into scope at its borrow and leaves at the first point where none of its
   carriers is live (its region ends, NLL), where its place dies or is overwritten; one backward walk per block finds
   those points (a value dies at its last use) and composes the block's gen and kill words;
4. maybe-moved paths and paths declared without a value (forward);
5. ever-initialized locals (forward);
6. the walk: every access against the loans in scope (rustc's conflict rules: disjoint fields and slice elements,
   shallow accesses not reaching behind pointers, reservations acting as shared borrows) and the moved paths.

Every analysis is a bitset problem per block (gen and kill words, CSR adjacency), solved by round-robin passes with
fuel (`flow::solve`), each 64-fact word an independent problem: the shape of the GPU kernel.

## Error codes

E0499, E0502, E0503, E0505 (cannot move out of a borrowed place while a conflicting loan is live in NLL, exempting
disjoint fields and loans whose last use precedes the move), E0506 (conflicting accesses), E0382 / E0381 (use of a
moved or uninitialized value, including constant-index array element move paths), E0384 (an immutable local assigned
twice), E0596 / E0594 (a mutable borrow of or an assignment to an immutable place), E0597 (a local dead while
borrowed), E0515 (a returned value holding a loan of a local or a non-promoted temporary, respecting rvalue static
promotion), E0716 (a non-promoted, non-extended statement temporary dropped at `;` while still borrowed, respecting Rust
temporary lifetime extension in `let` initializers), E0507 (a non-`Copy` move out of data behind `&`, `&mut`, or
overloaded `Deref`, exempting `Box<T>`, raw pointers, reborrows, `Copy` types, and by-ref pattern bindings), E0508 (a
non-`Copy` move out of an array or slice by index), E0509 (a non-`Copy` move out of a type implementing `Drop`,
exempting `Box<T>`). Primary spans are rustc's: the conflicting access, the use after the move, the borrow of a value
that does not live long enough. Not modelled: closure and coroutine bodies, regions of the signature against the body
(E0521, E0621, lifetime errors), E0373, match guards' fake borrows, union field overlap.

## The GPU (`gpu.rs`, `shaders/bck.metal`, `batch.rs`)

`CONCORDE_BORROWCK_GPU=1` solves the dataflow on the GPU: every body is walked and its problems readied on CPU threads,
every body's liveness, moves and initializations go to the GPU as one batch, the loans' transfer is made from the
liveness on the CPU, the loans go as a second batch, then the walk. The kernel `bk_rr` runs one thread per (problem,
fact word), round-robin passes from `out = gen`, at most `min(blocks + 2, 64)` passes; `gpu::twin` is its twin step for
step. Problems over 256 blocks (the longest lanes, faster on one CPU thread), over 256 words or with a block of more
than 64 neighbours, and items out of fuel, are solved on the CPU. Each command buffer's worst case is computed before
its commit (its longest thread at `safety::STEP_NS` a step plus all its steps at `STEPS_PER_US`) and kept within 80% of
the 50 ms target; the tripwire is checked before and after each. `=check` compares every item with the twin and the
errors with the CPU path's.

## Toward the GPU: the facts as per-node columns

What `build*.rs` computes by a recursive walk is, node by node, a function of the node, its parent and its children
(and the body's adjustments, callees and binding modes): the shape of bulk passes over the checker's body columns
(kind, parent, size, payload, type), each "kernel K over nodes lo..hi". The passes, in order:

1. **Places** (per node, parent-linked): a place expression's place is its base's plus one projection
   (`E_FIELD` a field key, `E_UNARY` deref a pointer kind from the operand's type, builtin `E_INDEX` an index, a
   pattern's sub-pattern a field or element); a local's path is its root. Column: `(base node, projection)`.
2. **Uses** (per node, from its parent's kind and its position, then its adjustments): consumed by copy or move,
   borrowed shared or mutable (two-phase when an autoref'd receiver or a call argument), assigned, inspected, or the
   place a further projection extends. Column: `mode`.
3. **Values** (per node): whether its type can hold a region (`carries`), and the flow edges a node makes to its
   parent's value (an aggregate's operands, a call's arguments by the callee's `sig.rs` flows, a borrow's place).
4. **Events** (measure, scan, emit): each node's points (a borrow: `DEF`, `ACCESS`, `LOAN`; a move: `ACCESS`,
   `MOVE`, `USE`; a binding: `DEF`, `USE`, `INIT`; a block's end: a `DEAD` per local its statements declared) counted per
   node, scanned in evaluation order (post-order, operands before their operation), written at their offsets.
5. **Blocks** (measure, scan): the control-flow constructs (`if`, `match` arms, loops, `break` / `continue` /
   `return`, `&&` / `||`, `?`, calls to fns returning `!`) cut the event sequence into blocks; their edges come from
   the same nodes.

Then the analyses as they are (liveness, the loans' transfer per block, loans, moves, initializations: per (body,
word) and per (body, block) items) and the walk per block. The CPU builder stays as the twin.

## Measured

Full `std` graph (`hello_m3`):

- 54,507 bodies checked (9 not clean, skipped), 0 not followed; 952,771 points, 181,633 blocks (largest 460), 25,823
  loans; round-robin passes at most 9 (liveness), 14 (loans), 20 (moves), 18 (initializations). **0 errors on the std
  graph.**
- Runs concurrently beside lowering on 2 threads, adding ~0 ms critical-path wall time (zero-copy `Tcx` snapshot via
  `Snapshot::from_tcx`).
- GPU (`CONCORDE_BORROWCK_GPU=1`, gated on `concorde_cpu::Capabilities::global().has_gpu()`): `=check` exact against
  `gpu::twin` and CPU path (16,496 + 8,897 items, 0 mismatches, 0 out of fuel), ~1 ms of GPU in 2 command buffers;
  falls back cleanly to CPU when `!has_gpu()`.

tests/ui (`tools/ui_sweep.py`, `tests/ui/borrowck` and `tests/ui/nll`, 783 cases without aux crates or compile flags):

- rustc rejects with borrow check errors only, the build reached the borrow check: 467 cases; Concorde rejects 275
  (58.9%); the same codes on the same lines in 203 (43.5%). The misses: closure bodies, temporaries (E0716 and E0515 of
  temporaries), the signature's regions against the body (E0521, user annotations), E0508/E0509/E0510.
- rustc accepts, Concorde built: 184 cases; 2 remaining false errors on nightly features (return-type notation bounds,
  `super let`).

## Performance architecture

- **Shared lock-free type/drop cache (`build::SharedCache`)**: All borrowck worker threads share a single demand-paged
  (`calloc`) packed `AtomicU8` table per `Tcx` snapshot (bits `0..2` = `carries`, bits `2..4` = parameter-free
  `is_copy`) borrowed with zero per-body `Arc` refcount traffic, plus shared `all_drop_adts` (built in O(1) via
  `World::tseg[DROP]`) and lazy `"rustc_promotable"` symbol lookup; `tyq::copy_impls` and `tyq::drop_adts` likewise
  index `World::tseg` directly.
- **Sound O(N) trivial-clean fast-path (`build::is_trivial_clean`)**: Pure-`Copy` bodies without mutable borrows,
  immutable/borrowed assignments (allowing direct `mut`-local scalar assignments when no borrows exist), uninitialized
  `let`s, overloaded deref/index, closures, `ref` bindings, escaping shared borrows, or loan-returning method calls skip
  IR construction and dataflow completely.
- **Zero-allocation hot paths**: Per-worker `Keep`/`flow::Scratch` reuse, CSR loan tables, stack-inline `SmallU32`,
  `Slots`, and `Words`, 1-word fast paths in `flow::solve` and `fill_loans`, `!may_flow` skip in `finish_call`, and
  5-ns `sig::self_ref_of` receiver checks.

## Status

Borrow checking runs silently by default across all bodies in parallel beside lowering (`CONCORDE_BORROWCK=report`
prints diagnostics, `on` fails the build like rustc, `off` disables it). Closing the remaining misses above is the next
step before flipping `on` by default.
