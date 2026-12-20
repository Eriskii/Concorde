# Borrow checking

Concorde borrow-checks every typed body of the user's crates (and all linked crates under `--keep-going` or
`CONCORDE_BORROWCK_ALL=1`) on every build (`crates/concorde-borrowck`, the driver's `borrowck.rs`). The semantics are
rustc 1.99.1's NLL borrow checker; the formulation is Concorde's own: CPU-only parallel facts read off the checker's
typed bodies (no MIR), loans carried between values by a flow graph and the callees' signatures as written, bitset
dataflow per body (including closure and `async`/`gen` block bodies), then a walk that checks every access.

## Where it runs

`back.rs` / `sched.rs` starts it right after the type check's errors (`borrowck::start`: zero-copy `Arc` snapshot of
the interner's tables via `tyq::Snapshot::from_tcx(tcx)`, 0 bytes copied; the typed bodies taken by `Arc`), on a thread
of its own with `CONCORDE_BORROWCK_THREADS` workers (default `clamp(cpu_threads / 4, 2, 6)`), and joins it before code
generation (`borrowck::finish`), while the world is still alive for error places. A macro host's back end does not run
it (the program's build checks the program's own bodies).

`CONCORDE_BORROWCK`:
- unset / `on` / `1` (**default since Wave 50**): runs borrowck on own crates (`check_all` under `--keep-going` or
  `CONCORDE_BORROWCK_ALL=1`), prints user-crate errors and fails the build (exit 1) as rustc does;
- `report`: prints user-crate errors to stderr with a warning without failing the build;
- `silent`: runs borrowck and records stats/timings in `--timings` (`borrowck:` note) without printing or failing;
- `off` / `0` (same as `--no-borrowck`): skips borrowck completely.

The std graph's errors are counted on the scoreboard, never failing a build. `CONCORDE_BORROWCK_LIST=<file>` lists
every error of every crate; `CONCORDE_BORROWCK_SHOW=<def path part>` prints the matching bodies node by node and their
points.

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
are two-phase. Closures and `async`/`gen` blocks are checked both at their capture site in the enclosing body (borrows
and moves of the captured places, plus `std::thread::spawn` `'static` capture enforcement) and inside their own bodies
(`build::build_closure` / `closure_body`, walking each closure/coroutine as its own CFG with captured upvars and
parameters initialized at entry). Code after a call to a function returning `!`, a `return`, `break` or `continue` is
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

Every analysis is a bitset problem per block (gen and kill words, CSR adjacency), solved on CPU worker threads by
round-robin passes with fuel (`flow::solve`), each 64-fact word solved in tight register-resident bitwise loops.

## Error codes

E0499, E0502, E0503, E0505 (cannot move out of a borrowed place while a conflicting loan is live in NLL, exempting
disjoint fields and loans whose last use precedes the move), E0506 (conflicting accesses), E0382 / E0381 (use of a
moved or uninitialized value, including constant-index array element move paths), E0384 (an immutable local assigned
twice), E0596 / E0594 (a mutable borrow of or an assignment to an immutable place), E0597 (a local dead while
borrowed, including non-`'static` references captured into `std::thread::spawn`), E0515 (a returned value holding a
loan of a local or a non-promoted temporary, respecting rvalue static promotion), E0716 (a non-promoted, non-extended
statement temporary dropped at `;` while still borrowed, respecting Rust temporary lifetime extension in `let`
initializers), E0507 (a non-`Copy` move out of data behind `&`, `&mut`, or overloaded `Deref`, exempting `Box<T>`, raw
pointers, reborrows, `Copy` types, and by-ref pattern bindings), E0508 (a non-`Copy` move out of an array or slice by
index), E0509 (a non-`Copy` move out of a type implementing `Drop`, exempting `Box<T>`). Primary spans are rustc's: the
conflicting access, the use after the move, the borrow of a value that does not live long enough. Not yet modelled:
general lifetime signature constraints across user-annotated regions (E0521, E0621), match guards' fake borrows, union
field overlap.

## Execution model (CPU-only)

`concorde-borrowck` runs **CPU-only** in parallel beside lowering via `PhaseSched`. The earlier experimental Metal GPU
dataflow prototype was removed in Wave 49 cleanup because the CPU fast-path (shared lock-free `SharedCache`, O(N)
`is_trivial_clean` skip, and 1-word register bitset solver running off the critical path beside lowering) already adds
`~0 ms` critical-path wall time with zero GPU memory or command-buffer overhead.

## Measured (Wave 50, `32efa00e`, default `Mode::On`)

- **All 7 `std` target graphs (`check_targets --all` / `concorde-borrowck/tests/targets.rs`):** **`7/7` (`100.00%`)**
  clean with **0 errors** across all `std` targets (`aarch64-apple-darwin`, `x86_64-apple-darwin`,
  `aarch64-unknown-linux-{gnu,musl}`, `aarch64-unknown-none`, `x86_64-unknown-linux-{gnu,musl}`).
- **2-stage self-host (`selfhost.py --release --stages 2`):** passes cleanly under default `Mode::On` borrowck across
  the full 230k LOC Concorde compiler (`11.28 s` total, Stage 1 `2.16 s`, Stage 2 `9.01 s`, 100% bit-exact).
- **Differential & ecosystem suites under default `Mode::On`:** `m1..m12` **`485/485`**, `cargo_corpus --set gate`
  **`32/32`**, `crate_tests` **`10/10`** (`1,832` upstream tests incl. `brotli-decompressor`, `xml-rs`, `num-traits`,
  `bytes`), `--chip-test` **`14/14`**.
- Runs concurrently beside lowering on `CONCORDE_BORROWCK_THREADS` CPU workers, adding `~0 ms` critical-path wall time
  (zero-copy `Tcx` snapshot via `Snapshot::from_tcx`).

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

NLL borrow checking is **enabled by default (`CONCORDE_BORROWCK=on` / `Mode::On`)** across user crates (including
closure and `async`/`gen` block bodies and `std::thread::spawn` `'static` capture enforcement), passing all 7 `std`
targets and 2-stage self-hosting with zero false positives. Pass `--no-borrowck` or set `CONCORDE_BORROWCK=off` to opt
out.
