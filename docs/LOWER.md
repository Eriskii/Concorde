# Lowering: typed bodies to codegen IR

Everything between the type checker (`concorde-check`, `docs/TYPES.md`) and the back end (`concorde-codegen`, its
`IR.md`), in `crates/concorde-lower`. This is a reference to the current state; the history of how each piece came to
be (sections that other docs name after agents, "lower3", "mc1" and so on) is in git: `git show 26211dcc:docs/LOWER.md`.

## What lowering is

Input: typed bodies (per node a type, method callees with generic arguments, adjustments, pattern binding modes,
closure kinds and captures) and the world (signatures, impls, the solver's instance resolution, lang items). Every body
is checked before lowering starts (`concorde-check`'s `exec::run_typed`); lowering never checks on demand.

Output: `concorde-codegen` IR, functions of 16-byte ops over stack slots, plus rodata, data, thread-local templates,
imports, relocations and the entry function, and for the back end the data items it placed, each function measured
(words, landing pads, references) and the dead-strip plan (`ModuleBuf::data_items`, `measured`, `strip_plan`).

There is no MIR. Each instance (body, substitution) is lowered straight from the typed tree to IR, which is already a
stack-slot language:

- **Drops** are decided at lowering time by scope, with drop flags ("Drops").
- **Borrow checking** is not done: Concorde compiles programs rustc accepts.
- **Optimization**: none. Output is about `rustc -O0` quality.

Generic bodies are checked once; every type a node carries is substituted and normalized at lowering time
(`Cx::mono`), with layouts and normalizations cached per concrete type.

## Running and checking

- `concorde build prog.rs -o out --timings` prints the lowering stage (shards, merge, replay, names) and its counts:
  instances lowered and stubbed by class, what `main` reaches, the statics that are data.
- The gates (`crates/concorde-driver/tools/gates.sh`, docs/AGENTS.md) are the regression check. For lowering the
  relevant lines are M1-M12, cargo and fuzz (programs against rustc's builds), `hello` (byte-identical builds, also on
  4 threads), `determinism` (the lowering repeated under `CONCORDE_CHAOS`) and `flat` (below).
- `cargo test --release -p concorde-lower -- --test-threads=1`: unit tests and `tests/flat_gpu.rs` (the flat emission
  kernel against its CPU twin; GPU, run with `CONCORDE_GPU_MAX_MS=100` the first time after a change).

Diagnostics (all off by default):

| knob | what it prints |
| ---- | -------------- |
| `CONCORDE_LOWER_TRACE=1` | each shard's counts and time, the slowest function, the merge and replay times; with `CONCORDE_FLAT`, the flat path's times, maxima, batches, where its walks stopped and the check-mode differences |
| `CONCORDE_LOWER_PROF=1` | exclusive and inclusive time per kind of lowering work, summed over the shards (`prof.rs`; a span costs about 40 ns when on) |
| `CONCORDE_LOWER_FUNCS=<file>` | every function in id order: name, op count, hashes of its ops' shape and of the ops, whether `main` reaches it; the statics initialized before `main`; the images' sizes and hashes. Diff two files (without the name column, whose drop glue numbers are interner ids) to find what differs between two builds that should give the same bytes, or between sharded and serial lowering. A lowering kept for a later one (the macro host's) writes `<file>.host` |
| `CONCORDE_CEVAL_LOG=1` | const evaluations that failed (they fall back to calling the initializer); `=2` every value |
| `CONCORDE_CORO_DEBUG=1` | each coroutine's layout, saved locals and conflicts, each coloured frame's objects, room and conflicts, and why a frame was not coloured; `=2` also a coroutine's ops with their events and folded branches; `=3` the conflict observations |
| `CONCORDE_STUB_TRACE=1` | the built program writes `concorde stub: <name>` before a stub traps (the testkit's sweep sets it) |
| `CONCORDE_CALL_TRACE=1` | the built program writes `> <name>` on entering every lowered function, so the last lines before a crash say where it was |

## The crate

| module | what it does |
| ------ | ------------ |
| `worklist.rs`, `worklist/` | `lower_all`: the start (layout tables, `main`, the panic handler, the personality, thread-locals, the entry), then the sharded or serial lowering, the entry wrapper, names, `Stats`; `drain.rs` lowers queued instances and makes stubs; `names.rs` the symbols and `CONCORDE_LOWER_FUNCS` |
| `shards.rs`, `shards/`, `canon.rs`, `canon/`, `merge.rs`, `merge_data.rs`, `refs.rs` | lowering on many threads: claims, canonical forms, the merge of the shards' modules and data, the replay of what `main` reaches |
| `prior.rs` | taking over a previous lowering of the same world (the macro host's) |
| `cx.rs`, `inst.rs`, `ty.rs`, `adt.rs` | `Cx` (per-shard state: instance table, caches, data logs), instance keys and kinds, type queries, layouts and ADT data |
| `fx.rs`, `place.rs`, `nodes.rs` | `Fx` (per-function state: frame, places, scopes, drop entries), objects and loads/stores, and the decisions read off the body that the flat walk shares |
| `expr*.rs`, `place_expr.rs`, `aggr.rs`, `stmt.rs`, `pat.rs`, `pat_bind.rs` | expressions, places, aggregates, statements, `match` and patterns |
| `call.rs`, `caller.rs`, `cabi.rs`, `closure.rs`, `dynobj.rs` | calls and their ABI, `#[track_caller]` locations, C aggregates, closures and shims, vtables and upcasting |
| `drop.rs`, `moves.rs`, `unwind.rs`, `panic.rs`, `async_drop.rs` | drop glue and drop flags, move paths, landing pads, check panics, async drop |
| `coro.rs`, `coro_live.rs`, `colour.rs` | coroutines, their liveness analysis and layout, stack colouring |
| `ceval.rs`, `interp.rs`, `init_check.rs` | compile-time evaluation of consts and statics on a CPU IR interpreter, validity checks of `mem::zeroed` and friends |
| `intrinsics*.rs`, `simd*.rs`, `sve.rs`, `wide*.rs`, `half.rs`, `quad.rs`, `llvm.rs`, `arch_table.rs`, `fmt.rs`, `offset_of.rs`, `eii.rs` | intrinsics, SIMD and SVE, 128-bit integers, `f16`, `f128`, core_arch's LLVM intrinsics, `format_args!`, `offset_of!`, externally implementable items |
| `mangle.rs` | rustc's v0 symbol mangling |
| `flat/` | the flat lowering path (off by default, "Flat lowering") |
| `prof.rs` | the `CONCORDE_LOWER_PROF` spans |

## Everything, once, without rounds

Every non-generic fn, assoc fn, const and static initializer of every crate the program links is a root (the driver
lists them, `Opts::roots`), and every generic instance, closure, drop glue and shim they need is lowered too, each
function exactly once. Starting points beside the roots: the user's `main` (or a `use` of one from a library), the
compiler-made C `main` that calls `std::rt::lang_start` (`item.rs`, `build_start`; `#![no_main]` programs keep their
`extern "C" fn main`), the `#[panic_handler]` (the user crates', else std's), std's `rust_eh_personality`, the lang items
codegen needs and the allocator shims.

A call is lowered as (callee def, concrete generic arguments), resolved by the solver's `resolve_instance` (impl
method, provided default, virtual call or shim) and deduplicated by key (`Cx::func_id`), which assigns the function id.

**Sharded** (`shards.rs`, `shards/claim.rs`; the driver runs 16 shards, at most one per thread): each shard copies the
starting state (`main` and the panic handler declared, nothing lowered: instance table, interner; the ADT table is
shared) and the module's function ids, images, imports and thread-locals but none of its ops (`merge::fork`), and runs
on a thread of its own until no work is left anywhere. The roots are one queue that all shards take runs of
consecutive roots from (a `2n`-th of what is left, at least 16 roots: related roots stay together and the shards end
together). An instance is claimed by the first shard to need it, in a set all shards share, keyed by canonical form
(`canon.rs`: interner ids of the shared prefix as they are, what a shard added spelled out); the claiming shard queues
it, every other shard only declares it. A shard takes its own claims newest first (its caches are warm), then the next
run of roots; with none left it takes another shard's oldest claim, reading the key back into its own interner
(`canon::decanon`). An idle shard sleeps until work is queued; the work ends when no shard works and nothing is queued
(a count of tokens). An instance without a canonical form (none in std) is lowered by each shard that needs it.

**The merge** (`merge.rs`, `merge_data.rs`) places everything by what it is, not by which shard made it: the base's
functions keep their ids, then the roots in root order, then the claimed instances in the order of their canonical
forms (kept sorted beside the work, `ClaimOrder`), each function's ops and blocks copied and rewritten on one thread
per shard. Every shard logs the data items it makes (`Cx::items`): rodata strings and immutable data (`Location`s,
vtables, const values) are kept once per content and laid out by a hash of their content, statics once per def in def
order, promoted constants by the function that made them; items that point at other new items are placed in layers
after their targets; imports by name. So the output is the same for any shard count above one, any thread count, on
every run.

**What `main` reaches** (`refs.rs`): each shard logs, per function, every `func_id` call, every static it addresses
and every vtable it uses; the replay walks those logs from the entry over the merged ids. It gives the functions `main`
reaches (stubs among them are reported) and the statics whose initializers must run before `main`, in dependency order
(`init_order`: a static's initializer after those of the statics it reads).

**Serial** (one thread, `Opts::shards` = 1): phase A lowers what `main` reaches from a worklist, then phase B every
other root and what it needs; the same functions, in another order.

Std hello: about 62,100 functions, 21,900 instances claimed, about 1,000 claims taken from another shard; `main`
reaches 9,700 functions and 34 statics, all of them data. Lower stage about 38 ms (medians under load).

### On the macro host's lowering

A program and its proc-macro host share one world (docs/ARCHITECTURE.md, "Proc macros"), whose host part is a prefix
of the program's. `prior.rs`:

- A lowering with `Opts::keep` keeps what a later one starts from (`Stats::prior`): its interner and the shards' shared
  prefix of it, every claimed instance's canonical form with its merged id, the roots by def, statics, thread-locals,
  reference logs and stubs. Its module goes through code generation and comes back as lowering left it
  (`codegen::Undo`).
- The program's lowering (`Env::prior`) takes that module as its base when it lowers std as the host did
  (`prior::Settings`: the same panic handler, global allocator, `-C panic` and overflow checks, no exported fns; else,
  and on one thread or with `CONCORDE_FLAT`, a fresh module): a key whose canonical form, written in the host's terms
  (`prior::HostOlds`), is one of the host's is the host's function (`OnPrior::find` in `Cx::func_id`); only the roots
  the host did not lower are queued; the replay walks the host's logs for its functions; the host's measured functions
  are reused (`prior::measured`).

The derive program of docs/SPEED.md ("One world"): 33 functions lowered for the program, 66,220 from the host.

#### The host's own lowering in two parts

concorde-driver `back.rs`: part A is what the host's `main` reaches (about 12k of 66k functions), from which its
executable is made and started; part B, on its own thread beside the program's front, lowers the rest on half the
shards on top of part A (`OnPrior::same_world`, the prior machinery with identity maps). Part B's kept lowering covers
both (`prior::chain`), so every body is still lowered once per run. `CONCORDE_PM_SPLIT=0` lowers everything in one part;
`CONCORDE_PM_REST_SHARDS` sets part B's shards.

### Failures and stubs

An instance that fails to lower (an error or a panic of the lowerer, or an op without a stencil) has its ops rolled
back and becomes a trap stub (`Prologue; Trap`), recorded with its reason, its class and whether `main` reaches it.
A failure to lower a function of the user crate (or of a library compiled with it) is a build error (except in
`concorde scoreboard`). The driver applies the same policy to functions the back end rejects and to functions that
call a libSystem symbol that does not exist, but stubs such a user function when `main` does not reach it, as rustc's
linker would strip it.

## Layout

rustc's algorithm (`concorde-layout`, FORMAT.md), so `size_of`, `align_of` and the documented guarantees match: field
reordering of `repr(Rust)` structs (with rustc's rule for where the largest niche goes), `repr(C)`, `transparent`,
`packed(N)`, `align(N)`, enums tagged or niche-filled as rustc picks, unions, arrays, tuples, closures (captures as
fields), `!` and ZSTs; coroutines as rustc lays them out ("Coroutine layouts"). Thin pointers are one word, fat
pointers a scalar pair (data, metadata). SVE types (`#[rustc_scalable_vector]`, sizeless in rustc) take the largest
vector length: a vector 256 bytes, a predicate 32. Before the shards share the ADT table, field types with opaque types
get their hidden types (`reveal_field_opaques`) and enum discriminants given by const expressions are evaluated
(`fix_discriminants`; `TYPES.md` rule 161).

## Calling convention

- **The Rust ABI is Concorde's own** (`abi.rs`, `call.rs`): a scalar or scalar pair of at most two words travels in
  registers (one word per register; `I128` and pairs two); anything larger by pointer to a caller-made copy; results
  of more than two words through sret (a hidden first pointer). ZST arguments are dropped. Arguments past eight words go
  on the stack (`ArgStk` / `ParamStk`).
- **`extern "C"`** follows AAPCS64 through the IR's `Arg` / `ArgS` / `ArgF` / `ParamF` / `RetValF` (`cabi.rs`): a
  homogeneous float aggregate (one to four `f32`s or `f64`s) in that many SIMD&FP registers, any other aggregate of at
  most 16 bytes as one or two words of its memory image, a larger one by pointer to a copy; results from `x0:x1` /
  `v0..v3` or memory given in `x8`. Every argument is made ready before the first register is set. Variadic calls pass
  the variadic part on the stack after C's promotions (`Fx::variadic_args`).
- A foreign fn used as a value is a function of the internal convention that calls it (`Fx::lower_foreign_shim`); a
  foreign fn the program defines itself (`#[no_mangle]`, `#[export_name]`) is called directly (`Cx::exported_fn`).
  Not done: Rust `extern "C"` fns called from C with aggregates (they take the internal ABI), aggregates that no longer
  fit the remaining registers, fn pointers to C-variadic foreign fns.

### C-variadic definitions

`unsafe extern "C" fn f(n: u32, mut args: ...)`: Apple arm64 passes the variadic arguments on the stack, 8 bytes each
(16, aligned, for 128-bit integers), and C's `va_list` is a pointer into them; ours are the same, so a `VaList` passes
to C too. The `...` parameter is a `VaList` whose pointer is the caller's outgoing area past the named parameters'
words (`item.rs`, `va_list_param`, the op `ParamAddr`). `va_arg` loads the value at the pointer (16-aligned first for a
16-byte one) and moves the pointer past it; `va_copy` and `va_end` are their bodies.

## Expressions, places and frames

- **Places** (locals, fields, derefs, indexes, downcasts) lower to an address computation and `Load` / `Store` /
  `Memcpy` by size (`place.rs`, `place_expr.rs`). Values of at most 8 bytes (16 for `I128` and pairs) live in slots;
  aggregates are frame objects (`Fx::obj`) addressed with `FrameAddr`.
- **Destination passing** (`expr.rs`, `expr_dest`, `take_dest`): an expression whose value goes to a known place is
  made there: a simple `let`'s binding, a block's tail, `if` / `match` arms and `break` values, the parts of tuple,
  array, struct and repeat expressions, constructor calls, a call's result (through sret), a function's own result and
  `return e`, a by-pointer argument that is no place, and `write_box_via_move` (`vec![..]`). The place must be the
  value's final one, nothing may read it before the expression is done, the expression has no adjustments and its
  value is not a scalar; not in coroutine bodies (their layouts are measured from the objects the body makes). A
  `return` or `break` inside a value being made in place makes its value elsewhere (`parts_in`). `mem::zeroed::<T>()`
  zeroes the result's place (`special_item`), and `[x; N]` fills with `memset` when the element is a zero byte or
  integer literal; other repeats fill by doubling copies.
- **Checks** with Rust's debug semantics (rustc without `-O`): overflow, division by zero and `MIN / -1`, shift
  amounts, bounds, `unreachable` paths. Each is a compare and a jump to a cold block (`panic.rs`) that calls the
  matching `core::panicking` lang item with the site's `Location`. Overflow checks follow each crate's
  `-C overflow-checks`; std's `#[rustc_inherit_overflow_checks]` code follows the crate whose codegen holds the
  instance (a key of its own, `Key::inh`, when that crate's setting differs from the user crate's), and a binary
  operator on a generic operand is rustc's call of the operator trait (`expr_ops.rs`, `binary`).
- **Frames** (codegen `IR.md`, "Frame and slots"): a function whose slots do not fit the direct reach of their accesses
  is lowered again with a pool for narrow slots (`with_far_retry`, `FuncBuilder::reserve_small`), and `finish` rewrites
  what is still out of reach through a scratch area (`allow_far`). Objects of 16 MiB or more go to a huge area
  (`Base::Huge`, `reserve_huge`) so frames may pass 4 GiB; frames of 16 KiB or more probe the stack as rustc's do.
  The entry wrapper gets the same retry.

### Stack colouring

`colour.rs`: a function (not a coroutine body) whose frame objects of more than 16 bytes pass 32 KiB (`COLOUR_MIN`) is
lowered again with those objects tracked as a coroutine body's are (`CoroFx` of flavor `COLOUR`, `coro_live.rs`'s
events), and the objects whose address never escapes share room by liveness: an object is live from a write to the last
read after it, over the rebuilt control flow (`body_flow`); two conflict when one is written while the other is live,
or both are live at entry; room goes largest first at the lowest offset no conflicting object overlaps. A borrowed
object keeps its own room; an address used later than where it is computed is a borrow (`addr_deferred`), except the
copies a call's arguments are. A colouring that fails lowers the function a third time as before. For a 32 KiB channel
message: std's `zero::Channel::send` closure 920 -> 133 KB of frame, `mpmc::send` 329 -> 66 KB.

## Drops

- **Drop flags**: a local whose type needs drop gets a flag (one `I8` slot, zeroed in the function's init block) when it
  may be moved on some paths. Initialization sets it, a move clears it; at scope exit, on every path (fallthrough,
  `break`, `continue`, `return`, `?`, landing pads), the live entries are dropped behind their flags. Entries carry the
  depth they are dropped at and a creation number (`DropEnt`): deepest first, newest first within a depth, the normal
  path's order.
- **Partial moves** (`moves.rs`): a scan of the body before lowering finds the move paths of each local (fields,
  `VAR_STEP | variant` then the field, array elements, `BOX_STEP` for box contents; struct update bases; by-value method
  receivers; closures' disjoint captures; pattern bindings), each with a flag of its own (`declare_parts`). A part moved
  out sets its flag; the local's drop drops the parts whose flags are clear and frees a box whose contents moved. A move
  of the field that holds all of an enum's droppable contents clears the whole flag. Entering an arm or `let else` whose
  pattern names a variant marks the other variants as uninitialized, a `&mut` or raw borrow of the place clears that
  (rustc's drop elaboration: `issue-90752-raw-ptr-shenanigans`). Temporaries get their flags on first use.
- **Open drops** (`drop_parts`, `drop_ladder`): a partially moved value drops its remaining parts in rustc's order, as a
  ladder (while one part is dropped, the later ones are temporaries, so a panic in one drop still drops the rest). A
  temporary a pattern may move a part of is an open drop decided at the end of the statement (`Fx::open_temps`), as
  rustc's dataflow decides. Drop-flag decisions rustc makes statically are made at run time here.
- **Temporaries** follow rustc's rules by the edition of the node's span (`node_edition`: the crate of the macro whose
  expansion wrote its first token; std's `format!` is 2024 in any crate): end of statement; terminating scopes (`if` and
  `while` conditions, branches, loop bodies, arms, `&&` / `||` operands, guards); a block tail's temporaries before its
  locals in 2024, after them (as the enclosing statement's) before; `if let` scrutinees to the end of the then-block in
  2024, of the whole `if` before; `while let` per iteration; a `for` loop's head when the loop ends.
- **Lifetime extension** in a `let` reaches through extending expressions (`&`, tuples, arrays, struct literals, casts,
  block tails, `if` / `match` arms, tuple-struct and variant constructors, parentheses) into the `let`'s scope
  (`extend_to`), after its bindings; a field's or index's base only under a `&` (`place_ext`). `super let` (std's
  `pin!`) lives to the end of the extending `let`'s scope, else is held by the statement around its block
  (`hold_temps`). `let else` drops the initializer's temporaries before the `else` block; let chains drop what earlier
  `let`s bound when a later condition fails.
- **Evaluated operands** (`eval_args`, `hold_part`): while a call's later arguments or an aggregate's later parts are
  evaluated, each earlier value with drop glue is an entry, so `take(D(1), fail())` drops `D(1)`, as rustc drops
  evaluated operands.
- **Assignment** of a droppable value drops the old value first and still assigns the new one if that drop panics
  (rustc's drop-and-replace); destructuring assignment evaluates the right side into a temporary and assigns each target
  from its part (rustc's `{ let (a0, a1) = rhs; a = a0; b = a1; }`); an assignee that assigns no place (`_ = place`)
  evaluates the place and moves nothing.
- **Drop glue** per concrete type (`drop.rs`): `Drop::drop` if implemented, then the fields in declaration order (each
  an entry while the next drop, so a panic still drops the rest); an enum's active variant; arrays and slices by an
  element loop that keeps the rest as an entry; `Box<T>`'s contents before std's `Drop for Box` frees it; fields of
  packed structs from an aligned copy. `ptr::drop_in_place` calls the glue.

### Unwinding

A program that links std unwinds; without a personality (`no_std`, M1/M2) nothing here emits anything, and starting a
panic ends the process as an uncaught panic in `main` does: std's cleanup, then exit status 101 (`call.rs`,
`panic_runtime`). Codegen: `IR.md`, "Unwinding".

- **Landing pads** (`unwind.rs`): a call that may unwind while drop entries are live gets a pad (`Op::b`), emitted cold
  at the end: save the exception, drop the live entries newest first behind their flags, `_Unwind_Resume`. Pads with the
  same entries are one pad, and the drop of an entry followed by the same rest is one block shared by every pad.
- **Aborts**: a call inside cleanup gets the terminate pad (`panic_in_cleanup`). In a fn whose ABI cannot unwind (the
  foreign ABIs without `-unwind`, `#[rustc_nounwind]`: `Cx::cannot_unwind`) pads end in `panic_cannot_unwind` after the
  frame's drops; a direct call of such a fn gets no pad.
- **`catch_unwind`** (the intrinsic): `try_fn(data)` with a catching pad (`LPAD_CATCH`) that calls `catch_fn`; the
  result is 1 there, else 0.
- **The panic runtime**: `__rust_start_panic` and `__rust_panic_cleanup` call `panic_unwind`'s definitions; with
  `-C panic=abort` (`Env::panic_abort`, `cfg(panic = "abort")`) `panic_abort`'s, whose `__rust_start_panic` calls std's
  `__rust_abort`.

## Panics

Checks call the real `core::panicking` lang items, and `panic_fmt`'s `extern "Rust"` `panic_impl` is a call of the
program's `#[panic_handler]`; std's machinery prints the message and unwinds (above).

**`#[track_caller]`** (`caller.rs`): an instance of a tracking fn takes a hidden last `&'static Location`. A call passes
the caller's own when the caller tracks, else a `Location` constant for the call site (rustc's
`caller_location_span`: the first token of the outermost macro call that made the node; method calls start at the
method name). File names are rustc's: std sources as `/rustc/<commit>/library/..` (the commit and sysroot come from
`build.rs`), a crate's files relative to its root as named on the command line (`--remap-path-prefix` applied). A fn
pointer to a tracking fn, and the vtable slot of a method that tracks where its trait declaration does not, go through
a shim passing the definition's location (instance kind `TRACK`, `closure.rs`).

## Consts and statics

Compile-time evaluation (`ceval.rs`, `interp.rs`): an initializer (and its callees) is lowered into a scratch module
(`Cx::scratch_lower`; scratch modules and interpreter stacks are reused) and run on a CPU interpreter of the IR. What
comes back is a `CVal`: the bytes and, per pointer in them, what it points at (`CTarget`: a function by key, a rodata
string, a static by def, or memory of its own). The interpreter's addresses are high and region-aligned, so a word is a
pointer exactly when it falls in a region; a frame starts zeroed and the value's padding is zeroed by its type, so equal
values are equal bytes. Uses:

- **Consts** (`Cx::install`, `const_evaluated`): a use of a const item is its value, placed in the module as an
  immutable `CONTENT` item once per value (the merge keeps one per content, so equal values share an address) and
  copied; a scalar without pointers is a `Const`. An evaluation that fails (an unsupported op or import, a trap) falls
  back to calling the initializer and is not tried again.
- **Types**: array lengths, anonymous consts in signatures and fields (`TYPES.md`'s anonymous const sites; generic
  const expressions evaluated with the instance's arguments, rule 162), const parameters used as values. An anonymous
  const that mentions no generic parameter is keyed without the owner's arguments (evaluated once). A const parameter of
  a type that is not a word (`adt_const_params`) stays unevaluated in the instance's arguments and is evaluated where it
  is used; a reference in a const argument points at a copy (rustc's valtree round trip, `valtree_copy`), except in
  optimized builds.
- **Promoted constants** (`expr_cast.rs`, `promoted_const`): the operand of a promoted `&` (literals, consts, unit and
  tuple constructors, `#[rustc_promotable]` fns, and tuples, arrays, struct literals, fields, casts, operators and
  shared borrows of those; nothing that needs drop or has interior mutability, no pointer-to-integer cast:
  `nodes::Body::promotable`) is an anonymous const of the body, evaluated and placed by content: `&0u8` twice is one
  address. A const borrowed by an autoref (`CONST.len()`) is promoted the same way. In const and static initializers the
  referent goes into the data image.
- **Statics are data** (`static_value`, from `Cx::static_data`): the initializer is evaluated and written into the
  static's room, its pointers relocations; memory the evaluation made follows the value in the static's own item.
  Statics are read lazily during evaluation (a read stops the run, the static is evaluated, the op runs again), so
  statics that point at each other are data too. An evaluation that fails (extern statics, a pointer to a
  thread-local) leaves the room zero and the initializer running before `main` (the entry wrapper,
  `build_entry`). Std hello: all 34 statics `main` reaches are data.
- **Thread-locals** (`item.rs`, `thread_locals`): before the shards start, each `#[thread_local]` static gets a TLV whose
  template is its evaluated initializer (with relocations); its places are `TlsAddr`.
- **Extern statics**: one the program defines (`#[no_mangle]` or `#[export_name]` in a user crate) is that static;
  any other is the address its import is bound to (`GlobalAddr` `sub` 2). `#[used]` statics in
  `__DATA,__mod_init_func` are called first by the generated C `main`.
- **What const evaluation means differently** (`ceval_intrinsic`, only in a scratch module): `const_eval_select`'s const
  arm, the const heap (`const_allocate`), `ptr_guaranteed_cmp` as rustc's evaluator answers it.
- The evaluation keeps an explicit stack: a const needed 8 levels deep stops the evaluations under way, is evaluated
  by the outermost, and they run again, so a chain of consts of any length takes 8 native levels.

## Coroutines and async

`coro.rs`; the checker's side is `TYPES.md` rules 63-70 and 142.

- **The body** is one function (`kind::CORO`), `(self, resume argument, mode)`; states as rustc numbers them (0
  unresumed, 1 returned, 2 poisoned, `3 + k` suspended at point k). The entry (`coro_dispatch`) dispatches on mode
  (0 resume, 1 drop) and state: resume jumps behind the suspend point after restoring the frame, drop drops the entries
  live at that point; resumed after completion or a panic it calls rustc's `panic_const_*_resumed[_panic]`.
- **Suspend points**: `yield v` stores `Yielded(v)`, sets the state, saves and returns; `e.await` is rustc's desugaring
  (`IntoFuture::into_future`, a loop of `Future::poll` that yields while `Pending`). The body's value or `return`
  drops the live entries and returns `Complete(r)` (`Ready(r)`, `None` for `gen`; `async gen` returns
  `Poll<Option<Y>>`). Every call in a coroutine body gets a pad that poisons it.
- **Shims**: `Coroutine::resume`, `Future::poll`, `Iterator::next` call the body in mode 0 (`kind::CORO_SHIM`; vtables
  too), drop glue calls it in mode 1. An `FnOnce` / `AsyncFnOnce` call of an `async` closure returns its by-move future
  (`kind::CORO_MOVE`), which calls the closure's body and awaits its future. An `async fn`'s pattern parameters are bound
  inside the future from the captured argument.

### Coroutine layouts

A coroutine is laid out as rustc lays it out (`coro_live.rs`, `concorde-layout` `calc_coro.rs`), so `size_of_val` of
a future is rustc's: the upvars, a tag of the smallest unsigned integer for `3 + suspend points - 1` states, the saved
locals live across more than one suspension (or in conflict with another point's) in that prefix, each point's other
locals overlapping after it, no niche.

- **Objects** (`Base::Obj`): every object of the body, its upvars and its tag are numbered; every access is an `AddI`
  that `finish` patches (from the coroutine for a saved object, a frame address otherwise). The lowering records the
  events of each object (`CoroFx::events`): reads, whole and partial writes, borrows, the end of its storage (a scope,
  a statement, a dropped temporary), moves of all of it, where it is made.
- **Analysis** (rustc's `locals_live_across_suspend_points`, `compute_storage_conflicts`): constant propagation folds
  branches on drop flags whose value is known (rustc keeps a flag only where a drop is conditional); liveness of frame
  bytes and of objects; storage requirements (`MaybeRequiresStorage`), borrowed objects. A suspension saves the objects
  live there that need storage (borrowed ones too in `static` coroutines and `async` bodies) and the frame bytes live
  there. A read of an object whose storage may have ended is an error, never a lost value. `CoroShape` is what a scratch
  lowering measures (`measure_coros`, the first time a shard lays out a type containing the coroutine) and the real
  lowering must arrive at.
- **Which drop flags are kept** follows from which drops share code, as in rustc's drop trees (`Fx::dropping`,
  `drop_in_order`).
- Not as rustc: a temporary without drop glue that is never borrowed has no end of storage (liveness alone decides);
  slots live across a suspension are always in the prefix; Concorde's own temporaries are saved where rustc saves a MIR
  temporary of the same size, mostly.

### Async drop

`async_drop.rs`: in an `async` body a value whose type needs async drop (`Cx::needs_async_drop`: it implements
`AsyncDrop`, or a field, element, box's contents or box allocator does) is dropped where it goes out of scope by
awaiting its glue inline: `<T as AsyncDrop>::drop(Pin<&mut T>)` awaited in place of `Drop::drop`, then its fields.
Landing pads, the drop paths of a dropped future and all sync code drop synchronously. `async_drop_in_place::<T>`'s
future runs the glue. Not done: a coroutine's own async drop (dropping a suspended future runs its locals' async
destructors in rustc), and rustc's sizes of the async drop futures.

## Calls, closures and objects

- **Calls** (`call.rs`): fn, method, closure, fn-pointer and virtual calls; a struct with its own `Fn*` impls (and a
  reference with one) is called through the impl with the arguments as one tuple; `Fn*` methods named as methods or
  paths go through the `closure_once` shim's untupling; builtin `Fn*` impls of fn pointers, fn items and closures in
  vtables get shims in the dyn-call convention (`lower_once_shim`); fn pointers called through `F: Fn*` go through
  rustc's `FnPtrShim`. `become` (`tail_call`) drops every live entry, then `TailCall`; when an argument or the result
  would live in the frame it is an ordinary call.
- **Closures** (`closure.rs`): captures as fields (by value, by reference, disjoint fields in 2021); `FnOnce` bodies own
  their by-value captures; closure-to-fn-pointer shims (`REIFY`); `Clone` of tuples and closures clones the fields.
- **Virtual calls and vtables** (`dynobj.rs`): vtables per (concrete type, trait ref), slots in rustc's order
  (`vtable_segments`, rustc's `prepare_vtable_segments`), drop, size and align first; supertrait vptrs for upcasting
  (`upcast_meta`: keep the pointer when the target's vtable is a prefix, else load the vptr). A smart-pointer receiver
  passes the data pointer (`dyn_receiver`); a by-value `self` method on a `dyn` value goes through rustc's `VTableShim`
  (`VSHIM`); a trait method of `dyn Trait` as a fn pointer is rustc's `Virtual` instance reified (`VIRT`).
  `try_as_dyn`'s `trait_info_of` is the vtable when the type implements the trait by an impl that holds for any
  lifetimes, else null (`implements_dyn_reflect`).
- **Unsizing** (`TYPES.md` rules 22-24, 63, 100, 102): `CoerceUnsized` structs, struct tails, `dyn` with no principal,
  raw pointers; a `Box` local unsized by value is moved.
- **The allocator shims**: `__rust_alloc` and friends call the `#[global_allocator]` static's methods or std's `__rdl_*`;
  the error handler is std's `rust_oom` (alloc's default without std) (`call.rs`, `allocator_shim`).

## Intrinsics and runtime pieces

- **Intrinsics** (`intrinsics.rs`, `intrinsics_bits.rs`): inline where rustc's codegen is (`size_of`, `transmute`, the
  copies as `memcpy` / `memmove` / `memset`, bit counts, wrapping / checked / saturating arithmetic,
  `discriminant_value`, `needs_drop`, `type_id`, `type_name`, `compare_bytes`, `ptr_mask`, `vtable_size` /
  `vtable_align`, every `atomic_*` as seq_cst LSE atomics, `catch_unwind`, `abort`, `assume`, `black_box`, ...); float
  math through libSystem's libm (`sqrt`, `powi`, `fma`, roundings; `%` as `fmod`), `maxnum` / `minnum` semantics for
  `f64::max` / `min` (`lane_fmax`); `assert_inhabited` / `assert_zero_valid` / `assert_mem_uninitialized_valid` as
  rustc's lax validity check (`init_check.rs`). `type_name` names closures and coroutines as rustc does
  (`krate::f<u8>::{{closure}}`).
- **128-bit integers** (`wide.rs`, `wide_ops.rs`): arithmetic with overflow checks on 64-bit limbs, division through
  libSystem's `__udivti3` and friends (the interpreter emulates them), shifts on halves, `i128` to float through
  compiler-rt.
- **`f16`** (`half.rs`): values are their 16 bits; arithmetic widens to `f32` and rounds back, casts use `fcvt`.
- **`f128`** (`quad.rs`): values are their 128 bits; arithmetic and comparisons call compiler_builtins' soft-float
  functions, `%` and the roundings libm's `*f128`. A deliberate difference: rustc 1.99.1 passes `f128` to libSystem's
  long-double functions (`fmodl`, `sqrtl`..), which take `f64` on this target, so its results depend on register
  contents; Concorde keeps the correct ones. Literals are converted exactly from their decimal text.
- **SIMD** (`simd.rs`, `simd_lanes.rs`): `core::intrinsics::simd` lane by lane (arithmetic, compares, shuffles,
  reductions, casts, gathers and scatters, masked loads and stores, bitmasks, the float functions through the scalar
  lowering). **SVE** (`sve.rs`): tuples, casts within lanes, `select`.
- **core_arch's LLVM intrinsics** (`llvm.rs`, `arch_table.rs`): every fn of an `extern "unadjusted"` block (NEON, SVE,
  CRC32, AES/SHA/SM, `rndr`, MTE, ...) is the machine code rustc 1.99.1 emits for it, from a table of 2,687 entries
  generated by `tools/archgen.py`: it parses core_arch's declarations, compiles a wrapper per (link name, signature)
  with rustc -O and keeps the instructions; an LLVM `immarg` is compiled for every value core_arch allows and fitted to
  bit fields of the code. Lowering (`arch_call`) checks the signature, evaluates the immediates, places the arguments in
  the C convention's registers (`x`, `v`, `z`, `p`), emits the words with `Insn` and reads the result. The table is
  reproducible; rerun the generator when the toolchain changes. `#[rustc_legacy_const_generics]` calls put the legacy
  argument in the const generic.
- **`format_args!`** (`fmt.rs`): 1.99's `fmt::Arguments` (the byte template, one `rt::Argument` per placeholder).
- **`offset_of!`** (`offset_of.rs`): a small parser over the macro's tokens (paths with generic arguments,
  references, pointers, tuples, arrays, slices, `dyn`), names resolved by last segment, fields and tuple indices,
  enum variants. Not done: the enclosing fn's generic parameters.
- **Externally implementable items** (`eii.rs`).

## Symbols

Executables carry a symbol table (codegen `IR.md`, "Symbols") with rustc's v0 mangling (`mangle.rs`, `SymCx::symbol`),
so std's backtraces name frames as in rustc's build (`tests/m9`). Only what the executable keeps is named: at the end of
lowering `worklist::symbols` works out the dead-strip plan (`Funcs::reachable`, which code generation then takes) and
names the kept functions with the interner that holds their arguments (the shards keep theirs past the merge,
`shards::done::Namer`); what `main` reaches is named beside the merge. Per instance kind: drop glue is
`core::ptr::drop_glue::<T>`, shims `{shim:reify#0}` / `{shim:vtable#0}`, closures `{closure#N}`; `#[no_mangle]`,
`#[export_name]` and `#[rustc_std_internal_symbol]` names as written. Differences from rustc's backtraces: no
`file:line` under std's frames (no DWARF), frames of callees rustc inlines even at `-O0`, late-bound regions erased.

## Flat lowering

`CONCORDE_FLAT` (off by default; `flat/`): the per-function emission as a data-parallel pass, so it can run on the GPU.

- **The walk** (`flat/build/`, CPU, in the shard where the drain would call `Fx::lower_key`): an `ITEM` instance's typed
  body walked as the lowerer walks it, making every query of the world the lowerer makes in the same order (types,
  layouts, drop needs, instances, function ids, promoted data, `Location`s), writing a flat program (`prog.rs`) of the
  lowerer's helper and `FuncBuilder` calls instead of ops. The decisions read off the body come from the same code as
  the lowerer's (`nodes::Body`). Where the lowerer would take a path the walk does not cover, the walk stops before
  anything the lowerer would not do, so what it did is a prefix of the lowerer's work; data it added is undone. A pass
  over the node kinds and callees stops most such walks before their first query. Covered: literals, locals, paths,
  calls (direct, method, virtual), constructors, the common intrinsics, `#[track_caller]`, operators with their checks,
  casts, fields, `&` with promotion, `if`, loops, `break` / `continue` / `return`, plain assignments, tuples, arrays,
  strings, blocks, `let` of a plain binding, destination passing where its instructions can, without drops.
- **Emission** (`flat/twin/`, `shaders/flat*.metal`): one thread per function runs its program twice, a count pass and,
  after a scan, an emit pass, allocating slots and blocks as `FuncBuilder` does: the ops are the lowerer's. The Metal
  kernel (`fl_run`) is the twin line by line; fuel is one step per loop iteration, at most two per program word, the
  walk keeps programs under 8,192 words, and a batch is cut so its worst case stays under 25 ms. A thread of its own
  emits sealed shards (`emit.rs`); the merge copies flat functions to where the lowerer's would go.
- **Modes**: `check` lowers everything with the lowerer and compares the twin's ops function by function (the gates'
  `flat:` line must say 0 different); `twin`; `gpu` (batches of at least 4,096 functions on the GPU, the rest through
  the twin); `gpucheck` (both, compared batch by batch; `CONCORDE_FLAT_GPU_ALL=1` sends the last batch to the GPU too).
  `twin` and `gpu` give the same executable as the lowerer alone.

Std hello: 34,160 functions walked and equal. It does not win yet: the walk must make every world query the lowerer
makes, and those (layouts met for the first time in a shard, substitution, instance resolution, `Location`s) are most
of lowering's time; emission, the part the GPU takes, is 10-15%. Measured on the CPU lowerer (std hello, summed over 16
shards): repeats within a shard are already cheap (memoizing `mono` across a shard cut its calls 295k -> 122k without
moving the time), and the first computations duplicated across shards are worth about 30 ms summed, about 2 ms of wall.

### GPU lowering: what would make it win

1. A layout table built once per build (type id to size, alignment, scalar class), read by the kernel, with
   substitution as a gather for generic instances; then the walk reduces to the calls.
2. Each (callee, generic arguments) resolved once per build, between the rounds of a GPU-driven worklist, not per call
   per shard (`MIDDLE.md`'s mono worklist).
3. Then the per-node decisions on the GPU: count, scan and emit per typed node (an Euler tour of enter, between-children
   and exit events, positions from the arena's pre-order), drop elaboration as its own pass (scope exits with prefix
   sums of drop counts), the CPU writing per-node facts only.
4. No copies: the shards write programs into shared Metal buffers and the merge reads the GPU's output in place.
5. Coverage: drops, `match` and patterns, closures, aggregates, `format_args!`, indexing, 128-bit values, unsizing, the
   other intrinsics and instance kinds.

## Not done

- Rust `extern "C"` fns called from C with aggregates; fn pointers to C-variadic foreign fns; foreign statics read during
  const evaluation.
- Closure captures and `IntoIterator` method dispatch ignore the edition in the checker (2015/2018 capture whole
  variables; `array.into_iter()` before 2021).
- Inline `asm!` (expands to nothing).
- Async drop of a coroutine itself; rustc's sizes of async drop futures.
- `#[rustc_inherit_overflow_checks]` instances per crate (rustc's per-crate instances); two const arguments written
  apart are two instances even when their values are equal (rustc's valtrees make them one).
- `#[rustc_align]` on functions (no function alignment in the back end).

## Designs replaced

- **Lowering in rounds** (the shards lowered a round's new instances, then waited for each other before the next):
  730 functions were lowered twice in std hello and every round ended with its slowest shard; claims without rounds
  took the lower stage from 49.8 to 36.0 ms (median at load 9). Last commit with rounds: `63e711a0`.
- **Coroutine bodies in one area** (every object of the body in a body area of the coroutine, the whole frame copied in
  and out at each suspension): simpler, but sizes were not rustc's (`size_of_val` of futures) and even a coroutine with
  nothing live took tens of bytes. Last commit: `d68558ea`.
- **Switches for destination passing and stack colouring** (`CONCORDE_DEST=0`, `CONCORDE_COLOUR=0`): off, neither
  changed build time beyond noise (docs/SPEED.md); both are always on now.

## Testing

- **The M sets** (`crates/concorde-driver/tests/m*`, `run_m1.py --set mN`): M1 `no_std`, M2 core with panics, M3 std
  hello world and friends, M4 regression programs (one per fixed miscompile), M5 SIMD and wide floats, M6 unwinding (a
  program names its edition with `//@ edition: N`), M7 drop order (`//@ editions: 2015 2021 ..`, one run per edition),
  M8 coroutines and async, M9 backtraces, M10 several crates, M11 test programs, M12 proc macros. Each compares stdout,
  exit status and (for M6-M8) stderr with rustc's build.
- **The cargo corpus** (`tools/cargo_corpus.py`): real crates built with Concorde as `$RUSTC`.
- **Finding a miscompile in a real crate**: build its source as one program (its `src/` with a `main` appended, `concorde
  build lib.rs --cfg 'feature="std"'` beside `rustc` of the same file) with a signal handler that prints
  `std::backtrace::Backtrace::force_capture()` (Concorde's builds symbolize their frames); `MallocScribble=1` makes a use
  after free fail where it happens.

### Differential fuzzing

`crates/concorde-driver/tools/fuzz/`: `gen.py SEED` writes a random, deterministic, terminating program rustc accepts
(about 97% of seeds; `fuzz.py` discards the rest), aimed at where miscompiles were: moves and partial moves (fields,
boxes, by-value receivers, struct update syntax, closure captures, patterns, `let else`), drops, coercions (unsizing,
deref coercions the expected type decides, reborrows, raw pointers, fn items and closures to fn pointers), generic calls
whose parameters the checker infers, `match` with bindings and guards, `?`, and panics under `catch_unwind`; the
docstring of `gen.py` has the model behind it. `fuzz.py --seeds A:B --jobs 4` builds each program with both compilers
and compares stdout, exit status and stderr; a mismatch is saved under `OUT/cases/<verdict>-<seed>/`, and `--reduce`
shrinks it while the verdict stays. The gates run seeds 5024-5047; a changed `gen.py` changes the programs, so check
the seeds again then.
