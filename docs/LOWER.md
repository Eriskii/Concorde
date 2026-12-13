# Lowering: typed bodies to codegen IR, and the road to hello world

Everything between the type checker (`concorde-check`, `docs/TYPES.md`) and the back end (`concorde-codegen`, its
`IR.md`). Read `ARCHITECTURE.md` (especially "GPU safety": this stage is built CPU-first in Rust, and its GPU version
comes later with budgets from measured maxima) and `IR.md` first.

## What lowering is

Input: typed bodies, meaning per node a type, method callees with generic args, adjustments (autoderef, autoref,
unsize, reborrow, never-to-any), pattern binding modes, and closure kinds and captures. Plus the world: signatures,
impls, the trait solver's instance resolution, lang items.

Output: `concorde-codegen` IR, i.e. functions of 16-byte ops over stack slots, plus rodata, data, imports and the
entry function.

There is no MIR in between. Each (body, substitution) instance is lowered straight from the typed tree to IR,
because the IR is already a stack-slot language. The things MIR exists for are handled like this:

- **Drops:** decided at lowering time by scope, with drop flags (below).
- **Borrow checking:** runs off the critical path over its own representation of the user crate only (std is
  known-good), and comes later.
- **Optimization:** none at this level. Output only has to be roughly `-O0` quality.

## Monomorphization

A CPU worklist for now (`concorde-lower/src/worklist.rs`), a GPU-driven loop later (`MIDDLE.md`). Every body is checked
before lowering starts (`concorde-check`'s `exec::run_typed`); lowering reads the typed bodies and never checks on demand.

1. **What `main` reaches:** the user's `main` (plus `#[panic_handler]`), the compiler-generated C `main` that calls
   `std::rt::lang_start`, the lang items codegen needs and the allocator shims (below). Lowering an instance emits
   calls as (callee def, concrete generic args); each goes through the solver's `resolve_instance` (impl method,
   provided default, virtual call or shim), then into a dedup table keyed by (def, interned args), which assigns a
   function id. Statics referenced along the way get their initializers lowered too. A static's value is data,
   evaluated at compile time ("lower4" below); of the statics `main` reaches, those whose evaluation fails are
   initialized before `main`, in the order they were first referenced. Serially
   (`CONCORDE_LOWER_SHARDS=1`) this is phase A, a worklist walk from the entry, before phase B lowers every other root
   and the instances they need.
2. **Everything, once, without rounds** (`concorde-lower/src/shards.rs`, `shards/claim.rs`, `Opts::shards` = 16 in
   the driver, at most one per thread): every non-generic fn, assoc fn, const and static initializer of every crate the
   program links is a root, and the generic instances, closures, drop glue and shims they need are lowered too, each
   function exactly once. Each shard copies the starting state (`main` and the `#[panic_handler]` declared, nothing
   lowered: instance table, interner; the ADT table is shared) and the module's function ids, images, imports and
   thread-locals but none of its ops or blocks (`merge::fork`: a shard's ops and blocks start at 0, no function names
   another's block, and the merge places them after the base's), and runs on a thread of its own until
   no work is left anywhere (the threads are started in a tree, four from the driver's thread). The roots are one
   queue in root order that all shards take runs of consecutive roots from: each run a 32nd of what is left (at least
   16 roots), so the first runs are long (related roots together) and the last short (the shards end together); shard 0
   also takes the starting worklist. A root is only declared where it is referenced; it is lowered from its run. An
   instance is claimed by the first shard to need it, in a
   set all shards share, keyed by canonical form (`canon.rs`: interner ids of the shared prefix as they are, what a
   shard added spelled out field by field); the claiming shard queues it on its own deque and every other shard only
   declares it. A shard takes its own claims last first (it lowered their callers last: its caches are warm), then the
   next run of roots; with none left it takes another shard's oldest claim, reading the key back into its own interner
   (`canon::decanon`). Nothing waits for a round to end: an idle shard sleeps until work
   is queued, and the work ends when no shard works and nothing is queued (a count of tokens, `claim.rs`). Std hello:
   21.7k instances claimed, about 700 claims taken from another shard, no function lowered twice
   (the rounds before lowered 730 twice). An instance without a canonical form is lowered by each shard that needs it
   (none in std since `FnOnce` shims have forms).

   Which shard lowered what depends on timing, so `merge.rs` places everything by what it is: the base's functions
   keep their ids, then the roots the shards lowered in the roots' order, then the claimed instances in the order of
   their canonical forms (kind and def first; ordered beside the work by the thread that waits for it,
   `ClaimOrder`), each function's ops and blocks in that order, copied and rewritten on one thread per shard. Every
   shard logs the data items it makes (`Cx::items`, `merge_data.rs`): rodata strings and immutable data items
   (`Location`s, vtables) are kept once per content (relocation targets in merged terms) and laid out by a hash of
   their content, statics once per def in def order, promoted constants by the function that made them and their
   place in it; imports by name. The data is laid out while the ops are copied; then each copy thread points its
   functions' data addresses at it. For code generation the merge also lists the data items it places
   (`ModuleBuf::data_items`) and, as it copies them, measures the functions: each one's instruction words, whether it
   has landing pads, and the functions and data items it refers to (`ModuleBuf::measured`), so the back end dead-strips
   and places them without reading their ops first (codegen `IR.md`, "Dead-stripping"). The output is the same for any
   shard count above one and any thread count, on every run (std hello's executable is identical for 2, 3, 5, 7, 16 and
   32 shards and 4, 9 and 16 threads); against
   the rounds it replaces, every function's ops are the same (61,538 functions, op codes, types and flags compared by
   name), in a different order, and the images are smaller (rodata 285 -> 168 KB, data 349 -> 247 KB, 11,803 -> 8,721
   relocations: the shards' copies are merged).

   What `main` reaches then comes from replaying the shards' logs (`refs.rs`): each shard records, per function it
   lowers, every `func_id` call (hit or miss), every static it addresses and every vtable it uses (a vtable's functions
   are recorded once, with the vtable); the replay walks those logs from the entry over the merged ids exactly as phase
   A's worklist walked the program, so the reached functions (and the stubs among them) and the statics initialized
   before `main`, in order, are phase A's (std hello: 3,084 functions, the same 31 of 78 statics in the same order).
3. Vtables are emitted per (concrete type, trait) the first time an unsize to `dyn Trait` is lowered, with slots in
   rustc's order (`resolve_instance` already numbers them), plus drop, size and align.
4. **On the macro host's lowering** (`prior.rs`, 2026-12-13, agent "pmshare2"). A program and its macro host share one
   world (docs/ARCHITECTURE.md, "Proc macros"), whose host part is a prefix of the program's: the same defs, but the
   program's interner spells the host's types again (`concorde_check::remap`). The host's lowering keeps what a later
   lowering starts from (`Opts::keep`, `Stats::prior`): its main context's interner, the shards' shared prefix of it,
   every claimed instance's canonical form with its merged id (the claims of `shards/claim.rs`) and the start's
   instances, the roots by def, its statics and thread-locals, the shards' reference logs, its stubs and counts. Its
   module goes through code generation and comes back as lowering left it (the driver's `codegen::Undo`: the stubs and
   the imports bound to `abort` undone, the program decides them again). The program's lowering (`Env::prior`) takes
   that module as its base when it lowers std as the host did (`prior::Settings`: the same `#[panic_handler]` and
   `#[global_allocator]`, no exported fns, the same `-C panic` and overflow checks; else, and on one thread or with
   `CONCORDE_FLAT`, a fresh module and everything lowered again):
   - a key is the host's function when its canonical form, written in the host's terms (`prior::HostOlds`: a type of
     the program that is one of the host's prefix types by the host's id, the remap's inverse; a list by the host's id
     when the host's prefix holds the same words; the rest spelled out; defs in the host's numbering), is one of the
     host's (`OnPrior::find`, in `Cx::func_id` before anything is declared): exactly when the instance is the same. A
     key with no form (an anonymous const) is lowered again. Const evaluation sets the prior aside (a scratch module
     holds none of its functions);
   - the host's statics and thread-locals are this lowering's from the start (one room per static, one variable per
     thread-local); only the program's crates' thread-locals are added;
   - only the roots the host did not lower are queued; the shards fork the base without its ops (`merge::fork`), and
     the merge places their functions after it; the replay of what `main` reaches walks the host's logs for the host's
     functions (`refs::replay`; the start's references, hits included, are logged as its start), the statics' values
     and initializers of the host's count; the merge's measured functions cover the host's, those between (the host's
     entry, the program's start: measured here) and the program's (`prior::measured`), so the strip plan and the back
     end read no op of theirs; a kept function of the host's is named as the host's executable named it, else from its
     key read back into this interner (`OnPrior::key_of`).

   The derive program of docs/SPEED.md ("One world"): 33 functions lowered for the program, 66,220 from the host;
   lowering 39 -> 5.5 ms. Its typed bodies are taken lazily (`concorde_check::remap::LazyBodies`, `Session::body`):
   the host's types are mapped up front, each body when lowering first reads it. The host's panic locations name its
   root `concorde_pm_host/host.rs`, not its scratch directory (whose name changes from run to run: its rodata is the
   program's too). `CONCORDE_PM_SHARE=check` lowers everything again.

   **The host's own lowering in two parts** (2026-12-13, agent "pmshare3"; concorde-driver `back.rs`, `Handoff`). The
   host's executable needs only what its `main` reaches, the program's lowering everything: the host lowers first with
   no roots (part A: the start's worklist and what it reaches, about 12k of 66k functions, each a claim; `Opts::keep`),
   generates and starts its executable from that module, and hands the program's front its context, loader output and
   expander; then, on its own thread beside the program's front, it lowers the roots and instances part A does not have
   on top of it (part B: `OnPrior::same_world`, the prior machinery above with identity maps; its module is part A's
   with code generation undone) on half the shards, with a context of its own and a copy of the expander made beside
   the host's check (`Expander::reading_copy`). Part B's kept lowering covers both (`prior::chain`): part A's claims
   with their forms written again relative to part B's prefix (read back into part B's interner, in the order of
   their functions, so that what that interns is the same on every run), part A's functions without arguments (a
   claim that is a plain item is found by def too, `Prior::of`, so part B's roots skip what part A lowered) and part
   A's reference logs after part B's (as the replay numbered them). The program's lowering takes it as before
   (`HostTyped::pending`: it waits for it where it takes the host's typed bodies). Every body is still lowered once per
   run. `CONCORDE_PM_SPLIT=0` lowers everything in one part before the host starts; `CONCORDE_PM_REST_SHARDS` sets
   part B's shards.

**Failures are counted, never hidden.** An instance that fails to lower (an error or a panic of the lowerer, or an op
without a stencil) has its partial ops rolled back and becomes a trap stub (`Prologue; Trap`), recorded with its reason
and whether `main` reaches it. The driver applies the same policy to functions the back end rejects and to functions
that call a libSystem symbol that does not exist. A failure in the user crate is a build error (except in
`concorde scoreboard`). `concorde build --timings` prints the counts and the most common reasons per stage.

Generic bodies are type-checked once. Substitution happens at lowering time: every type a node carries is
substituted and normalized (projections) before layout. Cache layouts and normalizations per concrete type.

## Layout

Use rustc's algorithm, so `size_of`/`align_of` and documented layout guarantees match. Programs print sizes, and
std relies on niche layouts, e.g. `Option<&T>` and `Option<NonNull<T>>` are pointer-sized.

- **Scalars and pointers:** thin pointers are one word. Fat pointers (`&[T]`, `&str`, `&dyn Tr`) are a scalar
  pair (data, metadata).
- **`repr(Rust)` structs:** reorder fields by descending alignment, as rustc 1.99 does, including its rule for
  where the largest niche goes.
- **`repr(C)`, `repr(transparent)`, `repr(packed(N))`, `repr(align(N))`** follow their documented rules.
- **Enums:** pick the smallest of tagged and niche-filled layouts, as rustc does: tag integer type from
  discriminant range or `repr(int)`, niche candidates from field scalars with invalid values (bool, char, NonZero,
  references, `NonNull`, enums with spare discriminants).
- **Unions, arrays, tuples, closures** (captures as fields), **`!` and ZSTs** follow rustc's rules as well.

Oracle: a `layout` dump in concorde-oracle (size, align, field offsets, variants, tag and niche) for every concrete
type the oracle's mono items use. Add it.

## Calling convention

- **Internal Rust ABI:**
  - A value of at most two words that is a scalar or scalar pair travels in registers: one word per register, or
    two for pairs and I128.
  - Anything larger goes by pointer to a caller-made copy.
  - Returns of more than two words use sret, a hidden first pointer argument.
  - ZST arguments are dropped from the signature. This is our own ABI, and it only has to be consistent with
    itself.
- **`extern "C"`** (calls into libSystem, and std's `extern "C"` functions) follows AAPCS64 via the IR's
  `Arg`/`ArgS`/`ArgF`/`ParamF`/`RetValF`. Aggregates by value in calls of foreign fns (`cabi.rs`, 2026-12-12
  "sweep2"): a homogeneous float aggregate (one to four `f32`s or `f64`s, nesting flattened) in that many SIMD&FP
  registers (`VLd` / `VSt`), any other one of at most 16 bytes as one or two words of its memory image in general
  registers, a larger one by pointer to a caller-made copy; results back from `x0:x1` / `v0..v3`, or through memory
  the caller gives in `x8` (`Insn` `mov x8, xN`); zero-sized ones are not passed. Every argument is made ready before
  the first register is set. Not done: Rust `extern "C"` fns called from C with aggregates (they take the internal
  ABI), an aggregate that no longer fits the remaining registers (an error), foreign statics of other libraries and
  fn pointers to C-variadic foreign fns (`no body`; other foreign fns as values call through `lower_foreign_shim`).

## Expressions, places and drops

- **Places** (locals, fields, derefs, indexes, downcasts) lower to an address computation plus `Load`/`Store`/
  `Memcpy` by size. Values of at most 8 bytes, or 16 for I128 and pairs, live in slots; aggregates live in frame
  objects addressed with `FrameAddr`.
- **Rust semantics the IR leaves to us:** overflow checks (debug semantics, since `rustc` without `-O` has
  `debug_assertions` and overflow checks on), division by zero and `MIN / -1`, shift overflow, array bounds checks,
  and `unreachable`/`unwrap` paths. All are explicit compares plus calls to the matching `core::panicking` lang
  items, exactly as rustc lowers them, with the same panic messages and locations (`#[track_caller]`: pass a
  `&'static Location` built in rodata).
- **Drops:**
  - Every local whose type needs drop glue gets a drop flag (one I8 slot) when it could be moved on only some
    paths.
  - Initialization sets the flag; a move out clears it. At scope exit, on every path (fallthrough, `break`,
    `continue`, `return`, `?`), the local is dropped if its flag is set, in reverse declaration order.
  - A partial move out of a struct field uses a flag per field path.
  - This is what rustc's drop elaboration computes statically, so the behavior is the same; at `-O0` the flags
    cost nothing that matters.
  - Temporaries follow rustc's temporary-lifetime rules: end of statement, extended in `let` initializers, the
    tail-expression rules of edition 2024 (by the edition of the span). The details: "Phase 2: unwinding" below, round
    4.
  - A box value that a builtin deref adjustment makes a temporary (`Box::new(Box::new([1, 2])).into_iter()`, the
    method found through the box) is recorded in `Fx::box_temps` with its contents' place; a move of all of the
    contents (`note_temp_move`) frees the box without dropping them (`note_temp_box_move`). A box that is all of such
    a temporary's contents counts as that temporary: its own allocation leaks when the innermost contents move (no
    double drop; rustc frees it). The contents were dropped twice before: a crash, or garbage read from the freed
    buffer ("complete4", 2026-12-12; the flat walk bails on box derefs, so it is unaffected).
- **Drop glue** is generated per concrete type: call `Drop::drop` if implemented, then drop the fields in
  declaration order. Enums drop the active variant's fields; `Box`, `Vec` and friends get theirs through their std
  `Drop` impls.

## Panics

1. **Phase 1, abort semantics** (no_std programs, and std programs before 2026-12-12): a panic runs std's normal panic
   machinery (`rust_begin_unwind` -> hook -> prints "thread 'main' panicked at ..."), then the unwind step exits with
   101. That matches rustc's behavior except when `Drop` impls print during unwinding or `catch_unwind` is used.
2. **Phase 2, real unwinding** (built 2026-12-12, below): std's `panic_unwind` calls libunwind's
   `_Unwind_RaiseException` (in libSystem). That needs `__unwind_info` (the same frame encoding for every function,
   built by a scan in codegen), an LSDA per function with landing pads (call-site ranges to landing-pad blocks that run
   the scope's drops and resume), and std's `rust_eh_personality`, which we compile anyway.

### Phase 2: unwinding (2026-12-12, "unwind")

A program that links std unwinds: `lower_all` makes std's `rust_eh_personality` the module's personality
(`ModuleBuf::set_personality`: a rebased pointer to it in `__DATA`, the unwind table's personality 1). Without one (no_std
programs, M1/M2) nothing below emits anything and the output is unchanged. Codegen: `IR.md`, "Unwinding".

- **Landing pads** (`unwind.rs`): a call that may unwind (`emit_call`, drop glue and `Drop::drop` calls, check panics)
  while drop entries are live (locals, temporaries, parameters, a `FnOnce` closure's captures: `scopes` and `temps`)
  gets a landing pad in `Op::b`. The pads are emitted at the end of the function, cold: save the exception (`RetVal`),
  drop every live entry newest first (each behind its drop flag, as a scope exit does: an entry not initialized yet or
  moved out is skipped), call `_Unwind_Resume`. Newest first is the lowerer's own scope-exit order (a temporary is
  flushed by its statement, a scope's locals at its end); entries carry a creation number (`DropEnt::seq`). Pads with
  the same live entries are one pad, and the drop of an entry followed by the same rest is one block shared by every
  pad that ends that way. A check's panic block keeps the pad of its site.
- **Aborts**: a call inside cleanup code gets the terminate pad, `core::panicking::panic_in_cleanup` ("panic in a
  destructor during cleanup", then std aborts). In a fn whose ABI cannot unwind (`extern "C"` and the other foreign
  ABIs without `-unwind`, `Cx::nounwind_abi`), the pads end in `panic_cannot_unwind` instead of resuming (rustc 1.99 runs
  the frame's drops first), and a call without live entries gets that abort as its pad. `#[rustc_nounwind]` fns are
  treated the same (`Cx::cannot_unwind`, rustc's `fn_can_unwind`), and a direct call of a fn that cannot unwind gets no
  pad (rustc's `UnwindAction::Unreachable`). A call of a `C-unwind` import gets a pad (a foreign exception unwinds
  through it).
- **`catch_unwind`** (the intrinsic): `try_fn(data)` with a catching pad (`LPAD_CATCH`) that calls
  `catch_fn(data, exception)`; the result is 1 there, else 0. `std::panic::catch_unwind`, `lang_start`'s catch of `main`
  (exit status 101) and spawned threads (`join` returns `Err`) go through it.
- **The panic runtime**: `__rust_start_panic` and `__rust_panic_cleanup` (declared `extern` by std) call `panic_unwind`'s
  definitions, `__rust_drop_panic` and `__rust_foreign_exception` std's (`internal_symbol`). With `-C panic=abort`
  (`Env::panic_abort`; the user crate then has `cfg(panic = "abort")`) they call `panic_abort`'s, whose
  `__rust_start_panic` calls std's `__rust_abort`: the hook prints the message, then the process aborts (SIGABRT)
  without unwinding.
- **Evaluated arguments** (`eval_args`): while a call's later arguments are evaluated, each earlier one that is a
  value with drop glue is a drop entry (always initialized: a constant 1 is its flag), so `take(D(1), fail())` drops
  `D(1)` and `x.with(fail())` the moved `x`, as rustc drops evaluated operands; the call takes them. Fn, method, closure,
  fn-pointer and virtual calls. The parts of a struct literal, tuple or array being built are held the same way
  (`hold_part`).
- **Drop order** (`live_ents`, 2026-12-12 round 2): entries carry the depth they are dropped at, and pads and returns
  drop the live ones deepest first, newest first within a depth, the normal path's order. A block's tail temporaries
  follow the defining crate's edition (`Cx::edition_of`, `block_expr`): 2024 drops them before the block's locals, 2021
  and older after them (their depth is the enclosing scope's); the lowerer used the 2024 order for every edition, which
  showed in programs that never panic (most code is 2021 or older; std's crates are 2024, gimli, object and others
  older). A `return` drops the live temporaries too (`let n = f(&D(1))?` leaked `D(1)` on the error path), and a
  scope's locals stay entries while they are dropped (a panic in one drop still drops the others).
- **Drop glue** of a struct, tuple or closure: while its fields are dropped in order after `Drop::drop`, each is a drop
  entry behind a flag, so a panic in `Drop::drop` or in a field's drop still drops the fields after it; an array or
  slice's element loop keeps the rest (a slice behind a flag) as an entry, so a panic in an element's drop drops the
  elements after it (a second panic there aborts, as in rustc).
- **Thread-locals** (`item.rs`, `thread_locals`): `#[thread_local]` statics were plain statics, so every thread shared
  one copy (a spawned thread aborted with "current thread handle already set"). Before the shards start, each gets a
  TLV whose template is its initializer evaluated at compile time (19 in std hello, all evaluated), and its places are
  `TlsAddr`.
- **Fixed on the way**: an overloaded deref of a value (`match *LOCK.read().unwrap()`) leaked the value (the read guard,
  so `set_hook` after a caught panic deadlocked); `[x; _]` takes its length from the type it coerces to (panic_unwind's
  `private: [ptr::null(); _]`); three checker rules (`TYPES.md` 36-38: raw pointer unsizing, lifetime bounds in body
  types, aliases of projections).
- **The flat walk** stops at fns that cannot unwind (their calls all get pads), at calls with an argument but the last
  that needs drop (`eval_args`) and at aggregates with such a part (`hold_part`); the functions it covers have no drop entries, so no pads (`flat check` stays
  at 0 different).
- **Tests**: `tests/m6` (`run_m6.py`: stdout, stderr without thread ids and backtrace frames, exit status; a program
  can name its edition with `//@ edition: N`), 14 of 17: e01/e02 (tail temporaries under 2021 and 2024), u12 and u13
  (arguments and aggregate parts), u15 (a foreign exception) included. The three others (a panic in a destructor during
  unwinding, a panic out of an `extern "C"` or a `#[rustc_nounwind]` fn) print the right lines up to `stack backtrace:`
  and then trap: a second panic makes std print a full backtrace, and its symbolization (std's
  `backtrace` with gimli, object and addr2line) still has checker and lowering failures (`object`'s `object_map`: a
  closure's return type with `?`; gimli's `read_u8_array`: `Default` for arrays; an addr2line closure capture).
- **Cost** (std hello, interleaved medians of 9, load 9-11): lower 43.5 -> 43.7 ms, codegen 12.5 -> 14.3 ms, total
  243.7 -> 246.0 ms (load 13, with the argument entries: lower 62.3 -> 63.8, codegen 14.8 -> 16.7, total 308.3 ->
  307.7); 2,325,002 -> 2,392,315 ops (+2.9%), executable 23,567,288 -> 24,194,808 bytes (`__unwind_info` 59 KB, LSDAs
  82 KB).
- **Conditions and statements** (round 3): a plain `if`/`while` condition is a terminating scope (its temporaries were
  dropped on the then path only and leaked on the else and exit paths); an `if let`'s scrutinee temporaries live to
  the end of the then-block and are dropped before the `else` in 2024, to the end of the whole `if`/`else` before; a
  `while let`'s at the end of each iteration and when the loop ends. Before 2024 a block tail's temporaries are the
  enclosing statement's, dropped with its other ones in creation order, unless the block is a terminating scope (a
  branch, a loop body, a match arm: `term_into`). Lifetime extension in a `let` initializer reaches only through
  extending expressions (`&`, tuples, arrays, struct literals, casts, block tails, `if`/`match`): a method receiver
  inside one was kept to the end of the scope. Tests e03-e06 (2021 and 2024).
- **Round 4 (2026-12-12, "drops"): a differential drop-order set and what it found.** `tests/m7` (`run_m1.py --set
  m7`, in `gates.sh`; a program lists its editions with `//@ editions: 2015 2021 ..` and runs once per edition,
  `name@E`): 30 programs, 58 runs (2015, 2018, 2021 and 2024 where the rules differ), every one printing the order of
  its `Drop`s (and panics in drops: stderr compared). 15 of the first 54 runs passed before this round (main 41f8293);
  58 of 58 now. Fixed, in programs that never panic unless said:
  - *Jumps*: `break`/`continue` drop the temporaries and evaluated operands made inside the loop or labeled block
    (`LoopCx::marks`, `drop_exit`): a `while let` scrutinee on `continue`, the temporaries of a `break` value or of a
    `match` that breaks leaked. Evaluated call and aggregate operands (`arg_ents`) are in their expression's scope,
    inside the statement's: they are dropped before its temporaries (`f(D(1), g()?)`).
  - *`for`*: rustc's desugaring. The iterator is a scope entry (a `return`, `?` or panic in the body leaked it with
    the items it still held), `next()`'s result a temporary of each iteration (an item bound to `_` leaked).
  - *Patterns move parts* (`pat_bind.rs`, `moves.rs`): a by-value binding moves only the place it binds, by a path
    from its owner (`Origin`): fields, `VAR_STEP | variant` then the field, array elements, `BOX_STEP`. For locals the
    paths come from a scan (patterns of `let`, `match`, `if let`/`while let` whose scrutinee is a place of a local;
    struct update bases; closures' disjoint captures), for temporaries their flags are made on first use (a temporary
    is matched once; unwinding pads, emitted last, see them all). `let (a, _) = t`, `let (a, _) = make()`,
    `match t { (a, _) => .. }`, `S { a, ..base }` leaked the rest (a temporary base was even dropped twice). A move of
    the field that holds all of an enum's droppable contents (`Some(x)`) clears the whole flag (`whole_len`). An array
    with moved elements drops the rest in rustc's open-drop order (runs of untouched elements last first), chosen at
    run time by its flags where rustc decides statically (a conditional move that did not happen keeps the glue's
    order here, rustc's open order).
  - *Arms*: an arm whose body is an expression is a terminating scope (its temporaries lived to the end of the
    statement around the `match`).
  - *Guards*: a guard's by-value bindings name the matched place until it succeeds (`guard_bind`): a failed guard
    moved the value out and leaked it. Operands of `&&`/`||` are terminating scopes (guard temporaries lived to the
    end of the match). An `if let` guard's bindings and scrutinee temporaries live to the end of the arm, after its
    bindings, and are dropped when it fails.
  - *Or-patterns* bind the alternative that matched (`or_sel`, recorded by `test_pat`), in the arm's scope, moving out
    of the scrutinee (they were bound during the test, in the enclosing scope, and dropped twice).
  - *`let`*: the initializer's value is extended only for patterns with an explicit `ref` (`is_binding_pat`), else it
    is the statement's temporary. Extension reaches through block tails, `if`/`match` arms and tuple-struct and variant
    constructor calls into the `let`'s scope (`extend_to`), after its bindings (`ext_at`): a block's, `if`'s or
    `match`'s extended temporary was dropped while borrowed. `let else` drops the initializer's temporaries (extended ones too)
    before the `else` block. Let chains drop what earlier `let`s bound when a later condition fails, and (2024; `while
    let` in every edition) each `let`'s bindings and scrutinee temporaries together, last `let` first.
  - *`super let`* (std's `pin!`): the binding lives to the end of the extending `let`'s scope, or as a temporary of the
    statement around the block: `let p = pin!(x)` dropped `x` at once. Its initializer's extended temporaries go with
    it ("lower4" below for the non-extended case).
  - *Closures*: a by-value capture of a part of a local moves that part (2021); a `FnOnce` body moving out of such a
    capture clears it (`cap_ents`; it was dropped twice).
  - *Pattern parameters* own their argument (`fn f((a, _): (D, D))` and `ref x: D` leaked).
  - *Others*: `[x; 0]` drops `x` (not a constant); `B;` for a droppable zero-sized value drops it; a box whose
    contents moved out drops its allocator; fields of packed structs are dropped from an aligned copy.
  - *Editions by span*: a block tail's scope and `if let` rescoping follow the edition of the node's span
    (`node_edition`: the crate of the macro whose expansion wrote its first token, `Cx::edition_of_tok`), as rustc's
    `Span::edition`: std's `format!` (a 2024 block around `fmt::format`) drops its arguments' temporaries at its end
    in a 2021 crate too. User macros keep the crate's edition.
  - Also by hand, 21 of the 34 drop-related failures of the last tests/ui sweep pass now (were 0); of the others,
    only `super-let-tail-expr-drop-order` (`super let _` and 2024 tails, unstable) and `if-let-guards` (a guard on an
    or-pattern runs once per matching alternative in rustc, once here) are drop logic. Of the 74 cases of `drop/`,
    `let-else/` and the 2229 closure tests that passed in that sweep, 73 still do: `issue-90752-raw-ptr-shenanigans`
    writes `Some(..)` through a raw pointer after a `match` saw `None`; rustc's static drop elaboration takes the
    `Some` fields as uninitialized and never drops the part a later pattern leaves, the flags here drop it (they do too
    since "lower4").
  - Cost (std hello, under load 12-19): 2,473,864 -> 2,481,330 ops (+0.3%), 24,723,176 -> 24,789,224 bytes; lower
    stage medians of 5 interleaved 80.1 -> 85.3 ms (noisy).
- **Not done**: closure captures and `IntoIterator` method dispatch ignore the edition in the checker (2015/2018
  capture whole variables, `array.into_iter()` iterates references before 2021 and a boxed slice's before 2024):
  m7's `d04` and `d18` run only the editions that match. Drop-flag decisions that rustc makes statically (open drops)
  are made at run time from flags. A guard on an or-pattern runs once.
- **Panics in drops** (agent "async2", from `drop/dynamic-drop*.rs`): the open drop of a partially moved value
  (`drop_parts`: fields, an array's elements and runs) is a drop ladder (`moves.rs`, `drop_ladder`): while one part is
  dropped, the parts after it are temporaries (flag: not moved; their own moved parts as part flags), so a panic in
  one drop still drops the rest. An assignment whose old value's drop panics still assigns the new value (rustc's
  drop-and-replace): to a local, the old value is dropped in place with the new one a temporary of the statement
  meanwhile; to a field or a place behind a pointer, the old value moves to a temporary, the new one is stored, then
  the old one is dropped (`expr_ops.rs`, `assign`). A by-value `rest @ ..` of an array moves the elements it covers,
  each its own move path, not the whole array (`moves.rs` `scan_pat`, `pat_bind.rs`): `let [_, rest @ ..] = arr;`
  leaves `arr[0]` to the array's drop.

### Coroutines and async (2026-12-12, agent "async")

`coro.rs`; the checker's side is `TYPES.md` rules 63-70. rustc lowers a coroutine through MIR (saved locals by liveness,
a state enum overlapping them per suspend point); there is no MIR here. Since "lower5" the layout is rustc's ("Coroutine
layouts as rustc's" below); the bullets here describe the body before that change where they mention its body area.

- **The value**: the captures, a tag (the state) and the saved locals as rustc lays them out (`Kind::Coroutine`,
  `concorde-layout` FORMAT.md). States as rustc numbers them: 0 unresumed, 1 returned, 2 poisoned, `3 + k` suspended at
  suspend point k (`discriminant_value` reads it). Creating one is `closure_expr` (captures, state 0).
- **The body** is one function (`kind::CORO`), `(self, resume argument, mode)` (and an sret pointer before them).
  Every object of the body (`Fx::obj`: locals, temporaries, awaited futures, result buffers) lives in the body area,
  addressed from a slot set at every entry, so a borrow of a local survives a suspension and the object may move
  between resumptions unless it is borrowed (rustc's rules: only `static` coroutines and futures hold such borrows,
  and they are pinned). The frame's slots (values in flight, drop flags) are copied into the body area after the
  objects when the body suspends and back when it resumes (`coro_snapshot`; the slots above the parameters, and the
  narrow-slot pool below them on a retry). Captures are reached through `self`; by-value ones are owned by the body
  (drop entries of its outermost scope: dropped after its locals, in capture order; an `async fn`'s parameters, which
  are its body's locals in rustc, last first).
- **Entry** (`coro_dispatch`, emitted last): mode 0 by state: 0 starts the body (the first resume argument binds the
  closure's parameter), `3 + k` restores the frame and jumps behind suspend point k, 1 and 2 panic with rustc's
  `panic_const_*_resumed[_panic]` (a `gen` block returns `None` when resumed after completion). Mode 1 (drop) by
  state: 0 drops the by-value captures in order, `3 + k` restores the frame and drops the entries that were live at
  suspend point k (`live_ents` at the suspension, as a panic there would), 1 and 2 nothing.
- **Suspend points**: `yield v` stores `Yielded(v)` (`Some(v)`) as the result, state `3 + k`, saves the frame and
  returns without drops; its value after resumption is the new resume argument. `e.await` is rustc's desugaring:
  `IntoFuture::into_future(e)` into a local of the `await`, then a loop of `Future::poll(Pin<&mut F>, cx)` (`cx` the
  current resume argument, a `ResumeTy`) that suspends with `Poll::Pending` until `Ready(v)`. The body's value or a
  `return` drops the live entries, stores state 1 and returns `Complete(r)` (`Ready(r)`, `None`).
- **Panics**: every call in a coroutine body gets a landing pad (also without live entries) that stores state 2
  (poisoned) before the usual cleanup.
- **Shims**: `Coroutine::resume`, `Future::poll`, `Iterator::next` of a coroutine call `kind::CORO_SHIM`, which calls
  the body in mode 0; vtables (`Box<dyn Future>`) use the shim too. Drop glue of a coroutine calls the body in mode 1.
  A virtual call through a `Pin<&mut dyn ..>` receiver unwraps the `Pin` first (`call.rs`, `unwrap_newtype`).
- **Layout by measurement**: what the body saves (its `CoroShape`, "lower5") comes from the lowering of the body, so
  the first time a shard lays out a type that contains a coroutine (`Cx::tl`, `measure_coros`), it lowers that
  coroutine's body into a scratch module (`Cx::scratch_lower`: const evaluation's isolation, with the program's
  personality so landing pads take their slots) and records it; the real lowering of the body must arrive at the same
  shape (an error otherwise). A coroutine that holds itself by value (a recursive `async fn` without a box around the call's value)
  is an error.
- **Also**: `&RawWakerVTable::new(clone::<W>, ..)` is promoted (a `#[rustc_promotable]` const fn of constant
  arguments; fn items reified to pointers are constants): `Waker::from(Arc<impl Wake>)` handed out a dangling vtable.
  The flat walk mirrors the rule and stops at `async` / `gen` blocks.
- **Parameters**: an `async fn` (or `async` closure) binds a parameter with a pattern inside the future: the outer fn
  keeps the whole argument as a local of its `PARAM` node (`bind_whole`), the future captures it, and its body binds
  the pattern from the capture (`own_captures`) before anything else.
- **By-move futures** (agent "async2"): an `FnOnce` / `AsyncFnOnce` call of an `async` closure (or an `Fn*` call
  through a generic bound) returns its by-move future (`TYPES.md` rule 142): the call (`call_callable`, the
  `closure_once` shim) moves the closure in (an `Fn*` call copies it: such a closure has no captures its future would
  borrow) with the arguments (`by_move_value`). Its body (`kind::CORO_MOVE`, `lower_coro_move`; poll
  `CORO_MOVE_SHIM`) calls the closure's body on the stored closure (by value if it is `FnOnce`) and awaits the future
  that returns (`coro_await_value`); it drops the closure after that future; unresumed, the arguments, then the
  closure (rustc's order). `measure_coros` measures inner coroutines first and measures a coroutine it saw while
  measuring another one if it is still unmeasured (the by-move future's layout needs its body's coroutine's). An `async` closure body's parameters drop before the captures it took by value, last first.
- **`type_name`** (`Cx::type_name`): closures and coroutines as rustc names them, `krate::f<u8>::{{closure}}` (one
  level per enclosing closure-like expression; an inherent method's owner is `krate::S::m`, a trait impl's `<krate::S
  as krate::T>::m`), a by-move future of a closure that is not `FnOnce` adds `::{{call_once}}`; fn items as their
  paths.
- **Also**: `Clone::clone` of a tuple or closure that is not `Copy` clones its fields (it was a bitwise copy: a
  closure capturing a `String` was freed twice); a `FnOnce` closure called as a temporary (`make()()`) is moved
  (`note_move_at`), not dropped again; a projection that normalizes to an opaque type is revealed (`norm`).
- **`async gen`**: the body returns `Poll<Option<Y>>`: `yield v` is `Ready(Some(v))`, a pending `.await` `Pending`,
  the end (and any resume after it: fused) `Ready(None)`; resumed after a panic,
  `panic_const_async_gen_fn_resumed_panic`.
- **Not done**: a `dyn FnOnce` vtable of an `async` closure (its `ONCE` shim returns the body's future); async drop
  of a coroutine (below).
- **Async drop** ("lower5"; `async_drop.rs`, m8 `a14_async_drop`): in an `async` body a value whose type needs async
  drop (`Cx::needs_async_drop`: it implements `AsyncDrop`, or a field, element or box's contents does) is dropped where
  it goes out of scope (`drop_ent`, also the parts a partial move leaves, `moves.rs`) by awaiting its glue, emitted
  inline in the body: `<T as AsyncDrop>::drop(Pin<&mut T>)` awaited in place of `Drop::drop` (rustc runs one of them),
  then its fields in order, those that need async drop awaited the same way and the others dropped; an array's elements
  in a loop; a box's contents, then the allocation. Landing pads and the drop paths of a dropped future
  (`CoroFx::sync_drops`) and all sync code drop synchronously. `async_drop_in_place::<T>(ptr)`'s future runs the glue
  on `*ptr` (`lower_coro`). Not done: a coroutine's own async drop (dropping a suspended future asynchronously runs its
  locals' async destructors in rustc: `async-drop-middle-drop`; here they are dropped synchronously), and rustc's sizes
  of the async drop futures (`async-drop-initial`).
- **Sizes as rustc's (agent "async2"'s design; built by "lower5", below)**: rustc's layout is the upvars, a tag (`u8` up to 256 states:
  `fit_unsigned(3 + suspend points - 1)`), the saved locals live in more than one variant ("promoted", in the
  prefix), then per suspend point a variant of the locals live only there, overlapping; no niche
  (`largest_niche: None`, #63818). The saved locals are MIR locals that are storage-live and live (or borrowed) across
  a suspension, so moved-out locals (`let b = a; yield;` saves only `b`) and drop flags count as rustc's MIR has them
  (`async-fn-size-*`, `size-moved-locals`: 1025 vs 1026 for an extra `noop()` call). Here every object of the body
  has its own place in the body area and a suspension saves the whole frame (`coro_snapshot`), so even a coroutine
  with nothing live is tens of bytes. Matching needs (1) the frame slots live at each resume point (a liveness pass
  over the body's IR, per suspend point), saved per variant instead of the whole frame, and (2) objects placed by the
  suspend points their live ranges span (frame when none, a variant's region when one, the prefix when several):
  `measure_coros` already lowers the body once before the layout, so the measuring lowering can record the ranges
  and the real one place the objects; moves would have to end a local's range for rustc's numbers.
- **Tests**: `tests/m8` (`run_m1.py --set m8`; stderr compared as for m6).

### What is implemented (2026-12-10)

- **Checks call the real `core::panicking` lang items** (`panic_const::panic_const_add_overflow` and the rest of
  that family, `panic_bounds_check(index, len)`), from one cold block per check site (`panic.rs`), with the site's
  `Location`. `core::panicking::panic_fmt` is compiled like any code; its `extern "Rust"` `panic_impl` is a call of
  the program's `#[panic_handler]` fn.
- **`#[track_caller]`** (`caller.rs`): an instance of a tracking fn takes a hidden last `&'static Location`
  argument. A call passes the caller's own one when the caller tracks too, else a `Location` constant (data image,
  file name pointer rebased) for the call site: rustc's `caller_location_span`, i.e. the first token of the outermost
  macro call that made the node (hygiene marks), else the node itself; method calls start at the method name.
  Inside a tracking fn every location (checks, `Location::caller()`) is the incoming one. File names are rustc's:
  std sources as `/rustc/<commit>/library/..`, the user's root file as named on the command line. Reifying or
  putting a tracking fn in a vtable needs a shim and is reported as unsupported for now.
- **`format_args!`** (`fmt.rs`) builds 1.99's `fmt::Arguments`: a literal-only template is the `&'static str`
  representation; otherwise the byte template (pieces, `0xC0` placeholders with flags, width and precision, counts
  by index) and one `rt::Argument` per placeholder (a borrow plus `<T as Trait>::fmt`), then the `usize` counts.
- **Anonymous consts in item types** (`concorde-check` `prep/anon.rs`, 2026-12-12): an array length or a const generic
  argument that is an expression (`Simd<u8, { $size * $elems }>`, `[u64; TBLSIZE * 2]`, `Lru<T, MAPPINGS_CACHE_SIZE>`)
  in a fn signature, field, type alias, associated type, const or static is made an anonymous const of the def (the
  header lowering leaves `ERROR(const-expr)`): the type is walked in step with its syntax, each such const becomes
  `[UNEVAL, def, 0, SIG_ANON | node << 2]` (a bare const item `[UNEVAL, item, 0, CONST_ITEM]`), its `CONST_ARG` /
  `ARRAY_LEN` leaf is parsed and checked like a signature const and lowering evaluates it (`eval_consts`,
  `fix_shapes`). 492 of them in std hello; they made core_simd's conversions and `to_bytes` and every `Simd` with a
  computed length lowerable (about 600 functions). The value's type is always `usize` (every such const in std is).
- **Compile-time consts for types** (`ceval.rs`, `interp.rs`): array lengths that name a const item, anonymous
  count expressions (`[x; size_of::<usize>()]`) and array lengths in signatures (`[u8; size_of::<Self>()]`) are
  evaluated by lowering the initializer (and its callees) into a scratch module and running it with a CPU IR
  interpreter. `mono` replaces such lengths by their values. Const parameters used as values read the instance's
  arguments. Signature consts are checked before lowering (`Session::sig_consts`); each lowering shard evaluates
  what it needs with its own caches (`Cx::const_vals`). Scratch modules and interpreter stacks are reused from one evaluation to the next (allocating them per
  evaluation cost ~45 us each, contended between shards), and an anonymous const whose subtree mentions no generic
  parameter (`{ AO::Relaxed }` in `atomic_compare_exchange::<T>`) is keyed without the owner's arguments, so it is
  evaluated once instead of once per instance: std hello went from 1,853 evaluations (105 ms of thread time serially,
  85 ms of it in one of 8 shards) to 479 (3.5 ms; 635 and 5.9 ms summed over 8 shards).
- **128-bit integers** (`wide.rs`): add/subtract/multiply with their overflow checks on 64-bit limbs, division and
  remainder through libSystem's `__udivti3`/`__umodti3`/`__divti3`/`__modti3` (it has no `__muloti4` or 128-bit
  shift helpers), shifts on halves, constants as two words, literals re-read from their tokens (the flat body keeps
  64 bits). The interpreter emulates the four libcalls. `carrying_mul_add` for all widths.
- **Patterns:** the field patterns of a tuple-struct pattern are all children after its path, so a field pattern that
  is itself a path (`Some(Align::Left)`) is tested (it was skipped, so every `Some(_)` arm matched).
- **NEON:** the driver loads `core_arch` (`Options::lazy = false`); `simd.rs` lowers `core::intrinsics::simd`
  lane by lane (arithmetic, bit ops, compares, reductions).
- **Large frames:** a function with more than 4 KiB of slots is lowered again with a pool for narrow slots and
  overflow pairs (`FuncBuilder::reserve_small`); objects over 16 bytes live in a far frame area addressed by
  `FrameAddr`.

### M3 status (2026-12-10, "prog")

- **Entry:** when the user's `main` is a Rust fn and std is linked, the entry is rustc's generated C `main`:
  `std::rt::lang_start::<T>(main, argc as isize, argv, 0)` (`item.rs`, `build_start`), so std's runtime init, the
  main thread's name, `cleanup` (stdout flushed) and the exit status are std's. `#![no_main]` programs keep their
  `extern "C" fn main`.
- **Panics (phase 1):** `__rust_start_panic` (the panic runtime, after the hook printed its message) calls
  `std::process::exit(101)`; `__rust_panic_cleanup` traps (`call.rs`, `panic_runtime`). Drops do not run during the
  "unwind" yet. (Superseded for std programs by phase 2, "Panics" above.)
- **Allocator shim:** a `#[global_allocator]` static's `GlobalAlloc` methods (with `Layout::from_size_align_unchecked`),
  else std's `__rdl_*`; the alloc error handler is std's `rust_oom` when std's bodies exist, else alloc's default.
- **Done in lowering:** opaque `impl Trait` revealed by position in the return type; closure-to-fn-pointer shims
  (`inst::kind::REIFY`); builtin `Box` deref everywhere (autoderef, `*b`, captures, callees); `CoerceUnsized` structs
  (`Box<T>` to `Box<dyn Tr>`, `as` casts too, `NonNull` as a transparent pointer); dyn calls named on a box; field
  offsets of uninhabited layouts; alloc's `write_box_via_move` (`vec![..]`); `c".."` literals; `#[link_name]`;
  `core_arch` barriers (`isb` no-op, `dmb`/`dsb` fences); field array lengths that are const expressions; captured
  callables behind a reference; narrow values out of their type's direct slot reach; identity discriminants.
- **Debugging aids** (all off by default): `CONCORDE_STUB_TRACE=1` makes every lowering stub write
  `concorde stub: <name>` to stderr before it traps; `CONCORDE_CALL_TRACE=1` makes every lowered function write
  `> <name>` on entry (not in const evaluation), so the last lines before a crash say where it was;
  `CONCORDE_POISON_STACK=<hex byte>` fills the 1 MiB of stack below the entry frame with that byte before anything
  runs, so reads of frame slots nothing wrote show up when two bytes give different results (M1 and M2 are clean).
  Lowering errors name the instance's generic arguments.
- **std hello world runs and matches rustc** (2026-12-10, after fixed's front work): M3 5 of 9 (`h01`, `h02`, `h03`,
  `s01`, `s06`). What it took on this side: struct update syntax with a path base (the base was dropped by the
  lowering, the checker and the body resolver: BTreeMap's root split pushed a garbage edge), shorthand field inits
  clearing the moved local's drop flag (std freed the thread name it had stored), calls through `&dyn Fn` named
  `FnOnce::call_once` going through the object's `call`/`call_mut` slot (the `call_once` slot is null), or-pattern
  bindings sharing one local, `let (a, b);`, fallback bodies of intrinsics (`fabs`), array values unsized as
  receivers, value and pattern paths with type-relative segments (`Self::Int::ZERO`, `Self::EXPONENT_MASK`), and
  associated type paths normalized when known (`collect()` into a `Vec` took the `vec::IntoIter` specialization).
- **Since then:** `rest @ ..` in slice patterns binds the subslice (or shorter array) the other elements leave
  (`pat_bind.rs`); a call of a struct with its own `Fn*` impls (`IsWhitespace`, by `impl_fn_for_zst!`) calls the
  impl's `extern "rust-call"` method with the arguments as one tuple (`call.rs`); `iter::zip` items behind a tuple
  pattern are normalized (TYPES.md rules 14 and 15).
- **Drop flags were never zeroed** (fixed): the entry ran straight into the body and the init block that zeroes them
  (`finish`) was unreachable, so a local declared without a value (`let heap_buf;` in `driftsort_main`) or a
  temporary created on one path only was dropped with whatever its flag slot held. `begin_body` now jumps to the init
  block, which jumps to the body. This was the stable sort's "total order" panic (`s02`).
- **Destructuring assignment** (`expr_ops.rs`, `destructure_assign`): `(a, b) = rhs`, `[x, _] = ..`, `S { f, .. } =
  ..` and `T(a, b) = ..` evaluate the right side into a temporary and assign each target from its part, left to right
  (rustc's `{ let (lhs0, lhs1) = rhs; a = lhs0; b = lhs1; }`); parts that `_` or `..` leave are dropped after. The
  left side was evaluated as a tuple temporary and the assignment went into it (smallsort's
  `(left, right, dst) = merge_up(..)`).
- **Promotion** (`expr_cast.rs`, `ref_expr`): `&rvalue` in a const or static initializer, and `&<constant
  expression>` anywhere (literals, consts, unit and tuple constructors, and tuples, arrays, struct literals, fields,
  casts and negations of those; no drop, no `UnsafeCell`), puts the referent in the data image instead of the frame.
  Initializers run at startup (statics) or at each use (consts), so a referent in their frame dangled: the Unicode
  case tables (`s03`'s `ö`), and hashbrown's `Group::static_empty()` (`&ALIGNED_TAGS.tags`), whose empty table never
  matched an empty slot. The bytes are stored on every run (the same each time); evaluating them at compile time into
  rodata is the better form.
- **NEON:** `simd_splat`, `simd_extract`/`_dyn`, `simd_insert`/`_dyn`, `simd_neg`, `simd_select`, `simd_shuffle` and
  integer `simd_cast`/`simd_as` (`simd.rs`). The `raw_eq` intrinsic (`memcmp` of the two values) for array equality.
- **A part moved out of a temporary** (`drop.rs`, `note_move_at`): the temporary's drop drops the other fields only
  (`self.remove(bucket).0` in hashbrown dropped the returned `String` along with the tuple).
- **Builtin `Fn*` impls in vtables and direct calls** (`item.rs`, `lower_once_shim`, instance kind `ONCE`; `call.rs`,
  `shim_call`): a vtable slot whose method resolves to a builtin impl (a fn pointer or fn item behind `&dyn Fn`, the
  `call_once` of a closure behind `Box<dyn FnOnce>`) gets a shim in the dyn-call convention (a pointer to the value,
  then the arguments one by one) that loads and calls the fn pointer, calls the fn item, or calls the closure's body
  with the pointer as its environment (and drops the closure after `call_once`). The slot was null: `apply(&fp, 5)`
  with `fp: fn(i32) -> i32` jumped to 0. A direct `Fn*::call*` of a fn pointer, fn item or closure by value untuples
  the argument tuple the same way. A `Box<dyn FnOnce>` call moves the contents out of the box, which is then freed
  without dropping them (`moves.rs`).
- **M3: 9 of 9** (2026-12-10 night). The `Iterator::cmp` closure was a solver bug (TYPES.md rule 18).
- **`ptr::drop_in_place` dropped nothing and box contents were never dropped** (fixed): `drop_in_place` calls the
  lang item `drop_glue`, whose body is empty because rustc substitutes the type's drop glue; the call now lowers to
  the glue (`call.rs`), so `Vec`, `VecDeque`, `Rc` and the hash tables drop their elements. The glue of `Box<T>`
  drops the contents before std's `Drop for Box`, which only frees ("the T in the Box is dropped by the compiler
  before the destructor is run").
- **Partial moves** (`moves.rs`): a part moved out of a local (`take(p.a)`, `let x = p.c.1`, `let v = *boxed`,
  `boxed.field`, a `call_once` through a `Box<dyn FnOnce>`) sets a flag of its path (fields of structs and tuples,
  `BOX_STEP` for box contents) instead of clearing the local's flag; the local's drop then drops the parts whose flags
  are clear and frees a box whose contents moved out. The paths come from a scan of the body before lowering (value
  uses of field and box-deref chains rooted at a local, of a type that needs drop); `declare_local` gives each a flag
  in the init block. Whole reinitialization clears them, an assignment to a part drops its old value only if it was
  not moved out. Before, a partial move cleared the whole local's flag and the rest leaked. Not covered: by-value
  pattern bindings out of a local still clear its whole flag (the rest leaks), and a part moved out of a temporary
  through a box.
- **Not done:** by-value pattern bindings out of a local (the rest of it leaks). (Phase-2 unwinding: built
  2026-12-12, "Panics" above.)
- **Open, found 2026-12-10 night:**
  - `if c { &mut arr } else { &mut arr[..3] }` against `&mut [u8]` gives the slice the array's length: the `if`'s
    type becomes the first branch's `&mut [u8; 64]` and the whole `if` is unsized afterwards (the branches should
    each coerce to the expected type; a checker rule).
  - gimli's `Lru<(usize, Mapping), MAPPINGS_CACHE_SIZE>`: the header lowering leaves a const argument that names a
    const item as `{error}` (array lengths that are expressions get anonymous-const sites, `prep/synth.rs`; const
    arguments do not), so `gimli::Cache` has no layout and backtrace symbolization is a stub.
  - `Box<dyn FnOnce>` called as a temporary through a box (`make()()`) frees nothing; a part moved out of a temporary
    through a box is not tracked.
- **Flaky crashes (investigated):** builds are byte-identical run to run (100 builds of M1 `p24` under load), and
  M1/M2 binaries read no uninitialized stack (`CONCORDE_POISON_STACK`). Launching a binary while the machine is busy
  crashes it now and then before `main` (SIGSEGV, SIGBUS, SIGILL, SIGTRAP; the program's own signal handler never
  runs; once with `objc: task_restartable_ranges_register failed`): our 9 MiB images about 0.1-0.3% of launches under
  8 busy CPU threads, never in about 8,000 launches of a 16 KiB concorde image or without load, and rustc/ld64 binaries
  too (0.03% for a 7.5 MiB executable segment, once for a small one). Dead-stripping p24 to 1.2 MiB did not change the
  rate. The cause is outside the generated code; what we can do is not share output directories between test runs
  (`run_m1.py` now makes its own) and treat a lone crash under load as suspect. M1 `p18` hid a real bug (or-patterns)
  behind a test that panicked in rustc's build too; the runner now fails a program whose reference times out.

### M4 status (2026-12-10 night, "prog"): the tests/ui run-pass sweep

- **The sweep** (`concorde-testkit sweep`, `crates/concorde-testkit/src/concorde.rs`): every case of the first target
  set (3,413 run-pass cases of rustc 1.99.1's `tests/ui`: applicable on macOS aarch64, no aux crates, not `known-bug`;
  rustc passes 3,411) is built with `concorde build <case> -o <exe> --edition E [--cfg REV]..` from the corpus root (so
  `file!()` and panic locations match rustc's), one build at a time, while 6 workers run the built programs and
  compare them with the cached rustc results: exit status and signal, stdout, and the panic lines on stderr
  (nondeterministic cases: the status only). Builds set `CONCORDE_STUB_TRACE=1`, so a stub reached at run time is
  named. Results: `corpus/results/<name>.concorde.jsonl` (per case: outcome, group, detail, build and run ms),
  `<name>.summary.txt`; `sweep-report --name N` prints a saved one, `--ids FILE --update` reruns a subset into it. The
  driver got `--edition` and `--cfg`: 3,208 of the cases are edition 2015 (compiletest's default).
- **Skipped and counted, not attempted:** needs-unwind 95 and `catch_unwind` 8 (phase-2 unwinding; built since, so they
  can be attempted when the sweep resumes), optimized builds
  49 (`-O` or `-C opt-level` > 0 turn debug assertions and overflow checks off; the driver has no such mode), C
  libraries 47 (`rust_test_helpers` 37), `--test` 29 (libtest harness), flags the driver has no option for 10
  (`-Zfmt-debug`, `--env-set`, `--crate-name`, `--extern`, `-Zon-broken-pipe`, `-Zsanitizer`, `-Zstrict-init-checks`),
  and the case that set off the GPU watchdog (below). Flags that change nothing for a correct program are ignored (MIR
  optimization levels, codegen units, LTO, debug info, lints, `-Znext-solver`, contract checks, ...).
- **Baseline** (main 1d7468a plus the driver flags, 2026-12-10 23:07-23:26, the machine shared with three agents):

  | outcome | cases |
  | ------- | ----- |
  | pass | 1,576 |
  | build error | 452 |
  | wrong exit status (panicked where rustc's build exits 0) | 79 |
  | stub reached | 67 |
  | crash (signal) | 20 |
  | wrong stdout | 7 |
  | run timeout / build timeout | 2 / 1 |
  | skipped | 239 |
  | not run (GPU tripwire) | 968 |
  | excluded (rustc fails the header) | 2 |

  1,576 of the 3,411 counted cases pass (46.2%), 71.5% of the 2,204 attempted. (Two build outcomes of the run are
  counted as skips by rules added after it: a `rust_test_helpers` function declared without `#[link]`, and the case
  that set off the watchdog.) Build wall time per case: median 379
  ms (std hello's M3 build was 329 ms median at the start of the session, front 160-168 ms, check 46-50, lower 42-45).
- **The sweep stopped at case 2,445 (GPU tripwire):** the build of
  `tests/ui/pattern/match-struct-var-having-boxed-field.rs` waited on the GPU for more than `CONCORDE_GPU_ABORT_MS`
  (5 s) 0.25 s into the build, where the front's GPU work normally takes ~150 ms; the watchdog aborted it and wrote
  the tripwire (`pid 64509 .. at unix time 1796963197`). It is the only case of the set with `box` patterns in struct field shorthand (`E::StructVar { box
  boxed }`, `{ box ref mut boxed }`), so the GPU body parser on that form is the prime suspect; contention is not ruled
  out (two other agents' GPU processes were queued on the lock). No GPU work of this agent since. The sweep skips the
  case (`GPU_TRIPPED`) until the cause is found; the 968 cases after it have not run.
- **The 628 failures of the baseline by root cause** (grouped from each case's first build error, panic message or
  stub, and its test directory; owner in brackets where it is not lowering; round 2 below):
  - 109 [checker] constructs it does not type: `extern crate test` and `extern crate libc` paths (libtest is not in
    the crate graph [load], 16), box and deref patterns 11, method probe gaps 11, `for<'a>` binders 8, `cfg_version!`
    / `env!` forms left unexpanded [expand] 8, `dyn Tr + 'a` 7, associated bindings of `dyn` 6, ...
  - 87 [checker, lowering] coroutines and async: `yield`, `async` blocks, closures and fns, `.await`, `gen` blocks.
  - 71 other build errors, mostly one or two cases each (`..` in tuple/array assignees, `let` without initializer
    binding an or-pattern, 128-bit `ctpop`, frame slots out of direct reach (4), lowerer index panics (5), ...).
  - 44 wrong results without a common cause found yet (assertions failing; several in `const-generics`, `consts`,
    `macros/metavar-expressions`, `hygiene`, `overloaded` autoderef counts).
  - 38 [front] items lost, so no `main`: fn delegation `reuse` 22, contracts' internal machinery 8,
    `min_generic_const_args`; `use foo::bar as main` 1 (lowering: `user_fn` does not follow imports).
  - 32 drop order and temporary lifetimes: `RefCell already borrowed` (a guard temporary outlives its statement),
    `drop/` order tests, `let else`, if-let rescoping, `super let`, edition-2024 tail expressions.
  - 67 stubs reached: `<*mut T>::cast` on the process-spawning path 16 (every `Command` test), `PartialEq` of slices,
    arrays and fn pointers 12, thread spawn 9, `try_as_dyn` 9, `ThinBox` 4, `SizedTypeProperties::SIZE` 2, others.
  - 28 consts in bodies: array lengths and const generic arguments that are expressions (`{const-error}`, const
    parameters "out of range").
  - 21 const patterns of aggregate and reference types, byte string patterns, a `match` on `!` (patch below).
  - 20 [checker] inference variables left at lowering: empty arrays, unconstrained `for` elements, `Option<_>`, casts.
  - 17 [front, expand] a `$e:expr` fragment loses its grouping: `assert_eq!(X as u64, ..)` becomes `&X as u64`.
  - 14 [layout] enum discriminants given by const expressions ("discriminant needs const evaluation").
  - 13 [codegen] missing stencils (op codes 71/72 with types 6/7) and one field overflow.
  - 12 explicit tail calls (`become`).
  - 10 crashes: field offsets of `dyn` tails and `size_of_val` of unsized structs (patch below); 4 const heap
    allocation; 6 others.
  - 10 `builtin # offset_of`; 9 unsizing of user structs and `RcInner`/`ArcInner`; 7 wrong stdout (closure capture
    precision, `stringify!` spacing [front], never-type fallback of edition 2024, temporary lifetime extension); 3
    float `%`, 3 `-<literal>` overflow checks (patch below); 3 timeouts.
- **Round 2 (2026-12-11, "prog"): the patch verified and committed, more root causes fixed.** Regression programs
  `crates/concorde-driver/tests/m4/f01`-`f09` (`run_m4.py`, rustc against `concorde build`), 9/9.
  - The patch (f01-f05): `-<integer literal>` folded to one constant without an overflow check (rustc's THIR
    `Literal { neg: true }`); float `%` as `fmod`/`fmodf` and the float intrinsics without fallback bodies (`sqrt`,
    `powi`, `fma`, `floor`, `ceil`, `trunc`, `round`, `round_ties_even`) as libSystem calls; `volatile_copy_memory` /
    `volatile_copy_nonoverlapping_memory` take `(dst, src, n)` (they copied the wrong way), `volatile_set_memory`;
    `size_of_val` / `align_of_val` follow rustc's `size_and_align_of_dst` (a struct with a slice tail read its length
    as a vtable pointer) and a `dyn` tail field's offset is rounded up to the vtable's alignment (`field_pl`); const
    patterns of aggregate and reference types call `PartialEq::eq`, float consts compare with `==`, byte string
    patterns against `&[u8; N]` / `&[u8]`, a scrutinee of type `!` tests nothing. Rerun of the 65 cases these
    touch: 31 pass (were 0): 15 const patterns, 4 byte-string / literal patterns, 5 `dyn`-tail and packed crashes, 3
    `-<literal>`, 2 float `%`, 2 volatile.
  - Unsizing of user structs (f03, f06; `TYPES.md` rules 22-24): the checker records `&S<A16>` to `&S<dyn Tr>`
    (and behind `Box`/`Rc`) as an unsizing, `unsize_meta` takes the metadata of the struct tails (`RcInner<[T; N]>`
    to `RcInner<[T]>`), a source with inference variables gets the object's trait as an obligation, and `dyn Send`
    (no principal) has a vtable and no object candidates. The 10 cases: 5 pass; `rc-trait-object-double-drop` and
    `coerce-trait-object-removes-send-bound` built by hand pass after the later fixes (not rerun in the sweep).
  - Found on the `Command` path (every process test stubbed `ProgramKind::new` or `<*mut T>::cast`) and fixed, each
    with a regression program (f07-f09; `TYPES.md` rules 25-30): `Self::A` as a value and `Self::B(n)`,
    `Self { .. }`, `Self(..)` patterns; field access skips fields not visible at the site and `.0` names only
    tuple-struct fields (`g.1` on a `DropGuard` took its closure field: `read_to_string` was a stub); a closure
    calling a slice method on a captured array borrows it (`read_output`'s `poll` wrote a copy and spun); shorthand
    field inits naming items (`io::Error::from_raw_os_error`); tuple elements coerce to an expected tuple's
    (`env::args`' `argv.cast()`); C-variadic calls pass the variadic part on the stack (`fcntl(fd, F_SETFL, flags)`
    got garbage, so `set_nonblocking` failed). `Command::new(..).output()` now matches rustc.
  - **Count: 1,614 pass of 3,411 counted (47.3%; was 1,576), 73.3% of the 2,203 attempted.** Measured from reruns of
    the cases each fix touches; the passing cases were not rerun (M1-M4 and the oracle were the regression gates).
- **Second GPU trip (2026-12-11 06:58):** a rerun of the 590 attempted failures stopped at case 91,
  `tests/ui/binding/pat-ranges.rs` (build 5.2 s: a GPU wait over `CONCORDE_GPU_ABORT_MS`; pid 27464, unix time
  1796990292). Range patterns with `...` and path bounds (`NUM1 ... m::NUM2`, `::NUM1 ... ::m::NUM2`), edition 2015;
  in the baseline its build had failed after 199 ms without an error line, which should have kept it out of the
  rerun. Skipped as `GPU_TRIPPED`. The 91 decided outcomes are merged into `m4-base`; the other 499 keep their
  earlier outcomes, so the fixes of rules 25-30 are not yet reflected in the count (13 `<*mut T>::cast` stubs in
  the summary are such stale outcomes).

### M4 sweep of 2026-12-12 ("sweep")

- **The two `GPU_TRIPPED` cases** were built alone, the tripwire checked before and after each (no trip):
  `pattern/match-struct-var-having-boxed-field.rs` failed in the checker after 0.39 s (box field patterns, fixed
  below); `binding/pat-ranges.rs` crashed the compiler after 0.09 s with SIGSEGV in `concorde_front::splice`. The
  splice wrote 4,285,536 rows into columns of 2,947,420 (the arena's subtree sizes of that file overlap, so a run copies
  nodes twice): heap corruption, which explains the earlier "build failed without an error line" and plausibly the
  5 s GPU wait. The splice now stops with an internal error at that check. The cause (agent "front3"): a parse error
  the front never reported (`::NUM1 ... ::m::NUM2`, a range pattern with a global bound), whose unclosed nodes have
  sizes 0 and -1; fixed in the grammar, every parse error now fails the build, and the splice checks that its rows
  nest (`concorde-front/FRONT.md`, "front3"). The skip list is empty; the three full sweeps below ran without a watchdog trip (wait-abort 60 s).
- **Sweep changes** (`concorde-testkit`): unwinding cases are attempted (`needs-unwind`, `catch_unwind`: 104 cases, 87
  attempted, 44 passed in round 1); `-C panic=abort` goes to the driver (it has the flag now); the standard
  library's source directory is masked in compared output (`/rustc/<commit>/library/` and the `rust-src` copy are
  both `$STD/`: which one rustc prints depends on the machine and on where rustc generated the code).
- **Round 1** (main 8e4bb56, 15:46-16:10, three other agents on the machine): 2,495 pass of 3,411 counted (73.15%),
  155 skipped, 3,256 attempted (76.63%). Build errors 519, stubs reached 58, crashes 49, wrong exit 115, wrong stdout
  8, wrong panic lines 8, run timeouts 4. Build wall time median 307 ms.
- **Fixed in round 1** (regression programs `tests/m4/f17`-`f23`, rules 63-66 in `TYPES.md`):
  - the user crate's name is rustc's (`-` as `_`: `type_name`, `module_path!`), `file!` names the user's files as
    given on the command line (was the canonical path; `#[track_caller]` tests compare it with `Location::file`);
  - virtual calls: a smart-pointer receiver (`self: Box<Self>`, `Rc<Self>`) passes the data pointer
    (`dyn_receiver`); `&22` unsizes to `&dyn Tr` (rule 63: the class variable was unified with the object type, no
    `Unsize` was recorded, a thin pointer was stored as a fat one: a garbage vtable); vtable segments by trait ref
    (rule 64: `trait A: PartialEq<Foo> + PartialEq<Bar>`, and a generic supertrait's impls were resolved without
    their arguments: null slots);
  - nested obligations (rule 65): `Vec<usize> == [0, 1, 2]` decided the literals as `i32` (25 stubs of
    `SlicePartialEq` / `SpecArrayEq` for mismatched element types);
  - box patterns (rule 66, and `BOX_STEP` move paths), `FnPtr::addr`, `variant_count`, `discriminant_value` of a
    non-enum.
- **Round 2** (with drops' merge, 16:38-17:15): 2,616 pass (76.69%), 80.34% of 3,256 attempted.
- **Fixed in round 2**: `extern crate test` (libtest, getopts and `rustc_std_workspace_std` are loaded when the program
  names it: `LoadOptions::test`) and `extern crate libc` (the std graph's), 22 of 28 cases pass; `-C panic=abort`
  (`cfg(panic = "abort")`, `panic_abort::__rust_start_panic`, which calls std's `__rust_abort`), 3 of 4; discriminant
  expressions with casts, `!`, integer limits and other variants (`concorde_ty::const_expr`, `module_const`), 4 cases.
  The reruns of the touched cases made it 2,646.
- **Round 3** (with complete2's and resfix's merge, eb37745 + the fixes above, 17:20-17:58): **2,684 pass of 3,411
  counted (78.69%)**, 152 skipped, 3,259 attempted (82.36%). Build errors 440, wrong exit 78, stubs reached 26,
  crashes 22, wrong stdout 7, run timeouts 2. Build wall time median 268 ms (3,260 builds, 1,152 s summed). Results:
  `corpus/results/m4-2026-12-12-r3.*` (round 1: `m4-2026-12-12`, round 2: `m4-2026-12-12-r2`).
- **The 727 failures of round 3 by root cause** (owner in brackets):

  | cases | root cause |
  | ----- | ---------- |
  | 127 | [checker/solver: complete] constructs it does not type and inference leftovers: method probe gaps 27, associated bindings of `dyn` 15, `for<'a>` binders 14, unresolved paths 12, `layout of _` (an inference variable left) 11, solver panics 5, `yeet` 4, ... |
  | 96 | [checker + lowering, unowned] coroutines and async: `yield` 39, `async` blocks, fns and closures, `.await`, `gen` |
  | 63 | wrong results without a common cause (one or two each: `type_name` of nested items, float literal rounding, CRLF in string literals, `ub_checks`, deref counts of overloaded autoderef, ...) |
  | 59 | [lowering] other unsupported constructs, one or two each (zero-sized scalars, unbound locals, `..` in assignees, missing stencils, ...) |
  | 47 | [lowering/ceval] consts: promotion of references, statics by value, const heap allocation, generic const expressions, array lengths over 32 bits (`[u8; 1 << 32]` sized 0) |
  | 32 | [expand: complete] unexpanded macros and `STMT_MACRO`, `${count}` / `${len}` metavariable expressions, hygiene, `stringify!` spacing |
  | 21 | [front + checker] fn delegation (`reuse`): no `main` |
  | 14 | [lowering] crashes: `dyn`/slice tails in DSTs (`dst/`), SIMD, `ThinBox` (`<_ as Pointee>::Metadata` rigid) |
  | 14 | [front] items lost so no `main` (min_generic_const_args, associated const bindings, `use .. as main`) (front3: `type const` parses, 3 pass; the rest fail in the checker, see FRONT.md) |
  | 13 | [codegen: strip] frame slot out of direct reach |
  | 13 | [checker + lowering] `builtin # offset_of` (its arguments are an unparsed token tree) |
  | 13 | [checker] `splat` (tuple splatting) |
  | 12 | [drops] drop order and temporaries (`drop/` let chains, if-let guards, `super let` tails, or-patterns, `let else`) |
  | 12 | [checker + lowering] explicit tail calls (`become`) |
  | 10 | [front] contracts' internal machinery: no `main` (front3: the clauses are skipped, 10 pass) |
  | 9 | [lowering] `try_as_dyn`: the intrinsics `type_id_vtable`, `type_of`, `size_of_type_id` |
  | 8 | [lowering + merge] trait upcasting (`&dyn Sub` to `&dyn Super`): the vtable of a `dyn` type as another `dyn` has null slots; a fix needs a vtable that points at its supertraits' vtables, and the shard merge refuses a data item that points at another new one |
  | 7 | [front] externally implementable items (`eii`) (front3: `concorde-lower` `eii.rs`, 7 pass) |
  | 5 | inline `asm!` (unowned) |

  Drop-order cases for "drops": `drop/drop-order-comparisons-let-chains`, `drop/drop-trait-enum` (timeout),
  `drop/if-let-guards#e2021`, `#e2024`, `drop/issue-23338-ensure-param-drop-order`, `drop/issue-23611-enum-swap-in-drop`
  (crash), `drop/issue-90752-raw-ptr-shenanigans`, `drop/move-closure-drop-on-unwind`, `drop/or-pattern-drop-order`,
  `drop/super-let-tail-expr-drop-order#e2021`, `#e2024`, `let-else/let-else-drop-order`.

### The lowering groups of the 2026-12-12 sweep ("lower2")

Regression programs `tests/m4/f24`-`f31`. What was built, by group of the root-cause table above:

- **Trait upcasting** (`dynobj.rs`, `merge_data.rs`; concorde-ty `resolve.rs`): `vtable_segments` is rustc's
  `prepare_vtable_segments`, shared by slot numbering and upcasting: supertrait refs normalized (`Middle<<() as
  Id>::Out>`'s `Supertrait<()>` is one segment with `Supertrait<()>`), a vptr only for a segment with vtable entries of
  its own or of a supertrait, and only after a segment with entries was emitted (it was: after the first leaf, markers
  like `Send` included). A vtable gets each vptr as a relocation to the vtable of the type as `dyn Super` (made first:
  `dyn_of` builds the object type of a trait ref). `&dyn Sub` to `&dyn Super` (references, raw pointers, `Box`, any
  `CoerceUnsized` struct) keeps the pointer when the target's vtable is a prefix, else loads the vptr
  (`upcast_meta`); a method-less target (`dyn MetaSized`) keeps it. The checker records it as an unsizing (`TYPES.md`
  rule 100). **The merge** places data items that point at other new ones in layers after their targets
  (`merge_data::layout`, `NEW` targets: a relocation to an item of the same shard is resolved once that item is
  placed; one copy per content in merged terms, in hash and content order); everything else keeps its place, so
  programs without such items are laid out as before.
- **A `Box` local unsized by value is moved** (`expr.rs`, `Adj::Unsize`): `let f: Box<dyn Tr> = b;` left `b`'s flag set,
  so it was dropped twice.
- **`become`** (`expr_ctl.rs` `become_expr`, `call.rs` `tail_call`): typed like `return` (rule 101). The call's
  arguments are marshalled, every live local and temporary is dropped (rustc's order: before the call), then codegen's
  `TailCall` / `TailCallInd` (the epilogue, then `b` / `br`: the callee returns to this function's caller; `IR.md`)
  replaces the frame: 10 million self- or mutually recursive calls run in constant stack. When an argument would live in
  the frame (a by-pointer copy, a stack word) or the result would (an sret the caller did not give), it is an ordinary
  call without a landing pad whose result is returned. Merge, strip and the const interpreter know the new ops.
- **`try_as_dyn`** (`intrinsics.rs` `trait_info_of`): rustc runs `TypeId::trait_info_of_trait_type_id` only at compile
  time (reflection intrinsics); `type_id::<T>().trait_info_of::<U>()` in `try_as_dyn`'s const block is lowered as the
  vtable of `T` as `U` when `T` is sized and implements `U`'s principal trait, else null (`None`). An object type with
  auto traits is always `None`, as rustc's `TypingMode::Reflection`. Not modelled: lifetimes (an impl for `for<'a>
  fn(&'a T)` also matches `fn(&'static T)`: the two soundness tests).
- **Frame slots out of direct reach** (codegen `far.rs`, `FuncBuilder::allow_far`; `fx.rs` `with_far_retry`): the
  retry of a function whose slots do not fit (a pool of 3,328 bytes for narrow slots, a 256-byte scratch area below it)
  no longer fails when slots still fall out of reach: `finish` rewrites every op with an operand out of its access's
  reach to work on a scratch copy (`FrameAddr` of the far slot, `Load`s before, `Store`s after), register-passing runs
  (arguments, call, results; parameters; machine-instruction runs) as one unit, and `CopyN` with a far side as
  `Memcpy`. The entry wrapper (statics initialized before `main`) gets the same retry. The flat walk never covers such
  functions (its 4 KiB budget).
- **`#[track_caller]` shims** (instance kind `TRACK`, `closure.rs` `lower_track_shim`): a fn pointer to a tracking fn
  and the vtable slot of a method that tracks where its trait declaration does not call a shim passing the location
  of the definition (rustc's `def_span`: after the attributes, at the visibility or `fn`); a virtual call of a method
  whose trait declaration tracks passes the call site's location through the vtable.
- **Consts and statics** (`refs.rs` `init_order`, `expr_cast.rs`, `place_expr.rs`): a static's initializer runs after
  the initializers of the statics it reads (post-order over the statics each initializer addresses; in both the
  replay and phase A). `&CONST[i]` indexes a promoted copy of the array; operators of primitive constants and const
  parameters are promotable (`&(3 + N)`; not `/`, `%`, `&&`, `||`); a promoted zero-sized value's address is its
  alignment (`&()` is 1, `&[] as &[u32]` 4); `size_of` reads the layout's 64-bit size (`[u8; 1 << 47]`); a signed
  discriminant widens with its sign (`Neg::One as i128`); `[C as T; 0]` of a constant drops nothing.
- **Patterns and assignees** (`pat_bind.rs`, `pat.rs`, `expr_ops.rs`): an irrefutable or-pattern nothing tested (`let
  (Ok(y) | Err(y)) = x`) binds the first alternative that matches; every alternative binds the same local, also where
  the body's alias table does not link them (pattern parameters: `or_alias`); `..` in tuple, array and tuple-struct
  assignees; float range patterns compare as floats (NaN matches none) and negative float literal patterns are negated
  by their sign bit (rule 103); an unsized tail field in a pattern keeps the value's metadata (`Foo { ref inner, .. }`).
  A declared-only or-pattern (`let (x, Ok(y) | Err(y));`) declares the first alternative's bindings; `let _ = x;` of a
  local reads and moves nothing (a closure's does not capture `x`).
- **Others**: a diverging operand (`if (return) {}`, `true || return false`) used as a scalar is a dead slot
  (`Fx::sc`); fat raw pointers compare as (address, metadata); an explicit `*x` in a mutable context is
  `DerefMut::deref_mut`; `&T` and `&S<T>` coerce to `*const dyn Tr` and `*const S<dyn Tr>` (rule 102).
- **Not done** (by cause): `asm!` expands to nothing (`concorde-expand`, `builtins/items.rs`); 8 attempted cases use it
  (3 pass), the 5 failing ones need `mov` with register and `const` operands, `b`/`bl` to labels and `fcvt`: an asm node
  through the expander and checker, operand registers, and an assembler for the template text (rustc's is LLVM's), so
  not built. Generic const expressions (`Foo<{ N > 10 }>` in signatures: the anonymous const carries no arguments, so
  it is evaluated in the caller's instance), discriminants given by arbitrary expressions (layout), const heap
  (`const_allocate` runs at run time here and returns null, as rustc's runtime fallback; consts are not evaluated at
  compile time), `const_eval_select` and `guaranteed_eq` in const context, `ThinBox` (`<_ as Pointee>::Metadata`
  rigid), deref patterns, track_caller closures. `let b: Box<dyn Tr> = v.clone();` (a method call coerced) unifies the
  method's return variable with the target in the checker's phase 1, before the probe decides it (trait-upcasting
  `struct.rs`, `lifetime.rs`; checker).

## Symbols (agent "complete5", 2026-12-12)

Our executables carry a symbol table (codegen `IR.md`, "Symbols"), so std's backtraces name their frames as they do in
rustc's build. rustc 1.99 mangles with v0 on this target (`_R..`), and std's symbolizer demangles what it finds in
`LC_SYMTAB`; we spell each function's symbol the same way (`mangle.rs`), so `RUST_BACKTRACE=1` prints the same names.

- **What is named:** only what the executable keeps. At the end of lowering, `worklist::symbols` works out the dead-strip
  plan (`Funcs::reachable`, which code generation then takes instead of walking again: `ModuleBuf::strip_plan`) and names
  the kept functions, each with the interner that holds its arguments: the shards keep theirs past the merge
  (`shards::done::Namer`), the main context names the base's. What `main` reaches (all but some 200 of what the
  executable keeps) is named beside the merge, by threads (one shard each, utility class) that start with the replay
  and wait for what it finds; the rest once the plan is known (speed6, `CONCORDE_NAMES_EARLY=0` names everything
  there).
- **The mangling** (`SymCx::symbol`, rustc's `rustc_symbol_mangling::v0`): crate roots, modules and items as `N` paths
  (value namespace for fns, consts, statics), impls as `M` / `X` with their self type and trait ref substituted, a
  trait's own items called on a type as `<T as Trait>::f` (`Y`), generic arguments as `I .. E` without the trailing
  ones equal to their defaults (`Vec<u8>`, not `Vec<u8, Global>`), closure-like expressions as `{closure#N}` (N counts
  the closure-like expressions with the same enclosing one, in source order, as rustc's def collector does),
  backreferences for repeated paths and types. Per instance kind: drop glue is `core::ptr::drop_glue::<T>`, a
  constructor its struct or variant, `#[track_caller]` reify shims `f::{shim:reify#0}`, a closure as a fn pointer
  `<{closure} as FnOnce<A>>::call_once`, a closure's `call_once` in a vtable `..::{shim:vtable#0}`. Not mangled:
  `#[no_mangle]` and `#[export_name]` fns, `#[rustc_std_internal_symbol]` ones (`__rustc::name`), the panic handler
  (`__rustc::rust_begin_unwind`), the personality, the C `main` (`_main`).
- **Shims as rustc has them:** a call through `F: Fn*` with `F` a fn pointer goes through its own function, rustc's
  `FnPtrShim` (`<fn() as FnOnce<()>>::call_once`, the last frame of every main-thread backtrace), the vtable entry's
  shim given the pointer's place. An instance of `std::panicking::catch_unwind` that the user crate instantiates is
  named `___rust_try`: in rustc's build std's optimized MIR of `std::panic::catch_unwind` has it inlined, and the try
  intrinsic is a function of its own in the user's code, at that frame's place.
- **Compared** by `tests/m9` (`run_m9.py`: `RUST_BACKTRACE=1`, stderr without the `at file:line` lines): 4 of 5
  programs print what rustc's builds print.
- **What rustc prints that we do not yet:**
  - `at file:line:col` under std's frames (rustc's std has DWARF line tables, found through the executable's `N_OSO`
    entries; ours has no DWARF). The user crate's frames have none in rustc's build either (no `-g`).
  - Frames of `#[inline(always)]` callees (`<Option<T>>::unwrap`, `Result::unwrap`): rustc inlines them even at `-O0`;
    we print a frame for them (`b02_core_panics`). More generally, frames std's MIR inliner removed in rustc's build
    (instances of std generics keep std's inlining) are frames in ours.
  - Full backtraces (`RUST_BACKTRACE=full`, and the one a panic during a panic prints): crate hashes (`std[9bc5..]`),
    addresses; ours also has `__concorde_entry` (the static initializers' wrapper) under `_main`, and lacks
    `<&dyn Fn() as FnOnce<()>>::call_once` in `lang_start` (we call the object directly).
  - Late-bound regions: `for<'a> fn(&'a u8)` prints as `fn(&u8)` (regions are erased).
- **Cost on std hello** (medians under load): naming about 1.5 ms (9.8k names on the pool), the symbol table 0.7 ms in
  the image template, 1.3 MB more executable (5.19 -> 6.50 MB); `CONCORDE_SYMBOLS=0` leaves the table out.

## C-variadic definitions (agent "complete5", 2026-12-12)

`unsafe extern "C" fn f(n: u32, mut args: ...)`: Apple arm64 passes the variadic arguments on the stack, 8 bytes each
after C's default promotions (16, aligned, for 128-bit integers), and C's `va_list` is a pointer into them; ours are
the same, so a `VaList` passes to C too.

- **The caller** (`call_def`, `Fx::variadic_args`, as for a libSystem callee): the named arguments in the internal
  convention, the variadic ones with `ArgStk` after the named ones' stack words (`named_stack_bytes`).
- **The definition** (`item.rs`, `va_list_param`): the `...` parameter is a `VaList` whose pointer is the caller's
  outgoing stack area past the named parameters' words, `x29 + 16 + their bytes`, from the new op `ParamAddr`
  (codegen `IR.md`; the const interpreter runs it too).
- **`va_arg`** (the intrinsic behind `VaList::next_arg`): loads the value at the pointer (16-aligned first for a 16-byte
  one) and moves the pointer past it; `va_copy` and `va_end` are their bodies (a copy of the pointer, nothing).

### Compile-time consts and the remaining groups ("lower3", 2026-12-12)

Regression programs `tests/m4/f32`-`f38`, `m5/s02`, `m5/q03`, `m6/u16`, `m7/d31`; checker rules 160-165 in `TYPES.md`.

- **Consts are evaluated at compile time** (`ceval.rs`, `interp.rs`, `item.rs` `const_evaluated`): a use of a const
  item (or an associated const) is its value as rustc has it, not a call of its initializer. `eval_key` lowers the
  initializer into a scratch module and runs it with the IR interpreter as before; what comes back is a `CVal`: the
  bytes and, for each pointer in them, what it points at (`CTarget`: a function by its instance key, a rodata string,
  a static by def, or memory of its own: a promoted constant, a const heap allocation, a vtable, a `Location`, read
  recursively). The interpreter's fake addresses are high and region-aligned (`Word::of`), so a word of a value is a
  pointer exactly when it falls in a region (rustc's evaluation rejects pointer-to-integer conversions). A use places
  the value in the module (`Cx::install`: an immutable `CONTENT` data item, once per value and module, which the merge
  keeps once per content across shards, so equal values share an address) and copies it (a scalar without pointers is
  a `Const`). An evaluation that fails (an unsupported op or import, a trap: what rustc reports as an error) falls back
  to the call of the initializer and is not tried again (`Scratch::failed`); `CONCORDE_CEVAL_LOG=1` prints the
  failures, `=2` every value. Std hello: 7,766 evaluations over 16 shards, none failing; lowering time unchanged within
  noise (35-39 ms under load).
- **What const evaluation means differently** (`intrinsics.rs` `ceval_intrinsic`, lowered so only in a scratch
  module, `Scratch::mode`): `const_eval_select` calls its const arm; `const_allocate` is the interpreter's const heap
  (`#const_allocate`; the fallback body's null remains what a call at run time returns), `const_deallocate` does
  nothing, `const_make_global` keeps the pointer; `ptr_guaranteed_cmp` (`#guaranteed_cmp`) answers as rustc's
  evaluator (integers compare; a pointer is not null; two pointers into statics compare by static and offset;
  anything else is 2, unknown); a promoted zero-sized value is an allocation of its own (`ZST_BASE`), which becomes its
  alignment again in the value. The interpreter reads statics: each static the scratch code addresses gets its value,
  evaluated the same way, before the run continues (a static that refers to itself fails and falls back). It runs the
  `f16` conversion instructions of `half.rs` (`fcvt`, `fmov`).
- **Inline `const { .. }` blocks** are evaluated at compile time as anonymous consts of their body
  (`const_block_evaluated`), else where they stand: `ThinBox::new_unsize_zst`'s block allocates its metadata on the
  const heap (it wrote through null). The flat walk stops at a non-zero-sized const block.
- **Enum discriminants given by any const expression** (`ty.rs` `fix_discriminants`, before the shards share the
  ADT table): those the table cannot read from their tokens are evaluated as the anonymous consts the checker made of
  them (rule 161); the token reader follows a variant named by an earlier one to the nearest written discriminant
  (`X = Boo::Y as isize * 2, Y = 9`).
- **Generic const expressions** (`ceval.rs` `eval_consts`): a signature's anonymous const with arguments (rule 162)
  is evaluated with them, each first made concrete in the instance (`make_array::<{ N * 2 }>()`).
- **SIMD** (`simd.rs`, `simd_lanes.rs`): ordered reductions start from their accumulator; `simd_scatter` stores its
  first argument's lanes (it took the mask's lane width: pointer lanes were cut to 32 bits);
  `simd_select_bitmask` keeps the third argument where a bit is clear and takes an integer or byte-array mask; funnel
  shifts.
- **`try_as_dyn`** (`dynobj.rs` `implements_dyn_reflect`): rustc's reflection mode takes only impls that hold for any
  lifetimes; types here have none, so the selected impl's header is read: a `'static`, a `for<..>` binder or a
  reference in a fn pointer type makes the answer `None`.
- **Match guards on or-patterns** (`stmt.rs` `match_arm`): a guarded arm whose pattern is an or-pattern is a candidate
  per alternative (the guard runs, and its temporaries drop, once for each alternative that matches; the arm is
  lowered once per alternative). Nested or-patterns under a guard still run it once.
- **Float patterns and literals** (`pat.rs`, `aggr.rs`): `f128` literal and range patterns compare with
  compiler_builtins' comparisons (a literal from its text, or exactly from the `f64` when a macro wrote it; a const
  bound with all 128 bits: it was cut to 64); an integer literal of type `f16` or `f128` (`1f16`) is that float (it
  was the integer's bits). The flat walk stops at such a literal.
- **Drop glue of an enum whose `Drop::drop` unwinds** (`drop.rs` `drop_fields`, `Fx::fields_only`): its active
  variant's fields are still dropped (one drop entry drops the fields without `Drop::drop`); structs had this.
  `drop-trait-enum` waited forever on a channel whose sender was never dropped.
- **Thread-locals whose value holds pointers** (`item.rs` `thread_locals`; codegen `ModuleBuf::tdata_relocs`,
  `macho_fixups::plan_data`, `strip.rs`): the template gets relocations, rebased by dyld like the data image's, and
  each thread copies it (`#[thread_local] static A: &u8 = &42`).
- **Not done**: `super let` tail temporaries (`drop/super-let-tail-expr-drop-order`), the let-chain drop
  comparisons, `issue-90752` and `drop-trait-enum` (timeout; all four done or passing by "lower4"); `let-else-drop-order` is a specialization miss in the
  solver (`ZipImpl::get_unchecked` resolves to its default body); `ptr_fragments` is a checker inference of
  `&mut x as *mut _ as *mut _` (the casts' variables unified); `mir_raw_fat_ptr` needs promoted constants of runtime
  functions evaluated at compile time and shared by content (`&0u8` twice is one address in rustc); const parameters
  of non-scalar types (`adt_const_params`: `shuffle.rs`, `monomorphize-shuffle-index`, `slice-const-param`); inherent
  impls that differ only in a const argument (`impl Foo<true>` and `impl Foo<false>`: the checker picks the first);
  static initializers still run before `main` rather than being data.

### M4 sweep of 2026-12-12, evening ("sweep2")

- **Round 1** (main e719106, after front4's first merge; 20:04-20:34, with complete4's full sweep running beside it,
  so two builds at a time shared the GPU lock): **2,880 pass of 3,411 counted (84.43%)**, 152 skipped, 3,259
  attempted (88.37%). Build errors 248, wrong exit 83, wrong stdout 16, crashes 15, stubs reached 15, run timeouts 2.
  Build wall time median 510 ms (under that load). Against lower2's full sweep (2,848): 35 more pass, 3 fewer, all
  three front4's deliberate `unsupported:` errors (a `for await`, a fn delegation and a pin-ergonomics case had passed
  by compiling the program without the construct). Results: `corpus/results/sweep2-r1.*`.
- **The 531 cases that did not pass in round 1, by root cause and owner** (379 failing, 152 skipped; "fixed" counts
  the ones that pass after this agent's fixes, from the reruns of round 2):

  | cases | fixed | owner | root cause |
  | ----- | ----- | ----- | ---------- |
  | 188 | 0 | complete4 | checker / solver / expander: method probes (arbitrary self types, privacy, supertrait shadowing), `dyn` bindings (`Box<dyn DoubleEndedIterator<Item = isize>>` from an integer `vec!` left the literals `i32`), `for<'a>` binders (`BINDER`, `subtyping-impacts-selection`), unresolved paths, inference variables left at lowering, specialization (`ZipImpl`), splat, unexpanded macros and `STMT_MACRO`, metavariable expressions, hygiene, macro fragments (`deref!` patterns, `field_of!`), derives (`From`, packed `PartialEq`), CoerceMany of closures and fn items |
  | 44 | 0 | lower3 | consts at compile time: generic const expressions, const parameters out of range, const heap, statics read by consts, discriminant expressions |
  | 8 | 2 | lower3 | drop order leftovers (`drop/`, `let-else-drop-order`, `drop-trait-enum` timeout) |
  | 8 | 0 | lower3 | SIMD (gather/scatter, reductions, `simd_shuffle` const indices) |
  | 4 / 4 | 0 | lower3 | `try_as_dyn` soundness (lifetimes) / `ThinBox` |
  | 29 | 0 | deleg | fn delegation 25, `for await` 2, pin ergonomics 2 |
  | 59 | 52 | unowned | optimized builds (`-O`, `-C debug-assertions`, `-C overflow-checks`): skipped |
  | 37 | 33 | unowned | `rust_test_helpers` (a C library): skipped |
  | 36 | 0 | unowned | the libtest harness (`--test`): skipped |
  | 20 | 0 | unowned | other flags and C libraries (frameworks, missing libraries, Windows, `-Z fmt-debug`, `--env-set`, `--extern`): skipped |
  | 55 | 12 | unowned | lowering one-offs and wrong results (below) |
  | 12 | 0 | unowned | async drop (`AsyncDrop` glue: `Foo::drop()` where `Foo::async drop()` is due) |
  | 7 | 0 | unowned | coroutine and future layouts (`size_of_val` of futures, niches, overlapping locals) |
  | 5 / 5 | 0 | unowned | backtraces (symbolication) / inline `asm!` |
  | 3 | 2 | unowned | foreign fns the program defines itself (`#[no_mangle]`) |

- **Fixed** (regression programs `tests/m4/f35`-`f43`, rule 200 in `TYPES.md`):
  - **Optimized builds** (f35): the driver takes `-O`, `-C opt-level`, `-C debug-assertions`, `-C overflow-checks`
    and `-Z ub-checks` with rustc's defaults; they set the user crate's `debug_assertions`, `overflow_checks` and
    `ub_checks` cfgs, and without overflow checks (`Cx::overflow_checks`, per instance) the arithmetic of the user
    crate's functions and closures and of std's `#[rustc_inherit_overflow_checks]` fns and closures (`Add::add`,
    `Step::forward`, the closures of `Sum` / `Product`; a closure's attribute is the leaf before it in its parent)
    wraps, shifts take their amount modulo the width, and `intrinsics::overflow_checks()` is false. std's other
    functions still check, as in a debug build (rustc's std, built without overflow checks, wraps there: a difference
    only for std code that overflows). The flat walk stops at functions without checks. The sweep passes the flags
    instead of skipping 59 cases; 52 pass.
  - **Native libraries** (f36): `-L` / `-l` and the user crate's `#[link(name = "..")]` (frameworks and `raw-dylib`
    aside): `libNAME.dylib` from the `-L` directories (else `/usr/lib`, the shared cache's) is loaded by the
    executable (`LC_LOAD_DYLIB`, bind ordinals 2..: `ModuleBuf::dylibs`, `import_lib`), and the imports libSystem
    lacks bind to it; a library on disk is not loaded by the compiler, its exports are read from its export trie
    (`concorde-driver` `native.rs`). Static archives are not linked. The sweep builds
    `tests/auxiliary/rust_test_helpers.c` with clang as a dylib once (`corpus/work/native`) and passes `-L` to every
    case, as compiletest does; a foreign fn the user crate defines itself (`#[no_mangle]`, `#[export_name]`) is called
    directly (`Cx::exported_fn`).
  - **C aggregates** (f41, `cabi.rs`, "Calling convention" above): 15 of the helper cases pass a struct by value.
  - **Expected types of `if` / `match` / `loop` / blocks** (f37, rule 200): the arms coerced into the expression's
    own variable, which the first arm decided, so `let d: &dyn Debug = match r { Ok(ref s) => s, Err(_) => v }`
    unsized one arm only: std's `Debug for process::Output` printed a `&str` with `Vec<u8>`'s vtable (`stdout: []`),
    a thin pointer read as a fat one crashed, `break &[17u32]` read three elements.
  - **Or-patterns with guards** (f42): a failing guard retries the arm with the next combination of alternatives.
  - **Compound assignments** (f43): builtin only where the checker saw scalars (generic `T: AddAssign` with `T = i32`
    calls `add_assign`); an overloaded one borrows the left place before the right operand runs.
  - **Literals and layout** (f38-f40): `f32` literals round once from their text (`9007199791611905.0`); `1f16` /
    `2f128` are floats; `f16` / `f128` constants in patterns compare with `==`; `repr(align(0x10000))` (hex, octal,
    binary, `_`); `derive(Hash)` of a one-variant enum hashes no discriminant.
  - Testkit: compiletest's `rustc-env` / `unset-rustc-env` reach the build (`option_env!`).
- **Round 2** (reruns of the 99 newly attempted cases and of every failing case, with the fixes through d9753d2):
  **2,981 pass (87.39%)**, 56 skipped, 3,355 attempted (88.85%).
- **Round 3** (full sweep at 4509bf1, 21:17-21:51, other agents' sweeps beside it): **2,986 pass of 3,411 counted
  (87.54%; round 1: 2,880, +106, none fewer)**, 56 skipped, 3,355 attempted (89.00%). Build errors 250, wrong exit 70,
  stubs reached 16, crashes 17, wrong stdout 14, run timeouts 2. Build wall time median 634 ms (under load). 32 cases
  first failed because another agent's sweep of the same case removed the shared output directory mid-build
  (`corpus/work/sweep-<key>`, now per process: `sweep-<key>-<pid>`) and were rerun; one build of
  `macros/concat-rpass.rs` crashed the compiler (SIGSEGV on a worker thread) and passed when rerun: a
  nondeterministic crash, not reproduced. Results: `corpus/results/sweep2-r3.*`.
- **After round 3** (f44): a foreign fn used as a value (`indirect_call(get_x, s)`, `abs as unsafe extern "C" fn`)
  is a function of the internal convention that calls it (`Fx::lower_foreign_shim`; not C-variadic ones);
  `foreign-fn-with-byval` passes.
- **Left, unowned** (by size): the libtest harness (`--test`, 36 skipped: `#[test]` fns become `TestDescAndFn`
  consts and a generated `main` calls `test::test_main_static`; an expansion feature), async drop (12), coroutine
  and future layouts (7), backtraces (5), `asm!` (5), huge stack frames (`huge-stacks`, `init-large-type`,
  `issue-28950`: stack overflows rustc's optimizer avoids), foreign statics of other libraries and fn pointers to
  C-variadic or `#[track_caller]` foreign fns (`static-mut-foreign`, `variadic-ffi`, `track-caller-ffi`), and one-offs: `type_name` of nested and verbose
  types (3), `#[track_caller]` closures and async fns (3), `alloc_error_hook` (2), promoted constants of equal value
  sharing an address (`mir_raw_fat_ptr`), `cast-rfc0401` (`&*p` of a dangling pointer read through), `unsized3-rpass`
  (SIGBUS), `fn pointer to Virtual` (2), offset_of of tuples and slices (3), lowerer index panics (3), `many-closures`
  (a stub per closure), `no_std` allocation (`__rdl_alloc`, 2), C-variadic definitions (`VaList`, 5), CRLF in
  string literals.

### Several crates (agent "crates", 2026-12-12)

The library crates compiled with the program (`docs/ARCHITECTURE.md`, "Several crates") come to lowering as
`Env::libs` (`inst::LibKrate`: crate index, its root file as loaded and as `Location`s show it, its `-C
overflow-checks`); the user crate has an entry too. What was "the user crate" is the user crate or a library
(`Cx::is_user_crate`, `in_user_crates`): failures fail the build (`worklist::is_user`), `#[link]`s, exported fns
(`#[no_mangle]`, `#[export_name]`), the `#[panic_handler]`, externally implementable items, and `#[rustc_intrinsic]`
fns declared outside core (the intrinsic of their name). The entry point stays the user crate's root `main`, or a `use`
of one from a library (`pub use lib::f as main;`). Overflow checks are per crate (`Cx::overflow_checks`): a library's
fns and closures check by its own flag; std's `#[rustc_inherit_overflow_checks]` fns follow the program's (an instance
is shared by every crate that uses it: rustc's per-crate instances, `iterators/rangefrom-overflow-2crates.rs`, are
not modelled). EIIs match an implementation attribute through an `extern crate` alias (`#[codegen::eii1]`) and through a
`use` rename of the declaration's attribute (`pub use private::eii2 as eii3;`). `Location` paths: the crate whose root's
directory is the longest prefix of the file names it (`caller.rs`), with `--remap-path-prefix` applied by the driver to
the root's shown name. A `#[rustc_legacy_const_generics]` fn called with a turbofish (`foo::<{1 + 1}>(a, b)`) is not
in the legacy form: the legacy form leaves const arguments without a value, the turbofish gives them one.

The tests/ui run-pass cases with aux crates (`corpus/results/crates.*`, 404 ids, `concorde-testkit sweep --include-aux`):
395 counted (9 that rustc's own harness setup cannot run: aux binaries, 3 compile failures), 58 skipped (50 proc
macros; `--test` 2, `-C linker-plugin-lto` in an aux crate 2, `-Z on-broken-pipe` 2, `--error-format` 1, a C library
1), 337 attempted, 308 pass (91.4%; the first sweep with the infrastructure alone: 285 of 328). The 29 failures, by
cause, and whether one crate fails the same way:

| cases | cause | one crate too |
| --- | --- | --- |
| 4 | checker: patterns that are paths to consts and type aliases (`<T as Tr>::C`, `S2 { .. }` with `type S2 = S`) | yes |
| 4 | macro 2.0 hygiene of items across crates (`hygiene/cross-crate-*`, `view-types/hygiene.rs`) | yes |
| 2 | `extern crate x as y;` inside a fn body: the body resolver does not enter a block's extern crate | no |
| 2 | an unstable trait method of a `staged_api` crate is still a probe candidate (`inference_unstable`, `supertrait-shadowing/unstable`) | std's unstable trait methods too |
| 2 | an `extern` static defined by a `#[no_mangle]` static (`check-recursion-foreign`, `thread-local-extern-static`) | yes |
| 1 | `#[rustc_inherit_overflow_checks]` instances per crate (`rangefrom-overflow-2crates`) | no |
| 1 | `#[used]` constructors in `__mod_init_func` (`used_with_archive`) | yes |
| 1 | tail expression drop order of a 2021 macro's output in a 2024 crate (`tail-expr-drop-order`) | per-span editions |
| 2 | backtraces with line tables or through a dylib | yes |
| 10 | single-crate gaps: closure capture precision, async drop, coroutine resume (SIGBUS), default type parameters in an expression path, `X: const Tr` bounds (parse), `TypeId` of late-bound regions, a trait alias's methods, a projection that depends on a downstream impl for a `dyn` type (`coherence/pr-review-132289-2`), an async fn's size, a macro 2.0 method | yes |

### Promoted constants, statics as data ("lower4", 2026-12-12)

Regression programs `tests/m4/f39`-`f43`, `tests/m7/d32`, `d33`.

- **Promoted constants of run-time functions are evaluated at compile time** (`expr_cast.rs` `promoted_const`,
  `ceval.rs` `eval_promoted`): the operand of a promoted `&` (`&0u8`, `&[1, 2, 3]`, `&CONST`, `&(3 + N)`, and the
  array of `&CONST[i]`) is an anonymous const of the body (`ANON_CONST` with `PROMOTED_BIT` on its node: its value
  after the operand's adjustments), evaluated like a const block and placed as a `CONTENT` item (`Cx::install`), which
  the merge keeps once per content: `&0u8` twice is one address, as in rustc (`mir_raw_fat_ptr`), and taking the
  reference stores nothing. A value placed earlier in the module logs its functions and statics again at each use
  (`log_targets`: what `main` reaches). Nothing whose base needs drop is promoted (`&BAR.0` of a `const BAR: A` with a
  destructor makes a temporary `A`, dropped at the end of the statement: `dropck/issue-34053`). Not in const and static
  initializers (their promoteds are stored where they are
  made, as before), not for zero-sized values (their alignment), and where the evaluation fails (the value is computed
  and stored where it stands, as before). Std hello: about 200 promoteds, lowering time unchanged within noise, 887 ops
  fewer. ("lower5") An operand's adjustments may be an unsizing, a reify or a shared reborrow (a `Deref` then a shared
  `Borrow`: `"x"` coerced in `&["x"]`), and a shared `&` of a constant inside one is constant too (`&[&[1, 2]]`; not
  of a value that needs drop: `&&D(..)` makes a `D` temporary): `{ let a: &'static [&'static str] = &["helper"];
  v.push(a) }` was a frame temporary that dangled once the block's frame was reused (m4 `f53`). A lone autoderef
  (`&S.0` of a const parameter `S: &MyStr`) is a place in the referent. The flat walk does the same for values
  without pointers and stops at the others (placing those declares functions and statics, which a walk that stops
  cannot take back); a walk that stops forgets what it placed (`forget_installed`).
- **`super let` in a block no `let` extends** (`stmt.rs` `let_stmt_in`, `stmt`; rustc 1.99's #145784): its initializer
  is neither an extending expression nor a temporary scope, so its temporaries, then its binding, are held by the
  statement (`hold_temps`: `stmt` does not drop what the statement made, at the depth of the statement around the
  block) and dropped with the temporaries of the statement around the block, newest first; a terminating block (a
  branch, a loop body, an arm) drops them at its end. `pin!({ &D(1) as *const _ })` as an argument drops `D(1)` at the
  end of the block's tail in 2024 (it was extended to the statement), nested non-extended `super let`s keep their 2021
  tail temporaries to the outer statement, and a `super let` in an `if` branch or a loop body is dropped there (it
  leaked). In a block a `let` extends, a `super let` (any pattern) extends into that `let`'s scope (`extend_ent`),
  also when the `let`'s pattern is not a plain name (`let _ = pin!(..)` dropped at once). The `super_pending` hand-over
  is gone.
- **Enum variants a `match` forgot** (`moves.rs` `forget_variants`, `reinit_variants`): rustc's drop elaboration takes
  the other variants' move paths as uninitialized along a switch's edge to one variant, and a mutable borrow or raw
  address of a place as initializing everything under it. Here a variant that a moved part's path goes through gets a
  flag of its own (`declare_parts`); entering a `match` arm, `if let` or `let else` whose pattern names a variant sets
  the other variants' flags, a `&mut`, `&raw` or `&mut` autoref of the place clears them, a whole assignment clears all,
  and a drop of the local skips a variant whose flag is set: `Some(..)` written through a raw pointer after `match foo {
  None => .. }` leaks the part a later pattern leaves, as in rustc (`issue-90752-raw-ptr-shenanigans`).
- **An `if let` guard's let chain** (`stmt.rs` `guard`) keeps its bindings and scrutinee temporaries in creation order
  (each `let` a scope of its own, as an `if let` chain's in 2024); its temporaries went before all of its bindings
  (`drop-order-comparisons-let-chains`).
- **A method that takes `self` by value, called on a `dyn` value** (`unsized_fn_params`; `closure.rs`
  `lower_vtable_shim`, instance kind `VSHIM`, `dynobj.rs`, `call.rs` `dyn_receiver`): the receiver `*boxed` is its
  place (an unsized value keeps its place and metadata, `load_v`), the call passes the data pointer as any virtual call
  does, and the vtable slot is rustc's `VTableShim`, which moves the value out and calls the method (mangled
  `..::{shim:vtable#0}`), the caller's location last when the trait declaration tracks
  (`unsized-locals/track-caller-vtable-shim`). A closure's slot keeps its body (it takes its environment by pointer).
- **Const parameters of types other than words** (`adt_const_params`, `unsized_const_params`; `ceval.rs`
  `eval_consts`, `kept_const`, `place_expr.rs` `const_param_value`): `eval_consts` makes a const a `ck::VALUE` only when
  its type is an integer, `bool`, `char` or float; any other (`&'static str`, `&'static [u8]`, a struct, a SIMD index
  vector) stays the unevaluated const in the instance's arguments, an anonymous one with the arguments it is evaluated
  with (`[UNEVAL, owner, args or UNSET, ANON | node << 2]`), and is evaluated where the parameter is used (a byte string
  for a slice gets its length as metadata: the checker leaves `b"AAAA"`'s type `&[u8; 4]`). Two arguments written apart
  are two instances even when their values are equal (rustc's valtrees make them one). A generic argument's anonymous
  const is its value after its adjustments (`lower_anon_const`: `ety`; a const block's stays before them). A program's
  own `#[rustc_intrinsic] simd_shuffle_const_generic::<T, U, I>` is `simd_shuffle` with the indices of `I`
  (`call.rs` `shuffle_const_generic`). `slice-const-param` failed one line: the checker typed `{ &[0x41, 0x41,
  0x41, 0x41] }` as `&[i32; 4]` without the parameter's expected `&'static [u8]` (done: `TYPES.md` rule 626).
- **A static's value is data** (`ceval.rs` `static_value`, called by `Cx::static_data` when it makes a static's room):
  the initializer is evaluated at compile time (as consts are; reading other statics as before) and written into the
  room, its pointers relocations: functions, rodata strings, other statics' rooms (made, and given their values, the
  same way), immutable memory (vtables, `Location`s, consts' values) placed once per content. Memory the evaluation made
  (`CTarget::Own`: the referent of a `&rvalue` of the initializer, a const heap allocation) follows the value in the
  static's own item, so two statics never share it (`static mut A: &mut [i32] = &mut [1, 2]` and `B`'s); the merge
  keeps one copy of the item per def and writes its relocations to other new items once every item is placed
  (`merge_data::layout`, `pending`). Such a static's initializer is lowered (a root) but not run: the replay still walks
  its references (what the value points at), and `inits` leaves it out when every shard that gave it room has its value
  there (`done.rs`; evaluation is deterministic, so they all do). An evaluation that fails (statics that read each other
  while being evaluated: `static A: Node = Node { next: &B }` with `B` pointing back; extern statics) leaves the room
  zero and the initializer running before `main`, as before; so does a value that points at a thread-local.
  `CONCORDE_STATIC_DATA=0` turns it off. Std hello: all 33 statics `main` reaches are data, none is initialized before
  `main` (it was 31 initializers).
- **Const evaluation keeps an explicit stack** (`ceval.rs` `eval_key`, `const_deps`, `Scratch::need`): the outermost
  evaluation first evaluates the consts and statics an initializer names by path that are not known yet (from its
  stack, deepest first), so a chain `C_n = C_{n-1} + 1` is evaluated from its end with no nesting; a const needed
  `NEST` (8) levels deep anyway (through a const fn, a generic argument) stops the evaluations under way (not a failure:
  `NEEDED`), is evaluated by the outermost, and they run again. Before, nesting went 32 levels deep natively (each level
  a scratch module and an 8 MiB interpreter stack), then fell back to calling the initializers, whose values were not
  kept: 3,000 consts named last link first took 1.7 s of lowering (26 s of system time, the shards' scratch modules
  contending), now 0.4 s; `consts/chained-constants-stackoverflow` (350 links) 69 -> 72 ms, std hello unchanged within
  noise.
- **What the evaluator gives back is cleaner** (`interp.rs`, `ceval.rs` `value_mask`): a frame starts zeroed, and the
  top-level value's padding is zeroed by its type, which also says where pointers may be (references, raw and fn
  pointers, unions and types without a layout here); every other word is an integer whatever it holds. Before, a
  padding word with a stale stack address (`Mutex<Vec<u32>>`: the poison flag and seven bytes left by an earlier call)
  failed the evaluation, and one with a stale data address would have become a relocation over the flag. Pointer words
  of a value are zero in its bytes (their relocations say what they hold), so equal values from different evaluations
  are equal bytes and are placed once.

### The lowering long tail ("lower6", 2026-12-13)

Regression programs `tests/m4/f62`-`f70`, `tests/m6/u17`, `tests/m7/d34`.

- **`Fn*` methods of a closure named as methods or paths** (`zero.call_mut(())`, `f.call((x,))`,
  `FnOnce::call_once(c, args)`): the solver answers with the closure's body, whose stand-in def is past the world's
  defs; `call_def` took it for an ordinary fn (a lowerer panic, index out of bounds). It goes through the
  `closure_once` shim's untupling, which no longer drops a `FnOnce` closure's environment after the call (the body
  owns it).
- **A trait method of a `dyn Trait` as a fn pointer** (`<dyn Tr>::m as fn(_)`, `ToString::to_string as
  fn(&dyn ToString) -> String`, `Trait::foo` with `Self = dyn Trait`): rustc's `Virtual` instance reified, instance
  kind `VIRT` (`closure.rs`, `lower_virtual_shim`), a function of the method's signature that makes the virtual call
  through the receiver's vtable slot, mangled `..::{shim:reify#0}`. Not done: `#[rustc_align]` on the method (no
  function alignment in the back end, tests/ui `attributes/fn-align-dyn.rs`).
- **A const borrowed by an autoref** (`TEST_DATA.len()`, `CONST == x`; `expr.rs` `adjusted_at`, `expr_cast.rs`
  `promoted_borrowed_const`): promoted as rustc promotes `&CONST`, the reference points at the value placed in the data
  image once per content instead of a copy in the frame (a 32 MiB array made `main`'s frame too big for the back end,
  `mir/mir_heavy_promoted`). Not for a value that needs drop or has interior mutability, nor in const initializers.
  Array repeats (`aggr.rs`, `repeat_expr`) fill by doubling copies of what is filled (about log2(len) copies of sizes
  known at lowering, where a loop copied one element per iteration: 200M steps of const evaluation for `[42u8; 32 <<
  20]`). The const evaluator's stack (`interp.rs`) covers the top of a 256 MiB region and grows on demand (it was a
  fixed 8 MiB); a grown stack is not kept for the next evaluation. A function of the user crate that the back end
  rejects but the executable leaves out (that array's const initializer, a 64 MiB frame) is stubbed and counted like
  std's, not a build error (`codegen.rs`). The flat walk stops at such a borrow.
- **Uninhabited code that must compile**: a `match` on a scrutinee of type `!` is unreachable after it (`match return
  () { () => .. }`); a field of a variant a single-variant layout leaves out (`B(Empty)`, `Some` of `Option<!>`) is at
  offset 0, as rustc's `for_variant` gives it.
- **`assert_inhabited`, `assert_zero_valid`, `assert_mem_uninitialized_valid`** (`init_check.rs`): rustc's
  `check_validity_requirement` in its lax form (`might_permit_raw_init_lax`: the scalars of the representation accept
  all-zero or all-`0x01` bytes, a reference or box points at nothing aligned or sized, fields recursively, not array
  elements, union fields or a multi-variant enum's variants; a wide pointer's vtable is a `&[usize; N]`), decided per
  instance as rustc's codegen does; a failing type calls `panic_nounwind` with rustc's message (the type with full
  paths, the local crate's from its root: `type_name` without the crate's name). They were no-ops: `mem::zeroed::<&T>()`
  went on with a null reference. `-Zstrict-init-checks` is not supported. The flat walk stops at a failing check.
- **Floats**: the `*_fast` intrinsics are the plain operations; SIMD `maximumNumber` / `minimumNumber` lanes
  (`simd_lanes.rs`, `lane_fmax`) by compares (a signaling NaN lane yields the other; libm's `fminf` returned a NaN);
  float-to-integer `as` in the const evaluator saturates at the target's width (`f32::INFINITY as i8` was -128: the
  64-bit conversion clamped at `2^63 - 1` as an `f64`, which is `2^63`, and wrapped).
- **`&x as &U` by dereferencing** (`expr_cast.rs`, `deref_cast`): `&String as &str`, `&Box<[i32]> as &[_]`, `&&str as
  &str`: the pointee is dereferenced (boxes, references, `Deref` impls) until it is `U` or an array of `U`'s element,
  as rustc's coercion does; the checker records none of the steps (TYPES.md 540 gives `[_]` its element).
- **`offset_of!` of any type its tokens spell** (`offset_of.rs`): a small parser over the macro's tokens (paths with
  generic arguments, turbofish or not, references, raw and fn pointers, tuples, arrays, slices, `dyn` of traits,
  primitives), names resolved by last segment among structs, unions, enums and type aliases (crate, then module, then
  the prelude's item decide between several), fields through `.` with float tokens split (`0.1.1`), an enum's variant
  first (`Some.0`). A struct whose tail is a projection that normalizes to an unsized type may be unsized
  (concorde-layout `may_be_unsized`, `<[i32] as Mirror>::Assoc`). Not done: generic parameters of the enclosing fn
  (`offset_of!(T, f)`), defaulted generic arguments left out.
- **Temporaries**: parentheses are transparent for extending expressions (a macro's `$e:expr` comes in invisible
  ones: `let _ = (temp().1);` kept `temp()` to the end of the block), and a field's or index's base temporary is
  extended only under a `&` (`place_ext`): `let v = (temp().1, 77)` drops `temp()` with the statement
  (`let-else/let-else-drop-order`).
- **A `ref` / `ref mut` binding of a guarded arm** is one local in the guard and the arm (`guard_refs`): `&z` was a
  different address in each (`match/match-ref-mut-stability`).
- **Libtest from a module file**: the driver looks for `extern crate test;` (and `proc_macro`) in the program's module
  files too, not only its root (`numbers-arithmetic/saturating-float-casts.rs`).
- **A constant scrutinee a `let` borrows** (`let [_, ref x @ .., _] = [N(1), ..];`, `pat.rs` `scrutinee`) is promoted;
  in a const or static initializer the value goes in the data image, the const's memory (it was the evaluation's frame,
  read back as zeros: `array-slice-vec/subslice-patterns-const-eval`). A pointer, reference or fn cast to an integer is
  never promoted (`exposes_address`: `&(square as usize)` gave the evaluator's fake address, `mir/mir_coercions`); the
  flat walk has the same rule.
- **A trait const of type `Self` named without its `Self`** (`Zero::ZERO` as a pattern, `item.rs` `const_inst`) has
  the use's type as `Self` (`consts/const_in_pattern/issue-73431`).
- **References to raw slice pointers** (`let p: *const [u8] = &*q;`, `&arr()`): the checker's coercion now waits for
  the source (TYPES.md 542), so the lowering gets `Deref, Borrow, Unsize, MutToConst` and the array's length (it got
  `MutToConst` of a reference typed `&[u8]` with no length: garbage). A wide pointer cast to an integer (no such cast in
  Rust; a `_` inferred as a slice) gives its address (`expr_cast.rs`, `num_cast`).
- **A struct update in a closure that captured the base field by field** (`S { a, ..s }` captures `s.b` in edition
  2021, `aggr.rs`): each field taken is its own capture, moved out of the environment of a `FnOnce` closure (`s` was
  "unbound local", `2229_closure_analysis/run_pass/fru_syntax`).

### Coroutine layouts as rustc's ("lower5", 2026-12-13)

`coro_live.rs`, `concorde-layout` `calc_coro.rs`; m8 `c06_sizes`. A coroutine (a `#[coroutine]` closure, an `async`
body, a `gen` block) is laid out as rustc lays it out, so `size_of_val` of a future or coroutine is rustc's: the
upvars, a tag of the smallest unsigned integer that holds `3 + suspension points - 1` states, the saved locals live
across more than one suspension point (or in conflict with a local of another point) in that prefix, each suspension
point's other saved locals overlapping the other points' after it, no niche (#63818). This replaces the body area that
held every object of the body plus a snapshot of the whole frame (`coroutine/discriminant`, `niche-in-coroutine`,
`overlap-locals`, `resume-arg-size`, `size-moved-locals`, `async-fn-size-moved-locals`, `async-fn-size-uninit-locals`
pass; the sizes of every case in them equal rustc's).

- **Objects** (`Base::Obj`): in a coroutine body every object `Fx::obj` makes, its upvars and its tag are numbered;
  every access computes the address with an `AddI` that `finish` patches: from the coroutine for an object saved
  somewhere, a `FrameAddr` of frame room for any other. The lowering records what it does to each object
  (`CoroFx::events`): reads, whole and partial writes (`write_kind`), borrows (`addr`; `addr_as` names the internal
  uses that are not: an sret buffer is a write, a by-pointer argument copy a read, an array fill a partial write), the
  end of its storage (a local's scope, `coro_scope_end`; a borrowed temporary's statement, or the scope a `let` extends
  it to, `coro_stmt_end`; a dropped temporary or entry when it is all of its object, `coro_temp_end`; a `super let`'s
  binding never), a move of all of a local (`note_move`), where it is made (`EV_ALLOC`: what it held before is dead),
  and `let _ = local` (rustc's `PlaceMention`: a use). A drop path or landing pad ends the storage of everything but
  the entries it drops (`EV_DEADALL`), each after its drop, as rustc's drop and unwind trees end every local's storage
  on the way; so does the terminate pad.
- **Control flow**: `finish` rebuilds the blocks from the placements (`FuncBuilder::placed`, tracked in coroutine bodies
  only) with each suspension point leading to where it resumes and to its drop path (rustc's `Yield` edges); the
  physical save, return, dispatch and restore code is not part of it (the save and restore blocks are emitted after the
  analysis).
- **Analysis** (rustc's `locals_live_across_suspend_points`, `compute_storage_conflicts`): constant propagation of 1-byte
  slots decides the branches on drop flags whose value is known (they are folded: the branch tests a slot that is 0 on
  every entry, or becomes a `Nop`), as drop elaboration keeps a flag only where a drop is conditional; liveness of frame
  bytes (cut at every access's ends) and of objects; objects that need storage (written or borrowed, until a move out
  of an unborrowed one or the end of their storage: `MaybeRequiresStorage`); borrowed objects (`MaybeBorrowedLocals`,
  which counts drops). A suspension point saves the objects live there (for `static` coroutines and `async` bodies also
  the borrowed ones) that need storage, and the frame bytes live there (values in flight, drop flags) minus the
  parameters. Two saved objects conflict when they need storage after the events of one op or at a block's end (as
  rustc observes statements after their early effects, never a bare block entry); frame bytes conflict with everything
  (rustc's drop flags are always live). A read of an object whose storage may have ended is refused (an error, never a
  lost value). `CoroShape` (the saved locals' sizes, alignments and niches, the locals per suspension point, the
  conflicts) is what the scratch lowering measures (`measure_coros`) and the real lowering checks.
- **Layout** (`calc_coro.rs`, a port of `rustc_abi::layout::coroutine`): eligibility (a local in more than one variant,
  or the one with more conflicts of a conflicting pair, goes to the prefix; with fewer than two variants in use,
  everything), the prefix laid out by `univariant` (reordered), each variant `Prefixed` after it.
- **Code**: each suspension sets the tag (its store's type is patched to the tag's) and jumps to its save block, which
  stores the live frame bytes into the coroutine and returns; the dispatch restores them before going on or dropping.
  `discriminant_value` of a coroutine reads its tag (it was 0).
- **Which drop flags are kept** follows from which drops share code, as in rustc's drop trees: the drop paths share the
  drop of an entry followed by the same rest (the coroutine drop tree; the rest keep their depths for the pads of
  those drops); a value being dropped, and the entries dropped before it on the same exit, are no entries of the
  landing pads of the drops after it (`Fx::dropping`, `drop_in_order`: rustc's drop of a place unwinds to the drops
  after it), nor is a `let`'s binding while its initializer runs (rustc schedules its drop afterwards); and in a block's
  tail before 2024 an `.await` leaves a marker entry at the enclosing depth for rustc's `into_future` temporary, whose
  storage ends every later unwind chain below the block's locals (`joined` in `async-fn-size-moved-locals`).
- **`async fn` arguments** move from their upvars into locals of the body (`own_captures_in`, `CoroFx::cap_local`), as
  rustc's desugaring does: both have room in the layout.
- Not as rustc: a temporary without drop glue that is never borrowed has no end of storage (liveness alone decides);
  slots live across a suspension are always in the prefix; Concorde's own temporaries (a scalar in flight, a pointer to
  a place) are saved where rustc saves a MIR temporary of the same size, mostly.
- **Debugging**: `CONCORDE_CORO_DEBUG=1` prints each coroutine's layout, saved locals and conflicts, `=2` also its ops
  with their events and folded branches (and on an analysis error), `=3` the conflict observations.

### Values in their destination, huge frames, lazy statics ("lower7", 2026-12-13)

Regression programs m4 `f74_values_in_place`, `f75_static_cycles`, `f76_extern_statics`, m8 `a15_async_drop_box_alloc`.

- **Destination passing** (`expr.rs` `expr_dest`, `take_dest`): an expression whose value goes to a known place is made
  there instead of in an object of its own that is then copied: a simple `let`'s binding (`expr_to`), a block's tail,
  `if` / `match` arms and `break` values (`expr_into`, `result_dst_at`), the fields and elements of tuple, array,
  struct and repeat expressions (`dest_or_obj`), a tuple-struct or variant constructor call (`call.rs` `ctor_into`), a
  call's result (`sret_dst`: `call_node` gives the place to the final `emit_call`, whose callee writes it through
  sret), the body of a fn or closure returned through sret and `return e` (`ret_place`: the caller's sret place), an
  argument passed by pointer that is no place (`unwind.rs` `arg_value`: made in its own object, which `emit_call`
  passes as the callee's copy, `built_args`), and `write_box_via_move(b, x)` (`vec![..]`: `x` made in the box, as
  rustc's MIR building does). The place must be the value's final one that nothing reads or borrows before the
  expression is done, the expression must have no adjustments, and the value must not be a scalar; a part made in place
  is a drop entry while the later parts are made (`hold_part`), as before; a `return` or `break` inside a value being
  made at the place it would store to (`Ok(Foo { x: Bar(..), a: return Err(..) })`, `'b: { S { a, b: break 'b .. } }`)
  makes its own value elsewhere and stores it after the parts are dropped (`parts_in`). `store_v` copies nothing when the value is
  already at its place (`same_pl`, also through a pointer now). Off in coroutine bodies (their layouts are rustc's,
  measured from the objects the body makes). `CONCORDE_DEST=0` turns it off. Std hello: 2,511,676 -> 2,367,167 ops,
  executable 6.33 -> 5.93 MB, lowering time unchanged (39.7 vs 40.0 ms, medians of 7 interleaved, under load).
- **`mem::zeroed::<T>()` in place** (`item.rs` `special_item`; `#[inline(always)]`, `#[track_caller]` in core): the
  result's place is zeroed (with `memset` from 256 bytes, `place.rs` `zero`); unoptimized, the call held two copies of
  the value. `[x; N]` fills the rest with `memset` when the element is a byte or an integer literal zero
  (`[0u8; u32::MAX as usize]` was a loop of four billion copies).
- **Stack probes** (codegen `IR.md`, the prologue's long form): a frame of 16 KiB or more probes the stack every 4 KiB
  on the way down, as rustc's builds do, so a frame larger than the guard page faults in it and std reports the
  overflow (`abi/stack-probes`: its 1 MiB `MaybeUninit::uninit()` local, made in place, is never written, so nothing
  touched the frame before).
- **Huge frames** (`Base::Huge`, `place.rs` `HUGE`): an object of 16 MiB or more goes to an area above the far area
  (`FuncBuilder::reserve_huge`), so the frame may pass 4 GiB; frame addresses past 16 MiB and prologues of 16 MiB or more
  take their long forms (codegen `IR.md`; the interpreter runs the long prologue). Objects must start below 4 GiB (one
  such object per frame, in practice).
- Frames these give (`CONCORDE_FRAME_LOG=bytes` prints every lowered function with a frame at least that large,
  `CONCORDE_FRAME_DUMP=name` also its ops): for a 32 KiB message, std's `zero::Channel::send` closure 920 -> 362 KB,
  `mpmc::send` 329 -> 132 KB, `Option::unwrap` 131 -> 66 KB, `MaybeUninit::uninit` 66 KB -> 224 bytes (only its frame record and slots). `huge-stacks` (both
  revisions), `init-large-type`, `issue-28950` (`vec![zeroed::<[u8; 32768]>()]` on a 16 KiB stack) and
  `channel-stack-overflow-issue-102246` pass.
- **The flat walk** mirrors destination passing where its instructions can (a result place, an aggregate's object, a
  `let`, a constructor call: the place instruction is reused, and no store is made of a value made in place) and stops
  where they cannot (a call whose result or by-pointer argument is made in place: its call instruction makes its own
  copies; `mem::zeroed`; `write_box_via_move`). Std hello: 34,174 functions walked (38,795 before), all equal. Check
  mode now rolls back the relocations a walk added (a walk that did not follow the lowerer left them pointing into the
  lowerer's data).
- **Stack colouring** (`colour.rs`, m4 `f77_stack_colouring`): a function (no coroutine body) whose frame objects of
  more than 16 bytes pass 32 KiB (`CONCORDE_COLOUR_MIN`; `CONCORDE_COLOUR=0` turns it off) is lowered again with those
  objects tracked as a coroutine body's are (`CoroFx` of flavor `COLOUR`: `Base::Obj`, `coro_live.rs`'s events; `in_coro`
  tells a real coroutine body), and at its end the objects whose address never escapes (no `EV_BORROW`) get room by
  liveness: an object is live from a write to the last read after it, over the rebuilt control flow (`body_flow`); two
  objects conflict when one is written while the other is live after the write, or both are live at the entry; room is
  given largest first at the lowest offset no conflicting object overlaps. A borrowed object keeps room of its own. An
  address used later than where it is computed is a borrow when colouring (`addr_deferred`: a C call's by-pointer
  aggregate, an LLVM intrinsic's operands, a byte comparison); the copies a call's arguments are and its result buffer
  are read again at the call (`emit_call`), and an object made in place is not copied onto itself (`store_v`). A
  colouring that fails lowers the function a third time as before (`CONCORDE_COLOUR_LOG=1` says why;
  `CONCORDE_COLOUR_DEBUG=1` prints each coloured function's objects, room, conflicts and events;
  `CONCORDE_COLOUR_ONLY=name|name` limits it). The flat walk stops where the lowerer colours (and at an object of
  `HUGE` bytes). Frames for a 32 KiB message: the `zero::Channel::send` closure 362 -> 133 KB, `zero::read` 263 -> 99
  KB, `mpmc::send` 132 -> 66 KB. M1-M8 and 800 sampled tests/ui cases pass with every function coloured
  (`CONCORDE_COLOUR_MIN=0`; but `macros/proc_macro` and `proc-macro/macro-quote-cond`, whose proc-macro host traps with
  main's build too).
- **Statics are read lazily in const evaluation** (`ceval.rs` `run`, `interp.rs` `State::pending`): the statics the
  scratch code addresses are evaluated when the run first reads one (the read stops the run before its op, which runs
  again once the value is installed), not before the run. Statics that only take each other's addresses (`static A:
  Node = Node { next: &B }` with `B` pointing back) are data now; they ran before `main` before. An evaluation that
  addresses an extern static still fails (its address is no data offset).
- **Extern statics the program defines** (`cx.rs` `exported_static`, `item.rs` `static_data`): `extern "C" { static X:
  T; }` with a `#[no_mangle]` (or `#[export_name]`, also inside `#[unsafe(..)]`: the mangler's `fixed_symbol`) static
  `X` in the user crate or a library is that static (`statics/check-recursion-foreign`).
- **Extern statics of libraries** (`place_expr.rs` `static_place`): any other extern static is the address its import
  is bound to, a `GlobalAddr` of `sub` 2 (codegen: `adrp`/`ldr` of its GOT entry; the merge maps its import as a
  `CallExt`'s, dead-stripping counts no data item for it, the driver checks the import as a call's). It had a room of
  zeros of its own, its "initializer" a build error (`abi/statics/static-mut-foreign`; libc's `mach_task_self_` read 0).
  A function of the user crate that `main` does not reach and that names an import no library defines is stubbed, as
  any library function is (rustc's linker strips it: `linking/executable-no-mangle-strip`); a reached one is still a
  build error.
- **Constructors in `__DATA,__mod_init_func`** (`item.rs` `init_func_statics`): `#[used]` statics in that section (the
  `ctor` crate's way) are called by the generated C `main` first, in def order (`attributes/used_with_archive`).
- **Async drop of a box's allocator** (`async_drop.rs` `async_drop_box_fields`): a `Box<T, A>` whose allocator needs
  async drop needs async drop; in an `async` body its allocator is awaited after the allocation is freed, also when its
  contents were moved out (`moves.rs` `drop_parts`) (`async-drop-box-allocator`).

### Memory-corrupting miscompiles of real crates ("mc1", 2026-12-13)

The cargo corpus's c20_regex_syntax (SIGSEGV), c21_aho_corasick (a double free, SIGTRAP from libmalloc), c22_regex
(both), b05_anyhow and c50_anyhow_thiserror (SIGSEGV) and c38_crossbeam_channel (SIGSEGV) now run like rustc's builds.
Found by building each crate's source as one program (its `src/` with a `main` appended to `lib.rs`, `concorde build
lib.rs --cfg 'feature="std"' ..` beside `rustc` of the same file; or a `[patch.crates-io]` copy of the crate) with a
signal handler that prints `std::backtrace::Backtrace::force_capture()` for SIGSEGV, SIGBUS, SIGTRAP, SIGABRT and SIGILL
(Concorde's builds symbolize their frames); `MallocScribble=1` makes a use after free fail where it happens.

- **A by-value method receiver that is a part of a local moves that part** (`moves.rs`, `scan_moves`,
  `move_path_adj`): the move scan skipped every method receiver as a borrow, so `self.start_bytes =
  self.start_bytes.ascii_case_insensitive(yes)` (aho-corasick's `prefilter::Builder`) had no part flag: the move
  cleared the whole local's flag, the assignment dropped the moved-out old value again (the `Vec<bool>` freed twice
  when the `Compiler` was dropped) and the rest of the local leaked. A receiver without adjustments, or found through
  builtin box derefs (`s.x.with(..)` with `x: Box<D>` moves `*s.x`: the path ends in `BOX_STEP`), is a move of its
  path now; a receiver taken by reference (an autoref) is still none. M7 `d35_receiver_moves`.
- **`mem::replace(&mut x.ast, e)` through a box field** was a checker bug (TYPES.md rule 600): `T` became the field's
  `Box<Ast>`, so `replace` wrote a 16-byte value over an 8-byte box. M4 `f80_replace_through_box_field`.
- **anyhow's erased error object** (b05_anyhow, which builds since tail1's fragment fixes: a SIGSEGV printing an
  error) was a checker bug too (TYPES.md rule 601): a raw pointer coercion unified two unknown pointees, and the field
  `_object: E` took the object type `dyn StdError`.
- **`let b: Big = mem::take(&mut n.left)` with `left: Box<Big>`** (found probing rule 600's neighbours): the checker took
  `T` from the argument, the box, and the lowering stored the returned box pointer as a `Big` (TYPES.md rule 602). The
  checker counts such a mismatch (`stats.mismatches`) but still calls the body clean, so a checker bug of this kind
  reaches the lowering as a silent miscompile.
- **crossbeam-channel's `select!`** (corpus3's c38_crossbeam_channel, SIGSEGV in `run_select`): `sel[i] = (r, i, ptr)`
  with `r: &Receiver<T>` was not checked against the element type `(&dyn SelectHandle, usize, *const u8)`, so the
  tuple was 8 bytes short and the handle's vtable was its index (TYPES.md rule 603). Found by printing the handles in
  a `[patch.crates-io]` copy of the crate: their indices were stack addresses.

### Differential fuzzing (agent "fuzz", 2026-12-13)

`crates/concorde-driver/tools/fuzz/`: `gen.py SEED` writes a random, deterministic, terminating program that rustc
accepts (about 97% of seeds; `fuzz.py` discards the rest), aimed at where the miscompiles were: moves and partial moves
(fields, boxes, by-value receivers, struct update syntax, closure captures, patterns, `let`-`else`), drops (a printing
`Drop` on `D` and on some structs), coercions (unsizing to slices and `dyn`, deref coercions of generic arguments that
the expected type decides, reborrows, raw pointers, `NonNull`, fn items and closures to fn pointers), generic calls
whose parameters the checker infers (`Default::default()`, `Clone::clone`, `mem::take/replace/swap`, `Into`,
iterator chains, `collect`), generic helpers instantiated at user types, `match` with bindings and guards, `?` and
early returns, and panics caught with `catch_unwind`. The model behind it tracks what rustc's borrow checker needs
(moved and maybe-moved places, borrows within a statement, what loops and closures may move, edition 2021's precise
captures); the docstring of `gen.py` has the details. `fuzz.py --seeds A:B --jobs 4` builds each program with both
compilers (Concorde with `--timings`, so a reachable stub is reported as such: verdict `stub`), runs both and compares
stdout, exit status and stderr; a mismatch is saved under `OUT/cases/<verdict>-<seed>/`, and `--reduce` (or
`--reduce-file F.rs`) removes statements, blocks and items while rustc accepts the program and the verdict (and a build
error's first line) stays, then simplifies expressions in the lines left (unwraps the generator's identity-like
wrappers, keeps one element of a list or one arm of a `match`). Std builds take ~0.7 s, so 24 programs take about 15 s
at 4 jobs (unloaded). `gates.sh` runs seeds 5024-5047 (all passing when added); a changed `gen.py` changes the
programs, so check the seeds again then (`fuzz.py --seeds 5024:5048`).

How many generated programs behaved like rustc's builds, by stage of the work (seeds 0-99 of the first generator,
then seeds 1000-1199 and 5000-5059 of the extended one): 1 of 20 at the start (most crashed: the box temporary below),
75 of 97 after the first fixes, 169 of 197 on the extended generator, about 90% after rules 783-784 and the `&?T`
input rule; the open ones are listed in the report of the fuzz task (reduced programs under the fuzz scratch
directory).

Found and fixed:

- **A move out of `*` of a temporary box** (`*gbox(x)`, `*Box::new(x)`, `(*gbox((a, b))).0`): `place_raw`'s `*` of a
  box value registered the box as a temporary but not in `box_temps` (only a deref adjustment did, `deref_box_state`
  now does both), so the moved-out value was dropped again with the box (garbage read, then a trap in `free`). A part
  moved out leaves the rest of the contents to the box's drop (`note_temp_box_part_move`, `BOX_PART` ranges in
  `temp_moved`). A pattern binding in a temporary box's contents (`match *gbox(Some(d)) { Some(x) if .. => .., _ =>
  .. }`, `let [p, ..] = *gbox(arr)`) moves under the box's own flag with `BOX_STEP` paths (`box_temp_origin`), so an
  arm that did not run moved nothing. M7 `d36_box_temp_moves`.
- **`&mut { Box::new(x) }` against `&mut Box<dyn Tr>`**, a checker bug: TYPES.md rule 780. M4
  `f91_borrow_operand_expected`.
- **`f64::max` / `f64::min` of two zeros** (`intrinsics.rs`, `float_libcall`; `simd_lanes.rs`, `lane_fmax`): core's
  `maximum_number_nsz_f64` / `minimum_number_nsz_f64` have fallback bodies that return the second of two equal
  operands, and Concorde compiled those: `0.0f64.max(-0.0)` was `-0.0`. rustc's builds make them LLVM's `maxnum` /
  `minnum`, AArch64's `fmaxnm` / `fminnm`: of two zeros `max` is `+0.0` and `min` is `-0.0` in either order. They are
  lowered as `lane_fmax` now (NaN rules as before), which meets the bits of two equal operands (`and` for the maximum,
  `or` for the minimum); the SIMD lanes (`simd_fmax`, `simd_maximum_number_nsz`, reductions) the same. M4
  `f91_float_min_max_zeros`.
- **A struct update's base in a closure that captured a prefix of it** (`aggr.rs`; `place_expr.rs`,
  `capture_prefix`): `S0 { b, ..v.c.1 }` in a closure that assigns all of `v` (captured whole) looked for a capture of
  each of the base's fields and failed to build ("a struct update's base field that is not captured"). The fields
  are taken through the capture of the longest prefix, as `capture_exact` does for other places. M4
  `f91_struct_update_capture_prefix`.
- **A `for` loop's head temporaries** (`stmt.rs`, `for_loop`): dropped when the loop ends, as rustc's desugaring `{
  let result = match into_iter(head) { .. }; result }` does, also when the loop is a block's tail before edition 2024
  (they were dropped after the block's locals, as a tail's temporaries are).
- **A temporary a pattern may move a part of is an open drop** (`moves.rs`, `drop_parts`; `Fx::open_temps`,
  `open_drop`): rustc decides the drop of a place by the moves that reach it (dataflow), and the end of a statement is
  reached from every arm, so `match [a, b] { [V2(x), ..] => .., _ => .. }` drops the array as a ladder (`b` first)
  even when the first arm did not run. Concorde decided by the run-time part flags, and dropped `a` first. (A local's
  drop still decides by its flags: a `return` before the move reaches its drop without it.)
  M7 `d37_for_head_and_open_array_drops` (both: editions 2021 and 2024).

## Intrinsics, shims and runtime pieces

- **Intrinsics** (`core::intrinsics`, `#[rustc_intrinsic]`): lowered inline where trivial (`size_of`,
  `align_of`, `transmute`, `copy_nonoverlapping`/`copy`/`write_bytes` via `memcpy`/`memmove`/`memset`, `offset`,
  `ctpop`/`ctlz`/`cttz`/`bswap`/`bitreverse`, wrapping/checked/saturating arithmetic, `discriminant_value`,
  `needs_drop`, `type_id`, `type_name`, `compare_bytes` (`memcmp`), `slice_get_unchecked`, `ptr_mask`,
  `align_of_val`, the `atomic_*` family (every ordering as seq_cst on the codegen's LSE atomics), `catch_unwind`
  (`unwind.rs`: a catching landing pad), `abort`, `unreachable`, `assume`, `likely`,
  `black_box`, and
  `const_eval_select` picking the runtime arm; its const arm in const evaluation). The rest map to libSystem libcalls (`__udivti3`, float math
  `sqrt`/`powi`/...).
- **`FnPtr::addr`** (`call.rs`, `shim_call`, builtin `fn_ptr_addr`; 2026-12-12, "complete2"): the solver's builtin
  `FnPtr` candidate of a fn pointer resolves `addr` to a shim, which is the pointer itself as `*const ()` (fn pointer
  `==`, `Ord`, `Hash`, `Debug` through `impl<F: FnPtr> PartialEq for F`).
- **`try` blocks** (`expr_ctl.rs`, `try_block_expr`; "complete2"): the block is on `loops` under `TRY_LABEL`, and a
  `?` inside (`try_expr`) stores `<R as FromResidual<_>>::from_residual(residual)` of the block's type into the
  block's result, drops to the block's scope and jumps to its end, like a labeled `break`; outside one it returns as
  before. A block without a tail is `from_output(())`. (It used to resolve `from_residual` against the function's
  return type: `FlattenCompat::size_hint`'s `try { fhi?.checked_add(bhi?)? .. }` was a stub, so `flatten().rev()`
  and friends trapped.)
- **Overloaded `-` and `!`** (`expr_ops.rs`, `unary`; "complete2"): an operand that is a struct, an enum or a
  reference calls `Neg::neg` / `Not::not` (`-vector`, `!ip`, `-&x`); they were "neg of a non-number".
- **`vtable_size`, `vtable_align`** (`intrinsics.rs`): words 1 and 2 of the vtable (`DynMetadata::size_of`).
- **`#[rustc_comptime]` fns are not lowering roots** (driver `pipeline.rs`): they run only in const evaluation, and
  rustc emits no code for them (the `type_info` reflection intrinsics have none). **`__rust_abort`** (declared by
  panic_abort) is std's `rt::__rust_abort`, unwinding or not (`unwind.rs`, `internal_symbol`).
- **core_arch's LLVM intrinsics** (`llvm.rs`, `arch_table.rs`; 2026-12-12): every fn of an `extern "unadjusted"`
  block (NEON, SVE and SVE2, CRC32, AES/SHA/SM, `rndr`, MTE, `llvm.prefetch`, `llvm.vector.insert`) is the machine code
  rustc 1.99.1 emits for it. `tools/archgen.py` parses core_arch's declarations (link name, types; `archgen_parse.py`),
  wraps each in an `extern "C"` fn (`target_feature` for SVE), compiles the wrappers with rustc -O and keeps their
  instructions without the `ret`: the oracle is rustc itself, and the table is one entry per (link name, signature),
  2,687 of them, 169 KB of source. An LLVM `immarg` (a const generic in core_arch: shift counts, lanes, patterns) is
  compiled for every value core_arch's static assertions allow; the generator fits those variants to bit fields of
  the code (`(a * imm + c) mod 2^n` scattered to given bits) and lists the 28 that fit no field. Lowering (`arch_call`,
  from `call` before the arguments are evaluated) computes each parameter's class from its type, checks it against
  the entry's signature, evaluates the immediates as anonymous consts of the caller, places the arguments as the C
  convention does (integers in `x<n>`, floats and NEON vectors in `v<n>`, SVE vectors in `z<n>`, predicates in
  `p<n>`, structs of 2-4 vectors in consecutive registers), emits the words with `Insn` and reads the result from
  `x0`/`v0..`/`z0..`/`p0` (codegen `IR.md`, "Machine instructions"). Rustc returns a struct of vectors larger than 16
  bytes through `x8`; the generator drops those trailing stores (`strip_sret`) so every struct comes back in `v0..`.
  The barriers keep their own lowering (`isb` no-op, `dmb`/`dsb` fences). An immediate given as a constant splat
  vector (`sqshlu`'s shift, `vqshlu_n_*`) is compiled as a `const { transmute([v; n]) }` splat for each value (a plain
  transmute is not folded for 16-bit lanes) and read from lane 0 (`arch_imm`). Wrappers that LLVM merges into one body
  share an address in the object; every name at it gets the code (they lost their entry before, and the table changed
  from run to run). The table is reproducible: two fresh runs give the same file. Rerun the generator when the
  toolchain changes.
- **SVE values** (`concorde-layout`, `scalable_type`): `#[rustc_scalable_vector]` types have no size in rustc; here a
  vector is 256 bytes (2048 bits, the largest vector length) and a predicate 32, a tuple of vectors its parts at
  multiples of 256, so a register stored and reloaded with `ZSt`/`ZLd` round-trips on any implementation. This machine
  (M5 Pro) has SVE only in streaming mode, so an SVE intrinsic traps with SIGILL there, as rustc's build does. The
  generic intrinsics on them (`sve.rs`): `sve_tuple_create2..4`/`get`/`set` copy 256-byte parts; `simd_cast` between
  vectors of one lane count extends inside the lanes' containers (`sxtb`/`uxtb`.. under `ptrue`; narrowing keeps the
  low bits a truncating store reads, a copy); `simd_select` is `sel` on z or p registers. The lane count per 128 bits
  comes from `#[rustc_scalable_vector(N)]` (`Repr::scalable_lanes`).
- **Generic SIMD intrinsics lane by lane** (`simd.rs`, `simd_lanes.rs`): besides arithmetic, compares, shuffles and
  reductions, the byte swaps and bit counts and saturating arithmetic go through the scalar lowering of each lane, the
  float roundings, `sqrt`, `fma`, `fmax`/`fmin` through the same libm calls as the scalar intrinsics (f16 lanes widened
  exactly, `half.rs`), `fabs` clears the sign bit, casts with float lanes are Rust's `as` per lane, `simd_bitmask`
  packs the lanes' top bits. Float `reduce_max`/`min` use `fmax`/`fmin` (they compared float bits as integers).
  `maximum_number_nsz`/`minimum_number_nsz`, the libm lane functions (`fsin` .. `flog10`, `rem`), `select_bitmask`,
  `gather`/`scatter`, `masked_load`/`masked_store` and the pointer-lane casts are lane loops too (`simd_memory`).
- **`offset_of!`** (`offset_of.rs`; "complete3"): `builtin # offset_of(Type, f.g)` keeps its arguments as an unparsed
  delimiter group (the checker types the node `usize`), so the lowering reads the tokens (`::` comes as two `:`
  tokens, a macro fragment's invisible delimiters as empty ones): the container is a non-generic struct or union
  found by its name (with a first segment that starts its def path, `libc::sockaddr_un`; else the body's crate, then
  module, decides among several), the fields named or tuple indices, nested; the offsets are the layout's. A generic
  container is still an error. std's `SUN_PATH_OFFSET` (every Unix socket address) was a stub. M4 `f25_offset_of`.
- **Calls through a reference with its own `Fn*` impl** (`call.rs`, `call_callable`; "complete3"): when the checker
  names the call on the reference itself (`impl FnMut<(usize,)> for &mut Drain<'_, '_, T, F>`, `generator(i)` in
  `try_from_fn_erased`), the callee is not peeled to its pointee (which has no impl: `[T; N]::map` failed to
  resolve `<Drain<..> as FnMut>::call_mut`); it goes the way of an ADT with its own impls.
- **Opaque types in field types** (`ty.rs`, `reveal_field_opaques`, called once in `lower_all`; "complete3"): a type
  alias `impl Trait` (TYPES.md rule 75) can put an opaque type into a field (`LazyLock<Capture, LazyResolve>` in
  `Backtrace`); the layout reads field types from the ADT table without the typed bodies, so before the shards share
  the table, every field type with an opaque gets its hidden type (`reveal`, the defining fn's return type).
- **Patterns naming an absent variant** (`pat.rs`, `test_variant`; "complete3"): an enum laid out with one variant
  (the others uninhabited: `Result<(), Infallible>`, `ControlFlow<NeverShortCircuitResidual, ()>`) matches a pattern
  of another variant never. It used to match always, so `match r { Err(e) => match e {}, Ok(()) => .. }` took the first
  arm and trapped: every `std::array::from_fn` (through `try_from_fn`'s `ControlFlow`) trapped.
- **Discriminants** (`expr_cast.rs`, `discr_value`): the ADT table keeps each discriminant truncated to its type;
  a signed one is sign-extended (`Ordering::Less` of `repr(i8)` was 255, so derived comparisons of `Ordering` failed
  and flt2dec's dragon ran off its buffer). A discriminant may name a const item of the enum's module
  (`header_adt.rs`). **Pattern-typed fields** (`adt.rs`, `field_tys`) read as their base type; the niche types of
  `core::num::niche_types` come from their own pattern-typed fields (only `NonNull`'s `!null` stays in `known.rs`).
  A 128-bit tag or niche (`repr(u128)`, `Option<NonZero<u128>>`) is read, compared and written at its full width, and
  `discr_value` gives a 128-bit discriminant type's value as `I128`.
- **`f16`** (`half.rs`): values are their 16 bits (`prim_ir` maps `f16` to `I16`, not `F64`, which silently computed
  garbage). Arithmetic and comparisons widen to `f32` and round back (correctly rounded for `+ - * / %`), casts use
  `fcvt` through machine instructions (one rounding from `f64`), literals are rounded from the flat body's `f64`
  converted exactly from their decimal text (`quad.rs`, `float_bits`).
- **`f128`** (`quad.rs`): values are their 128 bits (`I128`, they were `F64` and computed garbage). Arithmetic,
  comparisons (`__lttf2 < 0` and so on, false for NaN) and conversions are calls of compiler_builtins' soft-float
  functions, which the program compiles anyway (rustc's LLVM calls the same names); `%` is libm's `fmodf128`, and
  `sqrt`, `floor`, `ceil`, `trunc`, `round`, `round_ties_even` and `mul_add` are libm's `*f128`. **A deliberate
  difference from rustc:** rustc 1.99.1 lowers these to libSystem's long-double functions (`fmodl`, `sqrtl`,
  `floorl`, `ceill`, `truncl`, `roundl`, `rintl`, `fmal`), which on this target take `f64`: it passes the `f128`
  values in `q` registers, the callee reads their low halves, and the result is whatever the callee leaves in `q0`
  (`sqrt(2.25)` is 0, `3.25 % -0.1` is 3.25 when `fmodl` returns its operand untouched). That output depends on
  register contents and `f128` is unstable, so there is no behavior to match: we keep the correct results;
  negation flips bit 127; literals are converted exactly from their decimal text (a small bignum, round to nearest
  even, subnormals and overflow included). The libm functions std's `f128` methods call through `cmath`
  (`tanf128`, ...) are not in libSystem: those 29 functions are stubbed by the driver, and a rustc build that used
  them would not link either.
- **`#[rustc_legacy_const_generics(i)]`** (`call.rs`, `llvm.rs` `legacy_const_args`): a call in the legacy form
  (`vshrn_n_u16(x, 4)`, memchr's NEON code) has its argument `i` evaluated as a const and put in the callee's const
  generic argument the checker left without a value; the call passes the other arguments.
- **`i128`/`u128` intrinsics** (`wide_ops.rs`): with-overflow pairs and saturation from the wrapped result and an
  overflow flag (as `wide.rs` checks them), shifts and rotations on halves, divisions through `__udivti3` & co, bit
  counts and byte swaps from the halves; `i128 as f64` and back through compiler-rt's `__floattidf`/`__fixdfti` with
  Rust's saturation (they read only the low 64 bits before).
- **Atomics:** done in concorde-codegen (2026-12-09). LSE load/store/xchg/cas/fetch-ops for I8..I64, PTR and I128
  via `casp`, plus fences, with the memory ordering in `sub`. See `IR.md`.
- **Thread-locals** (`thread_local!`, used by std for output capture, thread info and panic counts) need Mach-O
  `__thread_vars`/`__thread_data`/`__thread_bss` plus `_tlv_bootstrap` from libSystem, and access via the TLV
  descriptor's thunk. Done in concorde-codegen: `add_tlv` and the `TlsAddr` op; lowering gives every `#[thread_local]`
  static a TLV with its evaluated initializer (`Cx::thread_locals`, 2026-12-12).
- **Statics holding pointers** (vtables, `&'static str` in statics, function pointers in tables) need rebase
  fixups in `__DATA` as chained `DYLD_CHAINED_PTR_64` entries. Done in concorde-codegen: `ModuleBuf::add_reloc`.
- **Variadic C calls and >8-word internal arguments** are done (`call_ext_variadic`, `ArgStk`/`ParamStk`).
- **Codegen on the CPU:** concorde-codegen has a byte-identical CPU twin (`CpuBackend`), and warm it is as fast or
  faster than the GPU path at every size measured (hello 0.1 vs 1.2 ms, 867k ops 2.6 vs 3.3 ms). Use whichever
  wins per input size.
- **Compiler-generated shims:**
  - C `main(argc, argv)` -> `std::rt::lang_start(user_main, argc, argv, sigpipe)`
  - the allocator shims `__rust_alloc`/`__rust_dealloc`/`__rust_realloc`/`__rust_alloc_zeroed` -> std's
    `__rdl_*` (or a `#[global_allocator]`'s methods), plus `__rust_alloc_error_handler`. Done as call redirects
    (`call.rs` `allocator_shim`): the `__rdl_*` fns or the `#[global_allocator]` static's methods, std's `rust_oom`
    (alloc's `__rdl_alloc_error_handler` without std), and nothing for `__rust_no_alloc_shim_is_unstable_v2`
  - drop glue, vtables, `FnOnce` shims for closures and fn pointers, `Clone` shims for closures and tuples

## GPU lowering (design; its first part is built: "Flat lowering" below)

Lowering is the last per-body stage that still runs only on the CPU. Std hello world, 2026-12-10: 51,252 functions
(1,261,798 ops, 371,826 blocks) from 53,306 instances lowered in 8 phase-B shards; lower stage ~47 ms wall, the shards
~154 ms of thread time summed (8 threads, loaded machine).

### Where the time goes

Measured with a temporary profiler (exclusive time per activity, summed over the shards; each probe costs ~43 ns,
subtracted below, so the small items are rough):

| activity | calls | ms | what it is |
| -------- | ----- | -- | ---------- |
| calls (`E_CALL`, `E_METHOD`) | 69,579 | ~46 | arguments by ABI class, `func_id` (instance table), result |
| per function: signature `mono` + `incoming` | 49,068 | ~14 | parameter ABI, sret |
| per function: rest (parameter patterns, other instance kinds) | 53,310 | ~21 | |
| `E_BLOCK` | 70,779 | ~19 | scopes, temporaries, scope-exit drops |
| `resolve_instance` (solver) | 55,196 | ~11.5 | impl selection for calls |
| per function: return + `finish` | 43,845 | ~6.5 | drop-flag init block, builder |
| per function: `body_of` + `Fx::new` | 52,382 | ~5.5 | per-function maps and vectors |
| `E_MATCH` | 4,640 | ~7 | decision chains over patterns |
| `E_BINARY` | 15,369 | ~5.7 | overflow checks and panic branches |
| substitute + normalize (uncached) | 203,144 | ~5.6 | `Cx::mono` |
| `E_LIT`, `E_IF`, `STMT_LET`, `E_PATH`, `PAT_IDENT`, ..., the drain's stencil check | ~180k | ~25 | |
| layouts (`Cx::tl`), node types (`Fx::nty`), `needs_drop` | 1,625,045 | small | cache hits, ~1 per typed node |

So: no single node kind dominates. Half the time is calls and per-function overhead; type work is spread over
1.6M cache lookups; the solver's share (instance resolution, normalization) is ~11%.

### Flat lowering: count, scan, emit per typed node

The IR was designed for this (`IR.md`: every op is a pure function of its 16-byte record; block, function and import
ids are global numbers a scan can hand out). Per instance (body, substitution), in three passes over its typed nodes:

1. **Resolve (per node, per instance).** Every node gets the facts emission needs, as flat columns: its concrete
   type's *layout record* (size, align, scalar class `sc`, field offsets, variant and niche data: an index into a
   per-run layout table, built ahead for every concrete type the instance mentions), and for calls the callee's
   *function id* and the *ABI class* of each argument and of the result. Adjustments (autoderef, autoref, unsize,
   reborrow, never-to-any) become an explicit chain of pseudo-nodes in this pass, so that emission never consults
   the checker's side tables. This is the solver-heavy part and stays on the CPU first (below).
2. **Count.** One thread per node: how many ops, slots and blocks the node itself contributes, as a function of
   (kind, flags, layout class, ABI class, number of children). Each node contributes in fixed places relative to its
   children, so the tree is linearized as an Euler tour (an enter and an exit event per node, plus a "between
   children" event for `if`/`match`/`loop`/`&&`/`||`), each event with its own counts. Positions come from the
   arena's pre-order and subtree sizes, without a CPU walk.
3. **Scan, emit.** An exclusive scan over the events gives every event its first op, slot and block, per function;
   a scan over functions gives the global bases. Then one thread per event writes its ops from a template per
   (kind, variant): operand slots are the children's result slots (known from the scan), branch targets are block ids
   the scan assigned (an `if` knows its else and join blocks as `blocks[event] + k`).

**Layouts per instance ahead.** Layout and type substitution are computed for the set of concrete types (deduplicated
across instances), not per node: substitute each node type once per instance (a gather through the instance's
argument list), intern the results in a hash table (`TyId` hash-consing, `MIDDLE.md`), compute layouts for the new
types in dependency order (fields before their containers: levels of a DAG, each level parallel), and look them up
per node. Today this is 1.4M cache lookups and 203k substitutions on the CPU.

**Drop elaboration as its own pass**, before counting:
- Classify every local and temporary: no drop glue, dropped unconditionally at its scope's end, or needs a drop flag
  (moved on some paths: the moves are known per node from the checker's results and binding modes).
- Number the scopes, and give every scope exit (fallthrough, `break`, `continue`, `return`, `?`, and later unwind
  edges) the list of drops it runs: the exited scopes' lists in reverse. A per-scope prefix sum gives each exit's op
  count (a jump out of `k` scopes runs the sum of their drop counts), so drops are ordinary counted events.
- Drop flags become slots the scan allocates; their zeroing stays in the function's init block, as now.

**Worklist on the GPU** (`MIDDLE.md`, "Mono"): each round emits calls as (callee def, argument `TyId`s); a hash table
dedups them into function ids, and the new keys are the next round's instances. Rounds are bounded and report
non-convergence; per-round work is resolve + count + scan + emit of the new instances.

### What stays on the CPU (first)

- `resolve_instance` for trait method calls (impl selection, provided methods, virtual calls, shims) and projection
  normalization: the solver is CPU code; its results enter the resolve pass as columns. A GPU solver is a later
  project (`TYPES.md`).
- Layouts of newly met ADT instances (rustc's algorithm with niche selection) until a kernel-shaped twin of
  `concorde-layout` exists; type interning of new types likewise.
- Const evaluation (array lengths, const items read during lowering), rodata construction (string literals,
  `&'static Location` for `#[track_caller]`, vtables), statics, intrinsics with bespoke lowering, `format_args`.
- Stubs: an instance whose resolve pass finds an unsupported construct becomes `Prologue; Trap` before counting,
  so emission kernels only see supported nodes.

### Order of work

1. A kernel-shaped CPU twin of count/scan/emit for the simplest kinds (scalar literals, paths to locals, `E_PAREN`,
   `STMT_SEMI`/`STMT_EXPR`, scalar `E_BINARY` without overflow checks), fed by the resolve columns, and a test that
   its ops equal the current lowerer's for functions made only of those kinds. The current lowerer allocates slots
   and blocks as it walks; the twin must reproduce that numbering exactly (or the lowerer must adopt the twin's) for
   the equality test to mean anything, so this waits until the expression rules stop changing for M2/M3.
2. Grow the kinds, then move the twin to a kernel (rule 0: fuel per loop from the twin's measured maxima, tiny
   inputs at `CONCORDE_GPU_MAX_MS=100`, GPU == twin test).
3. Move the resolve pass's cheap parts (substitution gathers, layout lookups) to the GPU; keep the solver calls as a
   CPU batch between rounds.

### Flat lowering (built 2026-12-12, `CONCORDE_FLAT`, off by default)

Steps 1 and 2 of the order of work, in this form (`concorde-lower/src/flat/`):

- **The walk** (`build/`, CPU, in the shard, where `Drain::run` would call `Fx::lower_key`): an `ITEM` instance's
  typed body walked exactly as the lowerer walks it, making every query of the world the lowerer makes, in the same
  order (types, layouts, drop needs, instances, function ids, promoted data, `Location`s), and writing a flat program
  (`prog.rs`) instead of ops: the lowerer's helper calls (`obj`, `ld`, `st`, `load_v`, `store_v`, `emit_call`,
  `emit_return`, ...) and `FuncBuilder` calls as instructions over a value table, layouts reduced to size, alignment and
  scalar class. Where the lowerer would take a path the walk does not cover, the walk stops before anything the lowerer
  would not do, so what it did is a prefix of what the lowerer then does; the one effect that is not idempotent (data
  the walk added: promoted constants, `Location`s) is undone. A pass over the node kinds and the callees stops most such
  walks before the first query. The walk tracks what kind of value each instruction makes (zero-sized, scalar, place,
  metadata), so it stops where the lowerer fails on a value and the function stays the lowerer's stub. Covered: literals,
  locals, fn items and consts, direct, method and virtual calls, constructors and unit variants, the `Clone` shim, the
  common intrinsics (`intr.rs`), `#[track_caller]` (both sides), unary and binary operators with their checks and panic
  blocks, `&&`/`||`, numeric and pointer casts, fields, `&` with promotion, `if`, `loop`/`while` with `break` and
  `continue`, `return`, assignments to plain places, tuples, arrays, string literals, blocks, `let` of a plain binding,
  without drops.
- **Emission** (`twin/`, `shaders/flat*.metal`): one thread per function runs its program twice, a count pass (ops,
  blocks, code-size bound, far-area base) and, after a scan of the counts, an emit pass; it allocates slots and blocks
  as `FuncBuilder` does and makes the helpers' choices on the actual descriptors, so the ops are the lowerer's. The
  Metal kernels are the twin line by line. Fuel: one step per loop iteration (instructions, parameters, arguments), at
  most two per program word; the walk keeps a program under 8,192 words, so a thread's cap is 16,384 steps (std hello's
  largest: 209; 206 instructions, 810 words), and a batch is cut so its worst case (`safety::worst_ms`, 1.4 us a step)
  stays under 25 ms. Measured: 1,024 threads of 8,192 instructions in 14.5-20 ms wall, an empty pool stops them in
  8.5-12.6 ms. One kernel (`fl_run`) does both passes; the library compiles cold in 0.40 s.
- **Emission** (`emit.rs`): each shard seals what it walked once its work is done (until 2026-12-12: at the end of
  each round, emitted while the next ran); a thread of its own emits it into one output for the build whose op indices
  and block ids continue from batch to batch; the merge copies a flat function from there (`FnRec::flat`) to the place
  the lowerer's copy would have. For the GPU, shards are gathered into batches of at least 4,096 functions (a command
  buffer's round trips cost 1-3 ms under contention) and what is left at the end goes through the twin. `twin` gives
  the same executable as the lowerer alone.
- **Modes**: `check` lowers everything with the lowerer and compares the twin's ops for each function the walk covers
  (`CONCORDE_FLAT_CHECK_LOG`); `twin`; `gpu`; `gpucheck` (both, compared batch by batch). `CONCORDE_FLAT_TIME=1` prints
  the walk's and the lowerer's time, the maxima, the batches and where walks stopped.

Std hello (2026-12-12): 38,986 of 60,892 functions (64%) and 832,173 of 2,167,316 ops (38%) through the flat path; in
`gpu` mode 33,482 functions and 715,496 ops are emitted on the GPU (2 batches, 1.5 ms of GPU time), the last 5,504
functions by the twin. Check mode: 38,986 of 38,986 equal; the executable is byte-identical in `twin`, `gpu` and
`gpucheck` modes (`gpucheck` with `CONCORDE_FLAT_GPU_ALL=1`: GPU == twin on all 832,173 ops); M1-M4 pass with `gpu`;
`tests/flat_gpu.rs` compares the GPU and the twin on hand-made programs using every instruction.

**It does not win yet.** Interleaved runs, medians of 7, lower stage and total for off / `twin` / `gpu`: 40.1 / 42.6 /
42.5 ms and 255.3 / 257.6 / 264.5 ms at the final coverage (load 8-10); 39.6 / 39.1 / 39.7 ms and 253.6 / 251.1 /
258.0 ms at 61% (load 7-12). Why: on the functions the walk covers, the lowerer spends ~122 ms (summed over the shards,
median of 3 interleaved) and the walk ~101 ms, plus ~18 ms in walks that stop, so the shards come out even and the
emitter's thread and its last batch (the rounds wait ~1.5 ms for it) are on top. The walk must make every world query
the lowerer makes, and those (layouts met for the first time in a shard, substitution and normalization, instance
resolution, `Location`s, cache misses on the bodies and maps) are most of lowering's time; emission, the part the GPU
took, is 10-15% (the twin emits round 0's 27,894 functions in 6 ms on one thread, the GPU in under 1.5 ms). What would
make it win:

1. The per-node type work on the GPU: the node types of non-generic bodies are already concrete, so a layout table
   built once per build (type id to size, alignment, scalar class; today every shard computes the layouts it meets) can
   be read by the kernel, with substitution as a gather for generic instances. Then the walk reduces to the calls.
2. Each `(callee, generic args)` resolved once per build, between rounds, not once per call per shard (`MIDDLE.md`'s
   mono worklist): today `resolve_instance` runs ~95k times.
3. Then the per-node decisions on the GPU (count/scan/emit per node, as designed above), the CPU writing per-node facts
   only.
   Measured since (2026-12-12, std hello, summed over the 16 shards, probes on): the repeats within a shard are already
   cheap. Memoizing `mono` across a shard's functions cut its calls 295k -> 122k and trait-method `resolve_instance`
   26k -> 14.4k, and neither time moved (mono 58-60 -> 54-56 ms, resolve 18-19 -> 20-21; mean shard time 20.9 ms
   either way, medians of 7): the cost is each shard's first computation of a type or call. Across shards that first
   work is duplicated only modestly, counting inputs made of the shared interner prefix: layouts 17,416 computed for
   6,752 distinct types (2.6x, about 11 ms to save), `mono` 33,740 / 22,160 without generic arguments and 59,026 /
   47,882 with them (1.2-1.5x, about 12 ms), trait resolutions 10,474 / 6,370 (1.6x, about 6 ms). So items 1 and 2
   are worth at most about 30 ms summed, about 2 ms of wall, to the CPU lowerer; their value is as the tables a GPU
   pass reads (item 3), not as a CPU speedup.
4. No copies: the shards write their programs into shared Metal buffers and the merge reads the GPU's output in place
   (today ~4 of the emitter's 5-10 ms on round 0 are copies).
5. Coverage: drops (flags, scope exits, temporaries), `match` and patterns, loops, closures, aggregates, strings and
   `format_args!`, indexing, 128-bit values, unsizing, the other intrinsics, and the other instance kinds.

## Milestones

1. **M1 (`no_std` + `no_main`):** an `extern "C" fn main` calling libc `write`, arithmetic, loops, structs,
   enums, matches, generics, traits, closures, slices, all in the user crate with a tiny core subset (no
   panics). Proves lowering, layout, calling conventions and mono end to end.
2. **M2 (core with panics as abort):** `core::panicking`, bounds and overflow checks, `Option`/`Result`
   combinators, iterators over slices, `core::fmt` into a fixed buffer written with `write`.
3. **M3 (std hello world):** `println!`, `lang_start`, stdout, `fmt`, allocator shims, atomics, thread-locals,
   statics with pointers, phase-1 panics. Compare stdout and exit status with rustc's build.
4. **M4 (`tests/ui` run-pass sweep):** through concorde-testkit, by category. Then phase-2 unwinding (built: `tests/m6`), and grow
   until everything passes. Status and baseline: "M4 status" above.

Each milestone is measured against rustc by running the program (concorde-testkit's differential runner), and
timed end to end.

### Destructuring assignment from a place (agent "corpus", 2026-12-13)

`_ = place;`, `(_, ..) = place;` and other assignees that assign no place (`expr_ops.rs`, `assigns_nothing`) evaluate
the place (an index still checks its bounds) and move nothing: rustc's desugaring is `let _ = place;`. The place was
copied into a temporary and its parts dropped, so a value with `Drop` was dropped while still in use (syn's
`parenthesized!` writes `_ = $content;`). An assignee that assigns some parts from a place (`(a, _) = t`) still
moves the whole place into a temporary and drops the rest at the statement, where rustc leaves the rest in `t`.


### Const arguments and per-crate overflow checks (agent "constgen", 2026-12-13)

Regression programs `tests/m4/f75`-`f78`, `tests/m10/c13`; checker rules 620-626 in `TYPES.md`.

- **A reference in a const argument points at a copy** (`ceval.rs` `valtree_copy`, `place_expr.rs`
  `const_param_value`): rustc turns a const argument into a valtree and back, so what it borrows from a static is a
  fresh allocation (interned by content, as a const's memory): `foo::<BAR>()` with `const BAR: &usize = &FOO` gives
  `X != &FOO` at `-C opt-level=0`. With optimizations LLVM merges that copy with the static again, so a build with
  `opt-level` above 0 (`LibKrate::optimize`, from the driver's `Cfg::optimize`) keeps the value as evaluated
  (tests/ui `statics/const_generics.rs`, both revisions).
- **Overflow checks of the instantiating crate** (`inst.rs` `Key::inh`; `cx.rs` `inherit_ctx`, `takes_inh_ctx`,
  `func_id`, `overflow_checks`): std's `#[rustc_inherit_overflow_checks]` code (`RangeFromIter::next`,
  `Step::forward`, the integers' `Add::add`, the closures of `Sum`) checks as the crate whose codegen holds the
  instance does. A non-generic fn of the user crate or a library lowers for its own crate; any other instance for the
  crate that requested it. When that crate's `-C overflow-checks` is not the user crate's (a library built with the
  other setting), the generic and inheriting std instances it requests are keys of their own (`inh`, in the
  canonical form's first word and a `.inh` suffix of the symbol), lowered with that setting; their own requests carry
  it on. A build whose crates agree has no such key, so nothing changes there. A binary operator on a generic operand
  (`a + b` with `T: Add`, `T = u8` in the instance) is rustc's call of `<u8 as Add>::add`, so its arithmetic takes
  the instantiating crate's checks, not the defining crate's (`expr_ops.rs` `binary`). The flat walk stops at such
  instances and operators. tests/ui `iterators/rangefrom-overflow-2crates.rs`.
