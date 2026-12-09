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

A CPU worklist for now, a GPU-driven loop later (`MIDDLE.md`):

1. Roots: the user's `main`, wrapped by the compiler-generated C `main` that calls `std::rt::lang_start`, plus the
   lang items codegen needs, the allocator shims (below), and anything referenced by statics.
2. Lowering an instance emits calls as (callee def, concrete generic args). Each goes through the solver's
   `resolve_instance` (impl method, provided default, virtual call or shim), then into a dedup table keyed by
   (def, interned args), which assigns a function id.
3. Each new instance is lowered. Vtables are emitted per (concrete type, trait) the first time an unsize to
   `dyn Trait` is lowered, with slots in rustc's order (`resolve_instance` already numbers them), plus drop, size
   and align.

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
  `Arg`/`ArgS`/`ArgF`/`ParamF`/`RetValF`. Homogeneous float aggregates and small structs are classified per AAPCS64
  when they occur.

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
    tail-expression rules of edition 2024.
- **Drop glue** is generated per concrete type: call `Drop::drop` if implemented, then drop the fields in
  declaration order. Enums drop the active variant's fields; `Box`, `Vec` and friends get theirs through their std
  `Drop` impls.

## Panics

1. **Phase 1, abort semantics:** a panic runs std's normal panic machinery (`rust_begin_unwind` -> hook -> prints
   "thread 'main' panicked at ..."), then the unwind step aborts and the process exits with 101 the way std does
   under `panic=abort`. That matches rustc's behavior except when `Drop` impls print during unwinding or
   `catch_unwind` is used.
2. **Phase 2, real unwinding:** std's `panic_unwind` calls libunwind's `_Unwind_RaiseException` (in libSystem).
   That needs:
   - `__unwind_info`, the same frame encoding for every function, built by a scan in codegen
   - an LSDA per function with cleanups: call-site ranges to landing-pad blocks that run the scope's drops and
     resume
   - std's `rust_eh_personality`, which we compile anyway

## Intrinsics, shims and runtime pieces

- **Intrinsics** (`core::intrinsics`, `#[rustc_intrinsic]`): lowered inline where trivial (`size_of`,
  `align_of`, `transmute`, `copy_nonoverlapping`/`copy`/`write_bytes` via `memcpy`/`memmove`/`memset`, `offset`,
  `ctpop`/`ctlz`/`cttz`/`bswap`/`bitreverse`, wrapping/checked/saturating arithmetic, `discriminant_value`,
  `needs_drop`, `type_id`, `type_name`, `abort`, `unreachable`, `assume`, `likely`, `black_box`, and
  `const_eval_select` picking the runtime arm). The rest map to libSystem libcalls (`__udivti3`, float math
  `sqrt`/`powi`/...).
- **Atomics** need IR ops: `ldar`/`stlr` and LSE `cas`/`swp`/`ldadd`/`ldclr`/`ldset`/`ldeor`, plus fences. std uses
  them everywhere, even single-threaded. These are new stencils in concorde-codegen.
- **Thread-locals** (`thread_local!`, used by std for output capture, thread info and panic counts) need Mach-O
  `__thread_vars`/`__thread_data`/`__thread_bss` plus `_tlv_bootstrap` from libSystem, and access via the TLV
  descriptor's thunk. This is a codegen addition.
- **Statics holding pointers** (vtables, `&'static str` in statics, function pointers in tables) need rebase
  fixups in `__DATA` as chained `DYLD_CHAINED_PTR_64` entries. This is a codegen addition, see `IR.md`.
- **Compiler-generated shims:**
  - C `main(argc, argv)` -> `std::rt::lang_start(user_main, argc, argv, sigpipe)`
  - the allocator shims `__rust_alloc`/`__rust_dealloc`/`__rust_realloc`/`__rust_alloc_zeroed` -> std's
    `__rdl_*` (or a `#[global_allocator]`'s methods), plus `__rust_alloc_error_handler`
  - drop glue, vtables, `FnOnce` shims for closures and fn pointers, `Clone` shims for closures and tuples

## Milestones

1. **M1 (`no_std` + `no_main`):** an `extern "C" fn main` calling libc `write`, arithmetic, loops, structs,
   enums, matches, generics, traits, closures, slices, all in the user crate with a tiny core subset (no
   panics). Proves lowering, layout, calling conventions and mono end to end.
2. **M2 (core with panics as abort):** `core::panicking`, bounds and overflow checks, `Option`/`Result`
   combinators, iterators over slices, `core::fmt` into a fixed buffer written with `write`.
3. **M3 (std hello world):** `println!`, `lang_start`, stdout, `fmt`, allocator shims, atomics, thread-locals,
   statics with pointers, phase-1 panics. Compare stdout and exit status with rustc's build.
4. **M4 (`tests/ui` run-pass sweep):** through concorde-testkit, by category. Then phase-2 unwinding, and grow
   until everything passes.

Each milestone is measured against rustc by running the program (concorde-testkit's differential runner), and
timed end to end.
