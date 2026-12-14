# Whole-World Zero-Cost Output Optimizations (`OUTPUT-OPTS.md`)

Concorde compiles the **entire closed crate graph** (`core`, `alloc`, `std`, all Cargo dependencies, and the root crate) simultaneously in unified Apple Silicon CPU+GPU memory (`World`, `Facts`, `Session`, `ModuleBuf`) and emits the final signed Mach-O directly on the Metal GPU without `.rlib` bitcode boundaries, `256`-way `codegen-units` splits, `.o` object files, or an external linker (`ld64`/`lld`).

This architecture makes an entire class of **whole-program output performance and binary-size optimizations** effectively **free (`< 1 ms` or negative compile time)** — optimizations that `rustc` either **cannot perform at all in debug/fast builds** or must pay **20–90 seconds of `-C lto=fat` + `--icf=all` + `llvm-bolt`** to approximate.

---

## 1. Zero-Cost Cross-Crate Auto-Inlining Without `#[inline]` ("Free Fat-LTO")
- **Why `rustc` cannot in fast/debug builds:** Separate crate compilation hides non-generic function bodies behind `.rmeta` unless `#[inline]` forces cross-crate MIR serialization or `-C lto=fat` re-runs LLVM across all crates.
- **Concorde advantage:** `Session::typed` already holds the typed AST (`TypedBody`) of **every function in every crate** in RAM.
- **Design (`crates/concorde-lower/src/inline.rs`):**
  - Alongside explicit `#[inline]` tiers (`24 / 64 / 96` nodes), auto-inline any small (`<= 12` expression nodes), non-`#[inline(never)]`, non-`#[cold]`, non-`#[track_caller]`, zero-drop leaf accessor/constructor/forwarding wrapper across **any crate boundary**.
  - **Compile-time cost:** **Negative** — eliminates separate function prologue/epilogue emission, `merge` records, and `LC_SYMTAB` symbol mangling, and lets dead-stripping drop unreferenced non-generic wrappers from the final Mach-O.

## 2. Parallel IR Identical Code Folding (ICF) Before GPU Codegen
- **Why `rustc` pays heavily:** Generic monomorphizations over layout-identical types (`Vec<*const A>::len` vs `Vec<*const B>::len`, newtype wrappers, `Arc<T>` pointer helpers, identical drop glues and shims across 256 CGUs) emit duplicate machine code into separate object files unless the linker runs whole-binary `--icf=all`.
- **Concorde advantage:** Every function in `ModuleBuf` is a flat contiguous `16`-byte `Op` slice (`func_first_op` / `Funcs::starts`).
- **Design (`crates/concorde-codegen/src/strip.rs` / `cpu` + GPU `op_off` table):**
  - Hash each kept function's normalized `[Op]` slice (normalizing local `Block` ids relative to the function's `first_block`) in parallel across `shared_pool()` in `< 0.5 ms` (skipping functions whose addresses are compared for function-pointer identity if needed, or folding unnamed/identical shims and drop glues unconditionally, and `safe` ICF for functions whose address is never taken via `OP_FUNCADDR`/vtable!).
  - Point duplicate `FuncId`s' `func_off` / `func_first_op` entries to the single canonical function body and mark duplicates dead in `op_live`.
  - **Impact:** Major `__TEXT,__text` and `__unwind_info` reduction (especially on 380-crate Bevy ECS monomorphizations), higher Apple Silicon L1i hit rate, and fewer bytes for GPU emit + SHA-256 code-signing.

## 3. Whole-Program Virtual Function Elimination (VFE — Unused Vtable-Slot Pruning)
- **Why `rustc` cannot without nightly `-Z virtual-function-elimination` + Fat-LTO:** When any vtable for `dyn Trait` is live, `ld64 -dead_strip` sees relocations from the vtable to **every method of `Trait`** and keeps all of them in `__TEXT,__text` — even if the entire binary only ever calls 1 of 15 methods on `dyn Trait` (e.g. `Debug::fmt` or `Drop::drop`, never touching `Reflect` / `Any` / `Error` methods).
- **Concorde advantage:** Lowering resolves every dynamic dispatch site (`Instance::Virtual { idx }` for `(trait_def, slot_idx)`) across the entire closed program.
- **Design (`crates/concorde-lower/` + `crates/concorde-codegen/src/strip.rs`):**
  - Record a global bitset of `(trait_def, vtable_slot_idx)` pairs actually invoked anywhere in reachable code (note slot `0` drop-in-place is marked whenever `dyn Trait` is dropped).
  - For vtable entries whose `(trait_def, slot_idx)` is **never invoked anywhere in the closed program**, point the vtable slot at a shared 1-word trap stub (or null/stub) instead of emitting a `RelocTarget::Func(method_fid)` root.
  - **Impact:** Prunes thousands of unreachable `std::fmt` / `std::error` / `bevy_reflect` trait implementations out of `__TEXT,__text` and `LC_SYMTAB` that even `rustc` debug builds cannot strip.

## 4. Closed-World `dyn Trait` Devirtualization (CHA — Class Hierarchy Analysis)
- **Why `rustc` cannot:** Open-world separate compilation forces every `dyn Trait` call through an indirect vtable load + `blr x16` unless full Fat-LTO + whole-program vtables run.
- **Concorde advantage:** `World::impls` and `Cx::vtables` enumerate every concrete implementation and constructed vtable in the final binary.
- **Design (`crates/concorde-lower/src/call.rs`):**
  - **Monomorphic `dyn Trait` (`1` concrete vtable/impl in the binary):** Devirtualize directly to a `bl concrete_fn` (or inline it!).
  - **Bimorphic `dyn Trait` (`2` concrete impls):** Emit a 2-instruction inline cache guard (`cmp fn_ptr, target_a; b.eq direct_a`) so Apple Silicon's branch predictor speculates across the indirect call.

## 5. "Zero-Cost BOLT" Call-Graph Hot/Cold L1i Code Layout
- **Why `rustc` needs external PGO + `llvm-bolt`:** Standard linkers pack `.text` in CGU/archive order, interleaving hot loop callees with cold panic formatters and landing-pad drop ladders across 16 KiB Apple Silicon instruction pages.
- **Concorde advantage:** `strip.rs::walk` *already* traverses the BFS reachability graph starting from `_main` in `< 0.5 ms` before `op_off` virtual addresses are assigned.
- **Design (`crates/concorde-codegen/src/strip.rs` + placement):**
  - Partition live functions into two contiguous regions of `__TEXT,__text`:
    1. **Hot region (BFS call-affinity order from `_main`):** Caller and its first-called hot callees share the same 16 KiB L1i / iTLB pages.
    2. **Cold tail (`#[cold]`, `core::panicking::*`, `std::backtrace::*`, and unwind-only functions):** Packed at the end of `__TEXT,__text` so zero cold bytes ever enter L1i cache during normal execution.

## 6. Whole-Program Bottom-Up `nounwind` Propagation -> Landing-Pad & LSDA Elimination
- **Why `rustc -O0` bloats and slows down:** Across CGU and crate boundaries, `rustc` conservatively assumes nearly every Rust call can unwind, emitting cleanup landing pads, stack drop-flag stores, and `__gcc_except_tab` LSDA call-site records around calls in any function owning drop types (`Vec`, `String`, `Box`).
- **Concorde advantage:** The complete closed call graph is in memory.
- **Design (`crates/concorde-lower/` / `crates/concorde-codegen/src/unwind.rs`):**
  - Propagate `cannot_unwind` bottom-up over the call graph (`< 0.5 ms`): any function with no `panic`/`throw` that only calls `cannot_unwind` functions (and makes no indirect calls that could unwind) is provably `cannot_unwind`.
  - Strip `Op::b` landing-pad tags on calls to provably non-unwinding callees; functions whose calls all become pad-free drop out of `__gcc_except_tab` (`ENC_LSDA`) completely and merge into shared 8-byte compact-unwind ranges!

## 7. O(1) GPU Stencil Fusion & Frameless Register-Only Leaf Functions
- **Why `rustc -O0` skips this:** LLVM `-O0` (FastISel) preserves full frame setup and per-block spills to avoid spending optimization pass time.
- **Concorde advantage:** Our 20-core Metal GPU emits the entire binary's machine words in `~1 ms` (`cg_measure` + `cg_emit`), and `peephole.rs` walks each function once in L1 cache.
- **Design (`crates/concorde-lower/src/peephole.rs` + `crates/concorde-codegen/`):**
  1. **Fused Compare + Branch (`OP_ICMP_*` + `OP_JMPZ`/`OP_JMPNZ` -> `OP_JMP_EQ..=OP_JMP_SLE`):** When an `OP_ICMP_*` writes a single-use bool `d` (`reads[d] == 1`) immediately consumed by `OP_JMPNZ` or `OP_JMPZ` (inverting the condition for `OP_JMPZ`), fuse the pair into a single `OP_JMP_*` op (`-3` ARM64 instructions per `if`/`while`/`for` loop iteration — no `cset w0`, no `strb`, no `cbz`!).
  2. **Frameless Register-Only Leaf Functions (`UNWIND_ARM64_MODE_FRAMELESS`):** When a leaf function (`0` `OP_CALL*`/`OP_TLSADDR`) has **zero remaining `[sp, #slot]` memory accesses** after `OP_PARAM` -> `x12..x15` / `FLAG_REG_ONLY_D` / `FLAG_DEAD_D` forwarding, switch its prologue to `0` words (omit `stp x29, x30, [sp, #-16]!; mov x29, sp`) and its `OP_RET`/`OP_RETI` epilogue to a single `ret` (`0xD65F_03C0`, omit `mov sp, x29; ldp x29, x30, [sp], #16`), recording `UNWIND_ARM64_MODE_FRAMELESS` (`0x0200_0000`) in `__unwind_info`. Turns getters and small arithmetic helpers into **literal 2-instruction `-O3` functions (`ldr w0, [x0, #off]; ret`) at cold-start `-O0` compile speed**.
