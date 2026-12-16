# Whole-World Zero-Cost Output Optimizations (`OUTPUT-OPTS.md`)

Concorde compiles the **entire closed crate graph** (`core`, `alloc`, `std`, all Cargo dependencies, and the root crate) simultaneously in unified Apple Silicon CPU+GPU memory (`World`, `Facts`, `Session`, `ModuleBuf`) and emits the final signed Mach-O or ELF64 executable, `cdylib`, or `staticlib` directly on the Metal GPU + CPU without `.rlib` bitcode boundaries, `256`-way `codegen-units` splits, external `.o` link steps, or an external linker (`ld64`/`lld`).

Across both ARM64 (`cg_emit`) and x86_64 (`cg_x86.metal` Rule-0 direct-register byte stencils, cutting x86_64 binary sizes by `-20%` to `-24%`), this architecture makes an entire class of **whole-program output performance and binary-size optimizations** effectively **free (`< 1 ms` or negative compile time)** — optimizations that `rustc` either **cannot perform at all in debug/fast builds** or must pay **20–90 seconds of `-C lto=fat` + `--icf=all` + `llvm-bolt`** to approximate.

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

---

## 8. Concorde Optimization Mode Ladder (`--fast`, Aggressive Default `-O0`, `-O1..3,s,z`, and `-O4+` Intense Tier)

Concorde exposes a unified optimization ladder across both `concorde build` and `concorde [rustc]` (`RUSTFLAGS` / Cargo profiles), backed by `concorde_lower::opt_mode` (`u8`) in `Opts::opt_mode` and centralized into a single `OptPolicy` struct derived from `(opt_mode, is_pm_host)`. In every mode, **compile-speed supremacy governs the default**: Aggressive Default (`-O0`) activates **only** rock-solid whole-world passes that are net compile-speed neutral (`<= 0 ms`) or compile-speed positive.

| Mode | CLI / Cargo Flags | `opt_mode` | `debug_assertions` & `overflow_checks` | Local `LC_SYMTAB` Symbols | Active Passes |
|---|---|---:|---|---|---|
| **Raw Iteration Floor** | `--fast` / `-C opt-level=fast` | `255` (`FAST`) | ON (debug-faithful) | Auto-stripped (`CONCORDE_STRIP_SYMS=1`, override `-C strip=none`) | Pure floor compile speed: full typeck + NLL borrowck + GPU codegen; skips non-PM-host inlining, `optimize_reachable`, ICF, VFE, and `nounwind` LSDA pruning. Pair with `--no-borrowck` for raw unchecked prototyping. |
| **Aggressive Default** | *(default)* / `-O0` / `-C opt-level=0` | `0` (`DEFAULT`) | ON (full `rustc` parity) | Full symbols ON (`m9` backtraces intact; `-C strip=symbols` strips) | Every `<= 0 ms` / net-compile-faster whole-world win: post-reachability parallel `optimize_reachable` (`x12..x15` BB reg-cache, `FLAG_REG_ONLY_D`, fused `ICMP+JMP`, `0`-word frameless leaves), parallel Safe IR ICF (`fold_identical`), `m9`-clean tiny leaf elision (`<= 16`-node `#[inline]` + `<= 10`-node pure cross-crate leaf getters), whole-program bottom-up `nounwind` LSDA pruning, and whole-program VFE. |
| **Quick Opt** | `-O1` / `-C opt-level=1` | `1` (`O1`) | OFF | Full symbols (unless `-C strip=symbols`) | All Default passes + Tier-2 (`<= 64`-node) `#[inline]` + Tier-1 (`<= 16`-node) Free Fat-LTO cross-crate auto-inlining. |
| **Release** | `-O2` / `-C opt-level=2` | `2` (`O2`) | OFF | Full symbols (unless `-C strip=symbols`) | All Default passes + Full Tier-3 (`<= 96`-node) multi-level `#[inline]` + Tier-1 (`<= 24`-node) Free Fat-LTO cross-crate auto-inlining. |
| **Full Release** | `-O` / `-O3` / `-C opt-level=3` | `3` (`O3`) | OFF | Full symbols (unless `-C strip=symbols`) | Full Tier-3 (`<= 96`-node) multi-level `#[inline]` + Tier-1 (`<= 24`-node) Free Fat-LTO + full closed-world specialization/devirtualization. |
| **Size** | `-Os` / `-C opt-level=s` | `253` (`OS`) | OFF | Full symbols (unless `-C strip=symbols`) | Size-capped inlining (`<= 16` nodes only, zero call-site bloat) + VFE + ICF + `nounwind` LSDA pruning + frameless leaves. |
| **Min-Size** | `-Oz` / `-C opt-level=z` | `254` (`OZ`) | OFF | Auto-stripped (`CONCORDE_STRIP_SYMS=1`, override `-C strip=none`) | Same size-capped passes as `-Os` plus automatic local symbol-table stripping (`-24%` to `-41%` Mach-O size). |
| **Intense / Brute-Force** *(post-release)* | `-O4`, `-O5`, ..., `-C opt-level=4..250`, `-C opt-level=max` | `4..=250` (`INTENSE_MIN..=250`) | OFF | Full symbols (unless `-C strip=symbols`) | Parsed & represented cleanly in `opt_mode` / `OptPolicy`; maps to the clean `-O3` release policy today and reserves the post-release search-budget tier below. |

### Independent Orthogonal Flags & Special Defaults
- `--no-borrowck`: explicitly skips NLL borrow checking for raw unchecked prototyping (`--fast` alone keeps borrowck ON for full safety).
- `-C strip=symbols` / `-C strip=true` / `-C strip=none`: explicitly controls local `LC_SYMTAB` symbol stripping (`CONCORDE_STRIP_SYMS`) in any optimization mode. For `cdylib` and `staticlib` artifacts (`libout.rs`), exported `#[no_mangle]`/`#[export_name]` function and static symbols are always preserved regardless of local symbol stripping.
- `-C debug-assertions=y|n` / `-C overflow-checks=y|n`: overrides any mode's default assertion/overflow behavior, matching `rustc`.
- **Unpinned Cargo `build.rs` scripts:** When invoked by Cargo for `--crate-name build_script_build` without an explicit `-O*`/`-C opt-level` flag, the driver automatically selects `opt_mode::FAST`, strips local symbols (unless `-C strip=none`), and caps worker threads to `clamp(cores / 2, 4, 8)` so concurrent build scripts saturate the chip without thrashing.

### `-O4+` Brute-Force / Intense Tier Roadmap
Higher numeric levels (`-O4`, `-O5`, ..., `-C opt-level=max` = `250`) trade compile-time search budget for increasingly aggressive closed-world & Metal-GPU-accelerated search passes that conventional CPU compilers cannot afford:
1. **GPU Exhaustive Stencil Superoptimization:** Dispatch parallel Metal search kernels over hot basic blocks and inner loops to discover shorter, lower-latency ARM64 instruction sequences (exact register scheduling, shift-add/fused-multiply/bitfield synthesis, and branchless `csel` lowering), verified by equivalence checking before emission.
2. **Whole-Program Struct Field Layout Reorganization & Bit-Packing:** Using Concorde's complete closed-world type and field-access graph, reorder non-`#[repr(C)]` struct/enum fields across all crates to eliminate alignment padding, bit-pack narrow tags/booleans/enums, and co-locate hot fields inside single 64-byte Apple Silicon cache lines (with cold fields split into out-of-line cold arrays/tails).
3. **Brute-Force Interprocedural Value-Range & Constant Specialization:** Propagate closed-world call-site constants, non-zero/alignment invariants, and integer value ranges across crate boundaries, cloning and specializing hot callees whenever constant folding eliminates branches, bounds checks, or dynamic dispatch.
4. **Exhaustive Call-Graph Clone & 16 KiB L1i Page-Packing Search:** Extend BFS hot/cold placement with global search (parallel GPU/CPU simulated annealing + selective hot-callee cloning) over the final Mach-O function layout to minimize 16 KiB Apple Silicon L1i and iTLB conflict misses along critical call paths.
