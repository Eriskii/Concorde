# Concorde Future Optimizations Roadmap (Unbuilt Structural Levers)

> **Context (Wave 96 Baseline vs. Stock `rustc 1.99.1 + LLVM 23.1.1 -O3` on Apple M5 Pro):**
> - Interleaved `hashbrown-0.17.0` (`RUSAGE_INFO_V4`): **`1.386×` wall**, **`1.402×` cycles**, **`1.488×` retired instructions**.
> - Full `rustc` Stage-2 self-compile: **`109.38s` (`-O3`) / `107.19s` (`-O4`)** vs. Stock LLVM **`80.43s`** (`-O0` and `-Oz` already beat Stock LLVM by `-20.0%` and `-6.3%`).
> - Remaining gap is **not** a handful of local peepholes — it is structural optimization infrastructure that LLVM has (or that a whole-program GPU compiler can uniquely do) and Concorde has **not** built yet.

---

## 1. Rust Alias Analysis + `MemorySSA` + Global DSE / Load Forwarding
**Estimated impact:** ~15–20% runtime reduction (largest single structural gap).  
**Primary crates:** `concorde-lower`, `concorde-opt/src/{ir.rs,attrs.rs,mem_opt.rs,gvn.rs,loop_opt.rs}`.

### What's missing today
- `concorde-lower` does **not** propagate Rust's core aliasing and immutability guarantees (`&mut T` -> `noalias`, `&T` without `UnsafeCell` -> `readonly`/`immutable`, `Box<T>` -> `noalias` + `nonnull`, `dereferenceable(N)`, `align(A)`) onto IR parameters, loads, and calls.
- Because `concorde-opt` treats almost every heap pointer (`MemBase::Ptr`) as potentially aliasing every other heap pointer and clobbered by almost any call, `mem_opt.rs` / `gvn.rs` / `loop_opt.rs` rely on narrow pattern matchers (`WRITES_G0_G8_ONLY`, `owned_moved_local`, `split_header_and_bulk_copy`) instead of general proofs.
- `mem_opt.rs` performs local and shallow dominator-tree forwarding rather than full `MemorySSA` across arbitrary CFGs, loops, and call graphs.

### What to build
1. **Emit Rust memory metadata from `concorde-lower` into `concorde-opt` IR:**
   - Per-param & per-pointer flags: `noalias`, `readonly`, `writeonly`, `nocapture`, `nonnull`, `dereferenceable(bytes)`, `align`.
   - Preserve `UnsafeCell` / raw-pointer escape conservatively so soundness is airtight.
2. **Interprocedural `FunctionAttrs` / ModRef analysis (`attrs.rs`):**
   - Compute bottom-up per-function memory effects (`ReadNone`, `ReadOnly`, `ArgMemOnly`, `InaccessibleMemOrArgMemOnly`, `NoCapture(arg_i)`).
3. **`MemorySSA` (`MemoryDef` / `MemoryUse` / `MemoryPhi`) in `mem_opt.rs`:**
   - Global store-to-load forwarding and redundant-load elimination across branches, loops, and non-aliasing calls (e.g., stop reloading `tcx` / `self` fields after calls that cannot alias them).
   - Global Dead Store Elimination (DSE) across blocks (kills dead enum tag writes, overwritten `Option`/`Result` temporaries, and redundant struct writes globally).
   - Alias-aware LICM: hoist loop-invariant heap loads and sink loop-invariant stores out of hot loops.

---

## 2. Whole-Crate Custom Internal ABI, IPRA, ArgPromotion & Full Post-Inline SROA
**Estimated impact:** ~10–15% runtime reduction (especially huge on Rust's call-heavy, aggregate-heavy code).  
**Primary crates:** `concorde-opt/src/{inline.rs,sroa.rs,regalloc.rs,emit_a64.rs,x64/emit.rs,x64/regalloc.rs}`.

### What's missing today
- Even though Concorde compiles an entire crate/LTO unit at once, internal (non-exported, non-address-taken) functions still obey the rigid C ABI (`x0..x7`, `sret` stack slots in `x8` for any struct `> 16B`, `&T` / `&mut T` passed via stack pointers).
- Callers assume every callee clobbers **all** caller-saved registers, even when an internal leaf/helper only touches 2–3 registers.
- `sroa.rs` still bails on stack slots with mixed-width loads/stores, partial slices, `MemCpy`, or cold-only (`lpad` / `fmt::Debug`) address escapes — which is why whole classes of `2×` struct-copy bugs keep resurfacing.

### What to build
1. **Custom Fast Internal Calling Convention (non-exported, non-address-taken functions):**
   - Pass 24–48B Rust structs/enums (`Span`, `Ty`, `Predicate`, `Result<T, E>`, `Option<Big>`) directly in registers (`x0..x7` / `q0..q7`, or `rax/rdx/rcx/rsi/rdi/r8..r11` on x86_64) instead of spilling to stack `Abi::Ind` or `sret` buffers.
   - Return multi-word `Result` / `Option` values directly in registers (and discriminant tags in registers/flags).
2. **Argument Promotion + Dead-Argument / Dead-Return Elimination:**
   - Automatically promote small read-only `&T` parameters on internal functions to pass-by-value in registers.
   - Strip unused parameters (e.g. dead `self`/`cx`/ZST-derived pointers) and unused return values across all internal callers.
3. **Interprocedural Register Allocation (IPRA):**
   - Compile callees bottom-up (already done in CGSCC) and record each internal function's exact **clobber register mask** (`u64`).
   - Feed that exact clobber mask to the caller's register allocator so live caller values survive calls in untouched caller-saved registers with **zero spills** and zero callee-saved prologue/epilogue traffic.
4. **Full Post-Inline SROA (`sroa.rs`):**
   - Split non-escaping aggregates into scalar SSA slices even across mixed-width accesses and `MemCpy` between slots (rewriting `MemCpy` into field-by-field scalar moves).
   - Materialize stack slots **lazily** only on cold escape edges (e.g., `lpad` / `panic` / `Debug`), structurally eliminating the hot-path double-copy problem across the entire codebase.

---

## 3. Live-Range-Splitting RegAlloc, `.text.hot`/`.text.cold` Splitting & Auto-PGO
**Estimated impact:** ~8–12% runtime reduction (and the cleanest path to actually *beat* Stock LLVM `-O3` on large binaries like `rustc`).  
**Primary crates:** `concorde-opt/src/{regalloc.rs,x64/regalloc.rs,layout.rs,emit_a64.rs,x64/emit.rs}`, `concorde-codegen`, `concorde-driver`.

### What's missing today
- `regalloc.rs` has no **live-range splitting** (loop-boundary splitting or around-call splitting). A single cold call inside a branch can force a hot-loop variable into a callee-saved register or spill it across the entire loop.
- Concorde uses binary `is_cold` flags rather than quantitative `BlockFrequencyInfo` (edge probabilities propagated through loops/CFGs).
- Cold blocks (`panic`, `grow`, `rehash`, `lpad`, formatting errors) still live inside the same function body and memory pages as hot code, bloating i-cache and iTLB footprints.
- No profile-guided optimization (PGO) or hardware-PMU feedback loop.

### What to build
1. **Eviction-Driven Greedy RegAlloc with Live-Range Splitting:**
   - Split live ranges at loop preheaders/exits and around cold calls (keep hot-loop values in registers; spill/reload only on the cold side of the split).
   - Priority-weighted eviction using `BlockFrequencyInfo` (nested loop uses beat outer-block uses exponentially).
2. **`BlockFrequencyInfo` + Real `.text.hot` / `.text.cold` Function Splitting:**
   - Propagate branch probabilities across the CFG and loop nest depths.
   - Split cold function chunks (`panic`, `grow`, `lpad`, rare error paths) into a separate `.text.cold` Mach-O/ELF section so the entire hot working set of large binaries (`rustc`, game engines) packs into 2–3× fewer i-cache lines and iTLB pages.
3. **Built-in Auto-PGO / Sample-PGO (Hardware PMU or Fast Self-Run):**
   - Optional fast profile-collection pass (using macOS/Linux PMU sampling or lightweight edge counters) that feeds exact hotness into CGSCC inlining, function splitting, branch layout, and regalloc weights.
   - Stock `rustc -O3` compiles blind without PGO — built-in one-flag auto-PGO is a direct, realistic way for Concorde `-O3`/`-O4` to beat Stock LLVM `-O3`.

---

## 4. Real Loop Optimizer & General Loop / SLP Auto-Vectorization
**Estimated impact:** ~5–10% runtime reduction (much higher on compute, string/byte-scanning, parsing, hashing, and numeric workloads).  
**Primary crates:** `concorde-opt/src/{loop_opt.rs,ir.rs,isel.rs,emit_a64.rs,x64/**}`.

### What's missing today
- SIMD (`OP_SIMD64`) is currently narrow/pattern-driven (e.g., `hashbrown` control-byte probing), not a general vectorizer.
- Scalar evolution, strength reduction, rotation, full and partial unrolling and peeling by state are there since 2026-12 (`docs/LOOPS.md`). Loop unswitching and partial redundancy elimination are not.

### What to build
1. **Scalar Evolution (`SCEV`) + Loop Strength Reduction (LSR):**
   - Represent loop recurrences `{start, +, step}` symbolically across arbitrary pointer/index arithmetic.
   - Rewrite `base + i * stride + offset` into pre-incremented pointer induction variables with post-index addressing (`ldr [x0], #8` on ARM64; scaled addressing on x86_64) and eliminate redundant `i` counters.
2. **Loop Unswitching & Loop Peeling:**
   - **Unswitching:** hoist loop-invariant conditionals (`if cfg.flag`, `if opt.is_some()`, allocator mode checks) outside the loop into two specialized loop bodies — heavily triggered in compiler visitors/folders/type-checkers.
   - **Peeling:** peel iteration 0 (or last iteration) to eliminate first-iteration initialization checks and unlock alias/bounds proofs on the steady-state loop.
3. **General Loop Auto-Vectorizer & SLP Vectorizer (ARM64 NEON 128-bit + x86_64 SSE2/AVX2):**
   - **Loop Vectorizer:** vectorize contiguous & strided array loops, reductions (`sum`/`min`/`max`/`dot`), byte scans (`memchr`/`utf8`/lexer token scanning), and bulk `memcpy`/`memset`/`memcmp` loops with scalar epilogues and runtime alias guards where needed.
   - **SLP (Superword-Level Parallelism) Vectorizer:** pack 2–4 adjacent isomorphic scalar loads, arithmetic ops, comparisons, and stores into 128-bit vector instructions (`q` regs on ARM64, `xmm` on x86_64).

---

## 5. Next-Generation `-O4` Superoptimization (Beyond Single-Output Pure-ALU Cones)
**Estimated impact:** Turns `-O4` from a ~1–2% compiler speedup into a genuine **5–15%+** alien advantage over LLVM.  
**Primary crates:** `crates/concorde-superopt/src/**`, `crates/concorde-superopt/shaders/**`, `crates/concorde-driver/src/superopt_ssa.rs`.

### Why `-O4` currently plateaus on `rustc`
Right now GPU STOKE only searches **single-output, pure-ALU, intra-block expression cones (`<= 16` scalar ops, zero memory ops, zero control flow)**. On real compiler/systems workloads like `rustc`, only ~10–15% of execution cycles sit in pure scalar ALU bit-twiddling; the other ~85% is control flow, memory loads/stores, calls, switches, and multi-block hot loops.

### What to build
1. **Multi-Block / Branchless Control-Flow Synthesis:**
   - Extract hot 2–6 block `if`/`match` diamonds (including discriminant checks, range tests, and `Option`/`Result` unwrapping) and synthesize branchless `csel`/`ccmp`/bitmask/compact lookup-table sequences verified by SAT/SMT — directly eliminating CPU branch mispredictions.
2. **Memory-Aware & SIMD/SWAR Superoptimization:**
   - Extend GPU STOKE's ISA and verifier to include **128-bit NEON / SSE2 vector ops + bounded read-only loads** so the GPU can discover SWAR/SIMD parallel byte classification, lexer/UTF-8 scanning, bitpacking, and hash-mixing sequences that LLVM's hand-written pattern matchers never find.
3. **Whole-Function Microarchitecture Autotuning (GPU + Real Hardware PMU Oracle):**
   - For the Top-50 hottest functions, search **instruction schedules, loop unroll factors, inline/outline decisions, register-allocation priorities, and block layouts** directly against real hardware cycle/stall counters (`bench_oracle`), effectively combining superoptimization + BOLT + microarchitecture-specific autotuning (Apple M-series / x86_64).
4. **Whole-Function E-Graph Equality Saturation (`egglog` / `aegraph`-style):**
   - Run equality saturation across entire hot functions (over `MemorySSA` + CFG, not isolated 12-op cones) with cost extraction guided by actual target latency/throughput models.
5. **Cross-Compilation / Persistent Superopt Lemma Cache (`lemma_db`):**
   - Mine and persist verified general rewrite lemmas (and target-specific micro-kernels) discovered across long `-O4` runs so even fast `-O3` builds benefit from proven GPU discoveries at near-zero compile-time cost.

---

## 6. Compile-Speed & Incremental Compilation Gaps
**Primary crates:** `concorde-driver/src/{inc.rs,inc_patch.rs}`, `concorde-front`, `concorde-opt`, `concorde-gpu`.

### What ALREADY exists (for clarity)
- `--incremental` no-op and comment/whitespace edits (`< 3ms`).
- **Body-only** edits (`IncEdit::BodyOnly`) via O(1) APFS `clonefile` + in-place Mach-O function patching (`< 12ms`) and zero-GPU body-only `cargo check`.
- `.cpack` precompiled `std` and library containers (`--std-pack`, `--extern *.cpack`).

### What is NOT built yet
1. **Red-Green Item-Level Incremental Dependency Graph (`IncEdit::CrateFrontier` at `crates/concorde-driver/src/inc.rs:1068`):**
   - Today, editing a struct field, changing a function signature, or adding a new item falls back to a **full crate rebuild**.
   - Tracking fine-grained item-level query dependencies (signature hash vs. body hash + reverse dependent edges) lets signature/struct edits re-check, re-lower, and re-codegen **only** the affected callers and types instead of the whole crate.
2. **In-Place Incremental Patching for `-O1..-O3` & Linux ELF (`aarch64-linux` / `x86_64-linux`):**
   - Extend the `< 12ms` Mach-O `-O0` body-only patcher to support Linux ELF binaries and track inlined-callee reverse edges so `-O1..-O3` incremental edits only re-optimize the changed function + its direct inline-callers.
3. **GPU-Accelerated `-O1..-O3` Optimization & Codegen Passes:**
   - Currently the Metal GPU is used in frontend/check and `-O4` superopt, while `-O1..-O3` optimization (`concorde-opt`) runs purely on CPU threads. Moving embarrassingly parallel per-function passes (GVN, DCE, liveness, interference/regalloc, instruction selection/peephole) onto the GPU for large crates could push `-O3` compile times closer to `-O0`.
4. **Zero-Copy Streaming Frontend -> Lowering:**
   - Reduce intermediate AST/HIR/IR materialization and serialization overhead between `concorde-front`, `concorde-check`, and `concorde-lower`.

---

## Recommended Execution Order (To Actually Beat Stock LLVM `-O3` `< 80.43s`)
If the goal is to close the remaining **`~1.39×` -> `< 1.00×`** gap against Stock `rustc -O3` instead of grinding 2–3% peepholes per wave:

1. **Phase 1 — Rust `noalias`/`readonly` + `MemorySSA` + Global Load Forwarding & DSE** (§1): highest leverage, fixes root causes globally across all functions.
2. **Phase 2 — Internal Fast ABI + IPRA + Full Post-Inline SROA** (§2): exploits Concorde's whole-crate visibility in a way C-ABI-bound compilation misses, slashing Rust call/stack overhead everywhere.
3. **Phase 3 — Live-Range-Splitting RegAlloc + `.text.hot`/`.text.cold` Splitting + Auto-PGO** (§3): collapses i-cache/iTLB misses and spill pressure; auto-PGO gives Concorde an asymmetric advantage over non-PGO Stock `rustc -O3`.
4. **Phase 4 — Loop Unswitching / LSR / General NEON+SSE2 Vectorizer** (§4): locks in dominance on loop/compute/scanner workloads across all 3 targets.
5. **Phase 5 — Branchless CFG + SIMD/Memory `-O4` Superopt & PMU Autotuning** (§5): makes `-O4` visibly pull away from both Concorde `-O3` and Stock LLVM `-O3`.
