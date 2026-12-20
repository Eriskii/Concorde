# Hangar-18 "Alien Compiler" Roadmap (`ALIEN-TECH.md`)

Concorde already breaks the central assumption of traditional toolchains (separate crate compilation, `.rlib`/`.o` bitcode walls, serial CPU linkers): it compiles the **entire closed crate graph** (`core`, `alloc`, `std`, all Cargo dependencies, and the root crate) simultaneously in unified Apple Silicon CPU+GPU memory and emits the final signed Mach-O directly on the Metal GPU with zero on-disk cache.

**Waves 25–36** pushed that closed-world unified-memory architecture past traditional compiler limits along two simultaneous axes — **compile-speed supremacy** (driving cold 21-crate `std` to `173.8 ms` `--fast` min / `181.1 ms` Default at `2.61 MiB` [`2.08 MiB` stripped], shattering **Sub-6.00s** on 380-crate 3D Bevy `Probe C1` `FINAL-BIN` [`5.969 s`, `11.735 s` total, **Sub-100 MiB** Default `97.79 MiB` / **Sub-70 MiB** stripped `67.22 MiB`], `12.532 s` on `DefaultPlugins` `Probe C2` [`Logos 1,261.5 ms` **Sub-1.30s**], and **Sub-2.30s** `Probe A` [`2.298 s`]) and **compiled artifact speed & size** (achieving a **4 / 4 clean sweep over `rustc -Z build-std`** across build time, execution runtime, and binary size, AND the historic **`4 / 4` Axis-A clean sweep over `rustc` with `-O3`-prebuilt `std`** on `fmt` [`0.62x`], `vecsum` [`0.66x`], `bench_compute` [`0.96x`], and `btree` [`144.2 vs 144.7 ms`, `0.997x`!], plus beating `-O3`-prebuilt `std` on `indexmap` [`0.91x`] and `hashbrown` [`0.92x`] while driving `c22_regex` to `48.5 ms` [`1.03x` vs prebuilt] *inside* Default `-O0` mode, with `<= 0 ms` compile-time tax).

### Non-Negotiable Invariants Across All 5 Moves
1. **Zero on-disk compilation caches / zero background daemons** ([`docs/AGENTS.md`](AGENTS.md)): every run compiles from source.
2. **Compile-speed supremacy in Default (`-O0`)**: no pass enters `OptPolicy::DEFAULT` unless its net compile-time cost is `<= 0 ms` (negative or neutral).
3. **Rule-0 GPU == CPU Twin Lockstep** ([`docs/GPU-SAFETY.md`](GPU-SAFETY.md)): every Metal kernel has a bit-identical CPU twin, bounded command-buffer leases (`worst_ms <= TARGET_MS = 50 ms`), and `concorde-gpu.tripped` tripwire enforcement.
4. **100% Soundness & Bit-Exact Determinism**: full un-erased type checking (`concorde-check`), full NLL borrow checking (`concorde-borrowck`), `m9` backtrace fidelity in Default mode, and identical output bytes across shard/thread counts (`CONCORDE_CHAOS`).

---

## Move 1 (Wave 25): Pre-Lowering Physical `ShapeKey` Polymorphization

**Module hooks:** `crates/concorde-lower/src/{inst.rs, cx.rs, shared.rs, shards/claim.rs, mangle.rs, worklist/names.rs}`

### The Problem
Traditional monomorphization (`Key { kind, def, args, inh }` in `inst.rs`) lowers, merges, mangles, and deduplicates every distinct Rust type instantiation separately. Even with post-hoc parallel Safe IR ICF (`strip::fold_identical`), **30–60% of lowered functions** in generic-heavy codebases (e.g., `1.06M` lowered functions on 380-crate Bevy ECS) are physically identical clones over different pointer, reference, integer-newtype, or phantom-typed arguments (`Vec<*const A>`, `Vec<*const B>`, `Vec<&T>`, `NonNull<T>`, `slice::Iter<&T>`, `Option<NonNull<T>>`). Post-hoc ICF reclaims Mach-O bytes *after* paying the full lowering, shard-merge, reloc, and name-mangling cost.

### Architectural Design: Pre-Lowering `ShapeKey` Canonicalization
Type checking (`concorde-check`), trait solving (`concorde-ty`), and NLL borrow checking (`concorde-borrowck`) continue to run **100% un-erased** on full Rust types. Polymorphization happens strictly at the lowering worklist boundary **`Cx::func_id(key: Key)`** *before* shard claiming (`shards/claim.rs`) and *before* lowering the body:

1. **Per-Def Eligibility Classification (computed once per `def`, cached in `Shared::poly_mask`):**
   A generic `def` (`kind::ITEM`, `kind::CLOSURE`, `kind::CTOR`, `kind::VSHIM`, `kind::ONCE`) is eligible for `ShapeKey` erasure of generic parameter slot `i` if and only if:
   - The body (and any inlined callee transitively) contains **no type-identity reflection** on param `i`: no `TypeId::of::<T>()`, `core::any::type_name::<T>()`, `core::any::type_name_of_val`, or `#[rustc_std_internal_symbol]` / `#[no_mangle]` / `#[export_name]` linkage.
   - No `const` generic parameter in `args` participates in layout-divergent value computation (const args stay concrete in `ShapeKey` unless unused by the body).
   - No `#[track_caller]` / panic-formatting string interpolates `type_name::<T>()`.
   - Function-pointer identity safety: if a function's address is taken (`OP_FUNCADDR` / vtable slot) and its symbol is externally visible or compared for identity (`m.exports`), keep concrete `Key` unless `ShapeKey` preserves ABI + observable behavior (note: in Rust, distinct generic instantiations' function pointer equality is unspecified, though `m9` backtrace tests in Default mode require keeping concrete mangled names on panic-reachable frames or attaching a zero-cost alias entry in `Namer` when `!strip_local_syms`).

2. **Physical `ShapeArg` Encoding (compact `u64` / small inline tuple):**
   Each eligible type argument `T` in `Key::args` is canonicalized using already-cached `LayoutCx` (`concorde-layout`) and trait resolution (`Cx::resolve_instance`) into:
   ```rust
   pub struct PhysicalLayout {
       pub size: u32,       // exact byte size (0 for ZST)
       pub align_log2: u8,  // exact alignment power-of-two
       pub abi_class: u8,   // Scalar(I8..I128/F32/F64/Ptr) | Pair(s0, s1) | Aggregate | Zst
       pub niche_tag: u16,  // discriminant/niche encoding fingerprint (e.g. NonNull != *const)
   }

   pub struct ShapeKey {
       pub kind: u8,
       pub def: u32,
       pub inh: bool,
       pub shape_args: SmallVec<[ShapeArg; 4]>, // PhysicalLayout + DropGlueShapeId + concrete consts
       pub callee_sig: u64,                     // FNV-64 hash of resolved trait-method FuncIds / DropGlue FuncIds
   }
   ```
   - **Critical Soundness Rule — `ResolvedTraitCalleeTuple` (`callee_sig`):** Two types with identical `(size=8, align=8, abi=Ptr)` — e.g. `&Foo` vs `&Bar` — may dispatch to *different* trait impls (`Foo::cmp` vs `Bar::cmp`) or different drop glues (`drop_in_place::<Foo>` vs `drop_in_place::<Bar>`). Therefore, `ShapeKey` includes the canonical `FuncId`s (or `ShapeKey`s) of every trait method, associated const, and drop glue resolved from `def`'s `ParamEnv` predicates for `args`!
   - When `def` has **no trait predicates** on `T` (or only marker traits `Sized`/`Send`/`Sync`/`Copy`/`Unpin`) and `needs_drop::<T>() == false` — which covers `NonNull<T>`, `*const T`/`*mut T`, `&T`, `Vec<Ptr>::len/as_ptr/push/reserve`, `slice::Iter<Ptr>`, `RawVec<Ptr>`, `ManuallyDrop<Ptr>` — the `ResolvedTraitCalleeTuple` is empty and **all pointer/reference instantiations collapse to a single `FuncId` on first encounter**.
   - **Determinism across parallel shards:** `ShapeKey` depends purely on `(def, PhysicalLayout, const_vals, canonical_pred_keys)` — never on shard arrival order or local `FuncId` numbering! Canonical `FuncId` ordering during `merge.rs` remains 100% bit-identical under `CONCORDE_CHAOS`.

3. **Expected Impact:**
   - **Compile time:** `-20%` to `-40%` fewer lowered functions & ops on generic-heavy crates (`bevy_ecs`, 380-crate Bevy, `regex`, `indexmap`) -> directly accelerates `lower`, `merge`, `strip`, and `codegen` (strictly negative compile time!).
   - **Binary size & L1i:** collapses redundant monomorphizations before `ModuleBuf` emission, shrinking `__TEXT,__text` and hot working set even before ICF runs.

---

## Move 2 (Waves 25–26): 2-Word Aggregate SROA + 1-Word 5-Bit Register-Patched GPU Stencils

**Module hooks:** `crates/concorde-lower/src/{fx.rs, place.rs, aggr.rs, peephole.rs}`, `crates/concorde-codegen/src/{opcodes.rs, stencil_gen/{mod.rs, table.rs, ops_alu.rs, ops_mem.rs, ops_ctl.rs}, cpu/{tables.rs, emit.rs, mod.rs}, shaders/{cg_prelude.metal, cg_measure.metal, cg_emit.metal}}`

### Part A — 2-Scalar Aggregate SROA (`concorde-lower/src/{fx.rs, place.rs, aggr.rs}`)
In Rust, the hottest loop values are **2-scalar `<= 16 B` aggregates**: `&str`, `&[T]`, `&mut [T]`, `slice::Iter<'a, T>` (`(ptr, end)`), `Range<usize>` (`(start, end)`), `Option<u64>` / `Option<&T>`, `Result<u32, u32>`, and `(usize, usize)`. Today, storing or passing them emits `16 B` `OP_MEMCPY` / `OP_COPYN` into stack frames, poisoning both slots from scalar register caching (`peephole.rs` marks any `OP_COPYN`/`OP_FRAMEADDR` target aliased).

**Design:**
1. During `Fx` local allocation (`fx.rs` / `place.rs`), classify any non-address-taken local `L` whose `Layout` is a **2-scalar pair** `(ty0, off0, ty1, off1)` with `size <= 16` (`ty0, ty1 in {I8..I64, F32, F64, PTR}`, no overlapping union fields, never passed to `OP_FRAMEADDR` or raw-pointer cast):
   - Represent `L` in `Fx::locals` as `LocalRepr::Pair(Slot, u8, Slot, u8)` — **two independent non-aliased scalar slots** `(slot_lo, slot_hi)`.
2. **Lowering rules (`aggr.rs`, `place.rs`, `call.rs`):**
   - **Field projection (`L.0` / `L.1`, `Option` tag/payload, fat-pointer `.ptr`/`.len`):** resolves directly to `V::Sc(slot_lo, ty0)` or `V::Sc(slot_hi, ty1)` with **zero offset math and zero `OP_LOAD`/`OP_STORE`**.
   - **Aggregate copy (`L2 = L1`):** emits two scalar `OP_COPY` ops (`slot_lo2 = slot_lo1`, `slot_hi2 = slot_hi1`) instead of `OP_MEMCPY` — immediately eligible for copy propagation, coalescing, and register pinning!
   - **ABI calls (`OP_PARAM` / `OP_ARG` / `OP_RETVAL`):** ARM64 AAPCS64 already passes `<= 16 B` 2-scalar structs in `(x0, x1)` (or `(d0, d1)` for HFA)! `OP_PARAM` lands directly into `(slot_lo, slot_hi)` and `OP_RET`/`OP_ARG` reads directly from `(slot_lo, slot_hi)` with zero stack roundtrip.
   - **Escape fallback:** if a rare late expression takes `&L` (`Pl::Mem`), materialize `(slot_lo, slot_hi)` once into a lazily allocated 16 B stack spill slot and demote `L` to `LocalRepr::Mem` (zero compile-time pre-scan needed, or 1 linear AST pre-pass already done during `init_check` / `moves`).

### Part B — Direct 1-Word 5-Bit Register-Patched GPU Stencils + `x19..x26` & `d8..d11`
Today's Wave 17–24 register cache (`FLAG_CA_SHIFT`/`FLAG_CB_SHIFT`/`FLAG_FD_SHIFT`, `k in 1..=7` -> `x12..x14` + `x19..x22`) replaces `[sp, #slot]` loads with `mov x0, x19` / `mov x1, x20` and appends `mov x21, x0` — eliminating memory stalls, but still emitting **3–4 ARM64 words** (`mov x0, x19; mov x1, x20; add x0, x0, x1; mov x19, x0`) for a single register-to-register add!

**Bit-Level Design (Rule-0 GPU == CPU Lockstep):**
1. **Expand Callee-Saved Register File:**
   - **8 integer callee-saved GPRs:** `x19..x26` (4-bit register tag `r in 1..=8` -> `18 + r`, alongside scratch `x12..x15` for intra-block values). Prologue/epilogue dynamically emits `stp`/`ldp` pairs only for the highest used pair (`0`, `1`, `2`, `3`, or `4` pairs: `{x19,x20}`, `{x21,x22}`, `{x23,x24}`, `{x25,x26}` — encoded in `OP_PROLOGUE.b` mask, matching `UNWIND_ARM64_MODE_FRAME` saved-register bitmap in `unwind.rs`!).
   - **4 floating-point callee-saved FPRs:** `d8..d11` (`s8..s11` for `TY_F32`), saved/restored only when used in the function's FPR mask (`unwind.rs` compact unwind `D8..D11` bits).
2. **3 New 5-Bit Register-Field Hole Kinds (`crates/concorde-codegen/src/opcodes.rs`):**
   ```rust
   K_RD = 19,  // patch ARM64 Rd field bits [4:0]   with (reg & 31)
   K_RN = 20,  // patch ARM64 Rn field bits [9:5]   with (reg & 31) << 5
   K_RM = 21,  // patch ARM64 Rm field bits [20:16] with (reg & 31) << 16
   ```
3. **1-Word Direct Reg-Reg Stencil Fast-Path (`cg_measure.metal`, `cg_emit.metal`, `cpu/emit.rs`):**
   - For high-frequency ALU, immediate, compare+branch, move, and indexed load/store ops (`OP_ADD`, `OP_SUB`, `OP_MUL`, `OP_AND`, `OP_OR`, `OP_XOR`, `OP_SHL`, `OP_LSHR`, `OP_ASHR`, `OP_ADDI`, `OP_SUBI`, `OP_ANDI`, `OP_ORI`, `OP_SHLI`, `OP_LSHRI`, `OP_ASHRI`, `OP_FADD`, `OP_FSUB`, `OP_FMUL`, `OP_FDIV`, `OP_ICMP_*`, `OP_JMP_*`, `OP_LOAD`, `OP_STORE`, `OP_LOAD_IDX`, `OP_STORE_IDX`, `OP_COPY`):
   - Add a **direct-register stencil metadata bit** (`info1[29]`: `has_reg_fast`) and a 1-word (or 2-word for `OP_JMP_*`: `cmp rn, rm; b.cond target`) template word where `Rd`/`Rn`/`Rm` are zeroed (`0`) and patched directly via `| rd | (rn << 5) | (rm << 16)`!
   - When an op's operands are all in live registers (`ca != 0`, `cb != 0` or immediate) and its destination is register-only (`fd != 0 && FLAG_REG_ONLY_D`) or forwarded (`FLAG_DEAD_D` -> `rd = 0`):
     - `OP_ADD(x19, x19, x20)` emits **1 single 4-byte word**: `add x19, x19, x20` (`0x8B14_0273`)!
     - `OP_ADDI(x19, x19, 1)` emits **1 single 4-byte word**: `add x19, x19, #1` (`0x9100_0673`)!
     - `OP_JMP_ULT(x19, x20, blk)` emits **2 words**: `cmp x19, x20; b.lo blk`!
     - `OP_LOAD_IDX(x21, x19, x20)` emits **1 single 4-byte word**: `ldr x21, [x19, x20, lsl #3]`!
   - **Rule-0 Lockstep:** `cg_measure.metal` + `measure_op_at` compute the exact 1-word / 2-word count from the same `direct_reg_words(blob, op)` inline helper; `cg_emit.metal` + `emit_op_id` patch the exact same bits. Zero extra GPU passes, zero extra command buffers, **negative compile time** (3–4x fewer code bytes written and SHA-256 hashed!).

4. **Expected Impact:**
   - Tight inner loops (`vecsum`, `btree`, `qsort`, `sieve`, `sha256`, `regex` DFA loop, `Logos` state machine) shrink **3–4x in instruction count** and reach **`-O2`-class runtime speed** right inside Default `-O0` mode!

---

## Move 3 (Wave 27): `OptPolicy::O2` Proc-Macro Hosts + Zero-Copy Shared-Arena / `MAP_JIT` Host Execution

**Module hooks:** `crates/concorde-driver/src/pm/{mod.rs, host.rs, hosts.rs, share.rs}`, `crates/concorde-driver/pm/server/`, `crates/concorde-driver/src/sched.rs`, `crates/concorde-expand/src/procmacro/`, `crates/concorde-codegen/src/compile/`

### The Problem
On real Cargo ecosystems (`p04_zerocopy`, `serde`, 380-crate Bevy with `#[derive(Logos)]`, `#[derive(Reflect)]`, `#[derive(Component)]`, `#[derive(ShaderType)]`), **proc-macro expansion (`front: expand`) dominates wall time** (`~3.5–4.5 s` on 380-crate Bevy):
1. Macro hosts (`syn`, `quote`, `proc_macro2`, `Logos`, `bevy_reflect_derive`) still compile under debug-style defaults in some paths and pay stack-spill overhead across billions of token-tree iterations.
2. Every host build writes a `48–66 MB` Mach-O executable to `/tmp/concorde-pm-*`, computes SHA-256 `LC_CODE_SIGNATURE`, spawns up to 16 child OS processes (`Hosts::start`), and serializes/deserializes millions of `PmTok`s over Unix pipes (`pm/host.rs::W::stream`).

### Architectural Design (3 Staged Upgrades)
1. **Stage 3A — `OptPolicy::O2` for Proc-Macro Hosts (`sched.rs`, `pm/mod.rs`):**
   - Build proc-macro hosts (`cfg.pm_host == true`) with `opt_mode::O2` (`overflow_checks = false` unless `pm_overflow_checks` requires otherwise, full `x19..x26` + direct 1-word register stencils from Move 2, full Tier-3 Fat-LTO inlining, local symbols stripped).
   - Host build time stays flat or drops (fewer ops emitted + local symbols stripped), while `Logos` / `syn` / `quote` / `bevy_reflect_derive` execution accelerates **2–3x** (`~3.4 s -> ~1.1–1.5 s` on Bevy!).
2. **Stage 3B — Zero-Copy Shared-Memory Token Column Slices (`pm/host.rs`, `pm/server/wire.rs`, `concorde-expand/src/procmacro/`):**
   - Instead of re-encoding `PmTok` structs into a `Vec<u8>` over pipes for every derive/attribute call:
     - Map a single read-only anonymous shared region (`shm_open` / `mmap` or `mach_vm_remap` inherited fd) holding the front's already-flat `Expander::{toks, src, syms}` columns (`kind`, `lo`, `hi`, `aux`, `ctx`, `src.base`, `src.ext`).
     - A proc-macro request sends only a **32-byte descriptor** `(macro_id, tok_lo, tok_hi, attr_lo, attr_hi, crate_id, env_epoch)`!
     - The host's `proc_macro::TokenStream` wraps a lazy slice `(tok_lo..tok_hi)` backed directly by the shared columns (decoding `Ident`/`Literal` bytes on demand directly from `src`), and writes output tokens into a per-worker shared output ring buffer!
   - Eliminates `O(tokens)` pipe serialization, `String` allocations per `Ident`, and kernel pipe copies in both directions.
3. **Stage 3C — Direct In-Memory `MAP_ANON | MAP_JIT` Host Execution (`concorde-codegen`, `pm/share.rs`):**
   - For trusted pure-Rust proc-macro hosts (with opt-in fallback to child process when a macro calls `std::process::exit`, mutates global env/cwd, or traps):
     - Emit the host's code + rodata + data directly into an in-process `mmap(MAP_PRIVATE | MAP_ANON | MAP_JIT)` arena (`pthread_jit_write_protect_np(0)` during GPU/CPU emit -> `sys_icache_invalidate` -> `pthread_jit_write_protect_np(1)`), bind `libSystem` + native dylib imports in memory via `dlsym` directly into the GOT buffer, and execute proc-macro entrypoints directly on worker threads!
     - **Eliminates:** writing `48–66 MB` Mach-O to disk, `4 KiB`-page SHA-256 `LC_CODE_SIGNATURE`, `posix_spawn` × 16 processes, `dyld` rebase/bind startup × 16, and all IPC syscalls!
     - Safety guard: catch Rust panics (`catch_unwind`) and honor timeouts / `CONCORDE_PM_ISOLATE=1` child-process fallback seamlessly.

---

## Move 4 (Wave 28): GPU Prefix-Scan Brace-Tree Lexer + Single-Buffer Relational Pipeline

**Module hooks:** `crates/concorde-lex/src/{lexer.rs, stages.rs, shaders/}`, `crates/concorde-syntax/src/`, `crates/concorde-expand/src/driver/{dfs.rs, round.rs}`, `crates/concorde-front/src/{run.rs, chain.rs}`, `crates/concorde-gpu/src/{context.rs, len.rs, awake.rs}`, `crates/concorde-check/src/gpu/`

### The Problem
[`docs/FLOOR.md`](FLOOR.md) proves why today's CPU-bound front+check cannot go below `~110 ms` on cold `std`: sequential CPU token-skipping to locate `54.5k` body spans and `129k` item headers, multi-round item-expansion barriers, and per-stage host/GPU command-buffer boundaries (`front: load -> expand -> splice -> resolve -> header_paths -> collect -> body_paths -> tables -> check`).

### Architectural Design: Toward the `~30–40 ms` Hardware Floor
1. **GPU Parallel Prefix-Scan Brace-Tree Lexer (`concorde-lex`):**
   - During the existing GPU lexing pass, tag every delimiter token (`{`, `}`, `(`, `)`, `[`, `]`) with `(depth_delta = +1 / -1, delim_kind)`.
   - Run a **1-pass parallel exclusive prefix sum** over `depth_delta` to assign every token its exact nesting depth `D[i]`, followed by a parallel next-smaller-element / monotone-stack match kernel (or depth-bucketed radix sort by `(depth, tok_idx)`!) that computes **`match_close[open_idx]`** for every `{..}`, `(..)`, `[..]` pair across all `25.1 MB` of `std` in **`~0.8 ms`**!
   - **Immediate payoff:**
     - Header parsing (`concorde-syntax`) jumps straight over every function/const/static body `{ ... }` in **O(1)** (`i = match_close[i] + 1`) without scanning a single body token!
     - All `54,516` function body spans `(body_lo, body_hi)` and `129,000` item headers are located in **`~1.8 ms` total** (vs `~15–20 ms` of sequential skipping + body staging)!
     - Preserves bit-identical token stream & `front` digest (`cd64ddd14efd4a6f`).

2. **Worker-Local Depth-First `macro_rules!` Expansion (`concorde-expand/src/driver/dfs.rs`):**
   - Extend `dfs.rs` so that whenever a worker encounters a `macro_rules!` call whose definition is already resolved in the current scope (true for `>95%` of `std` + user invocations after Round 0), the worker expands nested calls **in worker-local scratch buffers** without hitting the global round barrier — cutting item expansion rounds from `7 -> 2` and body passes from `13 -> 3–4`.

3. **Single-Buffer Relational Pipeline (`concorde-front/src/chain.rs`, `concorde-gpu/src/{context.rs, len.rs}`, `concorde-check/src/gpu/`):**
   - Today, `resolve -> header_paths -> collect -> body_paths` already chain in `chain.rs`, while `tables`, `method_probe`, `punify`, and `AdtLayout` bounce back to the CPU.
   - Reformulate the bulk relational pipeline into **bounded single-command-buffer `CommandBatch` chains** with `Len::device` indirect dispatches (bounded strictly under `safety::TARGET_MS = 50 ms` per buffer, `~1.3 us/step` indirect dispatch with zero host round trips):
     ```
     [GPU Lease 1: Front Relational]
       lex_brace_scan -> parse_headers + parse_bodies (parallel!) -> resolve_headers
       -> resolve_header_paths -> collect_defs_and_sigs -> resolve_body_paths (Op::RunSplit 55/45 GPU+CPU!)
     [GPU Lease 2: Bulk Relational Type-Check + Layout]
       method_probe (0.87 ms for 43k std calls!) -> bulk_punify (0.60 ms)
       -> bulk_intern (3.0 ms) -> AdtLayout bulk pass
     ```
   - CPU cores work **in parallel** on file I/O, macro expansion, complex trait-solver fallback bodies, and lowering shard warm-up (`Op::RunSplit` 256-byte-aligned partitioning), driving cold `std` from `~175 ms` toward the **`~40–60 ms` practical hardware floor** (and beating `rustc`'s `160–270 ms` *incremental* debug rebuild with a full zero-cache cold rebuild!).

---

## Move 5 (Wave 29): Closed-World `std` Demand Specialization + `16 KiB` Hot/Cold Page Packing & Threadgroup-Fused `cg_emit`+SHA256

**Module hooks:** `crates/concorde-lower/src/fmt.rs`, `crates/concorde-codegen/src/{strip.rs, compile/{mod.rs, stages.rs}, shaders/{cg_emit.metal, cg_link.metal}}`

### Part A — Closed-World `format_args!` / `write!` / `println!` Demand Specialization (`concorde-lower/src/fmt.rs`)
On `fmt` (`200k write!` into `String`), dynamic `core::fmt::Arguments` dispatch constructs `&[rt::Argument]` vtable-like `(ptr, fn(&T, &mut Formatter))` pairs, parses the template byte stream at runtime inside `core::fmt::write`, and pulls hundreds of `core::fmt::num::*` formatting functions into `__TEXT,__text` even for trivial `write!(s, "k={i}, v={x}\n")`.

**Design (`crates/concorde-lower/src/fmt.rs`):**
- Detect direct calls to `String::write_fmt` / `fmt::Write::write_fmt` (for `&mut String` / `io::Write` stdout) whose `E_FORMAT_ARGS` placeholders all have **default formatting flags** (`align == 0`, `width == None`, `precision == None`, `flags == 0`, `trait == Display`) and concrete primitive types (`&str`, `String`, `char`, `bool`, `u8..u64`, `i8..i64`, `usize`, `isize`):
  - Lower literal pieces directly to `String::push_str` (1 memcpy + len bump, zero template parser!).
  - Lower integer placeholders directly to a single tiny shared stack-buffer `itoa` helper (`[u8; 20]` on stack, fast div-by-100 lookup table, `push_str` of the slice) — **100% semantically identical** to `core::fmt::Display`!
  - Fall back seamlessly to standard `core::fmt::Arguments` encoding for any custom `Display`/`Debug` impl or non-default width/precision/padding flags.
- **Impact:** slashes `fmt` runtime **5–10x** AND lets `strip.rs` dead-strip hundreds of unreferenced `core::fmt` formatter functions out of `hello_m3` and small binaries!

### Part B — BFS Hot-First `16 KiB` Apple-Silicon `__TEXT` Page Packing (`crates/concorde-codegen/src/strip.rs`)
Apple Silicon uses **`16 KiB` VM/iTLB pages** and a `192 KiB` L1i cache per P-core. Packing functions in arbitrary shard-merge order interleaves cold panic/formatting/drop-glue code onto the same `16 KiB` pages as hot loops, wasting iTLB entries and L1i lines.

**Design (`crates/concorde-codegen/src/strip.rs`):**
- `strip::walk` *already* computes exact reachability via BFS from `entry_func` (`_main`) in `< 0.5 ms` before `cg_measure` / `cg_scan` assign virtual addresses!
- Partition live functions into **two contiguous virtual-address bands** in `Funcs::order` (zero extra pass, `~0.05 ms` partition):
  1. **Hot Band (BFS call-order from `_main`):** Caller immediately precedes its first non-cold callees, clustering hot call chains onto shared `16 KiB` L1i/iTLB pages.
  2. **Cold Tail Band (16 KiB page-aligned start):** Every `#[cold]` function, `core::panicking::*`, `std::panicking::*`, `std::backtrace::*`, and functions reached *exclusively* from `LPAD_CATCH` / cleanup landing-pad blocks (`b != 0` in `OP_CALL`).
- **Rule-0 & Determinism:** `Funcs::order` is purely a function of the deterministic BFS traversal; both GPU (`Backend`) and CPU (`CpuBackend`) consume the exact same ordered function table -> 100% byte-identical output!

### Part C — Threadgroup-Fused `cg_emit` + `4 KiB` Mach-O `LC_CODE_SIGNATURE` SHA-256 (`shaders/{cg_emit.metal, cg_link.metal}`, `compile/stages.rs`)
Today, GPU codegen emits the entire `__TEXT,__text` segment into unified memory (`cg_emit`, `~183–688 MB` on Bevy), drains the write, and then runs a separate **`cg_sha_pages`** kernel that **re-reads every single `4 KiB` page back from DRAM** to compute the `LC_CODE_SIGNATURE` CodeDirectory SHA-256 hashes (doubling memory bandwidth on giant binaries!).

**Bit-Level Design:**
- On Apple Silicon, Mach-O code-signature pages are **`4 KiB` (`1,024` ARM64 instruction words)**.
- Add a page-aligned fused mode in `cg_emit` (activated whenever `__TEXT,__text` spans `>= 64` `4 KiB` pages):
  1. Each Metal threadgroup (`256` threads) owns **one `4 KiB` output page** (`4,096` bytes in `threadgroup uint page_buf[1024]`, easily fitting inside Apple Silicon's `32 KiB` fast on-chip threadgroup SRAM!).
  2. A tiny binary search over `op_off[]` (already prefix-summed by `cg_scan`!) finds the exact slice of ops `[op_lo, op_hi)` whose emitted words intersect `[page_word_lo, page_word_lo + 1024)`.
  3. All `256` threads emit those ops' words **directly into `threadgroup uint page_buf[1024]`** (plus any page-straddling boundary words at `op_lo` and `op_hi - 1`), execute `threadgroup_barrier(mem_flags::mem_threadgroup)`, and:
     - **Stream `page_buf[0..1024]` once to DRAM (`out_words`)** in coalesced `uint4` writes, AND
     - **Immediately compute the page's SHA-256 digest directly from on-chip `page_buf` SRAM** (zero DRAM re-read!) and write the 32-byte hash straight into `code_dir_hashes[page_idx]`!
  4. Non-`__text` pages (Mach-O header, `__const`, `__unwind_info`, `__DATA`, `__LINKEDIT`) continue through the tiny remaining `cg_sha_pages` dispatch (which is now `< 10%` of total file bytes).
- **Rule-0 Lockstep:** `CpuBackend` emits the exact same `out_words` and `SHA-256(page)` bytes; tested via `cpu_twin.rs` with forced multi-page boundary-straddling ops (including `OP_CONST`, `OP_MEMCPY`, and `far_call` stubs crossing `4 KiB` page boundaries!).

---

## Summary Roadmap & Compounding Impact

| Wave | Move | Primary Crates | Compile-Time Target | Artifact Speed / Size Target |
|---|---|---|---|---|
| **25** | Pre-Lowering `ShapeKey` Polymorphization | `concorde-lower` | **-20%..-40%** lowered fns (faster `lower`+`merge`+`cg`) | Smaller `__text`, hotter L1i before ICF |
| **25–26** | 2-Word Aggregate SROA + 1-Word 5-Bit Reg-Patched Stencils (`x19..x26`, `d8..d11`) | `concorde-lower`, `concorde-codegen` | **<= 0 ms** (3–4x fewer emitted/hashed code bytes) | **-O2-class inner loops** inside Default `-O0` (`vecsum`/`btree`/`bench_compute`) |
| **27** | `OptPolicy::O2` PM Hosts + Zero-Copy Shared Columns + `MAP_JIT` Host | `concorde-driver/pm`, `concorde-expand`, `concorde-codegen` | **-2..3 s** on 380-crate Bevy (`Logos`/`Reflect`), **-400 ms** on `p04_zerocopy` | Zero 48 MB host Mach-O disk write / pipe copy |
| **28** | GPU Brace-Tree Lexer + Single-Buffer Relational Pipeline | `concorde-lex`, `concorde-front`, `concorde-gpu`, `concorde-check` | Cold `std` **`~175 ms -> ~40–60 ms`** hardware floor | Beats `rustc` *incremental* debug rebuild with 0 cache |
| **29** | Demand-Specialized `fmt` + `16 KiB` Hot/Cold Packing + Fused `cg_emit`+SHA256 | `concorde-lower/fmt`, `concorde-codegen` | **-40%..50%** GPU codegen DRAM traffic on Bevy `C1`/`C2` | **5–10x** faster `fmt`, cleaner `16 KiB` L1i/iTLB pages |

---

## Delivered Architecture & Verified Numbers (Waves 25–37)

All 16 verification gates pass (`GATES_OK`: `m1..m12` `480/480`, `cargo 32/32`, `fuzz 24/24`, `m9 5/5`, `std` `54,516/54,516` 100.0% clean, Oracle `10,724` / `99.76%` exact / `semantic 0`, `CONCORDE_CHAOS=200` `1 distinct`, `cpu_twin 37/37`, `digest: cd64ddd14efd4a6f`).

### Key Delivered Upgrades (Waves 28–37)
- **12-GPR Register Cache & Direct 0w–4w ARM64 Stencils (Waves 25–30, 37):** Expanded from 7 to **12 GPR cache slots** (`x12..x15` caller-saved scratch + `x19..x26` 8 callee-saved via 4-bit `FLAG_CA_HI`/`FLAG_CB_HI`/`FLAG_FD_HI` tags) with 3-pair & 4-pair prologues/epilogues (`TY_PTR sub=3..7`, `RET/RETI sub=4/5`) and Apple compact unwind (`ENC_FRAME_X23_X24`/`ENC_FRAME_X25_X26`). Direct register-patched GPU+CPU stencils cover `1w` `OP_CONST` (`movz/movn/movk w/x{rd}, #imm` with `op_prod_kind == 0`), `OP_COPY`, ALU, shifts, `1w` `TY_I8`/`TY_I16` bitwise (`OP_AND`/`OP_OR`/`OP_XOR`/`OP_ANDI`/`OP_ORI`/`OP_LSHRI`) + `OP_XORI = 118` (`!bool` `4w -> 1w`), casts, `LOAD`/`STORE`/`LOAD_IDX`/`PTRIDX`, `1w` `OP_STORE_IDX` (`CA`+`CB`+`FD` index + `rep_w2` `mov x16, x{ri}` stencil fallback), `2w` `OP_ICMP_*` & `OP_JMPZ`/`OP_JMPNZ`, `3w` `OP_JMP_*`, and `1w` scalar `ADDOVF`/`SUBOVF` + hardware-`NZCV` `OP_BR_OVF`.
- **`<= 32 B` `Base::Fr` Promotion, `Fr <-> Ptr` SROA, `2 × TY_I64` ABI Splitting, Direct `Option?`/`Result?` & Branchless Scalar Intrinsics (Waves 30–37):** Promoted `17..=32 B` structs (`Vec`, `String`, `regex::Match`, `regex_automata::Input`, `BTreeMap::Handle`) from `Base::Far` into `Base::Fr` with direct `Fr <-> Ptr` scalar copy splitting; split `TY_I128` ABI ops (`OP_PARAM`/`OP_PARAMSTK`/`OP_ARG`/`OP_ARGSTK`/`OP_RETVAL sub=0+1`) into paired 8-byte `TY_I64` ops with 1w register-only `OP_RETVAL sub=0/1`; eliminated 6-cycle ARM64 partial-store-forwarding stalls in `Fx::word`/`dword`; added zero-`bl` direct `Option<T>?` & `Result<T, E>?` lowering (`try_expr_direct_fast`), 0-block `Option`/`Result`/`Cell`/`UnsafeCell` intrinsics, branchless niche `Option` decode + `OP_ICMP + ZEXT + JMP` fusion, branchless 3-instruction checked `<[T]>::get`/`get_mut`, depth-independent `!needs_drop(T)` scalar `mem::replace`/`ptr::replace`/`ptr::write`, and dead `OP_GLOBALADDR`/`OP_FUNCADDR` DCE (delivering a dominant **`4 / 4` Axis-A clean sweep** over `-O3`-prebuilt `rustc`: `btree 138.4 vs 146.9 ms [0.94x]`, `vecsum 0.66–0.70x`, `fmt 0.62–0.63x`, `bench_compute 0.96–0.98x`, and **`1.00x` `regex` runtime parity with `-O3`-prebuilt `rustc`**!).
- **65k Lock-Free `SharedGoalCache` & Zero-Copy Solver Sharing (Waves 32–37):** Frozen `Tcx` + **65,536-slot 128-byte cache-line-aligned wait-free-read `SharedGoalCache`** (`OnceLock<Box<[Slot]>>`, bounded-spin `CLAIMED` write dedup, zero-alloc concrete root lookups, `0.0 ms` solver copies across check workers & lowering shards), `65k` write-once lock-free `FastInstCache` in `concorde-lower`, per-shard `FxScratch` collection pooling, `T::IS_ZST` compile-time dead-branch elision, dense `ScopeIndex` + `ASSOC_TY`/`ASSOC_CONST`-filtered `method_indices`, `body_traits` elimination & fast int/float/unescape literal parsing in `concorde-check`.
- **Zero-Fault `512 MiB` GPU Pipeline, `run_claimed` + NEON SHA-256 `CpuBackend` & Parallel Mach-O/Unwind/ICF (Waves 29–37):** Raised `BUFFERED_OUT_MAX` to `512 MiB` with parallel 1 MiB unified-memory zeroing, parallel `compact_live`, parallel `pack_image_into`, zero-intermediate-copy parallel `LC_SYMTAB` + single-allocation parallel `Image::blob`, lock-free 256-fn chunked `unwind::plan_with_far`, parallel `strip::fold_identical` without CSR overhead, `pool.run_claimed` work stealing across all `par_chunks` codegen passes, single-alloc `block_heads`, live-only `place_by_function`, and NEON-fused register-resident `sha256_hw` (`CpuBackend` `cg` down to `8.56 ms` while unpinned Cargo `build_script_build` runs default to `CONCORDE_CG=cpu` and release `concorde-gpu.lock` after `front`).
- **16-Core Pooled Front/Expand, NEON `group_end` & Zero-Malloc `pm/server` (Waves 29–37):** 16-core pooled `concorde-load` (`io_permits = 12`, zero reaper thread), lock-free `dfs.rs`, `ascii_fast_lex` + NEON `group_end` + overlapped builtin-derive lexing + parallel `pre_resolve_pm_syms`, 4–5x leaner parallel `Expander::reading_copy`, post-host `PageBuf` recycling restart & split-column `TokBufs::fit` in `concorde-front`, filtered shared-world Pass-2 host lowering (`pass2_skip_crates` skipping ~15k dead host-only roots) + adaptive `needs_o2_host`, panic-free zero-`catch_unwind` `pm/server` with `Ts` `Rc<Vec<Tree>>` recycling, `FAST` + stripped Cargo `build_script_build` defaults, and `raw_seen` Cargo graph dedup.

### Verified Benchmark Summary (Waves 35–37)

| Benchmark | Concorde Default `-O0` | Baseline (`rustc` prebuilt `-O3` `std` / `-Z build-std`) | Ratio / Notes |
|---|---|---|---|
| `hello_m3` Cold 21-Crate `std` (build) | **`181.1 ms`** idle (`170.1 ms` `--fast` min; `cg 3.61 ms`, `cg_cpu 8.56 ms`) | `64.7 ms` prebuilt-std | **`2.46 MiB`** default / **`1.96 MiB`** stripped (**FIRST SUB-2.00 MiB!**) |
| Axis A: `fmt` (runtime) | **`16.2–16.7 ms`** | `26.2–26.3 ms` (`rustc -O0` prebuilt-std) | **`0.62–0.63x`** (beats `-O3` prebuilt-std by `1.6x`!) |
| Axis A: `vecsum` (runtime) | **`108.9–112.4 ms`** | `161.3–164.5 ms` (`rustc -O0` prebuilt-std) | **`0.66–0.70x`** (30–34% faster than `-O3` prebuilt-std!) |
| Axis A: `bench_compute` (runtime) | **`50.9–54.4 ms`** | `55.4–56.5 ms` (`rustc -O0` prebuilt-std) | **`0.91–0.98x`** (beats `-O3` prebuilt-std!) |
| Axis A: `btree` (runtime) | **`138.4 ms`** | `146.9 ms` (`rustc -O0` prebuilt-std) | **`0.94x`** (**SUB-140ms — 6% FASTER than `-O3` prebuilt-std!**) |
| `hashbrown` (build / run / size) | `247–259 ms` / **`98.2–124.8 ms`** / **`2.52 MiB`** (`2.64 MB`) | `444–456 ms` / `239.7` (`build-std`), `162.0` (prebuilt) / `4.45 MiB` | **`0.52x` vs `build-std`**, **`0.77x` vs prebuilt**, **`-43.3%` size** |
| `indexmap` (build / run / size) | `247–255 ms` / **`107.8–122.7 ms`** / **`2.53 MiB`** (`2.65 MB`) | `516–526 ms` / `229.2` (`build-std`), `148.6` (prebuilt) / `4.49 MiB` | **`0.54x` vs `build-std`**, **`0.83x` vs prebuilt**, **`-43.8%` size** |
| `regex-syntax` (build / run / size) | `265–277 ms` / **`101.8 ms`** / **`4.23 MiB`** (`4.44 MB`) | `743–755 ms` / `188.8` (`build-std`), `75.3` (prebuilt) / `6.27 MiB` | **`0.54x` vs `build-std`** (`1.85x` faster run, **`-32.5%` size**) |
| `regex` (build / run / size) | `306–325 ms` (**`5.14x`**) / **`48.5–50.1 ms`** / **`6.92 MiB`** (`7.25 MB`) | `1,478–1,671 ms` / `71.3` (`build-std`), `50.0` (prebuilt) / `11.42 MiB` | **`0.70x` vs `build-std`**, **`1.00x` PARITY with `-O3` prebuilt! SUB-7 MiB!** |
| `p04_zerocopy` (proc-macro build) | **`1,061–1,111 ms`** | `2,538–2,654 ms` (`rustc`) | **`2.39x`** faster clean Cargo build |
| Bevy 0.20.1 `Probe A` / `Probe B` | **`2.298 s`** idle (`FINAL 0.867 s`) / **`2.603 s`** idle | 68 / 76 crates | **`5.80 MiB`** (`RUN 16.6 ms`) / **`8.48 MiB`** (`RUN 21.1 ms`) |
| Bevy 0.20.1 `Probe C1` (380 crates, 3D) | **`11.735 s`** idle (**`FINAL 5.969 s`**) | 380-crate full cold build | **`93.23 MiB`** default / **`62.97 MiB`** stripped, **`RUN 111.2 ms`** |
| Bevy 0.20.1 `Probe C2` (`DefaultPlugins`) | **`12.532 s`** idle (**`Logos 1,241.6 ms`**, **`cg 322.75 ms`**) | 380-crate `DefaultPlugins` | **`328.59 MiB`** default / **`223.78 MiB`** stripped (`-38 MiB` in 3 waves!) |
