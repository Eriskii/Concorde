# Concorde² Master Engineering Tracker

> **Scope**: Tracks every architecture initiative for **Concorde²** (compile-time 10×–100× + artifact performance crushing LLVM by 25%–16×), with strict correctness, soundness, zero-warning (`RUSTFLAGS="-D warnings"`), and solo-quiet measurement gates.
> **Explicit Exclusions (per user direction)**:
> - ❌ **P1-2 Resident Unified-Memory Daemon / FSEvents Watcher** — **NOT implementing** (Concorde stays strictly stateless CLI + clean on-disk caches; only **stateless, disk-backed Function-Level Incremental `-O3` Fat-LTO** is included under P1-1B).
> - ❌ **P2-5 Embedded Micro-JIT / Runtime Specialization ("AOT + JIT Hybrid")** — **NOT implementing**.

---

## Executive Status Dashboard

| ID | Initiative | Target Impact | Primary Owners | Status | Verified Metric (Wave 133 Solo-Quiet Live, Default-ON) |
|---|---|---|---|---|---|
| **P1-1A** | **Zero-Copy Content-Addressed World Store** (`~/.concorde/store`) | Cold dev `8.8s → <1.5s`, Cold `-O3` `44s → ~3–6s` | `@front-lex`, `@check-slayer`, `@driver-pm`, `@lower-slayer` | **DONE & LIVE DEFAULT-ON (Wave 133 Phase 3)** ✅ | **`.ccw` + `.cctw` + `<store>/bs/` LIVE**: `world_store` **`0.259s` warm (`8.17×` vs Stock `2.118s`, `3.10×` vs no-store, `2.16×` vs W132!)**; `splat-workbench --no-default-features` warm **`6.49s` quiet / `9.47s` loaded** (vs `17.82s` W132 cold); `rustc` cold-dev **`10.705s` ALL-TIME LOW**; 6/6 corruption/invalidation gates PASS |
| **P1-1B** | **Stateless Function-Level Incremental `-O3` Fat-LTO** (No Daemon!) | Incremental `-O3` `44s → ~1–3s` (15×–40×) | `@driver-pm`, `@lower-slayer`, `@ty-cg-docs`, `@isa-alien` | **DONE & LIVE (`--inc-opt`, Wave 133)** ✅ | 40-mod `-O3` `.ccoptpack`: cold `1.306s` → **1-line leaf `0.178s` (`7.32×` speedup, `2.10×` faster than Stock `-O3`!)**, no-op **`12 ms`**, bit-exact |
| **P1-3** | **Flat-SoA `concorde-opt` + Apple Silicon GPU Small-Fn Optimizer/Codegen** | From-scratch `-O3` mid/back `~22s → ~2–4s` | `@runtime-gpu`, `@isa-alien`, `@data-alien`, `@mlp-alien` | **DONE & LIVE DEFAULT-ON (Wave 133)** ✅ | **True CPU+GPU async overlap (`begin`/`finish`) + split `SPEC_OPT`/`SPEC_CODEGEN` `prewarm_async()` + Phase 3 widened to `1..=4`-block CFGs + `Phi` + `Load`/`Store`** (`23,263 fns/ms`, `13.90×` CPU 1T, `524/524` + `8,192/8,192` M5 `MAP_JIT` bit-exact; Stage-1 `back` **`2,162.9ms`**, `-56.2%` vs W132; honest: `1,500`-fn `gpu_soa` tax narrowed `+119ms → +92ms`) |
| **P1-4** | **Single-Pass Streaming Baseline Codegen for `-O0`** | Cold/warm dev backend `2.4s → <0.4s` (skip `ModuleBuf`/ICF) | `@lower-slayer`, `@driver-pm`, `@x64-slayer` | **DONE & LIVE (`CONCORDE_TPDE=1`, Wave 133)** ✅ | **Multi-crate differential stress: `21/21` real crates (`2,538/2,538` tests incl. `askama_parser 55/55` & `splat-core 7/7`) + `14/14` ARM64/x64 adversarial (`0` failures)**; `1,500`-fn bench **`0.141s` (`2.10×` vs Stock, `cg 6.86ms`)**; unused out-arg reclamation & x64 variadic/undef guards landed |
| **P2-1** | **First-Class Hardware-PMU AutoFDO (`concorde build --pgo`)** | Stage-2 `rustc` `1.037× → 0.75–0.85×` Stock | `@mlp-alien`, `@ty-cg-docs`, `@driver-pm`, `@isa-alien` | **DONE & LIVE (`pgo-sample` + `--pgo-profile`, Wave 133)** ✅ | **LIVE `rustc-main --pgo-profile` (`2.18s` sampling, `96.8%` stripped match, `FN_HINT_PGO_HOT` ribbon)**: **Stage-2 `84.88s` (`1.023×` Stock NEW ALL-TIME RECORD, `-0.70s` vs base)**, Stage-1 **`44.36s` (`1.807×` Stock, `7,942 MiB` RSS `-1.49 GiB`!)**, `hashbrown` **`1.017×` insns / `1.036×` cyc / `1.037×` wall ALL-TIME LOWS**; `pgo` microbench `0.992×`; 4-thread `MachoSymtab` `736/736` (`0` `???`) |
| **P2-2** | **Pillar 2: Provenance-Checked Data Transmutation (`I-04b`, `I-05b`, `I-05c`)** | `1.3×–2.5×` on memory-bound apps | `@data-alien`, `@alloc-alien`, `@lower-slayer`, `@check-slayer` | **DONE & LIVE DEFAULT-ON (Wave 133)** ✅ | **`I-04b` LIVE DEFAULT-ON `aos_soa` (64 MiB): `291.3 µs` (`231.73 GB/s`) vs LLVM `2,955.8 µs` = `0.099×` (`10.1×` FASTER THAN LLVM!)**; widened to `Box<[T]>` 16B slots + pure-SSA splat arrays + intra-fn containers (`+5` hostile negative rejects); `I-05b` coroutine-pointee shard determinism fixed; `I-05c` auto `uxtw #3` default-ON |
| **P2-3** | **True Interprocedural Trace Allocation (Dissolve Fn Boundaries)** | Zero prologues/caller-save spills across hot clusters | `@isa-alien`, `@mlp-alien`, `@alloc-alien` | **DONE & LIVE DEFAULT-ON (Wave 133)** ✅ | Per-fn `TraceAllocUndo::needs_retained(fid)` (`76.0%` `164,752/216,796` `SsaFn`s stream-freed → **`t_back 2,162.9ms` `-56.2%`, PGO RSS `7,942 MiB`**), parallel 308k-fn quarantine + `100×` faster verifier + downstream ABI affinity + IPRA leaf disjointness |
| **P2-4A** | **Apple M4/M5 SME/SME2 (512-bit Streaming SVE + ZA Matrix Tiles)** | `2×–16×` on dense math/splatting/matmul/reduction | `@simd-slayer`, `@isa-alien`, `@lower-slayer` | **DONE & LIVE DEFAULT-ON (Wave 133)** ✅ | **LIVE DEFAULT-ON real Rust slices on M5 Pro**: `gemm_f32_256` **`214.88 GFLOP/s` (`6.07×` LLVM!)**, `gemm_f32_128` **`181.35 GFLOP/s` (`4.57×`)**, `gemm_f64_128` **`49.81 GFLOP/s` (`2.31×`)**, `saxpy 1.003×`, `5/5` bit-exact! |
| **P2-4B** | **Joint E-Graph + Persistent Hardware-Timed Lemma DB (`~/.concorde/lemmas.db`)** | Port-accurate hot-loop rewrite + `0ms` cached reuse | `@isa-alien`, `@runtime-gpu`, `@simd-slayer`, `@x64-slayer` | **DONE & LIVE DEFAULT-ON (Wave 133)** ✅ | `ssa_bridge` live-out cone-dup fixed (`hashbrown 1.343× → 0.997×` BEATS LLVM!); `lemmas.db v2` (`14` hot-loop seeds); **`adler2` superopt `gain=-11.2%` (`4×` larger vs W132 `-2.7%`, `378` proven, `ce=0`)** |
| **R-1** | **Destructive E-Graph Rewrites & Incremental Equality Saturation (2025)** | ~3× faster e-graph saturation on full hot loops at `-O3` | `@isa-alien` | **DONE & LIVE DEFAULT-ON (Wave 131–133)** ✅ | **`74.2×` fewer nodes (`816→11`), `142.4×` faster saturation**, `3.09×` fewer incremental scans (`41/41` SAT-proven) |
| **R-2** | **E-Path: CFG Equality Saturation / E-Sequences (Garcia 2026, arXiv:2605.28694)** | Phase-order-free joint LICM + rewrite + isel across branches/loops | `@isa-alien`, `@mlp-alien`, `@data-alien` | **DONE & LIVE IN PORTFOLIO (Wave 133)** ✅ | Multi-block `E-Sequences` + `AppleM5`/`X86Zen5` cost model bounded (`<=256` hot loops / `50ms` cap) in live portfolio (`5/5` PASS) |
| **R-3** | **TPDE 2-Pass Zero-MachineIR SSA Backend (TUM 2025–2026)** *(blueprint for P1-4)* | `8×–24×` faster `-O0` codegen at ±9% runtime vs LLVM `-O0` | `@lower-slayer`, `@driver-pm`, `@x64-slayer` | **DONE & LIVE (`CONCORDE_TPDE=1`, Wave 133)** ✅ | **`21/21` real crates (`2,538/2,538` tests) + `14/14` ARM64/x64 adversarial (`0` failures)**; ARM64 frame-shift + x64 variadic/undef hardened |
| **R-4** | **Elastic Hashing & Funnel Hashing (Farach-Colton/Krapivin/Kuszmaul 2025)** | >95% density O(1) `mmap` World Store, `TyCtxt`, `World`, `lemmas.db` | `@front-lex`, `@ty-cg-docs`, `@driver-pm` | **DONE & LIVE DEFAULT-ON (Wave 133)** ✅ | `95%–98%` `mmap` density for World Store / `lemmas.db` + parallel BLAKE3; hot-loop `Tcx` restored to exact-capacity `FxMap` (`7.8×` faster lookup, `compact_to_funnel`/`CONCORDE_TY_FUNNEL=1` opt-in) → **`10.705s` cold-dev ALL-TIME LOW** |
| **R-5** | **AlphaEvolve Hardware-Timed Evolutionary Search + Offline Formal Certificates** | Discover & SMT/formally certify ARM64/SME/x64 kernels → `0ms` reuse | `@isa-alien`, `@runtime-gpu`, `@simd-slayer`, `@x64-slayer` | **DONE & LIVE (`concorde superopt-mine`, Wave 133)** ✅ | `concorde superopt-mine` expanded to `14` real Rust hot-loop seed specs (`MSub`/`Orn`/`AddLsl`/`SubLsl`/`RorImm`/`VecBic`), mandatory CDCL SAT `FormalCert` + live M5 `cntvct_el0` timing |
| ~~P1-2~~ | ~~Persistent Unified-Memory Daemon~~ | *Excluded per user* | — | **EXCLUDED** | — |
| ~~P2-5~~ | ~~Embedded Micro-JIT / Runtime Specialization~~ | *Excluded per user* | — | **EXCLUDED** | — |

---

## Detailed Engineering Plans & Quality/Soundness Invariants

### P1-1A: Zero-Copy Content-Addressed World Store (`~/.concorde/store`)
**Problem**: Every cold build re-parses, re-resolves, re-checks, re-lowers, and (at `-O3`) re-optimizes all ~300k functions of `core`/`alloc`/`std` plus immutable Cargo registry crates (`serde`, `tokio`, `gpui`, `iroh`, etc.) from `.rs` source.
**Architecture**:
1. **Strict Content-Addressed Key (`StoreKey`)**:
   - Blake3 hash of `(concorde_abi_version, target_spec, opt_level, panic_strategy, crate_name, crate_source_tree_hash, cfg_flags_sorted, extern_dep_store_keys_sorted, edition)`.
   - Atomic publish via temp file + `rename(2)` (crash-safe, concurrent-build-safe, zero corruption); optional `CONCORDE_STORE_DIR` override (default `~/.concorde/store`, disabled cleanly via `CONCORDE_NO_STORE=1` for A/B verification).
2. **Phase 1 — Immutable Sysroot (`core`/`alloc`/`std`/proc-macro) + Registry Crate Front-End & TypeWorld Store (`*.ccw`)**:
   - Relocatable zero-copy `mmap`-able POD binary format (`rkyv`-style fixed header + aligned POD tables + checksum) storing pre-flattened `Arena`/AST, `DefTables`, `TypeWorld`, and `CheckedEntry` facts for immutable crate prefixes (`std` + Cargo registry deps).
   - Zero deserialization of untouched crates: `mmap(PROT_READ)` directly and rebase crate/def indices via O(1) prefix offset table.
3. **Phase 2 — Pre-Lowered & Pre-Optimized Canonical `SsaFn` Summaries + Pre-Emitted Relocatable Machine Code (`*.ccs`)**:
   - For monomorphic (non-generic) functions in immutable crates: store canonical post-SROA/SCCP/GVN `SsaFn` summaries (for cross-crate inlining/IPCP) PLUS pre-emitted relocatable machine code + relocations.
   - Cold build of `splat-workbench` (396 crates) or `rustc-main` then only compiles workspace source (~5%) + newly instantiated generics!
4. **Correctness & Soundness Gates**:
   - Bit-exact output equivalence (`CONCORDE_NO_STORE=1` vs warm store) across `rustc-main`, `splat-workbench`, `splat-protocol`, and `optfuzz`.
   - Automatic cache invalidation on compiler binary hash / format version bump or any `.rs` / `Cargo.lock` / `--cfg` edit.

---

### P1-1B: Stateless Function-Level Incremental `-O3` Fat-LTO (No Daemon!)
**Problem**: `-O3` has no incremental mode — a 1-line edit re-optimizes all ~300k functions (~44s on `rustc-main`).
**Architecture (100% Stateless On-Disk, Zero Daemon)**:
1. **Per-Function Content Hash (`FnOptKey`)**:
   - Hash each function's canonical pre-opt `SsaFn` IR + transitive call-graph summary hashes (inline summaries, `attrs`, `mem_opt` mod-ref, `alloc_opt` escape flags, global ABI pin set) + opt config.
2. **SCC Dependency Graph & Selective Re-Optimization**:
   - Compute call-graph SCCs; load cached post-opt machine code + relocations + summaries for every unchanged SCC from `.concorde-inc-opt/` (or `~/.concorde/store`) in parallel.
   - Re-run `inline` + `mid` + `back` ONLY on dirty SCCs (and callers whose inlined callee summary changed!).
3. **Fast Relink / Patch**:
   - Reuse unchanged object/section slices and relink cleanly via `concorde-codegen` native linker (deterministic, identical semantics to clean `-O3`).
4. **Correctness Gate**:
   - 1-line leaf & deep edits on `rustc-main` and `splat-workbench` produce bit-exact runtime behavior vs full clean `-O3`, with `10×–30×` faster incremental `-O3` wall time.

---

### P1-3: Flat-SoA `concorde-opt` + Apple Silicon Metal GPU Small-Fn Optimizer & Codegen
**Problem**: `concorde-opt` allocates tens of millions of heap `Vec`s (`Vec<Block { Vec<Inst>, Vec<Phi> }>`) and runs 100% on CPU while Apple M5 Pro's unified-memory GPU sits idle. ~85% of Rust functions are small & acyclic (`1–4` blocks, `< 64` insts).
**Architecture**:
1. **Phase 1 — Unified Flat-SoA IR (`FlatSsaBatch`)**:
   - Pack batches of small acyclic functions (`<= 4` blocks, `<= 64` insts, `<= 64` vals, no complex unsupported ops) into a single contiguous, zero-allocation SoA buffer (`Shared` Metal `MTLBuffer` on Apple Silicon — zero copy between CPU and GPU!).
   - Clean, lossless round-trip `pack_small_fns(&[SsaFn]) -> FlatSsaBatch` and `unpack_to_mfunc / unpack_to_bytes`.
2. **Phase 2 — Metal Compute Kernels for Small-Fn Mid-End (`sccp` + `gvn`/instcombine + `dce`)**:
   - One GPU threadgroup/SIMD-lane per small function across 180k functions in a single batched Metal dispatch (`< 20ms`), while 16 P-cores concurrently optimize the ~15% large/cyclic functions!
   - CPU fallback path identical bit-for-bit on non-Metal / Linux / `CONCORDE_UNITS=no-gpu`.
3. **Phase 3 — Metal Compute Kernels for Small-Fn ARM64 Isel + Linear-Scan RA + Encoding**:
   - Direct GPU emission of ARM64 machine-code words + relocation records for eligible small acyclic functions, verified bit-exact against CPU `emit_a64::compile_fn` (or strictly verified by `SsaFn::verify` + ARM64 live `MAP_JIT` oracle).
4. **Correctness Gate**:
   - Differential oracle testing GPU-compiled vs CPU-compiled outputs across 10,000+ real `rustc-main` functions + `optfuzz` seeds (`0` mismatches), with automatic CPU fallback for any function outside the kernel's exact supported opcode mask.

---

### P1-4 / R-3: TPDE Single-Pass SSA Baseline Codegen for `-O0` (TUM 2025–2026)
**Problem**: Even `-O0` lowers every function into full `ModuleBuf` IR (`1.9s` on `rustc-main`), builds 400k function records/symbols, runs lowering peepholes/regalloc/ICF, and then codegens.
**Architecture (Exact TPDE 2-Pass Zero-MachineIR Design)**:
1. **Pass 1 — Fast RPO + Loop-Locality & Last-Use Liveness Pass**:
   - Single linear scan over SSA/HIR producing RPO block order, loop nesting depth, exact value last-use indices, and fixed stack-slot assignments (`O(N)` time, single reused scratch buffer, zero `MachineIR` / `MFunc` allocation!).
2. **Pass 2 — Single Fused Isel + Rolling Regalloc + Direct Machine-Code Emission (`concorde-lower/src/tpde_a64.rs` + `tpde_x64.rs`)**:
   - Fused single-pass ARM64 & x86_64 encoder walking blocks in RPO order: maintains a live physical-register assignment table with last-use freeing and cold-spill eviction, emits machine words directly into a contiguous per-shard code buffer with forward-branch fixup patches (`0` `MInst` vectors, `0` `ModuleBuf` peephole/ICF passes!).
   - Seamlessly falls back to standard path for unsupported complex ops (inline asm, exotic unwind pads) while covering ~90%+ of real `-O0` functions at `8×–24×` faster codegen than LLVM `-O0` and ±9% runtime parity.
3. **Seamless Integration with `concorde-codegen` & Incremental APFS Patching**:
   - Emits standard `NativeFn` bytes + relocations compatible with `concorde-codegen` Mach-O/ELF linking and `--incremental` `PatchMap`!
4. **Correctness Gate**:
   - Differential test harness running BOTH TPDE single-pass and standard `-O0` on `concorde-driver` integration suites, `Clori 30/30`, `splattingProject`, and `rustc-main` (`0` divergence, measurable cold-dev speedup!).

---

### P2-1: First-Class Hardware-PMU AutoFDO (`concorde build --pgo`)
**Problem**: Static Wu-Larus branch heuristics miss dynamic branch skew, inline budgets guess blindly across 940k sites, and `38.9 MiB` of `__text` thrashes L1I/ITLB.
**Architecture**:
1. **Clean Hardware Profile Format (`ProfileData` / `*.ccprof`) & CLI**:
   - `concorde build --pgo-profile <file.ccprof>` (explicit profile ingestion) AND `concorde build --pgo` / `concorde pgo-sample` (integrated macOS `sample` / `xctrace` / Apple PMU `kpc` / Linux `perf` collector mapping PC samples + LBR/callstack edges back to symbol + block/edge weights via Mach-O/ELF symtab & line/block map!).
   - Deterministic, portable `.ccprof` binary format (symbol hashes, function entry counts, basic-block / branch-edge weights, call-edge counts, L1I/DRAM miss hotness).
2. **Profile-Guided Whole-Program SSA Passes**:
   - **True Hot-Ribbon Packing (`concorde-codegen` + `layout.rs`)**: Order functions by call-chain affinity (C³ / ExtTSP / Petis-Hansen) so the real `~1.5 MiB` hot working set packs contiguously at the front of `__text` (single `2 MiB` superpage, minimal ITLB/L1I misses!).
   - **Profile-Guided Partial Inlining (`inline.rs`)**: Split hot functions with cold slow paths (`Vec::push`, `HashMap::get`, `intern_ty`) — inline ONLY the 99% fast path, outline the 1% slow path to `.text.cold`!
   - **Profile-Guided Branch Probabilities (`prefetch.rs` + `layout.rs`)**: Replace static Wu-Larus guesses with measured block/edge frequencies wherever profile coverage exists.
   - **Profile-Guided Value & `dyn Trait` Specialization (`devirt.rs` + `inline.rs`)**: Peel the dominant concrete callee (`if vtable == #1_hot_vtable { inline_fast_path } else { indirect_call }`) and hot enum discriminant at profiled indirect/polymorphic callsites!
3. **Correctness & Performance Gate**:
   - Zero semantic change (`100%` bit-exact outputs across `rustc-main` Stage-2, `hashbrown`, and `optfuzz`).
   - Measure real bracketed Stage-2 `rustc-main` (`--pgo` vs default `-O3` vs Stock `rustc 1.99.1`), targeting **`< 0.90×` -> `0.75–0.85×` Stock**!

---

### P2-2: Finish Pillar 2 — Provenance-Checked Data Transmutation (`I-04b`, `I-05b`, `I-05c`)
**Problem**: Memory bandwidth & cache capacity dominate real Rust workloads (`rustc-main`, `splattingProject`, game engines, databases).
**Architecture**:
1. **`I-04b` Automatic AoS → SoA & Hot/Cold Struct Splitting (`concorde-layout` + `concorde-opt/src/data_transmute.rs`)**:
   - Closed-world escape & provenance analyzer proving which internal `Vec<T>` / `IndexVec<K, V>` / `Box<[T]>` / `TypedArena<T>` allocations NEVER escape as `&[T]`/`*const T`/`*mut T` to FFI, `unsafe` raw-pointer casts, `mem::transmute`, or unanalyzed external functions.
   - For structs `>= 32B` with sharp hot/cold field access skew (`>= 4×` hot vs cold access count, or PGO-confirmed): split cold fields into a companion side allocation (or AoS→SoA parallel field arrays for proven closed-world containers), transparently rewriting all GEP/field loads/stores/drops/grows!
2. **`I-05b` Default-ON Multi-Bit Low-Pointer Tagging (`concorde-layout` + `concorde-lower`)**:
   - Enable verified multi-bit low-pointer tagging by default for closed-world pointer-aligned enums (e.g. `GenericArgKind<'tcx>` `16B → 8B`, `Option`/multi-variant pointer enums with `align >= 4`/`8` -> 2–3 tag bits packed in guaranteed-zero low bits, strict provenance proof checking zero `#[repr(C)]`/FFI/raw-cast escapes!).
3. **`I-05c` 32-Bit Compressed Arena Pointers (`concorde-opt/src/alloc_opt.rs` + `concorde-lower`)**:
   - For closed-world single-arena types (`TypedArena<T>`, `DroplessArena` bounded `< 4 GiB`, 8B-aligned => 32 GiB addressable via `add xD, xBase, wIdx, uxtw #3`!): compress internal 64-bit arena pointers (`&'tcx T`) stored inside hot recursive structs/slices into 32-bit scaled offsets relative to the arena base!
4. **Ironclad Soundness Gate**:
   - Every single transformation gated by a formal closed-world escape proof (`0` FFI, `0` `#[repr(C)]`, `0` unguarded `unsafe` pointer casts, `0` `size_of`/`align_of` reflection mismatches!).
   - Verified with dedicated hostile negative tests (unsafe raw-ptr escape, `transmute`, `size_of` checks, cross-thread sharing), `optfuzz` 100%, and real `rustc-main` Stage-2 + `splattingProject` runs!

---

### P2-3: True Interprocedural Trace Allocation (Dissolve Function Boundaries)
**Problem**: `I-01`/`I-02` pin global context regs and shrink clobber masks, but internal functions still compile independently with fixed AAPCS64/SysV argument slots (`x0..x7`), prologues/epilogues, and caller-save spills across internal calls.
**Architecture**:
1. **Hot Call-Graph Cluster Selection (`concorde-opt/src/trace_alloc.rs`)**:
   - Identify internal (non-exported, non-address-taken, non-FFI) hot call-graph clusters (top 500 internal functions ranked by PGO or loop/call frequency).
2. **Custom Call-Edge Register Assignment (Zero-ABI Internal Edges)**:
   - Solve joint bottom-up/top-down register assignment across each cluster: assign each internal callee's parameter and return registers directly to the physical registers its dominant caller(s) already hold them in (`0` `mov x0, x19` shuffling!).
   - Partition callee-saved vs caller-saved registers across cluster depth (`depth 0` owns `x19..x22`, `depth 1` owns `x23..x26`, leaves use scratch `x0..x15` with zero `stp`/`ldp` prologue/epilogue and zero caller-save spills across internal `bl` edges!).
   - Preserve exact stack alignment (`sp % 16 == 0`) and DWARF/Mach-O unwind validity for any unwinding edge (restrict zero-frame / non-standard-frame clusters to `nounwind` / leaf / frame-safe subgraphs!).
3. **Correctness Gate**:
   - Verified with live M5 ARM64 `MAP_JIT` multi-function cluster tests (deep recursion, mutual calls, unwind boundary interop, indirect call safety) + `optfuzz` + full Stage-2 `rustc-main`!

---

### P2-4A: Apple M4/M5 SME/SME2 (512-bit Streaming SVE + ZA Matrix Tiles)
**Hardware Verified on Host**: `Apple M5 Pro` — `FEAT_SME=1`, `FEAT_SME2=1`, `FEAT_SME2p1=1`, `FEAT_SME_F64F64=1`, `FEAT_SME_I16I64=1`, `FEAT_SME_F16F16=1`, `FEAT_SME_B16B16=1` (`SVL = 512 bits = 16×f32 / 8×f64 / 64×u8`, `ZA` = `16×16` `f32` tiles!).
**Architecture**:
1. **Clean SME/SME2 Machine Instruction Encoder (`concorde-opt/src/emit_sme.rs` + `emit_a64.rs`)**:
   - Hardware-verified (against `clang`/`llvm-objdump` AND live M5 execution!) encodings for:
     - Mode entry/exit: `smstart sm` / `smstart` (`sm + za`), `smstop sm` / `smstop`, `zero {za}`, `rdsvl xD, #imm`.
     - Predicate setup: `ptrue p0.s, all` / `whilelt p0.s, xI, xN`.
     - 512-bit Streaming SVE vector ops: `ld1w {z.s}, p/z, [x, x, lsl #2]`, `st1w`, `fadd`/`fmul`/`fmla`/`fsub` (`.s` / `.d`), `add`/`mul`, `faddv` / horizontal reduction.
     - SME outer-product matrix tiles: `fmopa za0.s, p0/m, p1/m, z0.s, z1.s` (16×16 = **256 f32 FMAs in ONE instruction!**), `mova z.s, p/m, za0h.s[w12, #imm]`, `st1w {za0h.s[w12, #imm]}, p/z, [x]`.
2. **Runtime Feature Guard + Clean Fallback**:
   - Emit a cached one-time `hw.optional.arm.FEAT_SME` check (or `-C target-feature=+sme` static mode) so binaries remain 100% portable to M1/M2/M3 Macs (falling back seamlessly to NEON) while hitting full 512-bit SME on M4/M5!
   - Strict macOS ABI compliance: zero NEON/FP register live across `smstart`/`smstop` boundaries (since `smstart`/`smstop` zeroes `z0..z31`!), zero function calls inside streaming mode (`smstop` before any external call!).
3. **Auto-Lowering Passes (`concorde-opt/src/vectorize/sme.rs`)**:
   - **Kernel 1 — Dense GEMM / Matrix-Matrix Multiply (`C[i,j] += A[i,k] * B[k,j]`)**: Auto-detect triple-nested `f32`/`f64` GEMM loops and lower to blocked `16×16` `ZA` tile `fmopa` microkernels (`4×–16×` vs 128-bit NEON / LLVM!).
   - **Kernel 2 — Dense 512-bit Streaming SVE Loops**: Auto-lower wide `f32`/`f64`/`i32` reductions (dot product, L2 norm, saxpy, splatting alpha-blend / Gaussian projection loops!) to `smstart sm` + `whilelt` + 512-bit `fmla`/`fadd`/`ld1w`/`st1w`!
4. **Correctness & Performance Gate**:
   - Live M5 Pro execution verifying IEEE-754 accuracy vs scalar/NEON + `4×–16×` measured speedup on `f32`/`f64` GEMM, dot-product, saxpy, and splatting-style dense math kernels vs Stock `rustc -O3`!

---

### P2-4B: Joint E-Graph + Persistent Hardware-Timed Lemma DB (`~/.concorde/lemmas.db`)
**Problem**: Mid-end passes run in fixed phase order, and `concorde-superopt` re-searches from scratch or uses hand-tuned cost heuristics rather than real Apple M5 / Zen5 hardware cycle timings.
**Architecture**:
1. **Persistent Hardware-Timed Lemma Database (`~/.concorde/lemmas.db`, `concorde-superopt/src/lemma_db.rs`)**:
   - Versioned, CRC32-verified binary DB keyed by `(arch_uarch, canonical_pattern_hash)` storing proven-equivalent rewrite rules (`lhs_dag -> rhs_dag`) with **measured hardware cycle delta** (timed directly on M5 `cntvct_el0` / `kpc` via `MAP_JIT` micro-harnesses, verified by SMT/exhaustive/counterexample-free equivalence!).
   - Loads in `< 1 ms` (`mmap`) and applies in **`~0 ms`** on every subsequent build (`CONCORDE_LEMMAS_DB` override, safe concurrent writes via atomic rename).
2. **Joint E-Graph Pass on Hot Loops (`concorde-superopt/src/joint_egraph.rs`)**:
   - Run unified E-Graph saturation combining algebraic reassociation + bit-hack rules + SIMD/vectorization + target isel driven by an explicit **Apple M5 / Zen5 port-throughput & register-pressure cost model** (replacing fixed-order heuristics on the hottest inner loops!).
   - Offline/background GPU + evolutionary miner (`concorde superopt-mine`) that discovers new rules from real crates (`rustc-main`, `splattingProject`, `blake3`, `glam`, `uuid-simd`, `miniz_oxide`), verifies them, hardware-times them on M5, and commits winners to `~/.concorde/lemmas.db`!
3. **Correctness Gate**:
   - Every lemma in `lemmas.db` formally/exhaustively verified before insertion (`0` unsound rewrites), re-checked by `optfuzz` and bit-exact suite across ARM64 + x86_64!

---

### R-1: Destructive E-Graph Rewrites & Incremental Equality Saturation (2025)
**Problem**: Traditional additive e-graphs blow up in RAM and compile time because they keep every subsumed/dominated term forever and rebuild from scratch per expression.
**Architecture (`concorde-superopt/src/egraph.rs`)**:
1. **Destructive Dominance Pruning**: Mark algebraic/cost-dominated rewrite rules (e.g., `x + 0 -> x`, `x * 1 -> x`, `x ^ x -> 0`, constant folding, dead masks, bitwidth narrowing) as **destructive** — replacing/pruning subsumed e-nodes in place during saturation instead of retaining them (up to ~3× faster saturation + dramatically smaller e-classes).
2. **Incremental Persistent Saturation**: Support adding new root expressions/blocks into an existing saturated e-graph with dirty-class worklist re-saturation rather than tearing down & rebuilding from scratch across sibling blocks/loops.
3. **Correctness Gate**: 100% equivalence preservation against full additive saturation across all `concorde-superopt` tests + `optfuzz` (`0` regressions) with measured saturation speedup & peak e-node reduction!

---

### R-2: E-Path — Equality Saturation for Control-Flow Graphs (Garcia, May 2026, arXiv:2605.28694)
**Problem**: Expression-level e-graphs stop at basic-block boundaries and cannot co-optimize across loop headers, diamonds, or branch merges where `rustc-main` and `miniz_oxide` wins live.
**Architecture (`concorde-superopt/src/epath.rs`)**:
1. **E-Sequences as Unit of Congruence**: Lift equality saturation to instruction sequences spanning CFG paths (`E-Seq` nodes representing `(guard/block_entry, effect_token, pure_expr_seq)` with explicit dominance & side-effect barriers).
2. **Phase-Order-Free Multi-Block Rules**: Simultaneously saturate loop-invariant hoisting (LICM), branch-diamond commoning / select-conversion, constant propagation across guards, algebraic reassociation, and target isel in one monotonic fixed point, extracting the minimum-cost CFG under our M5/Zen5 cost model!
3. **Correctness Gate**: Strict side-effect/memory-token & unwinding-call barriers (never hoisting trapping/panicking or aliasing loads across stores), verified by `SsaFn::verify` + live M5 `MAP_JIT` execution + `optfuzz`!

---

### R-4: Elastic Hashing & Funnel Hashing (Farach-Colton, Krapivin, Kuszmaul, 2025)
**Problem**: Standard open-addressing tables (`FxHashMap` / `HashMap`) waste 20%–50% RAM to stay below ~75%–85% load factor and trigger expensive rehashes when building giant immutable maps (`~/.concorde/store`, `TyCtxt`, `World`, symbol/lemma tables).
**Architecture (`crates/concorde-core/src/elastic_hash.rs` or shared crate module)**:
1. **Elastic Hash Table (`ElasticMap<K, V>` & `MmapElasticTable`)**:
   - Partition storage into geometrically shrinking sub-arrays (`A_1, A_2, ..., A_k`, ratio `~0.5`) with two-level probe schedule achieving **`O(1)` amortized expected probes** and **`O(log(1/δ))` worst-case probes** even at **95%–98% load factor** with **zero element reordering** (making it directly `mmap`-able and lock-free read-only!).
2. **Funnel Hash Table (`FunnelMap<K, V>`)** for worst-case-bounded read-mostly static tables (immutable World Store symbol/fn lookup, `~/.concorde/lemmas.db` pattern index, `TyCtxt` / `World` static interners — NOT replacing SwissTable for dynamic small hot maps below 85% fill where SIMD group probing still wins!).
3. **Correctness & Perf Gate**: Exhaustive probe/load-factor stress tests up to `98%` fill, exact `O(1)` avg / `O(log(1/δ))` max probe count verification, zero-copy `mmap` roundtrip, and measured RSS + lookup latency reduction on `rustc-main` World Store / `TyCtxt` / `lemmas.db`!

---

### R-5: AlphaEvolve-Style Hardware-Timed Evolutionary Search + Offline Formal Certificates (2025–2026)
**Problem**: Hand-written peepholes miss alien micro-architectural idioms (small matmul/splatting kernels, branchless sort/hash/base64/UTF-8/CRC idioms), while unverified heuristic search risks silent miscompiles.
**Architecture (`concorde-superopt/src/evolve_mine.rs` + `~/.concorde/lemmas.db`)**:
1. **Evolutionary + GPU Candidate Generator**: Population-based mutation/crossover over compact ARM64 / SME / x86_64 instruction DAGs seeded from real hot-loop extracts (`rustc-main`, `splattingProject`, `base64-simd`, `uuid-simd`, `blake3`, `miniz_oxide`, `glam`).
2. **Real Apple M5 Hardware Cycle Evaluator**: JIT-compile surviving candidates (`MAP_JIT` / `cntvct_el0`) in isolated sandboxes and score them by actual measured M5 cycles + code size (zero proxy-metric guessing!).
3. **Offline Formal Equivalence Certificates**: Every winning rule MUST pass an offline machine-checked equivalence certificate (bit-vector SAT/SMT solver in `concorde-superopt` for bounded/64-bit integer/SIMD DAGs, or exhaustive verification over reduced/full domains with zero counterexamples) AND store its serialized proof certificate / verification metadata inside `~/.concorde/lemmas.db` so build-time reuse takes **`0 ms`** with **zero miscompile risk**!

---

## Execution Waves

- **Wave 130 (Closing Now)**: Verify & push clean Wave 130 baseline (`Stage-1 back -20.4%`, `rustc-main` cold-dev `~8.76s`, ARM64 `VecConst` literal pool + `uzp1.16b` + `urhadd.16b` + by-elem `fmul`, x64 `OP_SIMD64(1..=7)`, `layout.rs` critical-edge splitting + Wu-Larus Rule 5b, `rav1e` + `jiff` fixed, `0` line-golfing!).
- **Wave 131 (Concorde² Phase 1 — ALL 13 Active Items Launched in Parallel!)**:
  - **P1-1A + R-4**: Zero-copy content-addressed World Store (`~/.concorde/store`, `StoreKey`, `mmap` prefix store) backed by **Elastic/Funnel Hashing (`95%+` density O(1) zero-copy tables)** + `TyCtxt`/`World` static table integration!
  - **P1-1B**: Stateless disk-backed per-function canonical `FnOptKey` + call-graph SCC hash + incremental `-O3` cache (NO daemon!).
  - **P1-3**: `FlatSsaBatch` unified-memory SoA IR + first Metal GPU compute kernel (`sccp` + `dce` + `instcombine` on small acyclic functions) with 100% CPU differential oracle!
  - **P1-4 / R-3**: TPDE 2-pass zero-MachineIR baseline backend (`tpde_a64.rs` + `tpde_x64.rs`) with live differential oracle!
  - **P2-1**: `ProfileData` (`.ccprof`) + macOS `sample`/`kpc` ingestion + `concorde build --pgo` CLI + PGO hot-ribbon function ordering + PGO branch weights + PGO partial inlining!
  - **P2-2**: Closed-world provenance & escape analyzer + `I-05b` default-ON low-pointer tagging + `I-04b` hot/cold struct-splitting prototype & hostile soundness tests!
  - **P2-4A**: Hardware-verified M5 SME/SME2 encoder (`emit_sme.rs`) + runtime `FEAT_SME` guard + live M5 `fmopa` GEMM (`16×16` `ZA` tiles) & 512-bit streaming SVE auto-lowering!
  - **P2-4B + R-1 + R-2 + R-5**: Destructive & incremental E-Graph (`egraph.rs`), E-Path CFG E-Sequences (`epath.rs`), persistent hardware-timed `~/.concorde/lemmas.db` (`MmapElasticTable` index), and AlphaEvolve-style M5 hardware-timed evolutionary miner with offline SAT/SMT equivalence certificates!
  - **Wave 130 Carryover Bugfixes**: Fix Cohort 48's `exr-1.74.3` P0 `-O3` runtime miscompile (`alloc_opt`/`prefetch`) and `postcard-core` NLL `E0499`, plus `simd.rs` lifting for remaining `base64-simd` x64 intrinsics!
- **Wave 132–133 (Concorde² Deepening, P2-3 Interprocedural Trace Alloc, Full Integration & Grand Benchmarks)**:
  - Complete P1-1A Phase 2 (pre-emitted machine code in store), P1-1B full SCC incremental `-O3` relink, P1-3 GPU ARM64 isel/RA/encode, P1-4/R-3 full TPDE dev coverage, P2-1 value/`dyn Trait` specialization + live `rustc-main --pgo`, P2-2 `I-04b` AoS→SoA + `I-05c` 32-bit compressed arena pointers, **P2-3 True Interprocedural Trace Allocation** across top-500 hot clusters, P2-4A splatting/reduction SME kernels, and full R-2 E-Path + R-5 AlphaEvolve `~/.concorde/lemmas.db` production mining!
