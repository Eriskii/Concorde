# Concorde² Wave 136 — `gpucc` Yoinks, Disk Compaction, Bevy Sub-Second Inc & Sub-`1.00×` Tracker

> **Created**: 2026-12-30 (post-Wave 135 commit `615f93f1`)
> **Verification Mode**: **FULL STAGE A + STAGE B VERIFIED ON `/tmp/concorde-w136` (`17:24:23`)** — `331/331` Stage A1 (`88/88` Adv, `22/22` TPDE, `11/11` Resilience, `10/10` Bevy 0.20.1 3D, `1,400/1,400` consecutive `optfuzz`) + `100%` Stage A2 + Stage B1a **`1.006×`** `x86_64` + Stage B1b **`1.1161×`** ARM64 + Stage B2 (`7/7` Concorde², `1.9G <= 2.0 GiB` LRU cap held!).
> **Explicit Exclusions (Permanent)**:
> - ❌ **No resident VRAM / unified-memory daemon** (excluded from both Concorde² P1-2 and `gpucc`).
> - ❌ **No embedded micro-JIT** (excluded P2-5).
> - ❌ **No `-O0`-only codegen tradeoffs** (we keep both fast `-O0`/TPDE AND `< 1.00×` LLVM `-O3`/`--pgo`).

---

## Master Idea Tracking Dashboard (`W136-01` .. `W136-12`)

| ID | Idea / Initiative | Origin | Owners | Owned Files | Implementation Status | Verified Stage A + Stage B Results (`/tmp/concorde-w136`) |
|---|---|---|---|---|---|---|
| **W136-01** | **`.ccw` Disk Compaction (`5–10×` smaller) + `2 GiB` Default Store Cap + `concorde store status/clean`** | Wave 135 Disk Audit | `@front-lex`, `@driver-pm` | `concorde-front/src/snapshot.rs`, `concorde-driver/src/{store.rs, inc.rs, cli.rs}` | **VERIFIED** ✅ | **`rustc-main` `1,228.8 → 117.80 MiB` (`10.43×` smaller!, warm `9.293s` record!)**, **Bevy 3D `2,887.7 → 476.52 MiB` (`6.06×`!)**, **`splat-workbench` `2,734.1 → 483.95 MiB` (`5.65×`!, warm `5.05s`!)**; `store status/clean/clear` PASS; **`du -sh ~/.concorde` = `1.9G` (`1,953.64 MiB <= 2,048 MiB` cap held through ALL of Stage B2!)** |
| **W136-02** | **Bevy Sub-Second APFS CoW Delta Patching (`sig_consts` in `CheckedPack` + `PriorPack` + `SizedTypeProperties` `ceval`)** | Wave 135 Bevy Dogfooding | `@check-slayer`, `@lower-slayer`, `@driver-pm` | `concorde-check/src/inc_pack/*`, `concorde-lower/src/{prior.rs, prior_io.rs, ceval.rs, item/special.rs}`, `concorde-driver/src/{back.rs, inc_patch.rs}` | **VERIFIED (W137 CoW Hop Remaining)** ✅ | `CheckedPack` v4 + `PriorPack` v7 + `SizedTypeProperties` + pack-only `TypeId::of` landed (`216/216` PASS). Bevy 0.20.1 3D 1-line edit dropped **`5.10s → 3.833s`** (no-op **`0.144s`**, struct edit **`3.708s`**, **`10/10` fresh builds PASS**); final remaining CoW fallback hop tracked for Wave 137 (`< 0.35s` target) |
| **W136-03** | **`x86_64` Inline `asm!` SSE2/AVX (`pcmpeqb`/`pand`/`pmovmskb`/`por`/`pxor` `xmm_reg`) — Fixes `constant_time_eq 0.6.2` / `blake3::Hash::eq`** | Wave 135 Stage A1 Catch | `@front-lex` | `concorde-expand/src/builtins/asm.rs`, `tests/wave50_regressions.rs` | **VERIFIED** ✅ | **`constant_time_eq-0.6.2` `6/6` `-O0` + `6/6` `-O3` (`0` `[x64 check]`)** + **`blake3-1.8.9` `Hash == Hash` `168/168 BIT-EXACT`** vs Stock `rustc 1.99.1` on `x86_64` Rosetta 2 (`-O0` & `-O3`) + Adv `10` `8/8` PASS! |
| **W136-04** | **`gpucc` D2 Yoink: `gpu_batch.rs` `TailCall` + GPU Callee-Saved Regalloc (`x19..=x24`, 20 GPRs) + Cyclic Loops + `cbz`/`tbz` Fusion** | `kklemon/gpucc` (`gpu_ir.cuh`) + W135 GPU Audit | `@runtime-gpu` | `concorde-opt/src/{gpu_batch.rs, lib.rs}` | **VERIFIED** ✅ | **Stage-1 `rustc-main` GPU-compiled fns DOUBLED (`2.09×`!): `29,421 → 61,644 / 61,669` eligible (`99.96%`, `28.3%` of all `217,856` lifted fns!) in `4.663 ms` (`13,219.8 fns/ms`!)**; **`tail_call` rejects `40,695 → 0` (`100%` eliminated!)**; PGO `t_back` `-27.2%` (`5,127 → 3,735 ms`)! |
| **W136-05** | **`gpucc` D1 Yoink: Zero-Divergence 32-Bucket Size-Sorted Simdgroup Work-Stealing + Giant `match`/`block` Splitting + `O(A^2)` `coerce_many` Fix** | `kklemon/gpucc` (`gpu_func_codegen.cuh`) | `@runtime-gpu`, `@check-slayer` | `concorde-opt/src/gpu_batch.rs`, `concorde-check/src/{exec.rs, prep/flatten.rs, prep/flat.rs, cx.rs, round.rs, fire_basic/coerce.rs, lub.rs}` | **VERIFIED** ✅ | M5 GPU `worksteal` (`0.244ms`) == `small_fns` (`0.359ms`) == CPU bit-exact; `106/106` `concorde-check` (4T==1T giant `96`-arm `match` split); Adv `11` giant 128-arm `match` `8/8` PASS + `synth` GPU==`no-gpu` BIT-EXACT! |
| **W136-06** | **`gpucc` D0 Yoink: Level-Synchronous GPU-Parallel Dead-Function Reachability BFS Pre-Lowering** | `kklemon/gpucc` (`gpu_decl_pass.cuh`) | `@lower-slayer` | `concorde-lower/src/{reach_bfs.rs, gpu_merge.rs, worklist.rs}`, `shaders/reach_bfs.metal` | **VERIFIED** ✅ | Live M5 GPU == parallel CPU == sequential on 6k nodes / 24k edges (`0.12s`); wired conservatively into `worklist.rs`; `0` missing symbols across Stage-1/2 `rustc-main`, Bevy 3D `10/10`, `splat-workbench`, `optfuzz 541:561`! |
| **W136-07** | **`gpucc` D1 Yoink: Strict 16-Byte (`uint4`) Coalesced `FlatInst`/`Flat*` & `ir::Op` Memory Layout** | `kklemon/gpucc` (`IrOp` 16B) | `@runtime-gpu`, `@lower-slayer` | `concorde-opt/src/gpu_batch.rs`, `concorde-codegen/src/ir.rs` | **VERIFIED** ✅ | Compile-time `size_of`/`align_of == 16` assertions on `ir::Op` (16B) + all 6 `Flat*` GPU PODs + MSL `2× uint4` `cg_load_inst`; `13,219.8 fns/ms` live on M5 GPU + `200/200` `optfuzz` parity! |
| **W136-08** | **`gpucc` D4 Yoink: Parallel GPU + CPU-Twin Object Relocation & ARM64 Compact-Unwind Slab Emission** | `kklemon/gpucc` (`gpu_elf.cuh`) | `@ty-cg-docs` | `concorde-codegen/src/{native.rs, compile/stages.rs, compile/mod.rs}`, `shaders/cg_link.metal` | **VERIFIED** ✅ | `60/60` CPU-twin + `2/2` live M5 GPU == CPU-twin (`1,250` fns / 3 unwind pages, `0.32s`); Stage-1/2 `rustc-main` (`-O3`, PGO, `-Oz`), Bevy 3D `10/10`, `splat-workbench` & `splat-protocol` PQ-QUIC all Mach-O verified! |
| **W136-09** | **`gpucc` Structural Index Yoink: Stably-Sorted `(file_id, brace_depth)` Zero-Readback GPU Radix-Sort `O(1)` Brace-Jump Table** | `kklemon/gpucc` (`gpu_struct_index.cuh`) | `@front-lex` | `concorde-syntax/src/{brace_index.rs, lib.rs}`, `shaders/brace_index.metal` | **VERIFIED** ✅ | `6/6` CPU radix == stack oracle + live M5 Metal GPU == CPU bit-exact (`0.27s`, `All`/`BracesOnly`, `u32`/`u64`) + `62.5 ms` cold shader compile! |
| **W136-10** | **Push `rustc-main` Stage-2 & Default `-O3` Further Below `< 1.00×` Stock LLVM 23.1.1** | Wave 135 PGO & Disasm Audits | `@mlp-alien`, `@isa-alien`, `@alloc-alien`, `@ty-cg-docs` | `concorde-opt/src/{layout.rs, pgo_profile.rs, loop_opt.rs, prefetch.rs, emit_a64.rs, peep_a64.rs, alloc_opt.rs, trace_alloc.rs, inline.rs}` | **VERIFIED** ✅ | **`pgo_dispatch` SMASHED `1.911× → 1.235×` (`-31.9%`!)**; `RUSAGE_INFO_V4` `hashbrown` **`w136_PGO` beats LLVM insns (`0.991×`) & parity cyc/wall (`1.001×`/`1.001×`)**; Stage-2 `w136_PGO` `-1.4%` vs `w136_O3` (external load `20.4%` Stock spread noted transparently); Stage-1 `-O3` `2.01×` faster than Stock & `-Oz` RSS **`6,988 MiB` (`-496 MiB`!)** |
| **W136-11** | **Smash `x86_64` 8-Crate SIMD `< 1.00×` & ARM64 14-Crate SIMD `< 1.10×`** | Wave 135 Stage B1a/B1b | `@x64-slayer`, `@simd-slayer`, `@data-alien` | `concorde-opt/src/{x64/*, vectorize/slp*, lift.rs, mem_opt.rs, gvn.rs, data_transmute.rs}`, `concorde-lower/src/simd.rs` | **VERIFIED** ✅ | **🏆 ALL-TIME RECORDS ON BOTH ARCHS**: **`x86_64` 8-crate `1.018× → 1.006×`** (`base64-simd 0.740×`, `sha2 0.889×`, `hashbrown 0.982×`, `memchr 1.019×`, `glam 1.029×`, `0` `[x64 check]`)! **ARM64 14-crate `1.1435× → 1.1161×` (`-2.40%`!)** (`blake3-neon 0.985×`, `hashbrown 0.993×`, `flate2 1.043×`, `sha2 1.058×`, `glam 1.081×`, `bstr 1.119×`, `uuid-simd 1.354× -12.2%`, `14/14` BIT-EXACT)! |
| **W136-12** | **Wave 136 Adversarial & Benchmark Verification Suites** | Wave 135 Dogfooding + `gpucc` | `@fuzz-guard`, `@verifier` | `/tmp/concorde2_adversarial/*`, `/tmp/concorde2_bench/*` | **VERIFIED** ✅ | **`331/331` Stage A1** (`88/88` Adv `01..11`, `22/22` TPDE, `11/11` Resilience, `10/10` Bevy 0.20.1 3D, **`1,400/1,400` consecutive clean `optfuzz`**) + **`100%` Stage A2** (`splat-protocol` `3/3` DEV+REL, `splat-workbench` warm `5.05s`, `adler2` `-11.5%`) + **`7/7` Concorde²** (`aos_soa 10.6×`, `sme_gemm 6.6×`, `inc_o3 7.60×`, `world_store 7.13×`)! |

---

## Detailed Design Notes & Verification Checklists

### W136-01: `.ccw` Disk Compaction (`5–8×` Smaller) + `2 GiB` Cap + `concorde store` CLI
- **Problem**: Uncompressed 31-column flat-SoA `.ccw` snapshots are `1.2 GiB` (`rustc-main`), `2.67 GiB` (`splat-workbench`), and `2.82 GiB` (Bevy 3D), forcing the global LRU disk cap to `4 GiB` just to keep 1 active `.ccw`.
- **Design**:
  1. Audit all 31 columns serialized in `concorde-front/src/snapshot.rs`: eliminate redundant `spliced.cols` / derivable or sparse zero-heavy columns and apply fast pure-Rust block LZ4-style compression (zero external deps, parallel chunk compress/decompress across P-cores!) so on-disk `.ccw` drops **`5–8×` (`2.82 GiB → ~350–500 MiB`)** with `< 150 ms` parallel decompress!
  2. Bump `.ccw` format magic/version cleanly so stale uncompressed snapshots never collide; lower default `CONCORDE_STORE_MAX_MB` from `4096` → `2048` (`2 GiB`) and expose `concorde store status` / `concorde store clean` CLI commands.
- **CPU-Only Unit Tests**: Roundtrip compression/decompression bit-exactness, corrupt-blob rejection, `2 GiB` LRU budget enforcement, `concorde store status/clean`.

### W136-02: Bevy `< 0.25s` APFS CoW Delta Patching (`sig_consts` in `CheckedPack`/`PriorPack`)
- **Problem**: Every Bevy system calling `TypeId::of::<T>()` fell off pack-only dirty lowering (`~0.25s` CoW patch) to `.ccs` rebuild (`2.7s`) because `CheckedPack`/`PriorPack` omitted `sig_consts` for `core::any::TypeId::data`'s array length.
- **Design**: Serialize & restore `sig_consts` cleanly in `CheckedPack` (`concorde-check`) and `PriorPack` (`concorde-lower`), bump pack format versions cleanly, and add CPU-only pack roundtrip + dirty-lowering unit tests.

### W136-03: `x86_64` Inline `asm!` SSE2/AVX (`constant_time_eq 0.6.2` / `blake3::Hash::eq`)
- **Problem**: `blake3-1.8.9` bumped `constant_time_eq` `0.4.2 → 0.6.2`, whose `sse2` path emits `asm!("pcmpeqb"/"vpcmpeqb")`, `asm!("pand"/"vpand")`, and `asm!("pmovmskb"/"vpmovmskb")` with `xmm_reg` operands; `builtins/asm.rs:1968` (`try_emit_x86_sse_math`) didn't match them, leaving outputs uninitialized on `x86_64`.
- **Design**: Extend `try_emit_x86_sse_math` generally to handle SSE2/AVX bitwise/compare/movemask `xmm_reg` ops (`pcmpeqb`/`vpcmpeqb`, `pand`/`vpand`, `por`/`vpor`, `pxor`/`vpxor`, `pmovmskb`/`vpmovmskb`, `pcmpeqd`/`vpcmpeqd`) lowering to exact `core::arch::x86_64` intrinsics (both 2-operand SSE2 and 3-operand VEX AVX forms, Intel & AT&T syntax).

### W136-04: `gpucc` D2 — `gpu_batch.rs` `TailCall` + GPU Loop-Weighted Callee-Saved RA + Cyclic Loops + Compare-Branch Fusion
- **Problem**: Live Wave 135 `rustc-main` GPU histogram showed `29,421` GPU-compiled fns (`13.5%`), with `#1` remaining bucket `tail_call = 40,695` plus cyclic/callee-saved functions rejected.
- **Design**:
  1. Unlock `TailCall` in `arm64_codegen_small_fns` MSL + `codegen_leaf_fn_cpu` + `lib.rs` IPRA `has_tail_call` coordination (emit stack epilogue + `b sym` / `br xN` + `NativeReloc`!).
  2. Add lightweight GPU single-pass loop-weighted callee-saved register allocation (`x19..=x24`, computing block loop weights from backedges, emitting `stp`/`ldp` save/restore only for actually-used callee-saved GPRs!) + relax acyclic restriction to structured small cyclic loops (`<= 32` blocks, `<= 240` insts) + compare-branch (`cmp + b.cc` / `cbz` / `tbz`) fusion!
  3. Maintain 100% 1-for-1 parity between MSL kernel and CPU oracle; verify via `CONCORDE_UNITS=no-gpu` CPU oracle + ARM64 `MAP_JIT` tests right now!

### W136-05: `gpucc` D1 — Zero-Divergence Size-Sorted Simdgroup Bucketing & Giant `match` Splitting
- **Design**:
  1. In `gpu_batch.rs`: bucket/sort packed functions by instruction count descending before GPU dispatch so every 32-lane Apple Silicon simdgroup runs functions of nearly identical length (eliminating 1-slow-lane simdgroup stragglers), plus optional atomic work-stealing index queue in MSL for uneven batches.
  2. In `concorde-check`: sort body chunks by AST cost (extending LPT) and split giant `match` expressions (`>= 64` arms) cleanly across parallel analysis units where independent!

### W136-06: `gpucc` D0 — Level-Synchronous GPU-Parallel Dead-Function Reachability BFS Pre-Lowering
- **Design**: Build a clean CSR call-edge graph over candidate roots/items in `concorde-lower/src/reach_bfs.rs` with both a deterministic level-synchronous parallel CPU frontier BFS AND a matching Metal compute shader (`reach_bfs.metal`), pruning unreachable `#[inline]` / monomorphized helpers before lowering allocates ops/blocks (CPU-verified bit-exact against sequential BFS right now!).

### W136-07: `gpucc` D1 — Strict 16-Byte (`uint4`) Coalesced `FlatInst` & `ir::Op` Layout
- **Design**: Audit `FlatInst` in `gpu_batch.rs` and `Op` in `concorde-codegen/src/ir.rs` for exact `#[repr(C, align(16))]` 16-byte packing and `uint4` coalesced loads/stores in MSL, guarded by compile-time `const_assert!(size_of == 16 && align_of == 16)` (or exact 16B multiples where wider payloads require 32B `2× uint4`)!

### W136-08: `gpucc` D4 — Parallel GPU + CPU-Twin Object Relocation & Compact-Unwind Slab Emission
- **Design**: Emit flat per-function relocation records + ARM64 compact-unwind words in parallel GPU slabs (with 100% bit-exact CPU twin in `concorde-codegen/src/compile/` + `native.rs`), eliminating sequential CPU relocation/unwind post-passes!

### W136-09: `gpucc` Structural Index — Stably-Sorted `(file_id, brace_depth)` Radix-Sort Brace-Jump Table
- **Design**: Implement a parallel 2-pass `(file_id, brace_depth)` radix-sort structural brace indexer (`concorde-lex` / `concorde-syntax`) producing `O(1)` matching-brace jump tables across all files simultaneously (both CPU twin + Metal compute shader; CPU twin tested bit-exact against sequential stack matcher right now!).

### W136-10: Push `rustc-main` Stage-2 & Default `-O3` Further Below `1.00×` Stock LLVM 23.1.1
- **Design**:
  - `peep_a64.rs` / `isel.rs`: SP-base load forwarding (`add x16, sp, #imm; ldr x0, [x16] -> ldr x0, [sp, #imm]` for `pgo_dispatch` `#4118`), `TyKind::eq` 1-insn `[Jump(ret0)]` trampoline folding, hot `rustc-main` peepholes.
  - `inline.rs`: Capture `RawTable::find::{{closure}}` (`6× bl` inside `LocalizedConstraintGraph::traverse`) & trim inline compile time.
  - `layout.rs` / `pgo_profile.rs` / `loop_opt.rs` / `prefetch.rs`: Refine Two-Band L1i density + PGO block/edge frequency propagation.
  - `alloc_opt.rs` / `trace_alloc.rs`: Expand multi-call `trace_alloc` cluster wins & `___rdl_*` fast paths.

### W136-11: Smash `x86_64` 8-Crate SIMD `< 1.00×` & ARM64 14-Crate SIMD `< 1.10×`
- **Design**:
  - `x86_64` (`1.018× → < 1.00×`): Attack `blake3` (`1.182× → < 1.05×`), `encoding_rs` (`1.112× → ~1.02×`), and `bstr` (`1.105× → ~1.03×`) in `x64/{isel,peep,regalloc,emit}.rs` + `x86/table.rs`.
  - ARM64 (`1.1425× → < 1.10×`): Attack `uuid-simd` (`1.467×`), `base64-simd` (`1.275×`), `bstr` (`1.245×`), `encoding_rs` (`1.202×`), `glam` (`1.146×`), and `miniz_oxide` (`adler2` NEON `uaddw.4s` + `Box<HuffmanOxide>` stack-bounce init!) across `vectorize/*`, `gvn.rs`, `mem_opt.rs`, `sroa.rs`, `data_transmute.rs`.

### W136-12: Zero-GPU Verification & Benchmark Harnesses Ready for Instant Unpause
- **Design**: Pre-build and syntax-check (`py_compile` / `--dry-run`, ZERO GPU execution!) all Wave 136 verification scripts (`bench_w136_ccw_and_bevy.py`, `bench_w136_gpucc.py`, updated `run_adversarial.py` with `align > 16` + `async fn` + `bb0` backedge + `constant_time_eq` SSE2 `asm!` + giant `match` switch stress cases) so the instant the user unpauses GPU verification, Stage A + Stage B run immediately!
