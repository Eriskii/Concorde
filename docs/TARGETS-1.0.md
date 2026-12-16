# Concorde 1.0 Release Spec & Multi-Target Cross-Compilation Architecture

## 1. The 1.0 vs. 2.0+ Release Boundary

### Concorde 1.0 Scope
1. **Host Platform:** **Apple Silicon macOS (`aarch64-apple-darwin`)** across the full M-series lineup (`M1`..`M5`, Base / Air / Pro / Max / Ultra, `8 GB`..`192+ GB` unified memory).
   - Zero hardcoded M5 Pro core counts or memory ceilings: `Capabilities::global()` (`crates/concorde-cpu/src/caps.rs`) and `MetalContext` dynamically adapt CPU worker pool widths, GPU threadgroup sizes, and arena/reservation sizing to the host chip, with `--units` / `CONCORDE_UNITS` overrides allowing deterministic simulation of 4-, 8-, 10-, and 12-core chips and `--units no-gpu` CPU-twin fallback.
2. **Modes & Performance Bar (Default Debug `-O0` + `--fast`):**
   - **Never regress current compile speeds, runtime speeds, or binary sizes:** Default (`-O0`, full `debug_assertions` + `overflow_checks` + `RUST_BACKTRACE=1` symbols) and `--fast` (`-C opt-level=fast`, also auto-selected on unpinned Cargo `build.rs` scripts) must stay at or surpass Wave 37 baselines (`<= 181 ms` cold `hello_m3`, `< 2.00 MiB` stripped / `< 2.50 MiB` default `std` binary, `4 / 4` Axis-A runtime wins over `-O3`-prebuilt `rustc`, `< 12 s` Bevy `Probe C1` / `< 13 s` Bevy `Probe C2`).
3. **Top-Shelf Correctness & Clean Architecture:**
   - Lean, deslopped codebase (Waves 1 + 38 dead-subsystem demolition & deduplication).
   - **Self-Hosting Fixed Point:** Concorde compiling Concorde (`Stage 0 -> Stage 1 -> Stage 2` deterministic bootstrap) + running Concorde's own test suites under `RUSTC=concorde`.
   - **Ecosystem Proof:** `100+` top Cargo crates differentially verified against `rustc`, plus real upstream crates' own `cargo test --lib` suites compiled and executed under `RUSTC=concorde`, alongside `100.00%` `std` typeck/borrowck, Oracle `SEMANTIC 0`, and `16/16` `gates.sh`.
4. **Target Architectures (`--target <triple>`, Cross-Compiled ON Apple Silicon CPU + Metal GPU):**
   - **Apple ARM64 (default):** `aarch64-apple-darwin` (direct signed Mach-O).
   - **Generic ARM64:** `aarch64-unknown-linux-gnu`, `aarch64-unknown-linux-musl`, `aarch64-unknown-none` (direct ELF64).
   - **x86_64:** `x86_64-apple-darwin` (direct Mach-O, runnable natively on Apple Silicon via Rosetta 2) and `x86_64-unknown-linux-gnu`, `x86_64-unknown-linux-musl` (direct ELF64).

### Concorde 2.0+ Scope (Explicitly Deferred Post-1.0)
- **Higher / Exotic Optimization Tiers:** Heavy `-O1..3` release passes and `-O4..250` brute-force GPU super-optimization passes (`OptPolicy` CLI/driver plumbing is already in place so flags parse cleanly today, while 1.0 engineering focus stays 100% on Default `-O0` and `--fast`).
- **Running Concorde (`HOST`) on Non-Apple Hardware:** Native Linux/Windows x86_64 and generic ARM64 compiler hosts (Vulkan / CUDA / AVX-512 host compute backends).

---

## 2. Why Cold-From-Source `std` Makes Cross-Compilation Unfairly Fast

In `rustc`, cross-compiling requires pre-installing per-target binary sysroots (`rustup target add x86_64-unknown-linux-gnu aarch64-unknown-linux-musl ...`) and configuring an external C cross-linker (`aarch64-linux-gnu-gcc`, `zig cc`, `lld`).

In Concorde:
- **Zero target `.rlib` downloads:** Every run already compiles the `std` source tree (`CONCORDE_SYSROOT/lib/rustlib/src/rust/library`) cold from source in ~180 ms on the Apple Silicon CPU + Metal GPU. That single upstream `library/` directory *already contains* `std::sys::pal::unix::linux`, `core::arch::aarch64`, and `core::arch::x86_64`. Passing `--target x86_64-unknown-linux-gnu` simply flips `CfgSet` and runs the exact same parallel frontend, solver, NLL borrow checker, and GPU backend!
- **Zero external cross-linker for pure-Rust binaries:** Just as `macho.rs` emits ready-to-run Mach-O images directly from memory without `ld`, a sibling `elf.rs` writer emits ready-to-run ELF64 PIE/static executables directly without any GNU/LLVM cross-binutils installed on the Mac.

---

## 3. Multi-Chip Apple Silicon Readiness (`M1`..`M5`, `8 GB`..`192 GB`)

Before 1.0 ships across varied Apple Silicon machines, three host invariants keep performance smooth from an 8-core / 8 GB M1 MacBook Air up to an Ultra workstation:
1. **Dynamic Thread & Arena Scaling:** Worker counts derive exclusively from `Capabilities::global().cpu_threads` (or `--units threads=N`), never fixed array bounds assuming 18 cores; virtual `mmap` codegen reservations rely on demand paging so untouched virtual pages consume 0 physical RAM on 8 GB / 16 GB systems, capped proportionally when `hw.memsize <= 8 GiB`.
2. **Metal Device Queries:** Query `device.maxThreadsPerThreadgroup()` and respect `CONCORDE_GPU_MAX_MS` fuel bounds across 7-core M1 GPUs through 80-core Ultra GPUs (`concorde_gpu::safety` fuel is already bounded against conservative 7-core clocks).
3. **Local Chip-Profile Simulation Gate:** Validate `gates.sh` and Cargo builds under `--units threads=4`, `--units threads=8`, and `--units no-gpu,threads=8` in addition to native auto-discovery so core-count and CPU-fallback races are impossible.

---

## 4. The 4 Cross-Target Architectural Seams

### Seam 1 — `TargetSpec` (`--target`, `CfgSet`, Layout & ABI Parameters)
Introduce a compact `TargetSpec` (`Copy`, 16–24 bytes) threaded into `concorde-load`, `concorde-layout`, `concorde-lower`, `concorde-codegen`, and `concorde-driver`:
- **Fields:** `triple: &'static str`, `arch: Arch` (`Aarch64` | `X86_64`), `os: Os` (`MacOs` | `Linux` | `None`), `env: Env` (`None` | `Gnu` | `Musl`), `obj: ObjFormat` (`MachO` | `Elf`), `ptr_width: 64`, `page_size: u32` (`16384` on Darwin ARM64; `4096` on x86_64 & Linux ARM64), `sym_prefix: &'static str` (`"_"` on Mach-O; `""` on ELF).
- **`CfgSet` & `--print` (`cfgset.rs`, `rustc.rs`):** Per-target static `TARGET_CFG` tables (`target_arch`, `target_os`, `target_vendor`, `target_env`, `target_object_format`, `target_feature` baseline: `neon` on generic `aarch64`, `fxsr`+`sse`+`sse2` on `x86_64`), plus `--print target-list`, `--print cfg --target <triple>`, and Cargo `CARGO_BUILD_TARGET` support.
- **`concorde-layout` (`abi.rs`):** All 1.0 targets are 64-bit little-endian with `POINTER_SIZE = 8`, `AGGREGATE_ALIGN = 1`, and 16-byte `i128`/`u128` alignment (matching `rustc` >= 1.77 across both `aarch64` and `x86_64`). Platform C-type differences (`libc::c_char` = `u8` on Linux ARM64 vs `i8` on Darwin & x86_64) resolve automatically at the source level via `cfg`.

### Seam 2 — Direct ELF64 Emitter, Static Archive Linker & Library Outputs (`elf.rs`, `elf_link.rs`, `libout.rs`)
Complete native ELF64 + FFI library backend alongside `macho.rs`, emitting Linux / bare-metal ELF64 (`EM_AARCH64 = 183`, `EM_X86_64 = 62`) and Mach-O/ELF `cdylib`/`staticlib` artifacts directly from `ModuleBuf` with zero external linkers:
- **Segments (`elf.rs`):** `PT_PHDR`, `PT_INTERP` (`/lib/ld-linux-aarch64.so.1`, `/lib64/ld-linux-x86-64.so.2`, `/lib/ld-musl-*.so.1` for dynamic PIE; omitted for `-C target-feature=+crt-static` static-PIE and bare-metal `-none`), `PT_LOAD` (`R|X` `.text`, `R` `.rodata` + `.eh_frame_hdr`/`.eh_frame`, `R|W` `.tdata`/`.dynamic`/`.got`/`.data`/`.bss`), `PT_DYNAMIC`, `PT_TLS`, `PT_GNU_EH_FRAME`, `PT_GNU_STACK` (`RW`), and `PT_GNU_RELRO`.
- **Zero-Sysroot Dynamic Imports & Static-PIE:** Dynamic ELF symbol imports (`libc.so.6`, `libm.so.6`, `libgcc_s.so.1`, `ld-linux*.so`) resolve by flat symbol name via `.dynsym` + `.gnu.hash` + `.rela.dyn` (`GLOB_DAT` / `JUMP_SLOT`) + `DT_NEEDED`. Passing `-C target-feature=+crt-static` enables `ElfConfig::static_pie` (zero `PT_INTERP`, self-relocating static-PIE). Bare-metal `aarch64-unknown-none` (`#![no_std]`) emits static `ET_EXEC` with zero `PT_INTERP`/`PT_DYNAMIC`.
- **In-Memory ELF64 Static Archive Linker (`elf_link.rs`):** Extracts `.a` archives and `.o` (`ET_REL`) objects (`ModuleBuf::static_archives`), resolving symbols and applying `R_AARCH64_*` and `R_X86_64_*` relocations directly into the output image (mirroring macOS `native.rs`).
- **Standalone FFI Libraries (`libout.rs`):** Emits `--crate-type cdylib` (signed Mach-O `MH_DYLIB` `.dylib` & ELF64 `ET_DYN` `.so`) and `--crate-type staticlib` (BSD `.a` wrapping 8-byte-aligned `MH_OBJECT` with `__.SYMDEF SORTED` + per-TLV local symbols for Apple `ld64`, and GNU `.a` wrapping `ET_REL` with `/` symbol index for Linux `ld`/`gcc`).
- **Unwinding (`.eh_frame` + `.eh_frame_hdr`):** Emits standard DWARF CIE + per-function FDE (`e_machine`-aware ARM64 `x29/x30` & x86_64 `rbp/rip`) + binary-searchable `.eh_frame_hdr` + GCC-style `.gcc_except_tab` LSDAs, verified by the local `ld-linux.so` + DWARF unwind simulator (`tests/elf_verify.rs`).

### Seam 3 — Generic ARM64 Codegen Deltas (`aarch64-unknown-linux-*`, `aarch64-unknown-none`)
Reuses **98%+** of the existing ARM64 `stencil_gen`, 12-GPR register cache (`x12..x15` + `x19..x26`), and Metal GPU `cg_measure.metal` / `cg_emit.metal` kernels (`x18` is already untouched, which satisfies both Darwin's platform reservation and Linux's scratch convention):
1. **Variadic `extern "C"` Calls (`call.rs`):** Darwin ARM64 places all variadic arguments on the stack; standard AAPCS64 allocates variadic arguments into remaining `x0..x7` / `v0..v7` argument registers first before spilling to stack.
2. **C ABI Narrow Integer Extension (`call.rs`):** Darwin sign/zero-extends `< 32-bit` integer arguments at call boundaries; standard AAPCS64 leaves upper bits within the 32-bit `wN` register unspecified (our existing caller/callee masking already satisfies AAPCS64).
3. **Thread-Local Storage (`OP_TLSADDR`):** Darwin calls a `TLV` descriptor thunk via `blr`; Linux ELF uses `mrs xN, tpidr_el0` + Local-Exec `TPREL` offset (for executables) or Initial-Exec GOT load — fewer instructions and zero function calls.

### Seam 4 — x86_64 Byte-Stencil Metal GPU + CPU Twin (`x86_64-apple-darwin`, `x86_64-unknown-linux-*`)
1. **Variable-Length Byte Stencils on the Metal GPU (`1..15` bytes/op):**
   - Represent x86_64 stencils as packed `bytes: Vec<u8>` + byte-offset `Hole` descriptors (`Rel32` for `[rip + disp32]` / `call rel32` / `jmp rel32` / `jcc rel32`, `Imm8`/`Imm32`/`Imm64`, and REX/ModRM register-patch bits).
   - Keep the exact same 2-pass parallel GPU design in bytes instead of 4-byte words:
     1. `cg_measure_x86.metal` computes exact byte length per op (`direct_reg_bytes` or `stencil_byte_len`) -> parallel prefix sum produces exact byte offset of every basic block and function.
     2. `cg_emit_x86.metal` writes each op's bytes into `device uchar* code` at its exact byte offset and patches `rel32` displacements (`target_byte_off - (patch_byte_off + 4)`).
   - **RIP-relative win:** `[rip + disp32]` and `call/jmp/jcc rel32` span `±2 GiB` directly with **zero 4 KiB `adrp` page math and zero `±128 MiB` branch veneers**!
2. **x86_64 Register Cache & Frame Layout:**
   - Reserve `rax, rcx, rdx` (plus `xmm0, xmm1`) as stencil scratch (`rdx:rax` natively serves `mul`/`imul`/`div`/`idiv`/128-bit pairs; `rcx` natively serves variable shifts `shl`/`shr`/`sar r, cl`).
   - Keep `rbp` as frame pointer (`push rbp; mov rbp, rsp; sub rsp, frame_size`, preserving 16-byte stack alignment prior to every `call`) and `rsp` as stack pointer.
   - Map **9 register-cache slots** onto `r8, r9, r10, r11` (4 intra-block caller-saved scratch) and `rbx, r12, r13, r14, r15` (5 whole-function callee-saved). `peephole.rs` reuses the exact same register-caching algorithm with `MAX_CALLEE_SLOTS = 5` on x86_64!
3. **System V AMD64 Calling Convention (`call.rs`):**
   - Identical across **both** `x86_64-apple-darwin` and `x86_64-unknown-linux-*`!
   - Integer/pointer args in `rdi, rsi, rdx, rcx, r8, r9` (6 regs); FP args in `xmm0..xmm7` (8 regs); variadic calls set `al` = count of vector regs used (`0..=8`); returns up to 16 B in `rax, rdx` / `xmm0, xmm1` (eightbyte classification: `INTEGER` vs `SSE`), or hidden `sret` pointer in `rdi` (returned in `rax`) for `> 16 B` `MEMORY` aggregates.
   - TLS (`OP_TLSADDR`): `%fs:offset` on Linux x86_64 (`mov rax, fs:[0]; lea rax, [rax + tpoff]`); Darwin TLV thunk (`rdi` arg) on `x86_64-apple-darwin`.
4. **SIMD & Inline `asm!` (`arch_table.rs`, `asm.rs`):**
   - Lower baseline `core::arch::x86_64` SSE / SSE2 intrinsics (`__m128`, `__m128i`, `__m128d` — used unconditionally by `hashbrown` SwissTable probing, `memchr`, and `std`!) plus `cpuid` / `rdtsc` / `_mm_pause` / `xgetbv` and common x86_64 inline `asm!` templates.

---

## 5. 3-Step Execution Plan to 1.0 (Decoupling ISA from Container Format)

| Phase | Target(s) Unlocked | What Changes | How We Verify 100% Locally on Apple Silicon |
| :--- | :--- | :--- | :--- |
| **1.0-A** | `x86_64-apple-darwin` | `TargetSpec` + x86_64 CPU/GPU byte-stencil backend + SysV AMD64 ABI + SSE2 + `CPU_TYPE_X86_64` in `macho.rs` (no ELF yet!) | **Rosetta 2 native execution on macOS!** Every `m1..m12` test (`480/480`) and Cargo corpus binary runs directly on the Mac in milliseconds and compares stdout/exit/panics against `rustc --target x86_64-apple-darwin`! |
| **1.0-B** | `aarch64-unknown-linux-{gnu,musl,none}` | `elf.rs` direct ELF64 writer + `.eh_frame` FDEs + Linux `TARGET_CFG` + AAPCS64 variadics + `tpidr_el0` TLS (reusing proven ARM64 codegen!) | Structural ELF64/readelf/objdump validation + execution of compiled Linux ARM64 binaries inside lightweight Apple Virtualization / Linux VM / container harness against `rustc`. |
| **1.0-C** | `x86_64-unknown-linux-{gnu,musl}` | Pure composition of **1.0-A** (x86_64 GPU/CPU codegen + SysV ABI) + **1.0-B** (`elf.rs` + `.eh_frame` + `%fs` TLS) + ELF `.o`/`.a` static relocations | Structural validation + Linux x86_64 container/QEMU differential execution across `m1..m12` and Cargo corpus crates. |

---

## 6. Verified 1.0 Implementation Status (Waves 40–43)

All **7 Concorde 1.0 target triples** and all **4 artifact kinds** (`bin`, `--test`, `cdylib`, `staticlib`) are live and verified end-to-end on Apple Silicon CPU + Metal GPU with **0.0 ms host regression**:

- **All 7 / 7 Sysroot Graphs (`365,372 / 365,372` Bodies) `100.00%` Clean Across Type-Check & NLL Borrow-Check:**
  - `aarch64-apple-darwin` (`54,511/54,511`), `aarch64-unknown-linux-gnu` (`58,188/58,188`), `aarch64-unknown-linux-musl` (`57,919/57,919`), `aarch64-unknown-none` (`35,428/35,428`), `x86_64-apple-darwin` (`50,812/50,812`), `x86_64-unknown-linux-gnu` (`54,395/54,395`), `x86_64-unknown-linux-musl` (`54,119/54,119`) — verified via `examples/check_targets.rs --all` and `concorde-borrowck/tests/targets.rs`.
- **Generic ARM64 Direct ELF64 Cross-Compilation (`elf.rs`, `elf_link.rs`, `tools/cross_arm64_test.py`):**
  - `aarch64-unknown-none` (`151.9 ms`, static `ET_EXEC`), `aarch64-unknown-linux-gnu` (`213.7 ms`, `ET_DYN` PIE), `aarch64-unknown-linux-musl` (`218.0 ms`, dynamic or `-C target-feature=+crt-static` static-PIE), in-memory `.a`/`.o` static linking (`elf_link.rs`), and real Cargo cross-builds (`itoa`, `hashbrown`, `regex`, `tokio`, `serde_derive`) with native macOS proc-macro hosts.
- **Wave 42 Rule-0 Direct-Register `x86_64` Metal GPU + CPU Twin (`x86/`, `shaders/cg_x86.metal`, `llvm_x86.rs`):**
  - GPU `cg_x86.metal` == CPU `x86/` byte-identical direct-register synthesis cuts x86_64 binary sizes by **-20% to -24%** (`hello_m3` `2.35 MiB`, 380-crate `bevy` `118.98 MB` in `14.88 s`), verified across 120-program `randir` differential fuzz (`GPU == CPU` & `x86_exec == native ARM64`) and `219/219` M1–M12 Rosetta 2 live execution parity (`102M+` instructions).
- **Wave 43 FFI Libraries (`cdylib` / `staticlib`), Static-PIE & Local Cross-Target Verification (`libout.rs`, `tests/elf_verify.rs`):**
  - Live host macOS `cdylib` (`ctypes.CDLL` / `dlopen`) and `staticlib` (`clang main.c lib*.a` with full `std` `Vec` + multi-TLV TLS + exported `#[no_mangle]` functions & statics) verified end-to-end.
  - Offline cross-target `ld-linux.so` dynamic-loader + DWARF `.eh_frame_hdr`/`.eh_frame`/LSDA unwinding simulator (`tests/elf_verify.rs`, `73/73` `concorde-codegen` tests PASS).
- **Concorde 1.0 Ergonomics, Self-Hosting & Ecosystem Proof:**
  - Zero-spawn 5-tier portable sysroot (`src/sysroot.rs`), `concorde cargo`, fast `concorde check` / `cargo check`, cold-path caret & JSON span diagnostics (`src/errors.rs`), `Stage 1 == Stage 2` byte-identical self-hosting, `110/110` Cargo corpus, and `81+` upstream `#[test]` suites (`4,056+` tests).
- **Multi-Chip Apple Silicon Scaling (`concorde-cpu`, `concorde-load`, `concorde-borrowck`, `concorde-check`):**
  - Dynamic `Capabilities::global().cpu_threads` + `host_memory_bytes()` (`<= 8 GiB` demand-paged low-memory mode) verified bit-identical (`UNITS_DISTINCT=1`) across `threads = 1..16` and `--units no-gpu`.
