# Concorde

[![CI](https://github.com/Eriskii/Concorde/actions/workflows/ci.yml/badge.svg)](https://github.com/Eriskii/Concorde/actions/workflows/ci.yml)

**Concorde** is a self-hosting, GPU+CPU Rust compiler (`rustc 1.99.1` parity) built from scratch for Apple Silicon. It compiles the entire Rust `std` crate graph (`core`, `alloc`, `std`, and their dependencies) from source on every run — with no daemon, no prebuilt sysroot, no LLVM, and no external system linker — producing runnable native binaries, shared libraries (`cdylib`), and static archives (`staticlib`) across macOS and Linux (ARM64 & x86_64).

## Quick Start

### Prerequisites

- macOS 14+ on Apple Silicon (`M1`..`M6`; Metal GPU + CPU — Metal GPU is required for front-end resolve/type collection in v1.0; `--units cpu` runs codegen, type checking, body-parse, and borrowck CPU-only)
- Rust toolchain with standard library sources installed:
  ```sh
  rustup component add rust-src
  ```

### Build Concorde

```sh
cargo build --release
```

The resulting binary `target/release/concorde` is portable: it discovers `rust-src` at runtime with zero subprocess overhead via `--sysroot <path>`, `$CONCORDE_SYSROOT`, adjacent `<exe>/../lib/rustlib/src/rust/library`, or `$RUSTUP_HOME` / `~/.rustup`.

### Use With Cargo

```sh
concorde cargo build                      # Build a Cargo project with Concorde
concorde cargo check                      # Fast front + typeck + NLL borrowck (skips lower + codegen)
concorde cargo test --lib --tests --bins  # Build and run #[test] harnesses (skips rustdoc doctests)
concorde cargo run --release              # Optimized build and run
```

`concorde cargo <args...>` sets `RUSTC` to the running `concorde` binary and `exec`s `cargo` directly. You can also invoke Cargo explicitly with `RUSTC=/path/to/concorde cargo build`. Note: `cargo build --lib` writes a lightweight `.rlib` manifest only (no GPU boot); use `cargo check --lib` or build a binary/test target to type-check and borrow-check library code. Use `--lib --tests --bins` with `cargo test` so `rustdoc --test` does not attempt to parse Concorde's `concorde-lib 1` `.rlib` manifests.

### Direct CLI Usage

```sh
# Instant CLI usage help (no GPU boot)
concorde --help

# Compile a standalone binary (NLL borrow checking enabled by default)
concorde build examples/hello_m3.rs -o hello && ./hello

# Fast check-only mode (type checking + NLL borrow checking, no codegen)
concorde check examples/hello_m3.rs

# Optimization ladder & developer flags
concorde build app.rs -o app --fast         # Minimum-latency debug build
concorde build app.rs -o app -O             # Optimized (-O0, -O1, -O2, -O3, -Os, -Oz, -O4+)
concorde build app.rs -o app --timings      # Per-stage wall-time breakdown
concorde build app.rs -o app --units cpu    # CPU-only codegen/check/body-parse/borrowck (front-end still uses Metal GPU)
concorde build app.rs -o app --no-borrowck  # Opt out of default NLL borrow checking (or CONCORDE_BORROWCK=off)

# Hardware & multi-target self-diagnostic suite (14 probes)
concorde --chip-test

# C FFI shared & static libraries
concorde build lib.rs --crate-type cdylib -o libfoo.dylib
concorde build lib.rs --crate-type staticlib -o libfoo.a

# Cross-compilation (macOS x86_64, Linux ARM64/x86_64, bare-metal ARM64)
concorde build app.rs --target aarch64-unknown-linux-gnu -o app_linux_arm64
concorde build app.rs --target x86_64-unknown-linux-musl -o app_linux_musl
concorde build kernel.rs --target aarch64-unknown-none -o kernel.elf
```

## Targets

Concorde emits native Mach-O 64-bit executables/dylibs (with built-in ad-hoc code signing) and ELF64 executables/shared libraries/relocatable archives directly, without invoking `ld` or `lld`:

| Target Triple | Architecture | Format | Codegen Engine |
| :--- | :--- | :--- | :--- |
| `aarch64-apple-darwin` (host) | ARM64 | Mach-O 64-bit | Metal GPU + CPU Twin |
| `x86_64-apple-darwin` | x86_64 | Mach-O 64-bit | Metal GPU + CPU Twin |
| `aarch64-unknown-linux-gnu` | ARM64 | ELF64 (dynamic PIE) | CPU Twin |
| `aarch64-unknown-linux-musl` | ARM64 | ELF64 (dynamic PIE, `/lib/ld-musl-aarch64.so.1`; `#![no_std]` `+crt-static` emits zero-`PT_INTERP` static ELF) | CPU Twin |
| `aarch64-unknown-none` | ARM64 | ELF64 (`no_std`, static freestanding) | CPU Twin |
| `x86_64-unknown-linux-gnu` | x86_64 | ELF64 (dynamic PIE) | Metal GPU + CPU Twin |
| `x86_64-unknown-linux-musl` | x86_64 | ELF64 (dynamic PIE, `/lib/ld-musl-x86_64.so.1`; `#![no_std]` `+crt-static` emits zero-`PT_INTERP` static ELF) | Metal GPU + CPU Twin |

## Performance & Multi-Chip Verification (v1.0.0)

### Apple M5 Pro Benchmarks (Wave 50, `32efa00e`, default `CONCORDE_BORROWCK=on` + strict `E0277`)

| Workload | Wall Time | Internal Total | Output Size | Notes |
| :--- | ---: | ---: | ---: | :--- |
| `examples/hello_m3.rs` (Default `-O0`) | **118.6 ms** | 98.5 ms | 2,099,000 B | Full `std` from source; exec `2.31 ms` |
| `examples/hello_m3.rs` (`--fast`) | **113.1 ms** | 92.3 ms | 2,891,240 B | Full `std` from source; exec `2.26 ms` |
| `c10_hashbrown` | **152.3 ms** | 103.5 ms | 2,335,784 B | Full `std` + `hashbrown` from source |
| `c22_regex` | **204.4 ms** | 150.6 ms | 6,198,320 B | Full `std` + `regex` from source |
| `c76_tokio` | **496.6 ms** | 221.7 ms | 2,974,872 B | Full `std` + `tokio` + proc macros |
| `c80_rkyv` | **0.56 s** | — | — | Full `std` + `rkyv` + proc macros |
| `bevy_ecs` (Wave 48) | **1.39 s** (Apple) / **1.34 s** (ARM & x86) | — | — | Full `std` + `bevy_ecs` + proc macros |
| `bevy` 380-crate Cargo build (Wave 48) | **7.06 s** (Apple) / **7.35 s** (x86) | — | 77.4 MB | Full Cargo graph + proc macros; exec `30.7 ms` |
| 2-Stage Self-Host (`selfhost.py --release --stages 2`) | **11.28 s** | — | 60,105,808 B | 230k LOC Concorde (Stage 1 `2.16 s`, Stage 2 `9.01 s`, 100% bit-exact) |

**Verified Test Matrix (`32efa00e`):** `m1..m12` **`485/485`**, `cargo_corpus --set gate` **`32/32`**, `check_targets --all` **`7/7` (`100.00%`)**, `crate_tests` **`10/10`** (`1,832` upstream tests incl. `brotli-decompressor`, `xml-rs`, `num-traits`, `bytes`), `ci_cross_bundle` **`9/9`** Rosetta 2, `--chip-test` **`14/14`**.

### Verified Multi-Chip Apple Silicon Matrix

| Chip | Metal GPU / OS | Verified Results |
| :--- | :--- | :--- |
| **Apple M1 Pro** | `Apple7`, 10-core macOS 27.3 (`rustc 1.99.1`) & 8-core macOS 14.6.1 (`rustc 1.100.1`) | 10-core: **14/14 PASS** (`246–278 ms` warm, live Rosetta 2 PASS, `TRIPWIRE: CLEAN`); 8-core: `281–301 ms` warm; Wave 50 Metal AGX `thread&` fix verified |
| **Apple M3** | `Apple9`, `Mac15,12`, macOS 26.3 (4P+4E, 16 GiB, `rustc 1.100.1`) | **14/14 PASS** (`check-only` `198.2 ms`, `--fast` `216.3 ms`, default warm `228.3 ms`, `TRIPWIRE: CLEAN`) |
| **Apple M4 Max** | `Apple9`, macOS 26.6.2 (`rustc 1.100.0`) | `160–181 ms` warm (`check-only` `160.4 ms`, `--fast` `167.5 ms`), multi-crate & `--chip-test` portability verified (dynamic `library/vendor/` discovery) |
| **Apple M5 Pro** | `Apple10`, macOS 26 | Primary dev/CI machine: `113–119 ms` warm compile, `14/14` `--chip-test`, `7.06 s` 380-crate `bevy`, `11.28 s` 2-stage bit-exact self-host |
| **Apple M6** | `Apple10`, macOS 27.0.1 (3-tier 12-core, `rustc 1.99.1`) | **14/14 PASS** (`127.8 ms` `check-only`, `134.1 ms` `--fast`, `155.5 ms` default warm) + real-world 29-crate Metal LLM inference engine (`objc2-metal`, `rayon`, `crossbeam`, `serde_json`, `minijinja`, `fancy-regex`, `memmap2`): clean `--release` **`2.36 s`** vs `rustc --release` `34.75 s` (**14.7x faster**) vs `rustc cargo check` `6.32 s` (**2.7x faster than check-only**); runtime `29.66 tok/s` vs `rustc` `29.93 tok/s` (within 1% of LLVM `-O3` + thin-LTO, 32/32 tokens bit-exact) |

## Capabilities

- **Full `std` from source** every build (~55k function bodies across `core`, `alloc`, `std`, `core_arch`, `core_simd`, `compiler_builtins`, `hashbrown`, `gimli`, `object`, `unwind`, `panic_unwind`).
- **Self-hosting fixed point**: Concorde compiles itself from source (`11.28 s` 2-stage release bootstrap, `Stage 1 == Stage 2` bit-exact SHA-256 identity, passing its own workspace unit test suite).
- **Full Rust language support**: traits & associated types, GATs, RPIT/TAIT, sound `Send`/`Sync` auto-trait evaluation, closures & `Fn*`, `async`/`await` & coroutines, default-ON NLL borrow checking (`concorde-borrowck`, incl. closure & `async`/`gen` block bodies and `std::thread::spawn` `'static` capture enforcement), drop elaboration, panic unwinding (`catch_unwind` + Mach-O compact unwind / ELF `.eh_frame` LSDA), const evaluation, `f16`/`f128`, inline assembly, SIMD & `core_arch` intrinsics, declarative & procedural macros (parallel shared-world macro hosts).
- **Native FFI & library outputs**: `cdylib` (`.dylib` / `.so`), `staticlib` (`.a` AR archives linkable with `clang`/`gcc`), native dynamic libraries & macOS `.framework`s (dyld shared cache + universal SDK `.tbd` stubs), and static C archive linking (`-l static=...`).
- **Developer diagnostics**: rustc-style caret source snippets (`--> file:line:col`) and structured `--error-format=json` span payloads, paid strictly on the error cold path (`0.00 ms` tax on clean builds).
- **GPU + CPU co-processing**: Apple Silicon Metal compute shaders for lexing, body parsing, name resolution, type collection, bulk unification/co-checking, and copy-and-patch codegen, overlapped dynamically with CPU type checking, NLL borrow checking, and sharded lowering under bounded GPU fuel safety rules.

## Workspace Layout

The compiler consists of 16 crates under `crates/`:

- **Runtime & Scheduling**: `concorde-gpu` (Metal runtime, bounded command buffers, keep-awake lease), `concorde-cpu` (work-stealing thread pool, fast allocator, timeline tracing, hardware capability registry).
- **Front End**: `concorde-load` (source loader, `TargetSpec`, crate graph), `concorde-lex` (GPU/CPU lexer), `concorde-syntax` (AST & GPU/CPU parser), `concorde-expand` (macro expansion & `proc_macro` driver), `concorde-resolve` (name resolution), `concorde-ty` (type interning, signature collection, trait solver), `concorde-front` (front-end GPU pipeline orchestrator).
- **Middle End & Checking**: `concorde-check` (parallel body type checking & param-env elaboration), `concorde-borrowck` (CPU NLL borrow checker, enabled by default, runs beside lowering), `concorde-layout` (rustc-compatible ABI & struct/enum layout), `concorde-lower` (monomorphization, IR lowering, optimization passes).
- **Back End & Driver**: `concorde-codegen` (GPU+CPU ARM64 & x86_64 copy-and-patch codegen, Mach-O/ELF linkers, `.a` archive & `cdylib` emitters, ad-hoc codesigning), `concorde-driver` (`concorde` CLI, `rustc`/`cargo` shim, `--chip-test`, portable sysroot, diagnostics).
- **Verification**: `concorde-oracle` (`rustc 1.99.1` differential fact dumper).

## Testing & Verification

```sh
# Full correctness, determinism, and Cargo corpus gate suite
crates/concorde-driver/tools/gates.sh

# Self-hosting Stage 1 -> Stage 2 -> Stage 3 bit-exact fixed point
python3 crates/concorde-driver/tools/selfhost.py

# Cross-compilation verification suites (ARM64 ELF & x86_64 Mach-O/ELF)
python3 crates/concorde-driver/tools/cross_arm64_test.py
python3 crates/concorde-driver/tools/cross_x86_64_test.py

# Concorde 1.0 release feature suite & multi-target CI cross-compilation bundle
python3 crates/concorde-driver/tools/test_1_0_features.py
python3 crates/concorde-driver/tools/ci_cross_bundle.py build --out /tmp/ci_bundles

# Upstream real-world crates.io test suite (102 crates, 6,203 #[test] cases)
python3 crates/concorde-driver/tools/crate_tests.py
```

GPU tests run one process at a time (`--test-threads=1`) under the safety bounds in [docs/GPU-SAFETY.md](docs/GPU-SAFETY.md).

### Continuous Integration

- **[`.github/workflows/ci.yml`](.github/workflows/ci.yml)** runs on every push to `main` and pull request across three GitHub-hosted runner architectures:
  - **`macos-15` (Apple Silicon)**: zero-warning release build, workspace unit & codegen suites, 7-target `std` audit (`check_targets --all`), `test_1_0_features.py`, `m1..m12` differential corpus, 32-crate Cargo differential gate (`--online`), upstream `#[test]` parity sample, bit-exact 1-step self-hosting (`Stage 1 == Stage 2`), and live Rosetta 2 execution of `x86_64-apple-darwin` binaries & `cdylib`s.
  - **`ubuntu-24.04-arm` (`linux-arm64-runtime`)** & **`ubuntu-24.04` (`linux-x86_64-runtime`)**: download the cross-compiled Linux bundles built on `macos-15` and execute `hello_m3`, `.eh_frame` `catch_unwind`, 4-thread TLS, `ctypes.CDLL("./libffi_ci.so")`, `-l static=` C archive linking, zero-`PT_INTERP` `+crt-static` static-PIE, `std_musl`, and cross-compiled Cargo crates (`itoa`, `hashbrown`, `regex`, `tokio`) natively on real Linux kernels.
- **[`.github/workflows/gpu-ci.yml`](.github/workflows/gpu-ci.yml)** (`workflow_dispatch`, `[self-hosted, macOS, ARM64]`) runs the full Rule-0 bounded physical Metal GPU == CPU twin suites (`CONCORDE_GPU_MAX_MS=100`, `--test-threads=1`) and `gates.sh`.

## Documentation

- **[docs/USAGE.md](docs/USAGE.md)** — **User Guide & CLI Reference**: installation, portable zero-spawn sysroot setup, Cargo & direct CLI workflows, `--units` hardware controls, cross-compilation (all 7 targets + `+crt-static`), `cdylib`/`staticlib` FFI recipes, and environment variables.
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — principles, workspace layout, Cargo & proc-macro model, GPU safety rules.
- [docs/TARGETS-1.0.md](docs/TARGETS-1.0.md) — Concorde 1.0 target matrix and cross-compilation architecture.
- [docs/MIDDLE.md](docs/MIDDLE.md), [docs/TYPES.md](docs/TYPES.md), [docs/BORROWCK.md](docs/BORROWCK.md), [docs/LOWER.md](docs/LOWER.md) — type checking, trait solving, NLL borrow checking, and lowering.
- [docs/OUTPUT-OPTS.md](docs/OUTPUT-OPTS.md) — optimization ladder (`--fast`, `-O0`..`-O3`, `-Os`/`-Oz`, `-O4+`) and symbol stripping.
- [docs/GPU-FIRST.md](docs/GPU-FIRST.md), [docs/MEGAKERNEL.md](docs/MEGAKERNEL.md), [docs/GPU-SAFETY.md](docs/GPU-SAFETY.md) — GPU-first design, keep-awake leases, bounded command buffers.
- [docs/SPEED.md](docs/SPEED.md), [docs/FLOOR.md](docs/FLOOR.md), [docs/SIZING.md](docs/SIZING.md) — performance measurements, machine floor, workload sizing.

## License

GPL-3.0-or-later.
