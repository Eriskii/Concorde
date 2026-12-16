# Concorde

[![CI](https://github.com/Eriskii/Concorde/actions/workflows/ci.yml/badge.svg)](https://github.com/Eriskii/Concorde/actions/workflows/ci.yml)

**Concorde** is a self-hosting, GPU+CPU Rust compiler (`rustc 1.99.1` parity) built from scratch for Apple Silicon. It compiles the entire Rust `std` crate graph (`core`, `alloc`, `std`, and their dependencies) from source on every run — with no daemon, no prebuilt sysroot, no LLVM, and no external system linker — producing runnable native binaries, shared libraries (`cdylib`), and static archives (`staticlib`) across macOS and Linux (ARM64 & x86_64).

## Quick Start

### Prerequisites

- macOS on Apple Silicon (Metal GPU + CPU; CPU-only mode also supported via `--units cpu`)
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
concorde cargo build          # Build a Cargo project with Concorde
concorde cargo check          # Fast front + typeck + NLL borrowck (skips lower + codegen)
concorde cargo test           # Build and run #[test] harnesses
concorde cargo run --release  # Optimized build and run
```

`concorde cargo <args...>` sets `RUSTC` to the running `concorde` binary and `exec`s `cargo` directly. You can also invoke Cargo explicitly with `RUSTC=/path/to/concorde cargo build`.

### Direct CLI Usage

```sh
# Compile a standalone binary
concorde build examples/hello_m3.rs -o hello && ./hello

# Fast check-only mode (type checking + NLL borrow checking, no codegen)
concorde check examples/hello_m3.rs

# Optimization ladder & developer flags
concorde build app.rs -o app --fast       # Minimum-latency debug build
concorde build app.rs -o app -O           # Optimized (-O0, -O1, -O2, -O3, -Os, -Oz, -O4+)
concorde build app.rs -o app --timings    # Per-stage wall-time breakdown
concorde build app.rs -o app --units cpu  # Force CPU-only execution (or --units no-gpu; default: gpu+cpu)

# C FFI shared & static libraries
concorde build lib.rs --crate-type cdylib -o libfoo.dylib
concorde build lib.rs --crate-type staticlib -o libfoo.a

# Cross-compilation (macOS x86_64, Linux ARM64/x86_64, bare-metal ARM64)
concorde build app.rs --target aarch64-unknown-linux-gnu -o app_linux_arm64
concorde build app.rs --target x86_64-unknown-linux-musl -C target-feature=+crt-static -o app_static
```

## Targets

Concorde emits native Mach-O 64-bit executables/dylibs (with built-in ad-hoc code signing) and ELF64 executables/shared libraries/relocatable archives directly, without invoking `ld` or `lld`:

| Target Triple | Architecture | Format | Codegen Engine |
| :--- | :--- | :--- | :--- |
| `aarch64-apple-darwin` (host) | ARM64 | Mach-O 64-bit | Metal GPU + CPU Twin |
| `x86_64-apple-darwin` | x86_64 | Mach-O 64-bit | Metal GPU + CPU Twin |
| `aarch64-unknown-linux-gnu` | ARM64 | ELF64 (dynamic PIE) | CPU Twin |
| `aarch64-unknown-linux-musl` | ARM64 | ELF64 (dynamic / static PIE) | CPU Twin |
| `aarch64-unknown-none` | ARM64 | ELF64 (`no_std`, freestanding) | CPU Twin |
| `x86_64-unknown-linux-gnu` | x86_64 | ELF64 (dynamic PIE) | Metal GPU + CPU Twin |
| `x86_64-unknown-linux-musl` | x86_64 | ELF64 (dynamic / static PIE) | Metal GPU + CPU Twin |

## Capabilities

- **Full `std` from source** every build (~55k function bodies across `core`, `alloc`, `std`, `core_arch`, `core_simd`, `compiler_builtins`, `hashbrown`, `gimli`, `object`, `unwind`, `panic_unwind`).
- **Self-hosting fixed point**: Concorde compiles itself from source (`Stage 1 == Stage 2 == Stage 3` bit-exact SHA-256 identity, passing its own workspace unit test suite).
- **Full Rust language support**: traits & associated types, GATs, RPIT/TAIT, closures & `Fn*`, `async`/`await` & coroutines, MIR-based NLL borrow checking (`concorde-borrowck`), drop elaboration, panic unwinding (`catch_unwind` + Mach-O compact unwind / ELF `.eh_frame` LSDA), const evaluation, `f16`/`f128`, inline assembly, SIMD & `core_arch` intrinsics, declarative & procedural macros (parallel shared-world macro hosts).
- **Native FFI & library outputs**: `cdylib` (`.dylib` / `.so`), `staticlib` (`.a` AR archives linkable with `clang`/`gcc`), native dynamic libraries & macOS `.framework`s (dyld shared cache + universal SDK `.tbd` stubs), and static C archive linking (`-l static=...`).
- **Developer diagnostics**: rustc-style caret source snippets (`--> file:line:col`) and structured `--error-format=json` span payloads, paid strictly on the error cold path (`0.00 ms` tax on clean builds).
- **GPU + CPU co-processing**: Apple Silicon Metal compute shaders for lexing, body parsing, name resolution, type collection, bulk interning/probing, and copy-and-patch codegen, overlapped dynamically with CPU type checking, NLL borrow checking, and sharded lowering under bounded GPU fuel safety rules.

## Workspace Layout

The compiler consists of 16 crates under `crates/`:

- **Runtime & Scheduling**: `concorde-gpu` (Metal runtime, bounded command buffers, stage interpreter, keep-awake lease), `concorde-cpu` (work-stealing thread pool, fast allocator, timeline tracing, hardware capability registry).
- **Front End**: `concorde-load` (source loader, `TargetSpec`, crate graph), `concorde-lex` (GPU/CPU lexer), `concorde-syntax` (AST & GPU/CPU parser), `concorde-expand` (macro expansion & `proc_macro` driver), `concorde-resolve` (name resolution), `concorde-ty` (type interning, signature collection, trait solver), `concorde-front` (front-end GPU pipeline orchestrator).
- **Middle End & Checking**: `concorde-check` (parallel body type checking & param-env elaboration), `concorde-borrowck` (MIR-based non-lexical lifetime borrow checker), `concorde-layout` (rustc-compatible ABI & struct/enum layout), `concorde-lower` (monomorphization, MIR lowering, optimization passes).
- **Back End & Driver**: `concorde-codegen` (GPU+CPU ARM64 & x86_64 copy-and-patch codegen, Mach-O/ELF linkers, `.a` archive & `cdylib` emitters, ad-hoc codesigning), `concorde-driver` (`concorde` CLI, `rustc`/`cargo` shim, portable sysroot, diagnostics).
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
- [docs/GPU-FIRST.md](docs/GPU-FIRST.md), [docs/MEGAKERNEL.md](docs/MEGAKERNEL.md), [docs/GPU-SAFETY.md](docs/GPU-SAFETY.md) — GPU-first design, stage interpreter, bounded command buffers.
- [docs/SPEED.md](docs/SPEED.md), [docs/FLOOR.md](docs/FLOOR.md), [docs/SIZING.md](docs/SIZING.md) — performance measurements, machine floor, workload sizing.

## License

GPL-3.0-or-later.
