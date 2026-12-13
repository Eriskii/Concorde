# Concorde

A Rust compiler for Apple Silicon (Metal GPU + CPU, ARM64 Mach-O) that compiles the full `std` crate graph (`core`, `alloc`, `std`, and their dependencies) from source on every run — no daemon, no prebuilt sysroot, no artifact cache. Correctness is verified end-to-end by differential parity with `rustc 1.99.1`.

## Capabilities

- **Full `std` from source** every build (~54k function bodies across `core`, `alloc`, `std`, `core_arch`, `core_simd`, `compiler_builtins`, `hashbrown`, `gimli`, `object`, `unwind`, `panic_unwind`).
- **Multi-crate Cargo builds** (`RUSTC=target/release/concorde cargo build`), build scripts, native libraries, and `#[test]` harnesses.
- **Language features**: proc macros (parallel macro hosts with shared world), unwinding (`catch_unwind` + Mach-O compact unwind / LSDA), coroutines & `async`/`await`, SIMD/SVE & `core_arch` intrinsics, `f16`/`f128`, closures, trait objects, drop elaboration, and const evaluation.
- **GPU + CPU architecture**: Apple Silicon Metal compute shaders for lexing, body parsing, name resolution, type collection, bulk interning/probing, and codegen, orchestrated with unified-memory flat columns and the bounded GPU stage interpreter (`concorde_gpu::stage`, `concorde_gpu::awake`).

## Workspace

`crates/concorde-*` is the entire compiler workspace:

- `concorde-gpu`, `concorde-cpu`: Metal runtime, bounded fuel safety model, stage interpreter, keep-awake lease, CPU thread pool, timeline tracing.
- `concorde-load`, `concorde-lex`, `concorde-syntax`, `concorde-expand`, `concorde-resolve`, `concorde-ty`, `concorde-front`: source loading, lexing, parsing, macro expansion, name resolution, type interning, signature collection, and trait solver.
- `concorde-check`, `concorde-layout`, `concorde-lower`, `concorde-codegen`, `concorde-driver`: body type checking, rustc-compatible layout, monomorphization/lowering, copy-and-patch ARM64 Mach-O codegen + ad-hoc signing, and the `concorde` CLI / `rustc` shim.
- `concorde-oracle`, `concorde-testkit`: `rustc 1.99.1` fact dumper and differential test runner.

## Building & Testing

```sh
cargo build --release
crates/concorde-driver/tools/gates.sh
```

GPU tests run one process at a time (`--test-threads=1`) under the safety bounds in [docs/GPU-SAFETY.md](docs/GPU-SAFETY.md).

## Docs

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — metric, principles, workspace layout, Cargo & proc macros, GPU safety rules.
- [docs/MIDDLE.md](docs/MIDDLE.md), [docs/TYPES.md](docs/TYPES.md), [docs/LOWER.md](docs/LOWER.md) — middle-end, type system rules, lowering.
- [docs/GPU-FIRST.md](docs/GPU-FIRST.md), [docs/MEGAKERNEL.md](docs/MEGAKERNEL.md), [docs/GPU-SAFETY.md](docs/GPU-SAFETY.md) — GPU-first design, stage interpreter, bounded command buffers.
- [docs/SPEED.md](docs/SPEED.md), [docs/FLOOR.md](docs/FLOOR.md), [docs/SIZING.md](docs/SIZING.md) — timings, machine floor, workload sizing.

License: GPL-3.0-or-later.
