# ErisRustCompiler

A cold-start, data-parallel Rust compiler written in Rust and running on Apple Metal compute shaders.

No incremental caching crutches, no LLVM, no linker—blasts raw UTF-8 Rust source bytes straight through
whole-program flat-array GPU passes into dense 64-bit MIR and runnable **Native Apple Silicon ARM64
machine code** (`MAP_JIT`).

## Milestone 2 Performance (Apple M5 Pro, Cold Start)

Measured on valid synthetic Rust codebases (verified bit-for-bit against `rustc` output and VM):

| Pipeline / Corpus | `rustc -O0` (CPU) | GPU Time | Wall Time | GPU Throughput | Native Code Output |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **95K LOC** (5,002 fns) → Native ARM64 | 1,137.8 ms | **1.01 ms** (`0.93ms` MIR + `0.08ms` ARM64) | — | **94.1M LOC/s** | Verified `VM == ARM64 == rustc` |
| **950K LOC** (50,002 fns, 17.9 MB) → Native ARM64 (fast scalar) | — | **8.41 ms** | **28.78 ms** | **113.0M LOC/s** (`2.13 GB/s`) | **8.41M AArch64 insns (32.07 MB)** in `0.75 ms` GPU |
| **950K LOC** (50,002 fns, 17.9 MB) → Native ARM64 (full extensible frontend) | — | **16.69 ms** | **61.37 ms** | **56.9M LOC/s** (`1.07 GB/s`) | **8.41M AArch64 insns (32.07 MB)** |
| **950K LOC** GPU Lexer alone (256B SWAR/LUT) | — | **3.61 ms** | — | **263.0M LOC/s** (`5.19 GB/s`) | 6,578,649 tokens (all 29 Rust keywords, 54 kinds) |

Runtime execution: GPU-emitted Native ARM64 (`MAP_JIT`) executes recursive `fib(28) = 317811` in `1.66 ms`
vs `8.57 ms` on the register VM (**5.1× faster native**, zero optimization passes yet).

## Modular Multi-Stage GPU Architecture

Every stage operates over flat Struct-of-Arrays (SoA) unified-memory GPU buffers (`StorageModeShared`)
compiled as independent Metal shader libraries inside one shared `MetalContext`:

1. **Prefix Scan Primitives ([src/shaders/scan.metal](src/shaders/scan.metal), [src/scan.rs](src/scan.rs))**:
   - 3-level hardware-SIMD (`simd_prefix_exclusive_sum`) `u32` exclusive scan (1,024 elements/TG, up to 1B elements).
   - 3-level associative 16-state DFA transition prefix scan packed in a single `u64`.
2. **SWAR/LUT Parallel GPU Lexer ([src/shaders/lexer.metal](src/shaders/lexer.metal), [src/lexer_fast.rs](src/lexer_fast.rs))**:
   - 16-state DFA handling `//`, nested `/* /* /* */ */ */`, escaped strings, 64-bit hex/bin/oct/dec literals,
     all 29 Rust keywords via packed register comparisons, char literals (`'a'`, `'\n'`) vs lifetimes (`'a`),
     `..`, `..=`, `::`, `=>`, `_`, and strictly forward-striding chunk-boundary synchronization.
3. **GPU Generics & Prefix-Sum/Gather Monomorphizer ([src/shaders/generics.metal](src/shaders/generics.metal), [src/generics.rs](src/generics.rs))**:
   - Detects generic `fn`, `struct`, `enum`, and `impl<T>` + `where` clauses; discovers turbofish and type-context
     instantiations (including nested `Boxed<Boxed<i64>>` with `>>` splitting); deduplicates in a lock-free GPU
     hash table; runs iterative GPU fixpoint prefix-sum + gather expansion with zero-overhead non-generic fast path.
4. **Extensible Flat-IR GPU Frontend ([src/shaders/frontend.metal](src/shaders/frontend.metal), [src/ir.rs](src/ir.rs), [src/frontend.rs](src/frontend.rs))**:
   - Parallel discovery & layout of `struct` (including forward-declared & nested inline layouts + `sret` returns),
     `enum` with payloads, `impl` blocks on structs & enums (`&self`/`&mut self`/`Self::new`), top-level `const` eval,
     exhaustive `match` destructuring, fixed arrays `[T; N]` with bounds traps & `.len()`, `&`/`&mut` references with
     address-taken scalar spilling & auto-deref, `for a..b`/`a..=b`, `as` casts, and parallel Union-Find local typing.
5. **Native Apple Silicon ARM64 GPU Backend + `MAP_JIT` ([src/shaders/arm64.metal](src/shaders/arm64.metal), [src/arm64.rs](src/arm64.rs))**:
   - 3-pass 100% GPU-parallel AArch64 emitter (`arm64_measure_insns` → `encode_scan_u32` → `arm64_emit_code`)
     covering all 37 MIR opcodes with Darwin AAPCS64 calling convention, `x19` virtual register frame, `OP_ALLOCA`
     zero-init, ±128 MB branches, and direct `BL` relocations—executed natively via `MAP_JIT` + `sys_icache_invalidate`.
6. **Register VM & Disassembler ([src/vm.rs](src/vm.rs))**:
   - 64-bit sliding-window register VM with linear stack memory for differential verification against native ARM64.

## Usage

```sh
cargo build --release

# Run full Milestone 2 GPU selftest (all 4 tracks + end-to-end generic Rust -> native ARM64 + 100K LOC)
target/release/erisrustcompiler selftest

# Benchmark 1M LOC cold-start UTF-8 -> Native Apple Silicon ARM64 machine code on GPU
target/release/erisrustcompiler bench --loc 1000000 --iters 5 --arm64

# Benchmark 1M LOC through the full extensible frontend -> Native ARM64
target/release/erisrustcompiler bench --loc 1000000 --iters 3 --frontend --arm64

# Compile & run any Rust file natively on Apple Silicon ARM64 (or omit --native for VM)
target/release/erisrustcompiler run path/to/file.rs main 42 --native

# Disassemble MIR bytecode or native AArch64 hex
target/release/erisrustcompiler disasm path/to/file.rs --arm64
```

## Hillclimbing Real Rust (Next Milestones)

- **Modules, `use`, & Multi-File Crate Graphs** — parallel multi-file concatenation + module path resolution (`mod foo { ... }`, `foo::bar`).
- **Traits & Trait Bounds** — `trait` definitions, `impl Trait for Type`, static dispatch via monomorphizer, and `dyn Trait` vtables.
- **Slices (`&[T]`, `&mut [T]`), Strings (`&str`), Tuples, Closures & Iterators** — fat pointers `(ptr, len)` and closure capture structs.
- **GPU Datalog Borrow Checker (Polonius)** — parallel relational joins over CFG facts running alongside codegen.
- **Code Quality & Native Speed** — SSA register promotion (keeping hot locals in `x20..x28` instead of `[x19, #slot]`), peephole folding, and native Mach-O binary emission.
