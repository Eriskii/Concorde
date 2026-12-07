# ErisRustCompiler

A cold-start, data-parallel Rust compiler written in Rust and running on Apple Metal compute shaders.

No incremental caching crutches—designed to blast raw UTF-8 Rust source bytes straight through
whole-program flat-array GPU passes into dense, relocated 64-bit register bytecode with zero linker.

## Milestone 1 Performance (Apple M5 Pro, Cold Start)

Measured on a valid synthetic Rust codebase (also verified bit-for-bit against `rustc` output):

| Corpus | `rustc -O0` (CPU) | `ErisRustCompiler` (Metal GPU) | `ErisRustCompiler` (Wall) | Throughput (GPU / Wall) |
| :--- | ---: | ---: | ---: | ---: |
| 95K LOC (5,002 fns, 1.8 MB) | 1,137.8 ms | **3.35 ms** | — | **28.3M LOC/s** |
| 950K LOC (50,002 fns, 17.9 MB) | — | **8.89 ms** | **19.20 ms** | **106.9M / 49.5M LOC/s** (`2.01 GB/s`) |

Per-stage GPU breakdown on 950K LOC (6.58M tokens, 50,002 functions, 2.71M bytecode instructions):
- **Upload (unified memory):** `0.95 ms`
- **Stage 1 (16-state associative DFA lexer + prefix scans + brace depth + fn discovery):** `6.71 ms`
- **Stage 2 (parallel fn header extraction + lock-free GPU symbol hash table):** `0.81 ms`
- **Stage 3 (parallel parsing, mutability/arity checks & single-pass codegen across 50,002 fns):** `1.16 ms`
- **Stage 4 (1-thread-per-instruction packer & zero-linker call relocator across 2.71M insns):** `0.21 ms`

## Architecture

Each stage operates over flat Struct-of-Arrays (SoA) unified-memory GPU buffers (`StorageModeShared`)
with strict boundaries between stages so new Rust language features and backends slot in cleanly:

1. **Prefix Scan Primitives ([src/shaders/scan.metal](src/shaders/scan.metal))**:
   - 3-level hardware-SIMD (`simd_prefix_exclusive_sum`) `u32` exclusive scan (1,024 elements/threadgroup, up to 1B elements).
   - 3-level associative exclusive scan for 16-state DFA transition maps packed as 16×4-bit nibbles in a single `u64`.
2. **Parallel Lexer ([src/shaders/lexer.metal](src/shaders/lexer.metal))**:
   - 256-byte chunked 16-state DFA handling `//` comments, nested `/* /* */ */` block comments, escaped strings,
     hex/bin/oct/dec 64-bit integer literals, keywords, FNV-1a identifier hashes, and 1/2/3-byte operators with
     exact boundary synchronization across chunks.
3. **Structural Index & Symbol Table ([src/shaders/compiler.metal](src/shaders/compiler.metal))**:
   - Parallel brace-depth prefix sum, top-level item discovery, and lock-free open-addressing GPU hash table.
4. **Parallel Codegen & Relocator ([src/shaders/compiler.metal](src/shaders/compiler.metal))**:
   - Iterative (zero-recursion) Shunting-Yard expression parser with full Rust operator precedence,
     short-circuit `&&`/`||`, `let`/`let mut`, block shadowing, `if`/`else if`/`else` (both statement and
     expression forms), `while`, `loop`, `break`, `continue`, `return`, implicit tail returns, and nested calls.
   - 1-thread-per-instruction packer that compacts scratch buffers and relocates `OP_CALL` targets directly to
     final bytecode PCs (no `.o` files, no linker).
5. **Runtime ([src/vm.rs](src/vm.rs))**:
   - 64-bit sliding-window register bytecode VM (zero-copy call frames) + disassembler.

## Usage

```sh
cargo build --release

# Run GPU correctness suite (DFA boundary torture test, recursion, loops, short-circuiting, diagnostics, 100K LOC)
target/release/erisrustcompiler selftest

# Run 1M LOC cold-start GPU benchmark
target/release/erisrustcompiler bench --loc 1000000 --iters 5

# Compile & run a Rust file on GPU + VM
target/release/erisrustcompiler run path/to/file.rs main 42

# Disassemble GPU-emitted bytecode
target/release/erisrustcompiler disasm path/to/file.rs
```

## Roadmap (Extensible Multi-Stage GPU IR)

- **Milestone 2 (Flat GPU AST/HIR & Types)**: Split `compile_functions` into decoupled flat GPU `AstNode[]`/`TypeTable[]`
  passes with parallel Union-Find type inference, `struct`/`enum`/array layouts, and references.
- **Milestone 3 (Monomorphization & Borrow Checking)**: Parallel prefix-sum + gather generic instantiation and
  GPU Datalog borrow checking (Polonius).
- **Milestone 4 (Native ARM64 Backend & Lexer Speedup)**: Plug a direct Apple Silicon ARM64 machine-code emitter
  into Stage 4's prefix-sum sizing & relocation pass, and optimize Stage 1 lexing (`uint4` loads / fused scan)
  toward 250M+ LOC/s GPU throughput.
