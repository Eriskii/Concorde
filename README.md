# ErisRustCompiler

A cold-start, data-parallel Rust compiler built on Apple Metal compute shaders.

## Architecture

No incremental caching crutches—designed to compile from raw UTF-8 source bytes to executable
bytecode or native machine code in whole-program flat-array GPU passes:

1. **Parallel Lexing**: Byte classification and associative DFA prefix scans into flat SoA token arrays.
2. **Parallel Parsing**: Delimiter depth prefix sums and flat parent-vector ASTs (no recursive descent).
3. **Name Resolution & Typing**: GPU hash joins, lock-free parallel Union-Find, and GPU Datalog borrow checking.
4. **Monomorphization**: Parallel prefix-sum expansion and gather.
5. **Prefix-Sum Codegen**: Parallel instruction sizing, exclusive scan for exact addresses, and single-pass scatter emission with zero linker.
