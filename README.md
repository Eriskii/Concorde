# Concorde

A Rust compiler that runs on the GPU. The only metric is wall-clock time from `concorde build main.rs` to a runnable,
signed executable, with `core`, `alloc` and `std` compiled from source on every run, on Apple Silicon (Metal,
Mach-O). Correctness means the compiled program behaves exactly like rustc 1.99.1's build of it.

Status: in development. Lexing, parsing, module loading, macro expansion, name resolution, signature collection,
trait solving and a type-checker prototype work and are measured against rustc. Lowering, monomorphization and the
end-to-end driver are not done yet, so it doesn't compile programs yet. The copy-and-patch back end
(`crates/concorde-codegen`) already turns IR into signed Mach-O executables on the GPU.

## Docs

- `docs/ARCHITECTURE.md`: the metric, the speed strategy, GPU safety rules, crate layout, contracts.
- `docs/MIDDLE.md`, `docs/TYPES.md`: design of everything between the parser and the back end.
- `docs/SIZING.md`, `docs/CENSUS.md`: how much work std really is, measured with rustc.
- Each crate under `crates/` documents its own format (`FORMAT.md` and friends).

## Layout

`crates/concorde-*` is the compiler. `src/` is the frozen first version (written by another agent, not
representative of the current design); it will be deleted once the new pipeline compiles programs.

## Building

```sh
cargo build --release
cargo test --release -p concorde-lex -- --test-threads=1
```

GPU tests run one process at a time and must stay within the guard limits in `docs/ARCHITECTURE.md`.

License: GPL-3.0-or-later.
