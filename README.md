# Concorde

A Rust compiler that runs on the GPU. The only metric is wall-clock time from `concorde build main.rs` to a runnable,
signed executable, with `core`, `alloc` and `std` compiled from source on every run, on Apple Silicon (Metal,
Mach-O). Correctness means the compiled program behaves exactly like rustc 1.99.1's build of it.

Status: in development. Every build compiles the whole std graph from source (core, alloc, std and their 17
dependency crates, about 54k function bodies), and std programs now build and run, matching rustc's output: hello world in about 0.3 s on an M5 Pro. All test
programs (`crates/concorde-driver/tests/m1`, `m2`, `m3`: 57 programs, including vec+sort, strings, hashmap, trait
objects and generics) match rustc. Not there yet: about 10% of std's functions still compile to stubs that
abort if called, panics abort instead of unwinding, there is no borrow checker, no proc macros, and rustc's own test
suite has not been run. `docs/SPEED.md` measures where the time goes and what it takes to beat rustc's 51 ms.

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
