# Concorde v2 architecture

Status: rebuild started 2026-12-08. The v1 code in `src/` (Gemini's) is frozen and will be deleted once v2
passes the 39 programs in `examples/`. Nothing new goes into `src/`.

## The metric

**Rust in, program out, as fast as possible.** The one number that matters is wall-clock time for a fresh
`concorde build main.rs` process, from start to a runnable signed executable on disk, with `core`/`alloc`/`std`
compiled from source on every run (a prebuilt std image may be added later as an option, but is never used for
benchmarks). Nothing in between has to resemble rustc or a textbook pipeline: fuse stages, skip representations,
get weird. Correctness is judged end to end against `rustc 1.99.1`.

Decisions (2026-12-08):
- Generated code only needs to be correct and roughly `rustc -O0`/`-O1` quality. Every millisecond goes to compile
  time. v1's optimizer is frozen and will not be ported.
- Checks that don't change the output program (borrowck, lints, most diagnostics) run off the critical path,
  concurrently with codegen. They still fail the build, and the binary is deleted on error.
- Benchmarks run with macOS's own Metal shader cache warm (OS-managed, like the page cache); the first-ever-run
  number is reported separately. No daemon: every build is a fresh process and eats device creation (~30 ms),
  overlapped with file I/O.

Finish line, measured against `rustc 1.99.1`:

1. Compile the real `core`, `alloc` and `std` from the toolchain's `rust-src` (1.99.1).
2. Compile real crates.io crates.
3. Pass rustc's own test suite (`tests/ui` at tag 1.99.1).
4. Self-host.

Targets: macOS ARM64 (Mach-O) first. Keep the design open to Linux and x86-64 later: nothing target-specific
above codegen.

## Speed strategy

- **Compile everything, every run** (decision of 2026-12-09). A build compiles the whole std graph the way
  `cargo -Zbuild-std` does: all of `core`, `alloc`, `std` and every crate they depend on (`compiler_builtins`,
  `libc`, `hashbrown`, `gimli`, `addr2line`, `object`, `miniz_oxide`, `memchr`, `rustc-demangle`, `std_detect`,
  `unwind`, `panic_unwind`, ...), including `core_arch` and `core_simd`. Every body is parsed, expanded, resolved
  and type-checked. Every non-generic function is lowered and code-generated, plus every generic instance the
  program and std need. Doing less work for a smaller program is not a speed strategy. The speed has to come from
  doing all of it fast, in parallel. Dead-stripping the final image is allowed, as `ld` does it, but only after
  everything has been compiled.
- **GPU first.** Per-body and per-item work runs on the GPU: parsing, expansion, resolution, type checking,
  lowering, codegen. CPU versions exist as the twins that GPU safety rule 0 requires, and for glue that is
  inherently serial. The CPU's cores work alongside the GPU (boot window, serial glue), not instead of it.
- **I/O.** Sources are read with parallel `load_files` straight into one Metal buffer; measured faster than mmap,
  because the driver wires mmapped pages on first GPU use (~8 ms per 64 MiB). The output executable *is* an
  mmapped file the GPU writes directly (2.3 ms vs 12 ms for buffer + `fs::write` at 64 MiB), including the
  code-signature page hashes (SHA-256 per page is embarrassingly parallel).
- **Overlap fixed costs.** Create the Metal device with `MTLCopyAllDevices`, not `MTLCreateSystemDefaultDevice`:
  the latter blocks on tccd and WindowServer (20 ms -> 6 ms hot, 38 -> 13 ms idle). Start it from a process-start
  constructor thread, alongside helper threads that pre-touch what Metal needs. Wake the GPU with a tiny blit.
  GPU clocks then need ~10 ms of compute load to ramp (the first ~8 ms run at ~1/5 speed), so run a small FMA
  "pump" while the CPU does early stages, and hand over real work only when it's ready. All of this is
  `concorde_gpu::boot`: the driver binary invokes `boot_at_start!()`. Boot-window CPU workers must run at utility
  QoS; at default QoS they delay device creation from ~5.5 to ~20 ms. Once the boot is done
  (`concorde_cpu::note_boot_done`) they must not: at utility other processes' threads take their cores first (the
  front 10-25 ms slower under load), so the pools go up to user-initiated (`concorde_cpu::after_boot`).
- **Copy-and-patch codegen.** Machine-code stencils per IR operation are produced once at build time (clang and
  our own assembler are fine at build time). At compile time the GPU does measure → scan → copy → patch. There is
  no instruction selection or register allocation search on the critical path.
- **Few round trips.** A CPU round trip costs ~0.2 ms; a dependent dispatch ~1 us. A running kernel and the CPU
  cannot see each other's writes until its command buffer ends, and a tiny round trip is mostly the GPU starting the
  work (95-117 us; 29-57 us while a one-thread lease keeps the GPU busy): `docs/MEGAKERNEL.md`. Stages encode into one
  command buffer, with counts kept on the GPU (`Len::device` + indirect dispatch, ~4.5 us per op). Read sizes
  back only when unavoidable; prefer worst-case-bounded allocation plus a GPU overflow flag.
- **Release builds only** for benchmarks and timing (debug objc2 adds ~1 s to device creation). The profile-guided
  build (`crates/concorde-driver/tools/pgo.sh`, trained on std builds) takes 4-10% off the CPU stages' work with the
  same output (`SPEED.md`, "Speed round four").
- **Measure every stage** in a per-run timing breakdown, so the critical path is always visible. `concorde build
  --timings` prints it as a scoreboard: wall ms per stage (marked cpu or gpu), how many bodies got through each stage,
  the most common failure causes per stage, and what was emitted; `concorde scoreboard [file.rs]` prints the same for a
  std hello world (by default) without stopping at failures. `CONCORDE_TRACE=<file>` writes the whole-process timeline
  (spans per thread, GPU command buffers, CPU and system time, page faults; `docs/SPEED.md`).

## Principles

1. **External oracles, held-out corpora.** Each stage is tested against something we did not write: `proc-macro2`
   (tokens), `syn` (syntax), `rustc` (everything else, by differential compile-and-run). Progress is measured on
   corpora we never tune against (rust-src, `tests/ui`, crates). No hand-picked showcase programs.
2. **GPU first.** Every pass over program data is a Metal kernel. The CPU does file I/O, orchestration, kernel
   launches, and reading back small counts. A CPU pass over program data needs an entry under "CPU exceptions"
   below with the reason; there are none yet.
3. **CPU twins are a safety harness, not an oracle.** Every GPU stage has a Rust CPU version, written first and
   proven to terminate (see "GPU safety"); the boot window also uses them. Agreement between our two versions
   is not a correctness test: correctness still comes from the external oracles in principle 1.
4. **Flat data.** Struct-of-arrays in `StorageModeShared` buffers, `u32` indices, no pointers. Names are interned
   symbol ids. A hash is only ever a hash-table key followed by a full equality check.
5. **Measure → scan → emit** for every variable-size output: count per item, exclusive scan, write at offsets.
6. **No silent caps.** If a kernel needs a bounded resource (an explicit stack, a per-item scratch slice), overflow
   is detected and reported as a compile error naming the limit, and the bound is generous. Dropping data on
   overflow is a bug.
7. **Deterministic.** Same input → byte-identical output, every run. Atomics may race for slots but the ids and
   order we expose must not depend on the race (e.g. intern symbols by rank of first occurrence).
8. **Small kernels.** Metal has no offline compiler here (no Xcode), so shaders compile at runtime. v1's giant
   libraries took 7+ minutes and 18 GB in `MTLCompilerService`. Rules: one stage = several small libraries; no
   `noinline` mega-functions; an out-of-line function takes its inputs by value or `thread const` reference and
   returns its outputs in a small struct, never writing its caller's memory through a `thread` reference (that makes
   results wrong now and then on this GPU: docs/GPU-SAFETY.md, "Out-of-line calls"); no recursion (Metal forbids it
   anyway); large per-thread state lives in device memory, not `thread` arrays. Each library must compile in under 1 s cold, built in isolation with
   `set_source_salt` (Metal's on-disk cache otherwise hides compile cost); every crate has a test that asserts it.
   Libraries are declared lazily and built in parallel with `prewarm`. Benchmarks state whether the shader cache
   was warm.
9. **Small files.** Target ≤ 400 lines per file, hard limit 600. One concern per file. No `pass_v15`-style files.
10. **Honest numbers.** Benchmarks time the whole pipeline the user would run, cold, and say what was measured.
11. **Intermediate oracles are dev tools.** Matching `syn`/`proc-macro2` helps debugging. Internal formats are
    designed for the fastest downstream consumption, not for resemblance to anything.

## Workspace layout

```
crates/
  concorde-gpu       Metal context, buffers, batches; primitives: scan, compaction, radix sort, segmented ops;
                 boot (`boot_at_start!` constructor, fast device, helpers, wake, clock pump)
  concorde-cpu       CPU-side shared pieces: page-aligned PageBuf with prefault, the thread pool (utility QoS while the
                 device boots), the process
                 allocator (per-thread small blocks, large blocks that grow in place), the timeline tracer
  concorde-lex       source files -> token stream + symbol table (GPU)
  concorde-syntax    token trees, AST arena, parser (GPU)
  concorde-testkit   corpora (rust-src, tests/ui, crates), rustc differential runner, reports
  -- later --
  concorde-expand    cfg, macro_rules, builtin macros, derives, proc macros (via our own JIT)
  concorde-resolve   module tree, imports, path resolution
  concorde-ty        type collection, inference, trait solving, const eval
  concorde-mir       typed MIR (CFG, places, drops, unwind) and MIR building
  concorde-borrowck  NLL / Polonius over MIR
  concorde-mono      monomorphization collection
  concorde-codegen   ARM64 by copy-and-patch stencils (reuses v1's instruction encoders to build stencils)
  concorde-link      Mach-O writer, codesign, libSystem dynamic linking (reuses v1's Mach-O + codesign)
  concorde-driver    CLI
```

Each crate's shaders live in `crates/<name>/shaders/`, registered into the shared `MetalContext` by a `register`
function. Pipelines are looked up by kernel name, so kernel names are prefixed with the crate (`lex_`, `syn_`, ...).

## Shared source model

The driver loads all files of a crate into one byte buffer `src: [u8]`. `file_start: [u32]` has `n_files + 1`
entries; file `f` is `src[file_start[f]..file_start[f+1]]`. Tokens never cross a file boundary. All spans are byte
offsets into `src`.

## Token contract (concorde-lex output)

One entry per token, struct-of-arrays, in source order:

| buffer   | type | meaning |
| -------- | ---- | ------- |
| `kind`   | u8   | `TokenKind` below |
| `flags`  | u8   | bit 0 `JOINT` (punct immediately followed by punct), bit 1 `RAW` (raw ident/lifetime), bits 2-3 doc style, bit 4 `INVIS` (expander-made invisible delimiter around an `expr`/`ty` fragment; consumers treat it as transparent) |
| `lo`,`hi`| u32  | byte range in `src` (doc comments: the whole comment) |
| `aux`    | u32  | Ident/Lifetime: symbol id. Literals: suffix symbol id or `NO_SYM`. Punct and delimiters: the ASCII char. Error: `error_code::*`. `0xFFFFFFF0`: `$crate` (its syntax context names the crate) |

`TokenKind`: `Ident`, `Lifetime`, `LitInt`, `LitFloat`, `LitChar`, `LitByte`, `LitStr`, `LitByteStr`, `LitCStr`,
`LitRawStr`, `LitRawByteStr`, `LitRawCStr`, `Punct`, `OpenParen`, `CloseParen`, `OpenBracket`, `CloseBracket`,
`OpenBrace`, `CloseBrace`, `DocComment`, `Error`. Whitespace and plain comments are dropped. Buffers are sized by `LexLimits` (capacity > count): the real token
count is `n_tokens[0]`, a GPU buffer, so later stages read it on the GPU without a CPU sync.

Punctuation is single-character with a `JOINT` flag, exactly like `proc_macro`. The parser glues `::`, `->`, `>>=`
etc. and can split them again (`Vec<Vec<u8>>`). This also matches what `macro_rules` needs. Lexing follows
`rustc_lexer` exactly, including its quirks (`x.0.1` lexes `0.1` as a float; the parser splits it, like rustc).

Tokens made by macro expansion are appended to the same buffers, with a parallel per-token syntax-context id
(`concorde-expand/FORMAT.md`).

Symbols: `sym_lo`, `sym_hi` (u32) per symbol give one occurrence of its text. Keywords and other well-known names
have fixed, pre-seeded ids listed in `concorde-lex/src/sym.rs`. `r#fn` has the symbol of `fn` plus the `RAW` flag.
Ids beyond the pre-seeded ones are assigned by rank of first occurrence (deterministic). Pre-seeded symbols that
never occur in the source have `sym_lo = sym_hi = u32::MAX`.

## Syntax (concorde-syntax)

1. **Token trees:** delimiter depth by scan, matching open/close pairs in parallel. Output `tree_match: [u32]`.
   Unbalanced delimiters are errors.
2. **AST:** one flat arena, pre-order. Per node: `head` (kind u16 + 16 flag bits), `parent: u32`, `size: u32`
   (subtree size, so children are contiguous and skippable), `tok_lo`/`tok_hi`, and a `u32` payload whose meaning
   depends on kind. A node's arena index is `scan(per-token node counts)[tok_lo] + j`, so units can be cut
   anywhere and bodies parsed later merge into the same arena. The node-kind list and payload meanings are in
   `crates/concorde-syntax/AST.md`; it covers all stable Rust 1.99 syntax plus the nightly syntax in `rust-src/library`.
3. **Parsing on the GPU:** the grammar is bytecode (assembled by a Rust DSL) run by a pushdown interpreter, one
   thread per unit, explicit stack in device memory (grows, then reports). Units are files, large `{}` item lists
   and item-aligned ~32-token chunks, processed in levels inside one command buffer. Bodies (fn bodies, const
   initializers, array lengths, discriminants) are opaque leaves listed in a body table, parsed later on demand
   by `parse_bodies` (long bodies are cut at statement, argument and arm boundaries into parallel units).
   The interpreter is latency-bound (~220 ns per grammar instruction per thread), so long units dominate.
4. Oracle: `syn` (full) parses the same file; both ASTs print to a canonical s-expression form and must match.
   Files `syn` rejects (some nightly syntax) are reported separately, not skipped silently.

## Later stages (designed when we reach them)

- **Expansion:** fixpoint rounds; each round expands every ready invocation in parallel, re-lexes or re-parses
  only the produced fragments, and re-resolves.
- **Names:** module tree plus import resolution as a parallel fixpoint; path resolution parallel per body.
- **Types:** item signatures in parallel per item, then inference per body (one thread or threadgroup per body).
  Global impl and trait tables are read-only GPU hash tables, and the trait solver uses an explicit stack.
  Const eval is a MIR interpreter on the GPU.
- **MIR:** typed CFG with places, drops and unwinding; borrowck as per-body bitset dataflow.
- **Mono and codegen:** mono as a worklist fixpoint; codegen per function (measure → scan → emit); Mach-O
  linking against libSystem (std needs libc).

## Several crates

A build compiles every crate the program links from source, in the one process that writes the executable: the std
graph (`concorde-load`'s `STD_GRAPH`), the library crates the program names, and the program's own crate. No crate is
compiled on its own and kept. A library's build, `concorde build lib.rs --crate-type lib` (any library type, or
`#![crate_type = ".."]`), compiles nothing and touches no GPU: it writes a manifest (`lib<name>.rlib` in `--out-dir`,
or `-o`; text, `concorde-lib 1`, `concorde-driver/src/libs.rs`) naming the crate's root source, crate name, edition,
cfgs, overflow checks, `--extern`s, `-L` directories, compile-time environment (`--env-set`, and the `CARGO_*` and
`OUT_DIR` of its build) and `-l` libraries. A program's build reads the manifests of its `--extern name=PATH`s (a
manifest, or a `.rs` source taken with the program's own settings) and of the crates its `extern crate name;` items
find in its `-L` directories (`libname.rlib`), follows their own externs, and loads them all with the std graph. One
library named by `.rlib` and by `.rmeta` (Cargo gives libraries the `.rmeta` of a dependency and the binary its
`.rlib`) is one crate (`libs.rs`, the walk keys a manifest by its path without that extension).

- **Crate ids and the graph.** The loader's crates are the 25 std graph rows, then the libraries
  (`LoadOptions::libs`, in the order the driver found them), then the program's crate, always last. A library's row
  is built like the program's: its dependencies (the resolver's extern prelude and the expander's macro search
  order) are the sysroot crates (`core`, `alloc`, `std`, `libc`, `test`, ...; the front drops the ones not loaded)
  and its libraries under their extern names. Every later stage is generic over crates (std has twenty): one arena
  range per crate, a cfg set per crate, the edition per crate (keyword marking in the loader and the expander,
  the resolver's paths and injected prelude), `#![no_std]` / `#![no_core]` read from each root.
- **Names.** A crate's name is `--crate-name`, else `#![crate_name]`, else its file stem; the name it is imported
  under may differ (`--extern alias=libfoo.rlib`, `aux-crate: alias=foo.rs`). `type_name`, `module_path!`, def paths
  and v0 symbols spell the crate name. A crate built with `-C metadata` (every crate Cargo builds) has a disambiguator in
  its symbols' crate root (`libs::disambiguator`, a hash of the name and the values, recorded in its manifest), so two
  crates of one name in one build (two versions, or a dependency named like a std graph crate: `memchr`, `libc`,
  `hashbrown`) never share a symbol; the std graph's crates have none.
- **`extern crate`, the extern prelude, `$crate`.** `extern crate name [as alias];` resolves through the crate's
  extern prelude, and an `extern crate` at the root adds to it, as in rustc (the front puts the root's items into the
  extern prelude it gives the resolver, `inputs.rs`; the resolver's own table of them, `dyn_ext`, filled in the GPU's
  order, held 32 rows and cut the rest silently, which left serde_json's `extern crate serde_core as serde;` out now and
  then in the world of a program and its macro host: it now has a row per extern prelude entry, at least 32, and past
  that the run is repeated with a larger one); one in a block (serde_derive's `const _: ()
  = { extern crate serde as _serde; .. }`) binds its name in that block only. A crate found through `-L` is in the
  extern prelude of the crate that names it (rustc adds it only through the `extern crate` item: a difference only
  for programs rustc rejects). `$crate` names the crate of the macro's definition through hygiene (the expander's
  syntax contexts, `Hygiene::ctx_crate`), as for std's macros.
- **Macros across crates.** `#[macro_export]` macros are exported by `(crate, name)`; a bare macro name looks at the
  textual scope of its crate, then the exported macros of the crate and its dependencies (std first): what `#[macro_use]
  extern crate` and 2018's `use krate::mac;` give a program rustc accepts; `krate::mac!` and `$crate::mac!` go to that
  crate's exports. A library's `#[macro_use]` that shadows one of std's prelude macros is not modelled.
- **Files.** `file!()` and panic locations name a library's files from its root as named on its own command line (the
  manifest's `given`), as rustc embeds the path it compiled the library with.
- **Flags per crate.** Edition, cfgs (`debug_assertions`, `overflow_checks`, `ub_checks` from its codegen options) and
  its arithmetic's overflow checks (lowering's `LibKrate`) are each crate's own; the panic strategy and the native link
  are the program's (plus the libraries' `-l`s and `#[link]`s).
- **Linking.** Every library is linked, with the std crates it needs; its functions' failures fail the build as the
  program's do, and its `#[no_mangle]` / `#[export_name]` fns, `#[panic_handler]` and externally implementable items
  count as the program's.
- **Cost.** A library is one more crate of the std graph's kind: the same stages run once over all crates, so a build
  with libraries costs what the same code costs in one crate (`docs/SPEED.md`, "Several crates").

**Cargo** (`concorde-driver/src/rustc.rs`). `RUSTC=path/to/concorde cargo build` (or `cargo run`): the
driver takes rustc's command line when its first argument is not one of its own commands (or after `concorde rustc`).
`-vV` prints rustc 1.99.1's lines plus a `concorde:` line naming the executable (Cargo hashes them into fingerprints and
`-C metadata`, so a rebuilt compiler rebuilds everything and rustc's artifacts are never taken for ours); `--print`
answers `cfg` (rustc's list for this target), `sysroot`, `file-names`, `crate-name`, `split-debuginfo` and the like;
the default edition is rustc's (2015). A library invocation (`--crate-name foo --edition 2021 src/lib.rs --crate-type lib
--emit=dep-info,metadata,link -C metadata=H -C extra-filename=-H --out-dir target/debug/deps -L dependency=..
--extern bar=../libbar-H.rmeta --cfg 'feature="x"'`) writes its manifest under every name its `--emit` asks for
(`libfoo-H.rlib`, `libfoo-H.rmeta`; `libfoo-H.dylib` for a proc-macro crate), the `-C metadata` and the environment of its build (`CARGO_*`, `OUT_DIR`, a build
script's `rustc-env`) in it, a `foo-H.d` dep-info listing every source of the crate (the loader's module walk of that
crate alone, its cfgs applied: Cargo's freshness check), and rustc's JSON artifact notices; it starts no GPU work (the
boot constructor asks `wants_gpu` first) and takes about 5 ms. The program's invocation compiles the whole graph from
source, as `concorde build` does, and writes its dep-info. Build scripts are programs: Cargo builds and runs them, and
passes what they print (`rustc-cfg` as `--cfg`, `rustc-env` in the environment the manifest records, `OUT_DIR` files read
by `include!(concat!(env!("OUT_DIR"), ..))`). As a stable compiler, a crate root's `#![feature]` (also through a
`cfg_attr` that holds) is E0554 unless `RUSTC_BOOTSTRAP` allows it, which is what nightly probes like anyhow's test.
Errors go out as JSON diagnostics under `--error-format=json`. A library's manifest goes under rustc's file name for its
crate type (`libfoo-H.rlib`; a proc-macro crate's `libfoo-H.dylib`, which Cargo names in the program's `--extern`), so a
program with proc-macro dependencies builds its macro host as `concorde build` does (below). What is not modelled: a
library is checked only when a program that links it is built, so a probe (autocfg's `--emit=llvm-ir` of a snippet on
stdin) always succeeds unless the feature gate fails; `cargo check` builds the program (that is the check).
The corpus of real crates is `crates/concorde-driver/tests/cargo/` (`tools/cargo_corpus.py`, results in its
`RESULTS.md`).

**Cargo, later** (designed, not built). Cargo runs `rustc --crate-name foo --edition 2021 src/lib.rs --crate-type lib
--emit=dep-info,metadata,link -C metadata=H -C extra-filename=-H --out-dir target/debug/deps -L dependency=.. --extern
bar=target/debug/deps/libbar-H.rlib --cfg 'feature="x"'` per library, then the same for the binary. With a
rustc-compatible entry point (`RUSTC=concorde-rustc`: rustc's flags, `--emit`, `--print`, `-vV`), each library
invocation writes its manifest under every name cargo expects (`libfoo-H.rlib`, `libfoo-H.rmeta`) and a `.d` dep-info
file listing its sources (the loader knows them: `Loaded::files`), capturing `CARGO_*` and `OUT_DIR`; the binary's
invocation compiles the whole graph from source in one process. `-C metadata` becomes the crate disambiguator in
symbols (two versions of one crate). Build scripts are binaries, built and run like any program. Proc-macro crates
are compiled into the build's macro host (below).

## Proc macros

A proc-macro crate is host code: its macros run while the program's crates expand. Its own build (`concorde build
pm.rs --crate-type proc-macro`) writes a manifest like any library's (`type proc-macro`). A program whose library graph
holds proc-macro crates is built in one `concorde` process with its *macro host* (`concorde-driver` `pm/`), everything
from source. By default the two share one world (`pm/share.rs`, below); the two builds described next are what the
shared world is made of, and what runs when it cannot be shared (`CONCORDE_PM_SHARE=0`, a host whose crates use proc
macros of their own, `--test`):

1. **The macro host.** The std graph, `proc_macro` and `rustc_literal_escaper` (rustc's library sources), the
   proc-macro crates with their own libraries, and a generated root (`host.rs`, which links the `i`th proc-macro crate
   as `__concorde_pm_i`: two of them may share a crate name, two versions `-C metadata` apart) go through the whole
   pipeline into an executable in a scratch directory, on a thread of their own. Its front sends the macro list as soon
   as its item rounds have made it (`Options::pm_decls`), and the program's build starts then. The expander gives each proc-macro crate `__concorde_proc_macros`, listing its
   `#[proc_macro]`, `#[proc_macro_attribute]` and `#[proc_macro_derive(Name, attributes(..))]` fns after `cfg` and
   `cfg_attr` (rustc's proc-macro harness; `concorde-expand` `procmacro/decls.rs`) with their `Client`s
   (`proc_macro::bridge::client::Client::expand1/2`). The root's `main` is the *server* of rustc's bridge
   (`concorde-driver/pm/server.rs`, Rust compiled into the host): it owns token streams (rustc's internal shape:
   glued operators, `Alone`/`Joint`/`JointHidden` spacing, doc comments, lifetimes), spans and diagnostics, answers
   the 32 methods of 1.99.1's `with_api!` in its byte encoding, and calls each macro through its `Client`'s
   `extern "C" fn(BridgeConfig) -> Buffer` on the host's main thread (rustc's same-thread strategy). `quote!` is a
   compiler builtin in rustc (`proc_macro::quote::quote` run as a proc macro); here it is an expander builtin
   (`builtins/quote.rs`, a port), so the host build needs no host.
2. **The program.** Each proc-macro crate is a *stub crate* of the program's graph whose root holds one
   `#[macro_export] macro_rules!` per macro of the list, so `extern crate`, `use pm::Derive`, `#[macro_use]` and paths
   find them as other macros; the libraries only the macro crates need are left out. Its front runs while the host is
   built: the expander holds the proc macros back until nothing else is left to expand (the order is fixed, so the
   output does not depend on when the host comes up), the bodies of every crate that cannot see their outputs (the std
   graph, the libraries that do not use the macro crates) are parsed and expanded meanwhile, and its threads take only
   the cores the host's build leaves (`Utility`) until the proc macros' turn. Then the first invocation waits for the
   host: the driver starts it (a child process; requests on its stdin, answers on a pipe of their own, so a macro's
   printing reaches the compiler's stdout and stderr) and checks that it lists the same macros. The program's back end
   starts only once the host is up (an error of the host's build fails the program's). The expander (`concorde-expand` `procmacro/`) sends an invocation of a stub's macro to the host:
   function-like calls in item rounds and in bodies, attributes on items (the item is replaced by the output) and on
   statements and expressions in bodies (rustc's `proc_macro_hygiene`: a `let` or macro statement, an expression
   statement, or the leftmost operand when it is a binary operator's, as rustc's parser attaches them), derives
   (their outputs follow the builtin derives' output, one expansion per item). The input is rustc's token trees: a
   derive's item configured as `cfg_eval` does (`cfg`-false parts gone, `cfg_attr` applied, `#[derive]` removed), a
   token's spacing from the text after it where it was lexed, its span its bytes, syntax context and file. Output
   tokens get their span's syntax context; text the output adds keeps its span (another macro sees it, and a panic's
   `Location` names its place). While a macro runs the host asks the compiler only what needs it: lexing text
   (`TokenStream::from_str`, `Literal::from_str`, with the expander's lexer), where a span is (line, column, file,
   source text), a span's parent, whether a non-ASCII string is an identifier, and an expression's expansion
   (`TokenStream::expand_expr`: its macro calls expanded in scratch tokens, builtins and `macro_rules!` macros but not
   proc macros, whose host is busy; a literal is the only success, as in rustc).

**Spans and hygiene.** Each expansion takes two contexts: mixed site (a semi-transparent mark on the call's context,
as `macro_rules!`'s) and def site (an opaque mark); call-site spans keep the call's own context. `quote!`'s tokens
get the def site's span (rustc's context for them). `Span::start`, `end`, `join`, `resolved_at`, `subspan`, `byte_range`
are computed in the host; `parent` asks the compiler for the invocation of the macro whose expansion made the span's
context (its path through the closing delimiter of `path!(..)`, with the invocation's context), `source` follows the
parents to a span of the source. Not as rustc: a fragment substituted for `$e:expr` keeps its tokens' spans (rustc
gives its invisible group the span of `$e` in the definition, in the expansion's context).

**Why a host process, not the alternatives (measured).** (a) The server in the compiler, the macro in the host,
every bridge call a pipe round trip: a function-like macro of a few tokens costs 0.2 ms per invocation with two round
trips (a reader thread and a channel on the compiler's side); a derive makes tens to thousands of bridge calls
(`to_string`, iteration, building trees), so its time would be round trips. With the server in the host a call is a
function call, and only the invocation and the rare compiler requests cross the pipe (0.6-1.4 ms per derive of the
measured program, one request each). (b) `dlopen`ing a Concorde-built dylib into the compiler: no dylib writer yet, a
macro that crashes takes the compiler down, and one that loops forever cannot be stopped without ending it. (c) The
IR interpreter (`concorde-lower` `interp.rs`): built for constants (no allocator, thread-locals, unwinding or libc
calls, which the bridge's client side uses: `thread_local!` bridge state, `catch_unwind`, `Vec`, `String`), and an
interpreter's speed per step on code that runs per token. The host is a plain program: it never touches the GPU.
A request without an answer within `CONCORDE_PROC_MACRO_TIMEOUT` seconds (default 120) stops the host and fails the
build naming the macro; a host that dies fails it with its signal.

**Proc macros that use proc macros.** A host's build is a build like the program's: the proc-macro crates its own
crates use (a proc-macro crate that derives with another, a library such as `darling` that the macro crate links and
that uses `darling_macro`) get a host of their own, built beside it the same way, and are stub crates in it; the crates
it serves are real (`pm::used` walks from the root and does not go into a proc-macro crate's dependencies). A crate a
host both serves and uses is reported as not supported.

**One world for the program and its host** (`pm/share.rs`, `concorde_front::run_shared`). The world's crates are the
std graph (with `proc_macro`), the host's (its libraries, the proc-macro crates, its generated root), then the
program's (its libraries, a stub crate per proc-macro crate, the user crate), loaded and expanded by one front:

- *Front.* The program's crates wait (`Expander::pm_hold_crates`) while the host's crates expand; the macro lists
  (`expand_proc_macro_decls`) then fill the stub crates (`Expander::pm_fill`: their `macro_rules!` as an expansion of
  each stub's root, the program's files scanned again for attribute macros), the program's crates expand but their
  proc macros, and every body that cannot see a proc macro's output is parsed. The host's world, every crate up to its
  root, is spliced, resolved and collected (`splice`'s crate limit) and goes to the host's back end (the build of
  `pm/mod.rs`'s first step, on the same thread), which writes the host; it is started, and the front goes on with the
  program's proc macros and the remaining bodies, then splices, resolves and collects the whole world. The host's
  world is a prefix of it: the same nodes (the program's crates are spliced last) and the same defs (numbered in node
  order); collect's types are not (it interns round by round, so the program's types fall between the host's).
- *Check.* The program's check takes the host's typed bodies of the crates it links (the std graph) instead of checking
  them again: `concorde_check::remap` spells the host's types again in the program's interner (in id order, on one
  thread), maps the defs the host's check made up (its opaque types by parent and node, its closures to numbers no
  checker gives out), and rewrites the bodies and signature consts on threads; only the program's own bodies are
  prepared and checked, with param envs of their own. `CONCORDE_PM_SHARE=front` checks everything again.
- *Lowering.* The program's lowering starts from the host's (docs/LOWER.md, "On the macro host's lowering",
  `concorde_lower::prior`): the host's merged module is its base (as lowering left it: what the host's code generation
  changed in it is undone), a key the host lowered is the host's function (found by its canonical form, written in the
  host's terms), and only the program's roots and the instances the host does not have are lowered; the replay of what
  `main` reaches and the strip plan run over both. The host's typed bodies are rewritten into the program's interner
  only when lowering reads one (`remap::LazyBodies`). The host's back end runs on a thread of its own and lowers in
  two parts (`back::Handoff`): what its `main` reaches, which its executable is made from (the host starts and the
  program's front goes on), then the rest on top of that beside the program's front, which the program's lowering
  starts from (docs/LOWER.md, "The host's own lowering in two parts"). Every std body is still lowered once per run, and the program's
  executable keeps what it reaches (its data image holds the host's data too). `CONCORDE_PM_SHARE=check` lowers
  everything again (a program whose `#[panic_handler]`, `#[global_allocator]`, exported fns, `-C panic` or overflow
  checks differ from the host's does too; the host's overflow checks, which std's `#[rustc_inherit_overflow_checks]`
  fns follow, are its proc-macro crates' when they agree, as rustc instantiates those fns in each proc-macro crate: a
  Cargo release build's proc macros and program agree, and its program starts from the host's lowering).
- *Code generation.* As for any program, over the whole module.

`CONCORDE_PM_SHARE_CHECK=1` compares the host's world with the start of the whole world (nodes, defs, collect's types).

**Cost.** With the shared world the std graph is loaded, expanded, parsed, resolved, type-checked and lowered once
(each executable gets its own code generation), and the program's world is spliced, resolved and collected whole
(docs/SPEED.md, "One world for a program and its macro host", "Lowering on the macro host's", "The macro host's
lowering in two parts"). Measured: a program of ten structs with a small derive 336-349 ms against 258-262 ms with the
same impls written by hand, 1.28-1.35x (main before the two parts: 377 ms, 1.47x; medians of 9 interleaved builds, load
10-19, GPU-lock waits taken out). What remains: the host's tables, check and the lowering of what its `main` reaches are
on the critical path, then the program's world: its proc macros, splice, resolve and collect over the whole world, the
tables, the remap of the host's types, the program's own lowering and code generation.

## Future: resident mode and what fast compiles enable

Not on the current path, but stages should not rule these out.

- **REPL.** A resident session boots the GPU once and keeps std loaded, expanded, resolved and its signatures
  collected, as session state. Each input type-checks against that state, compiles only newly reachable bodies,
  and runs from executable memory (`MAP_JIT`) instead of a Mach-O file. The target is about 1-2 ms per line.
  REPL semantics (values living across inputs, redefinition, printing) can borrow from evcxr. Design
  implications now: type checking and lowering should accept "more bodies against existing state", and codegen
  should be able to emit into memory.
- **Other things it enables:**
  - shebang Rust scripts (`#!/usr/bin/env concorde`) that start faster than Python
  - hot-swapping function bodies in a running program
  - full compiler diagnostics on every keystroke
  - runtime specialization: generate Rust for data (a regex, a query) and compile it on the spot
  - mutation testing and compiler fuzzing at thousands of builds per second
  - running all of `tests/ui` or crater-style crates.io sweeps locally in seconds

## CPU exceptions

1. **The boot window** (approved 2026-12-08). Until the device exists and its clocks have ramped, the GPU is
   slow or unavailable, so all CPU cores run the early stages: read, lex (`concorde_lex::cpu`, 2.8 ms for
   core+alloc+std), header-parse (`concorde_syntax::cpu`, 2-4 ms), module loading and cfg (`concorde-load`), and
   whatever else wins there. They write into page-aligned memory that is wrapped as Metal buffers without a copy.
   CPU versions are Rust (never C++) and byte-identical to the GPU versions, enforced by tests. Whatever finishes
   fastest wins.

## GPU safety (read this first)

On 2026-12-09 a test kernel ran ~100 s on the GPU while other agents also ran GPU tests. WindowServer starved and
macOS rebooted the user's machine. The same day it happened again: the watchdog aborted the runaway test five
times, but **aborting a process does not stop a kernel already running on the GPU**, and the agent kept retrying,
stacking runaway kernels until the machine rebooted. Rules:

0. **Never run an unproven kernel on the GPU.** A new GPU stage is written in Rust for the CPU first, and that
   version must terminate on every test input with measured iteration counts. Only then is the kernel written,
   with loop budgets derived from those measured maxima. Its first GPU runs use tiny inputs and
   `CONCORDE_GPU_MAX_MS=100`. The CPU version stays as the twin it is tested against.
1. **After any watchdog abort, stop.** The guard writes a tripwire file, and every later GPU context refuses to
   start until the lead has reviewed the kernel and deleted it. Agents never delete it and never retry.

2. **Every loop in a kernel has an iteration budget** (fuel) that ends the loop and reports overflow through a
   status word. No `while` that relies on convergence alone. Fixpoint drivers cap rounds and report
   non-convergence.
3. **Keep command buffers short.** Each one should do well under 100 ms of GPU work by construction (fuel x step cost
   x threads, `concorde_gpu::safety`); split big work into several. `docs/GPU-SAFETY.md` has the cost model, the fuel
   model every kernel converts to (`FUEL_MSL`: a cap per thread, a pool per command buffer) and the inventory of every
   kernel's worst case. Paths not bounded yet run only with `CONCORDE_GPU_UNBOUNDED=1`.
4. **`concorde_gpu::guard` is always on:**
   - One process at a time holds the GPU (cross-process lock; others wait).
   - A command buffer over `CONCORDE_GPU_MAX_MS` (default 1000) of GPU time is an error.
   - A wait longer than `CONCORDE_GPU_ABORT_MS` (default 60000) aborts the process. It was 5000 until 2026-12-12,
     when every default-path command buffer got a worst case within 50 ms in the conservative model
     (`docs/GPU-SAFETY.md`): a long wait is then other processes' GPU work, not ours (the user: "gpu can take longer
     as long it doesn't break the system again").
   - A batch committed with `commit_notify` (completion callback instead of a blocking wait) is watched from its
     commit on, still counts against `CONCORDE_GPU_MAX_MS` alone, and at most `MAX_IN_FLIGHT` (2) are pending at once.
   - On an abort, the tripwire note and stderr say for every command buffer in flight whether it was queued or
     running, for how long and with which kernels, and how long the process waited for the lock
     (`crates/concorde-gpu/src/flight.rs`; docs/GPU-SAFETY.md, "Queued or running").
   - Never raise these limits to make a test pass. Fix the kernel.
5. **No concurrency stunts.** Never run dozens of GPU processes at once, and keep stress tests CPU-only or small.
6. **Never attach debuggers or samplers** (`lldb`, `sample`, `dtrace`, Instruments). They pop a Developer Tools
   dialog on the user's screen. Debug from inside the process (watchdog threads, status words, logging).

## Working rules for agents

- Work only inside your assigned crate(s). Do not edit `src/` (v1), other crates, or this file. Propose contract
  changes in your report instead.
- Do not commit; the lead reviews and commits.
- Never run the v1 binary (`target/release/erisrustcompiler`): its shader compile can take 18 GB.
- If a Metal compile takes more than a few seconds, stop and shrink the kernel. Check `MTLCompilerService` RSS with
  `ps` if in doubt.
- `cargo` is not on PATH; use `export PATH="$(dirname $(rustup which cargo)):$PATH"`.
- Run `cargo fmt` (120 columns, from the monorepo `rustfmt.toml`) and keep `cargo clippy` clean for your crate.
