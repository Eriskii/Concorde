# Concorde architecture

Concorde is a standalone, self-hosting Rust compiler with `rustc 1.99.1` semantics that runs on Apple Silicon (Metal
GPU + CPU, emitting signed Mach-O 64 and ELF64 executables, `cdylib`s, and `staticlib`s across 7 ARM64 & x86_64
targets).

## The metric

**Rust in, program out, as fast as possible.** The one number that matters is wall-clock time for a fresh
`concorde build main.rs` process, from start to a runnable signed executable on disk, with `core`/`alloc`/`std`
compiled from source on every run. Nothing in between has to resemble rustc or a textbook pipeline: fuse stages, skip
representations, get weird. Correctness is judged end to end against `rustc 1.99.1`.

Decisions:
- Generated code only needs to be correct and roughly `rustc -O0`/`-O1` quality. Every millisecond goes to compile
  time.
- Checks that don't change the output program (borrowck, lints, most diagnostics) run off the critical path,
  concurrently with codegen. They still fail the build, and the binary is deleted on error. Type errors fail the build
  as rustc's do (docs/TYPES.md, rules 240-259).
- Benchmarks run with macOS's own Metal shader cache warm (OS-managed, like the page cache); the first-ever-run
  number is reported separately. No daemon, no prebuilt std image, no on-disk cache of compiler results: every build
  is a fresh process and pays device creation, overlapped with file I/O.

Finish line, measured against `rustc 1.99.1`:

1. Compile the real `core`, `alloc` and `std` from the toolchain's `rust-src` (1.99.1).
2. Compile real crates.io crates.
3. Pass rustc's own test suite (`tests/ui` at tag 1.99.1).
4. Self-host.

Targets (`docs/TARGETS-1.0.md`, all 7 built in with zero external cross-linkers): `aarch64-apple-darwin` (host Mach-O),
`x86_64-apple-darwin` (Mach-O), `aarch64-unknown-linux-{gnu,musl}` (ELF64 dynamic PIE; `#![no_std]` `+crt-static` emits
zero-`PT_INTERP` static ELF), `aarch64-unknown-none` (bare-metal static ELF64), and `x86_64-unknown-linux-{gnu,musl}`
(ELF64 dynamic PIE; `#![no_std]` `+crt-static` emits zero-`PT_INTERP` static ELF).
Artifacts: `bin`, `--test`, `cdylib` (`.dylib`/`.so`), `staticlib` (`.a`), and Cargo `rlib`/`lib`/`proc-macro` manifests.

## Speed strategy

- **Compile everything, every run.** A build compiles the whole std graph the way `cargo -Zbuild-std` does: all of
  `core`, `alloc`, `std` and every crate they depend on (`compiler_builtins`, `libc`, `hashbrown`, `gimli`, `object`,
  `std_detect`, `unwind`, `panic_unwind`, ...), including `core_arch` and `core_simd`. Every body is parsed,
  expanded, resolved and type-checked. Every non-generic function is lowered and code-generated, plus every generic
  instance the program and std need. Doing less work for a smaller program is not a speed strategy. Dead-stripping
  the final image is allowed, as `ld` does it, after everything has been compiled.
- **GPU first & dynamic capabilities (`concorde_cpu::Capabilities`).** Hardware units (`CPU`, `METAL_GPU`, `ARM_NEON`,
  `ARM_CRC32`, `ARM_AES`, thread count) are auto-discovered once per process with zero hardcoded chip constants, or
  pinned at zero discovery cost via `--units <spec>` / `CONCORDE_UNITS=<spec>` (e.g., `all`, `cpu`, `cpu:16`, `gpu`,
  `no-gpu`, `no-neon`, `threads=N`). When `METAL_GPU` is enabled, `concorde-load` co-lexes large files on the GPU as
  soon as `concorde_gpu::boot::is_ready()` becomes true, per-body and per-item passes run on the GPU over flat
  unified-memory columns (`CommandBatch` + `Len::device`, `concorde_check::gpu2::co_check`), lowering merges shard
  ops/blocks on the GPU (`concorde_lower::gpu_merge`) concurrently with CPU `refs::replay`, dead-stripped codegen
  compacts live ops on the GPU by default (`concorde_codegen::compile::Backend::compile_stripped`), and
  `concorde_gpu::awake::Awake` keeps the GPU warm across the back-end pipeline (`docs/GPU-FIRST.md`, `docs/FLOOR.md`).
  With `CONCORDE_UNITS=cpu` (or `--units cpu`), body-parse, co-lexing, `co_check`, lower merge, codegen, and boot-time
  shader prewarm run CPU-only (borrowck is always CPU-only), while front-end resolve and type collection still require
  Metal GPU in v1.0.
- **Overlap fixed costs.** The Metal device is created with `MTLCopyAllDevices` (`MTLCreateSystemDefaultDevice`
  blocks on tccd and WindowServer) from a process-start constructor thread (`concorde_gpu::boot`,
  `boot_at_start!`), beside helper threads that pre-touch what Metal needs and prewarm pipelines. Boot-window CPU
  workers run at utility QoS (at default QoS they delay device creation from about 5.5 to 20 ms); after the boot the
  pools go up to user-initiated (`concorde_cpu::after_boot`).
- **Overlap stages.** Whatever does not depend on a stage's end runs beside it: every body flattened beside the
  front's last GPU stages, the tables beside every body's paths, the param env table beside the check, lowering's
  allocations beside the check, the front's world freed beside codegen (docs/SPEED.md, "The schedule").
- **Copy-and-patch codegen.** Machine-code stencils per IR operation are made once at build time. At compile time the
  back end does measure, scan, copy and patch: no instruction selection or register allocation search on the
  critical path.
- **Few round trips.** A CPU round trip costs about 0.2 ms, a dependent dispatch about 1 us (docs/MEGAKERNEL.md).
  Stages encode into one command buffer, with counts kept on the GPU (`Len::device` and indirect dispatch). Sizes are
  read back only when unavoidable; worst-case-bounded allocation plus a GPU overflow flag is preferred.
- **Release builds only** for benchmarks and timing. The profile-guided build (`crates/concorde-driver/tools/pgo.sh`)
  takes 4-10% off the CPU stages' work with the same output.
- **Measure every stage.** `concorde build --timings` prints the scoreboard (wall ms per stage, how many bodies got
  through each stage, the most common failure causes, what was emitted); `concorde scoreboard [file.rs]` does the same
  for a std hello world without stopping at failures; `CONCORDE_TRACE=<file>` writes the whole-process timeline
  (docs/SPEED.md, "How to measure").

## Principles

1. **External oracles, held-out corpora.** Each stage is tested against something we did not write: `proc-macro2`
   (tokens), `syn` (syntax), rustc's own facts (`concorde-oracle`), `rustc` (everything else, by differential
   compile-and-run). Progress is measured on corpora we never tune against (rust-src, `tests/ui`, crates).
2. **GPU first.** A pass over program data is a Metal kernel where the GPU wins; a CPU pass over program data is a
   twin, serial glue or an entry under "CPU exceptions" below.
3. **CPU twins are a safety harness, not an oracle.** Every GPU stage has a Rust CPU version, written first and
   proven to terminate ("GPU safety"). Agreement between our two versions is not a correctness test: correctness comes
   from the external oracles of principle 1.
4. **Flat data.** Struct-of-arrays in `StorageModeShared` buffers, `u32` indices, no pointers. Names are interned
   symbol ids. A hash is only ever a hash-table key followed by a full equality check.
5. **Measure, scan, emit** for every variable-size output: count per item, exclusive scan, write at offsets.
6. **No silent caps.** A kernel that needs a bounded resource detects overflow and reports it as a compile error
   naming the limit, and the bound is generous. Dropping data on overflow is a bug.
7. **Deterministic.** Same input, byte-identical output, every run and at any thread count. Atomics may race for
   slots but the ids and order we expose must not depend on the race (intern symbols by rank of first occurrence;
   place merged output by key, never by which thread made it).
8. **Small kernels.** Shaders compile at runtime (no offline compiler here), so: one stage is several small
   libraries, each compiling in under 1 s cold (built in isolation with `set_source_salt`; every crate has a test that
   asserts it); no `noinline` mega-functions; an out-of-line function takes its inputs by value or `thread const`
   reference and returns its outputs in a small struct, never writing its caller's memory through a `thread`
   reference (docs/GPU-SAFETY.md, "Out-of-line calls"); no recursion; large per-thread state lives in device memory.
   Libraries are declared lazily and built in parallel with `prewarm`.
9. **Small files.** Target at most 400 lines per file, hard limit 600. One concern per file.
10. **Honest numbers.** Benchmarks time the whole pipeline the user would run and say what was measured, under what
    load.
11. **Intermediate oracles are dev tools.** Internal formats are designed for the fastest downstream consumption, not
    for resemblance to anything.

## Workspace layout

```
crates/
  concorde-gpu       Metal context, buffers, batches, the guard; primitives (scan, compaction, radix sort, segmented
                     ops); keep-awake lease (`awake`); boot (`boot_at_start!`)
  concorde-cpu       CPU-side shared pieces: hardware capability registry (`Capabilities`/`Units`), three-tier `FastAlloc`
                     global allocator, page-aligned buffers, the thread pool, CRC32C hash maps (`FxMap`/`FxSet`),
                     timeline tracer (`CONCORDE_TRACE`), crash reports
  concorde-load      the crate graph, cfg, module discovery, lex and header parse of the whole std graph (boot window)
  concorde-lex       source bytes to tokens and symbols (bounded GPU lexer + CPU twin)
  concorde-syntax    token trees, the AST arena, the header and body parsers (GPU, CPU twin)
  concorde-expand    macro expansion: macro_rules, builtins, derives, proc macros, the test harness
  concorde-resolve   DefIds, module name tables, the import fixpoint, header and body paths
  concorde-ty        the type interner, item signatures (collect), the impl index, the CPU solver (incl. sound `Send`/`Sync`)
  concorde-front     the front half in one driver: load, expansion, parse, splice, resolve, collect
  concorde-check     body type checking (CPU; data-parallel GPU kernels in `gpu::punify` & `gpu2::co_check`)
  concorde-borrowck  CPU NLL borrow checker (enabled by default, incl. closure & `async`/`gen` bodies, runs beside lowering)
  concorde-layout    type layouts & ABI classification matching rustc 1.99 across all 7 ARM64 & x86_64 targets
  concorde-lower     typed bodies to codegen IR per instance, the mono worklist in shards, drops, const evaluation, library roots
  concorde-codegen   ARM64 + direct-reg x86_64 GPU/CPU stencil emitters, Mach-O + ELF64 (`elf.rs`, `elf_link.rs`), `cdylib`/`staticlib` (`libout.rs`), signing
  concorde-driver    the `concorde` binary: CLI (`build`, `check`, `cargo`, `--chip-test`, `scoreboard`), rustc shim, portable sysroot, diagnostics, proc macros
  concorde-oracle    rustc's own expansion, resolution, type and mono facts as text (FORMAT.md)
```

Each crate's shaders live in `crates/<name>/shaders/`, registered into the shared `MetalContext` by a `register`
function; kernel names are prefixed with the crate (`lex_`, `syn_`, ...). The stages and their contracts are in the
area docs: docs/MIDDLE.md and the front's `FRONT.md` (load to collect), docs/TYPES.md and `CHECK.md` (the check),
docs/LOWER.md (lowering), docs/LOOPS.md (loop passes and value ranges of the optimizer), `concorde-codegen/IR.md` (the IR
and the back end), the crates' `FORMAT.md`s.

## Shared source model

The loader reads all files of a crate into one byte buffer `src: [u8]`. `file_start: [u32]` has `n_files + 1`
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
`OpenBrace`, `CloseBrace`, `DocComment`, `Error`. Whitespace and plain comments are dropped. Buffers are sized by
`LexLimits` (capacity > count): the real token count is `n_tokens[0]`, a GPU buffer, so later stages read it on the
GPU without a CPU sync.

Punctuation is single-character with a `JOINT` flag, exactly like `proc_macro`. The parser glues `::`, `->`, `>>=`
etc. and can split them again (`Vec<Vec<u8>>`). Lexing follows `rustc_lexer` exactly, including its quirks (`x.0.1`
lexes `0.1` as a float; the parser splits it, like rustc). Tokens made by macro expansion are appended to the same
buffers, with a parallel per-token syntax-context id (`concorde-expand/FORMAT.md`).

Symbols: `sym_lo`, `sym_hi` (u32) per symbol give one occurrence of its text. Keywords and other well-known names
have fixed, pre-seeded ids listed in `concorde-lex/src/sym.rs`. `r#fn` has the symbol of `fn` plus the `RAW` flag.
Ids beyond the pre-seeded ones are assigned by rank of first occurrence. Pre-seeded symbols that never occur in the
source have `sym_lo = sym_hi = u32::MAX`.

## Syntax (concorde-syntax)

1. **Token trees:** delimiter depth by scan, matching open/close pairs in parallel (`tree_match: [u32]`). Unbalanced
   delimiters are errors.
2. **AST:** one flat arena, pre-order. Per node: `head` (kind u16 + 16 flag bits), `parent: u32`, `size: u32`
   (subtree size, so children are contiguous and skippable), `tok_lo`/`tok_hi`, and a `u32` payload whose meaning
   depends on kind. A node's arena index is `scan(per-token node counts)[tok_lo] + j`, so units can be cut anywhere
   and bodies parsed later merge into the same arena. Node kinds and payloads: `crates/concorde-syntax/AST.md` (all
   stable Rust 1.99 syntax plus the nightly syntax in `rust-src/library`).
3. **Parsing on the GPU:** the grammar is bytecode run by a pushdown interpreter, one thread per unit, explicit stack
   in device memory. Units are files, large `{}` item lists and item-aligned chunks, processed in levels inside one
   command buffer. Bodies are opaque leaves listed in a body table, parsed later by `parse_bodies` (long bodies cut at
   statement, argument and arm boundaries into parallel units). The interpreter is latency-bound, so long units
   dominate.
4. Oracle: `syn` parses the same file; both ASTs print to a canonical s-expression form and must match.

## Several crates

A build compiles every crate the program links from source, in the one process that writes the executable: the std
graph (`concorde-load`'s `STD_GRAPH`), the library crates the program names, and the program's own crate. No crate is
compiled on its own and kept. A library's build, `concorde build lib.rs --crate-type lib` (any library type, or
`#![crate_type = ".."]`), compiles nothing and touches no GPU: it writes a manifest (`lib<name>.rlib` in `--out-dir`,
or `-o`; text, `concorde-lib 1`, `concorde-driver/src/libs.rs`) naming the crate's root source, crate name, edition,
cfgs, overflow checks, `--extern`s, `-L` directories, compile-time environment (`--env-set`, and the `CARGO_*` and
`OUT_DIR` of its build), `-l` libraries and `-C metadata`. A program's build reads the manifests of its `--extern
name=PATH`s (a manifest, or a `.rs` source taken with the program's own settings) and of the crates its `extern crate
name;` items find in its `-L` directories, follows their own externs, and loads them all with the std graph. One
library named by `.rlib` and by `.rmeta` (Cargo gives dependents the `.rmeta`, the binary the `.rlib`) is one crate.

- **Crate ids and the graph.** The loader's crates are the std graph's rows, then the libraries (in the order the
  driver found them), then the program's crate, always last. A library's row is built like the program's: its
  dependencies are the sysroot crates and its libraries under their extern names. Every later stage is generic over
  crates: one arena range, cfg set and edition per crate, `#![no_std]` / `#![no_core]` read from each root.
- **Names.** A crate's name is `--crate-name`, else `#![crate_name]`, else its file stem; the name it is imported under
  may differ (`--extern alias=libfoo.rlib`). `type_name`, `module_path!`, def paths and v0 symbols spell the crate
  name. A crate built with `-C metadata` has a disambiguator in its symbols (`libs::disambiguator`), so two crates of
  one name in one build (two versions, or a dependency named like a std graph crate: `memchr`, `libc`, `hashbrown`)
  never share a symbol; the std graph's crates have none.
- **`extern crate`, the extern prelude, `$crate`.** `extern crate name [as alias];` resolves through the crate's
  extern prelude, and one at the root adds to it, as in rustc; one in a block binds its name in that block only. A
  crate found through `-L` is in the extern prelude of the crate that names it. `$crate` names the crate of the
  macro's definition through hygiene.
- **Macros across crates.** `#[macro_export]` macros are exported by `(crate, name)`; a bare macro name looks at the
  textual scope of its crate, then the exported macros of the crate and its dependencies (std first); `krate::mac!` and
  `$crate::mac!` go to that crate's exports. A library's `#[macro_use]` that shadows one of std's prelude macros is not
  modelled.
- **Files.** `file!()` and panic locations name a library's files from its root as named on its own command line.
- **Flags per crate.** Edition, cfgs (`debug_assertions`, `overflow_checks`, `ub_checks`) and overflow checks are each
  crate's own; the panic strategy and the native link are the program's (plus the libraries' `-l`s and `#[link]`s).
- **Linking.** Every library is linked; its functions' failures and type errors fail the build as the program's do
  (but a crate from Cargo's registry, which compiles with rustc, whose errors are the checker's gaps: docs/TYPES.md,
  rule 514), and its `#[no_mangle]` / `#[export_name]` fns, `#[panic_handler]` and externally implementable items
  count as the program's.
- **Cost.** A library is one more crate of the std graph's kind: a build with libraries costs what the same code costs
  in one crate (docs/SPEED.md, "Several crates").

## Cargo (`concorde cargo`, `concorde [rustc]`, and fast `cargo check`)

`concorde cargo <args...>` (which sets `RUSTC=<current_exe>` and `exec`s `cargo` in place) or
`RUSTC=path/to/concorde cargo build` (`concorde-driver/src/rustc.rs`): the driver takes rustc's command line when its
first argument is not one of its own commands (`build`, `check`, `cargo`, `--chip-test`/`chip-test`, `scoreboard`, or
`--help`/`-h`/`help`, which prints usage immediately with zero GPU boot) or after `concorde rustc`.
`-vV` prints rustc 1.99.1's lines plus a `concorde:` line naming the executable (Cargo hashes them into fingerprints
and `-C metadata`, so a rebuilt compiler rebuilds everything and rustc's artifacts are never taken for ours); `--print`
answers `cfg`, `sysroot`, `target-list`, `target-libdir`, `file-names`, `crate-name`, `split-debuginfo`,
`deployment-target`, and `host-tuple`; the default edition in rustc mode is rustc's (2015).

- **Portable zero-spawn sysroot discovery (`src/sysroot.rs`)**: resolves `lib/rustlib/src/rust/library` in `< 0.01 ms`
  with zero subprocesses via 5 tiers: `--sysroot` -> `$CONCORDE_SYSROOT` -> standalone bundle `<exe>/../lib/...` ->
  pure-`stat` `$RUSTUP_HOME` (`$RUSTUP_TOOLCHAIN`, `settings.toml`, `toolchains/*`) -> cold fallback.
- **Libraries (`rlib`/`lib`/`proc-macro`)**: write `concorde-lib 1` manifests under every name `--emit` asks for
  (`libfoo-H.rlib`, `libfoo-H.rmeta`; `libfoo-H.dylib` for a proc-macro crate), a `foo-H.d` dep-info listing every
  source of the crate (the loader's module walk of that crate alone, its cfgs applied), and rustc's JSON artifact
  notices for Cargo pipelining. Starts no GPU work (`wants_gpu` returns false) and takes ~5 ms. (Use `cargo check --lib`
  to type-check/borrow-check a library crate directly, and `cargo test --lib --tests --bins` to avoid `rustdoc --test`
  attempting to parse `concorde-lib 1` manifests.)
- **Fast `cargo check` / `concorde check`**: when invoked as `concorde check` or with `--emit=metadata` without `link`,
  Concorde runs the full front end, type checker, and default-ON NLL borrow checker (skipping lowering, codegen, and
  codegen GPU shader boot) and exits cleanly after writing metadata/dep-info.
- **Compiled artifacts (`bin`, `--test`, `cdylib`, `staticlib`)**: compile the whole crate graph from source and emit
  signed Mach-O or ELF64 executables, shared libraries (`.dylib`/`.so`), or C-linkable static archives (`.a`). Unpinned
  Cargo `build.rs` scripts automatically run in `opt_mode::FAST` with stripped symbols and adaptive thread caps (`4..=8`).
- **Diagnostics & feature gating (`src/errors.rs`)**: `#![feature]` follows `rustc` E0554 gating (`RUSTC_BOOTSTRAP`);
  errors render rich source-span caret snippets on stderr or structured JSON diagnostics under `--error-format=json`
  strictly on the cold error path (`0.00 ms` tax on clean builds).

The corpus of real crates is `crates/concorde-driver/tests/cargo/` (`110/110` crates via `tools/cargo_corpus.py`, plus
`81+` upstream `#[test]` suites via `tools/crate_tests.py`).

## Proc macros

A proc-macro crate is host code: its macros run while the program's crates expand. Its own build (`concorde build
pm.rs --crate-type proc-macro`) writes a manifest like any library's (`type proc-macro`). A program whose library graph
holds proc-macro crates is built in one `concorde` process with its *macro host* (`concorde-driver` `pm/`), everything
from source.

**The macro host.** The std graph, `proc_macro` and `rustc_literal_escaper`, the proc-macro crates with their own
libraries, and a generated root (`host.rs`, which links the `i`th proc-macro crate as `__concorde_pm_i`: two of them
may share a crate name) go through the whole pipeline into an executable. The expander gives each proc-macro crate
`__concorde_proc_macros`, listing its `#[proc_macro]`, `#[proc_macro_attribute]` and `#[proc_macro_derive]` fns after
`cfg` and `cfg_attr` with their `Client`s. The root's `main` is the *server* of rustc's bridge
(`concorde-driver/pm/server.rs`, Rust compiled into the host): it owns token streams (rustc's internal shape),
spans and diagnostics, answers the 32 methods of 1.99.1's `with_api!` in its byte encoding, and calls each macro
through its `Client` on the host's main thread (rustc's same-thread strategy). `quote!` is an expander builtin (a port
of rustc's).

**The program.** Each proc-macro crate is a *stub crate* of the program's graph whose root holds one `#[macro_export]
macro_rules!` per macro of the host's list, so `extern crate`, `use pm::Derive`, `#[macro_use]` and paths find them as
other macros. The expander (`concorde-expand` `procmacro/`) holds the proc macros back until nothing else is left to
expand (the order is fixed, so the output does not depend on when the host comes up) and sends each invocation of a
stub's macro to the host: function-like calls, attributes on items and on statements and expressions in bodies,
derives. The input is rustc's token trees (a derive's item configured as `cfg_eval` does); output tokens get their
span's syntax context. The host is a child process: requests go to its stdin, answers come on a pipe of their own, so a
macro's printing reaches the compiler's stdout and stderr. While a macro runs the host asks the compiler only what
needs it: lexing text, where a span is, a span's parent, whether a string is an identifier, and an expression's
expansion (`TokenStream::expand_expr`).

**Several hosts.** The host runs as several processes of its executable (`pm/hosts.rs`; `CONCORDE_PM_HOSTS`, default
`clamp(cpu_threads, 1, 16)`), started together when it is built. A round's proc-macro turn (`concorde-expand` `procmacro/turn.rs`)
prepares every invocation in the order the turn expands them (hygiene contexts, inputs, the items attribute macros
consume), deals them out in that order (each to the host with the least input so far, so a host runs its share in
order), and makes the expansions in that order once their outputs are in: an item's builtin derives, then each proc
macro's output. A request that changes the compiler (`expand_expr`) is answered only once every earlier invocation has
its output; the others are answered as they come. So the output does not depend on the host count or on which host
finished first; a macro that keeps state between invocations sees only its host's share (`CONCORDE_PM_HOSTS=1` runs
them all on one host, in order), and what macros print while they run side by side may interleave. A turn with a `macro_rules!` attribute or derive, and the proc macros in bodies, run
one at a time on the first host.

**Spans and hygiene.** Each expansion takes two contexts: mixed site (a semi-transparent mark on the call's context)
and def site (an opaque mark); call-site spans keep the call's own context; `quote!`'s tokens get the def site's span.
`Span::start`, `end`, `join`, `resolved_at`, `subspan`, `byte_range` are computed in the host; `parent` and `source` ask
the compiler. Not as rustc: a fragment substituted for `$e:expr` keeps its tokens' spans.

**Why a host process (measured).** (a) The server in the compiler, every bridge call a pipe round trip: a derive makes
tens to thousands of bridge calls, so its time would be round trips (0.2 ms each); with the server in the host a call is
a function call, and only the invocation and the rare compiler requests cross the pipe. (b) `dlopen`ing a
Concorde-built dylib into the compiler: no dylib writer, and a macro that crashes or loops forever takes the compiler
with it. (c) The IR interpreter (`concorde-lower` `interp.rs`): built for constants, without the allocator,
thread-locals, unwinding and libc calls the bridge's client uses. The host is a plain program: it never touches the
GPU. A request without an answer within `CONCORDE_PROC_MACRO_TIMEOUT` seconds (default 120) stops the host and fails
the build naming the macro; a host that dies fails it with its signal.

**One world for the program and its host** (`pm/share.rs`, `concorde_front::run_shared`), the default. The world's
crates are the std graph (with `proc_macro`), the host's (its libraries, the proc-macro crates, its generated root),
then the program's (its libraries, a stub crate per proc-macro crate, the user crate), loaded and expanded by one
front:

- *Front.* The program's crates wait while the host's expand; the macro lists then fill the stub crates, the program's
  crates expand but their proc macros, and every body that cannot see a proc macro's output is parsed. The host's
  world (every crate up to its root) is spliced, resolved and collected and goes to the host's back end on a thread of
  its own, which writes the host; it is started, and the front goes on with the program's proc macros and the
  remaining bodies, then splices, resolves and collects the whole world. The host's world is a prefix of it: the same
  nodes and defs; collect's types are not (it interns round by round).
- *Check.* The program's check takes the host's typed bodies of the crates it links instead of checking them again:
  `concorde_check::remap` spells the host's types again in the program's interner, maps the defs the host's check made
  up (opaque types by parent and node, closures to numbers no checker gives out), and rewrites the bodies when lowering
  reads them (`remap::LazyBodies`); only the program's own bodies are prepared and checked.
- *Lowering.* The program's lowering starts from the host's (docs/LOWER.md, "On the macro host's lowering",
  `concorde_lower::prior`): the host's merged module is its base, and only the program's roots and the instances the
  host does not have are lowered. The host lowers in two parts (`back::Handoff`): what its `main` reaches, which its
  executable is made from (the host starts and the program's front goes on), then the rest beside the program's
  front. With other settings than the host's (`-C panic`, overflow checks, which the host takes from its proc-macro
  crates when they agree) the program lowers everything itself. Every std body is still lowered once per run.

A host whose crates use proc macros of their own, and a `--test` build, take the two-world build instead
(`pm/mod.rs`): the host is built on a thread of its own and started, and the program's build starts beside it as soon
as the host's front has listed the macros. A crate a host both serves and uses is reported as not supported.

**Cost.** With the shared world the std graph is loaded, expanded, parsed, resolved, type-checked and lowered once,
and each executable gets its own code generation: a program of ten structs with a small derive builds in about 1.3x
the time of the same impls written by hand (docs/SPEED.md, "Proc macros").

## Future: resident mode and what fast compiles enable

Not on the current path, but stages should not rule these out: a REPL whose resident session keeps std loaded,
expanded, resolved and collected, type-checks each input against it, compiles only newly reachable bodies and runs
them from `MAP_JIT` memory (about 1-2 ms per line); shebang Rust scripts; hot-swapped function bodies; diagnostics on
every keystroke; code generated for data (a regex, a query) and compiled on the spot; `tests/ui` or crates.io sweeps
locally in seconds. Design implications now: the check and lowering should accept more bodies against existing state,
and codegen should be able to emit into memory.

## CPU exceptions

1. **The boot window.** Until the device exists and its clocks have ramped, the GPU is slow or unavailable, so all CPU
   cores run the early stages: read, lex, header-parse, module loading and cfg (`concorde-load`), and whatever else
   wins there. They write into page-aligned memory that is wrapped as Metal buffers without a copy. CPU versions are
   Rust (never C++) and byte-identical to the GPU versions, enforced by tests.

## GPU safety

Runaway kernels rebooted the user's machine three times: aborting a process does not stop a kernel already running on
the GPU. The rules (docs/AGENTS.md has the working rules, docs/GPU-SAFETY.md the cost model and every kernel's worst
case):

0. **Never run an unproven kernel.** A new GPU stage is written in Rust for the CPU first, in kernel shape, and must
   terminate on every input with measured iteration maxima. Only then is the kernel written, with loop budgets (fuel)
   derived from those maxima. Its first GPU runs use tiny inputs and `CONCORDE_GPU_MAX_MS=100`, and a test checks it
   against its CPU twin.
1. **After any watchdog abort, stop.** The guard writes a tripwire file, and every later GPU context refuses to start
   until the lead has reviewed the kernel and deleted it.
2. **Every loop in a kernel has a budget** that ends it and reports overflow through a status word. Fixpoint drivers
   cap rounds and report non-convergence.
3. **Keep command buffers short**: each one's worst case well under 100 ms of GPU time by construction (fuel x step
   cost x threads, `concorde_gpu::safety`, `FUEL_MSL`). Paths not bounded yet run only with
   `CONCORDE_GPU_UNBOUNDED=1`.
4. **`concorde_gpu::guard` is always on:** one process at a time holds the GPU (`CONCORDE_GPU_LOCK`); a command buffer
   over `CONCORDE_GPU_MAX_MS` (default 1000) of GPU time is an error; a wait longer than `CONCORDE_GPU_ABORT_MS`
   (default 60000) aborts the process; on an abort, the tripwire note says for every command buffer in flight whether
   it was queued or running, for how long and with which kernels. Never raise these limits to make a test pass.
5. **No concurrency stunts**, and **never attach debuggers or samplers** (they pop a dialog on the user's screen):
   debug from inside the process (watchdogs, status words, logging).
