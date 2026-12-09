# eris-load: output format and design

`eris-load` runs on CPU cores during the device-boot window. From a hard-coded std crate graph (and an optional
user crate) it finds every source file rustc would read, lexes and header-parses them with the CPU lexer
(`eris_lex::cpu`) and CPU parser (`eris_syntax::cpu`), strips what `cfg` removes, and leaves **one set of global,
deterministic columns** that later stages (CPU or a no-copy Metal wrap) index directly.

```rust
let loader = Loader::new(8)?;                      // pools + grammar, once per process
let mut opts = LoadOptions::new(library_dir);      // <sysroot>/lib/rustlib/src/rust/library
opts.user = Some(UserCrate { name, root, edition: 2024, debug: true, features: vec![], cfgs: vec![] });
let mut ld: Loaded = loader.load(opts)?;           // std graph + user crate
ld.load_lazy(&loader, module_id)?;                 // core_arch / core_simd, on demand
```

## Pipeline and the design decision

Module discovery is level by level (`level.rs`). One level is:

1. **resolve**: for every pending file, probe the candidate paths (`stat`, in parallel, first existing wins) and
   give the file its place in the global source buffer;
2. **read + lex** the level's files with `CpuLexer::lex_region` straight into that place (readers and lexers
   overlap inside the lexer);
3. **header-parse** the batch (`parser.rs`: the one seam to `eris_syntax::cpu`; coarse unit cuts, identical arena for
   valid input and 1 ms faster on std, compared with exact cuts by `tests/merge.rs`);
4. **strip and discover** (`passes.rs`, `walk.rs`, `macro_items.rs`): evaluate `cfg`/`cfg_attr` on every attribute
   of the arena, walk the items of every file for `mod` declarations (and, on tokens, into `cfg_if!` /
   `cfg_select!` branches), find `include!`-family sites; the result is the next level's files;
5. **place** the batch into the global columns (`merge.rs`) on a background thread that runs on the *parser's* pool,
   while the next level is resolved, read and lexed on the lexer's pool (`LoadOptions::overlap_placement`, on by
   default: 4 ms of 24 at 8 threads). The next level's placement waits for this one (symbol numbering is ordered), the
   module names that depend on the symbol map are filled in when it finishes (`Loaded::finish_merge`), and the
   lexer's and parser's buffers of the level are freed on that thread too.

**Decision: concatenate per-level outputs, do not re-lex/re-parse.** Each level is lexed and parsed once; its
tokens, trees and arena are copied into the global columns with indices relocated. Re-lexing everything per level
would cost about 4x the lexing (the six levels of the lazy graph hold 1%, 37%, 35%, 21%, 5% and 0.5% of the bytes, so
re-lexing the whole set at every level reads 4.05x the bytes). What makes concatenation cheap and exact:

- **Source offsets are global from the start.** All files live in one page-aligned `SrcRegion`; a level is lexed with
  its files' *global* `file_start` offsets, so token `lo`/`hi` and symbol spans need no relocation.
- **Symbol ids are unified, not renumbered by hand.** The lexer numbers symbols by rank of first occurrence in its
  batch; levels are placed in order, so the numbering a single lex of all files would give is "earlier levels keep
  their ids, a symbol new to a level gets the next id in its local order". `symbols.rs` looks a level's symbols up
  in the global hash table (parallel, read-only), scans the "new" flags, and inserts the new ones (parallel CAS):
  no sequential hash work. Pre-seeded symbols keep their first occurrence.
- **Relocation** is a parallel copy: token delimiter matches `+ tok_base`, arena `parent + node_base`, `tok_lo`/`tok_hi`
  `+ tok_base`, and the payload by kind (`payload.rs`: symbol -> renumbered, token index -> shifted, else copied).

`tests/merge.rs` is the oracle: lex and parse all loaded files in one batch and compare every column, byte for byte
(tokens, symbol numbering and spans, token trees, arena with every payload). Identical in both lazy and eager mode, so
the global columns *are* what one lex and one parse of the final file list give. The alternative that was weighed and
not built: discover with a cheap scanner, then lex and parse the whole set once. Measured at 8 threads on the lazy
set: one lex of everything 5.4 ms against 9.7 ms summed over the six levels (which also reads the files), one parse
4.7 ms against 4.6 summed; so only the lex differs, by about 4 ms, and the scanner would be a second tokenizer.

## Timings (M5 Pro, warm page cache, other agents running: load average 5-10, so read medians, mins are 8% lower)

Fresh process, `bench_load scale`, process start to output ready, std graph, 15 runs interleaved (median / min ms):

| threads | lazy (988 files, 17 MB) | eager (1038 files, 25 MB) |
| --- | --- | --- |
| 8 | 19.9 / 18.3 | 31.7 / 28.8 |
| 12 | 21.4 / 18.8 | 33.7 / 26.7 |
| 17 | 34.7 / 28.9 | 44.9 / 35.3 |

At 8 threads (lazy, summed over the six levels): read+lex 9.7, header parse 4.6, cfg strip and discovery 3.1,
resolve (stat) 1.0, loader start (pools, grammar) 0.3; placement 4.6 runs in the background and is off the critical path.
Per level (8 threads, lazy; resolve / lex / parse / analyze ms): L0 20 files 0.1/0.3/0.2/0.3, L1 189 files 6.3 MB
0.2/2.8/1.7/0.9, L2 303 files 6.0 MB 0.3/3.1/1.8/1.0, L3 347 files 3.6 MB 0.4/2.4/1.5/0.8, L4 107 files 0.9 MB
0.1/0.8/0.4/0.2, L5 22 files 0.1/0.2/0.2/0.1. `bench_load levels` prints it. More threads lose on a shared machine:
the pools spin and every barrier waits for the slowest thread.

With the Metal device created on another thread (`MTLCopyAllDevices`, `bench_load device`, 8 threads, lazy, 15 runs):
device alone 8.2 ms (p90 10.6), device while loading 10.5 ms (+2.3), load alone 21.9, load with the device running
22.9 (+1.0), both ready at 22.9 versus 30.3 if run one after the other: the device is fully hidden (ready 11.8 ms
before the load ends). The lexer docs' rule holds: the pool threads run at utility QoS, which keeps the device's own
threads from waiting for cores.

## The source buffer and file table

| field | meaning |
| --- | --- |
| `src: SrcRegion`, `src_len` | all files back to back, in file order, page-aligned; `SRC_PAD` zero bytes follow; `src()` is the used part |
| `file_start: Vec<u32>` | `n_files + 1` byte offsets: file `f` is `src[file_start[f]..file_start[f+1]]` |
| `file_tok: Vec<u32>` | `n_files + 1` token offsets (tokens never cross a file) |
| `file_node: Vec<u32>` | arena index of file `f`'s `FILE` root, `NONE` (`u32::MAX`) for an empty file |
| `file_err: Vec<u32>` | the parser's per-file delimiter error (`NONE`, or token index, bit 31 = unbalanced) |
| `files: Vec<FileRow>` | `crate_id`, `kind` (`Root`, `Module`, `Include`), `module` (the module whose items the file holds), `includer`, `level`, `path` |
| `data: Vec<DataFile>` | `include_str!`/`include_bytes!` targets: path, including file, bytes. Read, never lexed, deduplicated |

**File order is deterministic**: level 0 is the crate roots in `STD_GRAPH` order (core, alloc, std,
compiler_builtins, hashbrown, std_detect, rustc_demangle, addr2line, gimli, object, memchr, miniz_oxide, adler2,
libc, unwind, panic_unwind, panic_abort, cfg_if, the two shims, then proc_macro and rustc_literal_escaper if asked for),
then the user crate. A level's files are the module files of the previous level's files in file order and item
order, then its includes in token order. The same file may appear twice when two crates include it
(`core/src/*_docs.rs` through `include!` in core and in std); every row is its own file instance.

## Token columns (`Loaded::kind()`, ... one entry per token, global index)

`kind`, `flags`, `lo`, `hi`, `aux` are the lexer contract (`docs/ARCHITECTURE.md`). Extra columns:

| column | type | meaning |
| --- | --- | --- |
| `class` | u8 | the parser's terminal class per token |
| `tree_match` | u32 | matching delimiter's global token index for delimiter tokens, `NONE` otherwise |
| `strip` | u8 | marks, below |

`strip` bits: `1` DEAD: the token is inside an item stripped by `cfg`, or inside a `cfg_if!`/`cfg_select!` branch that was
not selected; `2` INERT: the token is part of an attribute with an inert name (`doc`, `stable`, `unstable`,
`rustc_const_stable`, `deprecated`, lints, tool attributes ... `known::INERT`), wherever it is, also inside macro
bodies (a hint: transcribing macros may drop these tokens, a macro could in theory match one); `8` DOC: a doc comment
token (`kind == DocComment`). Doc comments are 24.5% of the bytes of the std graph, inert attribute tokens 13.5% of
its tokens.

## Symbols

`sym_lo`, `sym_hi` (`syms.count` entries, pre-seeded first): the span of the *first occurrence* of each symbol's text,
`NONE` for pre-seeded keywords that never occur (`symbol_text` falls back to the lexer's table). Ids are numbered as
a one-shot lex of the whole file list would number them (tested).

## Arena columns (`head`, `parent`, `size`, `tok_lo`, `tok_hi`, `payload`, `mark`; global index)

Exactly `crates/eris-syntax/AST.md` (pre-order, header phase: bodies are opaque leaves), with all indices global.
`mark` per node: `1` DEAD (stripped by `cfg`, the whole subtree is marked); `2` INERT (an `ATTR` that means nothing any
more: inert name, a `cfg` that held, a `cfg_attr` whose predicate is false); `4` EXPAND (a `cfg_attr` whose predicate
holds: replace it by `attrs::effective`'s attributes). Nodes of unselected `cfg_if!`/`cfg_select!` branches are not in the
arena (macro arguments are `DELIM` leaves); their tokens carry `strip` DEAD and `branches` lists the selected branch.
The arena position table `S[token]` is not stored (`S[t]` is the first arena index with `tok_lo >= t`; the GPU scan
that the parser contract describes produces it).

## Tables

**`crates: Vec<CrateRow>`** (index = crate id; the 22 `STD_GRAPH` entries first, then the user crate): `name`,
`edition`, `user`, `root_file`, `root_module` (`NONE` if not loaded), `deps` `(extern name, crate id)`, `env`
(`STD_ENV_ARCH=aarch64` for std), `cfgs` (the enabled cfgs, `key` / `key=value`: the target's, the features, the
build-script cfgs; user crate: plus `debug_assertions`, `overflow_checks`, `ub_checks` when `debug`).

**`modules: Vec<ModuleRow>`** (id = index, in discovery order):

| field | meaning |
| --- | --- |
| `crate_id`, `parent` | `parent` is a module id, `NONE` for a crate root |
| `name` | global symbol id, `NONE` for a root |
| `decl_file`, `decl_node`, `decl_tok` | declaring file, global arena index of the `MOD` node (`NONE` for roots and declarations inside macro branches), global index of the `mod` keyword token |
| `body_file` | the file holding the items: own file for file modules, the declaring file for inline ones, `NONE` for cfg-false and unread lazy modules |
| `flags` | `INLINE` (1), `LAZY` (2), `CFG_FALSE` (4: also for a file with a false inner `#![cfg]`), `IN_MACRO` (8), `LOADED` (16) |

`mod name;` items, in the arena or produced by expansion, resolve to files through `(parent, name)` in this table.
Descendants of cfg-false modules are not recorded. `branches: Vec<BranchRow>`: every `cfg_if!`/`cfg_select!` call
`(call_node, tok_lo, tok_hi)` with the selected branch's contents (empty if no branch holds; `call_node == NONE` for a call
inside another's branch). `diags`: parse errors with file and token (none on std). `stats`: per-level timings.

## What the loader decides, exactly as rustc does

- **cfg** (`cfgeval.rs`, `attrs.rs`): `all`, `any`, `not`, `key`, `key = "value"`, `true`/`false`; `cfg_attr(pred, a, b)` expands
  recursively into its attributes; a malformed predicate counts as false and in `stats.cfg_errors` (zero on std).
  Cfg sets are the crate's `--cfg` flags from `cargo build -Zbuild-std -v` plus the target's (`cfgset::TARGET_CFG`, from
  `rustc --print cfg`), std built in release mode (`debug_assertions`, `overflow_checks`, `ub_checks` off).
- **Module files** (`modpath.rs`, from `rustc_expand::module`): `name.rs` before `name/mod.rs`; a module in `foo.rs`
  looks in `foo/`; inline `mod y { mod x; }` pushes `y`; `#[path]` is relative to the directory, is lexically
  normalized, and the file it names owns its directory; `#[path]` on an inline module replaces the directory.
- **Macro branches** (`macro_items.rs`): `cfg_if! { if #[cfg(..)] { .. } else if .. else { .. } }` and
  `cfg_select! { pred => { .. } _ => { .. } }` select the first branch that holds; its items are walked on tokens
  (attributes, `pub`, `mod x;`, `mod x { .. }`, nested calls, other items skipped by their shape). `graph::MACRO_MODULES` lists
  the one macro of the std graph that expands to a `mod` (libc's `prelude!()` declares `mod types;`); a user
  `macro_rules!` that declares modules is not followed.
- **Includes**: `include!("f.rs")` (Rust, lexed and parsed as a file of the including module), `include_str!`/`include_bytes!` (data). Sites
  in dead code are skipped. `#[doc = include_str!(..)]` is documentation text nothing compiles and is skipped unless
  `LoadOptions::doc_includes` (41 sites in the lazy std graph; they name 16 distinct Markdown files, and 13 more that rustc
  reaches only through `concat!` arguments are never loaded). `include!` inside an inline module resolves its own `mod` declarations against the file's module, not the inline one.
- **Lazy modules** (`graph::LAZY_MODULES`): `core_arch` (stdarch, 20 MB tree, 7.5 MB loaded by rustc) and `core_simd`
  (portable-simd) get a row with `LAZY` and `body_file = NONE`; `Loaded::lazy_modules()` lists them and
  `Loaded::load_lazy(&loader, id)` reads the module and everything below it, **appending** to the columns (indices
  already handed out never change), and sets `LOADED`/`body_file`.

## Tested against rustc

`tests/rustc_oracle.rs` runs one `cargo build -Zbuild-std=std,panic_unwind --target aarch64-apple-darwin -v` of a
hello world and checks: crate list, editions, roots, `--cfg` flags and `--extern` edges against `graph.rs`; the eight
build-script cfgs and `STD_ENV_ARCH`; `cfgset::TARGET_CFG` against `rustc --print cfg`; and that the set of files loaded
equals the `.rs` files in rustc's `--emit=dep-info` files, per crate: **1038 files, 25.07 MB, 3.73M tokens, 0.72M
nodes** eager (the numbers of `docs/CENSUS.md`), minus stdarch and portable-simd's `core_simd` in lazy mode (988 files,
17.0 MB, 2.22M tokens, 0.47M nodes), plus `proc_macro` and `rustc_literal_escaper` on request (1056).
`tests/determinism.rs` loads with 1, 2, 4, 8, 12, 17 threads (twice for 8) and compares a digest of every column and table.
