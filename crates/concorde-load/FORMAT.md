# concorde-load: output format and design

`concorde-load` runs on CPU cores during the device-boot window. From a hard-coded std crate graph (and an optional
user crate) it finds every source file rustc would read, lexes and header-parses them with the CPU lexer
(`concorde_lex::cpu`) and CPU parser (`concorde_syntax::cpu`), strips what `cfg` removes, and leaves **one set of global,
deterministic columns** that later stages (CPU or a no-copy Metal wrap) index directly. There are two loaders with
the same output, byte for byte (`tests/stream.rs`): the **streaming loader** (default, one job on one pool, see
below) and the **level-by-level loader** (`LoadOptions::stream = false`), which is the exact reference, what the
streaming loader falls back to when its discovery on tokens is wrong, and what `Loaded::load_lazy` uses.

```rust
let loader = Loader::new(8)?;                      // pools + grammar, once per process
let mut opts = LoadOptions::new(library_dir);      // <sysroot>/lib/rustlib/src/rust/library
opts.user = Some(UserCrate { name, root, edition: 2024, debug: true, features: vec![], cfgs: vec![] });
let mut ld: Loaded = loader.load(opts)?;           // std graph + user crate
ld.load_lazy(&loader, module_id)?;                 // core_arch / core_simd, on demand
```

## The streaming loader (`stream/`)

The whole load is **one `concorde_cpu::Pool` job** (utility-class workers, one pool for the process; the level-by-level
loader's two spinning pools are only started if that loader runs). A *file* is the unit of work, so there is no
barrier between levels:

1. **graph** (`graph.rs`, one lock, a few microseconds per file): a file gets its index and its place in the source
   buffer once everything before it in load order is known. Levels are *consumed* in order (a file's `mod`
   declarations become module rows and children), but a level is assigned as soon as the one before it is sealed, and
   its files are queued as their parents are consumed, so levels overlap. Module ids, file order, `include!`
   order (after the module children of a level) are exactly the level-by-level loader's.
2. **read** (`worker.rs`): a worker reads a queued file into its place in the source buffer (at most three reads at a
   time: `open` stops scaling beyond a few threads, 5.4 us single-threaded and 3.4 us per file at eight; a lookahead
   of two files per worker keeps the lexers fed).
3. **lex** (`concorde_lex::cpu::stream`): per worker, into the worker's own arrays, with a symbol table that lives for the
   whole run (local ids tagged `LOCAL_TAG`; the well-known names are reserved at fixed local ids, so no symbol scan is
   needed).
4. **trees and walk** (`file.rs`): classes and delimiter matches (`concorde_syntax::cpu::FileParser`), then the file's
   items are walked *on tokens* (`macro_items.rs`: attributes, `mod name;`, inline modules with their inner
   `#![cfg]`, `cfg_if!` / `cfg_select!` branches, the libc `prelude!`) to find the files it declares. The candidates
   are `stat`ed (and `include_str!` data read) right there, the graph gets the result, and the children start before
   this file is parsed.
5. **parse and analyze**: the file is header-parsed serially (`FileParser`, one unit, same arena as any cut for valid
   input), then `dead_pass`/`strip_marks` and a **check**: the walk on the arena (`walk.rs`, the level-by-level
   loader's) must agree with the walk on tokens (modules, flags, candidates, branches) and the live `include!` sites
   with the candidates. If not, the run is dropped and the load redone level by level (`StreamError::Mismatch`;
   never on the std graph). Documentation includes are not loaded unless asked for, so only their count comes from
   the arena pass. A candidate inside an item that `cfg` removes at file or inline-module level is filtered on
   tokens (`dead_item_ranges`: `#[cfg(test)] mod tests { include_str!(..) }`); one nested deeper (an impl member) is
   what the check catches (`tests/stream.rs::nested_dead_include_falls_back`).
   **Big files** (`split.rs`, at least `LoadOptions::split_bytes`, default 512 KiB: core_arch's four generated
   intrinsics files, 0.8 to 2.7 MB) are worked on by several workers: the one that takes the file queues pieces of
   it that any worker takes before its next file (`fork_join`; the owner does the first piece and then helps with
   whatever is queued until its pieces are done). Lexing goes in chunks cut at line starts that begin with a
   non-blank byte, each interning into a table of its own whose symbols the owner then takes into its table
   (`SymTab::absorb`, keeping the smallest first occurrence) while renaming the chunk's ids (`rename_ids`): lexing
   is context-free from a unit boundary, so this is the file's own lex if every chunk ended exactly where the next
   one starts, which is checked (a cut inside a comment or string makes the owner lex the file in one piece).
   Parsing goes in pieces cut before an outer attribute that follows a `}` at depth 0; each piece is parsed as a
   file and the pieces are stitched under the first one's `FILE` root (nodes and token indices shifted, token
   payloads too); a piece with a parse error makes the owner parse the whole file. The pieces are queued before the
   walk on tokens, so they are parsed while the owner walks. The dead pass of such a file is split by node ranges.
   On the std graph (eager, 12 threads) the NEON file's own time went from about 11.8 to about 6 ms and the load
   from 23.4 to 18.8 ms (medians of 25 interleaved fresh processes, load average 2-7). `tests/stream.rs`
   (`big_files_split_into_pieces_load_the_same`) covers the fallbacks.
6. **place** (`place.rs`): a file's first token and first node are sums over all earlier files, resolved by two
   decoupled look-backs (token counts are published right after lexing, node counts after parsing). The token
   columns (80% of the bytes) are copied to their final place as soon as the token place is known, the arena and the
   marks when the node place is; a worker keeps a dense copy of what still waits and retries after every file.
7. **end**: workers merge their symbol tables once (`concorde_lex::cpu::stream::merge_part` ... the lexer's own merge
   steps, on the workers' tables), rewrite the local ids in tokens and arena payloads, and worker 0 builds the
   tables from the graph and the per-file results (`finish.rs`). Everything is numbered as one lex and parse of the
   files in load order would number it (`tests/merge.rs`).

A background thread pair faults in the columns and the source buffer ahead of the workers (`prefault.rs`; about 8000
page faults of 1 to 2 us each otherwise), and the workers' memory is released on a detached thread after the run.
`CONCORDE_LOAD_TRACE=1` reports a dropped streaming run; `CONCORDE_LOAD_IO`, `CONCORDE_LOAD_PREFAULT`, `CONCORDE_LOAD_SYMS`,
`CONCORDE_LOAD_WINDOW` and `CONCORDE_LOAD_SPLIT` tune the read permits, the prefault threads, the symbol table size, how
many queued files the reader looks at to take the biggest and the size from which a file is split, for measuring.
`CONCORDE_LOAD_FILES=1` prints one line per file after the load: its level, worker, tokens, nodes and when each of its
phases ended (ms from the start of the job), which shows the discovery chain (`bench_load run --library DIR`).

## Level-by-level loader (reference)

Module discovery is level by level (`level.rs`) in this loader. One level is:

1. **resolve**: for every pending file, probe the candidate paths (`stat`, in parallel, first existing wins) and
   give the file its place in the global source buffer;
2. **read + lex** the level's files with `CpuLexer::lex_region` straight into that place (readers and lexers
   overlap inside the lexer);
3. **header-parse** the batch (`parser.rs`: the one seam to `concorde_syntax::cpu`; coarse unit cuts, identical arena for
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

## Timings (M5 Pro, warm page cache, shared with other agents)

The metric is wall time of a fresh process, process start to the loaded std graph (`bench_load`, `envab`-style runs
interleaved so that every variant sees the same load). The machine was never quiet: load average 5-10 for the first
set, 25-50 for the second, so read ratios, not absolute values.

Load average 5-10 (median ms, lazy = 988 files / 17 MB), before this loader (levels, two spinning pools) and after:

| threads | level-by-level | streaming |
| --- | --- | --- |
| 8 | 21.6 | 13.8-16 |
| 12 | 21.4 | 11.2 (min 10.4) |

Load average 25-50 (median / p90 ms, 25 interleaved runs per row; `v1` is the original loader, `level` the same code
with `--level`, `stream` the default):

| threads | lazy v1 | lazy level | lazy stream | eager v1 | eager level | eager stream |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | 45.5 / 54.4 | 37.8 / 41.2 | 29.1 / 34.4 | 59.0 / 66.1 | 55.8 / 59.4 | 51.1 / 58.7 |
| 12 | 45.7 / 62.9 | 40.7 / 46.8 | 32.8 / 36.6 | 59.4 / 68.6 | | 55.1 / 66.3 |
| 17 | 65.8 / 76.7 | | 30.4 / 38.7 | | | 56.0 / 67.0 |

Streaming does not degrade with more threads (v1 did: its pools spin and every barrier waits for the slowest
thread). Eager mode is limited by the seven stdarch files of 1-3 MB, each parsed serially by one worker.

What is left (lazy, 12 threads, one 13.2 ms run at load average 22; `bench_load run` prints it): process setup
0.2 ms, all 988 files done at 11.7 ms, symbol merge and tables 1.2 ms. The CPU time summed over the workers is
about 100 ms user and 60 ms system (11,400 page faults and the file reads): read 23, lex 33, trees and walk 18,
parse 24, analyze 7, place 16, graph lock 5, idle 12. Two floors: the work itself, about 160 ms over 12 cores, and
the dependency chain of six levels (a child cannot start before its parent is read, lexed and walked; each level
starts 2 to 3 ms after the one before it, `span0` to `span5`), of which the last two levels are small and only add
their latency. Neither shrinks with more threads, which is why 12 and 17 threads are not faster than 12.

With the Metal device created on another thread (`MTLCopyAllDevices`, `bench_load device`): the device is ready at
about 8.5 ms with the load running against 7.6 ms alone, and the load finishes after it, so the device boot is hidden
behind the load rather than added to it. The pool threads run at utility QoS, which keeps the device's own threads
from waiting for cores, until the boot is done (`concorde_cpu::boot_done`: the libraries registered at start are
built); each worker then goes up to user-initiated at its next file, since at utility other processes' threads take
its core first (the load 23.7 -> 21.9 ms at load 18-20).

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
libc, unwind, panic_unwind, panic_abort, cfg_if, the two shims, then proc_macro and rustc_literal_escaper if asked for,
then libtest's test, getopts and rustc_std_workspace_std if asked for: `LoadOptions::test`, set by the driver when the
program says `extern crate test` or is built with `--test`), then the user crate. The user crate's dependencies are core, alloc, std, libc,
compiler_builtins, panic_unwind and those of the optional crates that are loaded (`extern crate libc;` names the std
graph's libc). A level's files are the module files of the previous level's files in file order and item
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

Exactly `crates/concorde-syntax/AST.md` (pre-order, header phase: bodies are opaque leaves), with all indices global.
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
| `decl_file`, `decl_node`, `decl_tok` | declaring file, global arena index of the `MOD` node (`NONE` for roots and declarations inside macro branches), global index of the declaration's first token: the `MOD` node's `tok_lo` (its first doc comment, attribute or visibility token) in an item list, the `mod` keyword inside a macro branch |
| `body_file` | the file holding the items: own file for file modules, the declaring file for inline ones, `NONE` for cfg-false and unread lazy modules |
| `flags` | `INLINE` (1), `LAZY` (2), `CFG_FALSE` (4: also for a file with a false inner `#![cfg]`), `IN_MACRO` (8), `LOADED` (16) |

`mod name;` items, in the arena or produced by expansion, resolve to files through `(parent, name)` in this table.
Descendants of cfg-false modules are not recorded. `branches: Vec<BranchRow>`: every `cfg_if!`/`cfg_select!` call
`(call_node, tok_lo, tok_hi)` with the selected branch's contents (`tok_lo = tok_hi = 0` if no branch holds; `call_node == NONE` for a call
inside another's branch). `diags`: parse errors with file and token (none on std); a file with one has a partial arena
(node sizes never written, some all ones), so the cfg pass and the module walk leave its nodes alone (its `mod` items
are not followed; its nodes are the ones whose first token is in it). `missing_mods: Vec<(module id,
message)>`: `mod name;` declarations whose file is not there (the streaming load records them instead of failing: rustc
loads a module's file when expansion reaches the declaration, so an attribute macro that consumes the module around it
leaves it out; the front fails the build for each declaration still live after expansion). `stats`: per-level timings.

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
  (attributes, `pub`, `mod x;`, `mod x { .. }`, `unsafe mod`, nested calls, other items skipped by their shape). `graph::MACRO_MODULES` lists
  the one macro of the std graph that expands to a `mod` (libc's `prelude!()` declares `mod types;`); a user
  `macro_rules!` that declares modules is not followed.
- **Includes**: `include!("f.rs")` (Rust, lexed and parsed as a file of the including module), `include_str!`/`include_bytes!` (data). Sites
  in dead code are skipped. `#[doc = include_str!(..)]` is documentation text nothing compiles and is skipped unless
  `LoadOptions::doc_includes` (41 sites in the lazy std graph; they name 16 distinct Markdown files, and 13 more that rustc
  reaches only through `concat!` arguments are never loaded). `include!` inside an inline module resolves its own `mod` declarations against the file's module, not the inline one.
- **Lazy modules** (`graph::LAZY_MODULES`, only with `LoadOptions::lazy`, which is off by default: a build compiles the
  whole graph): `core_arch` (stdarch, 20 MB tree, 7.5 MB loaded by rustc) and `core_simd`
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
`tests/stream.rs` loads the std graph (lazy and eager) and trees that stress discovery on tokens (inner `#![cfg]` of
inline modules, doc comments before `mod`, `cfg_select!` with nested `cfg_if!`, includes inside `#[cfg(test)]`) both
ways and compares every column and table; one tree whose dead `include!` sits in an impl member checks the fallback.
