# eris-expand

Macro expansion for ErisRustCompiler v2: `macro_rules!` and `macro` compiled to bytecode with a Rust and a Metal
interpreter, builtins, derives, hygiene, item-position rounds over the std graph, and on-demand expansion in bodies.
`FORMAT.md` specifies `format_args!`.

## Data

* **Tokens** (`tok.rs`): the `eris-lex` contract plus a parallel `ctx` (syntax context). Output tokens are appended to
  the same buffer, so a fragment is a token range for ever. Two additions to the contract: flag `F_INVIS` (bit 4)
  marks the parens (and the `<` `>`) the expander inserts around an interpolated `expr`/`ty` (consumers treat them as
  transparent), and `aux == DOLLAR_CRATE` (`0xFFFF_FFF0`) is the identifier `$crate`, whose context names the crate.
  Synthesized literal text (`stringify!`, `concat!`, `${index()}`) lives in `Source::ext`, addressed at or above
  `EXT_BASE` (`0x8000_0000`).
* **Arena** (`arena.rs`): the layout of `eris-syntax/AST.md`. Expansion output is *segments appended to the arena*:
  the parsed output of an expansion is a root `FILE` node whose `parent` is the expanded node (the `MACRO_CALL`, the
  struct carrying `#[derive]`, a body macro node). `exp_of[node]` finds the `Exp` (`macro_id`, output tokens, root).
  A `mod x;` links the file it loads the same way (`FILE.parent = MOD`). **Document order is the lexicographic order
  of ancestor chains**; macro scoping is computed from it.
* **Hygiene** (`hygiene.rs`): a context is a chain of marks. An expansion allocates one context per context class
  of its macro's definition tokens (almost always one), `ctx_base + class`, so transcription needs no table lookup and
  ids are assigned deterministically. `macro_rules!` marks are semi-transparent, `macro` marks opaque.

## Bytecode (`isa.rs`, one definition, `msl_defs()` for the shaders)

Instructions are `[w0, a, b, c]`. Matcher ops are a Thompson NFA over *glued tokens* (`tok::glue_len`: `=>` is one
token as in rustc) run in lockstep like rustc's macro parser: `M_TOKI/TOKL/TOKLT/TOKP/OPEN/CLOSE`, `M_FRAG`
(binding, fragment kind), `M_SPLIT/JMP`, `M_ITER` (logs an iteration), `M_END`. Threads share a persistent capture
log (`[prev, tag|id, lo, hi]`), so forking costs one word. A fragment is parsed only when it is the single pending
thread (ambiguity is a failed arm). Fragment recognizers (`frag/`, `shaders/frag*.metal`) find extents using the
follow-set rules (an `expr` ends at a depth-0 `,` `;` `=>`) with turbofish, `as`, closure and qualified-path
handling; they never recurse (types are one loop). Transcriber ops: `T_COPY` (runs of definition tokens per context
class), `T_VAR`, `T_REP`/`T_RV`/`T_REPEND` (relative offsets), `T_CRATE`, `T_IDX/LEN/COUNT`, `T_CONCAT`. After a
match, `bindings.rs` turns the log into tables (iteration ranges per repetition, one value per iteration per binding)
and `plan.rs` runs the transcriber to a **plan**: 8-word ops (copy a range with a context, or emit one token). The
plan is written by `write_plan` / `exp_write`, one thread per op of at most 64 tokens: *count -> scan -> write*.
Junctions: the last token of each copied run loses its `JOINT` flag (a glued pair is one token in rustc and must not
re-glue); `expr` fragments are wrapped in invisible parens unless atomic; `ty` fragments before `::` become
`<T>::`.

## Builtins and derives

`builtins/`: `cfg_select!`, `include!`, `compile_error!`, asm (recorded), `stringify!`, `concat!`, `cfg!`, `line!`,
`column!`, `file!`, `module_path!`, `env!`, `option_env!`, `include_str!`, `include_bytes!`, `concat_idents!`,
`format_args!` family, `panic!`/`unreachable!`/`assert!` (2021 semantics). `matches!` and `cfg_if!` are ordinary
`macro_rules!` in core and cfg_if. A builtin is found by the `#[rustc_builtin_macro]` attribute on its declaration.
`${concat(..)}` needs a new symbol and runs on the CPU (the GPU kernels report `PS_NEEDS_HOST`).
`derive/`: Clone, Copy, Debug, PartialEq (+ `StructuralPartialEq`), Eq, PartialOrd, Ord, Hash, Default,
ConstParamTy, `derive_const`, `TrivialClone`; written as Rust text, lexed, parsed like any output.

## Driver (`driver/`)

`Expander::start` strips cfg (`kill_pass`), compiles every definition, queues invocations and derives, links file
modules (a `ModResolver` maps `mod x;` to a loaded file). `round` resolves each queued call (textual `macro_rules!`
scope, `#[macro_use]`, `#[macro_export]` by crate, `$crate` through hygiene; `resolve_call` is the one function
`eris-resolve` replaces), expands, parses all outputs of the round as pseudo-files in one parser call, merges, scans.
`run_with(.., Some(&mut GpuBackend))` sends the `macro_rules!` invocations of rounds with at least `min_jobs` jobs
through Metal. `expand_bodies(leaves)` parses bodies (wrapped as `fn __eris_b() {..}`), expands the macro nodes in
them in rounds with a wrapper per position (see `driver/body.rs`) and `format_args` becomes `E_FORMAT_ARGS`.

## Tests and numbers

`cargo test --release -p eris-expand` (needs `target/release/eris-oracle` for the oracle tests, created on first run
under `target/oracle/`). `oracle_expansions.rs` compares every item-position `macro_rules!` expansion with the exact
traced output of eris-oracle; `oracle_derives.rs` compares derived impl headers; `gpu_vs_cpu.rs` and
`core_rounds.rs` compare the two interpreters; `compile_time.rs` asserts the Metal libraries build in < 1 s cold.
`cargo run --release -p eris-expand --example bench_expand` prints the benchmark.
