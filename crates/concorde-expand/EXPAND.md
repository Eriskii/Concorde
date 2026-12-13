# concorde-expand

Macro expansion: `macro_rules!` and `macro` compiled to bytecode with a Rust interpreter (the build's) and a Metal one
(opt-in, below), builtins, derives, hygiene, attribute macros and proc macros, item-position rounds over the whole
crate graph, and the expansion of every body (driven by `concorde-front`). `FORMAT.md` specifies `format_args!`.

## Data

* **Tokens** (`tok.rs`): the `concorde-lex` contract plus a parallel `ctx` (syntax context). Output tokens are appended to
  the same buffer, so a fragment is a token range for ever. Two additions to the contract: flag `F_INVIS` (bit 4)
  marks the parens (and the `<` `>`) the expander inserts around an interpolated `expr`/`ty` (consumers treat them as
  transparent), and `aux == DOLLAR_CRATE` (`0xFFFF_FFF0`) is the identifier `$crate`, whose context names the crate.
  Synthesized literal text (`stringify!`, `concat!`, `${index()}`) lives in `Source::ext`, addressed at or above
  `EXT_BASE` (`0x8000_0000`). Flag `F_ALONE` (bit 6) gives a token rustc's `Spacing::Alone` for `stringify!`: the
  transcriber sets it on the last token of a substituted fragment of any kind but `tt` that no invisible parentheses
  wrap (`PF_ALONE` on its plan op), which is rustc's `NtIdent` / `NtLifetime` or the invisible group around a fragment.
* **Arena** (`arena.rs`): the layout of `concorde-syntax/AST.md`. Expansion output is *segments appended to the arena*:
  the parsed output of an expansion is a root `FILE` node whose `parent` is the expanded node (the `MACRO_CALL`, the
  struct carrying `#[derive]`, a body macro node). `exp_of[node]` finds the `Exp` (`macro_id`, output tokens, root).
  A `mod x;` links the file it loads the same way (`FILE.parent = MOD`). **Document order is the lexicographic order
  of ancestor chains**; macro scoping is computed from it.
* **Hygiene** (`hygiene.rs`): a context is a chain of marks. An expansion allocates one context per context class
  of its macro's definition tokens (almost always one), `ctx_base + class`, so transcription needs no table lookup and
  ids are assigned deterministically. `macro_rules!` marks are semi-transparent, `macro` marks opaque, except a
  `macro` with `#[rustc_macro_transparency = "semiopaque"]` (or `"transparent"`: std's `pin!`, `panic_2015!`,
  `thread_local_inner!`, `ready!`, `addr_of!`), whose marks are semi-transparent like a `macro_rules!`'s (rustc's
  mixed site; `driver/defs.rs`, `semiopaque`; the resolver's def-site fallback of opaque contexts then does not apply
  to them). A metavariable is its name and the context of its token (`compile::Binding::ctx`, rustc's
  `MacroRulesNormalizedIdent`): a macro a macro makes may declare `$arg` twice from two expansions; a `$x` with no
  binding of its context takes the one of its name (rustc removes transparent marks first, which are not modelled).
  `line!`, `column!` and `file!` report the call that `Expander::expansion_cause` finds (rustc's): the walk goes from
  the call's path token to the call of the expansion that wrote it, while it is in an expansion's context.

## Bytecode (`isa.rs`, one definition, `msl_defs()` for the shaders)

Instructions are `[w0, a, b, c]`. Matcher ops are a Thompson NFA over *glued tokens* (`tok::glue_len`: `=>` is one
token as in rustc) run in lockstep like rustc's macro parser: `M_TOKI/TOKL/TOKLT/TOKP/OPEN/CLOSE`, `M_FRAG`
(binding, fragment kind; a `pat` of a macro defined in an edition-2015 or 2018 crate compiles as `pat_param`),
`M_SPLIT/JMP`, `M_ITER` (logs an iteration), `M_END` (TYPES.md rule 506). Threads share a persistent capture
log (`[prev, tag|id, lo, hi]`), so forking costs one word. A fragment is parsed only when it is the single pending
thread (ambiguity is a failed arm). Whether a fragment may begin at a token follows rustc's
`nonterminal_may_begin_with` (`vis`: `,`, an identifier or a type, so `$(#[$m:meta])* $v:vis` is not ambiguous at
`#`). Fragment recognizers (`frag/`, `shaders/frag*.metal`) find extents using the follow-set rules (an `expr` ends
at a depth-0 `,` `;` `=>`) with turbofish, `as`, closure and qualified-path handling, glued operators taken whole
(`a << b`); they never recurse (types are one loop). `extern "C" { .. }` is an `item`; `;` is a `stmt` (the empty
statement); an `expr` takes outer attributes before an operand (`#[a] 1 + #[b] 2`), `&raw const x` and `do yeet x`;
`guard` (`macro_guard_matcher`) is `if` and a condition up to a depth-0 `=>`, `,` or `;`. An empty `vis` substituted
before a closing delimiter or `;` (`inner!($vis)`, where no parsed code has a visibility) is an empty invisible
group (`VF_EMPTY_GROUP` on its `T_VAR`), which `skip_vis` takes as a visibility: rustc passes every fragment as an
invisible group, so `inner!`'s `$v:vis` matches it (elsewhere an empty `vis` stays nothing, as the parser knows no
invisible delimiters; so does the group `inner!` matched when it substitutes `$v` before an item: pin-project-lite's
`$proj_vis fn project` of a private struct, `plan` and `plan.metal`'s `empty_group`). Transcriber ops: `T_COPY` (runs
of definition tokens per context class), `T_VAR`, `T_REP`/`T_RV`/`T_REPEND` (relative offsets), `T_CRATE`, `T_IDX/LEN/COUNT`, `T_CONCAT`. After a
match, `bindings.rs` turns the log into tables (iteration ranges per repetition, one value per iteration per binding)
and `plan.rs` runs the transcriber to a **plan**: 8-word ops (copy a range with a context, or emit one token). The
plan is written by `write_plan` / `exp_write`, one thread per op of at most 64 tokens: *count -> scan -> write*.
Junctions: the last token of each copied run loses its `JOINT` flag (a glued pair is one token in rustc and must not
re-glue); `expr` fragments are wrapped in invisible parens unless atomic (one token, one delimited group, or a path
whose identifiers alternate with `::`: `x as f32` is three identifiers, not a path) or one block-like expression (a
block, `unsafe`/`const`/labeled block, `loop`, `while`, `for`, `match`, `if` with its `else` chain: `plan::wrap`
`block_like`, twin in `plan.metal`): rustc decides statement and match-arm boundaries looking through the invisible
delimiters, so `{ $e |x| x }` with `$e` = `if c {}` is a statement and a closure, which the parser decides the same
without them (elsewhere such an expression delimits itself); `ty` fragments before `::` become `<T>::`, and before
`<` keep an invisible group (`VF_LT_AFTER`: in rand's `1 as $u_scalar << precision` the `<<` opened generic arguments
of the type). A `literal` fragment matches an interpolated fragment (an invisible group) only when its first token can
begin a literal (`-`, a literal, `true` / `false`: rustc's `can_begin_literal_maybe_minus` of the metavariable), so
anyhow's `__anyhow!` takes its `$err:expr` arm for `bail!(MyError { .. })` (`frag::may_begin`, twin in `frag.metal`).
An `expr` fragment ends before an invisible group that follows a complete operand (rustc's parser takes no invisible
delimiter for a call's parentheses: `frag::expr::starts_operand`, twin in `frag_ty.metal`): rand's
`impl_fill_arrays!(!div $n / 2, ..)` passes `!div <$n> / 2`, which only the arm starting with `!div` matches; taken for
a call, the `($n:expr, ..)` arms matched `!div($n) / 2` and the impl lengths nothing could evaluate.

## Builtins and derives

`builtins/`: `cfg_select!`, `include!`, `compile_error!`, asm (recorded), `stringify!`, `concat!`, `cfg!` (one trailing
comma allowed; every cfg predicate looks through the invisible parentheses of an `$e:expr` it came as: `cfg_select! { $e
=> .. }`, `#[cfg_attr($e, ..)]`), `line!`,
`column!`, `file!`, `module_path!`, `env!`, `option_env!`, `include_str!`, `include_bytes!`, `concat_idents!`,
`format_args!` family, `panic!`/`unreachable!`/`assert!` (2021 semantics; their arguments end where the expression
starting there ends, `emit::split_exprs`), `view_type!(T.{ fields })` (its output is the base type `T`: a view only
restricts borrows), `pattern_type!(T is P)` (its output is
the base type `T`; the pattern stays in the call's tokens, see `concorde-front` splice/types.rs), `field_of!(T, f)`
(core's `macro field_of`, whose body is builtin syntax, is this builtin by its name and crate: its output is the
container type `T`; the `TY_MACRO` stays over it in bodies, the field path in the call's tokens, `field_of_path`, and
the checker makes the field representing type, `docs/TYPES.md` rules 520-521), `type_ascribe!(e, T)` (core's `macro
type_ascribe` by its name and crate, as `field_of`: its output is `(e) as T`, which `concorde-check`'s flattener makes
a parenthesized `e` of type `T`, `docs/TYPES.md` rule 642). `matches!` and `cfg_if!` are ordinary
`macro_rules!` in core and cfg_if. A builtin is found by the `#[rustc_builtin_macro]` attribute on its declaration.
`${concat(..)}` needs a new symbol and runs on the CPU (the GPU kernels report `PS_NEEDS_HOST`).
`${count($x, d)}` is rustc's `count_repetitions`: depth 0 counts `$x`'s innermost repetitions below the current
position (summed over the levels between), each depth one level further out (`Bindings::count`, `t_count` in
`tables.metal`; tests/ui `macros/metavar-expressions`). `env!` reads the compiler's environment (a library's, the
environment its build recorded: `Expander::env_sealed`). A literal's value reads a `\r\n` line ending as `\n`, raw or
not, and `\` before one continues the line (rustc normalizes the line endings of source files: `emit::unquote` here, `concorde-check` `prep/flatten.rs` for the literals of
bodies); `include_str!` and `include_bytes!` keep the file's bytes. `cfg(version("1.50"))` compares with
1.99.1 (or `RUSTC_OVERRIDE_VERSION_STRING`, as rustc). A raw identifier (`r#struct`) can begin an `expr`, `ty`,
`pat` or item fragment (`Rec::raw`: it is never a keyword), and derives write fields and variants named by keywords
raw (`derive::ident_text`; Debug prints the plain name). `CONCORDE_EXPAND_DIAGS=1` makes the driver print every
failed expansion of the front (a dev aid).
`panic!` before edition 2021 (the edition of the crate whose macro wrote the call's path, else the calling crate's; a
macro allowed `edition_panic`, `debug_assert!` say, is looked through to its own call, as rustc's `use_panic_2021`) is
`panic_2015` (`builtins/panics.rs`): one argument is the payload (std: `rt::begin_panic(x)`, core:
`panicking::panic(lit)` / `panic_str_2015(x)`), `("{}", x)` is `panic_display(&x)`, the rest is formatted as in 2021.
Before 2021 `assert!(c, msg..)` passes its message to the `panic!` in scope at the call (a `panic` identifier in the
call's context: std's or core's), so `assert!(c, "{}",)` panics with `{}`, and `unreachable!(msg)` is
`unreachable_display(&msg)`.
Under `#![feature(generic_assert)]` of the calling crate, `assert!(cond)` without a message is rustc's
`assert/context.rs` (`builtins/asserting.rs`): the message is "Assertion failed: {cond}\nWith captures:\n  x = {:?}\n"
over the condition's single-segment paths, each captured once through `core::asserting` (`__local_bindN = &x`, read as
`(*__local_bindN)`; `Wrapper(..).try_capture(&mut __captureN)` where it stands when an operator that consumes its
operands holds it, after the test failed otherwise; the checker picks the printable or the generic capture by rule
640 of `docs/TYPES.md`). Which subexpressions rustc visits (not callees, method receivers, field bases, closures,
blocks, macro calls) and which operators consume (arithmetic, bit and logic ones, `-`, `!`, `&mut`) come from a small
precedence parser over the condition's tokens (`assert_tree.rs`); a condition it cannot follow gets the message without
captures. The condition in both messages is printed as rustc's AST printer does an expression (`print_expr.rs`:
`-a`, `&a`, `|x: u8| ..`, `S { x: a, ..b }`, `Vec::<u8>::new()`, `(f)(a)`; not done: the comma rustc prints after a `match`'s last arm).
`stringify!` prints as rustc's `tts_to_string` (`print.rs`, through rustc's pretty printer `pp.rs`, which breaks lines
at 78 columns): a space after a token tree only when its spacing is `Alone` (whitespace, a comment or the end of the
file followed it in its source; a token of a macro's template, which is in an expansion's context, unless it is a
delimiter; `F_ALONE`) and rustc's `space_between` allows it; braces spaced inside as their open brace was. The
text of derives keeps the older printer (`tokens_to_string`, an AST printer's spacing).
`iter!(CLOSURE)` (`builtins/iter.rs`) is the closure with its body in a `gen` block (`gen move` for a `move` closure),
the closure flagged `F_GEN` after parsing (`calls.rs`), which the checker and the lowerer read as a coroutine-closure:
its parameters are moved into the block (`concorde-check` `coroutine::params_owner`), and a non-`move` closure's
coroutine borrows what it captured, so the closure can be called twice.
The macro-use prelude looks in `std` before a crate's other dependencies (`driver/scope.rs`, `exported`), so a std
program's `panic!` is std's (core's `panic_2015` takes only `&str`). A captured
`format_args!` argument named by a keyword is written raw (`format!("{type}")`, `Emit::user_ident_in`).
Every builtin but the item-position ones (`cfg_select!`, `include!`, the `asm!`s: `items.rs`) only reads the expander
and records what it does in a `BuiltinPlan` (`plan_builtin`, through `Emit`): its tokens (copies of argument ranges,
or tokens whose symbol or source text is still to be made), the texts it interns or adds to the source in order, the
expansion it begins (one context, at the base the plan was made for) and its `format_args` record. `apply_effects`
applies those in call order and `write_raw` writes the tokens; `expand_builtin` is plan + apply, so the serial path
and the planned one are the same code. A round plans its builtins on the pool and applies them in node order
(`driver/calls.rs`, `Expander::builtins_planned`).
Eager arguments: `concat!`, `concat_bytes!`, `env!`, `option_env!`, `include_str!` and
`include_bytes!` expand the calls of `macro_rules!` / `macro` macros among their arguments first, as rustc does
(`concat!(foo!(), "bar")` with `foo!()` expanding to `foo2!()`, then `"foo"`): the plan of such a call fails with an
error starting `builtins::EAGER`, the callers expand it in place instead, and `expand_builtin` replaces each such
argument by its expansion (`eager_args`, again while it is a call; the scratch tokens are dropped after the output is
written, `Toks::move_down`). `concat_bytes!` takes byte and byte string literals, arrays of byte and integer literals
(`[68, b'E']`, `[73u8; 3]`) and nested `concat_bytes!` calls, and makes a byte string literal. `trace_macros!` and
`log_syntax!` expand to nothing as items and to `()` elsewhere. Doc comments: to a
`macro_rules!` / `macro` macro, a doc comment in its input is the attribute rustc's `desugar_doc_comments` makes of
it, `#[doc = r".."]` (`#![doc = ..]` for an inner one, the raw string with as many `#` as its text needs), for
matching and transcription alike: `#[$m:meta]` and `$(#[$m:meta])*` capture it, `$t:tt` takes `#` and the bracket
group (two trees), `$i:ident` does not skip it. The arguments of a call that hold doc comments are copied so
(`driver/round.rs`, `docs_as_attrs` and `desugar_docs`) and the call takes the copy, made serially before the outputs
of the round (an item round before its `round_lo`, a body pass before its `lo`), so no copy sits in a range that is
parsed; deferred bodies re-match against it (`Exp::args`). A chained call (`driver/chain.rs`) whose arguments hold a
doc comment is left to the next round. Builtins and proc macros keep the doc comments (syn's `define_delimiters! {
Brace pub struct Brace /// `{`...`}` .. }` against `$($delim:ident pub struct $name:ident #[$doc:meta])*`).
`expand_call`, the serial path, retries a call no arm matched with its doc comments written so (the calls it gets from
the round paths hold none). Such an attribute that reaches an output is inert and is dropped again after the output is
parsed (`merge.rs`, `cfg_chunk`, recognized by its `doc` token spanning the comment): a doc comment makes no node, and
std_detect's `is_aarch64_feature_detected` with ~150 of them would run the resolver's attribute scan past its
per-thread fuel (+15 ms on every build). A derive's input therefore lacks them.
A builtin called by a path among `concat!`'s arguments (`$crate::__private::stringify!(..)`, syn's
`custom_keyword!`) is resolved like any macro path and taken as that builtin (`builtins/lit.rs`, `call_path`). A bare
macro name looks for `#[macro_export]` macros in the crate's dependencies, not for
their `macro` (2.0) items, except core's, alloc's and std's (`driver/scope.rs`, `exported`): proc_macro's builtin
`quote` hid the `quote` crate's `quote!` from the proc-macro crates that import it.
Outside `cfg(test)` (every crate but the one built with `--test`), a bare outer `#[test]` or `#[bench]` removes its fn
(`merge.rs`, `cfg_chunk`; rustc's `expand_test_or_bench` returns nothing then): num-bigint's and clap's `#[test]` fns
call items that only `cfg(test)` declares. A bare macro name that nothing else resolves is looked up through the
crate's glob imports as `path::name` (`scope.rs`, after the renames and plain `use`s of the name): proc_macro's `macro
quote` through `use proc_macro::*;` (tests/ui `proc-macro/quote/basic.rs`, `macro-quote-cond.rs`). A `mod name;`
that a macro writes (libc's `prelude!()` declares `mod types;`) is no file the loader's module walk saw: once the rounds
have nothing left, `load_macro_mods` reads `dir/name.rs` or `dir/name/mod.rs` (`dir` the directory of the module the
declaration is in), lexes and parses it, links it under the declaration (`Expander::mod_root`) and the rounds go on;
the front's splice emits its items as the `ITEM_LIST` of an inline module.
`derive/`: Clone, Copy, Debug, PartialEq (+ `StructuralPartialEq`), Eq, PartialOrd, Ord, Hash, Default,
ConstParamTy, `derive_const`, `TrivialClone`; written as Rust text, lexed (in the edition of the item's crate,
`mark_derive_edition`: a 2015 field named `try` or `dyn` stays an identifier), parsed like any output. The attribute may
be written as a path (`#[::core::prelude::v1::derive(..)]`, libc's `s!`: `derive_head`). `Clone` of an item that also
derives `Copy` (in any of its derive attributes) and has no type parameters is `*self`, as rustc's `is_simple` (a
field's own `Clone` does not run, and a 64-variant enum does not match every variant).

## Driver (`driver/`)

`Expander::start` strips cfg and scans the crate roots, then the files that `mod x;` declarations link (a
`ModResolver` maps `mod x;` to a loaded file), one level of the module tree per parallel pass (`merge.rs`):
chunks of nodes evaluate `#[cfg]` (stripped subtrees are collected), then classify (macro definitions, invocations,
derives, `mod` declarations); the events are applied in node order, and macro definitions compile in parallel into
programs of their own that `Program::append` relocates. `round` resolves each queued call (textual `macro_rules!`
scope, a block's own macros in that block only, `#[macro_use]`, `#[macro_export]` by crate, `$crate` through hygiene, a module path by its last segment in the
crate and then among the dependencies' exported macros (`io::const_error!`), and a name a `use .. as ..` renames, in
the crate a path names (`icu_locale_core::subtags::script!`) or else the caller's; a path into a crate (`krate::m!`,
`$crate::m!`, an `extern crate krate as alias;`'s `alias::m!`) is that crate's own macro, then what its `use`s bring in,
then a dependency's export (std first), each `use` leaf followed once; `resolve_path` is the one function
`concorde-resolve` replaces) on the pool, expands, parses all outputs of the round as pseudo-files in one parser call,
merges (`append_parsed`, parallel; a big parse's buffers are dropped on a thread of their own: round 0's unmapping was
1 ms) and scans. The table of renaming `use` leaves is built lazily, by the first resolution that needs it, over the
nodes added since; the `USE_TREE` and `EXTERN_CRATE` nodes among many new ones are found ahead on the pool
(`prescan_uses`, before a round resolves its calls) and taken (dead marks, crates) when the lazy scan reaches them, so
the table is the one a scan then gives. `run_with(.., Some(&mut GpuBackend))` sends the `macro_rules!` invocations of
rounds with at least `min_jobs` jobs through Metal (always eager: `T_BODY` is a no-op there). No build path does: the
kernels are not time-bounded (`GpuExpander::new` needs `CONCORDE_GPU_UNBOUNDED=1`), and measured on the CPU the work
they would take was 13,624 invocations in 99 dependent waves of a std build, 3.9 ms of wall in all, most waves under
0.1 ms, against a command buffer round trip per wave and a one-thread-per-job interpreter about 100 times slower per
step than a core (`docs/SPEED.md`, "The front, ninth round"). With the item rounds depth first (below) a std build has
30 such waves: one pool job per item round (6) and one planning pass per body round (24).

On the CPU (`jobs.rs`, `outs.rs`) the `macro_rules!` invocations of a round run on `Expander::pool` (an
`concorde_cpu::Pool`; default the shared one, tests and benches pass their own): hygiene contexts are allocated in job
order, every job matches and transcribes to a plan in parallel (dynamic claiming, big arguments first), a scan of the
plan sizes places the outputs, and one parallel write fills the reserved end of the token buffer. Job order, not
thread timing, fixes the layout. Invocations that need the host (`${concat(..)}`) or fail go through the serial
path. The calls an output ends with are expanded in further waves of the same round (`chain.rs`: `tt`-munchers
such as `array_impl_default!` and `tuple_impls!` would take 30 rounds); the nested call is found again in the parsed
tree and gets its expansion attached as a later round would have.

The waves run depth first (`dfs.rs`): a worker takes a call of the round, writes its output into a scratch buffer of
its own (`Lane`, kept from round to round) and expands the calls of that output at once, and theirs, while the others
do the same with other calls: one pool job a round instead of up to 35 dependent waves. A nested expansion gets
*provisional* hygiene contexts (bit 31, the lane, a running number; a `$crate` path's crate is read from the
provisional context's expansion); then this thread replays the waves in their order (contexts allocated, places given,
records pushed exactly as the waves do; a call's base is the one `Hygiene::begin` gives it, which for a macro without
context classes is none of its provisional ones) and every output is copied to its place with its contexts made real,
so tokens, contexts and expansions come out byte-identical to the waves' (`tests/depth_first.rs`). A call of the first wave that needs the host is
expanded where the waves expand it, after the wave's other outputs are in place, and its output's calls go depth first
on this thread; a nested one that needs it sends the round back to the waves (`ExpandOptions::depth_first` off always
does: the twin `tests/depth_first.rs` compares with). Matching and transcribing read the definition from the expander's buffer and the arguments
from wherever they are (`match_arm_in`, `plan_rules_in`, `write_plan_raw_in`).

Derives (`derive/batch.rs`) of a round: the text of every derived impl is generated on the pool (it only reads the
tree), all texts are lexed in one call and get their context; method bodies are left out (`{ __concorde_body }`).
Synthesized texts and `include!`d files are lexed on four threads, or on the calling thread under 64 KiB
(`Expander::lexer_for`: a pool job costs more than such a lex). The expander's pool jobs are claimed jobs
(`Expander::par_each`, `concorde_cpu::Pool::for_each_claimed`: every one takes its work from a shared counter, and
workers that start after the caller's share is done skip it); fewer than 64 items run on the calling thread.

**Deferred bodies** (`driver/defer.rs`, `ExpandOptions::defer_bodies`, on by default). A function body written
literally in an item-level stretch of a template (after `fn`, in the template itself or in `impl`/`trait`/`mod`/
`extern` blocks and repetitions inside it, not in macro arguments or generic arguments, and without `${..}`
expressions) compiles to a `T_BODY` region. An item-position expansion with deferral on writes `{` `}` (the two
brace tokens of the template, with their contexts) instead, and records a `Deferred`: the expansion (macro, arm,
argument tokens, hygiene contexts), the region of the transcriber and the repetition indices it was reached with.
The parser sees an opaque `FN_BODY` leaf over two tokens. `materialize_bodies(leaves)` (and `expand_bodies`) matches
the arm again and runs the transcriber over the region; the tokens are exactly those eager expansion writes.
`expansion_tokens(exp)` gives an expansion with its placeholders replaced. Derived bodies are generated again from
the item (`derive_body_tokens`; they compare as text, because the names they introduce are interned when first
needed). `tests/defer.rs` checks all of std against eager expansion, and that every placeholder is an opaque leaf.
`stage_bodies(leaves)` (`driver/stage.rs`) stages a whole batch on the pool: deferred template bodies are planned
per expansion (one match of its arguments for all its bodies), derived bodies are generated per item and lexed in one
call, their text and new symbols are added in leaf order as the one-at-a-time path (`stage_bodies_serial`, the twin and
the fallback for a deferred body listed twice) adds them, and all pieces are written in parallel after a scan of their
sizes. Tokens, source and symbols come out byte-identical (`tests/defer.rs`); for the std graph 81 ms serial becomes
11-12 ms. The front runs staging in steps (`stage_pieces`, then
`plan_deferred_bodies` and `derived_lexed`, then `plan_stage_rest_lexed`): the derived bodies' texts, their lexing and
the lookups of their symbols only read the expander, as do the deferred bodies' planning and their GPU batch, so they
run on a scoped thread of their own meanwhile; only the derived texts' source and new symbols are added in order
after.

A body round's macro calls (`driver/calls.rs`) are planned on the pool in one job (up to 32k calls; predictions do not
fail on the std graph), `macro_rules!` calls and builtins alike, each for the context base predicted from the calls
before it; the serial commit then only begins expansions and
applies builtin effects in node order and gives each output its place, and the outputs are written afterwards (in
parallel from 32k tokens on). A call whose base was predicted wrong is expanded in place after the outputs placed
before it are written, and the calls after it are planned again. The CPU parser's result is read in place by
`append_parsed` (`ParsedArena::Cpu`, columns borrowed through `arena::Seg`), not copied into vectors first.

`expand_bodies(leaves)` parses bodies (a block unit over the body's tokens, no wrapper) and expands the macro nodes
in them in rounds, parsing each output with the entry point of its position (`driver/body.rs`: expression, statement
list, pattern, type; see `concorde-syntax/AST.md`, "Fragment units"); `format_args` becomes `E_FORMAT_ARGS`. An
interpolated `expr` is wrapped in invisible parentheses; the nodes they make carry `F_PAREN_INVISIBLE`.
`expand_header_types` does the same for the type macros of item headers (`type RawOsError = cfg_select! { .. };`, a
field of type `pattern_type!(..)`), which the scan queues with the calls of bodies but no body round takes: the front
calls it after the item rounds.

## Attribute macros and custom derives (`driver/attrs.rs`)

One path for the attribute and derive rules of `macro_rules!` (`#![feature(macro_attr, macro_derive)]`: `attr(ARGS)
BODY => ..`, `derive() BODY => ..`) and for proc macros. A definition compiles to the macro of its `!` rules (possibly
none) followed by one macro of its attribute rules and one of its derive rules if it has any (`compile_macro`, flagged
`MF_ATTR` / `MF_DERIVE`, sharing the definition's context classes; `MacroInfo::attr` / `derive` name them, and their
own `MacroInfo` entries are found by no name lookup), so a `!` call only ever tries `!` rules. Their matcher is the
two groups `( ARGS ) { BODY }`, whatever delimiters the rule wrote, and an invocation is matched against the
normalized input `( args ) { item }` (`attr_input`: the attribute's arguments, none for a derive, and the item's tokens
without that attribute; a derive's item configured as for a proc macro, without its `#[derive]`s, `pm_configured`).
The input is appended to the token buffer and dropped once the output has moved down over it (`Toks::move_down`;
nothing is deferred), so the round's outputs stay contiguous.

The scan queues items with an attribute whose path ends in an attribute macro's name (`attr_scan`; `attr_rule_names`
and the proc macros' names; nothing when there are none, as for std; every scanned node again when a new name
appears, since an exported macro may be named by path before its definition). A round expands them first
(`expand_attrs`; the first attribute that resolves through `resolve_path` to a macro with attribute rules or to an
attribute proc macro, `attr_macro_of`): the item's insides are marked dead, its derives are skipped, and the output
replaces it. A derive list naming custom derives (`custom_derives_of`) gives one expansion of the item: the builtin
derives' output, then each custom derive's in list order (`custom_derives`). A bare derive name that `resolve_path`
finds as no custom derive is tried through the `use`s of the item's module first (`resolve_imported`: an import
shadows what a bare name finds otherwise, `use derive_more::From;` against core's unstable builtin `From`). M12
`p21_derive_name_imported`.

**Statement position** (`stmt_position`: an item in a block, or among the statements a body macro's or an attribute's
output made): the output is a statement list (`Out::stmts`), parsed with `ENTRY_STMTS` (a round parses each run of
outputs of one kind with one call: items with `parse_items`, statements with `parse_fragments`), its roots hanging off
the item (`Exp::root` is the first). `concorde-front`'s splice (`splice/body.rs`) and `concorde-check`'s flattener put
an attribute's statements in the item's place and a derive's after the item. So `#[attr] struct S;` in `fn main` may
expand to `println!(..);`, for proc-macro attributes too. A `#[derive]` written before the attribute macro expands first (rustc's order), on the item with the attribute
still on it: the derives' output, then the attribute's, is the item's expansion, and the attribute's input lacks them
(`derives_before`, `derive_first`; the derived bodies are not deferred). Attribute macros on statements and
expressions in bodies: below, "Proc macros".

## Test harness (`--test`)

`concorde build --test` builds a program as `rustc --test` does (rustc's `rustc_builtin_macros::test` and
`test_harness`). The driver gives the user crate cfg `test`, loads libtest (`test`, `getopts`,
`rustc_std_workspace_std`) with the std graph and links it (`concorde-driver` `bodies::linked_crates`), and the front
calls `Expander::expand_test_harness` (`driver/harness.rs`) after the item rounds, before the bodies:

* The tests are the live `#[test]`, `#[bench]` and `#[test_case]` items of the crate's modules, their attributes read
  with `cfg_attr` applied (`effective_attrs`; rustc expands it first). An item inside a body, an impl or a trait is
  not collected, as rustc's harness does not look into them (the bodies are not parsed yet then).
  Each `#[test]` / `#[bench]` fn gets a `pub const __concorde_test_N: test::TestDescAndFn` whose `desc` is rustc's:
  the name is the fn's module path (`a::b::f`, raw for a keyword of the crate's edition), `ignore` /
  `ignore_message` from `#[ignore]` / `#[ignore = ".."]`, `should_panic` from `#[should_panic]`, `= ".."` and
  `(expected = "..")` (the literals copied as written), the file (as `file!` names it) and the 1-based lines and
  character columns of the fn's name (`--format json` prints them), `test_type` from the root file's directory (`src`:
  unit, `tests`: integration, else unknown), and `testfn` a closure calling the fn through `assert_test_result`
  (`StaticBenchFn(|b| ..)` for a bench).
* A `#[rustc_main] pub fn __concorde_test_main()` (or the name `#![reexport_test_harness_main = ".."]` gives) passes
  `&[..]` of the consts and the `#[test_case]` items, sorted by their path (libtest's `TestListOrder::Sorted` binary-
  searches it), to `test::test_main_static`, to `test_main_static_abort` under `-C panic=abort -Z panic-abort-tests`,
  or to the path of `#![test_runner(..)]`.
* Everything is one expansion of the crate root's `FILE` node (`macro_id` `NONE`, like a derive), which the splice
  emits after the root's own items (`concorde-front` `splice::emit`). rustc puts each const beside its fn and names it
  from `main` by hygiene; here the consts are at the root and call their fn by its path from the crate root
  (`crate::a::b::f`, which assumes paths are not checked for privacy). libtest and core are named by `$crate` tokens
  whose contexts are expansions of marker macros of those crates (`crate_ctx`: a `MacroInfo` with no definition that
  nothing calls), so neither the extern prelude nor the crate's own names (`mod test`, `#![no_std]`) matter.
* After the bodies, `clean_entry_points` removes every other `#[rustc_main]` of the crate, at any depth (rustc's
  `EntryPointCleaner`); the lowerer's entry point is a user fn with a live `#[rustc_main]` before the root's `main`
  (`concorde-lower` `worklist::rustc_main`), so the crate's own `main` stays an ordinary fn.
* A false `#![cfg]` of a crate root empties the crate but keeps its root (`merge.rs` `cfg_chunk`; a module file's
  removes the module), so a crate configured away still gets its harness (`test-attrs/issue-34932.rs`).

`tests/m11` (`run_m1.py --set m11`, in `gates.sh`) builds test programs with both compilers and runs them with
`--test-threads=1` and their `//@ run-flags`, comparing stdout (the `finished in` time and the thread ids of captured
panics masked) and the exit status; the tests/ui sweep runs its 36 `--test` cases the same way. A user crate whose root
file has no tokens gets a `FILE` node over none from the front (`concorde-front` `adapt::empty_user_root`; the loader
makes none), so its harness runs zero tests (`issue-16597-empty.rs`). Not done: a `should_panic` test that does not panic crashes the program (libtest's
`if .. { &format!(..) } else { "" }` is mistyped by the checker: the first arm's call is typed `str` when the second
arm decides the `if`'s type; `let e = if c { &s() } else { "" };` with `s() -> String` shows it); libtest prints the
`TypeId` of a non-string panic payload, which is the compiler's own value.

## Proc macros (`procmacro/`)

`docs/ARCHITECTURE.md`, "Proc macros", has the model. The expander's part: `Expander::pm_setup` (before `start`) takes
the host (`PmHost`) and the macros of each stub crate; attributes and derives go through the path shared with
`macro_rules!` attribute and derive rules (above: `attr_scan` queues the items, `expand_attrs` calls `pm_attr` for
an attribute proc macro, `custom_derives` calls `pm_derive`). Proc macros go last: a round expands them only when nothing else expanded in it (so their order, and the build's output, does not
depend on when the host comes up), and with `pm_hold(true)` not at all (the front's rounds then stop where only proc
macros are left, `concorde-front` `run_with`); nothing inside an item an attribute macro will consume (calls, derives)
expands before it (`pm_held_items`, `pm_in_held`), as in rustc, where the outer attribute goes first. The proc-macro
turn expands the attributes first (`expand_attrs(.., true)`: the item's insides are marked dead, its expansion has the
stub's macro id, which the splice reads as "replaced"; on an item in statement position the output is statements),
then function-like calls resolved to a stub's macro (`pm_calls`), then derives: items with a proc-macro derive get
`derives_on_cpu`'s builtin part (`generate` leaves the custom names out) followed by each custom derive's output, one
`Out` per item (`custom_derives`; an item whose custom derives are all `macro_rules!` ones does not wait for the
turn). `pm_dependent_crates` marks the crates that can
see a proc macro's output (the stub crates and what depends on them): the front parses the other crates' bodies before
the proc macros' turn. Attribute macros on statements and expressions in bodies: the scan (`attr_scan`) finds the attribute's target
(`pm_attr_target`: the `let` or macro statement it leads, an expression statement, or that statement's leftmost operand
when it is a binary operator, an assignment or a cast, as rustc's parser attaches it; else the expression after it, the
parser making an expression's attributes its siblings) and queues it with the body's macro calls (`body_targets`); the
body round (`calls.rs`) runs it first (`pm_body_attr_run`: the target and an expression's attribute marked dead, the
output parsed as statements or as an expression under the target), and holds back every call inside it and, in the
item rounds of blocks, every item. The splice and the check's flattening put the output in the target's place.
`Span::parent` asks `PmServices::span_parent` (the context's expansion's `call_tok`, through the call's closing
delimiter); `TokenStream::expand_expr` asks `expand_expr`, which appends the expression, expands it while it is a macro
call (`expand_call`) and drops those scratch tokens again before answering (the invocation's output must follow the
tokens before it). Body rounds (`calls.rs`) predict `CTXS` (2) contexts for a proc-macro
call and expand it in place. Input tokens (`input.rs`): spacing from the text after the token where it was lexed,
invisible parentheses as `Delimiter::None`, `$crate`, doc comments; a derive's item configured (`pm_configured`).
Output (`output.rs`): operators split, invisible groups, negative numbers, `mark_edition`, text at the span when the
span's text is the token's with the same spacing after it, else added (with a space after an `Alone` token) and recorded
with its span (`ext_span`, `site_of` for panic locations): a later macro sees the spacing this one gave (a macro that
collects its input again makes its tokens `Alone`, as in rustc). The host's requests (`services.rs`): lexing with `lexer_for`, span positions.
`expand_proc_macro_decls` (`decls.rs`) is the host build's side; it returns the macro list, which the program's
build starts from while the host is still being built. `quote!` is `builtins/quote.rs`. Without a host
(`pm: None`, every build without proc macros) every hook is skipped.

## Tests and numbers

`cargo test --release -p concorde-expand -- --test-threads=1`. `oracle_expansions.rs` compares every item-position
`macro_rules!` expansion of core, alloc and std with concorde-oracle's exact traced output (`CONCORDE_ORACLE_DIR`: a
directory with `{core,alloc,std}/expansions.txt`, such as the main checkout's `target/oracle`; without it the test
builds the dumps with `target/release/concorde-oracle`); `oracle_derives.rs` compares derived impl headers;
`defer.rs` checks deferred against eager expansion and parallel against serial staging; `depth_first.rs` the
depth-first rounds against the waves; `compile_time.rs` asserts the
Metal libraries build in under a second cold.

The Metal interpreters' twin tests need `CONCORDE_GPU_UNBOUNDED=1` and skip without it: `frag_rules.rs`'s
`*_gpu_equal_cpu` (tiny inputs: run them first, at `CONCORDE_GPU_MAX_MS=100`, after a change to a fragment
recognizer), `gpu_vs_cpu.rs` (core's round 0) and `core_rounds.rs` (the std graph; not a small input, so GPU safety
rule 5 keeps it off until the kernels are bounded, `docs/GPU-SAFETY.md`).

`cargo run --release -p concorde-expand --example bench_expand -- --cpu-only --cpu-runs 21 --quiet --variants
default,eager [--pool THREADS[,SPIN_US]]` runs the CPU variants alternately (so machine load hits them alike) and
prints medians (`CONCORDE_THREADS` sets the parser's threads). Run the tests with `--test-threads=1` while another
process lexes with the CPU lexer's pool (two corpus loads at once can hang there).

`ExpandOptions::strip_inert_attrs` (leave `#[doc]`, `#[stable]` and the other inert attributes out of item-level
template text, 35% of the std expansions' tokens) was never exact and stayed off; the last commit with it is
`26211dcc`.
