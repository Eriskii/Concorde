# concorde-front

The front half of the compiler as one driver path (`run`): `concorde-load` (CPU) -> expander input -> item-position
expansion (`concorde-expand`, CPU) -> a spliced arena -> `concorde-resolve` -> `concorde-ty` headers and impl index -> the CPU
solver's world. The stages are unchanged except where noted; every seam is a small module here.

| module | seam | what the receiving stage needed |
| --- | --- | --- |
| `adapt` | load -> expand | `ExpandInput` columns (copied), compact crate ids (unloaded crates left out; a user crate whose root file has no tokens gets a `FILE` node over none, `empty_user_root`), `CrateInfo` (cfg set, env, deps), `FileMeta`, and a `ModResolver` that maps a `mod x;` node (in a file or in an expansion) to its loaded file through the loader's `(parent module, name)` table |
| `splice` | expand -> resolve, ty | resolve finds containers by arena contiguity, not by `parent`; so one contiguous range per crate, expansion outputs spliced under the node the call was a child of (after the written children, in rustc's queue order), a crate root's own expansion (the `--test` harness, concorde-expand's EXPAND.md) after the root's items, expanded calls and cfg-dead subtrees dropped, `FILE` roots separate, `ModFile` pairs |
| `splice/deleg` | expand -> resolve, ty | fn delegation: each delegated fn an `FN` (named by its rename or last segment, children kept), a list's `REUSE` kept with an `FN` per `REUSE_ITEM`, a glob's with an `FN` per fn of its trait (found by name); `concorde-check` `prep/deleg.rs` gives them signatures and bodies |
| `splice/types` | expand -> resolve, ty | an expanded type macro of a header replaced by its output; a pattern type (`pattern_type!(T is P)`, no syntax of its own) keeps its `TY_MACRO` node with the base type as first child, except in impl headers (left unexpanded) |
| `cfgattr` | expand -> ty | `#[cfg_attr(p, repr(C))]` becomes the `ATTR` node `repr` (payload = name, `tok_lo` = its first token), applied by the splice to each row it emits |
| `inputs` | -> resolve, ty | `CrateInfo` (ranges, edition, `no_core`/`no_std`, extern prelude), `WellKnown` and `TyWellKnown` as constants (pre-seeded symbols; `$crate` is `aux == DOLLAR_CRATE`), `Hygiene` (`tok_ctx`, `ctx_crate` from the expander's contexts), token columns for `TokenView` |
| `macros` | resolve -> expand | path-based macro calls re-resolved with `Resolved::query` in `NS_MACRO`, compared with the expander's own result |
| `compat` | -> solver, oracles | the harness `Corpus` that `concorde-ty::dump` and `World::build` read, made by moving the uploaded buffers |
| `world`, `errors` | front -> caller | `world_of` (the splice through collect, for every crate or the host's crates of a shared world), `World`, `WorldRest`; the front's parse and missing-file errors |
| `side` | front -> caller | `run_with(opts, t0, job)`: the caller's job over the final expander on a thread of its own from the end of the splice to the end of the front (the driver flattens every body there, `concorde_check::prep::preflat`) |
| `bodies` | expand -> splice | with `Options::bodies`: every body leaf (`FN_BODY`, `CONST_INIT` of a fn, const or static, also one the header parser or a macro filled in place) parsed and expanded, round by round for the bodies of items declared inside bodies; also a header's array length, discriminant or const argument that declares a macro (`macro_rules!` among its tokens), so the bodies see it (the others wait for the checker's signature consts) |

Changes outside this crate: `concorde-lex` pre-seeds the names (`sym::S_*`, ids 60..135, `N_KEYWORD_SYMS` stays 60 for the
parser's classes), `LexOutput::from_columns`; `concorde-load` reserved names skip pre-seeded ones; `concorde-ty` `LK` 16 -> 32
(a tuple impl of `Extend` has 25 generic parameters; the identity list overflowed), the solver's `const_flags` accepts the
error const.

GPU residency: the Metal driver wires and maps a buffer when the first command buffer that uses it is submitted
(measured with `kernelStartTime`/`kernelEndTime`: about 4 ms of kernel time for the 150 MB of staged columns and
another 4 ms for the type stage's tables, before the GPU starts). `run` therefore allocates the type stage's tables
early (`concorde_ty::Reserve`, for 1.75x the loaded nodes) and the staged columns before the expansion, and commits a
command buffer touching one element of each (`upload::make_resident`) while the CPU expands: resolve 5.0 -> 3.2 ms,
collect 15.2 -> 8.9 ms (interleaved medians under load).

**Bodies** (`Options::bodies`, on in the driver). After the item rounds every body is parsed and expanded (`bodies.rs`;
a round stages its leaves' tokens on the pool, and one GPU batch parse (`syntax_glue::GpuSyn`, buffers made resident
while the tokens are written) parses a round of at least 64k tokens; smaller rounds and `CONCORDE_BODY_PARSE=cpu` use
the CPU twin, with the same result), the splice emits each
body under its leaf (`splice/body.rs`: macro nodes replaced by their expansion roots (a `field_of!` `TY_MACRO` stays,
over its container type), attribute macros and custom derives on items among statements expanded to statements put in
the item's place or after it, items inside bodies emitted as in headers, item-free body subtrees flagged `NOT_HEADER` for the type stage) and records the leaves (`Merged::body_leaves`).
`resolve_headers` gives the items inside bodies DefIds; then `Resolved::resolve_bodies` resolves every path of every
body on the GPU (one thread per body; CPU twin `concorde_resolve::twin`, equality test `tests/body_twin.rs`) and
`merge_body_paths` writes the records of type paths into `pres`/`pflags` before collect, so the headers of items inside
bodies resolve. With `Options::defer_body_paths` (the driver) the front runs only the body resolver's header pass
before collect (`Resolved::resolve_body_heads`, twin `twin::resolve_heads`, tests `tests/head_pass.rs`: the type paths
and trait bounds outside item-free body subtrees, merged) and the caller makes every body's paths after it
(`World::body_paths`, sixth session below). `World::bodies` (the records) and `World::merged_old` (expander node of every arena node) go to body
preparation (`concorde-check` `prep::records`). Std hello (`concorde scoreboard`): 53,998 bodies, 386,781 records, all
from the GPU resolver; GPU 14 ms (+0.8 ms counting), the front's "body paths" stage about 20 ms.

**Status (2026-12-10, agent "fixed").** Done: the body resolver under GPU safety rule 0 (twin, fuel and status words in
every `concorde-resolve` kernel loop, staged first runs, equality test), body paths from the front in the driver and in
`concorde-check`'s oracle example, the old CPU locals walk and query sets kept only for bodies without records (none on
the std graph; `BodyBatch::cpu_resolved`).

**Status (2026-12-10, agent "fixed", second session).** Done: fuel in every loop of every `concorde-ty` kernel (75
sites, budgets from per-site maxima measured with `CONCORDE_TY_FUEL_STATS=1`, exhaustion fails `lower_headers`;
`concorde-ty/FORMAT.md` "Fuel", `tests/fuel.rs`), and the three unbounded loops left in the other crates' shaders
(`syn_rec_pos` chain walk, expand's binding log chain, the lexer interner's CAS retry); the rest of their loops are
bounded by constants, by monotonic indices to a fixed end, or by existing fuel. Front speed, by measured payoff:
adapt builds the symbol index during the column copy (8.2 -> 6.3 ms), splice's expansion order uses a flat map and
overlaps the node table fill (about -1 ms), the body resolver's dispatch order reads each size once (2-3.5 -> 0.7 ms
before the first command buffer). Where the rest of the non-body front goes (std graph, temporary timers, under load):
load is the per-level discovery barrier (level 4, the NEON `generated.rs` files, starts at about 16 ms because level
3 must be sealed, and a worker parses each file right after walking it; 8 threads: 31 ms eager against 17 lazy);
adapt is the 80 MB copy (5-6 ms, page faults included); item expansion is round 0 (expand 20 ms, parse 12, scan 3.5),
already parallel; splice's two passes are throughput-bound (the biggest file is 164k of 2.5M nodes, below one
thread's share), emitting each file once into rows was tried and is no faster (faulting in 80 MB); body paths is
the GPU kernel (14 ms uncontended, the longest body's thread) plus two round trips. Next: the body resolver's GPU
time (split the walk from the item lookups; the walk's binding decisions need the lookups of identifier patterns, and
`nested_def` must be replicated exactly), a `Reserve` for the resolver's tables and the body resolver's output (made
resident during the CPU bodies stage, which would also allow one command buffer for count and paths), loader
discovery-first scheduling (needs per-file token memory instead of the worker's single bump), hygiene of locals,
glob imports in blocks (scoreboard: 4,985 unresolved path queries of 386,782; 2,874 bodies "unsupported: unresolved
path", 2,452 "checker: unresolved path").

**Status (2026-12-10, agent "fixed", third session).** Done, for the std hello (M3) blockers that came from the front:
type macros of item headers are expanded after the item rounds (`Expander::expand_header_types`; `cfg_select!` in
`type RawOsError`), `pattern_type!` expands to its base type and keeps its `TY_MACRO` node (`splice/types.rs`), which
collect lowers as the base (twin `concorde_ty::classify`), with the valid range for layout read from its tokens
(`concorde_ty::dump::pattern`): layout failures "error type (macro)" 1,005 -> 0 (`ErrorData`, `UsizeNoHighBit`,
`FileDesc`). Headers of items declared inside bodies are resolved by the body resolver with the blocks' names in scope
(`World::fix_body_impls` removed); a `macro` (2.0) item of a block wins over others of its name in the expander. The
body resolver (twin first, GPU equal to it on every body) now covers the items of `extern` blocks in blocks and
def-site paths of `macro` (2.0) (body preparation's CPU `def_site_paths` removed; the front adds a def-site table to the
hygiene buffer), hygiene of locals (M2 p16 passes), and glob `use`s in blocks. Parent-chain fuel (resolve `UP`, the type
stage's `Up`) is 65,536: a 6,000-term `a + b + ...` with an item at its bottom is legal and hit 1,024
(`tests/deep_nesting.rs`). Body preparation adds the trait of a trait impl to the traits in scope of its items.
Scoreboard, main 346030f -> this branch: clean bodies 52,655 -> 52,956, check failures 1,343 -> 1,042 ("method not
found" 293 -> 122), prepare's unresolved paths 2,134 -> 1,897, lowered non-generic 33,719 -> 34,927 (stubs 6,895 ->
5,585; reachable stubs 38 -> 63, as more of the hello path lowers and then meets codegen's "value does not fit its
field"). Front stage medians (11 interleaved runs under load) unchanged within noise (total 215 vs 208 ms; body paths
19.5 vs 20.2 ms). Next: traits imported by `use` in blocks are not in scope for method calls (only the ones declared
there); def-site resolution is a fallback, not exact hygiene; 108 header paths of items in bodies stay unresolved
(libc names through `syscall!`'s `$t`, `<T as Pointee>::Metadata`, core_arch types in macro-made bodies).

**Status (2026-12-10, agent "fixed", fourth session).** Done, the front gaps behind std hello. The libc type paths
came from macro matching, not from resolution: `$v:vis` could begin anywhere, so every `s!` struct with an attribute
was an ambiguous match (rustc's `nonterminal_may_begin_with` now), `extern "C" { .. }` was no `item` (libc's `cfg_if!`
dropped its extern blocks), and `a << b` in an `expr` read the second `<` as a qualified path; with `assert!` and
`format_args!` split at expression ends and `cfg_select!` arms that end with a comma, the expander's diagnostics on the
std graph went 33 -> 0. `io::const_error!` (a macro path through modules to core's `macro`) falls back to the
dependencies' exported macros. Lowering reads `link_name` from the spliced arena, where `cfg_attr` is applied (errno
imports `__error`). The body resolver records the leaves of block `use`s (twin first, GPU equal on every body) and
prep puts the traits they import into `Facts::body_traits` (per body, not per block); the trait path of
`<T as Trait>::Name` sees block `use`s; a failed path starting with a primitive's name is the primitive (rustc's
fallback: `char::is_whitespace` with core's `mod char`). Prep's field array lengths of generic ADTs become
anonymous consts (btree's `[MaybeUninit<K>; CAPACITY]`). Scoreboard, main 730843d -> this branch: header paths left
unresolved 108 -> 0, body paths left unresolved (not counting type-relative `<T>::name`) 1; check failures 1,017 ->
785 (the causes "unresolved path", "type-relative or unresolved type path" and "unexpanded macro", 126 bodies, are
gone), clean 98.1% -> 98.6%, lowered non-generic 88.8% -> 89.6% (stubs 4,959 -> 4,576); reachable stubs 19 -> 53
because main now reaches 5,270 functions instead of 3,084 (backtrace, gimli, object, core_simd). Oracle 10,527 ->
10,636 compared, 99.11% both, semantic 520 -> 531 (every new mismatch is in a newly compared body). Hello no longer
traps in the front's stubs: it runs into the btree code of `stack_overflow::thread_info` and crashes there (a no_std
`BTreeMap` panics at node.rs:694 after 11 inserts: lowering). Next: `{unsupported:default-params}` (collect gives up
on an ADT default that mentions other parameters: gimli's `UnitHeader<R, Offset = <R as Reader>::Offset>`, 49 check
failures), extern-block numbering (`{extern#11}` against rustc's `#12` in libc::unix), per-block traits in scope.
(Both done in the fifth session.)

**Status (2026-12-10, agent "fixed", fifth session).** Defaults that mention other parameters: a struct, union or
enum path, a trait bound or an impl's trait ref that leaves out arguments whose defaults mention a parameter or `Self`
gets a copy of those defaults reading its arguments (the alias-instance stage generalized, `concorde-ty/FORMAT.md`
"Instances"; twin `concorde_ty::inst` first, kernels equal on the std graph with bodies, `tests/inst_twin.rs`, and on
a tiny crate, `concorde-ty/tests/defaults.rs`). gimli's `UnitHeader<R>` is `UnitHeader<R, <R as Reader>::Offset>`,
`Program: LineProgram<R>` and `Try: FromResidual` get their defaults: 153 use sites on the std graph, no
`{unsupported:default-params}` left in the scoreboard. Scoreboard: check failures 785 -> 583 (clean 98.6% -> 98.9%),
main reaches 5,270 -> 8,794 functions, reachable stubs 53 -> 61 (more of backtrace lowers and meets the next gaps).
Oracle 10,636 compared, 99.11% -> 99.12%, semantic 531. Front stages unchanged (collect 11.8 vs 11.9 ms, medians of
7 interleaved runs, load 6-7).
Expansion order: rustc expands depth first (`fully_expand_fragment` pops its invocations from a stack, an output's
calls pushed in reverse), not first in, first out as `splice::ranks` assumed; the ranks are now a pre-order walk of the
expansion tree in document order. libc's `cfg_if!` recurses once per arm, so the empty `extern "C" {}` of its macOS
arm is `libc::unix::{extern#4}`, and `define_valid_range_type!`'s derived impls in `core::num::niche_types` follow
each call: the check oracle's names that differed only in `{extern#N}` / `{impl#N}` 24 -> 0, semantic 531 -> 507,
fully exact bodies 9,979 -> 10,019.
Collect before body paths (SPEED.md item 2), measured: collect reads the body resolver's records only for the type
paths and trait bounds in the headers of items declared inside bodies, but resolving just the 3,593 bodies that hold
items costs as much GPU time as all 54,142 (24 against 20 ms: the longest threads are among them), so splitting the
bodies does not help. A *header pass* does: the same walk skipping every item-free body subtree (`NOT_HEADER`; such a
subtree declares no item and no `use`, so the scopes at the nodes it visits are the full walk's) and writing records
only for `TY_PATH` and `TRAIT_BOUND` (which never read locals): longest walk 363 nodes against 4,466, 12,593 records
against 387,594. Its twin (`concorde_resolve::twin::{head_count, head_paths, resolve_heads}`) is in, and
`tests/head_pass.rs` shows on the std graph that every record it gives is the full pass's, that it covers every type
path collect sees, and that its merge equals the full pass's on all 245,629 header paths collect sees (0 left
`IN_BODY`). Its kernels (`res_head_count`, `res_head_paths` in a new `heads.metal`, `Resolved::resolve_body_heads`,
a tiny-crate test `concorde-resolve/tests/heads.rs`) are written but have never run: the GPU tripwire was set by
another agent's process (19:05) before their first tiny run, so they are kept out of the branch (the patch is in the
session's scratchpad, `fx/header-pass-kernels.patch`, and applies to this branch). Next, in order: the tiny GPU run
with `CONCORDE_GPU_MAX_MS=100`, the kernel-equality check on the std graph (add it to `tests/head_pass.rs`), then in
`run`: resolve -> header pass (merge) -> collect -> full body paths (no merge needed), with collect's digest
(`front_timing --digest`) unchanged. The interface for the driver ("speed"): after collect the `Lowered` tables are
final and `SWorld::build`, the facts and the param-env table need nothing more; only `prepare_world`'s scope thread
(block `use`s -> globbed modules -> `scope_traits_all`, `body_traits`) and `prepare_batch` need the body records. A
planned `Options::defer_body_paths` leaves the full pass (about 20 ms of GPU, CPU idle) to the caller, which can run
it on the thread that owns the context while other threads build the solver world and the env table (it only reads
`Resolved` and the arena).

**Status (2026-12-10, agent "fixed", sixth session).** The header pass on the GPU: the kernels (`res_head_count`,
`res_head_paths` in `concorde-resolve/shaders/heads.metal`, with the full kernel's def-site retry factored into the
helper `def_site` both call) ran first on a tiny crate at `CONCORDE_GPU_MAX_MS=100` (`concorde-resolve/tests/heads.rs`),
then on the std graph, where `tests/head_pass.rs` now also checks that their records, offsets, status words and merge
equal the twin's (12,593 records; 0.2 + 9.2 ms of GPU time cold in the test). With the order resolve -> header pass
(merged) -> collect -> every body's paths (merged: only the type paths of item-free subtrees are still `IN_BODY`
then), `front_timing --bodies --digest` (which now also hashes the body records) was byte-identical to main's. But
without deferring the full pass the header pass only adds its own time (one traced scoreboard, load 22: header paths
10.7 ms wall on the driver thread, 3.0 ms GPU busy in two command buffers, 4.5 ms queued, 1.4 ms CPU), so `run` keeps
main's order (body paths, then collect) and runs the header pass only with `Options::defer_body_paths` (below). The
`Timings` gain `head_resolve` ("header paths" in the report).

`Options::defer_body_paths` (on in the driver; `CONCORDE_DEFER_BODY_PATHS=0` turns it off) leaves every body's paths
to the caller. What is final when:

| when | what |
| --- | --- |
| after the splice and staging | the arena (`Staged`, then `Corpus`), tokens, `Merged` (body leaves, `old`), the final expander (the side job starts) |
| after resolve | defs, containers, name tables, imports, entries; the header path table except the paths of items inside bodies (`IN_BODY`) |
| after the header pass | the header path table for every path collect reads (the headers of items inside bodies merged); the type paths of item-free body subtrees stay `IN_BODY` with the deferral (nothing after the front reads them) |
| after collect (`run` returns) | `Lowered` (types, interner, impl index, signatures): everything `Dump`, `SWorld::build`, the facts, def paths, the traits in scope of every module, `synth_params`, `anon_array_lens`, `ctor_sigs` and the interner copy read; also all the param-env table needs (the solver world, the interner, `linked_crates` and `body_defs`) |
| after `World::body_paths()` (about 20 ms of GPU time, on the context's thread; no merge) | the body records (`World::bodies`), byte-identical to the front's own pass: needed by `Facts::body_traits` (block `use`s -> traits, globbed modules -> the traits they export), `BodySrc` (`leaf_rec`) and `prepare_batch` (records onto the flat bodies) |

`concorde_check::prep::prepare_world_beside` takes a closure that makes the records and runs it on its own thread
while its other threads build the tables (the solver world and the serial tail now on a thread of their own); the
traits in scope of every module are an index built first (`facts_build::ScopeIndex`), and only the block uses, the
traits the globbed modules export and `body_traits` come after the records. Driver (`pipeline.rs`, minimal): the
option, and `prepare_world_beside(.., || world.body_paths())` in place of `prepare_world`, then `world.bodies =
records`. Same `CONCORDE_BODY_HASH=1` hashes (types 84191 / 0ce087bf0ec54327, typed 54143 / e4421c2c36040a47, main's)
and a byte-identical executable with and without the deferral; `front_timing --bodies --defer --digest` equals main's
digest except the header path table's hash (the `IN_BODY` placeholders of item-free subtrees, by design).
Interleaved A/B with the header pass in both arms (7 runs each, load 10-12, which also stretched the GPU stages:
collect 25 ms of GPU): front 438.7 -> 415.5 ms (body paths 18.9 -> 0), tables 10.7 -> 22.4, from the end of collect
to the start of bodies prep 31.3 -> 23.9 ms. Against main (374123a) at load 5-6 (9 interleaved runs, twice), the
whole change is about neutral: the start of bodies prep 185.3 -> 183.1 and 189.0 -> 192.5 ms (medians), totals within
noise (316.3 -> 320.1, 328.1 -> 334.0), because the header pass (6.5 ms wall, of it 2.5 ms GPU and 2.2 queued) and a
colder collect (+1 ms: it no longer follows 16 ms of GPU work) eat most of the 9-10 ms of tables now hidden. In a
traced deferred run the tables' threads are done 11 ms before the records (310 vs 321 ms): the param-env table could
start there (it needs no records), but it is spawned inside the driver's check scope, which is the "speed" role's
restructuring; that, and a cheaper header pass, are what make the deferral pay.

Block `use`s bring their traits into scope in their block only (they applied to the whole body): `block_uses` keeps
the innermost block of each `use` leaf, prep puts `(block, trait)` into `Facts::block_traits` by the body's def (and
the trait into `Facts::body_traits` of every item declared inside the block, since a block's items see its `use`s),
`records::apply` turns the block into a flat node range (`Body::block_traits`), and the checker's `traits_for` takes
the node (`probe` and `pathrel_on` pass it). The checker's walk over the body traits of a def and its parents now also
starts at consts and statics (`round.rs`, one condition). `concorde-driver/tests/probe/q6_block_use_traits.rs`: two
traits with a method of one name in sibling blocks, an item using its block's `use`, a glob `use` in a block and
`u8::VAL` through a block `use` in a const and a static initializer (failed before: "associated item not found";
probe set 5/5 -> 6/6). The std graph's typed results are unchanged (same `CONCORDE_BODY_HASH` hashes): its 27 block
`use`s of traits never meet a second trait of the same method name.

Front speed, measured but not changed (load average 4-9):
- Load (eager, 12 threads; `bench_load run --eager`, temporary per-file timers): 20.5-23 ms. The end is one file:
  core_arch's largest NEON file (562k tokens, 69k nodes) starts at 9.3-10.8 ms (level 4: core -> core_arch -> the
  arch module -> neon -> the file) and takes 10.2 ms on one worker (lex 3.8, trees 0.7, token walk 1.3, parse 2.7,
  analyze 1.4, place 0.3); the next three big files (373k, 275k, 197k tokens) end 2.7-5 ms earlier, then the symbol
  merge and tables take about 1.5 ms. So load is the discovery chain (about 9.5 ms) plus one worker's serial pass
  over that file. What would shorten it: cut the file's lex and parse into units on several workers (per-unit symbol
  tables merged in file order, the arena stitched as the level-by-level loader's unit cuts already do for valid input),
  or overlap its token walk with its parse (1.3 ms).
- Item expansion (`CONCORDE_FRONT_ROUNDS=1`): round 0 about 20 ms (macro_rules 7-8 on the pool, builtins 1 serial,
  derives 3.5 = parallel generation and a serial lex of the synthesized text, parse 6.5 on the pool, append and scan
  1.7 serial), rounds 1.. about 5 ms, the expander start 2.2 ms. In a trace the driver thread spent 21 ms of user CPU
  inside round 0's 28.8 ms with only 4-7 pool threads busy: the serial parts of each round are what remains.
- The header pass on the critical path (about 6 ms wall: 2.2 ms queued before the GPU starts, 2.5-2.9 ms GPU, 1 ms on
  the host): running it only on the 3,593 bodies its walk enters (of 54,142) left both its GPU time (the longest
  threads, about 8k loop steps, dominate) and its wall time unchanged (7 interleaved runs), so it was not kept.

**Status (2026-12-11, agent "fixed", seventh session).** Goal: a faster front. Another agent's process set the GPU
tripwire at 23:26 (`wt/prog`), so everything after that was CPU only; what needs the GPU is written but not run.

- **Load: big files on several workers** (`concorde-load/src/stream/split.rs`, FORMAT.md "Big files"). A file of at
  least 512 KiB is lexed in chunks (own symbol tables, absorbed by the owner; every cut checked to be a unit
  boundary) and parsed in pieces cut at items (stitched under one `FILE` root), its pieces taken by any worker before
  new files; its dead pass is split too. Columns identical (`tests/merge.rs`, `tests/stream.rs`, determinism with 1
  to 17 threads; a new test covers chunks, a cut inside a comment and raw string, and pieces). `bench_load ab`, eager
  std graph, 12 threads (the front's loader), medians of 25 interleaved fresh processes, load average 1-7: 23.4 ->
  18.8 ms (8 threads: 43.5 -> 36.2 under more load; lazy unchanged); with the driver's allocator in both binaries
  21.3 -> 16.6 ms (21 runs). Per file (`CONCORDE_LOAD_FILES=1`): the NEON
  file 11.8 -> about 6 ms of its own; the load's end is now throughput-bound (four big files and level 5 at once on
  12 workers), and its start is the discovery chain: level 4 starts at about 9 ms because a file gets its place only
  after every earlier file of its level is walked (core_arch's chain waits 0.9, 2.7, 2.3 and 1.8 ms at levels 1-4).
- **Item expansion, page faults.** Round 0 was mostly parallel work, about half of its CPU time page faults
  (`examples/expand_timing`: the load and the item rounds without a Metal context, on the driver's allocator, `--runs
  N`; trace spans now mark the phases of a round and each wave of macro_rules calls). Three changes, all keeping the
  expansions, tokens and nodes the same: round 0's parse of macro output (about 0.4x the loaded tokens) takes its
  buffers from regions faulted in on a thread of its own while the round expands (`Syn::prefault_job`); the next
  0.5x loaded tokens and 0.7x nodes of the expander's columns are faulted in from the end of adapt until round 0
  (`adapt::room`; nothing appends before it); and the loader's 25 MB source buffer moves into the expander instead of
  being copied (`Loaded::take_src`, like `take_columns`; `Loaded::src` panics afterwards). Medians of 11 interleaved
  runs, load 2: round 0 16.7 ms with neither prefault, 14.3 with the parse's, 14.8 with the room's, 12.8 with both
  (its parse 6.6 -> 4.2, its macro_rules 5.2 -> 3.5); adapt 2.0 -> 1.2 ms. `CONCORDE_FRONT_PREFAULT_PARSE=0` and
  `CONCORDE_FRONT_ROOM=0` turn the prefaults off. The text of round 0's derived items (about 1,200) is lexed on four
  threads instead of one (its derives 2.0 -> 1.4 ms; round 0 12.4 ms). `expand_timing` prints a digest of the rounds'
  tokens and arena: the same with the loader split, the prefaults or the derive lexer's threads on or off. Round 0's breakdown before: macro_rules in 35 waves (the first
  three hold 3,770 of 4,640 calls, the rest are chained calls of recursive macros at 0.1-0.3 ms each), builtins 0.9
  ms (serial), derives 2-4, parse, then append, link and scan 2.1.
- **Resolve -> header pass -> collect as one GPU chain** (written, not run, and the patch lost in a reboot; redone
  and measured in the eighth session, below): `resolve_headers_begin` commits the resolver's first command buffer without
  waiting, the header pass becomes one command buffer (count, scan, paths, merge; room for records from the splice's
  count of `TY_PATH`/`TRAIT_BOUND` nodes outside `NOT_HEADER`, `Merged::head_cap`, a strict bound; the number of
  defs copied on the GPU into the parameter block with `ops_copy_u32`; the merge reads the record count from the
  scanned counts), and collect's first command buffer (`lower_headers_begin`) is committed right behind them. The
  driver then makes the later command buffers resident while the GPU runs the earlier ones, and no CPU gap or
  readback separates them; if the resolver needs more than its first command buffer, both results are dropped and
  rerun on its final tables (`res_paths` rewrites every header path, so a stale merge cannot survive); on an error
  the front waits for what it committed before failing. No kernel changes. In the baseline trace (load 20) the three took 33.7 ms of wall for 25.8 ms of GPU time (queued 1.3, 1.5
  and 2.8 ms before the first buffer of each). Next: the tiny GPU run of `concorde-resolve/tests/heads.rs` at
  `CONCORDE_GPU_MAX_MS=100`, `tests/head_pass.rs` on the std graph, `front_timing --bodies --defer --digest`, then the
  gates.
- **Measured, not changed.** GPU stages were 2.4x slower than in earlier sessions in most runs (collect 19.9 vs 8.4
  ms of GPU time; resolve 3.1 vs 2.0): `ioreg` showed 50-70% GPU device utilization with no concorde process holding
  the lock, so something outside the agents shared the GPU; GPU-bound A/B runs need that checked first. Restarting the
  clock pump before the splice changed nothing (3 interleaved pairs). The "queued" time of a stage's first command
  buffer is residency of fresh buffers: collect without its `Reserve` took 8.6 ms of wall over its GPU time, with it
  3.4 (204 MB of fresh scratch), run a second time 0.3. Tried and dropped (patches in `scratchpad/fx2`): discovery
  first in the loader (a walked file's parse deferred while files wait to be lexed: levels finish 0.5-1 ms sooner,
  load 17.6 vs 18.1 ms, no gain), the big file's walk as one more piece (no gain), running macro_rules waves of few
  tokens on the calling thread (0.2 ms).
- **Found, not fixed:** the streaming loader panics (`passes.rs:71`, index out of bounds) on a file with a grammar
  error after many items (300 items, then `pub fn bad() -> { 1 }`); clamping the index there makes it spin instead.
  The error path of `FileParser` leaves an arena whose root does not cover it. A user crate with such an error would
  crash the compiler instead of getting a diagnostic (the small case in `tests/stream.rs` passes).

**Status (2026-12-12, agent "front", eighth session).** Goal: a faster front on std hello, mainly by overlapping GPU
and CPU work.

- **Resolve -> header pass -> collect as one chain of command buffers** (`chain.rs`, with `Options::defer_body_paths`;
  `CONCORDE_FRONT_CHAIN=0` turns it off). `concorde_resolve::resolve_headers_begin` commits the resolver's first
  command buffer; `Resolved::body_heads_begin` commits the whole header pass as one command buffer right behind it
  (count, scan, paths with the def count copied into its parameters on the GPU, the merge sized by the scanned count;
  room for `Merged::head_cap` records, which the splice counts: the `TY_PATH` and `TRAIT_BOUND` rows under body leaves
  outside `NOT_HEADER` subtrees, 12,593 on the std graph, exactly the records); `concorde_ty::lower_headers_begin`
  commits collect's first command buffer behind that; then the driver thread waits stage by stage. Metal orders
  the three by their bindings (below), and if the resolver needs more than its first command buffer, the header pass
  and collect run again on its final tables. The GPU runs the three with no CPU round trip between them: from 23 to 17
  ms (resolve + header paths + collect, medians of 9 interleaved runs, load 4-5, the user's GPU jobs at 45-78%).
- **Every body's paths queued behind collect.** Their counting pass reads the arena only and is committed first,
  where it runs beside the resolver; their paths pass is committed once the resolver's tables are final and reads
  collect's status words first, so it starts the moment collect ends (`Resolved::body_paths_begin`), while the driver
  builds the tables; `World::body_paths` waits for it. Before, the driver committed both passes after the front, with
  a gap and a round trip between them. Run beside collect instead (`CONCORDE_FRONT_EARLY_BODY_PATHS=beside`), the two
  took 19-20 ms together, collect as long as the body paths (8.5 and 15 ms after each other): the front waits for
  collect, so it is ordered first.
- **The largest bodies' paths on the CPU twin** (2026-12-12, agent "speed2"): the bodies holding half of the body
  nodes are resolved by the twin on the driver thread's helpers right after the header pass, while the GPU runs collect
  (the CPU idled there); only the others go to the GPU behind collect (`concorde_resolve::chained::BodySplit`,
  `CONCORDE_BODY_PATHS_CPU`, percent of the body nodes, default 50, 0 for all on the GPU). GPU time 22 -> 7.2 ms, so the
  GPU's share ends while the driver builds the tables, which fetch it on the side (`docs/SPEED.md`, "Speed round two").
  Since 2026-12-13 (agent "speed5") the default is 70: the driver puts the records onto the bodies beside the tables'
  serial tail, right after fetching them, and at 50 it waited 5.5 ms for the GPU's share; the twin's 70% takes 3.3 ms
  of collect's 6.5 ms of GPU (`docs/SPEED.md`, "Speed round five").
- **What Metal runs at once** (`concorde-gpu/examples/queues.rs`): two command buffers of one queue that share no
  buffer one of them may write run concurrently (two latency-bound dispatches of 2.9 ms each: 3.3 ms as two command
  buffers, 5.9 ms as one; a second queue changes nothing). One that binds a buffer non-`const` that the other binds
  (read then write, write then read, write then write) runs after it. So a later command buffer of the chain waits for
  exactly the earlier ones it depends on through its bindings, and work with no such binding overlaps.
- **The splice and the token copies on the cores but two** (`upload::workers`, at most 16 instead of 8): splice 8.3
  -> 6.7 ms (5 interleaved runs, load 2-4).
- **Page faults in the body step** (20.8k of the front's 82k, a trace with per-span fault counts): the staged tokens
  and the parsed bodies' nodes are written by many threads into the expander's columns, whose first-touch faults
  serialize on one mapping (stage write 2.7k, assemble write 2.5k), and each round of macro outputs is parsed into
  buffers the CPU parser maps fresh (round 1: 2.6k faults for 262k tokens). Two rooms (`adapt::room`, 0.5x the loaded
  tokens and 2x the loaded nodes) fault the columns' next pages in on threads of their own while staging plans and the
  bodies parse (joined before the first write; staging's serial fallback calls `Expander::plan_stage_settled`'s hook
  first): stage write 1.9 -> 1.1 ms, assemble write 1.1 -> 0.7 ms, front bodies 42.2 -> 41.2 ms (9 interleaved runs,
  load 7). And `concorde_cpu::recycle_start` keeps the parser's dropped buffers, zeroed in place on a thread of their
  own (`MADV_ZERO`), for the next parse, from item round 1 to the end of the bodies (at most 256 MiB, unmapped after):
  the bodies' faults 18k -> 11.5k (round 1's parse 2.6k -> 99), front bodies 44.0 -> 41.1 ms (11 interleaved runs,
  load 7-9); the later stages fault as often as before. `CONCORDE_FRONT_BODY_ROOM=0`, `CONCORDE_FRONT_RECYCLE=0` turn
  them off.
- **The late pieces split sooner** (`early.rs`): the early batch's pieces are a vector in arena order found by a cursor
  (was a SipHash map, 0.6 ms) and the CPU twin's share is picked by sorting packed integer keys (was 1.1 ms): the late
  GPU parse is committed 1.4-2 ms into the parse step instead of 2.7-3.
- Altogether (`docs/SPEED.md`, "The front, eighth round"): front 127.3 -> 114.1 ms, tables 22.4 -> 17.9, build total
  249.3 -> 236.0 (15 interleaved runs against e44ddbd, load 5-8, other processes' GPU use 48-86%).

Same outputs: `front_timing --bodies --digest` (b2edfc6552e09ce2) and `--bodies --defer --digest` equal main's, the
std hello executable is byte-identical, `tests/chain.rs` checks on the std graph that the chain's resolver tables,
merged header paths, collect's types and node tables and every body's records equal those of the stages run one by
one, and `concorde-resolve/tests/heads.rs` checks the one-buffer header pass against the two-buffer one on a small
crate (first run at `CONCORDE_GPU_MAX_MS=100`). No kernel changed.

**Status (2026-12-12, agent "front", ninth and tenth rounds).** The driver waits for every body's paths only where body
preparation puts them onto the flat bodies (`concorde_check::prep::prepare_world_tables`, `prepare_flat` /
`resolve_flat`), the resolver's limit-sized tables are made resident before the splice (`concorde_resolve::reserve`),
staging's derived bodies intern on the pool, the deferred template bodies are parsed on the GPU beside the derived
bodies' generation (`deferred.rs`, with the CPU twin taking half the late tokens), and the splice takes clean subtrees
as runs of old nodes (`splice/place.rs`). Measurements in `docs/SPEED.md` ("The front, ninth round", "tenth round").

**Status (2026-12-12, agent "front2", twelfth round).** Profiled again (`docs/SPEED.md`, "The front, twelfth round");
the body rounds' builtins are planned on the pool and applied in order (`concorde-expand`'s `BuiltinPlan`), the CPU
parser's results are read in place, the bodies flattened ahead are taken on threads (`concorde-check` prep), and
`World::into_ctx` lets the driver free the front's world beside codegen (exit 27 -> 20 ms). Measured and dropped: more
loader workers, the big files' walk split across workers, the body counting pass committed after collect.

**Status (2026-12-12, agent "speed3").** The front's pool jobs are claimed jobs (`concorde_cpu::Pool::run_claimed`:
workers that start after the caller's share skip the job, so no caller waits for late workers), and once the front has
its Metal context the shared pool and the item parser's pool leave the utility class for user-initiated (`run.rs`;
`CONCORDE_POOL_QOS=utility` keeps them), as do pools made later and the loader's workers once the boot's libraries are
built (`concorde_cpu::after_boot`). Measurements in `docs/SPEED.md` ("Speed round three").

**Status (2026-12-12, agent "front3").** The splice's heap corruption (tests/ui `binding/pat-ranges.rs`: 4.29M rows
written into columns of 2.95M) came from a parse error the front never reported. `::NUM1 ... ::m::NUM2` is a range
pattern whose lower bound is a global path; the parser's `Look::Range` (CPU twin and `parse_look.metal`) did not
accept a leading `::`, so the bound was read as a lone path and the `...` was an error. A unit that fails to parse
leaves the nodes it had open with `tok_hi` unset, and the relocation's sizes `S[tok_hi] - (S[tok_lo] + j)` come out 0
and -1; the splice took a node of size -1 as a run. With one such statement the body was an `E_BLOCK` of size 0: `main`
ran empty and "passed". The other GPU trip of the sweep (`pattern/match-struct-var-having-boxed-field.rs`, fixed in
the grammar earlier) was the same class. Now:
- `Look::Range` accepts `::` (GPU equal to the twin on a snippet with global, qualified and half-open bounds,
  `concorde-syntax/tests/cpu_bodies.rs`; `fragments.rs`, m4 `f26_range_patterns`, `tests/replay.rs`).
- **Any parse error fails the front** (`run.rs`): the loader's (`Loaded::diags`, right after the load) and the
  expander's (`Expander::syntax_errors`: bodies, and the outputs of item and body macros, after the item rounds and
  after the bodies), with `file:line:col` (an output's error names the macro call). Before, the driver never looked at
  them: a header error lost the items after it ("no `main`"), a body error ran an empty body, an output error ended in
  a solver panic. `tests/syntax_errors.rs`. A unit's error at its end (the input ended too early) is counted in the
  unit's own file, not the next one (`concorde-syntax` `cpu::errors::at_unit`, GPU path the same).
- **The splice checks what it placed** (`splice::nested`, per file on the pass-2 workers): every node lies in the
  file, has a subtree of at least itself, and its parent is the innermost subtree that holds it. A mismatch, and more
  rows than columns, are errors (`splice` returns `Result`), not a panic or corruption; resolve, collect and the body
  resolver index the GPU columns with these parents and sizes. Cost not measurable (splice 8.1 vs 8.7 ms, medians of
  11 interleaved std hello builds at load 9-10, the check on in the first). The expander's `scan` steps at least one
  node past a dead one and its cfg kills are clamped, so a broken arena cannot spin it before the front's check.

Front-side sweep groups, same session (`docs/LOWER.md`, "M4 sweep of 2026-12-12"; m4 `f27_items_new_syntax`):
- `type const NAME: T [= v];` (min_generic_const_args) parses as a `CONST` item flagged `F_TYPE_CONST` (AST.md), in
  traits, impls and modules: 3 of its 12 cases pass; the rest fail later (the checker's associated const bindings
  `Foo<N = 3>` and `supertrait_item_shadowing`'s choice of the subtrait's item; lowering of an ADT const parameter).
- Contract clauses (`contract_requires { .. }`, `contract_ensures { .. }`) between a fn's signature and its body are
  skipped by the grammar: no node. Exact with contract checks off (rustc's default, and the sweep drops
  `-Zcontract-checks`); with checks on, a contract that fails does not abort here. 10 of 10.
- Externally implementable items: lowering's `eii.rs` (agent "front3"): 7 of 7.
- The entry point is the root module's `main` (`concorde-lower` `worklist::user_fn`): a `main` of a nested module or
  impl that came first in def order was taken (`mod a { pub fn main() {} } fn main() {}` ran `a::main`); without one,
  a `use` at the root that names `main` (`use self::app::{start::run as main};`, `worklist::imported_main`: the
  path's def path from the crate root; globs and re-exports are not followed). m4 `f28_imported_main`.
- `x.match { arms }` (postfix_match) parses as the `E_MATCH` of `match x { arms }` (`primary.rs`; GPU equal to the
  twin on a chained snippet, `cpu_bodies.rs`; `fragments.rs`).

Full tests/ui run-pass sweep with all of the above (`corpus/results/front3-full.*`, 18:20-18:43, other agents on the
machine) against round 3: 2,684 -> 2,699 pass of 3,411 counted (78.69% -> 79.13%), 22 gained (contracts 10, eii 7,
`type const` 3, `binding/pat-ranges.rs`, `entry-point/imported_main_from_inner_mod.rs`), 7 lost. Six of the lost
"passed" with a body the parser had failed on: the error was dropped and the function ran without the code it
could not parse, so nothing it asserted ran. They now fail with the parse error: `x.match` (now parsed), `use ||`
closures (ergonomic_clones, 2), `&pin mut self` (pin_ergonomics), `reuse` in a body (fn delegation), `try` as an
identifier in edition 2015 (the parser has no editions). The seventh, `threads-sendsync/comm.rs`, prints from two
threads in an order the OS picks.

**Grammar check (2026-12-12, agent "front3", second round).** `concorde-syntax`'s `examples/grammar_check.rs` parses
files with the CPU parser (header pass and every body, CPU only) and lists each parse error with its line and tokens.
Over the 3,280 tests/ui run-pass files rustc accepts: 39 with errors, then 37 after `x.yield` (postfix yield, the
`E_YIELD` of `yield x`) and `unsafe static` in an `unsafe extern` block (GPU equal to the twin, `cpu_bodies.rs`;
`fragments.rs`; `coroutine/postfix-yield.rs` passes). The gaps left, by construct (macro bodies are token trees here,
so what macros make is not checked):
- fn delegation, `reuse PATH [as NAME] [{ target }|;]`, `reuse Trait::{a, b}`, `reuse <F as Trait>::*`, `reuse impl
  Trait for S { .. }`, as items and as statements: 25 files;
- `try` as an identifier in edition 2015 (`let try`, `fn try()`, the `try!` macro): 3 files; the parser has no
  editions (`async`, `await`, `dyn`, `try`, `gen` differ by edition);
- ergonomic clones, `use || ..` closures and `x.use`: 3 files;
- pin ergonomics, `&pin mut T` / `&pin const T` types and `&pin mut x`: 2 files;
- `for await` loops: 2 files;
- return-type notation `foo(..): Bound` in generic arguments: 1 file;
- a brace macro call ending a match arm's body is not a statement boundary there (`X if c => unit! {} | X,` is a
  `|` of the arm's value, `parser/macro/statement-boundaries.rs`): 1 file.

**Status (2026-12-12, agent "front4").** The grammar check is at 0 of 3,280 files with parse errors (37 before):
- **Editions** are per token (`concorde-syntax/AST.md`, "Editions"): the loader marks the keywords of later editions
  in an older crate's tokens (`TokenFlags::WEAK`, `concorde_lex::mark_edition`; the std graph's 2015 crate
  `rustc_demangle` and its 2018/2021 crates too), expansion copies the flag, the classifier makes them identifiers
  (a 2015 `dyn` is a trait object only where a bound follows). `grammar_check` parses each test in its
  `//@ edition:` (default 2015). The `try` gap (3 files) is gone; m4 `f32_edition_2015_words`.
- **New syntax parsed** (GPU equal to the twin, `cpu_bodies.rs` `new_syntax_bodies_match`; `fragments.rs`): fn
  delegation (`REUSE`, `REUSE_ITEM`, `reuse impl` as an `IMPL` flagged `F_REUSE_IMPL`), `use ||` closures and `x.use`,
  `&pin mut/const` types, expressions and `self`, `for await`, return-type notation, and a brace macro call inside a
  match arm's expression (`CTX_ARM`; the same through `$e:expr`'s invisible parentheses is not done: `E_PAREN` is not
  block-like, `parser/macro/statement-boundaries.rs` fails there). `reuse` and `pin` are pre-seeded names (ids 135,
  136; the dynamic symbols start at 137), so the front digest changed with the renumbering only: every arena column
  but `payload`, the token columns but `aux`, the header paths and the body records hash the same.
- **Semantics**: ergonomic clones (TYPES.md rules 120-121; tests/ui ergonomic-clones 3/3, m4 `f33_ergonomic_clones`);
  return-type notation is ignored by the later stages, which is what a run needs (`duplicate-bound.rs` passes). Not
  done, and failing the build at the splice with `unsupported: ..` and the position (`splice::unsupported`, one pass
  over each file's kinds on the splice's workers; `tests/syntax_errors.rs`): fn delegation (ignored, a `reuse` in a
  trait impl fell back to the trait's default method, and 5 of the 25 tests "passed" that way), pin ergonomics
  (since agent tail1 only `&pin` in a header other than a fn's parameter and return types, `header_pin`, and `&pin mut
  self`: `concorde-check` makes `Pin<&mut T>` and its coercions, `docs/TYPES.md` rule 641), `for await` (async iteration, agent "async2"'s coroutines).
- **A macro's statement-position output of any size** (agent lower2's frame-slot program kept about 300 of 480 steps
  of one expansion): such an output is one `ENTRY_STMTS` unit, which ran out of its instruction budget
  (`isa::unit_fuel`, 2^17); the front ignored parse errors then, so the statements after that point were dropped.
  The `ENTRY_STMTS` entry now cuts a big list into chunk units as a block's contents are (`CTX_TOP`: a list that
  cannot be cut is parsed in place, not queued again); a unit out of its budget says so in its message, and fails the
  build like any parse error. `tests/frags.rs` `big_statement_list_fragments_are_cut` (GPU equal to the twin), m4
  `f34_big_macro_statements` (480 steps, 600 `let`s; 5,000 steps build in 0.8 s).
- Walks that step by a node's size (`c += size[c]`) in the front, resolve's CPU twin, check prep and load now always
  advance (saturating, at least 1): a failed unit's nodes of size 0 or -1 cannot spin them.

**Status (2026-12-12, agent "deleg").** Fn delegation (`reuse`) compiles: the splice makes each delegated fn an `FN`
of the merged arena (`splice/deleg.rs`; a single `reuse path` is one, a list's `REUSE` stays with one per
`REUSE_ITEM`), the front parses a delegation's target block as a body (`bodies.rs`), and `concorde-check` gives the
fns their signatures and bodies (`prep/deleg.rs`, `docs/TYPES.md` rules 180-188). A glob (`reuse prefix::*`, `reuse
impl`) gets an `FN` child per fn of its trait, which the splice finds by its name before resolve (`Globs`; checked
after resolve). `REUSE_ITEM`'s payload is a symbol (`concorde-load` `payload.rs` left it a worker-local id). tests/ui
delegation run-pass: 25 of 25 (0 before; 5 "passed" before front4 by ignoring the `reuse`); of the check-pass ones,
`impl-reuse-pass.rs` does not parse (`reuse unsafe impl`, `reuse const impl`) and `fn-header.rs` needs its aux
crate. `for await` compiles (`concorde-check` `prep/for_await.rs`, TYPES.md rule 189; tests/ui `async-await/for-await*`
2/2). The expander leaves a block-like `$e:expr` fragment unwrapped (`concorde-expand` `plan::wrap::block_like`): rustc
decides statement and match-arm boundaries looking through the invisible parentheses, so `parser/macro/
statement-boundaries.rs` passes; the front digest is `d222a740da033112` since (145 std fragments lost their
parentheses: 290 tokens, 114 merged nodes; defs, imports, entries and paths are the same). Derive output is lexed in
the edition of the item's crate (`mark_derive_edition`: a 2015 field `try` or `dyn`). Not done: pin ergonomics
(`&pin` stays an `unsupported:` error at the splice; see the agent's report). A re-sweep of 233 tests/ui cases
(macros, parser, hygiene, async-await, delegation, editions, ..) against front4's: 44 more pass, none fewer.

**Status (2026-12-12, agent "crates").** Several crates (`docs/ARCHITECTURE.md`, "Several crates"): `Options::libs`
(`concorde_load::LibCrate`: a library compiled from source with the user crate, its `(extern name, lib index)`
dependencies and compile-time environment), `Options::libs_given` (each library's root as named on its command line)
and `Options::user_externs` go to the loader (`LoadOptions::libs`, `user_externs`: crate ids after the std graph,
the user crate last). The expander's `lib_roots` name the libraries' files for `file!` (`display_path`: an exact root,
else the crate whose root's directory is the longest prefix). Nothing else in the front changed: every stage was
already generic over crates (`CrateMap`, `crate_infos`: a library's extern prelude is its dependencies, its edition,
cfgs and `#![no_std]` its own). A library's `env!` / `option_env!` read the environment its own build recorded
(`Expander::env_sealed`: no fallback to this process's environment, as rustc reads it when it compiles the crate). A
macro name no definition has is looked up among the crate's renaming `use` leaves (`use std::unreachable as never;`,
`pub use two_macros::macro_one as bar;`, `concorde-expand` `scope.rs`, `renamed`: an index over the arena, extended as it
grows, built only on a failed lookup, which the std graph never has).

Not done: `include!` of a loaded file is read again by the expander (so the loader's parse errors in an included file
do not fail the build: the expander parses it with the entry of its position, an expression or statements in a body,
and reports its own; tests/ui `macro-comma-support-rpass.rs`), a second `cfg_attr` attribute of one
`#[cfg_attr(..)]` has no node (counted), macro 2.0 item hygiene.

**Status (2026-12-13, agent "procmacro").** Proc macros (`docs/ARCHITECTURE.md`, "Proc macros"): `Options::proc_macro`
loads `proc_macro` and `rustc_literal_escaper`, `Options::pm` hands the expander the running macro host and the stub
crates' macros (`Expander::pm_setup`, after adapt), `Options::pm_host_crates` (a host build) gives the proc-macro crates
their macro lists after the item rounds (`Expander::expand_proc_macro_decls`), sent to `Options::pm_decls` at once. The
splice emits the output of an attribute macro in place of its item (an item-kind node whose expansion has a macro id; a
derive's has none).

**Proc macros beside the host (2026-12-13, agent "pm2").** A program's front (`Options::pm`) runs while its macro host is
still being built: its item rounds hold the proc macros back (`Expander::pm_hold`) and stop where only they are left,
then the bodies of every crate that cannot see their outputs are parsed and expanded (`bodies::expand_all_but`, the std
graph and the libraries that do not use the proc-macro crates: the early batch goes to them), then the rounds go on with
the proc macros (whose invocations wait for the host), then the remaining bodies (the program's crates, the items the
macros made). The order is fixed, so the output does not depend on when the host comes up. Until the proc macros' turn
the front's threads are `Utility` (`concorde_cpu::set_beside`) and the expander has a pool of its own (the shared pool
runs one job at a time, and the host's build uses it), so the host's build, which the program waits for, keeps the
cores it uses.

**One world for a program and its macro host (2026-12-13, agent "pmshare").** `run_shared` (`Options::share`: the
library index of the host's root and, per stub crate, the proc-macro crate it stands for) runs one front for the std
graph, the host's crates and the program's (docs/ARCHITECTURE.md, "One world for the program and its host"). The item
rounds start with the program's crates held (`Expander::pm_hold_crates`: their roots join the held items, so nothing in
them expands); once the host's crates are done, `expand_proc_macro_decls` makes their macro lists, `Expander::pm_fill`
gives each stub crate (loaded with a placeholder item) its `macro_rules!` as an expansion of its root and scans the
program's files again for attribute macros, and the rounds go on with the program's crates, the proc macros held. After
the bodies that cannot see a proc macro's output and the header type macros, the host's world is made by `world_of`
(the rest of the old `run_with`, from the splice to collect) with a crate limit: `splice` emits the crates before it,
`crate_infos`, `ctx_tables` and `compat::corpus` take the spliced crates only. The caller's hook builds and starts the
host from it and gives the context, the loader's output and the expander back (`WorldRest::into_front`); the front
then expands the proc macros and the remaining bodies and makes the whole world with fresh buffers (`Tail::fresh`).
The host's world is a prefix of the whole one: on the derive program 2,579,363 nodes and 121,579 defs equal, collect's
types from id 2,032 on not (42,001 of 42,041 are the host's; collect interns round by round). The body expansion of a
proc macro waits while the invocations are held (`found`): a header's `identity!(bool)` reached the host before it was
built. `run_with`'s side job is `Fn` now (the shared front runs it once per world). With `ShareOpts::own_bodies_only` (the
program's check takes the host's typed bodies) the program's world makes the paths of its own crates' bodies only
(`World::body_paths`, the chain's count and CPU share; `Front::path_leaves`; the header pass still reads every leaf) and
the side job flattens only those (`run_shared`'s side job gets the first such crate).

A `mod name;` whose file is not there does not fail the load (`Loaded::missing_mods`): rustc loads a module's file when
expansion reaches its declaration, so an attribute macro that consumes the module around it (`#[attr] unsafe mod m { mod
gone; }`, tests/ui `proc-macro/unsafe-mod.rs`) leaves it out. After the bodies, every recorded declaration that is still
live fails the build with the loader's message (`missing_modules`). The splice puts an attribute macro's output in place
of the statement or expression it stood on (`splice/body.rs`: any non-item body node with an expansion).

`cargo run --release -p concorde-front --example front_timing [-- --lazy] [--bodies] [--digest]` prints the per-stage
breakdown (the whole std graph; `--lazy` leaves `core_arch` and `core_simd` out, for comparisons only).
`--example body_twin [-- --gpu N]` runs the body resolver's twin over every body and prints the loop maxima the fuel
budgets come from (`--gpu N`: the kernels on N bodies, compared with the twin; with `CONCORDE_FRONT_BODY_PATHS=0` the
front leaves its own run out, for the first runs of a changed kernel; `TWIN_UNRESOLVED=N` lists the most common
unresolved body paths). front_timing's `CONCORDE_FRONT_DIAGS=1` lists every expander diagnostic with its position,
`CONCORDE_FRONT_UNRESOLVED=N` the unresolved header paths. Tests (need
`CONCORDE_ORACLE_DUMPS`, a directory with `{core,alloc,std}/{resolve,sigs,items}.txt` from `concorde-oracle`, and
`target/oracle/{core,alloc,std,inst}`): `--test-threads=1`.
