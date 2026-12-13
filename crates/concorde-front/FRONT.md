# concorde-front

The front half of the compiler as one driver path (`run`, `run_with`, `run_shared`): `concorde-load` (CPU) -> the
expander's input -> item-position expansion (`concorde-expand`, CPU) -> every body parsed and expanded -> one spliced
arena -> `concorde-resolve` (headers, then every body's paths) -> `concorde-ty` (collect: types, signatures, impl
index) -> the `World` the checker and the lowering read. Every seam between two stages is a small module here.

| module | seam | what the receiving stage needs |
| --- | --- | --- |
| `adapt` | load -> expand | the token, source and arena columns (handed over without a copy when the allocator can adopt them, `Loaded::take_columns` / `take_src`; else copied on all cores), compact crate ids (`CrateMap`; crates not loaded left out; a user crate whose root file has no tokens gets a `FILE` node over none, `empty_user_root`), `CrateInfo` (cfg set, env, deps), `FileMeta`, and a `ModResolver` that maps a `mod x;` node (in a file or an expansion) to its loaded file through the loader's `(parent module, name)` table |
| `splice` | expand -> resolve, ty | resolve finds containers by arena contiguity, not by `parent`: one contiguous range per crate, expansion outputs under the node the call was a child of (after the written children, in rustc's expansion order: `order.rs`, a pre-order walk of the expansion tree, which numbers `{impl#N}` and `{extern#N}` as rustc does), a crate root's own expansion (the `--test` harness) after the root's items, expanded calls and cfg-dead subtrees dropped, `FILE` roots separate with `ModFile` pairs; clean subtrees are copied as runs of old nodes (`place.rs`) |
| `splice/body` | expand -> resolve, ty | each parsed body under its leaf: macro nodes replaced by their expansion roots (a `field_of!` `TY_MACRO` stays over its container type), an attribute macro's or derive's output on a statement or expression in its place, items inside bodies as in headers, item-free body subtrees flagged `NOT_HEADER` (the type stage skips them) |
| `splice/deleg` | expand -> resolve, ty | fn delegation (`reuse`): each delegated fn an `FN` (named by its rename or last segment), a list's `REUSE` kept with an `FN` per `REUSE_ITEM`, a glob's with an `FN` per fn of its trait (found by name before resolve, checked after); `concorde-check` `prep/deleg.rs` gives them signatures and bodies |
| `splice/types` | expand -> resolve, ty | an expanded type macro of a header replaced by its output; a pattern type (`pattern_type!(T is P)`) keeps its `TY_MACRO` node with the base type as first child (layout reads the range from the call's tokens), except in impl headers (left unexpanded) |
| `cfgattr` | expand -> ty | `#[cfg_attr(p, repr(C))]` becomes the `ATTR` node `repr` (payload = name, `tok_lo` = its first token), applied by the splice to each row it emits |
| `inputs` | -> resolve, ty | `CrateInfo` (ranges, edition, `no_core`/`no_std`, extern prelude), `WellKnown` and `TyWellKnown` as constants (pre-seeded symbols; `$crate` is `aux == DOLLAR_CRATE`), `Hygiene` (`tok_ctx`, `ctx_crate`), the token columns for `TokenView` |
| `upload` | -> resolve, ty | the token and source buffers, allocated early, filled on worker threads while this thread splices (`overlapped`), and made resident (`make_resident`) |
| `bodies`, `early`, `deferred` | expand -> splice | with `Options::bodies` (on in the driver): every body parsed and expanded, below |
| `chain` | resolve -> ty | resolve, the header pass and collect as one chain of command buffers, with every body's paths queued behind (below) |
| `macros` | resolve -> expand | path-based macro calls re-resolved with `Resolved::query` in `NS_MACRO`, compared with the expander's result (`tests/macro_paths.rs`) |
| `compat` | -> solver, oracles | the harness `Corpus` that `concorde-ty::dump` and `World::build` read, made by moving the uploaded buffers |
| `world`, `errors` | front -> caller | `world_of` (the splice through collect, for every crate or for the host's crates of a shared world), `World`, `WorldRest`; the front's errors |
| `side` | front -> caller | `run_with(opts, t0, job)`: the caller's job over the final expander on a thread of its own from the end of the splice to the end of collect (the driver flattens every body there, `concorde_check::prep::preflat`) |
| `replay` | -> tests | the front with no GPU work and the GPU stages' CPU twins with their loop counts, for inputs that misbehaved on the GPU (`examples/cpu_replay.rs`, `tests/replay.rs`) |

`concorde-lex` pre-seeds the names the stages look for (`sym::S_*`; the dynamic symbols start at `FIRST_DYNAMIC`), and
`LexOutput::from_columns` wraps the front's buffers.

## Stages

**Load and adapt.** The loader (`concorde-load/FORMAT.md`) reads and parses every file of the graph; adapt hands its
columns to the expander and builds the symbols' text index on another thread meanwhile. A parse error in a loaded file
fails the front at once (`errors::load_syntax_errors`; a file brought in by `include!` is parsed again by the expander
at its position, which reports its own errors).

**Item expansion.** `Expander::start` (cfg, macro definitions compiled), then rounds until nothing is left
(`concorde-expand/EXPAND.md`). Pages are faulted in on threads of their own ahead of the writes that would fault them on
every core at once: the next 0.5x loaded tokens and 0.7x nodes of the expander's columns until round 0
(`adapt::room`), round 0's parse buffers (`Syn::prefault_job`); from round 1 to the end of the bodies the CPU parser's
dropped buffers are zeroed and reused (`concorde_cpu::recycle_start`, at most 256 MiB). After the rounds: the type
macros of headers (`Expander::expand_header_types`), a host build's proc-macro declarations, the `--test` harness.

**Bodies** (`bodies.rs`). Every body leaf (`FN_BODY`, the `CONST_INIT` of a fn, const or static, a delegation's
target block, and a header's array length, discriminant or const argument that declares a macro) that is live and
part of a crate is parsed and expanded, round by round for the bodies of items declared inside bodies (at most 32
levels). A round stages its leaves' tokens on the pool and parses them in one GPU batch when it has at least 64k tokens
(`syntax_glue::GpuSyn`), else on the CPU twin (the same arena). The first round is faster three ways:

- the *early batch* (`early.rs`): right after `Expander::start`, the bodies already linked are plain copies of loaded
  tokens; they are gathered and their parse committed at once, waited for after the item rounds. A staged piece that
  copies the same tokens for the same leaf takes its nodes from the batch;
- the *deferred bodies' batch* (`deferred.rs`): the deferred template bodies' tokens are written from their plans and
  their parse committed while staging generates and lexes the derived bodies (13,487 pieces on the std graph);
- the *late pieces* (the rest) are split: the CPU twin parses the longest ones (30% of their tokens, 50% once the
  deferred batch took its pieces: the GPU parse is bound by its longest units) while the GPU parses the others.

The parts are assembled piece by piece into exactly the arena one parse of the staged range gives (a unit's nodes are
contiguous, ordered by token, and depend on its tokens and entry only).

**Errors.** Any parse error fails the front with `file:line:col` (`errors::syntax_errors`; an output's error names the
macro call; an expanded `compile_error!` is the error): a unit that fails to parse leaves subtree sizes the splice
cannot use. Syntax that parses but that no later stage implements fails the splice with `unsupported: ..`
(`splice::unsupported`: `&pin` outside a fn's parameter and return types, a glob delegation whose trait is not found).
A `mod name;` whose file is missing fails the build only if its declaration is still live after expansion
(`errors::missing_modules`). The splice checks that what it placed nests (`splice::nested`).

**Resolve, body paths, collect.** `resolve_headers` gives every item (those inside bodies too) a DefId. Every path of
every body is resolved on the GPU (`Resolved::resolve_bodies`, one thread per body; CPU twin `concorde_resolve::twin`,
`tests/body_twin.rs`), and the records of type paths are merged into the header path table before collect, so the
headers of items inside bodies resolve. With `Options::defer_body_paths` (the driver) the front runs only the *header
pass* before collect (`Resolved::resolve_body_heads`: the type paths and trait bounds outside `NOT_HEADER` subtrees,
12,593 records on the std graph; `tests/head_pass.rs`), and the caller takes every body's paths after it
(`World::body_paths`). Then resolve, the header pass and collect run as one chain of command buffers (`chain.rs`,
`tests/chain.rs`): each is committed behind the other and the GPU runs them with no CPU round trip (Metal orders two
command buffers of a queue only when one writes a buffer the other binds, `concorde-gpu/examples/queues.rs`). Every
body's paths are queued behind collect: their counting pass reads the arena only and runs beside the resolver, their
paths pass reads collect's status words first. The largest bodies (70% of the body nodes) are resolved by the CPU twin
on this thread while the GPU runs collect (`BodySplit`). If the resolver needed more than its first command buffer, the
header pass and collect run again on its final tables (and the body paths are left to `World::body_paths`).

What is final when, with the deferral:

| when | what |
| --- | --- |
| after the splice and staging | the arena (`Staged`, then `Corpus`), tokens, `Merged` (body leaves, `old`), the final expander (the side job starts) |
| after resolve | defs, containers, name tables, imports, entries; the header path table except the paths of items inside bodies (`IN_BODY`) |
| after the header pass | the header path table for every path collect reads; the type paths of item-free body subtrees stay `IN_BODY` (nothing after the front reads them) |
| after collect (`run` returns) | `Lowered` (types, interner, impl index, signatures): all `Dump`, `SWorld::build`, the facts, the traits in scope of every module and the param-env table need |
| after `World::body_paths()` (on the context's thread) | the body records (`World::bodies`), byte-identical to the front's own pass: needed by `Facts::body_traits`, `BodySrc` and `prepare_batch` |

**GPU residency.** The Metal driver wires and maps a buffer when the first command buffer that uses it is submitted
(about 4 ms for the 150 MB of staged columns, 4 more for the type stage's tables). So the type stage's tables
(`concorde_ty::Reserve`), the splice's columns and the token buffers are allocated before the expansion, faulted in on
threads of their own, and made resident by a command buffer that touches one element of each while the CPU expands;
the resolver's tables likewise during the splice (`concorde_resolve::reserve`). The GPU's clocks are kept up during the
long CPU stages (`concorde_gpu::boot::pump_start`).

**Threads.** The expander's pool and the item parser's leave the utility class for user-initiated once the device is up
(`concorde_cpu::note_boot_done`; at utility they lose the cores to other processes: the build 229 -> 217 ms at load
14-18). The splice and the copies run on the cores but two, at most 16 (`upload::workers`).

## Proc macros and several crates

`Options::libs` are libraries compiled from source with the user crate (`concorde_load::LibCrate`; crate ids after the
std graph, the user crate last; `CrateMap::lib` maps a library index to its expander id). A library's `env!` reads the
environment its own build recorded (`Expander::env_sealed`). `Options::proc_macro` loads `proc_macro`; `Options::pm`
hands the expander the running macro host and the stub crates' macros; `Options::pm_host_crates` (a host build) gives
the proc-macro crates their macro lists after the item rounds, sent to `Options::pm_decls` at once.

A program's front (`Options::pm`) runs beside its macro host's build: the item rounds hold the proc macros back
(`Expander::pm_hold`), the bodies of every crate that cannot see their outputs are parsed and expanded
(`bodies::expand_all_but`), then the rounds go on with the proc macros (whose invocations wait for the host), then the
remaining bodies. The order is fixed, so the output does not depend on when the host comes up. Until then the front's
threads are `Utility` (`concorde_cpu::set_beside`) and the expander has a pool of its own.

`run_shared` (`Options::share`) runs one front for the std graph, the host's crates and the program's
(`docs/ARCHITECTURE.md`, "One world for the program and its host"): the program's crates are held
(`Expander::pm_hold_crates`) until the host's crates have listed their macros, `Expander::pm_fill` gives each stub crate
its `macro_rules!`, then the host's world (every crate up to the host's root: a prefix of the whole world) goes to the
caller's hook, which builds and starts the host and gives the context, the loader's output and the expander back
(`WorldRest::into_front`). The whole world's buffers are made on threads of their own meanwhile (`world::NextTail`).
With `ShareOpts::own_bodies_only` the program's world makes only its own crates' body paths (`Front::path_leaves`).

## Numbers

Std hello (`concorde build examples/hello_m3.rs --timings`, the `front:` line), medians of 7 runs at load 8-11, with
other agents' jobs on the machine: load 19.9, adapt 1.4, expand 24.0, bodies 31.5, splice 8.8, upload 0.6, resolve 9.1,
header paths 7.2, collect 6.2 ms; the front 110 ms of a 213 ms build. On the std graph: 54,516 bodies, the header pass
12,593 records.

## Running and checking

- `cargo run --release -p concorde-front --example front_timing -- [--bodies [--defer]] [--digest] [--repeat N]
  [--unresolved N] [--diags] [--lazy]`: the per-stage breakdown on the std graph. `--digest` hashes every output the
  later stages read (gates.sh hashes its lines: `de4134c4cbfafdc5`); a refactor must leave it unchanged. `--repeat N`
  counts the distinct digests of N fronts in one process (gates.sh's determinism line).
- `--example expand_timing [-- --runs N]`: the load and the item rounds alone on the CPU, on the driver's allocator.
- `--example body_twin [-- --lazy] [--threads N] [--unresolved N] [--dump FILE]`: the body resolver's twin over every
  body, with the loop maxima the fuel budgets come from. `--example resolve_fuel`, `--example cpu_replay <file.rs>` (no GPU work), `--example
  parse_cache FILE` (the tokens in `cpu_bench`'s cache format, `docs/SPEED.md`).
- Tests: `cargo test --release -p concorde-front -- --test-threads=1` (the std graph through the front; the oracle tests
  need `CONCORDE_ORACLE_DUMPS`, a directory with `{core,alloc,std}/{resolve,sigs,items}.txt` from `concorde-oracle`).
- Environment: `CONCORDE_FRONT_TRACE=1` prints each stage's and round's numbers on stderr (the loader's included);
  its comma-separated words add `files` (a line per loaded file), `imports` (imports that found nothing) and `errors`
  (every syntax error, not just the first). `CONCORDE_FRONT_BODY_PATHS=0` leaves every body's paths and the header pass
  out (for the first runs of a changed body kernel, GPU safety rule 0). `CONCORDE_BODY_PARSE=cpu` parses the bodies with
  the CPU twin. `CONCORDE_FRONT_PUMP=0` (read by the driver too) turns off the GPU clock pump.

## Tried and not kept

- The header pass without the deferral only adds its own time, so without `defer_body_paths` the full body pass runs
  before collect. The header pass over only the 3,593 bodies that hold items: no faster (the longest walks are among
  them).
- Every body's paths beside collect instead of behind it: the two took 19-20 ms together and collect, which the front
  waits for, was as slow as the body paths (last in `26211dcc` as `CONCORDE_FRONT_EARLY_BODY_PATHS=beside`).
- Loader scheduling discovery first, more loader workers, the big files' walk split across workers, each spliced file
  emitted once into rows, macro_rules waves of few tokens on the calling thread: no gain (`docs/SPEED.md`).
- The A/B switches of the front's overlaps (the chain, the early and deferred batches, the rooms and prefaults,
  buffer recycling, the reserves, the next world's buffers, the pipeline prewarm; each measured in `docs/SPEED.md`)
  were removed once they won; the last commit with them is `26211dcc`.

## Known gaps

`include!` of a loaded file is read again by the expander; a second `cfg_attr` attribute of one `#[cfg_attr(..)]` has
no node; macro 2.0 item hygiene is not done (def-site resolution is a fallback); `&pin` outside fn signatures is
`unsupported`.
