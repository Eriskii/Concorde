# concorde-front

The front half of the compiler as one driver path (`run`): `concorde-load` (CPU) -> expander input -> item-position
expansion (`concorde-expand`, CPU) -> a spliced arena -> `concorde-resolve` -> `concorde-ty` headers and impl index -> the CPU
solver's world. The stages are unchanged except where noted; every seam is a small module here.

| module | seam | what the receiving stage needed |
| --- | --- | --- |
| `adapt` | load -> expand | `ExpandInput` columns (copied), compact crate ids (unloaded crates left out), `CrateInfo` (cfg set, env, deps), `FileMeta`, and a `ModResolver` that maps a `mod x;` node (in a file or in an expansion) to its loaded file through the loader's `(parent module, name)` table |
| `splice` | expand -> resolve, ty | resolve finds containers by arena contiguity, not by `parent`; so one contiguous range per crate, expansion outputs spliced under the node the call was a child of (after the written children, in rustc's queue order), expanded calls and cfg-dead subtrees dropped, `FILE` roots separate, `ModFile` pairs |
| `cfgattr` | expand -> ty | `#[cfg_attr(p, repr(C))]` becomes the `ATTR` node `repr` (payload = name, `tok_lo` = its first token), applied by the splice to each row it emits |
| `inputs` | -> resolve, ty | `CrateInfo` (ranges, edition, `no_core`/`no_std`, extern prelude), `WellKnown` and `TyWellKnown` as constants (pre-seeded symbols; `$crate` is `aux == DOLLAR_CRATE`), `Hygiene` (`tok_ctx`, `ctx_crate` from the expander's contexts), token columns for `TokenView` |
| `macros` | resolve -> expand | path-based macro calls re-resolved with `Resolved::query` in `NS_MACRO`, compared with the expander's own result |
| `compat` | -> solver, oracles | the harness `Corpus` that `concorde-ty::dump` and `World::build` read, made by moving the uploaded buffers |
| `bodies` | expand -> splice | with `Options::bodies`: every body leaf (`FN_BODY`, `CONST_INIT` of a fn, const or static, also one the header parser or a macro filled in place) parsed and expanded, round by round for the bodies of items declared inside bodies |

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
body under its leaf (`splice/body.rs`: macro nodes replaced by their expansion roots, items inside bodies emitted as in
headers, item-free body subtrees flagged `NOT_HEADER` for the type stage) and records the leaves (`Merged::body_leaves`).
`resolve_headers` gives the items inside bodies DefIds; then `Resolved::resolve_bodies` resolves every path of every
body on the GPU (one thread per body; CPU twin `concorde_resolve::twin`, equality test `tests/body_twin.rs`) and
`merge_body_paths` writes the records of type paths into `pres`/`pflags` before collect, so the headers of items inside
bodies resolve. `World::bodies` (the records) and `World::merged_old` (expander node of every arena node) go to body
preparation (`concorde-check` `prep::records`). Std hello (`concorde scoreboard`): 53,998 bodies, 386,781 records, all
from the GPU resolver; GPU 14 ms (+0.8 ms counting), the front's "body paths" stage about 20 ms.

**Status (2026-12-10, agent "fixed").** Done: the body resolver under GPU safety rule 0 (twin, fuel and status words in
every `concorde-resolve` kernel loop and in `concorde-ty`'s `node_alive`, staged first runs, equality test), body
paths from the front in the driver and in `concorde-check`'s oracle example, the old CPU locals walk and query sets
kept only for bodies without records (none on the std graph; `BodyBatch::cpu_resolved`). Next: the body resolver's
GPU time (one thread per body is latency-bound; split the walk from the lookups: per body scopes, then one thread per
path), fuel for the remaining `concorde-ty` header-kernel loops, hygiene of locals, glob imports in blocks.

Not done: `include!` of a loaded file is read again by the expander, a second `cfg_attr` attribute of one
`#[cfg_attr(..)]` has no node (counted), macro 2.0 item hygiene.

`cargo run --release -p concorde-front --example front_timing [-- --lazy] [--bodies] [--digest]` prints the per-stage
breakdown (the whole std graph; `--lazy` leaves `core_arch` and `core_simd` out, for comparisons only).
`--example body_twin [-- --gpu N]` runs the body resolver's twin over every body and prints the loop maxima the fuel
budgets come from (`--gpu N`: the kernels on N bodies, compared with the twin; with `CONCORDE_FRONT_BODY_PATHS=0` the
front leaves its own run out, for the first runs of a changed kernel). Tests (need
`CONCORDE_ORACLE_DUMPS`, a directory with `{core,alloc,std}/{resolve,sigs,items}.txt` from `concorde-oracle`, and
`target/oracle/{core,alloc,std,inst}`): `--test-threads=1`.
