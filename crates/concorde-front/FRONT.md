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

Not done: bodies (expression-position macros stay unexpanded, `FN_BODY` leaves are opaque), `include!` of a loaded
file is read again by the expander, a second `cfg_attr` attribute of one `#[cfg_attr(..)]` has no node (counted),
macro 2.0 item hygiene.

`cargo run --release -p concorde-front --example front_timing [-- --lazy]` prints the per-stage breakdown (the whole
std graph; `--lazy` leaves `core_arch` and `core_simd` out, for comparisons only). Tests (need
`CONCORDE_ORACLE_DUMPS`, a directory with `{core,alloc,std}/{resolve,sigs,items}.txt` from `concorde-oracle`, and
`target/oracle/{core,alloc,std,inst}`): `--test-threads=1`.
