# concorde-resolve: formats

Name resolution for the middle (`docs/MIDDLE.md`, "concorde-resolve"): DefIds, module name tables, the import fixpoint,
header paths, and an on-demand resolver for paths in bodies. Everything runs as Metal kernels in four command buffers
committed back to back (plus continuations only if the import chains need more than 8 rounds), each bounded in time
(see "Fuel"); counts live on the GPU (`counts` slots + indirect dispatch). Source: `src/` (host), `shaders/` (MSL).
Reference tests: `tests/`.

```
resolve_headers(ctx, &ResolveInput) -> Resolved                  defs, containers, name tables, imports, header paths
Resolved::query(ctx, arena, &[Query])                            paths given as segment words, in a module scope
Resolved::resolve_bodies(ctx, arena, hygiene, &[leaves]) -> BodyRes  every path inside parsed bodies (one thread per body)
Resolved::merge_body_paths(ctx, arena, &BodyRes)                 their type paths into the header path table
Resolved::resolve_body_heads(ctx, arena, hygiene, flags, &[leaves])  the header pass: what collect reads, merged
resolve_headers_begin(ctx, &ResolveInput) -> (Resolved, ResolveBegun)  the first command buffer committed, not waited
  for; ResolveBegun::finish(ctx, input, r) -> (Resolved, chain valid)    the rest of resolve_headers
resolve_headers_begin_reserved(.., Option<reserve::Reserve>)     its limit-sized tables made (and made resident) ahead
Resolved::body_heads_begin(.., cap) -> HeadsBegun                the header pass in one command buffer, behind it
Resolved::body_count_begin / body_paths_begin -> BodiesBegun     resolve_bodies (no merge) in two committed passes
concorde_resolve::cpu::resolve_cpu(&ResolveInput)                single-threaded Rust version of the header stages
concorde_resolve::twin::resolve_bodies(&Resolved, ..)            the body resolver's CPU twin, in kernel shape (rule 0)
concorde_resolve::twin::resolve_heads(&Resolved, ..)             the header pass's twin
```

## Inputs (`input.rs`)

| input | meaning | who produces it |
| --- | --- | --- |
| `ArenaView` | `head, parent, size, tok_lo, tok_hi, payload` of the AST arena + node count (`Len::Host` or a GPU count) | concorde-syntax / concorde-expand |
| `CrateInfo[k]` | crate name symbol, root `FILE` node, arena range `[node_lo, node_hi)`, edition, `no_core`, `no_std`, **extern prelude** `(name symbol, crate)` (must include `core`/`std` as rustc's does), `macro_use` crates | concorde-load (hard-coded std graph + user crate) |
| `ModFile[]` | `(decl MOD node without body, FILE node of its file)`, sorted by `file_node` | concorde-load |
| `dead` | per arena node, nonzero = stripped by cfg (subtree is dead) | concorde-load |
| `Hygiene` | `tok_ctx[token]` and `ctx_crate[ctx]` (crate of `$crate`), optional; with `n_ctx > 0`, `ctx_crate[n_ctx + ctx]` is the arena node of the definition of the innermost `macro` (2.0) the context went through | concorde-expand (the front) |
| `WellKnown` | symbol ids of `macro_export`, `macro_use`, `prelude_import`, `non_exhaustive`, `no_implicit_prelude`, `rustc_builtin_macro`, `$crate`, the 19 primitive type names, `std`, `core`, `prelude`, `rust_2015..2024` | concorde-lex pre-seeding (see below) |

Assumptions about the arena: children of a node are contiguous inside `[i, i + size[i])` and `parent` links are right; the
order of nodes is otherwise free (fragments added by expansion may sit anywhere). DefIds are numbered by arena order, so
they are deterministic for a given arena. Arena nodes move when bodies are parsed into the arena (relocation), so
resolve on the arena that already contains the bodies you want body paths for (see `bodies.rs`); a later relocation
needs `tok_lo`-keyed remapping of `def_node` (not implemented, tokens are the stable identity: every def has a unique
`tok_lo`).

## Output (`tables.rs`: `Resolved`; decoded views in `output.rs`)

All ids are `u32`. `NONE = u32::MAX`. **Res** = `class << 28 | payload`; 0 means unresolved, `ABSENT` (= `NONE`) in an entry
means "resolved, nothing in this namespace". Classes: `DEF` (DefId; in the value namespace the DefId of a tuple/unit struct
or variant is its constructor), `PRIM` (index into `PRIM_NAMES`), `SELF_TY_PARAM` (trait), `SELF_TY_ALIAS` (impl or ADT),
`SELF_CTOR` (impl), `LOCAL` (arena node of the binding pattern), `ERR`.

* **Counts** (`counts[slot::*]`): `ITEMS, PATHS, DEFS, CONTS, IMPORTS, IMP_REAL, GLOBS, ENTRIES`. `status[st::*]`: `OVERFLOW`
  (work lists; the call repeats itself with doubled capacities), `UNRESOLVED` (imports that resolved to nothing, plus
  `extern crate` of a missing crate), `AMBIGUOUS`, `DUPLICATES`, `PRIVATE`, per-round change and pending counters.
* **Defs** (`d0[d] = (node, kind | attrs << 8, name symbol, parent def)`, `d1[d] = (module container, container index or
  NONE, crate, 0)`, `dvis[d]`): kinds `dk::*` (mod, struct, union, enum, variant, trait, trait alias, ty alias, foreign ty,
  assoc ty/fn/const, ty/const param, fn, const, static, impl, macro, extern crate, field, foreign mod; the crate root is a
  `MOD`). Attribute bits `da::*` (`MACRO_EXPORT`, `NON_EXHAUSTIVE`, `HAS_CTOR`, `IN_TABLE`, ...). Generic type and const
  parameters, fields and variants are defs; lifetimes are not. Items inside bodies get DefIds too (no table entries).
* **Containers** = modules, enums and traits (the things a path can walk into), numbered by DefId order:
  `cinfo[c] = (def, parent module, kind, crate)`, `croot[crate]`.
* **Visibility** = container index of the module the item is visible in (`PUBLIC = NONE`). `pub(crate)` is the crate root,
  private is the item's module, `pub(super)`/`pub(in path)` the ancestor. Accessible from module `m` iff the visibility is an
  ancestor-or-self of `m`. Import bindings carry the visibility clipped by the imported item's (rustc's `import`).
* **Name table**: entries `(container, namespace, name) -> (res, vis)`, key = `container << (sb + 2) | ns << sb | name` (`sb` =
  `Params::sym_bits`), sorted by key with the concorde-gpu radix sort (stable: the first definition wins), `seg[c] = (lo, hi)` per
  container. Namespaces `NS_TYPE, NS_VALUE, NS_MACRO`. Items that define names at module level, enum variants (type, plus value
  for tuple/unit), trait items, `extern crate` (type), single imports (three entries, one per namespace, resolved by the
  fixpoint), `macro_rules` (a private-in-crate name in their module, and for `#[macro_export]` a public one in the crate
  root), and the injected `extern crate core;`/`std;`. `as _` imports get gensym names (`>= n_symbols`).
* **Imports**: `imp0 = (flags, importer container, vis, binding name)`, `imp1 = (offset into segw, segments, first entry
  position, crate)`, `imp2 = (use-tree leaf node, USE node)`, segment words `segw` (symbols, or `seg::*` codes for `crate`,
  `self`, `super`, `Self`, leading `::`, `$crate` of crate k). The first `n_crates` imports are synthetic prelude globs
  (`::std::prelude::rust_20xx::*`, `core` for `no_std`), inactive when the crate has a `#[prelude_import]`. Globs:
  `glob0[g] = (importer, vis, import index)` sorted by importer, `gseg[c]`, `gtarget[g]` (container + 1, 0 pending, `NONE`
  failed). `cprelude[crate]` is the crate's prelude container + 1. `use a::{self}` imports the type namespace only.
* **Header paths**: `pnode[p]` (every `TY_PATH` or `TRAIT_BOUND` node, in arena order), `pres[p]` (Res), `pflags[p]` = `pf::*` flags
  | number of unresolved trailing segments (bits 0..8: type-relative remainder such as `T::Item`, `Self::Output`,
  `Vec::new`). `<T as Trait>::Name` resolves to the trait item when `Name` is an item of the trait (rustc does the same),
  else to the trait with 1 segment left, `pf::QSELF` set. A path to a module that is spelled like a primitive is the primitive.
  A path inside a body (or an array length, discriminant, const argument), or in the header of an item declared
  inside one (`impl SpecAdvanceBy for I` in a fn body names a trait of the same block), is left unresolved with
  `pf::IN_BODY`; `merge_body_paths` replaces those placeholders with the body resolver's records, which see the items
  and `use`s of the blocks around (collect needs them; on the std graph 26,836 such paths, 113 of which the module
  scope alone left unresolved).
* **Body paths** (`bodies.rs`, `BodyRes`): per body leaf (`FN_BODY`, `CONST_INIT`), records `(node, res, flags | rest)`
  for every path-bearing node of the body and of the owner fn's parameter patterns (expression, pattern and type paths,
  trait bounds, identifier patterns, shorthand field patterns and initialisers, and the leaves of `use` trees in
  blocks: what the leaf imports, resolved in the owner's scope, a glob's container, else the type namespace, else the
  value namespace; body preparation takes the traits they bring into scope), in walk order (parameters first);
  `off[t]..off[t + 1]` per body. A binding is `LOCAL(its own node)`; an or-pattern's repeat is `LOCAL(first binding)`;
  an identifier pattern that names a constant or a constructor with a ctor is its `DEF`; the paths in the headers of
  items declared inside the body are resolved too (without the body's locals). `status[t]` = `bst::*` bits: `FUEL`
  (a loop ran out of fuel), `OUT` (more records than counted), `LOCALS` (more locals than bounded) fail the call;
  `DEPTH` (a glob chain deeper than the lookup's stack of 8; on the std graph 363 bodies, with the same records as a
  stack of 32), `BLOCKS` (more than 16 nested blocks with items) and `OWNER` (no def above the leaf) are counted.
  Kernels: `res_body_count` (records and a bound on the locals per body, one exclusive scan over `2n + 2` words), then,
  in a second command buffer with buffers of exactly the counted sizes, `res_body_paths` (bodies dispatched so that each
  SIMD group holds one body of every 32nd of the size order: 13.8 ms of GPU time for the std graph, against 20 ms in
  arena order and 52 ms largest first), and `res_body_merge` (records of type paths into `pres`/`pflags`, by binary
  search over `pnode`).
* **Header pass** (`resolve_body_heads`, kernels `res_head_count` and `res_head_paths` in `shaders/heads.metal`, then
  `res_body_merge`; twin `twin::resolve_heads`): the records collect needs from the bodies, before every body's paths.
  The walk of `res_body_paths`, but it skips every body subtree the splice flagged item-free (`flags[node] & 1`,
  `NOT_HEADER`: such a subtree declares no item and no `use`, so the scopes at the nodes it visits are the full walk's)
  and writes records only for `TY_PATH` and `TRAIT_BOUND` (which never read locals): the paths in the headers of items
  declared inside bodies. Each record equals the full pass's record of its node, and its merge equals the full pass's
  on every header path collect reads (`concorde-front/tests/head_pass.rs`, which also checks the kernels against the
  twin on the std graph). Std graph: 12,593 records against 387,594, the longest walk 363 nodes against 4,467, 2.5 ms
  of GPU time warm (5-6.5 ms wall in the front). The front runs it before collect when the caller makes every body's
  paths after the front (`concorde_front::Options::defer_body_paths`, without a merge: the type paths of item-free
  subtrees, which collect skips, keep their `IN_BODY` placeholders).
* **Committed without waiting** (`src/chained.rs`, for the front's chain of command buffers, `concorde-front/src/chain.rs`).
  `resolve_headers_begin` commits the first command buffer of `resolve_headers` and returns the tables it fills;
  `ResolveBegun::finish` waits, runs whatever else `resolve_headers` would (more import rounds, the lenient pass, a
  retry with doubled work lists) and says whether the first buffer's tables are final (only then is work committed
  behind it valid; the std graph needs 4 of its 8 rounds). `body_heads_begin` is the header pass in one command buffer
  that needs nothing from the host: count, scan, `res_head_paths` with `Params` in a buffer whose `n_defs` is copied from
  `counts[slot::DEFS]` on the GPU (`ops_copy_u32`), and `res_body_merge` over `cap` threads with the record count read
  from the scanned counts (`counts[n]`). `cap` must bound the records (the front's splice counts the `TY_PATH` and
  `TRAIT_BOUND` nodes under the leaves outside `NOT_HEADER` subtrees: 12,593 on the std graph, exactly the records);
  `finish` fails if the count exceeds it. `body_count_begin` commits `res_body_count` and its scan, which read the
  arena only (Metal runs it beside the resolver: it orders command buffers of a queue only when one may write a buffer
  the other binds, `concorde-gpu/examples/queues.rs`); `body_paths_begin` waits for it and commits `res_body_paths`
  into buffers of the counted sizes, after a read of the `after` buffer (collect's status words in the front), which
  makes Metal start it after the command buffer that writes them. Records, offsets, status words and merges equal the
  synchronous functions' (`tests/heads.rs` on a small crate, `concorde-front/tests/chain.rs` on the std graph).

## Rules implemented (all checked against rustc, see Tests)

Simple, renamed, nested, `self`, glob imports; explicit names shadow globs; glob/glob ambiguity (flagged); `pub use` chains with
visibility clipping; glob visibility filtering (`use super::*` sees the parent's private items); cycles of globs; `crate`,
`self`, `super` chains, `$crate`; extern crates and the extern prelude (including root-level `extern crate` items, 2015
root-relative `use` paths and `::a::b`); `core`/`std` preludes per crate and edition, `#[prelude_import]`; primitive types
(shadowed by items); enum variants and constructors per namespace (constructor visibility = least visible field,
`#[non_exhaustive]` lowers it to the crate); trait items; `macro_rules` re-exported by `use name;`; cfg-dead items; `file`
modules with `#[path]`/`cfg_attr(path)`. Body paths: locals (let, params, closure params, match arms, `for`, `if let`,
`while let`, let chains, `if let` guards) with their scopes and shadowing, or-patterns binding a name once, `self`,
block-level items and `use`s (also for nested fns; every statement of a block is looked at), glob `use`s of blocks
(after the block's explicit names, before the blocks around: `use E::*;` makes `A` in a pattern the variant), the items of `extern`
blocks in blocks (`panic_impl` in `core::panicking::panic_fmt`, core_arch's LLVM intrinsics), def-site hygiene of
`macro` (2.0) as a fallback (a path such a macro wrote that the call site leaves unresolved resolves in the module of
the definition: `const_eval_select(..)` of `const_eval_select!` in a `const_panic!`), hygiene of locals (a use sees a binding only if their names carry the same syntax context, after the marks of
`macro_rules!` declared inside a body come off the use's: such a macro sees the locals around its declaration),
paths in parameter patterns,
constants and unit constructors in patterns, generics of the owner and of nested items, `$crate` through `Hygiene`,
a leading `::`.

**Determinacy.** Imports resolve in place by rounds. A lookup never acts on an undetermined fact: it answers FOUND, ABSENT,
INDET (an unresolved single import of that name that the asker can see) or WEAK (an unresolved glob), so the fixpoint does not
depend on the order of the threads. Globs the asker cannot see and the import being resolved never block. After a round with
no change a sequential lenient pass settles what is left (cycles in invalid programs). Ambiguous inputs (glob vs glob with
different items, glob vs outer scope) are the only cases where timing could matter; the first is flagged.

**Fuel** (GPU safety rules 0 and 2, `docs/GPU-SAFETY.md`). Two bounds on every loop of every kernel.

*Per loop.* Every loop that walks the arena or the tables counts its steps against a budget in `consts::fuel` and on
running out sets `ovf::FUEL`; the header kernels report it in `status[st::FUEL]` (`res_imp_emit`: bit 256 of
`explicit_pre[n_crates]`) and `resolve_headers` fails, the body kernels in their status words. Binary searches run at
most 40 steps. The budgets come from the maxima the twin measured on the std graph with every body in the arena
(`concorde-front/examples/body_twin.rs`): parent chains 24 in the body walk and 56 for the deepest node (`UP` = 65,536:
a chain is as long as the program nests, and a left-associative `a + b + ...` of N terms nests N deep; 1,024 was hit by
such input, `concorde-front/tests/deep_nesting.rs`), 128 children in one loop of the body walk and 3,668 children of one
node (`KIDS` = 65,536), the largest body 4,467 nodes (`WALK` = 2^20), def chains 10 (`DEFS` = 256), module chains 7
(`CONTS` = 256), 136 steps for the longest lookup there can be, a name that is nowhere looked up from every container
(`LOOK` = 16,384), import path segments (`SEGS` = 4,096, `walk_prefix`) and one scan of a body's locals (`LOCALS` =
65,536: the first segment's lookup, the or-pattern check, `add_local`'s compaction, the pop of expired locals).

*In time, per thread and per command buffer* (`consts::cap`, `consts::pool`, `src/bound.rs`). Each thread of a looping
kernel has a cap (`RES_CAP_*`) on the steps of all its loops together: every step of every loop it runs, in the kernel
or a helper, binary searches included, takes one (`rtake` in `common.metal`, over `GpuFuel` of
`concorde_gpu::safety::FUEL_MSL`); loops with a small constant bound (a path's 16 segment words, the lookup's glob stack
of 8, the 19 primitive names, the 16 block scopes) are part of the step that runs them. Threads prepay their steps 16 at
a time from their command buffer's pool, with no free steps, so all threads of a buffer take at most the pool, however
many there are. A thread that runs out sets `ovf::FUEL` as a budget does and empties the pool; every looping kernel
checks `fuel_alive` first and returns at once (the select kernels, which reach a barrier, select nothing). Before
committing a command buffer the host computes its worst case, `safety::buffer_ms` over the caps of its looping
dispatches in a row (233 ns a step) and its pools (3,850 steps a microsecond), and refuses one over `safety::TARGET_MS`
(50 ms); after completion an emptied pool fails the stage with an error naming the buffer and the pool, never a retry.
`CONCORDE_RESOLVE_FUEL_STATS=1` prints what every buffer took; `Limits::pool_max` caps every pool (`tests/fuel_bound.rs`).

| command buffer | holds | pool | worst case |
| --- | --- | --- | --- |
| defs | `res_init`, select, classify, defs, containers, visibility (8 looping dispatches) | `status[POOL0]`, 2^26 | 37.3 ms |
| entries | entries, import records, `res_synth_entries`, sort, globs (4) | `status[POOL0 + 1]`, 2^23, and `res_imp_emit`'s at `explicit_pre[n_crates + 1]`, 2^23 | 7.7 ms |
| rounds | 8 rounds of the import fixpoint | `status[POOL0 + 2]`, 2^25 | 39.3 ms |
| paths | `res_paths` | `status[POOL0 + 3]`, 3 x 2^25 | 33.8 ms |
| lenient | `res_import_final`, one thread | `status[POOL0 + 2]`, 2^18 | 30.6 ms |
| body / header pass count | `res_body_count` or `res_head_count`, the scan | `cstat[1]`, 2^24 | 19.6 ms |
| body / header pass paths | `res_body_paths` or `res_head_paths`, `res_body_merge` | a copy of `status`, `[POOL0]`, 2^26 | 48.0 / 32.8 ms |
| queries | `res_query`, at most 2^16 queries | a copy of `status`, `[POOL0]`, 2^25 | 12.5 ms |
| merge | `res_body_merge` | a word of its own, 2^24 | 4.4 ms |

The four header buffers are committed back to back, each with its own pool word, and each arms the next one's
(`res_arm`) only if its own is still alive, so a runaway stops the rest of the group. Continuations are a rounds buffer
and a paths buffer (the rounds clamped to the 16 that have status words, also under `CONCORDE_RESOLVE_ROUNDS`). The
lenient pass is resumable: its pass, next import and change flag live in `status[st::FIN_*]`, its thread stops when fewer
than `cap::ROUND` steps are left (so one import never takes more than in a round) and the host commits buffers until
`FIN_DONE`, then the paths. The kernels with no buffer slot left for a pool read its word in `Params::pool`. The body
resolver cuts its bodies into parts of at most `bodies::PART_NODES` (1.5M) body nodes, a pair of buffers each.

Measured with no GPU work (`twin::steps` over the CPU version's tables, `CpuResult::to_resolved`;
`cargo run --release -p concorde-front --example resolve_fuel -- [file.rs]`, 0.8 s, 0.95 GB): the most steps one thread
takes on the std graph with every body, and on the 6,000-term chain of `deep_nesting.rs` where larger, against its cap:
classify 23 / 6,006 (cap 2^15), def parents 49 / 6,023 (2^15), header paths 394 / 6,008 (2^15), import round 1,042
(2^14, an import's resolution on the final tables), body count 4,466 / 12,030 (2^16), body paths 31,896 / 33,673 (2^17,
3.9x: as much as `TARGET_MS` allows with its pool), header pass count 363 / 12,020 (2^16), header pass paths 8,823 /
12,253 (2^16), the others 12 to 127 (caps 15x to 340x). Select has no steps in the front (no dead nodes); its cap
(2^13) and the queries' (2^14) are provisional. What the threads take of their pools on the std graph: defs 11.0M
(6.1x), entries 0.14M, `res_imp_emit` 0.57M, rounds at most 6.3M (every import in every round, 5.3x), paths 19.4M
(5.2x), body count 2.2M, body paths and merge 15.5M for 1.46M body nodes (4.3x), header pass 0.9M and 4.1M. The body
walk pops locals whose scope ended before it scans them (no record changes: the twin's records and status words of
every body and header pass hash the same); without that the longest std body took 72,780 steps, 48,284 of them in
locals scans. (Counting only the loops with budgets, as the twin's meter did before binary searches and locals scans
were metered: 23,489 steps for the longest body, p99 1,916, 10.6M in all; the twin runs all 54k bodies in 7 ms on 8
threads. The records of `use` leaves, 320 on the std graph, leave the longest loop of each class unchanged but
`LOOK`, 136.)

**Not done yet.** Macro name resolution with textual `macro_rules` scope and `#[macro_use]` (the tables have what is needed:
`query` resolves path-based macro names; textual scope is concorde-expand's), macro 2.0 item hygiene (names are keyed by symbol
only; `$crate` works through `Hygiene`; def-site resolution in bodies only as a fallback), the declaration-order rule of locals in body-local macros (such a macro sees any local of its declaration's context
that is in scope at the use, not only those declared before it), lifetimes and labels, relocation of tables after
bodies are parsed.

## Requests to the other crates

* **concorde-lex**: pre-seed `std`, `core`, `prelude`, `rust_2015/2018/2021/2024`, the 19 primitive names, `macro_export`,
  `macro_use`, `prelude_import`, `non_exhaustive`, `no_implicit_prelude`, `rustc_builtin_macro`, `$crate` (the harness finds
  them by text; without them a crate that never writes `std` has no symbol for its injected prelude).
* **concorde-load**: the inputs above; `CrateInfo.extern_prelude` complete; `dead` per node (not only per item) or per item (the
  resolver treats the whole subtree as dead).
* **concorde-expand**: `Hygiene` for tokens with `$crate`; expansion output is parsed into the same arena (any position, parent
  links right); a `MACRO_CALL` node that was expanded may stay in the arena (it is ignored); `macro_rules` definitions and
  `macro_export` as nodes with their `ATTR` children; builtin macros as `MACRO2` with `#[rustc_builtin_macro]`.
  To resolve macro paths call `Resolved::query` (namespace `NS_MACRO`).

## Tests and numbers

`cargo test --release -p concorde-resolve`: `rules` (one test per rule, small crates), `std_spot` (std re-exports and preludes),
`cpu_vs_gpu` (exact agreement of defs, entries, imports and all header paths of the std graph), `bodies`, (in concorde-front)
`body_twin` (the body kernels' records, status words and merge equal the twin's over every body of the std graph),
`oracle` (core, and alloc/std with `CONCORDE_ORACLE_DUMPS`, against `concorde-oracle --resolve`), `compile_time` (each library < 1 s
cold), `fuel_bound` (pools of one step and parent loops fail with the pool error in under 100 ms). Examples: `bench` (warm/cold GPU, CPU), `probe`, `ask`, `oracle_diff`. `harness/` is the stand-in for concorde-load (cfg
evaluator, module discovery, parsing) and goes away when concorde-load lands.
