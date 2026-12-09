# concorde-resolve: formats

Name resolution for the middle (`docs/MIDDLE.md`, "concorde-resolve"): DefIds, module name tables, the import fixpoint,
header paths, and an on-demand resolver for paths in bodies. Everything runs as Metal kernels in one command buffer
(plus a continuation only if the import chains need more than 8 rounds); counts live on the GPU (`counts` slots +
indirect dispatch). Source: `src/` (host), `shaders/` (MSL). Reference tests: `tests/`.

```
resolve_headers(ctx, &ResolveInput) -> Resolved          defs, containers, name tables, imports, header paths
Resolved::query(ctx, arena, &[Query])                    paths given as segment words, in a module scope
Resolved::resolve_bodies(ctx, arena, &[body leaf nodes]) paths inside parsed bodies
concorde_resolve::cpu::resolve_cpu(&ResolveInput)            single-threaded Rust version of all of the above (measurement + test oracle)
```

## Inputs (`input.rs`)

| input | meaning | who produces it |
| --- | --- | --- |
| `ArenaView` | `head, parent, size, tok_lo, tok_hi, payload` of the AST arena + node count (`Len::Host` or a GPU count) | concorde-syntax / concorde-expand |
| `CrateInfo[k]` | crate name symbol, root `FILE` node, arena range `[node_lo, node_hi)`, edition, `no_core`, `no_std`, **extern prelude** `(name symbol, crate)` (must include `core`/`std` as rustc's does), `macro_use` crates | concorde-load (hard-coded std graph + user crate) |
| `ModFile[]` | `(decl MOD node without body, FILE node of its file)`, sorted by `file_node` | concorde-load |
| `dead` | per arena node, nonzero = stripped by cfg (subtree is dead) | concorde-load |
| `Hygiene` | `tok_ctx[token]` and `ctx_crate[ctx]` (crate of `$crate`), optional | concorde-expand |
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
* **Header paths**: `pnode[p]` (a `TY_PATH` or `TRAIT_BOUND` node outside bodies), `pres[p]` (Res), `pflags[p]` = `pf::*` flags
  | number of unresolved trailing segments (bits 0..8: type-relative remainder such as `T::Item`, `Self::Output`,
  `Vec::new`). `<T as Trait>::Name` resolves to the trait item when `Name` is an item of the trait (rustc does the same),
  else to the trait with 1 segment left, `pf::QSELF` set. A path to a module that is spelled like a primitive is the primitive.

## Rules implemented (all checked against rustc, see Tests)

Simple, renamed, nested, `self`, glob imports; explicit names shadow globs; glob/glob ambiguity (flagged); `pub use` chains with
visibility clipping; glob visibility filtering (`use super::*` sees the parent's private items); cycles of globs; `crate`,
`self`, `super` chains, `$crate`; extern crates and the extern prelude (including root-level `extern crate` items, 2015
root-relative `use` paths and `::a::b`); `core`/`std` preludes per crate and edition, `#[prelude_import]`; primitive types
(shadowed by items); enum variants and constructors per namespace (constructor visibility = least visible field,
`#[non_exhaustive]` lowers it to the crate); trait items; `macro_rules` re-exported by `use name;`; cfg-dead items; `file`
modules with `#[path]`/`cfg_attr(path)`. Body paths: locals (let, params, closure params, match arms, `for`, `if let`,
`while let`, let chains) with their scopes and shadowing, `self`, block-level items and `use`s (also for nested fns),
constants and unit constructors in patterns, generics of the owner and of nested items.

**Determinacy.** Imports resolve in place by rounds. A lookup never acts on an undetermined fact: it answers FOUND, ABSENT,
INDET (an unresolved single import of that name that the asker can see) or WEAK (an unresolved glob), so the fixpoint does not
depend on the order of the threads. Globs the asker cannot see and the import being resolved never block. After a round with
no change a sequential lenient pass settles what is left (cycles in invalid programs). Ambiguous inputs (glob vs glob with
different items, glob vs outer scope) are the only cases where timing could matter; the first is flagged.

**Not done yet.** Macro name resolution with textual `macro_rules` scope and `#[macro_use]` (the tables have what is needed:
`query` resolves path-based macro names; textual scope is concorde-expand's), macro 2.0 item hygiene (names are keyed by symbol
only; `$crate` works through `Hygiene`), glob imports inside blocks, hygiene of locals, lifetimes and labels, relocation of
tables after bodies are parsed.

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
`cpu_vs_gpu` (exact agreement of defs, entries, imports and all header paths of the std graph), `bodies`,
`oracle` (core, and alloc/std with `CONCORDE_ORACLE_DUMPS`, against `concorde-oracle --resolve`), `compile_time` (each library < 1 s
cold). Examples: `bench` (warm/cold GPU, CPU), `probe`, `ask`, `oracle_diff`. `harness/` is the stand-in for concorde-load (cfg
evaluator, module discovery, parsing) and goes away when concorde-load lands.
