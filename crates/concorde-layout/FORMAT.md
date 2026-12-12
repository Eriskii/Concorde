# concorde-layout

Type layouts for Concorde (`docs/LOWER.md`, "Layout"): size, alignment, ABI class, field offsets in memory order, enum
tags and niches, computed on the CPU with **rustc 1.99.1's algorithm** for aarch64-apple-darwin. Ported from
`rustc_abi/src/layout.rs` (`univariant`, `univariant_biased`, `layout_of_struct_or_enum`, niche filling, tag selection,
`Niche::reserve`, `WrappingRange::smallest_range_containing`, unions, SIMD) and `rustc_ty_utils/src/layout.rs`
(`layout_of_uncached`: scalars, thin and fat pointers by struct tail, arrays, tuples, closures, pattern types, ADTs).
The randomization seed (`-Zrandomize-layout`) is not modelled. Target: pointers 64 bits, `i128` aligned to 16,
aggregates 1, `c_enum_min_size` `I32`.

```
LayoutCx<C: TyCx>::layout_of(ty) -> Result<Rc<Layout>, LayoutError>     cache keyed by the type (C::Ty)
TyCx::kind(ty) -> Kind<Ty>      structural view; ADT field types already substituted and normalized
HeaderCx::new(&Dump, &solve_cpu::World)        provider over concorde-ty: T1 field types, CPU solver
fed::FedCx::new(&records)                      provider over the oracle's `layout` records
print::layout_fields(&Layout)                  the oracle's text, field by field (oracle FORMAT.md, "layout")
```

## Design

* `abi`, `data`, `repr`: scalars, `WrappingRange`, `Niche`, `Layout` (variants, fields shape, backend repr, largest niche,
  uninhabited, align, size). Sizes and alignments are bytes (`u64`).
* `calc` (struct-like fields), `calc_enum` (tagged and niche-filling candidates, tag type, scalar pair for tagged enums,
  "smaller, then larger niche, then tagged"), `calc_union` (unions, `repr(simd)`): the algorithm, independent of types.
* `ty`: `layout_of` over `TyCx`. The unsized tail of a pointee (`str`, slices, `dyn`, `extern type`, through struct and
  tuple tails) decides thin or fat; `Box` keeps declared field order (`repr.linear`).
* `HeaderCx` (header mode, the compiler's path): an ADT table from the header arena (kind, `repr` including
  `#[cfg_attr(PRED, repr(..))]` evaluated for aarch64-apple-darwin, variants, discriminants: literals and integer
  arithmetic), T1's generic field types substituted with the instance's arguments (`Tcx::subst`) and normalized by the CPU
  solver when they contain projections. `maybe_unsized` of a struct is derived from the generic last field and the
  `Sized` predicate rows. Closures are `CLOSURE` types whose last argument is the tupled capture types (concorde-check
  builds them; the oracle comparison takes them from rustc's `closure` records).
* `known.rs`: the header lowering cannot express `pattern_type!` (`NonNull`'s pointer, `NonZero`'s value) and the
  macro-made niche types of `core::num::niche_types` (`Cap`, `Nanoseconds`): those four fields are pattern types by path.
  They disappear once concorde-expand's output is in the arena.
* The cache is `FxMap<TyId, Result<Layout>>`: errors are cached too; ADT instances (substituted fields) are cached by type.

## Tests (`tests/`)

* `toy`: hand-built types with known answers (no oracle, no GPU).
* `fed`: the algorithm on rustc's own field types: every record of every dump in `target/oracle/layout/`
  (`crates/concorde-oracle/layout.sh`), no GPU. 124,825 records: size, align, ABI, offsets, tag, niche all exact;
  56 SVE scalable-vector types are out of scope.
* `header`: the proven GPU front half (std graph plus the 40 `examples/*.rs` as crates, one `lower_headers`, run with
  `--test-threads=1`), oracle type texts parsed into the CPU interner, layouts computed from T1 and compared. Types the
  front end cannot supply are reported by reason, never counted as agreement.

## Gaps (all in the inputs, none in the algorithm)

* ADTs the header arena lacks: items inside function bodies (`DropGuard`, `Guard`, ...), macro-made items (the
  `core::str::iter::Split` family, `std::sys` platform types behind `cfg_select!`), so layouts that contain them are blocked.
* Array lengths that need const evaluation (`[T; size_of::<U>()]`, const items), discriminant expressions that are not
  integer arithmetic on literals.
* Projections the CPU solver cannot normalize yet (macro-made impls, `Atomic<T>`'s storage type, iterator adapters over
  closures whose `FnOnce::Output` bound is not lowered).
* `#[rustc_scalable_vector]` (SVE) types, `impl Trait` field types.

## Coroutines

`Kind::Coroutine(captures, body)`: the captures in order, a `u32` state, then a 16-aligned body area of `body` bytes,
laid out linearly (no field reordering). The body area holds the coroutine body's objects and its saved frame
(`concorde-lower` `coro.rs`), so its size comes from lowering: `HeaderCx::coro_body` maps a coroutine type to it, and a
coroutine type not in the map has no layout (`Kind::Bad`). Sizes therefore differ from rustc's (which saves only the
locals live across a suspension, overlapped per suspend point).
