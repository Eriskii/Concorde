# concorde-layout

Type layouts for Concorde (`docs/LOWER.md`, "Layout"): size, alignment, ABI class, field offsets in memory order, enum
tags and niches, computed on the CPU with **rustc 1.99.1's algorithm** for aarch64-apple-darwin. Ported from
`rustc_abi/src/layout.rs` (`univariant`, `univariant_biased`, `layout_of_struct_or_enum`, niche filling, tag selection,
`Niche::reserve`, `WrappingRange::smallest_range_containing`, unions, SIMD) and `rustc_ty_utils/src/layout.rs`
(`layout_of_uncached`: scalars, thin and fat pointers by struct tail, arrays, tuples, closures, pattern types, ADTs).
The randomization seed (`-Zrandomize-layout`) is not modelled. Target: pointers 64 bits, `i128` aligned to 16,
aggregates 1, `c_enum_min_size` `I32`.

```
LayoutCx<C: TyCx>::layout_of(ty) -> Result<L, LayoutError>     cache keyed by the type (C::Ty); L = Arc<Layout>
LayoutCx::table: Option<Arc<LayoutTable>>      layouts shared with other contexts, by TyCx::shared_index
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
* `known.rs`: `NonNull`'s field (`pattern_type!(*const T is !null)`) is set to its pattern type by path; the header
  lowering reads the other pattern-typed fields (`core::num::niche_types`) itself.
* The cache is `FxMap<TyId, Result<Layout>>`: errors are cached too; ADT instances (substituted fields) are cached by type.
* `LayoutTable`: layouts by type index shared by contexts whose providers give an index the same type
  (`TyCx::shared_index`; `HeaderCx::shared_below`): lowering's shards share one for their interners' common prefix. A
  context looks a type up there before computing it and puts what it computes there; only layouts without error.

## Tests (`tests/`)

* `toy`: hand-built types with known answers (no oracle, no GPU).
* `fed`: the algorithm on rustc's own field types: every record of every dump in `target/oracle/layout/`
  (`crates/concorde-oracle/layout.sh`; without dumps the test passes as skipped), no GPU. 124,825 records: size,
  align, ABI, offsets, tag, niche all exact. The 56 SVE scalable-vector records (`prims=scalable`, sizeless in rustc,
  the largest vector length here) are left out of the comparison and counted apart.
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

`Kind::Coroutine(captures, shape)`, `calc_coro.rs`: a port of `rustc_abi::layout::coroutine` (rustc 1.99.1). The
`CoroShape` is what lowering measures (`concorde-lower` `coro_live.rs`, rustc's `StateTransform`): the saved locals
(size, alignment, niche), the locals live at each suspension point (variant `3 + k`) and their storage conflicts.
`coroutine_layout` decides eligibility (a local in more than one variant, or the one with more conflicts of a
conflicting pair, is promoted; with fewer than two variants in use, all are), lays the prefix out with `univariant`
(the captures, the tag of `fit_unsigned(3 + suspension points - 1)`, the promoted locals; reordered) and each variant
`Prefixed` after it, and returns the offset of each saved local and of the tag. The layout's fields are the captures and
the tag; it has no niche (#63818). A coroutine type not in `HeaderCx::coro_body` has no layout (`Kind::Bad`).
