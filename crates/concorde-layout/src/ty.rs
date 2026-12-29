//! `layout_of`: the layout of a concrete type, with a cache keyed by the type. Ported from `layout_of_uncached`
//! (rustc_ty_utils/src/layout.rs, rustc 1.99.1); generic over the type provider (`TyCx`).

use crate::abi::*;
use crate::calc::{StructKind, univariant};
use crate::calc_enum::{Input, layout_of_struct_or_enum_with_policy};
use crate::calc_union::{layout_of_union, scalable_type, simd_type};
use crate::data::*;
use crate::optimize::{LayoutPolicy, univariant_hot_cold};
use crate::repr::*;
use crate::tycx::*;
use concorde_ty::solve_cpu::tcx::FxMap;

const MAX_DEPTH: u32 = 400;

pub struct LayoutCx<C: TyCx> {
    pub tcx: C,
    cache: FxMap<C::Ty, Result<L, LayoutError>>,
    /// Active by-value types currently being laid out on the call stack (detects direct & mutual
    /// infinite-size cycles like `struct Loop(Loop)` at depth 1 instead of recursing `MAX_DEPTH`
    /// frames deep and overflowing `-O0` 2 MiB test-thread stacks!).
    visiting: Vec<C::Ty>,
    depth: u32,
    /// Layouts shared with other contexts (`LayoutTable`): looked up before one is computed, and a computed one put
    /// there, for the types `TyCx::shared_index` gives a place in it.
    pub table: Option<std::sync::Arc<LayoutTable>>,
    /// Layout optimization policy (`RustcExact` by default for oracle compatibility; `Optimized` for Pillar 2).
    policy: LayoutPolicy,
}

/// Layouts by type index, shared by the contexts whose type providers give the same index the same type (lowering's
/// shards, for the types of their common interner prefix). A type's layout is a function of the type, so whichever
/// context computes it first, every context reads the same one; only layouts computed without error are put here.
pub struct LayoutTable {
    slots: Box<[std::sync::OnceLock<L>]>,
}

impl LayoutTable {
    /// A table for type indices below `n`.
    pub fn new(n: usize) -> LayoutTable {
        LayoutTable { slots: (0..n).map(|_| std::sync::OnceLock::new()).collect() }
    }

    pub fn get(&self, i: usize) -> Option<&L> {
        self.slots.get(i)?.get()
    }

    fn put(&self, i: usize, l: &L) {
        if let Some(s) = self.slots.get(i) {
            let _ = s.set(l.clone());
        }
    }
}

/// The unsized tail of a type: what a pointer to it carries as metadata.
enum Tail {
    Sized,
    Slice,
    Dyn,
    Foreign,
}

impl<C: TyCx> LayoutCx<C> {
    pub fn new(tcx: C) -> Self {
        LayoutCx {
            tcx,
            cache: FxMap::default(),
            visiting: Vec::new(),
            depth: 0,
            table: None,
            policy: LayoutPolicy::RustcExact,
        }
    }

    pub fn with_policy(tcx: C, policy: LayoutPolicy) -> Self {
        LayoutCx { tcx, cache: FxMap::default(), visiting: Vec::new(), depth: 0, table: None, policy }
    }

    pub fn policy(&self) -> LayoutPolicy {
        self.policy
    }

    /// Changes the layout policy and clears the local layout cache so future queries reflect it.
    pub fn set_policy(&mut self, policy: LayoutPolicy) {
        if self.policy != policy {
            self.policy = policy;
            self.cache.clear();
        }
    }

    pub fn cache_len(&self) -> usize {
        self.cache.len()
    }

    /// Forgets every computed layout.
    pub fn clear_cache(&mut self) {
        self.cache.clear();
    }

    /// Takes ownership of the local layout cache (e.g. to drop it on a background thread).
    pub fn take_cache(&mut self) -> FxMap<C::Ty, Result<L, LayoutError>> {
        std::mem::take(&mut self.cache)
    }

    /// Forgets the cached layout of a single type `t`.
    pub fn remove_cached(&mut self, t: C::Ty) {
        self.cache.remove(&t);
    }

    /// Seeds the local layout cache for `t` from a cross-shard shared cache hit.
    pub fn insert_cached(&mut self, t: C::Ty, l: L) {
        self.cache.insert(t, Ok(l));
    }

    pub fn layout_of(&mut self, t: C::Ty) -> R<L> {
        if let Some(r) = self.cache.get(&t) {
            return r.clone();
        }
        let shared = self.table.as_ref().and_then(|tb| Some((tb, self.tcx.shared_index(t)?)));
        if let Some(l) = shared.and_then(|(tb, i)| tb.get(i)) {
            let l = l.clone();
            self.cache.insert(t, Ok(l.clone()));
            return Ok(l);
        }
        if self.depth >= MAX_DEPTH || self.visiting.contains(&t) {
            return Err(LayoutError::TooDeep);
        }
        self.visiting.push(t);
        self.depth += 1;
        let r = self.uncached(t).map(std::sync::Arc::new);
        self.depth -= 1;
        self.visiting.pop();
        if let (Ok(l), Some(tb), Some(i)) = (&r, &self.table, self.tcx.shared_index(t)) {
            tb.put(i, l);
        }
        // Never poison `self.cache` with transient `Unsupported` errors (e.g. an unmeasured
        // coroutine probed speculatively before its body is measured on another shard).
        if !matches!(r, Err(LayoutError::Unsupported(_))) {
            self.cache.insert(t, r.clone());
        }
        r
    }

    fn tail(&mut self, mut t: C::Ty) -> R<Tail> {
        for _ in 0..MAX_DEPTH {
            match self.tcx.kind(t) {
                Kind::Slice(_) | Kind::Str => return Ok(Tail::Slice),
                Kind::Dyn => return Ok(Tail::Dyn),
                Kind::Foreign => return Ok(Tail::Foreign),
                Kind::Tuple(v) => match v.last() {
                    Some(&l) => t = l,
                    None => return Ok(Tail::Sized),
                },
                Kind::Adt(a) if a.kind == AdtKind::Struct => match a.variants.first().and_then(|v| v.last()) {
                    Some(&l) => t = l,
                    None => return Ok(Tail::Sized),
                },
                Kind::Bad(why) => return Err(LayoutError::Unsupported(why)),
                _ => return Ok(Tail::Sized),
            }
        }
        Err(LayoutError::TooDeep)
    }

    fn uncached(&mut self, t: C::Ty) -> R<Layout> {
        let ptr = || Scalar::unit(Primitive::Pointer);
        Ok(match self.tcx.kind(t) {
            Kind::Bool => Layout::scalar(Scalar::Initialized {
                value: Primitive::Int(Integer::I8, false),
                valid_range: WrappingRange { start: 0, end: 1 },
            }),
            Kind::Char => Layout::scalar(Scalar::Initialized {
                value: Primitive::Int(Integer::I32, false),
                valid_range: WrappingRange { start: 0, end: 0x10FFFF },
            }),
            Kind::Int(i, s) => Layout::scalar(Scalar::unit(Primitive::Int(i, s))),
            Kind::Float(f) => Layout::scalar(Scalar::unit(Primitive::Float(f))),
            Kind::FnPtr => Layout::scalar(nonnull(ptr())),
            Kind::Never => Layout::never_type(),
            Kind::Ref(p) | Kind::RawPtr(p) => {
                let is_ref = matches!(self.tcx.kind(t), Kind::Ref(_));
                let data = if is_ref { nonnull(ptr()) } else { ptr() };
                match self.tail(p)? {
                    Tail::Sized | Tail::Foreign => Layout::scalar(data),
                    Tail::Slice => Layout::scalar_pair(data, Scalar::unit(Primitive::Int(Integer::I64, false))),
                    Tail::Dyn => Layout::scalar_pair(data, nonnull(ptr())),
                }
            }
            Kind::Array(e, len) => {
                let len = len.ok_or_else(|| LayoutError::Unsupported("array length".into()))?;
                let el = self.layout_of(e)?;
                Layout::array_like(&el, Some(len)).ok_or(LayoutError::SizeOverflow)?
            }
            Kind::Slice(e) => {
                let el = self.layout_of(e)?;
                Layout::array_like(&el, None).ok_or(LayoutError::SizeOverflow)?
            }
            Kind::Str => {
                let el = Layout::scalar(Scalar::unit(Primitive::Int(Integer::I8, false)));
                Layout::array_like(&el, None).ok_or(LayoutError::SizeOverflow)?
            }
            Kind::FnDef => Layout::unit(true),
            Kind::Dyn | Kind::Foreign => Layout::unit(false),
            Kind::Closure(tys) => {
                let f = self.layouts(&tys)?;
                match self.policy.opt_config() {
                    Some(cfg) if cfg.hot_cold_reordering => {
                        univariant_hot_cold(&f, &Repr::default(), StructKind::AlwaysSized, None, cfg)?
                    }
                    _ => univariant(&f, &Repr::default(), StructKind::AlwaysSized)?,
                }
            }
            Kind::Coroutine(tys, shape) => {
                let shape = shape
                    .ok_or_else(|| LayoutError::Unsupported("coroutine whose body has not been measured".into()))?;
                // Fields: the captures, then the tag (`calc_coro`).
                let f = self.layouts(&tys)?;
                crate::calc_coro::coroutine_layout(&f, &shape)?.layout
            }
            Kind::Tuple(tys) => {
                let f = self.layouts(&tys)?;
                let kind = if tys.is_empty() { StructKind::AlwaysSized } else { StructKind::MaybeUnsized };
                match self.policy.opt_config() {
                    Some(cfg) if cfg.hot_cold_reordering => {
                        univariant_hot_cold(&f, &Repr::default(), kind, None, cfg)?
                    }
                    _ => univariant(&f, &Repr::default(), kind)?,
                }
            }
            Kind::Pat(base, range) => {
                let mut l = Layout::clone(&*self.layout_of(base)?);
                let scalar = match &mut l.backend_repr {
                    BackendRepr::Scalar(Scalar::Initialized { valid_range, .. })
                    | BackendRepr::ScalarPair { a: Scalar::Initialized { valid_range, .. }, .. } => valid_range,
                    _ => return Err(LayoutError::Unsupported("pattern type on a non-scalar".into())),
                };
                *scalar = range;
                let value = match l.backend_repr {
                    BackendRepr::Scalar(s) | BackendRepr::ScalarPair { a: s, .. } => s.primitive(),
                    _ => unreachable!(),
                };
                l.largest_niche = Some(Niche { offset: 0, value, valid_range: range });
                l.fields = FieldsShape::Arbitrary { offsets: vec![0], in_memory_order: vec![0] };
                l
            }
            Kind::Adt(adt) => self.adt(t, &adt)?,
            Kind::Bad(why) => return Err(LayoutError::Unsupported(why)),
        })
    }

    fn layouts(&mut self, tys: &[C::Ty]) -> R<Vec<L>> {
        tys.iter().map(|&t| self.layout_of(t)).collect()
    }

    fn adt(&mut self, t: C::Ty, adt: &Adt<C::Ty>) -> R<Layout> {
        let mut variants: Vec<Vec<L>> = Vec::with_capacity(adt.variants.len());
        for (vi, v) in adt.variants.iter().enumerate() {
            let mut fs = Vec::with_capacity(v.len());
            for (fi, &ft) in v.iter().enumerate() {
                match self.layout_of(ft) {
                    Ok(l) => fs.push(l),
                    Err(LayoutError::Unsupported(why)) => {
                        let why = if why.contains(" in field ") {
                            why
                        } else {
                            let name = self.tcx.text(t);
                            if adt.kind == AdtKind::Enum {
                                format!("{why} in field {vi}.{fi} of {name}")
                            } else {
                                format!("{why} in field {fi} of {name}")
                            }
                        };
                        return Err(LayoutError::Unsupported(why));
                    }
                    Err(e) => return Err(e),
                }
            }
            variants.push(fs);
        }
        let repr = &adt.repr;
        if repr.scalable && adt.kind == AdtKind::Struct {
            return scalable_type(&variants[0]);
        }
        if repr.simd && adt.kind == AdtKind::Struct {
            let [field] = variants[0].as_slice() else { return Err(LayoutError::InvalidSimd("not one field")) };
            let FieldsShape::Array { count, .. } = field.fields else {
                return Err(LayoutError::InvalidSimd("field is not an array"));
            };
            let elem = match self.tcx.kind(adt.variants[0][0]) {
                Kind::Array(e, _) => self.layout_of(e)?,
                _ => return Err(LayoutError::InvalidSimd("field is not an array")),
            };
            return simd_type(&elem, count, repr.packed());
        }
        if adt.kind == AdtKind::Union {
            if repr.pack.is_some() && repr.align.is_some() {
                return Err(LayoutError::ReprConflict);
            }
            return layout_of_union(repr, &variants[0]);
        }
        let is_enum = adt.kind == AdtKind::Enum;
        let discriminants: Vec<(usize, u128)> =
            if is_enum { adt.discrs.iter().copied().enumerate().collect() } else { vec![] };
        let field_heats = if !is_enum && self.policy.opt_config().is_some_and(|c| c.hot_cold_reordering) {
            self.tcx.field_heats(t)
        } else {
            None
        };
        let extra_niches = if is_enum && self.policy.opt_config().is_some_and(|c| c.multi_niche_enum) {
            self.collect_variant_nested_niches(&adt.variants, &variants, repr)
        } else {
            vec![]
        };
        let mut l = layout_of_struct_or_enum_with_policy(
            &Input {
                repr,
                variants: &variants,
                is_enum,
                is_special_no_niche: adt.special_no_niche,
                discriminants: &discriminants,
                always_sized: !adt.maybe_unsized,
            },
            self.policy,
            field_heats.as_deref(),
            &extra_niches,
        )?;
        // `I-05b`: Certified closed-world portable low-alignment-bit pointer tagging (`16 B -> 8 B`, `Scalar`).
        // Strictly gated on `OptimizeConfig::low_bit_ptr_tagging` AND a valid `ClosedWorldCert` from `TyCx::ptr_tag_cert`!
        if is_enum
            && l.size > POINTER_SIZE
            && l.align <= POINTER_SIZE
            && !repr.inhibit_enum_layout_opt()
            && repr.align.is_none_or(|a| a <= POINTER_SIZE)
            && let Some(cfg) = self.policy.opt_config()
        {
            let seq_discrs = discriminants
                .iter()
                .enumerate()
                .all(|(i, &(vi, d))| vi == i && d == i as u128);
            if cfg.low_bit_ptr_tagging
                && seq_discrs
                && !crate::optimize::PtrTagPolicy::env_explicitly_disabled()
                && let Some(cert) = self.tcx.ptr_tag_cert(t)
                && let Some(shapes) = crate::optimize::extract_ptr_variant_shapes(self, &adt.variants)
                && let Some(plan) = crate::optimize::plan_pointer_tagged_enum(
                    repr,
                    &shapes,
                    l.size,
                    // Use X86_64 target profile here so ONLY portable `LowAlignBits` (all 4 targets!) is emitted.
                    crate::optimize::LayoutTarget::X86_64,
                    cert,
                )
            {
                let eff_policy = match cfg.ptr_tag_policy {
                    crate::optimize::PtrTagPolicy::HighRoi => crate::optimize::PtrTagPolicy::HighRoi,
                    crate::optimize::PtrTagPolicy::All => {
                        if crate::optimize::PtrTagPolicy::env_is_high_roi() {
                            crate::optimize::PtrTagPolicy::HighRoi
                        } else {
                            crate::optimize::PtrTagPolicy::All
                        }
                    }
                };
                let inhabited_variants = variants.iter().filter(|fs| !fs.iter().any(|f| f.uninhabited)).count();
                let roi = crate::optimize::assess_ptr_tag_roi(&plan, l.backend_repr, inhabited_variants);
                crate::optimize::record_ptr_tag_eligible();
                if eff_policy == crate::optimize::PtrTagPolicy::HighRoi && !roi.is_high_roi {
                    crate::optimize::record_ptr_tag_skipped_low_roi();
                } else if let Some(tagged_layout) = crate::optimize::build_low_bit_ptr_layout(&variants, &plan) {
                    let saved = l.size.saturating_sub(tagged_layout.size);
                    crate::optimize::record_enum_ptr_tagged(saved);
                    l = tagged_layout;
                }
            } else if std::env::var_os("CONCORDE_LAYOUT_STATS").is_some()
                && let Some(shapes) = crate::optimize::extract_ptr_variant_shapes(self, &adt.variants)
            {
                let cert = crate::optimize::ClosedWorldCert {
                    is_closed_world: true,
                    no_ref_borrow_of_payload: true,
                    no_ffi_escape: true,
                    no_raw_ptr_identity: false,
                };
                if crate::optimize::plan_pointer_tagged_enum(
                    repr,
                    &shapes,
                    l.size,
                    crate::optimize::LayoutTarget::X86_64,
                    cert,
                )
                .is_some()
                {
                    crate::optimize::record_ptr_tag_eligible();
                }
            }
            // Wave 131: Certified closed-world tail-padding tag reuse (`24 B -> 16 B` `ScalarPair`!) for enums
            // wrapping padded structs/tuples (e.g. `enum E { A((u64, u8)), B(u64) }`). Strictly requires
            // `ClosedWorldCert::no_ref_borrow_of_payload && no_ffi_escape` so `&mut Inner` can never overwrite tag!
            if cfg.multi_niche_enum
                && l.size > POINTER_SIZE
                && repr.int.is_none()
                && !l.uninhabited
                && !matches!(l.variants, Variants::Multiple { tag_encoding: TagEncoding::LowBitPtr { .. }, .. })
                && let Some(cert) = self.tcx.ptr_tag_cert(t)
                && cert.is_closed_world
                && cert.no_ref_borrow_of_payload
                && cert.no_ffi_escape
            {
                let variant_used_ends: Vec<u64> = adt
                    .variants
                    .iter()
                    .zip(variants.iter())
                    .map(|(vtys, vls)| self.variant_used_bytes_end(vtys, vls, repr))
                    .collect();
                if let Some(shrunk) = crate::optimize::build_tail_padding_tagged_enum(
                    &variants,
                    &variant_used_ends,
                    &discriminants,
                    repr,
                    l.size,
                    cert,
                ) {
                    crate::optimize::record_enum_multi_niche_win(l.size - shrunk.size);
                    l = shrunk;
                }
            }
        }
        if adt.maybe_unsized || !l.is_unsized() { Ok(l) } else { Err(LayoutError::UnexpectedUnsized) }
    }

    /// Wave 131: Computes the exact end byte offset of live data inside a variant's `AlwaysSized` layout,
    /// descending into non-`Union`, non-`UnsafeCell` single-variant struct/tuple fields (conservatively falling
    /// back to `field.size` for any `Union`, `Array`, `Enum`, `UnsafeCell`, or opaque layout).
    fn variant_used_bytes_end(&mut self, vtys: &[C::Ty], vls: &[L], repr: &Repr) -> u64 {
        let Ok(st) = crate::calc::univariant(vls, repr, crate::calc::StructKind::AlwaysSized) else {
            return u64::MAX;
        };
        let FieldsShape::Arbitrary { offsets, .. } = &st.fields else {
            return st.size;
        };
        let mut end = 0u64;
        for ((&fty, fl), &off) in vtys.iter().zip(vls.iter()).zip(offsets.iter()) {
            if fl.is_zst() {
                continue;
            }
            end = end.max(off.saturating_add(self.ty_used_bytes_end(fty, fl, 0)));
        }
        end.min(st.size)
    }

    fn ty_used_bytes_end(&mut self, ty: C::Ty, layout: &L, depth: u8) -> u64 {
        if layout.is_zst() {
            return 0;
        }
        if depth >= 4 {
            return layout.size;
        }
        let FieldsShape::Arbitrary { offsets, .. } = &layout.fields else {
            return layout.size;
        };
        match self.tcx.kind(ty) {
            Kind::Tuple(elems) if elems.len() == offsets.len() => {
                let mut end = 0u64;
                for (et, &off) in elems.into_iter().zip(offsets.iter()) {
                    let Ok(el) = self.layout_of(et) else {
                        return layout.size;
                    };
                    if !el.is_zst() {
                        end = end.max(off.saturating_add(self.ty_used_bytes_end(et, &el, depth + 1)));
                    }
                }
                end.min(layout.size)
            }
            Kind::Adt(adt)
                if adt.kind == AdtKind::Struct
                    && !adt.special_no_niche
                    && !adt.maybe_unsized
                    && adt.variants.len() == 1
                    && adt.variants[0].len() == offsets.len() =>
            {
                let mut end = 0u64;
                for (&ft, &off) in adt.variants[0].iter().zip(offsets.iter()) {
                    let Ok(fl) = self.layout_of(ft) else {
                        return layout.size;
                    };
                    if !fl.is_zst() {
                        end = end.max(off.saturating_add(self.ty_used_bytes_end(ft, &fl, depth + 1)));
                    }
                }
                end.min(layout.size)
            }
            _ => layout.size,
        }
    }

    /// Collects all initialized niches inside each variant's payload fields (including secondary niches
    /// nested inside struct/tuple fields, strictly stopping at `UnsafeCell`/`UnsafePinned`/`Union`).
    fn collect_variant_nested_niches(
        &mut self,
        var_tys: &[Vec<C::Ty>],
        var_layouts: &[Vec<L>],
        repr: &Repr,
    ) -> Vec<Vec<Niche>> {
        let mut out = Vec::with_capacity(var_tys.len());
        for (vtys, vls) in var_tys.iter().zip(var_layouts.iter()) {
            let mut niches = Vec::new();
            if let Ok(st) = univariant(vls, repr, StructKind::AlwaysSized)
                && let FieldsShape::Arbitrary { offsets, .. } = &st.fields
            {
                for (&fty, (fl, &off)) in vtys.iter().zip(vls.iter().zip(offsets.iter())) {
                    self.collect_type_niches(fty, fl, off, 0, &mut niches);
                }
            }
            out.push(niches);
        }
        out
    }

    fn collect_type_niches(&mut self, ty: C::Ty, layout: &Layout, base_off: u64, depth: u32, out: &mut Vec<Niche>) {
        // Soundness guard: if a type hides all niches (e.g. `UnsafeCell`, `UnsafePinned`, `Union`), NEVER peek inside!
        if depth > 8 || layout.largest_niche.is_none() {
            return;
        }
        if let Some(mut n) = layout.largest_niche {
            n.offset += base_off;
            if !out.contains(&n) {
                out.push(n);
            }
        }
        match self.tcx.kind(ty) {
            Kind::Adt(a) if a.kind == AdtKind::Struct && !a.special_no_niche => {
                if let FieldsShape::Arbitrary { offsets, .. } = &layout.fields
                    && let Some(fs) = a.variants.first()
                {
                    for (&ft, &foff) in fs.iter().zip(offsets.iter()) {
                        if let Ok(fl) = self.layout_of(ft) {
                            self.collect_type_niches(ft, &fl, base_off + foff, depth + 1, out);
                        }
                    }
                }
            }
            // Single-inhabited-variant enums (e.g. `Result<MyStruct, Infallible>`, `Option<!>` wrappers)
            // expose all initialized interior niches of their sole inhabited variant!
            Kind::Adt(a) if a.kind == AdtKind::Enum && !a.special_no_niche => {
                if let Variants::Single { index } = layout.variants
                    && let FieldsShape::Arbitrary { offsets, .. } = &layout.fields
                    && let Some(fs) = a.variants.get(index)
                {
                    for (&ft, &foff) in fs.iter().zip(offsets.iter()) {
                        if let Ok(fl) = self.layout_of(ft) {
                            self.collect_type_niches(ft, &fl, base_off + foff, depth + 1, out);
                        }
                    }
                }
            }
            Kind::Tuple(fs) => {
                if let FieldsShape::Arbitrary { offsets, .. } = &layout.fields {
                    for (&ft, &foff) in fs.iter().zip(offsets.iter()) {
                        if let Ok(fl) = self.layout_of(ft) {
                            self.collect_type_niches(ft, &fl, base_off + foff, depth + 1, out);
                        }
                    }
                }
            }
            // Fixed-size non-empty arrays `[T; N]` have initialized edge elements at BOTH index `0` and `N - 1`!
            Kind::Array(elem, Some(len)) if len >= 1 => {
                if let FieldsShape::Array { stride, .. } = layout.fields
                    && let Ok(el) = self.layout_of(elem)
                {
                    self.collect_type_niches(elem, &el, base_off, depth + 1, out);
                    if len >= 2 {
                        let tail_off = base_off + (len - 1) * stride;
                        self.collect_type_niches(elem, &el, tail_off, depth + 1, out);
                    }
                }
            }
            _ => {}
        }
    }
}

fn nonnull(s: Scalar) -> Scalar {
    match s {
        Scalar::Initialized { value, valid_range } => {
            Scalar::Initialized { value, valid_range: valid_range.with_start(1) }
        }
        u => u,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::rc::Rc;

    struct DummyCx;

    impl TyCx for DummyCx {
        type Ty = u32;
        fn kind(&mut self, t: u32) -> Kind<u32> {
            match t {
                // 0: unmeasured coroutine
                0 => Kind::Coroutine(vec![], None),
                // 1: &mut UnmeasuredCoro
                1 => Kind::Ref(0),
                // 2: *const UnmeasuredCoro
                2 => Kind::RawPtr(0),
                // 3: Pin<&mut UnmeasuredCoro>
                3 => Kind::Adt(Rc::new(Adt {
                    kind: AdtKind::Struct,
                    repr: Repr::default(),
                    variants: vec![vec![1]],
                    discrs: vec![],
                    maybe_unsized: false,
                    special_no_niche: false,
                })),
                _ => Kind::Bad("unknown".into()),
            }
        }
        fn text(&mut self, t: u32) -> String {
            format!("ty#{t}")
        }
    }

    #[test]
    fn pointer_to_unmeasured_coroutine_is_thin_sized_pointer() {
        let mut cx = LayoutCx::new(DummyCx);
        for t in [1, 2, 3] {
            let l = cx.layout_of(t).expect("pointer/Pin to unmeasured coroutine must lay out");
            assert_eq!(l.size, 8);
            assert_eq!(l.align, 8);
            assert!(matches!(l.backend_repr, BackendRepr::Scalar(_)));
        }
        let err = cx.layout_of(0).expect_err("by-value unmeasured coroutine must still error");
        assert!(matches!(err, LayoutError::Unsupported(ref msg) if msg.contains("has not been measured")));
    }

    #[test]
    fn invalid_reprs_out_of_range_discr_and_infinite_types_return_errors_without_panicking() {
        struct BadCx;
        impl TyCx for BadCx {
            type Ty = u32;
            fn kind(&mut self, t: u32) -> Kind<u32> {
                match t {
                    0 => Kind::Int(Integer::I8, false),
                    // 1: #[repr(packed(0))] struct S(u8);
                    1 => Kind::Adt(Rc::new(Adt {
                        kind: AdtKind::Struct,
                        repr: Repr { pack: Some(0), ..Repr::default() },
                        variants: vec![vec![0]],
                        discrs: vec![],
                        maybe_unsized: false,
                        special_no_niche: false,
                    })),
                    // 2: #[repr(align(3))] struct S(u8);
                    2 => Kind::Adt(Rc::new(Adt {
                        kind: AdtKind::Struct,
                        repr: Repr { align: Some(3), ..Repr::default() },
                        variants: vec![vec![0]],
                        discrs: vec![],
                        maybe_unsized: false,
                        special_no_niche: false,
                    })),
                    // 3: #[repr(packed, align(4))] struct S(u8);
                    3 => Kind::Adt(Rc::new(Adt {
                        kind: AdtKind::Struct,
                        repr: Repr { pack: Some(1), align: Some(4), ..Repr::default() },
                        variants: vec![vec![0]],
                        discrs: vec![],
                        maybe_unsized: false,
                        special_no_niche: false,
                    })),
                    // 4: #[repr(u8)] enum E { A = 0, B = 300 } (out-of-range discriminant)
                    4 => Kind::Adt(Rc::new(Adt {
                        kind: AdtKind::Enum,
                        repr: Repr { int: Some(IntegerType::Fixed(Integer::I8, false)), ..Repr::default() },
                        variants: vec![vec![], vec![]],
                        discrs: vec![0, 300],
                        maybe_unsized: false,
                        special_no_niche: false,
                    })),
                    // 5: struct Loop(Loop); (direct infinite size)
                    5 => Kind::Adt(Rc::new(Adt {
                        kind: AdtKind::Struct,
                        repr: Repr::default(),
                        variants: vec![vec![5]],
                        discrs: vec![],
                        maybe_unsized: false,
                        special_no_niche: false,
                    })),
                    // 6 <-> 7: struct MutualA(MutualB); struct MutualB(MutualA); (mutual infinite size)
                    6 => Kind::Adt(Rc::new(Adt {
                        kind: AdtKind::Struct,
                        repr: Repr::default(),
                        variants: vec![vec![7]],
                        discrs: vec![],
                        maybe_unsized: false,
                        special_no_niche: false,
                    })),
                    7 => Kind::Adt(Rc::new(Adt {
                        kind: AdtKind::Struct,
                        repr: Repr::default(),
                        variants: vec![vec![6]],
                        discrs: vec![],
                        maybe_unsized: false,
                        special_no_niche: false,
                    })),
                    _ => Kind::Bad("unknown".into()),
                }
            }
            fn text(&mut self, t: u32) -> String {
                format!("bad#{t}")
            }
        }
        let mut cx = LayoutCx::new(BadCx);
        assert_eq!(cx.layout_of(1).unwrap_err(), LayoutError::ReprConflict);
        assert_eq!(cx.layout_of(2).unwrap_err(), LayoutError::ReprConflict);
        assert_eq!(cx.layout_of(3).unwrap_err(), LayoutError::ReprConflict);
        assert_eq!(cx.layout_of(4).unwrap_err(), LayoutError::ReprConflict);
        assert_eq!(cx.layout_of(5).unwrap_err(), LayoutError::TooDeep);
        assert_eq!(cx.layout_of(6).unwrap_err(), LayoutError::TooDeep);
        assert_eq!(cx.layout_of(7).unwrap_err(), LayoutError::TooDeep);
    }
}
