//! Lock-free per-build caches (`SharedCache`), well-known stdlib defs (`WellKnown`), and stack-inline `SmallU32`.

use crate::Cx;
use crate::tyq::Copyness;
use concorde_ty::consts::tk;
use concorde_ty::solve_cpu::World;
use concorde_ty::solve_cpu::tcx::FxMap;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// Small inline-up-to-8 `u32` list (zero heap allocation for typical calls, blocks, match arms, patterns, generics).
#[derive(Default)]
pub(crate) struct SmallU32 {
    n: u32,
    inline: [u32; 8],
    more: Vec<u32>,
}

impl SmallU32 {
    #[inline]
    pub fn push(&mut self, x: u32) {
        let n = self.n as usize;
        if n < 8 {
            self.inline[n] = x;
        } else {
            if n == 8 {
                self.more.reserve(16);
                self.more.extend_from_slice(&self.inline);
            }
            self.more.push(x);
        }
        self.n += 1;
    }

    #[inline]
    pub fn as_slice(&self) -> &[u32] {
        let n = self.n as usize;
        if n <= 8 { &self.inline[..n] } else { &self.more }
    }
}

impl std::ops::Deref for SmallU32 {
    type Target = [u32];
    #[inline]
    fn deref(&self) -> &[u32] {
        self.as_slice()
    }
}

/// Resolved stdlib defs used by borrowck's iterator, container, `Pin`, `Future`, and `Drop` precision rules.
pub(crate) struct WellKnown {
    /// Predicate/observer adapters (`Filter`, `TakeWhile`, `SkipWhile`, `Inspect`): `Item` from `I`, closure in `INNER`.
    pub pred: [u32; 4],
    /// Mapping adapters (`Map`, `FilterMap`, `FlatMap`, `MapWhile`): `Item` from `I` + `F.TOP`, closure captures in `INNER`.
    pub map: [u32; 4],
    /// Transparent single-iterator wrappers (`Take`, `Skip`, `StepBy`, `Enumerate`, `Rev`, `Fuse`, `Peekable`, `Cycle`).
    pub wrap: [u32; 8],
    /// Reference-stripping adapters (`Cloned`, `Copied`): `Item = T` from `I.INNER`, outer `&` in `INNER`.
    pub deref_item: [u32; 2],
    /// `&mut self` `Iterator`/`Peekable` consumers reading only `Item` (`TOP`).
    pub mut_item_consumers: [u32; 12],
    /// By-value `self` `Iterator` consumers reading only `Item` (`TOP`); index 0 is `Iterator::collect`.
    pub val_item_consumers: [u32; 12],
    pub zip_fns: [u32; 2],
    pub vec_push: u32,
    pub vec_as_slice: [u32; 2],
    pub vec_adt: u32,
    pub flat_map_adt: u32,
    pub option_map: u32,
    pub slice_concat: [u32; 2],
    pub pin_as_ref: [u32; 2],
    pub future_poll: u32,
    /// ADTs whose drop never drops their generic `T` (`ManuallyDrop`, `MaybeUninit`, `PhantomData`).
    pub no_drop_wrappers: [u32; 3],
    pub unsafe_cell: Option<u32>,
    pub sym_promotable: Option<u32>,
    pub pin_adt: Option<u32>,
    pub use_cloned_trait: Option<u32>,
    pub deref_trait: Option<(u32, u32)>,
    pub iter_trait: Option<(u32, u32)>,
    pub future_trait: Option<(u32, u32, [u32; 3])>,
}

impl WellKnown {
    #[inline]
    pub fn eq(x: u32, d: u32) -> bool {
        x != u32::MAX && x == d
    }

    #[inline]
    pub fn has(list: &[u32], d: u32) -> bool {
        d != u32::MAX && list.contains(&d)
    }

    #[inline]
    pub fn is_flat_map_ty(&self, cx: &Cx<'_>, t: u32) -> bool {
        cx.tys.ok(t) && {
            let e = cx.tys.ent(t);
            e[0] == tk::ADT && Self::eq(self.flat_map_adt, e[1])
        }
    }

    #[inline]
    pub fn is_deref_item_iter(&self, cx: &Cx<'_>, t: u32) -> bool {
        cx.tys.ok(t) && {
            let e = cx.tys.ent(t);
            e[0] == tk::ADT && Self::has(&self.deref_item, e[1])
        }
    }

    /// `Some((I, false))` for predicate/observer adapters, `Some((I, true))` for mapping adapters.
    #[inline]
    pub fn split_iter_inner(&self, cx: &Cx<'_>, t: u32) -> Option<(u32, bool)> {
        if !cx.tys.ok(t) {
            return None;
        }
        let e = cx.tys.ent(t);
        if e[0] != tk::ADT {
            return None;
        }
        let is_map = if Self::has(&self.pred, e[1]) {
            false
        } else if Self::has(&self.map, e[1]) {
            true
        } else {
            return None;
        };
        cx.tys.list(e[2]).first().copied().map(|i| (i, is_map))
    }

    /// Whether `t` is a split-bucket iterator adapter (possibly wrapped in transparent adapters like `Take`/`Peekable`).
    pub fn is_split_iter_adapter(&self, cx: &Cx<'_>, mut t: u32) -> bool {
        for _ in 0..8 {
            if !cx.tys.ok(t) {
                return false;
            }
            let e = cx.tys.ent(t);
            if e[0] != tk::ADT {
                return false;
            }
            if Self::has(&self.pred, e[1]) || Self::has(&self.map, e[1]) || Self::has(&self.deref_item, e[1]) {
                return true;
            }
            if Self::has(&self.wrap, e[1]) {
                t = cx.tys.list(e[2]).first().copied().unwrap_or(0);
                continue;
            }
            return false;
        }
        false
    }
}

/// Lock-free per-build cache shared across all borrowck workers on the same `Tcx` snapshot.
pub struct SharedCache {
    ents_ptr: usize,
    ents_len: usize,
    world_ptr: usize,
    defs_len: usize,
    ar_ptr: usize,
    boxed: u32,
    /// Per-type atomic bit-pairs: 0..2 = `carries`, 2..4 = `copy`, 4..6 = `is_multi_region_adt`, 6..8 = `drop_uses`.
    type_bits: Box<[AtomicU8]>,
    /// Per-def atomic bit-pairs: bits 0..2 = `self_ref`, 2..4 = `promotable`, 4..6 = `deref_inner_only`, 6..8 = `iter_inner_only`.
    def_bits: Box<[AtomicU8]>,
    sigs: [Mutex<FxMap<u32, Arc<crate::sig::Sig>>>; 64],
    all_drop_adts: OnceLock<FxMap<u32, ()>>,
    use_cloned_adts: OnceLock<FxMap<u32, ()>>,
    well_known: OnceLock<WellKnown>,
    struct_fields: Mutex<FxMap<u32, Option<Arc<[u8]>>>>,
    assoc_param_pos: Mutex<FxMap<(u32, u32), Option<usize>>>,
    future_out_only_assoc: Mutex<FxMap<u32, bool>>,
}

static SHARED_CACHE: Mutex<Option<Arc<SharedCache>>> = Mutex::new(None);

fn zeroed_atomics(len: usize) -> Box<[AtomicU8]> {
    const { assert!(std::mem::size_of::<AtomicU8>() == 1 && std::mem::align_of::<AtomicU8>() == 1) };
    let raw = Box::into_raw(vec![0u8; len].into_boxed_slice());
    // SAFETY: `AtomicU8` has identical size (1), alignment (1), and bit representation (`#[repr(transparent)]`) to `u8`,
    // and `0u8` is `AtomicU8::new(0)`. Using `vec![0u8; len]` allocates via `calloc` so untouched pages never fault.
    unsafe { Box::from_raw(raw as *mut [AtomicU8]) }
}

/// Visits every `impl Trait for Adt<...>` def in `cx.w` for `(trait_def, adt)`, stopping early if `f` returns `false`.
fn for_trait_adt_impls(cx: &Cx<'_>, trait_def: u32, adt: u32, mut f: impl FnMut(u32) -> bool) -> bool {
    let Some(&seg) = cx.w.tseg.get(trait_def as usize) else { return false };
    if seg[0] >= seg[2] || (seg[2] as usize) > cx.w.tent.len() {
        return false;
    }
    let mut saw = false;
    for entry in &cx.w.tent[seg[0] as usize..seg[2] as usize] {
        let imp = &cx.w.impls[entry[2] as usize];
        if let Some(&e) = cx.tys.ents.get(imp.self_ty as usize)
            && e[0] == tk::ADT
            && e[1] == adt
        {
            saw = true;
            if !f(imp.def) {
                return false;
            }
        }
    }
    saw
}

impl SharedCache {
    fn new(cx: &Cx<'_>) -> SharedCache {
        let len = cx.tys.ents.len();
        let defs_len = cx.w.defs.len();
        SharedCache {
            ents_ptr: cx.tys.ents.as_ptr() as usize,
            ents_len: len,
            world_ptr: cx.w as *const World as usize,
            defs_len,
            ar_ptr: cx.ar.head.as_ptr() as usize,
            boxed: cx.tys.boxed,
            type_bits: zeroed_atomics(len),
            def_bits: zeroed_atomics(defs_len),
            sigs: std::array::from_fn(|_| Mutex::new(FxMap::default())),
            all_drop_adts: OnceLock::new(),
            use_cloned_adts: OnceLock::new(),
            well_known: OnceLock::new(),
            struct_fields: Mutex::new(FxMap::default()),
            assoc_param_pos: Mutex::new(FxMap::default()),
            future_out_only_assoc: Mutex::new(FxMap::default()),
        }
    }

    #[inline]
    fn matches(&self, cx: &Cx<'_>) -> bool {
        self.ents_ptr == cx.tys.ents.as_ptr() as usize
            && self.ents_len == cx.tys.ents.len()
            && self.world_ptr == cx.w as *const World as usize
            && self.defs_len == cx.w.defs.len()
            && self.ar_ptr == cx.ar.head.as_ptr() as usize
            && self.boxed == cx.tys.boxed
    }

    /// Ensures `slot` holds the shared cache for `cx` (zero locks and zero `Arc` refcount traffic after body #0).
    #[inline]
    pub(crate) fn ensure_slot(cx: &Cx<'_>, slot: &mut Option<Arc<SharedCache>>) {
        if slot.as_ref().is_some_and(|c| c.matches(cx)) {
            return;
        }
        Self::populate_slot(cx, slot);
    }

    #[cold]
    fn populate_slot(cx: &Cx<'_>, slot: &mut Option<Arc<SharedCache>>) {
        let arc = if cx.tys.ents.len() < 4096 {
            Arc::new(SharedCache::new(cx))
        } else {
            let mut g = SHARED_CACHE.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = g.as_ref()
                && existing.matches(cx)
            {
                existing.clone()
            } else {
                let fresh = Arc::new(SharedCache::new(cx));
                *g = Some(fresh.clone());
                fresh
            }
        };
        *slot = Some(arc);
    }

    #[inline]
    fn type_flag(&self, t: u32, shift: u32, compute: impl FnOnce() -> bool) -> bool {
        let slot = &self.type_bits[t as usize];
        let b = (slot.load(Ordering::Relaxed) >> shift) & 0b0011;
        if b != 0 {
            return b == 2;
        }
        let v = compute();
        slot.fetch_or((1 + v as u8) << shift, Ordering::Relaxed);
        v
    }

    #[inline]
    fn def_flag_cached(&self, def: u32, shift: u32, compute: impl FnOnce() -> bool) -> bool {
        let Some(slot) = self.def_bits.get(def as usize) else {
            return compute();
        };
        let v = (slot.load(Ordering::Relaxed) >> shift) & 0b0011;
        if v != 0 {
            return v == 2;
        }
        let res = compute();
        slot.fetch_or((1 + res as u8) << shift, Ordering::Relaxed);
        res
    }

    #[inline]
    pub fn carries_cached(&self, cx: &Cx<'_>, t: u32, memo: &mut FxMap<u32, bool>) -> bool {
        self.type_flag(t, 0, || cx.tys.carries(t, memo))
    }

    /// Fast-path `carries` check: decides primitives/refs/aliases in O(1), falling back to `carries_cached`.
    #[inline]
    pub fn carries_fast(&self, cx: &Cx<'_>, t: u32, memo: &mut FxMap<u32, bool>) -> bool {
        if !cx.tys.ok(t) {
            return false;
        }
        match cx.tys.ents[t as usize][0] {
            tk::REF | tk::REF_MUT => true,
            tk::BOOL
            | tk::CHAR
            | tk::INT
            | tk::UINT
            | tk::FLOAT
            | tk::NEVER
            | tk::PTR_CONST
            | tk::PTR_MUT
            | tk::STR
            | tk::FN_DEF
            | tk::FN_PTR
            | tk::DYN
            | tk::FOREIGN
            | tk::PARAM
            | tk::ALIAS_PROJ
            | tk::ALIAS_INHERENT
            | tk::ALIAS_FREE
            | tk::INFER
            | tk::ERROR => false,
            _ => self.carries_cached(cx, t, memo),
        }
    }

    #[inline]
    pub fn copy_cached(&self, cx: &Cx<'_>, t: u32, memo: &mut FxMap<u32, Copyness>) -> bool {
        self.type_flag(t, 2, || {
            if !memo.is_empty() {
                memo.clear();
            }
            cx.tys.copy(t, &[], memo) == Copyness::Yes
        })
    }

    #[inline]
    pub fn is_multi_region_adt_cached(&self, cx: &Cx<'_>, t: u32, memo: &mut FxMap<u32, bool>) -> bool {
        if !cx.tys.ok(t) {
            return false;
        }
        self.type_flag(t, 4, || {
            let e = cx.tys.ent(t);
            if e[0] != tk::ADT {
                return false;
            }
            let n_lt = cx.tys.lifetimes.get(&e[1]).copied().unwrap_or(0);
            n_lt >= 2
                || (n_lt >= 1
                    && cx
                        .tys
                        .list(e[2])
                        .iter()
                        .any(|&a| a & concorde_ty::consts::CONST_TAG == 0 && self.carries_fast(cx, a, memo)))
        })
    }

    #[inline]
    pub fn self_ref_cached(&self, cx: &Cx<'_>, d: u32) -> u8 {
        let Some(slot) = self.def_bits.get(d as usize) else {
            return crate::sig::self_ref_of(cx.ar, cx.w, d);
        };
        let b = slot.load(Ordering::Relaxed) & 0b0011;
        if b != 0 {
            return b - 1;
        }
        let sr = crate::sig::self_ref_of(cx.ar, cx.w, d).min(2);
        slot.fetch_or(sr + 1, Ordering::Relaxed);
        sr
    }

    #[inline]
    pub fn is_promotable_fn(&self, cx: &Cx<'_>, d: u32) -> bool {
        self.def_flag_cached(d, 2, || {
            self.well_known(cx).sym_promotable.is_some_and(|sym| {
                let node = cx.w.defs.get(d as usize).map_or(u32::MAX, |x| x.node);
                node != u32::MAX && cx.ar.has_attr(node, sym)
            })
        })
    }

    #[inline]
    pub fn sig_cached(&self, cx: &Cx<'_>, d: u32, edition_2024: bool) -> Arc<crate::sig::Sig> {
        let stripe = &self.sigs[d as usize & 63];
        if let Some(s) = stripe.lock().unwrap_or_else(|e| e.into_inner()).get(&d) {
            return s.clone();
        }
        let parsed = Arc::new(crate::sig::read(cx.ar, cx.w, d, edition_2024));
        let mut g = stripe.lock().unwrap_or_else(|e| e.into_inner());
        g.entry(d).or_insert(parsed).clone()
    }

    #[inline]
    pub fn all_drop_adts(&self, cx: &Cx<'_>) -> &FxMap<u32, ()> {
        self.all_drop_adts.get_or_init(|| crate::tyq::all_drop_adts(cx.w, cx.tys.ents, cx.tys.boxed))
    }

    #[inline]
    pub fn use_cloned_adts(&self, cx: &Cx<'_>) -> &FxMap<u32, ()> {
        self.use_cloned_adts.get_or_init(|| {
            let mut m = FxMap::default();
            let Some(tr) = self.well_known(cx).use_cloned_trait else { return m };
            if let Some(&seg) = cx.w.tseg.get(tr as usize)
                && seg[0] < seg[2]
                && (seg[2] as usize) <= cx.w.tent.len()
            {
                for entry in &cx.w.tent[seg[0] as usize..seg[2] as usize] {
                    let st = cx.w.impls[entry[2] as usize].self_ty;
                    if let Some(&e) = cx.tys.ents.get(st as usize)
                        && e[0] == tk::ADT
                    {
                        m.insert(e[1], ());
                    }
                }
            }
            m
        })
    }

    #[inline]
    pub(crate) fn well_known(&self, cx: &Cx<'_>) -> &WellKnown {
        self.well_known.get_or_init(|| {
            let def = |p: &str| cx.f.def(p).unwrap_or(u32::MAX);
            let vec_adt = def("alloc::vec::Vec");
            let peekable_adt = def("core::iter::adapters::peekable::Peekable");
            let option_adt = def("core::option::Option");
            let pin_opt = cx.f.def("core::pin::Pin");
            let pin_adt = pin_opt.unwrap_or(u32::MAX);
            // Single pass over `cx.f.syms` for all 12 inherent method names + 4 attribute/assoc names.
            const NAMES: [&str; 16] = [
                "peek", "peek_mut", "next_if", "next_if_eq",
                "push", "as_slice", "as_mut_slice",
                "map", "concat", "join", "as_ref", "as_mut",
                "rustc_promotable", "Output", "Ok", "Error",
            ];
            let mut syms = [u32::MAX; 16];
            let mut left = NAMES.len();
            for (i, s) in cx.f.syms.iter().enumerate() {
                if let Some(pos) = NAMES.iter().position(|&n| n == s)
                    && syms[pos] == u32::MAX
                {
                    syms[pos] = i as u32;
                    left -= 1;
                    if left == 0 {
                        break;
                    }
                }
            }
            let mut found = [u32::MAX; 12];
            let mut fill = |imp_def: u32, idxs: &[usize]| {
                for &idx in idxs {
                    if found[idx] == u32::MAX
                        && syms[idx] != u32::MAX
                        && let Some(&m) =
                            cx.w.assoc.get(&(imp_def, concorde_ty::solve_cpu::world::NS_VALUE | (syms[idx] & 0x7FFF_FFFF)))
                    {
                        found[idx] = m;
                    }
                }
            };
            for imp in &cx.w.impls {
                if imp.trait_def != concorde_ty::consts::NONE {
                    continue;
                }
                let Some(&e) = cx.tys.ents.get(imp.self_ty as usize) else { continue };
                if e[0] == tk::SLICE {
                    fill(imp.def, &[8, 9]);
                } else if e[0] == tk::ADT {
                    match e[1] {
                        a if a == peekable_adt => fill(imp.def, &[0, 1, 2, 3]),
                        a if a == vec_adt => fill(imp.def, &[4, 5, 6]),
                        a if a == option_adt => fill(imp.def, &[7]),
                        a if a == pin_adt => fill(imp.def, &[10, 11]),
                        _ => {}
                    }
                }
            }
            let pair = |a: &str, b: &str| Some((cx.f.def(a)?, cx.f.def(b)?));
            WellKnown {
                pred: [
                    def("core::iter::adapters::filter::Filter"),
                    def("core::iter::adapters::take_while::TakeWhile"),
                    def("core::iter::adapters::skip_while::SkipWhile"),
                    def("core::iter::adapters::inspect::Inspect"),
                ],
                map: [
                    def("core::iter::adapters::map::Map"),
                    def("core::iter::adapters::filter_map::FilterMap"),
                    def("core::iter::adapters::flatten::FlatMap"),
                    def("core::iter::adapters::map_while::MapWhile"),
                ],
                wrap: [
                    def("core::iter::adapters::take::Take"),
                    def("core::iter::adapters::skip::Skip"),
                    def("core::iter::adapters::step_by::StepBy"),
                    def("core::iter::adapters::enumerate::Enumerate"),
                    def("core::iter::adapters::rev::Rev"),
                    def("core::iter::adapters::fuse::Fuse"),
                    peekable_adt,
                    def("core::iter::adapters::cycle::Cycle"),
                ],
                deref_item: [
                    def("core::iter::adapters::cloned::Cloned"),
                    def("core::iter::adapters::copied::Copied"),
                ],
                mut_item_consumers: [
                    def("core::iter::traits::iterator::Iterator::next"),
                    def("core::iter::traits::iterator::Iterator::try_collect"),
                    def("core::iter::traits::iterator::Iterator::find"),
                    def("core::iter::traits::iterator::Iterator::find_map"),
                    def("core::iter::traits::iterator::Iterator::try_find"),
                    def("core::iter::traits::iterator::Iterator::nth"),
                    def("core::iter::traits::iterator::Iterator::try_fold"),
                    def("core::iter::traits::iterator::Iterator::try_for_each"),
                    found[0], found[1], found[2], found[3],
                ],
                val_item_consumers: [
                    def("core::iter::traits::iterator::Iterator::collect"),
                    def("core::iter::traits::iterator::Iterator::last"),
                    def("core::iter::traits::iterator::Iterator::min"),
                    def("core::iter::traits::iterator::Iterator::max"),
                    def("core::iter::traits::iterator::Iterator::min_by"),
                    def("core::iter::traits::iterator::Iterator::max_by"),
                    def("core::iter::traits::iterator::Iterator::min_by_key"),
                    def("core::iter::traits::iterator::Iterator::max_by_key"),
                    def("core::iter::traits::iterator::Iterator::fold"),
                    def("core::iter::traits::iterator::Iterator::reduce"),
                    def("core::iter::traits::iterator::Iterator::try_reduce"),
                    def("core::iter::traits::iterator::Iterator::partition"),
                ],
                zip_fns: [
                    def("core::iter::adapters::zip::zip"),
                    def("core::iter::traits::iterator::Iterator::zip"),
                ],
                vec_push: found[4],
                vec_as_slice: [found[5], found[6]],
                vec_adt,
                flat_map_adt: def("core::iter::adapters::flatten::FlatMap"),
                option_map: found[7],
                slice_concat: [found[8], found[9]],
                pin_as_ref: [found[10], found[11]],
                future_poll: def("core::future::future::Future::poll"),
                no_drop_wrappers: [
                    def("core::mem::manually_drop::ManuallyDrop"),
                    def("core::mem::maybe_uninit::MaybeUninit"),
                    def("core::marker::PhantomData"),
                ],
                unsafe_cell: cx.f.def("core::cell::UnsafeCell"),
                sym_promotable: (syms[12] != u32::MAX).then_some(syms[12]),
                pin_adt: pin_opt,
                use_cloned_trait: cx.f.def("core::clone::UseCloned"),
                deref_trait: pair("core::ops::deref::Deref", "core::ops::deref::Deref::Target"),
                iter_trait: pair("core::iter::traits::iterator::Iterator", "core::iter::traits::iterator::Iterator::Item"),
                future_trait: pair("core::future::future::Future", "core::future::future::Future::Output")
                    .map(|(f, o)| (f, o, [syms[13], syms[14], syms[15]])),
            }
        })
    }

    /// Whether dropping `t` runs a `Drop` impl that may access borrowed regions: direct `drop_adts`, `Box`/`Vec`
    /// owning one, or a struct/enum/tuple/array/closure whose owned fields (never `&`/`&mut`/raw pointers or
    /// `ManuallyDrop`/`MaybeUninit`/`PhantomData`) transitively drop one. Cached lock-free in `type_bits` bits `6..8`.
    #[inline]
    pub fn drop_uses(&self, cx: &Cx<'_>, t: u32) -> bool {
        if !cx.tys.ok(t) {
            return false;
        }
        self.type_flag(t, 6, || {
            let mut env: [&[u32]; 8] = [&[]; 8];
            self.drop_uses_in(cx, t, &mut env, 0, 0)
        })
    }

    fn drop_uses_in<'a>(&self, cx: &'a Cx<'_>, t: u32, env: &mut [&'a [u32]; 8], env_len: usize, depth: u32) -> bool {
        if depth >= 8 || !cx.tys.ok(t) {
            return false;
        }
        let e = cx.tys.ent(t);
        match e[0] {
            tk::PARAM => {
                if env_len == 0 {
                    return false;
                }
                env[env_len - 1]
                    .get(e[1] as usize)
                    .copied()
                    .is_some_and(|s| s & concorde_ty::consts::CONST_TAG == 0 && self.drop_uses_in(cx, s, env, env_len - 1, depth + 1))
            }
            tk::ADT => {
                let adt = e[1];
                if cx.tys.drop_adts.contains_key(&adt) {
                    return true;
                }
                let wk = self.well_known(cx);
                if WellKnown::has(&wk.no_drop_wrappers, adt) {
                    return false;
                }
                let args = cx.tys.list(e[2]);
                if adt == cx.tys.boxed || WellKnown::eq(wk.vec_adt, adt) {
                    return args
                        .first()
                        .copied()
                        .is_some_and(|a| a & concorde_ty::consts::CONST_TAG == 0 && self.drop_uses_in(cx, a, env, env_len, depth + 1));
                }
                if env_len >= env.len() {
                    return false;
                }
                let prev = env[env_len];
                env[env_len] = args;
                let check_fields = |fs: &[u32], env: &mut [&'a [u32]; 8]| {
                    fs.iter().any(|&fd| {
                        cx.w.ty_of
                            .get(fd as usize)
                            .copied()
                            .is_some_and(|ft| self.drop_uses_in(cx, ft, env, env_len + 1, depth + 1))
                    })
                };
                let hit = match cx.w.kind(adt) {
                    concorde_resolve::consts::dk::STRUCT => {
                        cx.f.fields.get(&adt).is_some_and(|fs| check_fields(fs, env))
                    }
                    concorde_resolve::consts::dk::ENUM => cx.f.variants.get(&adt).is_some_and(|vs| {
                        vs.iter().any(|&vd| cx.f.fields.get(&vd).is_some_and(|fs| check_fields(fs, env)))
                    }),
                    _ => false,
                };
                env[env_len] = prev;
                hit
            }
            tk::TUPLE => cx.tys.list(e[1]).iter().any(|&x| self.drop_uses_in(cx, x, env, env_len, depth + 1)),
            tk::ARRAY => self.drop_uses_in(cx, e[1], env, env_len, depth + 1),
            tk::CLOSURE => {
                cx.tys.list(e[2]).last().is_some_and(|&u| self.drop_uses_in(cx, u, env, env_len, depth + 1))
            }
            _ => false,
        }
    }

    /// For a `&[mut] self` method on `impl<P> OuterAdt<P>` returning `P::Assoc`, checks whether concrete
    /// `recv_ty = OuterAdt<InnerAdt<Args...>>` selects a ref-free `Args[pos]` while another arg is `&`/`&mut`.
    pub fn assoc_ty_param_drops_refs(&self, cx: &Cx<'_>, recv_ty: u32, assoc_sym: u32) -> bool {
        if !cx.tys.ok(recv_ty) {
            return false;
        }
        let oe = cx.tys.ent(recv_ty);
        if oe[0] != tk::ADT {
            return false;
        }
        let oargs = cx.tys.list(oe[2]);
        if oargs.len() != 1 || !cx.tys.ok(oargs[0]) {
            return false;
        }
        let ie = cx.tys.ent(oargs[0]);
        if ie[0] != tk::ADT {
            return false;
        }
        let inner_adt = ie[1];
        let iargs = cx.tys.list(ie[2]);
        if !iargs.iter().any(|&a| {
            a & concorde_ty::consts::CONST_TAG == 0
                && cx.tys.ok(a)
                && matches!(cx.tys.kind(a), tk::REF | tk::REF_MUT)
        }) {
            return false;
        }
        let chosen_pos = {
            let cache_key = (inner_adt, assoc_sym);
            if let Some(&hit) = self.assoc_param_pos.lock().unwrap_or_else(|e| e.into_inner()).get(&cache_key) {
                hit
            } else {
                let key = concorde_ty::solve_cpu::world::NS_TYPE | (assoc_sym & 0x7FFF_FFFF);
                let mut found = None;
                for imp in &cx.w.impls {
                    if imp.trait_def != concorde_ty::consts::NONE
                        && let Some(&se) = cx.tys.ents.get(imp.self_ty as usize)
                        && se[0] == tk::ADT
                        && se[1] == inner_adt
                        && let Some(&assoc_def) = cx.w.assoc.get(&(imp.def, key))
                    {
                        let impl_node = cx.w.defs.get(imp.def as usize).map_or(u32::MAX, |d| d.node);
                        let assoc_node = cx.w.defs.get(assoc_def as usize).map_or(u32::MAX, |d| d.node);
                        if let Some(pos) = crate::sig::assoc_ty_param_index(cx.ar, impl_node, assoc_node) {
                            found = Some(pos);
                            break;
                        }
                    }
                }
                self.assoc_param_pos.lock().unwrap_or_else(|e| e.into_inner()).insert(cache_key, found);
                found
            }
        };
        let Some(pos) = chosen_pos else { return false };
        let Some(&chosen_arg) = iargs.get(pos) else { return false };
        chosen_arg & concorde_ty::consts::CONST_TAG == 0 && cx.tys.ok(chosen_arg) && !ty_has_ref(cx, chosen_arg, 0)
    }

    /// Whether `ty` is an ADT `Adt<F, ...>` (no lifetime params) implementing `Future` whose `type Output`
    /// only mentions `F` via `Output`/`Ok`/`Error` projections (`JoinAll<F>`, `TryJoinAll<F>`).
    pub fn future_adt_output_only_assoc(&self, cx: &Cx<'_>, ty: u32) -> bool {
        if !cx.tys.ok(ty) {
            return false;
        }
        let e = cx.tys.ent(ty);
        if e[0] != tk::ADT || cx.tys.lifetimes.contains_key(&e[1]) {
            return false;
        }
        let adt = e[1];
        if let Some(&hit) = self.future_out_only_assoc.lock().unwrap_or_else(|e| e.into_inner()).get(&adt) {
            return hit;
        }
        let res = self.well_known(cx).future_trait.is_some_and(|(fut_tr, out_item, allowed)| {
            for_trait_adt_impls(cx, fut_tr, adt, |imp_def| {
                let Some(assoc_def) = cx.w.assoc_like(imp_def, out_item) else { return false };
                let impl_node = cx.w.defs.get(imp_def as usize).map_or(u32::MAX, |d| d.node);
                let assoc_node = cx.w.defs.get(assoc_def as usize).map_or(u32::MAX, |d| d.node);
                crate::sig::future_adt_output_only_assoc(cx.ar, impl_node, assoc_node, &allowed)
            })
        });
        self.future_out_only_assoc.lock().unwrap_or_else(|e| e.into_inner()).insert(adt, res);
        res
    }

    fn assoc_ty_adt_inner_only(cx: &Cx<'_>, trait_and_assoc: Option<(u32, u32)>, adt: u32) -> bool {
        let Some((tr, assoc_item)) = trait_and_assoc else { return false };
        let mut hit = false;
        for_trait_adt_impls(cx, tr, adt, |imp_def| {
            if let Some(assoc_def) = cx.w.assoc_like(imp_def, assoc_item) {
                let impl_node = cx.w.defs.get(imp_def as usize).map_or(u32::MAX, |d| d.node);
                let assoc_node = cx.w.defs.get(assoc_def as usize).map_or(u32::MAX, |d| d.node);
                if crate::sig::assoc_ty_impl_inner_only(cx.ar, impl_node, assoc_node) {
                    hit = true;
                    return false;
                }
            }
            true
        });
        hit
    }

    pub fn deref_adt_inner_only(&self, cx: &Cx<'_>, adt: u32) -> bool {
        self.def_flag_cached(adt, 4, || Self::assoc_ty_adt_inner_only(cx, self.well_known(cx).deref_trait, adt))
    }

    pub fn iter_adt_inner_only(&self, cx: &Cx<'_>, adt: u32) -> bool {
        self.def_flag_cached(adt, 6, || Self::assoc_ty_adt_inner_only(cx, self.well_known(cx).iter_trait, adt))
    }

    /// Cached per-field region bucket masks for multi-region struct `adt` (`sig::struct_field_buckets`).
    pub fn struct_field_buckets(&self, cx: &Cx<'_>, adt: u32) -> Option<Arc<[u8]>> {
        if let Some(hit) = self.struct_fields.lock().unwrap_or_else(|e| e.into_inner()).get(&adt) {
            return hit.clone();
        }
        let val = cx
            .f
            .fields
            .get(&adt)
            .and_then(|fs| crate::sig::struct_field_buckets(cx.ar, cx.w, fs, adt))
            .map(Arc::<[u8]>::from);
        self.struct_fields.lock().unwrap_or_else(|e| e.into_inner()).insert(adt, val.clone());
        val
    }
}

/// Whether type `t` syntactically contains a `&` / `&mut` / `dyn` / closure component (without expanding ADT fields).
pub(crate) fn ty_has_ref(cx: &Cx<'_>, t: u32, depth: u32) -> bool {
    if depth > 16 || !cx.tys.ok(t) {
        return true;
    }
    let e = cx.tys.ent(t);
    match e[0] {
        tk::REF | tk::REF_MUT | tk::DYN | tk::CLOSURE => true,
        tk::ARRAY | tk::SLICE => ty_has_ref(cx, e[1], depth + 1),
        tk::TUPLE => cx.tys.list(e[1]).iter().any(|&a| ty_has_ref(cx, a, depth + 1)),
        tk::ADT => cx
            .tys
            .list(e[2])
            .iter()
            .any(|&a| a & concorde_ty::consts::CONST_TAG == 0 && ty_has_ref(cx, a, depth + 1)),
        _ => false,
    }
}
