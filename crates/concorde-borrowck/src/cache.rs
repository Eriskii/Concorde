//! Lock-free per-build caches (`SharedCache`), well-known stdlib defs (`WellKnown`), and stack-inline `SmallU32`.

use crate::Cx;
use crate::tyq::Copyness;
use concorde_ty::consts::tk;
use concorde_ty::solve_cpu::World;
use concorde_ty::solve_cpu::tcx::FxMap;
use std::sync::atomic::{AtomicU8, AtomicU16, Ordering};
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
    /// Extracting predicate iterators (`Vec`/`VecDeque`/`BTreeMap`/`BTreeSet`/`LinkedList`/`HashMap`/`HashSet`
    /// `ExtractIf`): `Item = T` from `self.INNER`, `&mut self` + predicate closure in `INNER`.
    pub extract_if: [u32; 7],
    /// `&mut self` `Iterator`/`DoubleEndedIterator`/`Peekable` consumers reading only `Item` (`TOP`).
    pub mut_item_consumers: [u32; 16],
    /// By-value `self` `Iterator`/`DoubleEndedIterator` consumers reading only `Item` (`TOP`); index 0 is `Iterator::collect`.
    pub val_item_consumers: [u32; 13],
    pub zip_fns: [u32; 2],
    pub vec_push: u32,
    pub vec_as_slice: [u32; 2],
    pub vec_adt: u32,
    pub flat_map_adt: u32,
    pub chain_adt: u32,
    pub option_map: u32,
    pub option_and_then: u32,
    pub option_as_ref: u32,
    slice_iters: [u32; 2],
    /// Borrowing iterator methods returning `Option<Self::Item>` directly (never a callback's return value).
    item_projections: [u32; 6],
    pub slice_concat: [u32; 2],
    pub pin_as_ref: [u32; 2],
    pub future_poll: u32,
    /// ADTs whose drop never drops their generic `T` (`ManuallyDrop`, `MaybeUninit`, `PhantomData`).
    pub no_drop_wrappers: [u32; 3],
    /// Interior-mutability cell ADTs (`UnsafeCell`, `Cell`, `RefCell`, `OnceCell`).
    pub cell_adts: [u32; 4],
    /// `&self` interior-mutability write methods (`Cell::{set, replace}`, `RefCell::replace`, `OnceCell::set`).
    pub cell_set_methods: [u32; 4],
    /// `&self` interior-mutability swap methods (`Cell::swap`, `RefCell::swap`).
    pub cell_swap_methods: [u32; 2],
    pub unsafe_cell: Option<u32>,
    pub sym_promotable: Option<u32>,
    pub pin_adt: Option<u32>,
    pub use_cloned_trait: Option<u32>,
    pub deref_trait: Option<(u32, u32)>,
    pub iter_trait: Option<(u32, u32)>,
    pub future_trait: Option<(u32, u32, [u32; 3])>,
    /// Symbols `["Output", "Future", "IntoFuture"]` (`u32::MAX` if not interned) for RPIT `impl Future<Output = T>` splits.
    pub sym_future_output: [u32; 3],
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
    fn adt_of(cx: &Cx<'_>, t: u32) -> Option<u32> {
        cx.tys.ok(t).then(|| cx.tys.ent(t)).filter(|e| e[0] == tk::ADT).map(|e| e[1])
    }

    #[inline]
    pub fn is_cell_ty(&self, cx: &Cx<'_>, t: u32) -> bool {
        Self::adt_of(cx, t).is_some_and(|d| Self::has(&self.cell_adts, d))
    }

    #[inline]
    pub fn is_cell_write(&self, d: u32) -> bool {
        Self::has(&self.cell_set_methods, d) || Self::has(&self.cell_swap_methods, d)
    }

    #[inline]
    pub fn is_flat_map_ty(&self, cx: &Cx<'_>, t: u32) -> bool {
        Self::adt_of(cx, t).is_some_and(|d| Self::eq(self.flat_map_adt, d))
    }

    #[inline]
    pub fn is_chain_ty(&self, cx: &Cx<'_>, t: u32) -> bool {
        Self::adt_of(cx, t).is_some_and(|d| Self::eq(self.chain_adt, d))
    }

    #[inline]
    pub fn is_deref_item_iter(&self, cx: &Cx<'_>, t: u32) -> bool {
        Self::adt_of(cx, t).is_some_and(|d| Self::has(&self.deref_item, d))
    }

    #[inline]
    pub fn is_extract_if(&self, cx: &Cx<'_>, t: u32) -> bool {
        Self::adt_of(cx, t).is_some_and(|d| Self::has(&self.extract_if, d))
    }

    #[inline]
    pub fn is_slice_iter_ty(&self, cx: &Cx<'_>, t: u32) -> bool {
        Self::adt_of(cx, t).is_some_and(|d| Self::has(&self.slice_iters, d))
    }

    #[inline]
    pub fn projects_slice_item(&self, cx: &Cx<'_>, recv_ty: u32, method: u32) -> bool {
        Self::has(&self.item_projections, method) && self.is_slice_iter_ty(cx, recv_ty)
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
            let Some(adt) = Self::adt_of(cx, t) else { return false };
            if Self::has(&self.pred, adt)
                || Self::has(&self.map, adt)
                || Self::has(&self.deref_item, adt)
                || Self::has(&self.extract_if, adt)
            {
                return true;
            }
            if Self::has(&self.wrap, adt) {
                t = cx.tys.list(cx.tys.ent(t)[2]).first().copied().unwrap_or(0);
                continue;
            }
            if Self::eq(self.chain_adt, adt) {
                let args = cx.tys.list(cx.tys.ent(t)[2]);
                return args.iter().take(2).any(|&a| self.is_split_iter_adapter(cx, a));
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
    /// Per-def atomic bit-pairs: 0..2 = `self_ref`, 2..4 = `promotable`, 4..6 = `deref_inner_only`,
    /// 6..8 = `iter_inner_only`, 8..10 = `adt_implements_iter`.
    def_bits: Box<[AtomicU16]>,
    sigs: [Mutex<FxMap<u32, Arc<crate::sig::Sig>>>; 64],
    all_drop_adts: OnceLock<FxMap<u32, ()>>,
    use_cloned_adts: OnceLock<FxMap<u32, ()>>,
    well_known: OnceLock<WellKnown>,
    struct_fields: Mutex<FxMap<u32, Option<Arc<[u8]>>>>,
    assoc_param_pos: Mutex<FxMap<(u32, u32), Option<usize>>>,
    future_out_only_assoc: Mutex<FxMap<u32, bool>>,
    trait_ref_drops_lt: Mutex<FxMap<(u32, u8), bool>>,
    type_alias_by_adt: OnceLock<FxMap<(u32, u32), Vec<u32>>>,
}

static SHARED_CACHE: Mutex<Option<Arc<SharedCache>>> = Mutex::new(None);

fn zeroed_atomics(len: usize) -> Box<[AtomicU8]> {
    const { assert!(std::mem::size_of::<AtomicU8>() == 1 && std::mem::align_of::<AtomicU8>() == 1) };
    let raw = Box::into_raw(vec![0u8; len].into_boxed_slice());
    // SAFETY: `AtomicU8` has identical size (1), alignment (1), and bit representation (`#[repr(transparent)]`) to `u8`,
    // and `0u8` is `AtomicU8::new(0)`. Using `vec![0u8; len]` allocates via `calloc` so untouched pages never fault.
    unsafe { Box::from_raw(raw as *mut [AtomicU8]) }
}

fn zeroed_atomics_u16(len: usize) -> Box<[AtomicU16]> {
    const { assert!(std::mem::size_of::<AtomicU16>() == 2 && std::mem::align_of::<AtomicU16>() == 2) };
    let raw = Box::into_raw(vec![0u16; len].into_boxed_slice());
    // SAFETY: `AtomicU16` has identical size (2), alignment (2), and bit representation (`#[repr(transparent)]`) to `u16`,
    // and `0u16` is `AtomicU16::new(0)`. Using `vec![0u16; len]` allocates via `calloc` so untouched pages never fault.
    unsafe { Box::from_raw(raw as *mut [AtomicU16]) }
}

#[inline]
fn def_node(cx: &Cx<'_>, d: u32) -> u32 {
    cx.w.defs.get(d as usize).map_or(u32::MAX, |x| x.node)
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
            def_bits: zeroed_atomics_u16(defs_len),
            sigs: std::array::from_fn(|_| Mutex::new(FxMap::default())),
            all_drop_adts: OnceLock::new(),
            use_cloned_adts: OnceLock::new(),
            well_known: OnceLock::new(),
            struct_fields: Mutex::new(FxMap::default()),
            assoc_param_pos: Mutex::new(FxMap::default()),
            future_out_only_assoc: Mutex::new(FxMap::default()),
            trait_ref_drops_lt: Mutex::new(FxMap::default()),
            type_alias_by_adt: OnceLock::new(),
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
        slot.fetch_or((1 + res as u16) << shift, Ordering::Relaxed);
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
            tk::TUPLE | tk::ADT | tk::ARRAY | tk::SLICE | tk::CLOSURE | tk::ALIAS_OPAQUE => {
                self.carries_cached(cx, t, memo)
            }
            _ => false,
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
        if !cx.tys.ok(t) || cx.tys.ents[t as usize][0] != tk::ADT {
            return false;
        }
        self.type_flag(t, 4, || {
            let e = cx.tys.ent(t);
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
        let b = (slot.load(Ordering::Relaxed) & 0b0011) as u8;
        if b != 0 {
            return b - 1;
        }
        let sr = crate::sig::self_ref_of(cx.ar, cx.w, d).min(2);
        slot.fetch_or((sr + 1) as u16, Ordering::Relaxed);
        sr
    }

    #[inline]
    pub fn is_promotable_fn(&self, cx: &Cx<'_>, d: u32) -> bool {
        self.def_flag_cached(d, 2, || {
            self.well_known(cx).sym_promotable.is_some_and(|sym| {
                let node = def_node(cx, d);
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
        let mut omitted_lt_adt_ntys = [0u8; 32];
        if let Some(&fn_ty) = cx.w.ty_of.get(d as usize)
            && cx.tys.ok(fn_ty)
            && cx.tys.ent(fn_ty)[0] == tk::FN_PTR
        {
            let parts = cx.tys.list(cx.tys.ent(fn_ty)[1]);
            if parts.len() >= 2 {
                for (i, &pt) in parts[1..parts.len() - 1].iter().enumerate().take(32) {
                    if !cx.tys.ok(pt) {
                        continue;
                    }
                    let pe = cx.tys.ent(pt);
                    let adt_ty = if matches!(pe[0], tk::REF | tk::REF_MUT) && cx.tys.ok(pe[1]) { pe[1] } else { pt };
                    let ae = cx.tys.ent(adt_ty);
                    if ae[0] == tk::ADT && cx.tys.lifetimes.get(&ae[1]) == Some(&1) {
                        let n_tys = cx
                            .tys
                            .list(ae[2])
                            .iter()
                            .filter(|&&a| a & concorde_ty::consts::CONST_TAG == 0)
                            .count();
                        if (1..=255).contains(&n_tys) {
                            omitted_lt_adt_ntys[i] = n_tys as u8;
                        }
                    }
                }
            }
        }
        let parsed = Arc::new(crate::sig::read_with_future_syms(
            cx.ar,
            cx.w,
            d,
            edition_2024,
            self.well_known(cx).sym_future_output,
            omitted_lt_adt_ntys,
        ));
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
            let Some(&seg) = cx.w.tseg.get(tr as usize) else { return m };
            if seg[0] < seg[2] && (seg[2] as usize) <= cx.w.tent.len() {
                for entry in &cx.w.tent[seg[0] as usize..seg[2] as usize] {
                    if let Some(adt) = WellKnown::adt_of(cx, cx.w.impls[entry[2] as usize].self_ty) {
                        m.insert(adt, ());
                    }
                }
            }
            m
        })
    }

    #[inline]
    pub(crate) fn well_known(&self, cx: &Cx<'_>) -> &WellKnown {
        self.well_known.get_or_init(|| {
            const PATHS: [&str; 74] = [
                "alloc::vec::Vec",                                             // 0
                "core::iter::adapters::peekable::Peekable",                    // 1
                "core::option::Option",                                        // 2
                "core::pin::Pin",                                              // 3
                "core::cell::UnsafeCell",                                      // 4
                "core::cell::Cell",                                            // 5
                "core::cell::RefCell",                                         // 6
                "core::cell::once::OnceCell",                                  // 7
                "core::cell::OnceCell",                                        // 8
                "core::iter::adapters::flatten::FlatMap",                      // 9
                "core::iter::adapters::filter::Filter",                        // 10
                "core::iter::adapters::take_while::TakeWhile",                 // 11
                "core::iter::adapters::skip_while::SkipWhile",                 // 12
                "core::iter::adapters::inspect::Inspect",                      // 13
                "core::iter::adapters::map::Map",                              // 14
                "core::iter::adapters::filter_map::FilterMap",                 // 15
                "core::iter::adapters::map_while::MapWhile",                   // 16
                "core::iter::adapters::take::Take",                            // 17
                "core::iter::adapters::skip::Skip",                            // 18
                "core::iter::adapters::step_by::StepBy",                       // 19
                "core::iter::adapters::enumerate::Enumerate",                  // 20
                "core::iter::adapters::rev::Rev",                              // 21
                "core::iter::adapters::fuse::Fuse",                            // 22
                "core::iter::adapters::cycle::Cycle",                          // 23
                "core::iter::adapters::cloned::Cloned",                        // 24
                "core::iter::adapters::copied::Copied",                        // 25
                "core::iter::traits::iterator::Iterator::next",                // 26
                "core::iter::traits::iterator::Iterator::try_collect",         // 27
                "core::iter::traits::iterator::Iterator::find",                // 28
                "core::iter::traits::iterator::Iterator::find_map",            // 29
                "core::iter::traits::iterator::Iterator::try_find",            // 30
                "core::iter::traits::iterator::Iterator::nth",                 // 31
                "core::iter::traits::iterator::Iterator::try_fold",            // 32
                "core::iter::traits::iterator::Iterator::try_for_each",        // 33
                "core::iter::traits::iterator::Iterator::collect",             // 34
                "core::iter::traits::iterator::Iterator::last",                // 35
                "core::iter::traits::iterator::Iterator::min",                 // 36
                "core::iter::traits::iterator::Iterator::max",                 // 37
                "core::iter::traits::iterator::Iterator::min_by",              // 38
                "core::iter::traits::iterator::Iterator::max_by",              // 39
                "core::iter::traits::iterator::Iterator::min_by_key",          // 40
                "core::iter::traits::iterator::Iterator::max_by_key",          // 41
                "core::iter::traits::iterator::Iterator::fold",                // 42
                "core::iter::traits::iterator::Iterator::reduce",              // 43
                "core::iter::traits::iterator::Iterator::try_reduce",          // 44
                "core::iter::traits::iterator::Iterator::partition",           // 45
                "core::iter::adapters::zip::zip",                              // 46
                "core::iter::traits::iterator::Iterator::zip",                 // 47
                "core::future::future::Future::poll",                          // 48
                "core::mem::manually_drop::ManuallyDrop",                      // 49
                "core::mem::maybe_uninit::MaybeUninit",                        // 50
                "core::marker::PhantomData",                                   // 51
                "core::clone::UseCloned",                                      // 52
                "core::ops::deref::Deref",                                     // 53
                "core::ops::deref::Deref::Target",                             // 54
                "core::iter::traits::iterator::Iterator",                      // 55
                "core::iter::traits::iterator::Iterator::Item",                // 56
                "core::future::future::Future",                                // 57
                "core::future::future::Future::Output",                        // 58
                "core::iter::traits::double_ended::DoubleEndedIterator::next_back", // 59
                "core::iter::traits::double_ended::DoubleEndedIterator::nth_back",  // 60
                "core::iter::traits::double_ended::DoubleEndedIterator::rfind",     // 61
                "core::iter::traits::double_ended::DoubleEndedIterator::try_rfold", // 62
                "core::iter::traits::double_ended::DoubleEndedIterator::rfold",     // 63
                "core::slice::iter::Iter",                                     // 64
                "core::slice::iter::IterMut",                                  // 65
                "core::iter::adapters::chain::Chain",                          // 66
                "alloc::vec::extract_if::ExtractIf",                           // 67
                "alloc::collections::vec_deque::extract_if::ExtractIf",        // 68
                "alloc::collections::btree::map::ExtractIf",                   // 69
                "alloc::collections::btree::set::ExtractIf",                   // 70
                "alloc::collections::linked_list::ExtractIf",                  // 71
                "std::collections::hash::map::ExtractIf",                      // 72
                "std::collections::hash::set::ExtractIf",                      // 73
            ];
            let found = cx.f.defs_many(&PATHS);
            let get = |i: usize| found[i].unwrap_or(u32::MAX);
            let vec_adt = get(0);
            let peekable_adt = get(1);
            let option_adt = get(2);
            let pin_opt = found[3];
            let pin_adt = pin_opt.unwrap_or(u32::MAX);
            let unsafe_cell = found[4];
            let cell_adt = get(5);
            let refcell_adt = get(6);
            let once_cell_adt = found[7].or(found[8]).unwrap_or(u32::MAX);
            let flat_map_adt = get(9);
            // Single fast `(len, first_byte)`-dispatched pass over `cx.f.syms` for all 22 well-known names.
            let mut syms = [u32::MAX; 22];
            let mut left = syms.len();
            for (i, s) in cx.f.syms.iter().enumerate() {
                let bytes = s.as_bytes();
                if bytes.is_empty() {
                    continue;
                }
                let pos = match (bytes.len(), bytes[0]) {
                    (2, b'O') if s == "Ok" => 17,
                    (3, b'm') if s == "map" => 7,
                    (3, b's') if s == "set" => 12,
                    (4, b'p') if s == "peek" => 0,
                    (4, b'p') if s == "push" => 4,
                    (4, b'j') if s == "join" => 9,
                    (4, b's') if s == "swap" => 14,
                    (5, b'E') if s == "Error" => 18,
                    (6, b'c') if s == "concat" => 8,
                    (6, b'a') if s == "as_ref" => 10,
                    (6, b'a') if s == "as_mut" => 11,
                    (6, b'O') if s == "Output" => 16,
                    (6, b'F') if s == "Future" => 19,
                    (7, b'n') if s == "next_if" => 2,
                    (7, b'r') if s == "replace" => 13,
                    (8, b'p') if s == "peek_mut" => 1,
                    (8, b'a') if s == "and_then" => 21,
                    (8, b'a') if s == "as_slice" => 5,
                    (10, b'n') if s == "next_if_eq" => 3,
                    (10, b'I') if s == "IntoFuture" => 20,
                    (12, b'a') if s == "as_mut_slice" => 6,
                    (16, b'r') if s == "rustc_promotable" => 15,
                    _ => continue,
                };
                if syms[pos] == u32::MAX {
                    syms[pos] = i as u32;
                    left -= 1;
                    if left == 0 {
                        break;
                    }
                }
            }
            let simp_adt = |d: u32| if d == u32::MAX { u32::MAX } else { (14 << 24) | (d & 0xFF_FFFF) };
            let inh = |simp: u32, sym: u32| -> u32 {
                if simp == u32::MAX || sym == u32::MAX {
                    return u32::MAX;
                }
                if let Some(v) = cx.f.inherent_methods.get(&(simp, sym))
                    && let Some(&(_, m)) = v.first()
                {
                    return m;
                }
                if let Some(imps) = cx.f.inherent.get(&simp) {
                    let key = concorde_ty::solve_cpu::world::NS_VALUE | (sym & 0x7FFF_FFFF);
                    for &imp_idx in imps {
                        if let Some(imp) = cx.w.impls.get(imp_idx as usize)
                            && let Some(&m) = cx.w.assoc.get(&(imp.def, key))
                        {
                            return m;
                        }
                    }
                }
                u32::MAX
            };
            let s_slice = 10 << 24;
            let (s_peek, s_vec, s_opt, s_pin) = (simp_adt(peekable_adt), simp_adt(vec_adt), simp_adt(option_adt), simp_adt(pin_adt));
            let (s_cell, s_refcell, s_once) = (simp_adt(cell_adt), simp_adt(refcell_adt), simp_adt(once_cell_adt));
            let pair = |a: usize, b: usize| Some((found[a]?, found[b]?));
            WellKnown {
                pred: [get(10), get(11), get(12), get(13)],
                map: [get(14), get(15), flat_map_adt, get(16)],
                wrap: [get(17), get(18), get(19), get(20), get(21), get(22), peekable_adt, get(23)],
                deref_item: [get(24), get(25)],
                extract_if: [get(67), get(68), get(69), get(70), get(71), get(72), get(73)],
                mut_item_consumers: [
                    get(26), get(27), get(28), get(29), get(30), get(31), get(32), get(33),
                    get(59), get(60), get(61), get(62),
                    inh(s_peek, syms[0]), inh(s_peek, syms[1]), inh(s_peek, syms[2]), inh(s_peek, syms[3]),
                ],
                val_item_consumers: [
                    get(34), get(35), get(36), get(37), get(38), get(39),
                    get(40), get(41), get(42), get(43), get(44), get(45), get(63),
                ],
                zip_fns: [get(46), get(47)],
                vec_push: inh(s_vec, syms[4]),
                vec_as_slice: [inh(s_vec, syms[5]), inh(s_vec, syms[6])],
                vec_adt,
                flat_map_adt,
                chain_adt: get(66),
                option_map: inh(s_opt, syms[7]),
                option_and_then: inh(s_opt, syms[21]),
                option_as_ref: inh(s_opt, syms[10]),
                slice_iters: [get(64), get(65)],
                item_projections: [get(26), get(28), get(31), get(59), get(60), get(61)],
                slice_concat: [inh(s_slice, syms[8]), inh(s_slice, syms[9])],
                pin_as_ref: [inh(s_pin, syms[10]), inh(s_pin, syms[11])],
                future_poll: get(48),
                no_drop_wrappers: [get(49), get(50), get(51)],
                cell_adts: [unsafe_cell.unwrap_or(u32::MAX), cell_adt, refcell_adt, once_cell_adt],
                cell_set_methods: [inh(s_cell, syms[12]), inh(s_cell, syms[13]), inh(s_refcell, syms[13]), inh(s_once, syms[12])],
                cell_swap_methods: [inh(s_cell, syms[14]), inh(s_refcell, syms[14])],
                unsafe_cell,
                sym_promotable: (syms[15] != u32::MAX).then_some(syms[15]),
                pin_adt: pin_opt,
                use_cloned_trait: found[52],
                deref_trait: pair(53, 54),
                iter_trait: pair(55, 56),
                future_trait: pair(57, 58).map(|(f, o)| (f, o, [syms[16], syms[17], syms[18]])),
                sym_future_output: [syms[16], syms[19], syms[20]],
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
        if !matches!(cx.tys.ents[t as usize][0], tk::ADT | tk::TUPLE | tk::ARRAY | tk::CLOSURE) {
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
                let args = cx.tys.list(e[2]);
                if cx.tys.drop_adts.contains_key(&adt) {
                    return cx.tys.lifetimes.contains_key(&adt)
                        || args.iter().any(|&a| {
                            a & concorde_ty::consts::CONST_TAG == 0 && carries_in_env(cx, a, env, env_len, depth + 1)
                        });
                }
                let wk = self.well_known(cx);
                if WellKnown::has(&wk.no_drop_wrappers, adt) {
                    return false;
                }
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
                for (&tr, tys) in &cx.w.trait_tys {
                    if tys.iter().any(|&td| cx.w.defs.get(td as usize).is_some_and(|d| d.name == assoc_sym)) {
                        for_trait_adt_impls(cx, tr, inner_adt, |imp_def| {
                            if let Some(&assoc_def) = cx.w.assoc.get(&(imp_def, key))
                                && let Some(pos) =
                                    crate::sig::assoc_ty_param_index(cx.ar, def_node(cx, imp_def), def_node(cx, assoc_def))
                            {
                                found = Some(pos);
                                return false;
                            }
                            true
                        });
                        if found.is_some() {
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
                cx.w.assoc_like(imp_def, out_item).is_some_and(|assoc_def| {
                    crate::sig::future_adt_output_only_assoc(cx.ar, def_node(cx, imp_def), def_node(cx, assoc_def), &allowed)
                })
            })
        });
        self.future_out_only_assoc.lock().unwrap_or_else(|e| e.into_inner()).insert(adt, res);
        res
    }

    fn assoc_ty_adt_inner_only(cx: &Cx<'_>, trait_and_assoc: Option<(u32, u32)>, adt: u32) -> bool {
        let Some((tr, assoc_item)) = trait_and_assoc else { return false };
        let mut hit = false;
        for_trait_adt_impls(cx, tr, adt, |imp_def| {
            if let Some(assoc_def) = cx.w.assoc_like(imp_def, assoc_item)
                && crate::sig::assoc_ty_impl_inner_only(cx.ar, def_node(cx, imp_def), def_node(cx, assoc_def))
            {
                hit = true;
                return false;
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

    /// Whether `adt` implements `core::iter::Iterator`: iterating over `&'x mut Adt<...>` uses
    /// `impl<I: Iterator> Iterator for &mut I`, whose `Item` only carries `INNER` lifetimes (never `'x`).
    pub fn adt_implements_iter(&self, cx: &Cx<'_>, adt: u32) -> bool {
        self.def_flag_cached(adt, 8, || {
            let Some((iter_tr, _)) = self.well_known(cx).iter_trait else { return false };
            let mut hit = false;
            for_trait_adt_impls(cx, iter_tr, adt, |_| {
                hit = true;
                false
            });
            hit
        })
    }

    /// Whether `recv_ty` is `&'a mut T` (or a tuple of `&mut Ti`) implementing trait `tr` such that none of `tr`'s
    /// associated types carry the outer `&mut` lifetime(s) (`combine::Parser` for `&'a mut P` / `(A, B)` / `(&mut A, &mut B)`).
    pub fn trait_ref_mut_drops_outer_lt(&self, cx: &Cx<'_>, tr: u32, recv_ty: u32) -> bool {
        if !cx.tys.ok(recv_ty) {
            return false;
        }
        let re = cx.tys.ent(recv_ty);
        let arity: u8 = match re[0] {
            tk::REF_MUT => 0,
            tk::TUPLE => {
                let elems = cx.tys.list(re[1]);
                if elems.is_empty()
                    || elems.len() > 255
                    || !elems.iter().all(|&el| cx.tys.ok(el) && cx.tys.kind(el) == tk::REF_MUT)
                {
                    return false;
                }
                elems.len() as u8
            }
            _ => return false,
        };
        let cache_key = (tr, arity);
        if let Some(&hit) = self.trait_ref_drops_lt.lock().unwrap_or_else(|e| e.into_inner()).get(&cache_key) {
            return hit;
        }
        let res = (|| {
            let assoc_items = cx.w.trait_tys.get(&tr).filter(|ts| !ts.is_empty())?;
            let &seg = cx.w.tseg.get(tr as usize)?;
            if seg[0] >= seg[2] || (seg[2] as usize) > cx.w.tent.len() {
                return Some(false);
            }
            let collect_assocs = |imp_def: u32| -> Option<SmallU32> {
                let mut nodes = SmallU32::default();
                for &ai in assoc_items {
                    let ad = cx.w.assoc_like(imp_def, ai)?;
                    let an = def_node(cx, ad);
                    if an == u32::MAX {
                        return None;
                    }
                    nodes.push(an);
                }
                Some(nodes)
            };
            let ref_impls_ok = || {
                let mut saw_ref = false;
                for entry in &cx.w.tent[seg[0] as usize..seg[2] as usize] {
                    let imp = &cx.w.impls[entry[2] as usize];
                    if cx.tys.ok(imp.self_ty) && cx.tys.kind(imp.self_ty) == tk::REF_MUT {
                        saw_ref = true;
                        let Some(anodes) = collect_assocs(imp.def) else { return false };
                        if !crate::sig::trait_ref_impl_drops_lt(cx.ar, def_node(cx, imp.def), anodes.as_slice()) {
                            return false;
                        }
                    }
                }
                saw_ref
            };
            if arity == 0 {
                return Some(ref_impls_ok());
            }
            let mut saw_tuple = false;
            let mut needs_ref_check = false;
            for entry in &cx.w.tent[seg[0] as usize..seg[2] as usize] {
                let imp = &cx.w.impls[entry[2] as usize];
                if cx.tys.ok(imp.self_ty)
                    && cx.tys.kind(imp.self_ty) == tk::TUPLE
                    && cx.tys.list(cx.tys.ent(imp.self_ty)[1]).len() == arity as usize
                {
                    saw_tuple = true;
                    let Some(anodes) = collect_assocs(imp.def) else { return Some(false) };
                    match crate::sig::trait_tuple_impl_assoc_only(
                        cx.ar,
                        def_node(cx, imp.def),
                        anodes.as_slice(),
                        arity as usize,
                    ) {
                        Some(true) => {}
                        Some(false) => needs_ref_check = true,
                        None => return Some(false),
                    }
                }
            }
            Some(saw_tuple && (!needs_ref_check || ref_impls_ok()))
        })()
        .unwrap_or(false);
        self.trait_ref_drops_lt.lock().unwrap_or_else(|e| e.into_inner()).insert(cache_key, res);
        res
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

    /// Lock-free cached `sig::struct_disjoint_lt_fields` (bits 10..12 of `def_bits`).
    pub fn struct_disjoint_lt_fields(&self, cx: &Cx<'_>, adt: u32) -> bool {
        let Some(slot) = self.def_bits.get(adt as usize) else {
            return false;
        };
        let bits = (slot.load(Ordering::Relaxed) >> 10) & 3;
        if bits != 0 {
            return bits == 2;
        }
        let v = cx
            .f
            .fields
            .get(&adt)
            .is_some_and(|fs| crate::sig_adt::struct_disjoint_lt_fields(cx.ar, cx.w, fs, adt));
        slot.fetch_or((if v { 2u16 } else { 1u16 }) << 10, Ordering::Relaxed);
        v
    }

    /// Lazily indexes all `TYPE_ALIAS` defs whose lowered head is `tk::ADT(adt)` by `(alias_name_sym, adt)`.
    pub fn type_aliases_for_adt(&self, cx: &Cx<'_>, sym: u32, adt: u32) -> &[u32] {
        let map = self.type_alias_by_adt.get_or_init(|| {
            let mut m: FxMap<(u32, u32), Vec<u32>> = FxMap::default();
            for (d, info) in cx.w.defs.iter().enumerate() {
                if info.kind != concorde_resolve::consts::dk::TY_ALIAS {
                    continue;
                }
                let ty = cx.w.ty_of.get(d).copied().unwrap_or(0);
                if cx.tys.ok(ty) {
                    let e = cx.tys.ent(ty);
                    if e[0] == tk::ADT {
                        m.entry((info.name, e[1])).or_default().push(d as u32);
                    }
                }
            }
            m
        });
        map.get(&(sym, adt)).map_or(&[], Vec::as_slice)
    }
}

/// Whether type `t` (with enclosing ADT generic args in `env[..env_len]`) can carry any lifetime/region that a
/// `Drop` impl on `t` might observe. Region-free fields implementing `Drop` (e.g. `String`, `RawTable<usize>` inside
/// `IndexMap`) cannot access sibling borrowed references on drop.
fn carries_in_env(cx: &Cx<'_>, t: u32, env: &[&[u32]; 8], env_len: usize, depth: u32) -> bool {
    if depth >= 12 || !cx.tys.ok(t) {
        return true;
    }
    let e = cx.tys.ent(t);
    match e[0] {
        tk::PARAM => {
            if env_len == 0 {
                return true;
            }
            env[env_len - 1].get(e[1] as usize).copied().is_none_or(|s| {
                s & concorde_ty::consts::CONST_TAG == 0 && carries_in_env(cx, s, env, env_len - 1, depth + 1)
            })
        }
        tk::REF | tk::REF_MUT | tk::DYN | tk::CLOSURE | tk::ALIAS_OPAQUE | tk::ALIAS_PROJ | tk::ALIAS_INHERENT
        | tk::ALIAS_FREE | tk::INFER | tk::ERROR => true,
        tk::ARRAY | tk::SLICE | tk::PTR_CONST | tk::PTR_MUT => carries_in_env(cx, e[1], env, env_len, depth + 1),
        tk::TUPLE => cx.tys.list(e[1]).iter().any(|&x| carries_in_env(cx, x, env, env_len, depth + 1)),
        tk::ADT => {
            cx.tys.lifetimes.contains_key(&e[1])
                || cx.tys.list(e[2]).iter().any(|&a| {
                    a & concorde_ty::consts::CONST_TAG == 0 && carries_in_env(cx, a, env, env_len, depth + 1)
                })
        }
        _ => false,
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
