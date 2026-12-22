//! The walk from a typed body to its points (`ir.rs`): expressions in evaluation order with their adjustments,
//! places, borrows (loans), copies and moves, values carrying loans and the flow between them, scopes, control flow.
//!
//! The walk follows rustc's MIR building where it matters to borrow checking: two-phase borrows for autoref'd method
//! receivers and overloaded compound assignment, unreachable code left out, a block's locals dead at its end, the
//! return place and the parameters live to the end. Closure and async block bodies are not walked (their captures
//! are borrows and moves at the closure); a construct the walk does not follow gives up on the body (no errors).

use crate::Cx;
use crate::ir::*;
use crate::sig::{ALL, INNER, TOP};
use crate::tyq::Copyness;
use concorde_check::ast::k;
use concorde_check::typed::TypedBody;
use concorde_resolve::consts::dk;
use concorde_ty::consts::tk;
use concorde_ty::solve_cpu::World;
use concorde_ty::solve_cpu::goal::Clause;
use concorde_ty::solve_cpu::tcx::FxMap;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// Small inline-up-to-8 `u32` list (zero heap allocation for typical calls, blocks, match arms, patterns).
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

/// Inline loan source slots for a place (at most 2 per bucket; zero heap allocation).
#[derive(Clone, Copy)]
pub(crate) struct Slots {
    pub top: [u32; 2],
    pub n_top: u8,
    pub inner: [u32; 2],
    pub n_inner: u8,
}

impl Slots {
    #[inline]
    pub fn tops(&self) -> &[u32] {
        &self.top[..self.n_top as usize]
    }
    #[inline]
    pub fn inners(&self) -> &[u32] {
        &self.inner[..self.n_inner as usize]
    }
}

/// Lock-free per-build cache shared across all borrowck workers on the same `Tcx` snapshot.
///
/// Packs `carries` (bits `0..2`) and parameter-free `is_copy` (bits `2..4`) into `type_bits` (`AtomicU8` per type),
/// `self_ref` (bits `0..2`) and `#[rustc_promotable]` (bits `2..4`) into `def_bits` (`AtomicU8` per def), and
/// 64-stripe shared callee signatures `sigs`, cutting per-worker parsing and page faults across threads.
/// Summary of which captures/parameters of a closure body flow into its return value (`ret_val`).
#[derive(Clone, Default)]
pub struct ClosureSummary {
    /// Per capture index in `tb.closures[ci].caps`:
    /// - bit 0 (`1`): a borrow of the capture local inside the closure body reaches `ret_val`
    /// - bit 1 (`2`): the capture local's `TOP` slot reaches `ret_val`
    /// - bit 2 (`4`): the capture local's `INNER` slot reaches `ret_val`
    pub cap_mask: Vec<u8>,
    /// When the closure returns a split-bucket iterator adapter (`Filter`/`Map`/etc.) or a reference (`&T`/`&mut T`),
    /// per-capture mask reaching `ret_val.TOP` only.
    pub item_cap_mask: Vec<u8>,
    /// When the closure returns a reference (`&T`/`&mut T`), per-capture mask reaching `ret_val.INNER` only.
    pub ret_inner_cap_mask: Vec<u8>,
    /// Bitmask of non-capture closure parameter (`PARAM`) flows reaching `ret_val`:
    /// - bit 0 (`1`): a borrow of a parameter local reaches `ret_val`
    /// - bit 1 (`2`): a parameter's `TOP` slot reaches `ret_val`
    /// - bit 2 (`4`): a parameter's `INNER` slot reaches `ret_val`
    pub param_mask: u8,
    /// When `ret_split_future` is true, parameter mask reaching `ret_val.TOP` (`Future::Output`) only.
    pub item_param_mask: u8,
    /// True when every non-`NONE` value returned by this closure is a `VF_SPLIT_FUTURE` (`TOP` = `Output`,
    /// `INNER` = capture-only loans), e.g. `|item| async move { ... }` or `|item| async_fn(item, base)`.
    pub ret_split_future: bool,
    /// False if `build_closure` gave up (callers fall back conservatively to `ALL -> ALL`).
    pub known: bool,
}

struct PredIterAdts {
    /// Predicate/observer iterator adapters (`Filter<I, P>`, `TakeWhile<I, P>`, `SkipWhile<I, P>`, `Inspect<I, F>`)
    /// whose `Item` comes strictly from `I` (`TOP`) while the closure `P`/`F` lives in `INNER`.
    pred: [u32; 4],
    /// Mapping iterator adapters (`Map<I, F>`, `FilterMap<I, F>`, `FlatMap<I, F>`, `MapWhile<I, F>`)
    /// whose `Item` comes from `I` (if the closure param escapes) plus `F`'s return-value loans (`F.TOP`),
    /// while `F`'s non-escaping captures stay in `INNER`.
    map: [u32; 4],
    /// Transparent single-iterator wrappers (`Take<I>`, `Skip<I>`, `StepBy<I>`, `Enumerate<I>`, `Rev<I>`, `Fuse<I>`,
    /// `Peekable<I>`, `Cycle<I>`) that preserve `I`'s `TOP`/`INNER` split.
    wrap: [u32; 8],
    /// Reference-stripping adapters (`Cloned<I>`, `Copied<I>`) whose `Item = T` comes strictly from `I.INNER`
    /// while `I.TOP` (the outer `&` borrow) stays in `INNER`.
    deref_item: [u32; 2],
    /// `Iterator`/`Peekable` consumer methods (`&mut self`) whose return value reads only `Item` (`TOP`).
    mut_item_consumers: [u32; 12],
    /// `Iterator` consumer methods (by-value `self`) whose return value reads only `Item` (`TOP`).
    val_item_consumers: [u32; 12],
    /// `iter::zip` and `Iterator::zip` defs (for element-wise `for (a, b) in zip(...)` destructuring).
    zip_fns: [u32; 2],
    /// `alloc::vec::Vec::push`, `as_slice`, `as_mut_slice`, and `Vec` ADT def (for preserving ref-elem `TOP`/`INNER`).
    vec_push: u32,
    vec_as_slice: [u32; 2],
    vec_adt: u32,
    flat_map_adt: u32,
    option_map: u32,
    /// `alloc::slice::<impl [T]>::concat` and `join` (clone inner `T` out of `&[&[T]]` / `&[&str]`).
    slice_concat: [u32; 2],
    /// `core::pin::Pin::{as_ref, as_mut}` (reborrows `Pin<&[mut] T>` as `Pin<&[mut] T>` whose `Target` is `T`,
    /// never the outer pointer lifetime `'p` in `TOP`).
    pin_as_ref: [u32; 2],
    /// `core::future::future::Future::poll` def.
    future_poll: u32,
}

pub struct SharedCache {
    ents_ptr: usize,
    ents_len: usize,
    world_ptr: usize,
    defs_len: usize,
    ar_ptr: usize,
    boxed: u32,
    /// Per-type atomic bit-pairs: bits 0..2 = `carries`, 2..4 = `copy`, 4..6 = `is_multi_region_adt`.
    type_bits: Box<[AtomicU8]>,
    /// Per-def atomic bit-pairs: bits 0..2 = `self_ref`, 2..4 = `promotable`, 4..6 = `deref_inner_only`, 6..8 = `iter_inner_only`.
    def_bits: Box<[AtomicU8]>,
    sigs: [Mutex<FxMap<u32, Arc<crate::sig::Sig>>>; 64],
    all_drop_adts: OnceLock<FxMap<u32, ()>>,
    unsafe_cell: OnceLock<Option<u32>>,
    sym_promotable: OnceLock<Option<u32>>,
    pin_adt: OnceLock<Option<u32>>,
    use_cloned_trait: OnceLock<Option<u32>>,
    use_cloned_adts: OnceLock<FxMap<u32, ()>>,
    deref_trait: OnceLock<Option<(u32, u32)>>,
    iter_trait: OnceLock<Option<(u32, u32)>>,
    future_trait: OnceLock<Option<(u32, u32, [u32; 3])>>,
    pred_iter_adts: OnceLock<PredIterAdts>,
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
            unsafe_cell: OnceLock::new(),
            sym_promotable: OnceLock::new(),
            pin_adt: OnceLock::new(),
            use_cloned_trait: OnceLock::new(),
            use_cloned_adts: OnceLock::new(),
            deref_trait: OnceLock::new(),
            iter_trait: OnceLock::new(),
            future_trait: OnceLock::new(),
            pred_iter_adts: OnceLock::new(),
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
        // Small synthetic unit tests keep an isolated cache; full builds (`std` has 500k+ types) share lock-free.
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
    pub fn carries_cached(&self, cx: &Cx<'_>, t: u32, memo: &mut FxMap<u32, bool>) -> bool {
        let i = t as usize;
        let b = self.type_bits[i].load(Ordering::Relaxed) & 0b0011;
        if b != 0 {
            return b == 2;
        }
        let c = cx.tys.carries(t, memo);
        self.type_bits[i].fetch_or(1 + c as u8, Ordering::Relaxed);
        c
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
        let i = t as usize;
        let b = (self.type_bits[i].load(Ordering::Relaxed) >> 2) & 0b0011;
        if b != 0 {
            return b == 2;
        }
        if !memo.is_empty() {
            memo.clear();
        }
        let c = cx.tys.copy(t, &[], memo) == Copyness::Yes;
        self.type_bits[i].fetch_or((1 + c as u8) << 2, Ordering::Relaxed);
        c
    }

    #[inline]
    pub fn is_multi_region_adt_cached(&self, cx: &Cx<'_>, t: u32, memo: &mut FxMap<u32, bool>) -> bool {
        if !cx.tys.ok(t) {
            return false;
        }
        let i = t as usize;
        let b = (self.type_bits[i].load(Ordering::Relaxed) >> 4) & 0b0011;
        if b != 0 {
            return b == 2;
        }
        let e = cx.tys.ent(t);
        let m = if e[0] != tk::ADT {
            false
        } else {
            let n_lt = cx.tys.lifetimes.get(&e[1]).copied().unwrap_or(0);
            n_lt >= 2
                || (n_lt >= 1
                    && cx
                        .tys
                        .list(e[2])
                        .iter()
                        .any(|&a| a & concorde_ty::consts::CONST_TAG == 0 && self.carries_fast(cx, a, memo)))
        };
        self.type_bits[i].fetch_or((1 + m as u8) << 4, Ordering::Relaxed);
        m
    }

    #[inline]
    pub fn self_ref_cached(&self, cx: &Cx<'_>, d: u32) -> u8 {
        let i = d as usize;
        if i >= self.def_bits.len() {
            return crate::sig::self_ref_of(cx.ar, cx.w, d);
        }
        let b = self.def_bits[i].load(Ordering::Relaxed) & 0b0011;
        if b != 0 {
            return b - 1;
        }
        let sr = crate::sig::self_ref_of(cx.ar, cx.w, d).min(2);
        self.def_bits[i].fetch_or(sr + 1, Ordering::Relaxed);
        sr
    }

    #[inline]
    pub fn is_promotable_fn(&self, cx: &Cx<'_>, d: u32) -> bool {
        let i = d as usize;
        if i < self.def_bits.len() {
            let b = (self.def_bits[i].load(Ordering::Relaxed) >> 2) & 0b0011;
            if b != 0 {
                return b == 2;
            }
        }
        let p = self.sym_promotable(cx).is_some_and(|sym| {
            let node = cx.w.defs.get(i).map_or(u32::MAX, |x| x.node);
            node != u32::MAX && cx.ar.has_attr(node, sym)
        });
        if i < self.def_bits.len() {
            self.def_bits[i].fetch_or((1 + p as u8) << 2, Ordering::Relaxed);
        }
        p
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
    pub fn unsafe_cell(&self, cx: &Cx<'_>) -> Option<u32> {
        *self.unsafe_cell.get_or_init(|| cx.f.def("core::cell::UnsafeCell"))
    }

    #[inline]
    pub fn sym_promotable(&self, cx: &Cx<'_>) -> Option<u32> {
        *self
            .sym_promotable
            .get_or_init(|| cx.f.syms.iter().position(|s| s == "rustc_promotable").map(|i| i as u32))
    }

    #[inline]
    pub fn pin_adt(&self, cx: &Cx<'_>) -> Option<u32> {
        *self.pin_adt.get_or_init(|| cx.f.def("core::pin::Pin"))
    }

    #[inline]
    pub fn use_cloned_trait(&self, cx: &Cx<'_>) -> Option<u32> {
        *self.use_cloned_trait.get_or_init(|| cx.f.def("core::clone::UseCloned"))
    }

    #[inline]
    pub fn use_cloned_adts(&self, cx: &Cx<'_>) -> &FxMap<u32, ()> {
        self.use_cloned_adts.get_or_init(|| {
            let mut m = FxMap::default();
            let Some(tr) = self.use_cloned_trait(cx) else { return m };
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

    fn pred_iter_adts(&self, cx: &Cx<'_>) -> &PredIterAdts {
        self.pred_iter_adts.get_or_init(|| {
            let def = |p: &str| cx.f.def(p).unwrap_or(u32::MAX);
            let vec_adt = def("alloc::vec::Vec");
            let peekable_adt = def("core::iter::adapters::peekable::Peekable");
            let option_adt = def("core::option::Option");
            let pin_adt = def("core::pin::Pin");
            // Single pass over `cx.f.syms` for all 12 inherent method names, then a single pass over
            // `cx.w.impls` instead of 12 separate scans over the full crate graph's impl table.
            const NAMES: [&str; 12] = [
                "peek", "peek_mut", "next_if", "next_if_eq",
                "push", "as_slice", "as_mut_slice",
                "map", "concat", "join", "as_ref", "as_mut",
            ];
            let mut keys = [u32::MAX; 12];
            let mut left = NAMES.len();
            for (i, s) in cx.f.syms.iter().enumerate() {
                if let Some(pos) = NAMES.iter().position(|&n| n == s)
                    && keys[pos] == u32::MAX
                {
                    keys[pos] = concorde_ty::solve_cpu::world::NS_VALUE | (i as u32 & 0x7FFF_FFFF);
                    left -= 1;
                    if left == 0 {
                        break;
                    }
                }
            }
            let mut found = [u32::MAX; 12];
            let mut fill = |imp_def: u32, idxs: &[usize]| {
                for &idx in idxs {
                    if found[idx] == u32::MAX && keys[idx] != u32::MAX
                        && let Some(&m) = cx.w.assoc.get(&(imp_def, keys[idx]))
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
                    let adt = e[1];
                    if adt == peekable_adt {
                        fill(imp.def, &[0, 1, 2, 3]);
                    } else if adt == vec_adt {
                        fill(imp.def, &[4, 5, 6]);
                    } else if adt == option_adt {
                        fill(imp.def, &[7]);
                    } else if adt == pin_adt {
                        fill(imp.def, &[10, 11]);
                    }
                }
            }
            PredIterAdts {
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
            }
        })
    }

    #[inline]
    pub fn is_future_poll(&self, cx: &Cx<'_>, d: u32) -> bool {
        let p = self.pred_iter_adts(cx).future_poll;
        p != u32::MAX && d == p
    }

    #[inline]
    pub fn is_pin_as_ref(&self, cx: &Cx<'_>, d: u32) -> bool {
        d != u32::MAX && self.pred_iter_adts(cx).pin_as_ref.contains(&d)
    }

    #[inline]
    pub fn is_slice_concat(&self, cx: &Cx<'_>, d: u32) -> bool {
        d != u32::MAX && self.pred_iter_adts(cx).slice_concat.contains(&d)
    }

    /// For a `&[mut] self` method on `impl<P> OuterAdt<P>` returning `P::Assoc` (e.g. `UnificationTable::new_key -> S::Key`),
    /// checks whether concrete `recv_ty = OuterAdt<InnerAdt<Args...>>` has a trait impl on `InnerAdt` where `type Assoc = T_pos`
    /// selects a concrete arg `Args[pos]` containing no `&`/`&mut`/`dyn`/`closure`, while another arg of `InnerAdt` IS `&`/`&mut`.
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

    #[inline]
    pub fn is_option_map(&self, cx: &Cx<'_>, d: u32) -> bool {
        let m = self.pred_iter_adts(cx).option_map;
        m != u32::MAX && d == m
    }

    #[inline]
    pub fn is_zip_fn(&self, cx: &Cx<'_>, d: u32) -> bool {
        d != u32::MAX && self.pred_iter_adts(cx).zip_fns.contains(&d)
    }

    #[inline]
    pub fn is_vec_push(&self, cx: &Cx<'_>, d: u32) -> bool {
        let p = self.pred_iter_adts(cx).vec_push;
        p != u32::MAX && d == p
    }

    #[inline]
    pub fn is_vec_as_slice(&self, cx: &Cx<'_>, d: u32) -> bool {
        d != u32::MAX && self.pred_iter_adts(cx).vec_as_slice.contains(&d)
    }

    #[inline]
    pub fn is_vec_adt(&self, cx: &Cx<'_>, adt: u32) -> bool {
        let v = self.pred_iter_adts(cx).vec_adt;
        v != u32::MAX && adt == v
    }

    #[inline]
    pub fn is_flat_map_ty(&self, cx: &Cx<'_>, t: u32) -> bool {
        if !cx.tys.ok(t) {
            return false;
        }
        let e = cx.tys.ent(t);
        let fm = self.pred_iter_adts(cx).flat_map_adt;
        e[0] == tk::ADT && fm != u32::MAX && e[1] == fm
    }

    #[inline]
    pub fn is_deref_item_iter(&self, cx: &Cx<'_>, t: u32) -> bool {
        if !cx.tys.ok(t) {
            return false;
        }
        let e = cx.tys.ent(t);
        e[0] == tk::ADT && self.pred_iter_adts(cx).deref_item.contains(&e[1])
    }

    #[inline]
    pub fn is_mut_iter_item_consumer(&self, cx: &Cx<'_>, d: u32) -> bool {
        d != u32::MAX && self.pred_iter_adts(cx).mut_item_consumers.contains(&d)
    }

    #[inline]
    pub fn is_val_iter_item_consumer(&self, cx: &Cx<'_>, d: u32) -> bool {
        d != u32::MAX && self.pred_iter_adts(cx).val_item_consumers.contains(&d)
    }

    #[inline]
    pub fn is_iter_collect(&self, cx: &Cx<'_>, d: u32) -> bool {
        let c = self.pred_iter_adts(cx).val_item_consumers[0];
        c != u32::MAX && d == c
    }

    /// Whether `ty` is an ADT `Adt<F, ...>` (no lifetime params) implementing `Future` whose `type Output`
    /// only mentions `F` via `Output`/`Ok`/`Error` projections (e.g. `JoinAll<F>`, `TryJoinAll<F>` — never
    /// `SelectAll<F>` whose `Output` returns `Vec<F>`).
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
        let tr = *self.future_trait.get_or_init(|| {
            let fut = cx.f.def("core::future::future::Future")?;
            let out = cx.f.def("core::future::future::Future::Output")?;
            let mut syms = [u32::MAX; 3];
            for (i, s) in cx.f.syms.iter().enumerate() {
                match s.as_str() {
                    "Output" => syms[0] = i as u32,
                    "Ok" => syms[1] = i as u32,
                    "Error" => syms[2] = i as u32,
                    _ => {}
                }
            }
            Some((fut, out, syms))
        });
        let res = (|| {
            let (fut_tr, out_item, allowed) = tr?;
            let &seg = cx.w.tseg.get(fut_tr as usize)?;
            if seg[0] >= seg[2] || (seg[2] as usize) > cx.w.tent.len() {
                return Some(false);
            }
            let mut saw_impl = false;
            for entry in &cx.w.tent[seg[0] as usize..seg[2] as usize] {
                let imp = &cx.w.impls[entry[2] as usize];
                if let Some(&ie) = cx.tys.ents.get(imp.self_ty as usize)
                    && ie[0] == tk::ADT
                    && ie[1] == adt
                {
                    saw_impl = true;
                    let Some(assoc_def) = cx.w.assoc_like(imp.def, out_item) else { return Some(false) };
                    let impl_node = cx.w.defs.get(imp.def as usize).map_or(u32::MAX, |d| d.node);
                    let assoc_node = cx.w.defs.get(assoc_def as usize).map_or(u32::MAX, |d| d.node);
                    if !crate::sig::future_adt_output_only_assoc(cx.ar, impl_node, assoc_node, &allowed) {
                        return Some(false);
                    }
                }
            }
            Some(saw_impl)
        })()
        .unwrap_or(false);
        self.future_out_only_assoc.lock().unwrap_or_else(|e| e.into_inner()).insert(adt, res);
        res
    }

    /// Whether `impl Trait for Adt<'a, Rest...>` has an associated type (`Deref::Target` or `Iterator::Item`)
    /// that never mentions the leading borrow lifetime `'a`.
    fn assoc_ty_adt_inner_only(cx: &Cx<'_>, trait_and_assoc: Option<(u32, u32)>, adt: u32) -> bool {
        let Some((tr, assoc_item)) = trait_and_assoc else { return false };
        let Some(&seg) = cx.w.tseg.get(tr as usize) else { return false };
        if seg[0] >= seg[2] || (seg[2] as usize) > cx.w.tent.len() {
            return false;
        }
        for entry in &cx.w.tent[seg[0] as usize..seg[2] as usize] {
            let imp = &cx.w.impls[entry[2] as usize];
            if let Some(&e) = cx.tys.ents.get(imp.self_ty as usize)
                && e[0] == tk::ADT
                && e[1] == adt
                && let Some(assoc_def) = cx.w.assoc_like(imp.def, assoc_item)
            {
                let impl_node = cx.w.defs.get(imp.def as usize).map_or(u32::MAX, |d| d.node);
                let assoc_node = cx.w.defs.get(assoc_def as usize).map_or(u32::MAX, |d| d.node);
                if crate::sig::assoc_ty_impl_inner_only(cx.ar, impl_node, assoc_node) {
                    return true;
                }
            }
        }
        false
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

    /// Whether `impl Deref for Adt<'a, Rest...>` has a `Target` that never mentions `'a` (e.g. `Ref`, `MutexGuard`,
    /// `LockGuard`, `Builder<'a, 'll, 'tcx>`), so `*guard` exposes only `guard.INNER` while `t.TOP` keeps `guard` borrowed.
    pub fn deref_adt_inner_only(&self, cx: &Cx<'_>, adt: u32) -> bool {
        self.def_flag_cached(adt, 4, || {
            let tr = *self.deref_trait.get_or_init(|| {
                Some((cx.f.def("core::ops::deref::Deref")?, cx.f.def("core::ops::deref::Deref::Target")?))
            });
            Self::assoc_ty_adt_inner_only(cx, tr, adt)
        })
    }

    /// Whether `impl Iterator for Adt<'a, Rest...>` has an `Item` that never mentions `'a` (e.g. `Vec::Drain<'a, T>`),
    /// so iterating yields only `INNER` (`T`) without `'a` (`&mut vec`).
    pub fn iter_adt_inner_only(&self, cx: &Cx<'_>, adt: u32) -> bool {
        self.def_flag_cached(adt, 6, || {
            let tr = *self.iter_trait.get_or_init(|| {
                Some((
                    cx.f.def("core::iter::traits::iterator::Iterator")?,
                    cx.f.def("core::iter::traits::iterator::Iterator::Item")?,
                ))
            });
            Self::assoc_ty_adt_inner_only(cx, tr, adt)
        })
    }

    /// If `t` is a predicate/observer adapter (`Filter`/`TakeWhile`/`SkipWhile`/`Inspect`) returns
    /// `Some((I, false))`; if it is a mapping adapter (`Map`/`FilterMap`/`FlatMap`/`MapWhile`) returns
    /// `Some((I, true))`.
    #[inline]
    pub fn split_iter_inner(&self, cx: &Cx<'_>, t: u32) -> Option<(u32, bool)> {
        if !cx.tys.ok(t) {
            return None;
        }
        let e = cx.tys.ent(t);
        if e[0] != tk::ADT {
            return None;
        }
        let adts = self.pred_iter_adts(cx);
        if adts.pred.contains(&e[1]) {
            cx.tys.list(e[2]).first().copied().map(|i| (i, false))
        } else if adts.map.contains(&e[1]) {
            cx.tys.list(e[2]).first().copied().map(|i| (i, true))
        } else {
            None
        }
    }

    /// Whether `t` is a split-bucket iterator adapter (`Filter`/`TakeWhile`/`SkipWhile`/`Inspect`/
    /// `Map`/`FilterMap`/`FlatMap`/`MapWhile`/`Cloned`/`Copied`, possibly wrapped in transparent adapters like
    /// `Take`, `Skip`, `Enumerate`, `Rev`, `Fuse`, `Peekable`, `StepBy`, `Cycle`) whose `TOP` holds item loans
    /// and `INNER` holds non-item closure/iterator loans.
    pub fn is_split_iter_adapter(&self, cx: &Cx<'_>, mut t: u32) -> bool {
        let adts = self.pred_iter_adts(cx);
        for _ in 0..8 {
            if !cx.tys.ok(t) {
                return false;
            }
            let e = cx.tys.ent(t);
            if e[0] != tk::ADT {
                return false;
            }
            if adts.pred.contains(&e[1]) || adts.map.contains(&e[1]) || adts.deref_item.contains(&e[1]) {
                return true;
            }
            if adts.wrap.contains(&e[1]) {
                t = cx.tys.list(e[2]).first().copied().unwrap_or(0);
                continue;
            }
            return false;
        }
        false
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

/// An evaluated expression before it is consumed: a place, a value (its value id, or NONE when it carries no loans),
/// or nothing; with its type (0 when not known).
#[derive(Clone, Debug)]
pub enum OpK {
    P(Place),
    V(u32),
}

#[derive(Clone, Debug)]
pub struct Op {
    pub k: OpK,
    pub ty: u32,
    /// For a `Place` rooted at `Root::Temp`, the type of the temporary root (0 if none / local).
    pub root_ty: u32,
}

impl Op {
    pub fn none() -> Op {
        Op { k: OpK::V(NONE), ty: 0, root_ty: 0 }
    }
    pub fn val(v: u32, ty: u32) -> Op {
        Op { k: OpK::V(v), ty, root_ty: 0 }
    }
    pub fn place(p: Place, ty: u32) -> Op {
        Op { k: OpK::P(p), ty, root_ty: 0 }
    }
    pub fn place_root(p: Place, ty: u32, root_ty: u32) -> Op {
        Op { k: OpK::P(p), ty, root_ty }
    }
}

/// A loop or labeled block a `break` can leave.
pub(crate) struct Exit {
    pub label: u32,
    pub brk: u32,
    /// The `continue` target (NONE for a labeled block).
    pub cont: u32,
    /// The value `break v` flows into.
    pub val: u32,
    pub scope_depth: usize,
}

pub(crate) struct B<'a, 'c> {
    pub cx: &'c Cx<'a>,
    pub tb: &'c TypedBody,
    pub ir: &'c mut Ir,
    pub sigs: &'c mut crate::sig::Sigs,
    pub carry_memo: &'c mut FxMap<u32, bool>,
    pub copy_memo: &'c mut FxMap<u32, Copyness>,
    /// Shared lock-free per-build type/drop/sig cache (`type_bits`, `def_bits`, 64-stripe `sigs`, `all_drop_adts`).
    pub shared: &'c SharedCache,
    pub env: &'a [Clause],
    /// Whether this body is a function or method (temporary `E0515` applies; not `const`/`static` items).
    pub is_fn_body: bool,
    /// The current block (a block without predecessors once the code is unreachable).
    pub cur: u32,
    pub reachable: bool,
    /// Reusable per-body maps/stacks (`local_of`, `has_adj`, scopes, stmt temps, `exits`, `path_ix`, `pending`, `closures`).
    pub k: Keep,
    /// Initializer expression of the innermost enclosing `STMT_LET` (`NONE` when outside one), for temporary lifetime
    /// extension checks.
    pub let_init: u32,
    /// Target `scope_marks` index for `super let` bindings (`k::F_SUPER`): bindings and nested `super let`s hoist to
    /// the enclosing parent scope (`None` outside a `super let`).
    pub super_scope: Option<usize>,
    pub errors: Vec<crate::Error>,
    pub edition_2024: bool,
    /// The default binding mode while binding a pattern: 0 by value, 1 `ref`, 2 `ref mut`.
    pub dbm: u8,
    /// Tracks whether every non-`NONE` value merged into `ir.ret_val` had `VF_SPLIT_FUTURE`
    /// (`0` = none seen yet, `1` = all seen were `VF_SPLIT_FUTURE`, `2` = saw a non-split return).
    pub ret_split_future_state: u8,
    /// True if any value merged into `ir.ret_val` had `VF_SPLIT_FUTURE_ITER`.
    pub ret_has_split_future_iter: bool,
}

/// Why the walk gave up.
pub type Gave = &'static str;

/// Sound O(N) pre-check: returns `true` only when `tb` mathematically cannot emit any borrowck error:
/// - No closures, async/gen, `format_args!`, uninitialized `let`, `&mut` types/borrows, overloaded `Deref`/`Index`,
///   `Fn`/`FnMut` calls, `Adj::Unsize`, `ref`/`ref mut` bindings, or `&mut self` methods;
/// - Every `E_ASSIGN`/`E_ASSIGN_OP` targets a direct `mut` by-value local (never combined with borrows or non-`Copy`
///   locals);
/// - Every shared borrow (`&expr`, `&self` autoref, overloaded `PartialEq`/`PartialOrd`) neither escapes nor coexists
///   with assignments or non-`Copy` locals;
/// - Every non-`Copy` local (including generic `T` / `Option<T>` / `Vec<T>`) is referenced at most once in a loop-free,
///   borrow-free, assign-free body with zero consumed non-`Copy` projections (`E_FIELD`/`E_INDEX`/`U_DEREF`/destructure).
///
/// Skips IR construction and dataflow completely on trivial `Copy`, `&self` getter/predicate, and single-use generic
/// constructor/wrapper bodies.
pub fn is_trivial_clean(cx: &Cx<'_>, tb: &TypedBody, sc: &mut crate::Scratch) -> bool {
    let b = &tb.body;
    let n = b.len();
    if n < 2 || !tb.closures.is_empty() {
        return false;
    }
    let mut has_autoref_shared = false;
    if !tb.adj.is_empty() {
        for (&node, adjs) in &tb.adj {
            for a in adjs {
                match a {
                    concorde_check::cx::Adj::Borrow { mutable: false } => {
                        let p = b.parent.get(node as usize).copied().unwrap_or(concorde_check::ast::NONE);
                        if p == concorde_check::ast::NONE || b.kind[p as usize] != k::E_METHOD {
                            return false;
                        }
                        has_autoref_shared = true;
                    }
                    concorde_check::cx::Adj::Borrow { mutable: true }
                    | concorde_check::cx::Adj::Deref { overloaded: true }
                    | concorde_check::cx::Adj::Unsize => return false,
                    _ => {}
                }
            }
        }
    }
    if !tb.callee.is_empty() {
        for &(d, _) in tb.callee.values() {
            if d == cx.fn_calls[0] || d == cx.fn_calls[1] || d == cx.fn_calls[3] || d == cx.fn_calls[4] {
                return false;
            }
        }
    }
    let bad_ty = |t: u32| -> bool { matches!(cx.tys.kind(t), tk::REF_MUT | tk::CLOSURE) };
    if bad_ty(tb.ret) {
        return false;
    }
    SharedCache::ensure_slot(cx, &mut sc.shared);
    let shared: &SharedCache = sc.shared.as_deref().unwrap();
    let (carry_memo, copy_memo) = (&mut sc.carry, &mut sc.copy);
    let copy_ok = |t: u32, copy_memo: &mut FxMap<u32, Copyness>| -> bool {
        if t == 0 || !cx.tys.ok(t) {
            return true;
        }
        let e = cx.tys.ents[t as usize];
        if is_prim_copy_kind(e[0]) {
            true
        } else if matches!(e[0], tk::ADT | tk::TUPLE | tk::ARRAY) && e[3] & concorde_ty::consts::tf::HAS_PARAM == 0 {
            shared.copy_cached(cx, t, copy_memo)
        } else {
            false
        }
    };
    let no_carry = |t: u32, carry_memo: &mut FxMap<u32, bool>| -> bool {
        t == 0 || !shared.carries_fast(cx, t, carry_memo)
    };
    let is_scalar = |t: u32| -> bool { is_scalar_ty(cx, t) };
    let alias_root = |d: u32| -> u32 { alias_root_in(&b.alias, d) };
    let ty_of = |idx: usize| tb.ty.get(idx).copied().unwrap_or(0);
    let first_kid = |idx: u32| b.children(idx).find(|&c| b.kind[c as usize] != k::ATTR);
    let two_kids = |idx: u32| {
        let mut ch = b.children(idx).filter(|&c| b.kind[c as usize] != k::ATTR);
        (ch.next(), ch.next())
    };
    let is_mut_local_lhs = |lhs: u32| -> bool {
        if b.kind[lhs as usize] != k::E_PATH {
            return false;
        }
        let r = b.res[lhs as usize];
        if concorde_resolve::consts::res::class(r) != concorde_resolve::consts::res::LOCAL {
            return false;
        }
        is_mut_binding(b, alias_root(concorde_resolve::consts::res::payload(r)))
    };
    let is_place_base = |mut cur: u32| -> bool {
        for _ in 0..4 {
            let p = b.parent[cur as usize];
            if p == concorde_check::ast::NONE {
                return false;
            }
            match b.kind[p as usize] {
                k::E_PAREN if tb.adj.is_empty() || !tb.adj.contains_key(&cur) => cur = p,
                k::E_FIELD | k::E_TUPLE_FIELD | k::E_INDEX | k::E_MATCH => return first_kid(p) == Some(cur),
                k::E_LET => return two_kids(p).1 == Some(cur),
                k::E_UNARY if b.flags[p as usize] & 3 == k::U_DEREF => return true,
                _ => return false,
            }
        }
        false
    };
    let mut has_shared_ref = false;
    let mut has_assign = false;
    let mut has_loop = false;
    let mut has_non_copy_local = false;
    let mut non_copy_locals = [0u32; 8];
    let mut n_non_copy_locals = 0usize;
    let mut has_carry_escape = !no_carry(tb.ret, carry_memo);
    for i in 0..n {
        let kd = b.kind[i];
        let fl = b.flags[i];
        let t = ty_of(i);
        if t != 0 && bad_ty(t) {
            return false;
        }
        let pt = tb.pexp.get(i).copied().unwrap_or(0);
        if pt != 0 && pt != t && bad_ty(pt) {
            return false;
        }
        match kd {
            k::E_FORMAT_ARGS | k::E_CLOSURE => return false,
            k::E_PATH | k::E_FIELD_INIT if kd == k::E_PATH || b.size[i] == 1 => {
                let r = b.res[i];
                if concorde_resolve::consts::res::class(r) == concorde_resolve::consts::res::LOCAL {
                    let d = alias_root(concorde_resolve::consts::res::payload(r));
                    let mut lt = ty_of(d as usize);
                    if lt == 0 {
                        lt = tb.pexp.get(d as usize).copied().unwrap_or(0);
                    }
                    if (lt != 0 && !copy_ok(lt, copy_memo)) || (t != 0 && t != lt && !copy_ok(t, copy_memo)) {
                        has_non_copy_local = true;
                        if non_copy_locals[..n_non_copy_locals].contains(&d)
                            || n_non_copy_locals >= non_copy_locals.len()
                        {
                            return false;
                        }
                        non_copy_locals[n_non_copy_locals] = d;
                        n_non_copy_locals += 1;
                    }
                }
            }
            k::E_FIELD | k::E_TUPLE_FIELD => {
                if t != 0 && !copy_ok(t, copy_memo) && !is_place_base(i as u32) {
                    return false;
                }
            }
            k::E_STRUCT => {
                if fl & k::F_HAS_BASE != 0 && t != 0 && !copy_ok(t, copy_memo) {
                    return false;
                }
            }
            k::E_BINARY => {
                let opk = fl & k::F_OP_MASK;
                if (k::B_EQ..=k::B_GE).contains(&opk) {
                    let (Some(lhs), Some(rhs)) = two_kids(i as u32) else { return false };
                    if tb.callee.contains_key(&(i as u32)) || !is_scalar(ty_of(lhs as usize)) || !is_scalar(ty_of(rhs as usize)) {
                        has_autoref_shared = true;
                    }
                }
            }
            k::E_ASSIGN => {
                let Some(lhs) = first_kid(i as u32) else { return false };
                if !is_mut_local_lhs(lhs) {
                    return false;
                }
                has_assign = true;
            }
            k::E_ASSIGN_OP => {
                if tb.callee.contains_key(&(i as u32)) {
                    return false;
                }
                let (Some(lhs), Some(rhs)) = two_kids(i as u32) else { return false };
                if !is_scalar(ty_of(lhs as usize)) || !is_scalar(ty_of(rhs as usize)) || !is_mut_local_lhs(lhs) {
                    return false;
                }
                has_assign = true;
            }
            k::E_REF => {
                if fl & k::F_REF_MUT != 0 {
                    return false;
                }
                if fl & k::F_REF_RAW == 0 {
                    has_shared_ref = true;
                }
            }
            k::E_INDEX => {
                if tb.callee.contains_key(&(i as u32)) {
                    return false;
                }
                let Some(c) = first_kid(i as u32) else { return false };
                let mut ct = ty_of(c as usize);
                if cx.tys.kind(ct) == tk::REF {
                    ct = cx.tys.pointee(ct).unwrap_or(0);
                }
                if !matches!(cx.tys.kind(ct), tk::ARRAY | tk::SLICE)
                    || (t != 0 && !copy_ok(t, copy_memo) && !is_place_base(i as u32))
                {
                    return false;
                }
            }
            k::E_METHOD => {
                // Allow a method call only when it cannot take `&mut self` and its return type carries no loans
                // (so any shared autoref borrow dies immediately at the call and cannot conflict or escape).
                if t == 0 || !no_carry(t, carry_memo) {
                    return false;
                }
                let Some(&(d, ref args)) = tb.callee.get(&(i as u32)) else { return false };
                let sr = shared.self_ref_cached(cx, d);
                if sr == 2 || (sr == 0 && args.first().is_some_and(|&a| cx.tys.kind(a) == tk::REF_MUT)) {
                    return false;
                }
                if sr == 1 || args.first().is_some_and(|&a| cx.tys.kind(a) == tk::REF) {
                    has_autoref_shared = true;
                } else if let Some(c) = first_kid(i as u32)
                    && matches!(cx.tys.kind(ty_of(c as usize)), tk::STR | tk::SLICE | tk::DYN)
                {
                    has_autoref_shared = true;
                }
            }
            k::E_UNARY if fl & 3 == k::U_DEREF => {
                // Allow only builtin deref of `&T` / `*const T` / `*mut T` (never overloaded `Deref`, `&mut`, or `Box`).
                let Some(c) = first_kid(i as u32) else { return false };
                if !matches!(cx.tys.kind(ty_of(c as usize)), tk::REF | tk::PTR_CONST | tk::PTR_MUT)
                    || (t != 0 && !copy_ok(t, copy_memo) && !is_place_base(i as u32))
                {
                    return false;
                }
            }
            k::E_BLOCK | k::E_IF | k::E_MATCH | k::E_LOOP | k::E_WHILE | k::E_FOR => {
                if kd == k::E_BLOCK && fl & (k::F_ASYNC | k::F_GEN) != 0 {
                    return false;
                }
                if matches!(kd, k::E_LOOP | k::E_WHILE | k::E_FOR) {
                    has_loop = true;
                }
                if t != 0 && !no_carry(t, carry_memo) {
                    has_carry_escape = true;
                }
            }
            k::STMT_LET if fl & k::F_LET_INIT == 0 => return false,
            k::PAT_IDENT | k::PAT_FIELD => {
                let is_bind = (kd == k::PAT_IDENT || b.size[i] == 1)
                    && b.res.get(i).is_some_and(|&r| r == 0 || concorde_resolve::consts::res::class(r) == concorde_resolve::consts::res::LOCAL);
                if !is_bind {
                    continue;
                }
                if fl & k::F_PAT_REF != 0 || matches!(tb.bm.get(i).copied(), Some(1 | 2)) {
                    return false;
                }
                let p = b.parent[i];
                if p != concorde_check::ast::NONE && b.kind[p as usize] != k::PARAM {
                    if (t != 0 && !no_carry(t, carry_memo)) || (pt != 0 && !no_carry(pt, carry_memo)) {
                        has_carry_escape = true;
                    }
                }
                if (t != 0 && !copy_ok(t, copy_memo)) || (pt != 0 && pt != t && !copy_ok(pt, copy_memo)) {
                    has_non_copy_local = true;
                    if fl & k::F_HAS_SUB != 0
                        || p == concorde_check::ast::NONE
                        || !matches!(b.kind[p as usize], k::PARAM | k::STMT_LET)
                    {
                        return false;
                    }
                }
            }
            k::SELF_PARAM => {
                if t != 0 && !copy_ok(t, copy_memo) {
                    has_non_copy_local = true;
                }
            }
            _ => {}
        }
        if (has_shared_ref && has_carry_escape)
            || ((has_shared_ref || has_autoref_shared) && (has_assign || has_non_copy_local))
            || (has_non_copy_local && (has_loop || has_assign))
        {
            return false;
        }
    }
    true
}

pub fn build(cx: &Cx<'_>, tb: &TypedBody, sc: &mut crate::Scratch) -> Result<Vec<crate::Error>, Gave> {
    build_with(cx, tb, sc, None)
}

/// Builds the borrowck IR for closure / `async` / `gen` block `ci` inside `tb.closures`.
pub fn build_closure(
    cx: &Cx<'_>,
    tb: &TypedBody,
    ci: usize,
    sc: &mut crate::Scratch,
) -> Result<Vec<crate::Error>, Gave> {
    build_with(cx, tb, sc, Some(ci))
}

fn build_with(
    cx: &Cx<'_>,
    tb: &TypedBody,
    sc: &mut crate::Scratch,
    closure: Option<usize>,
) -> Result<Vec<crate::Error>, Gave> {
    sc.ir.clear();
    SharedCache::ensure_slot(cx, &mut sc.shared);
    let shared: &SharedCache = sc.shared.as_deref().unwrap();
    let env: &[Clause] = match cx.w.env_of.get(&tb.def) {
        Some(&i) => cx.w.envs.get(i as usize).map_or(&[], |v| v.as_slice()),
        None => &[],
    };
    let krate = cx.f.krate.get(tb.def as usize).copied().unwrap_or(0);
    let edition_2024 = cx.f.crate_edition.get(krate as usize).is_some_and(|&e| e >= 2024);
    let is_fn_body = matches!(cx.w.kind(tb.def), dk::FN | dk::ASSOC_FN);
    // (The `carries` memo holds across bodies: it does not depend on the param env.)
    if !sc.copy.is_empty() {
        sc.copy.clear();
    }
    let mut keep = std::mem::take(&mut sc.keep);
    let body_len = tb.body.len();
    if keep.local_of.len() < body_len {
        keep.local_of.resize(body_len, NONE);
    }
    keep.local_dirty.clear();
    keep.scope_locals.clear();
    keep.scope_marks.clear();
    keep.stmt_temps.clear();
    keep.stmt_marks.clear();
    keep.exits.clear();
    keep.pending.clear();
    keep.val_flags.clear();
    keep.tuple_inner_only_vals.clear();
    keep.temp_ref_vals.clear();
    keep.split_fut_refs.clear();
    if !tb.adj.is_empty() {
        if keep.has_adj.len() < body_len {
            keep.has_adj.resize(body_len, false);
        }
        for &n in tb.adj.keys() {
            if let Some(x) = keep.has_adj.get_mut(n as usize) {
                *x = true;
            }
        }
    }
    if !keep.path_ix.is_empty() {
        keep.path_ix.clear();
    }
    if !keep.closures.is_empty() {
        keep.closures.clear();
    }
    if !tb.closures.is_empty() {
        keep.closures.extend(tb.closures.iter().enumerate().map(|(i, c)| (c.node, i)));
    }
    let mut b = B {
        cx,
        tb,
        ir: &mut sc.ir,
        sigs: &mut sc.sigs,
        carry_memo: &mut sc.carry,
        copy_memo: &mut sc.copy,
        shared,
        env,
        is_fn_body,
        cur: 0,
        reachable: true,
        k: keep,
        let_init: NONE,
        super_scope: None,
        errors: vec![],
        edition_2024,
        dbm: 0,
        ret_split_future_state: 0,
        ret_has_split_future_iter: false,
    };
    let r = match closure {
        Some(ci) => {
            let res = b.closure_body(ci);
            if res.is_ok() && ci < b.k.closure_summaries.len() {
                b.k.closure_summaries[ci] = summarize_closure(&b, ci);
            }
            res
        }
        None => b.body(),
    };
    let errors = std::mem::take(&mut b.errors);
    for &n in &b.k.local_dirty {
        b.k.local_of[n as usize] = NONE;
    }
    b.k.local_dirty.clear();
    if !tb.adj.is_empty() {
        for &n in tb.adj.keys() {
            if let Some(x) = b.k.has_adj.get_mut(n as usize) {
                *x = false;
            }
        }
    }
    sc.keep = b.k;
    r.map(|_| errors)
}

/// Computes which captures and parameters of closure `ci` can flow into its `ret_val` via reverse-BFS over `ir.edges`.
fn summarize_closure(b: &B<'_, '_>, ci: usize) -> ClosureSummary {
    let cl = &b.tb.closures[ci];
    let n_caps = cl.caps.len();
    let rv = b.ir.ret_val;
    let n_slots = (b.ir.n_vals as usize) * 2;
    if rv == NONE || n_slots == 0 {
        return ClosureSummary {
            cap_mask: vec![0; n_caps],
            item_cap_mask: vec![],
            ret_inner_cap_mask: vec![],
            param_mask: 0,
            item_param_mask: 0,
            ret_split_future: false,
            known: true,
        };
    }
    // Build reverse adjacency CSR (`to -> from`) over `b.ir.edges`.
    let mut rev_off = vec![0u32; n_slots + 1];
    for &(from, to) in &b.ir.edges {
        if (from as usize) < n_slots && (to as usize) < n_slots {
            rev_off[to as usize + 1] += 1;
        }
    }
    for i in 0..n_slots {
        rev_off[i + 1] += rev_off[i];
    }
    let mut rev_data = vec![0u32; rev_off[n_slots] as usize];
    let mut cur = rev_off[..n_slots].to_vec();
    for &(from, to) in &b.ir.edges {
        if (from as usize) < n_slots && (to as usize) < n_slots {
            let p = cur[to as usize] as usize;
            rev_data[p] = from;
            cur[to as usize] += 1;
        }
    }
    let mut reach = vec![false; n_slots];
    let mut stack = Vec::with_capacity(16);
    let mut local_loan_reaches = vec![false; b.ir.locals.len()];
    let mut run_bfs = |seeds: &[u32], reach: &mut [bool], local_loan: &mut [bool], mut param_own: Option<&mut [bool]>| {
        reach.fill(false);
        stack.clear();
        for &s in seeds {
            if (s as usize) < n_slots && !reach[s as usize] {
                reach[s as usize] = true;
                stack.push(s);
            }
        }
        while let Some(s) = stack.pop() {
            for &pred in &rev_data[rev_off[s as usize] as usize..rev_off[s as usize + 1] as usize] {
                if !reach[pred as usize] {
                    reach[pred as usize] = true;
                    stack.push(pred);
                }
            }
        }
        local_loan.fill(false);
        if let Some(po) = param_own.as_deref_mut() {
            po.fill(false);
        }
        for l in &b.ir.loans {
            if (l.slot as usize) < n_slots
                && reach[l.slot as usize]
                && let place = &b.ir.places[l.place as usize]
                && let Root::Local(loc) = place.root
                && (loc as usize) < local_loan.len()
            {
                local_loan[loc as usize] = true;
                if let Some(po) = param_own.as_deref_mut()
                    && !matches!(place.projs.first(), Some(Proj::Deref(Ptr::Shared)))
                {
                    po[loc as usize] = true;
                }
            }
        }
    };
    let collect_caps = |reach: &[bool], local_loan: &[bool]| -> Vec<u8> {
        let mut out = vec![0u8; n_caps];
        for (k, cap) in cl.caps.iter().enumerate() {
            let li = b.k.local_of.get(b.alias_root(cap.var) as usize).copied().unwrap_or(NONE);
            let Some(loc) = b.ir.locals.get(li as usize) else { continue };
            let mut m = u8::from(local_loan[li as usize]);
            if loc.val != NONE {
                if (Ir::slot(loc.val, TOP) as usize) < n_slots && reach[Ir::slot(loc.val, TOP) as usize] {
                    m |= 2;
                }
                if (Ir::slot(loc.val, INNER) as usize) < n_slots && reach[Ir::slot(loc.val, INNER) as usize] {
                    m |= 4;
                }
            }
            out[k] = m;
        }
        out
    };
    let collect_params = |reach: &[bool], param_own: &[bool]| -> u8 {
        let mut pm = 0u8;
        for (li, loc) in b.ir.locals.iter().enumerate() {
            if !loc.param {
                continue;
            }
            if param_own[li] {
                pm |= 1;
            }
            if loc.val != NONE {
                if (Ir::slot(loc.val, TOP) as usize) < n_slots && reach[Ir::slot(loc.val, TOP) as usize] {
                    pm |= 2;
                }
                if (Ir::slot(loc.val, INNER) as usize) < n_slots && reach[Ir::slot(loc.val, INNER) as usize] {
                    pm |= 4;
                }
            }
        }
        pm
    };
    // For parameters, reborrows through a leading shared reference (`&*param` / `&**param`) do not borrow
    // the parameter's own stack slot; their lifetimes are tracked through `param.TOP` / `param.INNER`.
    let mut param_own_loan_reaches = vec![false; b.ir.locals.len()];
    run_bfs(
        &[Ir::slot(rv, TOP), Ir::slot(rv, INNER)],
        &mut reach,
        &mut local_loan_reaches,
        Some(&mut param_own_loan_reaches),
    );
    let param_mask = collect_params(&reach, &param_own_loan_reaches);
    let cap_mask = if n_caps > 0 { collect_caps(&reach, &local_loan_reaches) } else { vec![] };
    let ret_is_ref = matches!(b.cx.tys.kind(cl.ret), tk::REF | tk::REF_MUT);
    let ret_split_future = b.ret_split_future_state == 1;
    let need_top_bfs = ret_split_future
        || (n_caps > 0 && (ret_is_ref || (b.shared.is_split_iter_adapter(b.cx, cl.ret) && !b.ret_has_split_future_iter)));
    let (item_cap_mask, item_param_mask) = if need_top_bfs {
        run_bfs(
            &[Ir::slot(rv, TOP)],
            &mut reach,
            &mut local_loan_reaches,
            ret_split_future.then_some(&mut param_own_loan_reaches),
        );
        let icm = if n_caps > 0 { collect_caps(&reach, &local_loan_reaches) } else { vec![] };
        let ipm = if ret_split_future { collect_params(&reach, &param_own_loan_reaches) } else { param_mask };
        (icm, ipm)
    } else {
        (vec![], param_mask)
    };
    let ret_inner_cap_mask = if n_caps > 0 && ret_is_ref {
        run_bfs(&[Ir::slot(rv, INNER)], &mut reach, &mut local_loan_reaches, None);
        collect_caps(&reach, &local_loan_reaches)
    } else {
        vec![]
    };
    ClosureSummary {
        cap_mask,
        item_cap_mask,
        ret_inner_cap_mask,
        param_mask,
        item_param_mask,
        ret_split_future,
        known: true,
    }
}

/// Bitflags for `Keep::val_flags[v]` (O(1) per-value metadata without linear scans).
pub(crate) const VF_REF_ONLY_TOP: u8 = 1 << 0;
pub(crate) const VF_SUMMARIZED: u8 = 1 << 1;
pub(crate) const VF_SPLIT_ITER: u8 = 1 << 2;
pub(crate) const VF_SPLIT_OUT: u8 = 1 << 3;
pub(crate) const VF_SPLIT_FUTURE: u8 = 1 << 4;
/// Iterator or collection (`Map`, `Take`, `Filter`, `Vec`, `[Fut; N]`) whose elements are split futures:
/// `TOP` holds `Future::Output` loans only, `INNER` holds all future capture + iterator loans.
pub(crate) const VF_SPLIT_FUTURE_ITER: u8 = 1 << 5;

/// The walk's maps, kept from body to body (cleared, their memory reused).
#[derive(Default)]
pub struct Keep {
    pub scope_locals: Vec<u32>,
    pub scope_marks: Vec<usize>,
    pub stmt_temps: Vec<u32>,
    pub stmt_marks: Vec<usize>,
    pub(crate) exits: Vec<Exit>,
    pub pending: Vec<(u32, u32)>,
    pub local_of: Vec<u32>,
    pub local_dirty: Vec<u32>,
    pub has_adj: Vec<bool>,
    pub path_ix: FxMap<Place, u32>,
    pub closures: FxMap<u32, usize>,
    pub closure_summaries: Vec<ClosureSummary>,
    /// Per-value bitflags (`VF_REF_ONLY_TOP`, `VF_SUMMARIZED`, `VF_SPLIT_ITER`, `VF_SPLIT_OUT`, `VF_SPLIT_FUTURE`).
    pub val_flags: Vec<u8>,
    /// Tuple values `(val, inner_only_mask)` from `Sig::tuple_inner_only_mask`.
    pub tuple_inner_only_vals: Vec<(u32, u8)>,
    /// `(ref_val, temp_adt_val)` for `&[mut] temp` borrowing a multi-region ADT temporary (e.g. `let selcx = &mut SelectionContext::new(&infcx)`).
    pub temp_ref_vals: Vec<(u32, u32)>,
    /// `(ref_or_pin_val, orig_split_fut_val)` for `&mut fut` / `Pin::new_unchecked(&mut fut)` / `pin_fut.as_mut()`
    /// borrowing a `VF_SPLIT_FUTURE` so `.await` / `Future::poll` releases both `'pin` and capture loans while
    /// keeping `orig_split_fut_val.TOP` (`Output` loans).
    pub split_fut_refs: Vec<(u32, u32)>,
}

/// Controls how `borrow_expr_mode` flows the borrowed place's existing loans into the reference's `INNER` slot.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum BorrowRead {
    /// Standard borrow: flow both `TOP` and `INNER` of the borrowed place into `t.INNER`.
    All,
    /// `&self`/`&mut self` or `&Adt`/`&mut Adt` whose callee/deref never reads `'a` (`TOP`): flow only `INNER`.
    InnerOnly,
    /// `&mut self` iterator consumer on a split-bucket iterator (`TOP` = item, `INNER` = iterator-only): flow only `TOP`.
    TopOnly,
    /// `&mut closure` coerced to `&mut dyn Fn*` / `&mut impl Fn*`: flow `v.ALL -> t.INNER` and `t.INNER -> v.INNER`
    /// (never polluting `v.TOP` return-value loans with `v.INNER` captures).
    ClosureRef,
    /// `&mut` capture in a closure (`v.ALL -> r.INNER` is strictly one-way): flow `v.ALL -> t.INNER` without
    /// the self-pollution write-back `t.INNER -> v.ALL`.
    NoWriteBack,
    /// `&mut` argument never read as a flow source by the callee: omit `v -> t.INNER` (preventing
    /// `v.TOP -> t.INNER -> v.INNER` self-pollution) while keeping `t.INNER -> v` write-back.
    WriteOnly,
}

/// Maps a multi-region struct field bucket mask (from `sig::struct_field_buckets`) and remaining projections
/// after the field to `(top, inner)` loan slots for `(t, i)`.
fn field_mask_slots(mask: u8, t: u32, i: u32, tail: &[Proj]) -> Option<Slots> {
    let is_deref = |x: &Proj| matches!(x, Proj::Deref(Ptr::Shared | Ptr::Mut | Ptr::Raw { .. }));
    let has_deref = tail.iter().any(is_deref);
    let first_deref = tail.first().is_some_and(is_deref);
    match mask {
        1 => Some(Slots { top: [t, 0], n_top: 1, inner: [t, 0], n_inner: 1 }),
        2 => Some(Slots { top: [i, 0], n_top: 1, inner: [i, 0], n_inner: 1 }),
        m if m & 4 != 0 && !has_deref => Some(Slots { top: [t, 0], n_top: 1, inner: [i, 0], n_inner: 1 }),
        m if m & 4 != 0 && first_deref => Some(Slots { top: [i, 0], n_top: 1, inner: [i, 0], n_inner: 1 }),
        m if m & 16 != 0 && !has_deref => Some(Slots { top: [i, 0], n_top: 1, inner: [t, 0], n_inner: 1 }),
        m if m & 16 != 0 && first_deref => Some(Slots { top: [t, 0], n_top: 1, inner: [t, 0], n_inner: 1 }),
        _ => None,
    }
}

/// Whether type `t` syntactically contains a `&` / `&mut` / `dyn` / closure component (at the type-expression
/// level, without expanding ADT field definitions). Used with `Sig::self_ref_in_ref_only` and `assoc_ty_param_drops_refs`.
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

impl B<'_, '_> {
    // ---- blocks and points

    pub fn new_block(&mut self) -> u32 {
        let pts = self.ir.spare_pts.pop().unwrap_or_default();
        let succ = self.ir.spare_succ.pop().unwrap_or_default();
        self.ir.blocks.push(pts);
        self.ir.succ.push(succ);
        (self.ir.blocks.len() - 1) as u32
    }

    pub fn pt(&mut self, op: u8, a: u32, b: u32, node: u32) {
        match op {
            op::MOVE | op::DECL => self.ir.n_moves += 1,
            op::ASSIGN if !self.ir.locals[a as usize].mutable => self.ir.n_assigns += 1,
            _ => {}
        }
        let c = self.cur as usize;
        self.ir.blocks[c].push(Pt { op, a, b, node });
    }

    /// An edge from the current block to `to` (none from unreachable code).
    pub fn goto(&mut self, to: u32) {
        if self.reachable {
            let c = self.cur as usize;
            if !self.ir.succ[c].contains(&to) {
                self.ir.succ[c].push(to);
            }
        }
    }

    /// Continues in `b` (reachable).
    pub fn enter(&mut self, b: u32) {
        self.cur = b;
        self.reachable = true;
    }

    /// The code from here on is unreachable: its points go to a block nothing jumps to.
    pub fn unreachable(&mut self) {
        let b = self.new_block();
        self.cur = b;
        self.reachable = false;
    }

    /// Jumps to `to` and goes on in a fresh block reachable from `to`'s other predecessors only.
    pub fn jump(&mut self, to: u32) {
        self.goto(to);
        self.unreachable();
    }

    // ---- values

    pub fn new_val(&mut self) -> u32 {
        self.ir.n_vals += 1;
        self.ir.n_vals - 1
    }

    /// A value for a result of type `t`, if `t` can carry loans.
    pub fn val_for(&mut self, t: u32) -> u32 {
        if self.carries(t) { self.new_val() } else { NONE }
    }

    #[inline]
    pub fn carries(&mut self, t: u32) -> bool {
        self.shared.carries_fast(self.cx, t, self.carry_memo)
    }

    #[inline]
    pub fn is_copy(&mut self, t: u32) -> bool {
        if !self.cx.tys.ok(t) {
            return true;
        }
        let e = self.cx.tys.ents[t as usize];
        if is_prim_copy_kind(e[0]) {
            return true;
        }
        if matches!(e[0], tk::REF_MUT | tk::STR | tk::SLICE | tk::DYN | tk::FOREIGN) {
            return false;
        }
        // A type without parameters is `Copy` or not whatever the param env.
        if e[3] & concorde_ty::consts::tf::HAS_PARAM == 0 {
            return self.shared.copy_cached(self.cx, t, self.copy_memo);
        }
        self.cx.tys.copy(t, self.env, self.copy_memo) == Copyness::Yes
    }

    /// Loans in slot `from` flow into slot `to`.
    pub fn edge(&mut self, from: u32, to: u32) {
        if from != to {
            self.ir.edges.push((from, to));
        }
    }

    /// Every loan value `src` holds (bucket `sb`: TOP, INNER or ALL) flows into value `dst`'s bucket `db`.
    pub fn flow(&mut self, src: u32, sb: u8, dst: u32, db: u8) {
        push_flow(&mut self.ir.edges, src, sb, dst, db);
    }

    /// `src`'s loans into `dst`, bucket for bucket.
    pub fn flow_same(&mut self, src: u32, dst: u32) {
        self.flow(src, TOP, dst, TOP);
        self.flow(src, INNER, dst, INNER);
    }

    pub fn use_val(&mut self, v: u32, node: u32) {
        if v != NONE {
            self.pt(op::USE, v, 0, node);
        }
    }

    pub fn def_val(&mut self, v: u32, node: u32) {
        if v != NONE {
            self.pt(op::DEF, v, 0, node);
        }
    }

    // ---- locals, places, paths

    /// The local of binding node `node` (declared on first sight).
    pub fn local(&mut self, node: u32) -> u32 {
        let node = self.alias_root(node);
        if let Some(&l) = self.k.local_of.get(node as usize)
            && l != NONE
        {
            return l;
        }
        let ty = self.tb.ty.get(node as usize).copied().unwrap_or(0);
        let mutable = is_mut_binding(&self.tb.body, node);
        self.add_local(node, ty, mutable, false)
    }

    pub fn add_local(&mut self, node: u32, ty: u32, mutable: bool, param: bool) -> u32 {
        let val = self.val_for(ty);
        let l = self.ir.locals.len() as u32;
        let path = self.ir.paths.len() as u32;
        self.ir.paths.push(Place::local(l));
        self.ir.locals.push(Local { node, mutable, val, path, ty, param, moved: false, temp: TempKind::None });
        if (node as usize) < self.k.local_of.len() {
            if self.k.local_of[node as usize] == NONE {
                self.k.local_dirty.push(node);
            }
            self.k.local_of[node as usize] = l;
        }
        l
    }

    /// Temporary local for a non-promoted rvalue borrow (no value/move-path overhead).
    pub fn add_temp_local(&mut self, ty: u32, temp: TempKind) -> u32 {
        let l = self.ir.locals.len() as u32;
        self.ir.locals.push(Local { node: NONE, mutable: true, val: NONE, path: NONE, ty, param: false, moved: false, temp });
        l
    }

    #[inline]
    pub fn alias_root(&self, node: u32) -> u32 {
        alias_root_in(&self.tb.body.alias, node)
    }

    pub fn place_id(&mut self, p: &Place) -> u32 {
        let i = self.ir.places.len() as u32;
        self.ir.places.push(p.clone());
        i
    }

    /// The move path of `p` when it is one (a local through fields, box derefs, and constant-index array elements).
    pub fn path_of(&mut self, p: &Place) -> Option<u32> {
        if !matches!(p.root, Root::Local(_)) {
            return None;
        }
        if !p.projs.iter().all(|x| x.in_move_path()) {
            return None;
        }
        if p.projs.is_empty()
            && let Root::Local(l) = p.root
        {
            return Some(self.ir.locals[l as usize].path);
        }
        if let Some(&i) = self.k.path_ix.get(p) {
            return Some(i);
        }
        let i = self.ir.paths.len() as u32;
        self.ir.paths.push(*p);
        self.k.path_ix.insert(*p, i);
        Some(i)
    }

    /// The value of the root of `p` (NONE for none).
    pub fn root_val(&self, p: &Place) -> u32 {
        match p.root {
            Root::Local(l) => self.ir.locals[l as usize].val,
            Root::Temp(v) => v,
            Root::Other => NONE,
        }
    }

    /// Whether `t` is an ADT with no lifetime parameters whose first type arg is `&`/`&mut` and whose
    /// remaining type args (if any, e.g. `E` in `Result<&T, E>`) carry no regions — matching `sig.rs`'s
    /// split of the wrapped reference's outer lifetime (`TOP`) from its pointee's regions (`INNER`).
    pub(crate) fn is_single_ref_wrapper_ty(&mut self, t: u32) -> bool {
        if !self.cx.tys.ok(t) {
            return false;
        }
        let e = self.cx.tys.ent(t);
        if e[0] != tk::ADT || self.cx.tys.lifetimes.contains_key(&e[1]) {
            return false;
        }
        let args = self.cx.tys.list(e[2]);
        let Some(&first) = args.first() else { return false };
        if first & concorde_ty::consts::CONST_TAG != 0
            || !matches!(self.cx.tys.kind(first), tk::REF | tk::REF_MUT)
        {
            return false;
        }
        args[1..].iter().all(|&a| {
            a & concorde_ty::consts::CONST_TAG != 0
                || !self.carries(a)
                || (matches!(self.cx.tys.kind(a), tk::REF | tk::REF_MUT)
                    && self.cx.tys.pointee(a).is_some_and(|p| !self.carries(p)))
        })
    }

    /// If `p` projects directly into a field of a multi-region struct, returns its bucket mask from
    /// `sig::struct_field_buckets` (bit 0 = `TOP`, bit 1 = `INNER`, bit 2 = `outer_ref_top`, bit 4 = `outer_ref_inner`).
    fn field_bucket_mask(&mut self, p: &Place, root_ty: u32) -> Option<u8> {
        let Some(&Proj::Field(idx)) = p.projs.first() else { return None };
        if idx >= 0x3FFF_FFFF {
            return None;
        }
        let rty = match p.root {
            Root::Local(l) => self.ir.locals[l as usize].ty,
            _ => root_ty,
        };
        if !self.cx.tys.ok(rty) {
            return None;
        }
        let e = self.cx.tys.ent(rty);
        if e[0] != tk::ADT {
            return None;
        }
        self.sigs.struct_field_buckets(self.shared, self.cx, e[1]).and_then(|b| b.get(idx as usize).copied())
    }

    /// The slots the value at place `p` holds its loans in: `(top sources, inner sources)`.
    pub(crate) fn place_slots(&mut self, p: &Place, root_ty: u32) -> Slots {
        let v = self.root_val(p);
        if v == NONE {
            return Slots { top: [0; 2], n_top: 0, inner: [0; 2], n_inner: 0 };
        }
        let (t, i) = (Ir::slot(v, TOP), Ir::slot(v, INNER));
        if let Some(mask) = self.field_bucket_mask(p, root_ty)
            && let Some(s) = field_mask_slots(mask, t, i, &p.projs[1..])
        {
            return s;
        }
        // `(*ref_to_temp_adt).field` (e.g. `let selcx = &mut SelectionContext::new(&infcx); selcx.infcx`):
        // preserve the underlying temporary ADT's `TOP`/`INNER` field split across the outer reference.
        if p.projs.len() >= 2
            && matches!(p.projs[0], Proj::Deref(Ptr::Shared | Ptr::Mut))
            && let Proj::Field(idx) = p.projs[1]
            && idx < 0x3FFF_FFFF
            && let Some(tv) = self.temp_ref_val(v)
        {
            let rty = match p.root {
                Root::Local(l) => self.ir.locals[l as usize].ty,
                _ => root_ty,
            };
            if let Some(pty) = self.cx.tys.pointee(rty)
                && self.cx.tys.ok(pty)
                && let e = self.cx.tys.ent(pty)
                && e[0] == tk::ADT
                && let Some(mask) =
                    self.sigs.struct_field_buckets(self.shared, self.cx, e[1]).and_then(|b| b.get(idx as usize).copied())
                && let Some(s) = field_mask_slots(mask, Ir::slot(tv, TOP), Ir::slot(tv, INNER), &p.projs[2..])
            {
                return s;
            }
        }
        match p.projs.iter().position(|x| matches!(x, Proj::Deref(Ptr::Shared | Ptr::Mut | Ptr::Raw { .. }))) {
            None => Slots { top: [t, 0], n_top: 1, inner: [i, 0], n_inner: 1 },
            Some(0) => Slots { top: [i, 0], n_top: 1, inner: [i, 0], n_inner: 1 },
            Some(1) if matches!(p.projs[0], Proj::Field(0)) => {
                let rty = match p.root {
                    Root::Local(l) => self.ir.locals[l as usize].ty,
                    _ => root_ty,
                };
                if rty != 0 && self.is_single_ref_wrapper_ty(rty) {
                    Slots { top: [i, 0], n_top: 1, inner: [i, 0], n_inner: 1 }
                } else {
                    Slots { top: [t, i], n_top: 2, inner: [t, i], n_inner: 2 }
                }
            }
            Some(_) => Slots { top: [t, i], n_top: 2, inner: [t, i], n_inner: 2 },
        }
    }

    /// A use of the root's value when reading `p` reads it (a local's value read whole or in part).
    pub fn use_root(&mut self, p: &Place, node: u32) {
        let v = self.root_val(p);
        self.use_val(v, node);
    }

    // ---- consuming and borrowing

    /// The value of `o`: a place is copied or moved out (by its type), a value is itself.
    pub fn consume(&mut self, o: Op, node: u32) -> u32 {
        match o.k {
            OpK::V(v) => v,
            OpK::P(p) => self.read_place(&p, o.ty, o.root_ty, node, true),
        }
    }

    #[inline]
    pub(crate) fn set_val_flag(&mut self, v: u32, flag: u8) {
        if v == NONE || flag == 0 {
            return;
        }
        let i = v as usize;
        if i >= self.k.val_flags.len() {
            self.k.val_flags.resize(i + 1, 0);
        }
        self.k.val_flags[i] |= flag;
    }

    #[inline]
    pub(crate) fn val_flags(&self, v: u32) -> u8 {
        if v == NONE { 0 } else { self.k.val_flags.get(v as usize).copied().unwrap_or(0) }
    }

    #[inline]
    pub(crate) fn has_val_flag(&self, v: u32, flag: u8) -> bool {
        self.val_flags(v) & flag != 0
    }

    #[inline]
    pub(crate) fn is_ref_only_top_val(&self, v: u32) -> bool {
        self.has_val_flag(v, VF_REF_ONLY_TOP)
    }

    #[inline]
    pub(crate) fn is_summarized_val(&self, v: u32) -> bool {
        self.has_val_flag(v, VF_SUMMARIZED)
    }

    #[inline]
    pub(crate) fn is_split_iter_val(&self, v: u32) -> bool {
        self.has_val_flag(v, VF_SPLIT_ITER)
    }

    #[inline]
    pub(crate) fn is_split_out_val(&self, v: u32) -> bool {
        self.has_val_flag(v, VF_SPLIT_OUT)
    }

    #[inline]
    pub(crate) fn is_split_future_val(&self, v: u32) -> bool {
        self.has_val_flag(v, VF_SPLIT_FUTURE)
    }

    #[inline]
    pub(crate) fn is_split_future_iter_val(&self, v: u32) -> bool {
        self.has_val_flag(v, VF_SPLIT_FUTURE_ITER)
    }

    #[inline]
    pub(crate) fn tuple_inner_only_mask(&self, v: u32) -> u8 {
        if v == NONE || self.k.tuple_inner_only_vals.is_empty() {
            return 0;
        }
        self.k.tuple_inner_only_vals.iter().find(|&&(x, _)| x == v).map_or(0, |&(_, m)| m)
    }

    #[inline]
    pub(crate) fn temp_ref_val(&self, v: u32) -> Option<u32> {
        if v == NONE || self.k.temp_ref_vals.is_empty() {
            return None;
        }
        self.k.temp_ref_vals.iter().find(|&&(x, _)| x == v).map(|&(_, tv)| tv)
    }

    #[inline]
    pub(crate) fn split_fut_ref_val(&self, v: u32) -> Option<u32> {
        if v == NONE || self.k.split_fut_refs.is_empty() {
            return None;
        }
        self.k.split_fut_refs.iter().find(|&&(x, _)| x == v).map(|&(_, fv)| fv)
    }

    /// Whether `t` is `&T`/`&mut T`, or a tuple with exactly one region-carrying element which is `&T`/`&mut T`
    /// (e.g. `(u128, &StatementKind<'tcx>)`), or a `Vec` / slice / array of such elements.
    pub(crate) fn is_ref_elem_ty(&mut self, t: u32) -> bool {
        if !self.cx.tys.ok(t) {
            return false;
        }
        let e = self.cx.tys.ent(t);
        match e[0] {
            tk::REF | tk::REF_MUT => true,
            tk::TUPLE => {
                let mut ref_count = 0usize;
                for &a in self.cx.tys.list(e[1]) {
                    if matches!(self.cx.tys.kind(a), tk::REF | tk::REF_MUT) {
                        ref_count += 1;
                    } else if self.carries(a) {
                        return false;
                    }
                }
                ref_count == 1
            }
            _ => false,
        }
    }

    pub(crate) fn is_ref_elem_seq_ty(&mut self, t: u32) -> bool {
        if !self.cx.tys.ok(t) {
            return false;
        }
        let e = self.cx.tys.ent(t);
        match e[0] {
            tk::ARRAY | tk::SLICE => self.is_ref_elem_ty(e[1]),
            tk::ADT if self.shared.is_vec_adt(self.cx, e[1]) => {
                self.cx.tys.list(e[2]).first().copied().is_some_and(|el| self.is_ref_elem_ty(el))
            }
            _ => false,
        }
    }

    #[inline]
    pub(crate) fn has_ref_ty(&self, t: u32, depth: u32) -> bool {
        ty_has_ref(self.cx, t, depth)
    }

    /// Reads place `p` of type `ty` into a new value (moving it out when `ty` is not `Copy` and `may_move`).
    pub fn read_place(&mut self, p: &Place, ty: u32, root_ty: u32, node: u32, may_move: bool) -> u32 {
        let moves = may_move && ty != 0 && !self.is_copy(ty);
        let v = self.val_for(ty);
        self.def_val(v, node);
        if let Root::Local(_) = p.root {
            let id = self.place_id(p);
            self.pt(op::ACCESS, id, if moves { acc::MOVE } else { acc::READ }, node);
            if moves && let Some(path) = self.path_of(p) {
                self.pt(op::MOVE, path, 0, node);
                if let Root::Local(l) = p.root {
                    self.ir.locals[l as usize].moved = true;
                }
            }
        }
        if moves && !p.projs.is_empty() {
            self.check_illegal_move(p, root_ty, node);
        }
        self.use_root(p, node);
        if v != NONE {
            let rv = self.root_val(p);
            let tuple_inner = matches!(p.projs.first(), Some(&Proj::Field(k)) if k < 8 && (self.tuple_inner_only_mask(rv) & (1u8 << k)) != 0);
            if tuple_inner
                || (!p.projs.is_empty() && ty != 0 && self.is_ref_only_top_val(rv) && !self.has_ref_ty(ty, 0))
            {
                let i = Ir::slot(rv, INNER);
                self.edge(i, Ir::slot(v, TOP));
                self.edge(i, Ir::slot(v, INNER));
            } else {
                let slots = self.place_slots(p, root_ty);
                for &s in slots.tops() {
                    self.edge(s, Ir::slot(v, TOP));
                }
                for &s in slots.inners() {
                    self.edge(s, Ir::slot(v, INNER));
                }
                if p.projs.is_empty() {
                    self.set_val_flag(v, self.val_flags(rv) & (VF_SPLIT_FUTURE | VF_SPLIT_FUTURE_ITER | VF_SUMMARIZED));
                    if let Some(fv) = self.split_fut_ref_val(rv) {
                        self.k.split_fut_refs.push((v, fv));
                    }
                }
            }
        }
        v
    }

    /// E0507 / E0508 / E0509: illegal non-`Copy` move out of a reference, array/slice by index, or `Drop` type.
    fn check_illegal_move(&mut self, p: &Place, root_ty: u32, node: u32) {
        let last_ptr = p.projs.iter().rev().find_map(|x| match x {
            Proj::Deref(Ptr::Raw { .. }) => Some(Ptr::Raw { mutable: false }),
            Proj::Deref(Ptr::Shared) => Some(Ptr::Shared),
            Proj::Deref(Ptr::Mut) => Some(Ptr::Mut),
            _ => None,
        });
        if matches!(last_ptr, Some(Ptr::Raw { .. })) {
            return;
        }
        let subject = match p.root {
            Root::Local(l) => self.ir.locals[l as usize].node,
            _ => NONE,
        };
        if matches!(last_ptr, Some(Ptr::Shared | Ptr::Mut)) {
            let elem = p.projs.iter().rev().find(|x| !matches!(x, Proj::Field(_)));
            let (code, msg) = if matches!(elem, Some(Proj::Index | Proj::Elem { .. } | Proj::Sub { .. })) {
                (508, "cannot move out of type, a non-copy array")
            } else {
                (507, "cannot move out of a value which is behind a reference")
            };
            self.errors.push(crate::Error { code, node, msg: msg.into(), subject });
            return;
        }
        // Moving out of an owned array/slice (or `Box<[T]>`) via runtime index `arr[i]`: E0508.
        if p.projs.iter().any(|x| matches!(x, Proj::Index)) {
            self.errors.push(crate::Error {
                code: 508,
                node,
                msg: "cannot move out of type, a non-copy array".into(),
                subject,
            });
            return;
        }
        // Moving a projected field/element out of an ADT implementing `Drop` (excluding `Box<T>`): E0509.
        self.check_move_out_of_drop(p, root_ty, node, subject);
    }

    fn check_move_out_of_drop(&mut self, p: &Place, root_ty: u32, node: u32, subject: u32) {
        let mut t = match p.root {
            Root::Local(l) => self.ir.locals[l as usize].ty,
            Root::Temp(_) => root_ty,
            Root::Other => return,
        };
        let mut last_adt_args: u32 = 0;
        for &proj in p.projs.iter() {
            if !self.cx.tys.ok(t) {
                return;
            }
            let mut e = self.cx.tys.ent(t);
            if e[0] == tk::PARAM && last_adt_args != 0 {
                let args = self.cx.tys.list(last_adt_args);
                if let Some(&sub) = args.get(e[1] as usize)
                    && sub & concorde_ty::consts::CONST_TAG == 0
                    && self.cx.tys.ok(sub)
                {
                    t = sub;
                    e = self.cx.tys.ent(t);
                } else {
                    return;
                }
            }
            if e[0] == tk::ADT && self.shared.all_drop_adts(self.cx).contains_key(&e[1]) {
                self.errors.push(crate::Error {
                    code: 509,
                    node,
                    msg: "cannot move out of type which implements the `Drop` trait".into(),
                    subject,
                });
                return;
            }
            match proj {
                Proj::Deref(Ptr::Box) => {
                    t = self.cx.tys.pointee(t).unwrap_or(0);
                    last_adt_args = 0;
                }
                Proj::Deref(_) => return,
                Proj::Field(idx) => match e[0] {
                    tk::TUPLE => {
                        t = self.cx.tys.list(e[1]).get(idx as usize).copied().unwrap_or(0);
                        last_adt_args = 0;
                    }
                    tk::ADT if self.cx.w.kind(e[1]) == dk::STRUCT && idx < 0x3FFF_FFFF => {
                        last_adt_args = e[2];
                        t = self
                            .cx
                            .f
                            .fields
                            .get(&e[1])
                            .and_then(|fs| fs.get(idx as usize))
                            .and_then(|&fd| self.cx.w.ty_of.get(fd as usize).copied())
                            .unwrap_or(0);
                    }
                    _ => return,
                },
                Proj::Elem { .. } => {
                    t = if matches!(e[0], tk::ARRAY | tk::SLICE) { e[1] } else { 0 };
                    last_adt_args = 0;
                }
                Proj::Index | Proj::Sub { .. } => return,
            }
        }
    }

    /// Borrows `o` (shared or mutable; `two_phase` reserves until the call `call` activates it). Returns the
    /// reference's value.
    pub fn borrow(&mut self, o: Op, mutable: bool, two_phase: Option<u32>, node: u32, check_mut: bool) -> u32 {
        self.borrow_expr(None, o, mutable, two_phase, node, check_mut)
    }

    /// Whether `t` is an ADT with multiple region slots (`>= 2` lifetime params, or `>= 1` lifetime param
    /// plus a region-carrying type arg, e.g. `At<'a, 'tcx>`, `CmResolver<'r, 'ra, 'tcx>`, `OccupiedEntry<'a, T>`).
    #[inline]
    pub(crate) fn is_multi_region_adt(&mut self, t: u32) -> bool {
        self.shared.is_multi_region_adt_cached(self.cx, t, self.carry_memo)
    }

    /// Borrows `o` coming from AST expression `expr_node`: like `borrow`, and for non-promoted temporaries in a
    /// function body, creates a block-extended (`E0515`) or statement-scoped (`E0716`/`E0515`) temporary local.
    pub fn borrow_expr(
        &mut self,
        expr_node: Option<u32>,
        o: Op,
        mutable: bool,
        two_phase: Option<u32>,
        node: u32,
        check_mut: bool,
    ) -> u32 {
        self.borrow_expr_mode(expr_node, o, mutable, two_phase, node, check_mut, BorrowRead::All)
    }

    /// Like `borrow_expr`, with explicit `BorrowRead` mode for `t.INNER` flow.
    pub(crate) fn borrow_expr_mode(
        &mut self,
        expr_node: Option<u32>,
        o: Op,
        mutable: bool,
        two_phase: Option<u32>,
        node: u32,
        check_mut: bool,
        read: BorrowRead,
    ) -> u32 {
        let t = self.new_val();
        // The reference is made before the loan comes into scope, so the loan's region starts with it.
        self.def_val(t, node);
        match o.k {
            OpK::V(v) => {
                // A borrow of a temporary: the reference holds what the value holds.
                self.use_val(v, node);
                match read {
                    BorrowRead::All | BorrowRead::ClosureRef | BorrowRead::NoWriteBack => self.flow(v, ALL, t, INNER),
                    BorrowRead::InnerOnly => self.flow(v, INNER, t, INNER),
                    BorrowRead::TopOnly => self.flow(v, TOP, t, INNER),
                    BorrowRead::WriteOnly => {}
                }
                if v != NONE && self.is_multi_region_adt(o.ty) {
                    self.k.temp_ref_vals.push((t, v));
                }
                if self.is_fn_body && let Some(c) = expr_node {
                    self.maybe_temp_loan(c, o.ty, mutable, two_phase, node, t);
                }
            }
            OpK::P(p) => {
                // A borrow of data behind a shared reference or a raw pointer takes no loan (rustc's
                // `ignore_borrow`: the reference is `Copy`, the data frozen or untracked); its access is still checked.
                let untracked = p.projs.iter().any(|x| matches!(x, Proj::Deref(Ptr::Shared | Ptr::Raw { .. })));
                if let Root::Local(_) = p.root {
                    if mutable && check_mut {
                        self.check_mutable(&p, node, true);
                    }
                    let id = self.place_id(&p);
                    let kind = match (mutable, untracked, two_phase) {
                        (true, false, Some(_)) => acc::RESERVE,
                        (true, _, _) => acc::BORROW_MUT,
                        (false, _, _) => acc::BORROW,
                    };
                    self.pt(op::ACCESS, id, kind, node);
                    if !untracked {
                        self.push_loan(id, mutable, two_phase, node, t);
                    }
                } else if self.is_fn_body
                    && matches!(p.root, Root::Temp(_))
                    && !p.through_ptr()
                    && let Some(c) = expr_node
                {
                    self.maybe_temp_loan(c, o.ty, mutable, two_phase, node, t);
                }
                // A borrow uses the local (its regions must be live where the reference is made).
                self.use_root(&p, node);
                let rv = self.root_val(&p);
                let mut read = if read == BorrowRead::All
                    && !p.projs.is_empty()
                    && o.ty != 0
                    && self.is_ref_only_top_val(rv)
                    && !self.has_ref_ty(o.ty, 0)
                {
                    BorrowRead::InnerOnly
                } else {
                    read
                };
                if mutable && read == BorrowRead::All && p.projs.is_empty() && self.is_split_future_val(rv) {
                    // `&mut fut` of a split future (`pin_mut!(fut)`, `Pin::new_unchecked(&mut fut)`):
                    // keep `fut.ALL -> t.INNER` and `t.INNER -> fut.INNER` without polluting `fut.TOP` (`Output`).
                    read = BorrowRead::ClosureRef;
                    self.k.split_fut_refs.push((t, rv));
                } else if mutable
                    && p.projs.len() == 1
                    && matches!(p.projs[0], Proj::Deref(Ptr::Mut))
                    && let Some(fv) = self.split_fut_ref_val(rv)
                {
                    self.k.split_fut_refs.push((t, fv));
                }
                self.reborrow_flows(&p, o.root_ty, t, mutable, read);
            }
        }
        t
    }

    fn maybe_temp_loan(&mut self, c: u32, ty: u32, mutable: bool, two_phase: Option<u32>, node: u32, t: u32) {
        let in_stmt = !self.k.stmt_marks.is_empty();
        let extended = in_stmt && self.is_extended_in_let(node);
        if in_stmt && !extended {
            if !self.is_dead_method_recv(node) && !self.is_promotable(c, mutable, ty) {
                self.add_temp_loan(ty, TempKind::Stmt, mutable, two_phase, node, t);
            }
        } else if self.ir.ret_val != NONE && !self.is_promotable(c, mutable, ty) {
            self.add_temp_loan(ty, TempKind::Block, mutable, two_phase, node, t);
        }
    }

    /// True if `node` is the receiver of a method call whose return type carries no loans and whose extra arguments
    /// cannot receive a loan via `&mut` invariance (so a borrow of the receiver cannot outlive the call expression).
    fn is_dead_method_recv(&mut self, node: u32) -> bool {
        let p = self.tb.body.parent[node as usize];
        if p == concorde_check::ast::NONE || self.kind(p) != k::E_METHOD {
            return false;
        }
        let kids = self.kids(p);
        kids.first() == Some(&node)
            && !self.carries(self.nty(p))
            && kids.get(2..).is_none_or(|args| args.iter().all(|&a| self.cx.tys.kind(self.nty(a)) != tk::REF_MUT))
    }

    /// Whether borrow `borrow_node` (`&expr`, `&mut expr`, or an overloaded `Deref`/`Index` projection under one) is
    /// in a temporary-lifetime-extending position of the innermost enclosing `let pat = init;` initializer.
    fn is_extended_in_let(&self, borrow_node: u32) -> bool {
        if self.let_init == NONE {
            return false;
        }
        let mut cur = borrow_node;
        // Phase 1: when borrowing inside a place projection (`&*make_deref()`, `&make_vec()[i]`, `&make_deref().f`),
        // walk up through extending place projections until the enclosing non-raw `&` / `&mut` (`E_REF`).
        if self.kind(cur) != k::E_REF {
            let mut found_ref = false;
            for _ in 0..64 {
                let p = self.tb.body.parent[cur as usize];
                if p == concorde_check::ast::NONE {
                    return false;
                }
                match self.kind(p) {
                    k::E_PAREN => {}
                    k::E_UNARY if self.fl(p) & 3 == k::U_DEREF => {}
                    k::E_FIELD | k::E_TUPLE_FIELD | k::E_INDEX => {
                        if self.kids(p).first() != Some(&cur) {
                            return false;
                        }
                    }
                    k::E_REF if self.fl(p) & k::F_REF_RAW == 0 && self.kids(p).first() == Some(&cur) => {
                        cur = p;
                        found_ref = true;
                        break;
                    }
                    _ => return false,
                }
                cur = p;
            }
            if !found_ref {
                return false;
            }
        } else if self.fl(cur) & k::F_REF_RAW != 0 {
            return false;
        }
        // Phase 2: walk up from the extending `&` / `&mut` through extending value expressions to `self.let_init`.
        for _ in 0..64 {
            if cur == self.let_init {
                return true;
            }
            let p = self.tb.body.parent[cur as usize];
            if p == concorde_check::ast::NONE {
                return false;
            }
            match self.kind(p) {
                k::E_PAREN
                | k::E_TUPLE
                | k::E_ARRAY
                | k::E_REPEAT
                | k::E_RANGE
                | k::E_STRUCT
                | k::E_FIELD_INIT
                | k::E_CAST
                | k::STMT_EXPR => {}
                k::E_REF if self.fl(p) & k::F_REF_RAW == 0 => {}
                k::E_BLOCK
                    if self.fl(p) & (k::F_ASYNC | k::F_GEN) == 0
                        && self.kids(p).into_iter().rfind(|&c| !matches!(self.kind(c), k::LIFETIME | k::ATTR))
                            == Some(cur) => {}
                k::E_IF => {
                    let kids = self.kids(p);
                    let has_else = self.fl(p) & k::F_HAS_ELSE != 0;
                    if !kids.iter().position(|&c| c == cur).is_some_and(|i| i % 2 == 1 || (has_else && i + 1 == kids.len())) {
                        return false;
                    }
                }
                k::ARM if self.kids(p).last() == Some(&cur) => {}
                k::E_MATCH if self.kind(cur) == k::ARM => {}
                k::E_CALL if self.kids(p).first().is_some_and(|&callee| self.call_callee(p, callee, false).1) => {}
                _ => return false,
            }
            cur = p;
        }
        false
    }

    fn push_loan(&mut self, place: u32, mutable: bool, two_phase: Option<u32>, node: u32, t: u32) {
        let loan = self.ir.loans.len() as u32;
        self.ir.loans.push(Loan {
            place,
            mutable,
            two_phase: two_phase.is_some(),
            closure_cap: false,
            node,
            slot: Ir::slot(t, TOP),
        });
        self.pt(op::LOAN, loan, 0, node);
        if let Some(call) = two_phase {
            self.k.pending.push((loan, call));
        }
    }

    fn add_temp_loan(&mut self, ty: u32, kind: TempKind, mutable: bool, two_phase: Option<u32>, node: u32, t: u32) {
        let tmp = self.add_temp_local(ty, kind);
        match kind {
            TempKind::Stmt => self.k.stmt_temps.push(tmp),
            _ => self.declare(tmp),
        }
        let id = self.place_id(&Place::local(tmp));
        self.push_loan(id, mutable, two_phase, node, t);
    }

    /// What a new reference `t` to place `p` holds: a borrow of owned data holds the data's loans; a reborrow
    /// through references holds the regions of its supporting prefixes (NLL): the references dereferenced, from the
    /// last one back, stopping after the first shared one. A mutable borrow writes back into where the data's regions
    /// live (invariance).
    fn reborrow_flows(&mut self, p: &Place, root_ty: u32, t: u32, mutable: bool, read: BorrowRead) {
        let mut derefs = [0usize; MAX_PROJS];
        let mut n_derefs = 0usize;
        for (i, x) in p.projs.iter().enumerate() {
            if matches!(x, Proj::Deref(Ptr::Shared | Ptr::Mut | Ptr::Raw { .. })) {
                derefs[n_derefs] = i;
                n_derefs += 1;
            }
        }
        if n_derefs == 0 {
            let v = self.root_val(p);
            let field_mask = self.field_bucket_mask(p, root_ty);
            let field_sb = match field_mask {
                Some(1) => Some(TOP),
                Some(2) => Some(INNER),
                _ => None,
            };
            match read {
                BorrowRead::WriteOnly if mutable => {
                    // Callee never reads `t`'s loans as a flow source: omit `v -> t.INNER` so `v.TOP`
                    // cannot loop through `t.INNER` back into `v.INNER`, while keeping `t.INNER -> v` write-back.
                    self.flow(t, INNER, v, field_sb.unwrap_or(ALL));
                }
                BorrowRead::ClosureRef if mutable => {
                    self.flow(v, ALL, t, INNER);
                    self.flow(t, INNER, v, INNER);
                }
                BorrowRead::NoWriteBack => {
                    self.flow(v, field_sb.unwrap_or(ALL), t, INNER);
                }
                BorrowRead::TopOnly => {
                    let sb = field_sb.unwrap_or(TOP);
                    self.flow(v, sb, t, INNER);
                    if mutable {
                        self.flow(t, INNER, v, sb);
                    }
                }
                _ => {
                    let sb = if let Some(b) = field_sb {
                        b
                    } else if read == BorrowRead::InnerOnly {
                        INNER
                    } else {
                        ALL
                    };
                    self.flow(v, sb, t, INNER);
                    if mutable {
                        self.flow(t, INNER, v, sb);
                    }
                }
            }
            return;
        }
        let last = derefs[n_derefs - 1];
        let slots = self.place_slots(&p.prefix(last), root_ty);
        for &s in slots.tops() {
            self.edge(s, Ir::slot(t, TOP));
        }
        if read == BorrowRead::InnerOnly
            && n_derefs == 1
            && p.projs.len() == 1
            && let Some(tv) = self.temp_ref_val(self.root_val(p))
        {
            let ti = Ir::slot(tv, INNER);
            self.edge(ti, Ir::slot(t, INNER));
            if mutable {
                self.edge(Ir::slot(t, INNER), ti);
            }
        } else {
            for &s in slots.inners() {
                self.edge(s, Ir::slot(t, INNER));
                if mutable {
                    self.edge(Ir::slot(t, INNER), s);
                }
            }
        }
        for &d in derefs[..n_derefs].iter().rev() {
            if matches!(p.projs[d], Proj::Deref(Ptr::Shared)) {
                break;
            }
            let slots = self.place_slots(&p.prefix(d), root_ty);
            for &s in slots.tops() {
                self.edge(s, Ir::slot(t, TOP));
            }
        }
    }

    /// E0596 / E0594: a mutable borrow of (or an assignment to) a place that is not mutable.
    pub fn check_mutable(&mut self, p: &Place, node: u32, borrow: bool) {
        let Root::Local(l) = p.root else { return };
        let mut m = self.ir.locals[l as usize].mutable;
        let mut behind_shared = false;
        for x in p.projs.iter() {
            match x {
                Proj::Deref(Ptr::Shared | Ptr::Raw { mutable: false }) => {
                    m = false;
                    behind_shared = true;
                }
                Proj::Deref(Ptr::Mut | Ptr::Raw { mutable: true }) => {
                    m = true;
                    behind_shared = false;
                }
                _ => {}
            }
        }
        if m {
            return;
        }
        // An assignment to a whole local is E0384's (a second assignment), not this.
        if !borrow && p.projs.is_empty() {
            return;
        }
        let (code, what) = if borrow { (596, "borrow as mutable") } else { (594, "assign to") };
        let why = if behind_shared { "it is behind a `&` reference" } else { "it is not declared as mutable" };
        let subject = self.ir.locals[l as usize].node;
        self.errors.push(crate::Error { code, node, msg: format!("cannot {what} this place, as {why}"), subject });
    }

    /// Activates the two-phase loans reserved for call `call`.
    pub fn activate(&mut self, call: u32) {
        let mut i = 0;
        while i < self.k.pending.len() {
            if self.k.pending[i].1 == call {
                let (loan, _) = self.k.pending.swap_remove(i);
                self.pt(op::ACTIVATE, loan, 0, call);
            } else {
                i += 1;
            }
        }
    }

    // ---- scopes

    pub fn push_scope(&mut self) {
        self.k.scope_marks.push(self.k.scope_locals.len());
    }

    /// The number of open scopes.
    pub fn depth(&self) -> usize {
        self.k.scope_marks.len()
    }

    pub fn declare(&mut self, l: u32) {
        if let Some(d) = self.super_scope
            && d < self.k.scope_marks.len()
        {
            let pos = self.k.scope_marks[d];
            self.k.scope_locals.insert(pos, l);
            for m in &mut self.k.scope_marks[d..] {
                *m += 1;
            }
        } else if !self.k.scope_marks.is_empty() {
            self.k.scope_locals.push(l);
        }
    }

    /// Ends the innermost scope: its locals die (latest first).
    pub fn pop_scope(&mut self, node: u32) {
        let m = self.k.scope_marks.pop().unwrap_or(self.k.scope_locals.len());
        self.kill_from(m, node);
        self.k.scope_locals.truncate(m);
    }

    /// The locals of `scope_locals[from..]` die, latest first.
    fn kill_from(&mut self, from: usize, node: u32) {
        for i in (from..self.k.scope_locals.len()).rev() {
            let l = self.k.scope_locals[i];
            // Its drop uses what it borrows (a guard, a struct with `Drop` and lifetimes).
            let loc = &self.ir.locals[l as usize];
            let (v, ty, moved) = (loc.val, loc.ty, loc.moved);
            if v != NONE && !moved && self.cx.tys.drop_uses(ty, 0) {
                self.use_val(v, node);
            }
            self.pt(op::DEAD, l, 0, node);
            let v = self.ir.locals[l as usize].val;
            self.def_val(v, node);
        }
    }

    /// The locals of every scope deeper than `depth` die (a jump out of them).
    pub fn kill_scopes_above(&mut self, depth: usize, node: u32) {
        let from = self.k.scope_marks.get(depth).copied().unwrap_or(self.k.scope_locals.len());
        self.kill_from(from, node);
    }

    pub fn push_stmt_temps(&mut self) {
        self.k.stmt_marks.push(self.k.stmt_temps.len());
    }

    fn kill_stmt_temps_from(&mut self, from: usize, node: u32) {
        for i in (from..self.k.stmt_temps.len()).rev() {
            let l = self.k.stmt_temps[i];
            self.pt(op::DEAD, l, 0, node);
        }
    }

    pub fn pop_stmt_temps(&mut self, node: u32) {
        let m = self.k.stmt_marks.pop().unwrap_or(self.k.stmt_temps.len());
        self.kill_stmt_temps_from(m, node);
        self.k.stmt_temps.truncate(m);
    }

    pub fn kill_open_stmt_temps(&mut self, node: u32) {
        self.kill_stmt_temps_from(0, node);
    }

    // ---- the body

    fn finish_body(&mut self, v: u32, tail_node: u32, exit_node: u32) {
        if self.reachable {
            let rv = self.ir.ret_val;
            self.merge_into(v, rv, tail_node);
        }
        self.goto(self.ir.exit);
        // The exit: every local dies, the return place and the parameters are used (their regions outlive the body).
        self.cur = self.ir.exit;
        self.reachable = true;
        self.kill_from(0, exit_node);
        let rv = self.ir.ret_val;
        self.use_val(rv, exit_node);
        for i in 0..self.ir.param_vals.len() {
            let pv = self.ir.param_vals[i];
            self.use_val(pv, exit_node);
        }
    }

    fn body(&mut self) -> Result<(), Gave> {
        let b = &self.tb.body;
        if b.is_empty() {
            return Err("empty body");
        }
        let entry = self.new_block();
        self.ir.exit = self.new_block();
        self.enter(entry);
        let ret_ty = self.tb.ret;
        let ret = self.add_local(NONE, ret_ty, true, false);
        self.ir.ret_val = self.ir.locals[ret as usize].val;
        self.push_scope();
        // Node 0 is the owner, then the parameter list, then the body block.
        let kids = self.tb.body.kid_list(0);
        let mut body_expr = None;
        let mut pi = 0usize;
        for &c in &kids {
            match self.tb.body.kind[c as usize] {
                k::PARAMS => {
                    for p in self.tb.body.kid_list(c) {
                        self.param(p, 0)?;
                        pi += 1;
                    }
                }
                _ => body_expr = Some(c),
            }
        }
        let _ = pi;
        let Some(e) = body_expr else { return Err("no body expression") };
        let v = self.val_node(e)?;
        self.finish_body(v, e, 0);
        Ok(())
    }

    /// Walks the body of closure or `async`/`gen` block `ci` as its own CFG, initializing captured upvars and
    /// closure parameters at entry so borrowck catches use-after-move, aliasing, and dangling-ref errors inside.
    fn closure_body(&mut self, ci: usize) -> Result<(), Gave> {
        let cl = &self.tb.closures[ci];
        let node = cl.node;
        if node as usize >= self.tb.body.len() {
            return Err("bad closure node");
        }
        self.is_fn_body = true;
        let entry = self.new_block();
        self.ir.exit = self.new_block();
        self.enter(entry);
        let ret_ty = cl.ret;
        let ret = self.add_local(NONE, ret_ty, true, false);
        self.ir.ret_val = self.ir.locals[ret as usize].val;
        self.push_scope();
        // Initialize every outer variable captured by this closure/coroutine. By-value captures are owned by the
        // closure (declared in scope 0 so returning a ref to them is `E0515`, except for `async` closures whose
        // returned lending `CallRefFuture<'_>` is allowed to borrow `self`'s captures); borrow captures
        // (`IMM`/`MUT`/`UNIQUE`) live in the outer frame (initialized at entry, not killed at closure exit).
        let is_async_closure = self.kind(node) == k::E_CLOSURE && self.fl(node) & k::F_ASYNC != 0;
        let is_move_closure = self.kind(node) == k::E_CLOSURE && self.fl(node) & k::F_MOVE != 0;
        let mut cap_roots: Vec<(u32, bool)> = Vec::new();
        for cap in &self.tb.closures[ci].caps {
            let root = self.alias_root(cap.var);
            if root as usize >= self.tb.body.len() {
                continue;
            }
            let by_val = cap.kind == concorde_check::capture_place::VALUE;
            if let Some(entry) = cap_roots.iter_mut().find(|(r, _)| *r == root) {
                entry.1 &= by_val;
            } else {
                cap_roots.push((root, by_val));
            }
        }
        for (root, all_by_val) in cap_roots {
            let l = self.local(root);
            let v = self.ir.locals[l as usize].val;
            let lty = self.ir.locals[l as usize].ty;
            if v != NONE {
                self.ir.param_vals.push(v);
                // If an outer `let f = async { ... };` binding was already summarized as a split future,
                // preserve its `TOP`/`INNER` split when awaited inside a later `async` block capturing `f`.
                let p = self.tb.body.parent[root as usize];
                if p != concorde_check::ast::NONE
                    && self.kind(p) == k::STMT_LET
                    && let Some(&init) = self.kids(p).last()
                    && init != root
                    && self.kind(init) == k::E_BLOCK
                    && self.fl(init) & k::F_ASYNC != 0
                    && let Some(&ici) = self.k.closures.get(&init)
                    && self.k.closure_summaries.get(ici).is_some_and(|s| s.known)
                {
                    self.set_val_flag(v, VF_SPLIT_FUTURE);
                }
            }
            if all_by_val && !is_async_closure && (is_move_closure || !self.is_copy(lty)) {
                self.declare(l);
            }
            let path = self.ir.locals[l as usize].path;
            self.pt(op::INIT, path, 0, node);
        }
        let (v, tail_node) = match self.kind(node) {
            k::E_BLOCK => {
                let o = self.block_body(node, ret_ty)?;
                (self.consume(o, node), node)
            }
            k::E_CLOSURE => {
                let kids = self.kids(node);
                let mut pi = 0usize;
                let mut body_expr = None;
                for &c in &kids {
                    match self.kind(c) {
                        k::PARAM => {
                            let fallback = self.tb.closures[ci].params.get(pi).copied().unwrap_or(0);
                            self.param(c, fallback)?;
                            pi += 1;
                        }
                        kd if (k::TY_PATH..=k::TY_TYPEOF).contains(&kd) => {}
                        _ => body_expr = Some(c),
                    }
                }
                let Some(e) = body_expr else { return Err("no closure body") };
                (self.val_node(e)?, e)
            }
            kd => return Err(k::kind_name(kd)),
        };
        self.finish_body(v, tail_node, node);
        Ok(())
    }

    /// Parameter `p` (a `PARAM` or `SELF_PARAM` node): its pattern binds the incoming value.
    fn param(&mut self, p: u32, fallback_ty: u32) -> Result<(), Gave> {
        let kd = self.tb.body.kind[p as usize];
        let pat = match kd {
            k::PARAM => self.tb.body.kid_list(p).into_iter().find(|&c| is_pat(self.tb.body.kind[c as usize])),
            _ => Some(p),
        };
        let Some(pat) = pat else { return Ok(()) };
        let ty = self
            .tb
            .pexp
            .get(pat as usize)
            .copied()
            .filter(|&t| t != 0)
            .or_else(|| self.tb.ty.get(pat as usize).copied().filter(|&t| t != 0))
            .unwrap_or(fallback_ty);
        let v = self.val_for(ty);
        if v != NONE {
            self.ir.param_vals.push(v);
        }
        let tmp = self.add_local(NONE, ty, true, true);
        self.ir.locals[tmp as usize].val = v;
        let path = self.ir.locals[tmp as usize].path;
        self.pt(op::INIT, path, 0, p);
        let place = Place::local(tmp);
        self.bind_pat(pat, Op::place(place, ty), true)?;
        Ok(())
    }
}

#[inline]
fn is_prim_copy_kind(kind: u32) -> bool {
    matches!(
        kind,
        tk::BOOL
            | tk::CHAR
            | tk::INT
            | tk::UINT
            | tk::FLOAT
            | tk::NEVER
            | tk::PTR_CONST
            | tk::PTR_MUT
            | tk::REF
            | tk::FN_DEF
            | tk::FN_PTR
    )
}

#[inline]
fn is_mut_binding(b: &concorde_check::ast::Body, node: u32) -> bool {
    let Some(&kd) = b.kind.get(node as usize) else { return false };
    let fl = b.flags[node as usize];
    (matches!(kd, k::PAT_IDENT | k::PAT_FIELD) && fl & k::F_PAT_MUT != 0 && fl & k::F_PAT_REF == 0)
        || (kd == k::SELF_PARAM && fl & (k::F_SELF_MUT | k::F_REF) == k::F_SELF_MUT)
}

/// Whether `kd` is a pattern kind.
pub(crate) fn is_pat(kd: u16) -> bool {
    (k::PAT_WILD..=k::PAT_CONST).contains(&kd)
}

#[inline]
pub(crate) fn is_scalar_ty(cx: &Cx<'_>, t: u32) -> bool {
    matches!(
        cx.tys.kind(t),
        tk::BOOL | tk::CHAR | tk::INT | tk::UINT | tk::FLOAT | tk::PTR_CONST | tk::PTR_MUT | tk::NEVER
    )
}

#[inline]
pub(crate) fn alias_root_in(al: &[u32], node: u32) -> u32 {
    let Some(&a) = al.get(node as usize) else { return node };
    if a == concorde_check::ast::NONE {
        return node;
    }
    let mut d = a;
    for _ in 0..63 {
        match al.get(d as usize) {
            Some(&next) if next != concorde_check::ast::NONE => d = next,
            _ => break,
        }
    }
    d
}

#[inline]
pub(crate) fn push_flow(edges: &mut Vec<(u32, u32)>, src: u32, sb: u8, dst: u32, db: u8) {
    if src == NONE || dst == NONE {
        return;
    }
    let dbs: &[u8] = if db == ALL { &[TOP, INNER] } else { std::slice::from_ref(&db) };
    let sbs: &[u8] = if sb == ALL { &[TOP, INNER] } else { std::slice::from_ref(&sb) };
    for &s in sbs {
        for &d in dbs {
            let from = Ir::slot(src, s);
            let to = Ir::slot(dst, d);
            if from != to {
                edges.push((from, to));
            }
        }
    }
}
